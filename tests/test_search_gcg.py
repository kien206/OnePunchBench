"""GCG optimizer (CPU): shortlist sampling, round-trip filter, fallback, hypergradient wiring, schedule."""

import numpy as np
import pytest
import torch

from onepunch.episodes import EpisodeSampler, episode_loss, standardize_scales
from onepunch.readout import RidgeReadout
from onepunch.search import GCG, EpisodicObjective, SearchLoop, rotating_schedule
from onepunch.search.constraints import allowed_token_ids
from onepunch.types import SearchState
from test_search_loop import ByteTokenizer

PROMPT = b"The probe prompt, printable ASCII only."


def _gcg_with_grad(grad, **kw):
    tok = ByteTokenizer()
    g = GCG(**kw)
    g._tok, g._allowed_ids = tok, allowed_token_ids(tok, "printable_ascii")
    g._ids = list(PROMPT)
    g._grad = torch.as_tensor(grad, dtype=torch.float32)
    return g


def _state(seed=0):
    return SearchState(step=0, prompt=PROMPT, loss=1.0, best_prompt=PROMPT, best_loss=1.0,
                       rng=np.random.default_rng(seed))


@pytest.mark.parametrize("n_replace", [1, 2])
def test_candidates_come_from_topk_allowed(n_replace):
    n, V, k = len(PROMPT), 257, 3
    grad = np.random.default_rng(0).normal(size=(n, V))
    g = _gcg_with_grad(grad, n_candidates=32, top_k=k, n_replace=n_replace)
    out = g.propose(_state())
    assert 0 < len(out) <= 32 and len(set(out)) == len(out) and PROMPT not in out
    allowed = set(range(0x20, 0x7F))
    for c in out:
        assert len(c) == n
        diff = [i for i in range(n) if c[i] != PROMPT[i]]
        assert 1 <= len(diff) <= n_replace
        for i in diff:
            # the k most negative allowed entries at position i, excluding the current byte
            order = [v for v in np.argsort(grad[i]) if v in allowed and v != PROMPT[i]][:k]
            assert c[i] in order
    assert g.last_stats["gcg/n_roundtrip_ok"] == len(out) and g.last_stats["gcg/random_fallback"] == 0


def test_strong_gradient_picks_the_obvious_swap():
    n, V = len(PROMPT), 257
    grad = np.zeros((n, V))
    grad[5, ord("Z")] = -100.0
    g = _gcg_with_grad(grad, n_candidates=200, top_k=1)  # top-1: at most one candidate per position
    out = g.propose(_state())
    assert len(out) == n and sum(c[5] == ord("Z") for c in out) == 1


def test_random_fallback_without_gradient():
    g = _gcg_with_grad(np.zeros((len(PROMPT), 257)), n_candidates=8)
    g._grad, g._ids = None, None
    out = g.propose(_state())
    assert len(out) == 8 and g.last_stats["gcg/random_fallback"] == 1
    assert GCG().propose(_state()) == []  # no tokenizer known yet: keep the current prompt


class GradSource:
    """Fake source with token_gradient: records G and returns a fixed byte-level gradient."""

    def __init__(self, base):
        self.base, self.d, self.G, self.models = base, base.d, None, None

    def features(self, models, prompts):
        return self.base.features(models, prompts)

    def token_gradient(self, models, prompt, G, amp_dtype=None):
        self.G, self.models = np.asarray(G), list(models)
        grad = torch.zeros(len(prompt), 257)
        grad[:, ord("q")] = -1.0
        return list(prompt), grad


def test_before_step_uses_hypergradient_of_active_rows(population, fake_source):
    src = GradSource(fake_source)
    sigma = standardize_scales(population.S)
    obj = EpisodicObjective(src, population.specs, population.S, population.families, population.tokenizers,
                            EpisodeSampler(n_in=16, n_out=8, n_fam_cap=4, rho=0.25, n_episodes=4),
                            RidgeReadout(0.1), sigma)
    tok0 = population.tokenizers[0]
    active = population.tokenizers == tok0
    rng = np.random.default_rng(0)
    obj.new_step(rng, active, tok0)
    ex = obj.extras()
    rows = ex["active_rows"]
    assert len(rows) > 0 and all(ex["step_models"][i].tokenizer_hash == tok0 for i in rows)
    assert ex["active_tokenizer"] == tok0

    g = GCG(n_candidates=4, top_k=1)
    g._toks[tok0] = (ByteTokenizer(), allowed_token_ids(ByteTokenizer(), "printable_ascii"))
    state = _state()
    state.extras.update(ex)
    g.before_step(obj, state)

    Phi = torch.as_tensor(obj.features([PROMPT])[:, 0], dtype=torch.float64).requires_grad_(True)
    episode_loss(Phi, ex["S_step"], ex["episodes"], ex["readout"], ex["sigma"]).backward()
    np.testing.assert_allclose(src.G, Phi.grad[rows].numpy(), atol=1e-12)
    assert [m.model_id for m in src.models] == [ex["step_models"][i].model_id for i in rows]
    out = g.propose(state)
    assert out and all(sum(a != b for a, b in zip(c, PROMPT)) == 1 and b"q" in c for c in out)


def test_gcg_runs_in_search_loop(population, fake_source):
    src = GradSource(fake_source)
    obj = EpisodicObjective(src, population.specs, population.S, population.families, population.tokenizers,
                            EpisodeSampler(n_in=16, n_out=8, n_fam_cap=4, rho=0.25, n_episodes=4),
                            RidgeReadout(0.1), standardize_scales(population.S))
    groups = np.array([t if i < 10 else "" for i, t in enumerate(population.tokenizers)], dtype=object)
    sched = rotating_schedule(groups, population.tokenizers, rotate_every=1)
    g = GCG(n_candidates=4, top_k=2)
    for t in sched.groups:
        g._toks[t] = (ByteTokenizer(), allowed_token_ids(ByteTokenizer(), "printable_ascii"))
    res = SearchLoop(g, obj, steps=3, active_schedule=sched).run(PROMPT, np.random.default_rng(0))
    assert len(res.history) == 3 and all(r["gcg/n_active"] >= 1 for r in res.history)
    assert all("gcg/grad_time" in r for r in res.history)


def test_rotating_schedule():
    groups = np.array(["a", "a", "", "b", "b", "c"], dtype=object)
    toks = np.array(["t1", "t1", "t2", "t3", "t3", "t4"])
    s = rotating_schedule(groups, toks, ["a", "b", "missing"], rotate_every=2)
    assert s.groups == ["a", "b"]
    masks = [s(t) for t in range(5)]
    assert [m[1] for m in masks] == ["t1", "t1", "t3", "t3", "t1"]
    assert masks[0][0].tolist() == [True, True, False, False, False, False]
    assert sorted(rotating_schedule(groups, toks).groups) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        rotating_schedule(groups, toks, ["missing"])
