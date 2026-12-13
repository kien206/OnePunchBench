import math

import numpy as np
import pytest

from onepunch.episodes import EpisodeSampler, lofo_loss, standardize_scales
from onepunch.readout import RidgeReadout
from onepunch.search import (BestOfN, EpisodicObjective, LofoSelector, PromptConstraints, RandomSwap,
                             SearchLoop)
from onepunch.types import Optimizer


class ByteTokenizer:
    """Fake tokenizer: one token per byte (ids 0..255), id 256 = special."""

    all_special_ids = [256]

    def __len__(self):
        return 257

    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))

    def decode(self, ids, clean_up_tokenization_spaces=False):
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class FixedProposals:
    def __init__(self, proposals):
        self.proposals, self.seen_states = proposals, []

    def propose(self, state):
        self.seen_states.append(state)
        return list(self.proposals)


class FuncObjective:
    """Deterministic objective from a function; records every evaluated prompt."""

    def __init__(self, fn):
        self.fn, self.evaluated = fn, []
        self.steps = 0

    def new_step(self, rng, active_mask=None, active_tokenizer=None):
        self.steps += 1

    def __call__(self, prompts):
        self.evaluated.extend(prompts)
        return np.array([self.fn(p) for p in prompts])


def _loss_of(p: bytes) -> float:
    return (sum(p) % 997) / 997.0


def _objective(population, fake_source, **kw):
    sigma = standardize_scales(population.S)
    sampler = EpisodeSampler(n_in=16, n_out=8, n_fam_cap=4, rho=0.25, n_episodes=4)
    return EpisodicObjective(fake_source, population.specs, population.S, population.families,
                             population.tokenizers, sampler, RidgeReadout(0.1), sigma, **kw)


INIT = "The quick brown fox jumps over the lazy dog. Café über naïve.".encode()


def test_step_loss_never_increases(population, fake_source):
    obj = _objective(population, fake_source, step_pool={"n_families": 6, "models_per_family": 4, "redraw_every": 3})
    opt = RandomSwap(ByteTokenizer(), n_candidates=8, allowed="printable_ascii")
    res = SearchLoop(opt, obj, steps=8, select_every=100).run(INIT, np.random.default_rng(0))
    assert len(res.history) == 8
    for h in res.history:
        assert h["loss"] <= h["loss_before"] + 1e-15  # current prompt is among the scored candidates
        assert h["n_valid"] > 0
    assert any(h["loss"] < h["loss_before"] for h in res.history)  # some step improved
    assert math.isnan(res.best_select_loss) and res.best_step_loss == min(h["loss"] for h in res.history)


def test_monotone_across_steps_with_fixed_episodes(population, fake_source):
    obj = _objective(population, fake_source)

    class FixedEpisodes:
        def __init__(self):
            self.drawn = False

        def new_step(self, rng, *a):
            if not self.drawn:
                obj.new_step(rng)
                self.drawn = True

        def __call__(self, prompts):
            return obj(prompts)

    opt = RandomSwap(ByteTokenizer(), n_candidates=8)
    res = SearchLoop(opt, FixedEpisodes(), steps=10, select_every=100).run(INIT, np.random.default_rng(1))
    losses = [h["loss"] for h in res.history]
    assert all(b <= a + 1e-15 for a, b in zip(losses, losses[1:]))
    assert res.final_prompt != INIT


def test_one_feature_call_per_scoring(population, fake_source):
    obj = _objective(population, fake_source)
    obj.new_step(np.random.default_rng(0))
    n0 = len(fake_source.calls)
    out = obj([b"p1", b"p2", b"p3"])
    assert out.shape == (3,) and len(fake_source.calls) == n0 + 1
    assert fake_source.calls[-1] == (len(obj.rows), 3)


def test_lofo_selector_picks_best_prompt(population, fake_source):
    obj = _objective(population, fake_source)
    sigma = standardize_scales(population.S)
    w = np.array([1.0, 1.0, 1.0, 0.25, 0.7, 1.0])
    sel = LofoSelector(fake_source, population.specs, population.S, population.families, RidgeReadout(0.1), sigma, w)
    init_m = sel(INIT)
    Phi = fake_source.features(population.specs, [INIT])[:, 0]
    assert np.isclose(init_m, lofo_loss(Phi, population.S, population.families, RidgeReadout(0.1), sigma, weights=w))
    opt = RandomSwap(ByteTokenizer(), n_candidates=8)
    res = SearchLoop(opt, obj, selector=sel, steps=9, select_every=3, patience=10).run(INIT, np.random.default_rng(2))
    assert res.init_select_loss == init_m and res.best_select_loss <= init_m + 1e-15
    assert np.isclose(sel(res.best_prompt), res.best_select_loss)
    assert sum("select_loss" in h for h in res.history) == 3


def test_early_stopping():
    seq = iter([0.5] + [1.0] * 100)
    obj = FuncObjective(_loss_of)
    res = SearchLoop(FixedProposals([b"x" * 30]), obj, selector=lambda p: next(seq),
                     steps=100, select_every=2, patience=3).run(b"init" * 10, np.random.default_rng(0))
    assert len(res.history) == 2 * 3  # stops after `patience` selection checks without improvement
    assert res.best_prompt == b"init" * 10 and res.best_select_loss == 0.5
    assert res.init_select_loss == 0.5  # the initial prompt's check is reported separately


def test_init_select_loss_nan_without_selector():
    res = SearchLoop(FixedProposals([]), FuncObjective(_loss_of), steps=2).run(b"init" * 10,
                                                                               np.random.default_rng(0))
    assert math.isnan(res.init_select_loss)


def test_early_stopping_resets_on_improvement():
    it = iter([1.0, 0.9, 1.0, 0.8, 1.0, 1.0, 1.0])  # init, then one value per check
    res = SearchLoop(FixedProposals([]), FuncObjective(_loss_of), selector=lambda p: next(it),
                     steps=100, select_every=1, patience=2).run(b"a", np.random.default_rng(0))
    assert res.best_select_loss == 0.8


def test_constraints_filter_before_scoring():
    tok = ByteTokenizer()
    c = PromptConstraints(min_bytes=4, max_bytes=10, max_tokens=8, tokenizers=[tok])
    assert c.check(b"abcdef") == (True, "ok")
    assert c.check(b"ab\xff\xfecd")[1] == "invalid_utf8"
    assert c.check(b"abc")[1] == "too_short"
    assert c.check(b"a" * 11)[1] == "too_long"
    assert c.check(b"a" * 9)[1] == "too_many_tokens"  # 9 byte-tokens > 8
    assert c.check("ééééé".encode())[1] == "too_many_tokens"  # 10 bytes
    good, bad_utf8, too_long = b"goodies", b"bad\xff\xfeutf", b"x" * 50
    obj = FuncObjective(_loss_of)
    c2 = PromptConstraints(min_bytes=4, max_bytes=20)
    res = SearchLoop(FixedProposals([bad_utf8, too_long, good, b"ab"]), obj, constraints=c2, steps=3,
                     select_every=100).run(b"initial", np.random.default_rng(0))
    assert bad_utf8 not in obj.evaluated and too_long not in obj.evaluated and b"ab" not in obj.evaluated
    assert good in obj.evaluated
    assert all(h["n_proposed"] == 4 and h["n_valid"] == 1 for h in res.history[:1])


def test_best_of_n_best_is_min_of_all_evaluated():
    obj = FuncObjective(_loss_of)
    opt = BestOfN("random_ascii", length_bytes=40, n_candidates=16)
    res = SearchLoop(opt, obj, steps=10, select_every=100).run(b"i" * 40, np.random.default_rng(0))
    assert len(obj.evaluated) >= 10 * 16
    assert _loss_of(res.best_prompt) == min(_loss_of(p) for p in obj.evaluated)
    assert res.best_step_loss == min(_loss_of(p) for p in obj.evaluated)


@pytest.mark.parametrize("gen", ["random_ascii", "random_bytes", "random_tokens"])
def test_best_of_n_generators_valid(gen):
    opt = BestOfN(gen, length_bytes=64, n_candidates=10, tokenizer=ByteTokenizer() if gen == "random_tokens" else None)
    from onepunch.types import SearchState
    st = SearchState(0, b"", 0.0, b"", 0.0, np.random.default_rng(0))
    ps = opt.propose(st)
    c = PromptConstraints(64, 64)
    assert len(ps) == 10 and all(c.check(p)[0] for p in ps) and len(set(ps)) > 1
    assert opt.propose(SearchState(0, b"", 0.0, b"", 0.0, np.random.default_rng(0))) == ps  # deterministic in rng


def test_random_swap_candidates_valid_and_roundtrip():
    tok = ByteTokenizer()
    opt = RandomSwap(tok, n_candidates=20, allowed="printable_ascii")
    from onepunch.search import roundtrip_ok
    from onepunch.types import SearchState
    ps = opt.propose(SearchState(0, INIT, 0.0, INIT, 0.0, np.random.default_rng(0)))
    assert 0 < len(ps) <= 20
    for p in ps:
        p.decode("utf-8")
        assert roundtrip_ok(tok, tok.encode(p.decode()), p)
        assert p != INIT
    # swaps inside a multibyte char leave invalid UTF-8; those were filtered (decode above succeeded)
    assert 256 not in opt.allowed_ids and len(opt.allowed_ids) == 95


def test_hooks_extras_and_logger(population, fake_source):
    seen = {}

    class Opt:
        def before_step(self, objective, state):
            seen["extras"] = set(state.extras)
            seen["step"] = state.step

        def propose(self, state):
            return [state.prompt + b"!"]

    class StubLogger:
        def __init__(self):
            self.logs, self.tables = [], []

        def log(self, m, step=None):
            self.logs.append((step, m))

        def log_table(self, key, columns, rows, step=None):
            self.tables.append((key, list(columns), list(rows)))

    lg = StubLogger()
    obj = _objective(population, fake_source)
    masks = []

    def sched(t):
        m = population.tokenizers == "tokA"
        masks.append(t)
        return m, "tokA"

    SearchLoop(Opt(), obj, steps=4, select_every=100, logger=lg, log_prompt_every=2,
               active_schedule=sched).run(b"seed prompt", np.random.default_rng(0))
    assert {"episodes", "step_models", "S_step", "sigma"} <= seen["extras"]
    assert masks == [0, 1, 2, 3]
    assert len(lg.logs) == 4 and {"train/loss", "train/loss_before", "search/n_valid"} <= set(lg.logs[0][1])
    assert len(lg.tables) == 2 and len(lg.tables[-1][2]) == 2


@pytest.mark.slow
def test_random_swap_gpt2_roundtrip_filtering():
    import os
    os.environ.setdefault("HF_HOME", "/media/volume/DoubleSteeringLLM/hf_cache")
    from onepunch.search import roundtrip_ok
    from onepunch.search.constraints import allowed_token_ids
    from onepunch.types import SearchState
    opt = RandomSwap("gpt2", n_candidates=30, allowed="all_text")
    tok = opt.tokenizer
    ids = [tok.encode(c)[0] for c in "Hello"]  # H,e,l,l,o as separate tokens: BPE re-merges
    assert not roundtrip_ok(tok, ids, b"Hello")
    assert roundtrip_ok(tok, tok.encode("Hello"), b"Hello")
    allowed = opt.allowed_ids
    assert tok.eos_token_id not in allowed
    assert all("�" not in tok.decode([int(i)]) for i in allowed[::50])
    assert len(allowed_token_ids(tok, "printable_ascii")) < len(allowed)
    p0 = b"The capital of France is Paris, and the cat sat on the mat while it rained."
    ps = opt.propose(SearchState(0, p0, 0.0, p0, 0.0, np.random.default_rng(0)))
    assert len(ps) == 30
    for p in ps:
        p.decode("utf-8")
        assert tok.encode(p.decode()) != tok.encode(p0.decode())
        assert roundtrip_ok(tok, tok.encode(p.decode()), p)


def test_checkpoint_after_every_selection_check():
    seen = []
    it = iter([1.0, 0.9, 0.95, 0.8, 0.85])   # init, then checks after steps 2, 4, 6 and the end (7)
    res = SearchLoop(FixedProposals([b"abc"]), FuncObjective(_loss_of), selector=lambda p: next(it),
                     steps=7, select_every=2, patience=10,
                     checkpoint=lambda st: seen.append({**st, "history": list(st["history"])})).run(
        INIT, np.random.default_rng(0))
    assert [s["steps_done"] for s in seen] == [0, 2, 4, 6, 7]
    assert [s["finished"] for s in seen] == [False, False, False, False, True]
    assert [s["best_select_loss"] for s in seen] == [1.0, 0.9, 0.9, 0.8, 0.8]
    assert seen[-1]["best_prompt"] == res.best_prompt and seen[-1]["current_prompt"] == res.final_prompt
    assert len(seen[2]["history"]) == 4 and seen[0]["init_select_loss"] == 1.0


def test_checkpoint_failure_does_not_stop_search():
    def boom(state):
        raise OSError("disk full")
    res = SearchLoop(FixedProposals([b"abc"]), FuncObjective(_loss_of), selector=lambda p: 1.0,
                     steps=3, select_every=1, patience=10, checkpoint=boom).run(INIT, np.random.default_rng(0))
    assert len(res.history) == 3


def test_write_search_checkpoint_and_load_prompt(tmp_path):
    import json
    from omegaconf import OmegaConf
    from onepunch.pipeline import write_search_checkpoint
    from onepunch.utils.experiment import load_prompt
    hist = [{"step": 0, "loss": 0.5}, {"step": 1, "loss": 0.4, "select_loss": 0.7}]
    write_search_checkpoint(tmp_path, {"steps_done": 2, "finished": False, "best_prompt": b"best \xff",
                                       "best_select_loss": 0.7, "current_prompt": b"cur", "init_select_loss": 0.9,
                                       "stall": 0, "history": hist, "wall_time": 12.34, "init_prompt": b"init"})
    ck = tmp_path / "checkpoint"
    assert (ck / "best_prompt.txt").read_bytes() == b"best \xff"
    assert (ck / "current_prompt.txt").read_bytes() == b"cur"
    h = json.loads((ck / "history.json").read_text())
    assert h[0] == {"step": -1, "select_loss": 0.9} and h[1:] == hist
    st = json.loads((ck / "state.json").read_text())
    assert st["steps_done"] == 2 and st["best_at_step"] == 2 and st["prompt_changed"] is True
    assert not list(ck.glob("*.tmp"))
    cfg = OmegaConf.create({"paths": {"prompts": str(tmp_path / "nowhere")}})
    assert load_prompt(cfg, str(ck / "best_prompt.txt")) == b"best \xff"


def _cyclic_objective(population, fake_source, every=2):
    sampler = EpisodeSampler(n_in=4, n_out=2, n_fam_cap=2, rho=0.0, n_episodes=2)
    sp = {"mode": "cyclic", "n_families": 3, "models_per_family": 3, "redraw_every": every}
    return EpisodicObjective(
        fake_source, population.specs, population.S, population.families, population.tokenizers, sampler,
        RidgeReadout(0.1), standardize_scales(population.S), step_pool=sp)


def test_cyclic_step_pool_covers_all_models(population, fake_source):
    E, k = 2, 5  # 40 models, max 9 -> 5 pools
    obj = _cyclic_objective(population, fake_source, E)
    rng = np.random.default_rng(0)
    pools = []
    for _ in range(2 * k * E):
        obj.new_step(rng)
        pools.append(obj._pool.copy())
    assert len(obj._cycle) == k
    for c in range(2):
        blocks = [pools[(c * k + b) * E:(c * k + b + 1) * E] for b in range(k)]
        for blk in blocks:
            assert all((p == blk[0]).all() for p in blk)
        assert sorted(np.concatenate([blk[0] for blk in blocks]).tolist()) == list(range(40))
        assert max(len(blk[0]) for blk in blocks) <= 9


def test_cyclic_step_pool_active_mask(population, fake_source):
    obj = _cyclic_objective(population, fake_source, 1)
    rng = np.random.default_rng(1)
    active = np.zeros(40, bool)
    active[3] = True  # a single active model: most pools lack it -> fallback add
    for _ in range(10):
        obj.new_step(rng, active_mask=active)
        assert active[obj._pool].any()
        assert len(obj._pool) <= 10


def test_write_metrics_marks_partial_and_complete(tmp_path):
    import json
    from onepunch.pipeline import write_metrics
    summary = {"eval/train/loss": 0.5}
    write_metrics(tmp_path, summary, complete=False)
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m == {"eval/train/loss": 0.5, "metrics_complete": False}
    summary["eval/testA/loss"] = np.float64(0.25)     # numpy values are written as floats
    write_metrics(tmp_path, summary, complete=True)
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["eval/testA/loss"] == 0.25 and m["metrics_complete"] is True
    assert not list(tmp_path.glob("*.tmp"))
