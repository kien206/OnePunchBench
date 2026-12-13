"""GCG-style token search with the surrogate hypergradient (formulation: Search, Algorithm 1).

Each step: g_M = d(step loss)/d f(M, p) through the closed-form ridge, for the active surrogate
group's models in the step; their token gradients are summed (one forward-backward per model);
candidates are single-token swaps (n_replace > 1: several) to tokens from the per-position top-k
of -gradient, kept only if they round-trip through the surrogate tokenizer. The SearchLoop scores
them exactly on every step model with its own tokenizer.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import torch

from onepunch.episodes.loss import episode_loss
from onepunch.search.constraints import allowed_token_ids, encode, swap_to_prompt
from onepunch.types import SearchState

log = logging.getLogger(__name__)


class GCG:
    """Optimizer with a `before_step` hook (gradient) and `propose` (top-k swaps).

    Needs a FeatureSource with `token_gradient` (FeatureExtractor) and a surrogate-group schedule
    (`search.surrogate`), so that `state.extras` has `active_rows` / `active_tokenizer`. Without an
    active model in the step it falls back to random swaps of allowed tokens.
    """

    def __init__(self, n_candidates: int = 64, top_k: int = 256, n_replace: int = 1,
                 allowed: str = "printable_ascii", oversample: int = 4, amp_dtype: str | None = None):
        self.n_candidates, self.top_k, self.n_replace = int(n_candidates), int(top_k), int(n_replace)
        self.allowed, self.oversample, self.amp_dtype = allowed, max(1, int(oversample)), amp_dtype
        self._toks: dict[str, tuple[Any, np.ndarray]] = {}  # active tokenizer -> (tokenizer, allowed ids)
        self._tok: Any = None
        self._allowed_ids: np.ndarray | None = None
        self._grad: torch.Tensor | None = None  # [n, V] summed token gradient of the current prompt
        self._ids: list[int] | None = None      # tok(p) under the active tokenizer
        self.last_stats: dict[str, float] = {}

    def _tokenizer(self, spec: Any, key: str | None) -> tuple[Any, np.ndarray]:
        key = key or spec.model_id
        if key not in self._toks:
            from onepunch.features.hf_backend import load_tokenizer

            tok = load_tokenizer(spec)
            self._toks[key] = (tok, allowed_token_ids(tok, self.allowed))
        return self._toks[key]

    # ------------------------------------------------------------------ SearchLoop hooks
    def before_step(self, objective: Any, state: SearchState) -> None:
        self._grad, self._ids = None, None
        ex = state.extras
        rows = np.asarray(ex.get("active_rows", ()), dtype=np.int64)
        self.last_stats = {"gcg/n_active": float(len(rows))}
        if len(rows) == 0:
            log.warning("step %d: no active surrogate model in the step pool; random swaps", state.step)
            return
        if not hasattr(objective.source, "token_gradient"):
            raise TypeError(f"GCG needs a feature source with token_gradient, got {type(objective.source).__name__}")
        specs = [ex["step_models"][i] for i in rows]
        self._tok, self._allowed_ids = self._tokenizer(specs[0], ex.get("active_tokenizer"))
        t0 = time.time()
        # g_M for every step model, through the inner fit (readout + centering) and the outer loss
        Phi = torch.as_tensor(objective.features([state.prompt])[:, 0], dtype=torch.float64).requires_grad_(True)
        episode_loss(Phi, ex["S_step"], ex["episodes"], ex["readout"], ex["sigma"],
                     ex.get("center", True), ex.get("weights")).backward()
        G = Phi.grad[torch.as_tensor(rows)].numpy()
        self._ids, self._grad = objective.source.token_gradient(specs, state.prompt, G, amp_dtype=self.amp_dtype)
        self.last_stats.update({"gcg/grad_time": time.time() - t0,
                                "gcg/grad_norm_g": float(np.linalg.norm(G))})

    def propose(self, state: SearchState) -> list[bytes]:
        if self._tok is None:
            return []
        rng = state.rng
        ids = self._ids if self._ids is not None else encode(self._tok, state.prompt.decode("utf-8"))
        n = len(ids)
        if n == 0:
            return []
        top = self._shortlist(ids) if self._grad is not None else None  # [n, k] or None (random)
        r = min(self.n_replace, n)
        out: list[bytes] = []
        seen = {state.prompt}
        n_sampled = 0
        for _ in range(self.n_candidates * self.oversample):
            if len(out) >= self.n_candidates:
                break
            new = list(ids)
            for pos in rng.choice(n, size=r, replace=False):
                row = top[pos] if top is not None else self._allowed_ids
                new[pos] = int(row[int(rng.integers(len(row)))])
            n_sampled += 1
            p = swap_to_prompt(self._tok, new)
            if p is None or p in seen:
                continue
            seen.add(p)
            out.append(p)
        self.last_stats.update({"gcg/n_sampled": float(n_sampled), "gcg/n_roundtrip_ok": float(len(out)),
                                "gcg/random_fallback": float(top is None)})
        return out

    # ------------------------------------------------------------------ internals
    def _shortlist(self, ids: list[int]) -> np.ndarray:
        """Top-k allowed tokens per position by most negative gradient, excluding the current token."""
        grad = self._grad.detach().float().clone()
        V = grad.shape[1]
        allowed = torch.zeros(V, dtype=torch.bool, device=grad.device)
        ok = self._allowed_ids[self._allowed_ids < V]
        allowed[torch.as_tensor(ok, device=grad.device)] = True
        grad[:, ~allowed] = torch.inf
        pos = torch.arange(len(ids), device=grad.device)
        grad[pos, torch.as_tensor(ids, device=grad.device)] = torch.inf
        k = max(1, min(self.top_k, len(ok) - 1))
        return (-grad).topk(k, dim=1).indices.cpu().numpy()
