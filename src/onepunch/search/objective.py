"""Search objectives: the episodic step loss L(p), and the selector that picks the best prompt."""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np
import torch

from onepunch.episodes.loss import episode_loss, lofo_loss
from onepunch.episodes.sampler import EpisodeSampler, partition_step_pools, sample_step_pool
from onepunch.readout.base import Readout
from onepunch.types import Episode, FeatureSource, ModelSpec

log = logging.getLogger(__name__)


class EpisodicObjective:
    """L(p) = mean over the step's episodes of the outer loss, for many prompts at once.

    Call `new_step(rng)` once per step: it (maybe) redraws the step model pool and draws fresh
    episodes. `__call__(prompts)` then fetches features of every step model for every prompt in ONE
    FeatureSource call and returns the episode-averaged loss per prompt (no grad). All candidates of
    a step are therefore scored on the same episodes.

    models/S/families/tokenizers are aligned arrays over the training models. `step_pool` is
    None (use all models) or {"n_families", "models_per_family", "redraw_every", "mode"}; episodes are
    drawn inside the pool. mode "random" (default): independent draws of n_families x models_per_family.
    mode "cyclic": the models are split by family into pools of <= n_families * models_per_family
    (`partition_step_pools`) and used in turn, one per redraw event; a new cycle starts when all
    pools were used, so every model is used once per cycle.
    """

    def __init__(self, source: FeatureSource, models: Sequence[ModelSpec], S: np.ndarray,
                 families: Sequence, tokenizers: Sequence, sampler: EpisodeSampler, readout: Readout,
                 sigma: np.ndarray | None, step_pool: dict | None = None, center: bool = True,
                 weights: np.ndarray | None = None):
        self.source, self.models = source, list(models)
        self.S = np.asarray(S, dtype=np.float64)
        self.families, self.tokenizers = np.asarray(families), np.asarray(tokenizers)
        self.sampler, self.readout, self.sigma = sampler, readout, sigma
        self.step_pool, self.center, self.weights = step_pool, center, weights
        self.n_steps = 0
        self._pool: np.ndarray | None = None
        self._pool_key: Any = None
        self._cycle: list[np.ndarray] = []
        self._cycle_pos = 0
        self._warned_fallback = False
        self.rows = np.arange(0)           # global indices of the models used this step
        self.episodes: list[Episode] = []  # indices into `rows`
        self.active: np.ndarray | None = None  # [N] bool, active surrogate group (None: no group)
        self.active_tokenizer: str | None = None

    def new_step(self, rng: np.random.Generator, active_mask: np.ndarray | None = None,
                 active_tokenizer: str | None = None) -> None:
        N = len(self.models)
        act = None if active_mask is None else np.asarray(active_mask, bool)
        key = None if act is None else act.tobytes()
        if self.step_pool is None:
            pool = np.arange(N)
        else:
            every = int(self.step_pool.get("redraw_every", 10))
            if self._pool is None or self.n_steps % every == 0 or key != self._pool_key:
                if self.step_pool.get("mode", "random") == "cyclic":
                    self._pool = self._next_cyclic_pool(rng, act)
                else:
                    self._pool = sample_step_pool(self.families, rng, self.step_pool["n_families"],
                                                  self.step_pool["models_per_family"], must_include_mask=act)
                self._pool_key = key
            pool = self._pool
        eps = self.sampler.sample(self.families[pool], self.tokenizers[pool], rng,
                                  None if act is None else act[pool], active_tokenizer)
        if not eps:
            raise RuntimeError("no feasible episodes for this step's model pool")
        used = np.unique(np.concatenate([np.concatenate([e.in_idx, e.out_idx]) for e in eps]))
        remap = np.full(len(pool), -1)
        remap[used] = np.arange(len(used))
        self.rows = pool[used]
        self.episodes = [Episode(remap[e.in_idx], remap[e.out_idx], e.tokenizer_disjoint) for e in eps]
        self.active, self.active_tokenizer = act, active_tokenizer
        self.n_steps += 1

    def _next_cyclic_pool(self, rng: np.random.Generator, act: np.ndarray | None) -> np.ndarray:
        if self._cycle_pos >= len(self._cycle):
            max_size = int(self.step_pool["n_families"]) * int(self.step_pool["models_per_family"])
            self._cycle = partition_step_pools(self.families, rng, max_size)
            self._cycle_pos = 0
            log.info("new step-pool cycle: %d pools, sizes %s, families per pool %s", len(self._cycle),
                     [len(p) for p in self._cycle], [len(set(self.families[p].tolist())) for p in self._cycle])
        pool = self._cycle[self._cycle_pos]
        self._cycle_pos += 1
        if act is not None and act.any() and not act[pool].any():
            pool = np.sort(np.append(pool, rng.choice(np.flatnonzero(act))))
            if not self._warned_fallback:
                self._warned_fallback = True
                log.warning("cyclic step pool had no active surrogate model; added one (pool size %d)", len(pool))
        return pool

    @property
    def step_models(self) -> list[ModelSpec]:
        return [self.models[i] for i in self.rows]

    def extras(self) -> dict[str, Any]:
        """What gradient-based optimizers need (for SearchState.extras).

        active_rows: indices into step_models of the active surrogate group's models."""
        active_rows = (np.arange(0) if self.active is None else np.flatnonzero(self.active[self.rows]))
        return {"episodes": self.episodes, "step_models": self.step_models, "step_rows": self.rows,
                "S_step": self.S[self.rows], "sigma": self.sigma, "readout": self.readout,
                "center": self.center, "weights": self.weights, "active_rows": active_rows, "active_tokenizer": self.active_tokenizer}

    def features(self, prompts: Sequence[bytes]) -> np.ndarray:
        """[N_step, P, d] features of the step's models."""
        return self.source.features(self.step_models, list(prompts))

    def __call__(self, prompts: Sequence[bytes]) -> np.ndarray:
        if not self.episodes:
            raise RuntimeError("call new_step() before scoring")
        Phi = torch.as_tensor(self.features(prompts), dtype=torch.float64)
        with torch.no_grad():
            loss = episode_loss(Phi, self.S[self.rows], self.episodes, self.readout, self.sigma, self.center,
                                self.weights)
        return loss.numpy()


class LofoSelector:
    """Selection loss of one prompt: leave-one-family-out error on all training models.

    Unlike the step loss it always uses the same models and folds, so values of different steps are
    comparable. It is optimistic: the search optimizes the prompt on these families.
    """

    def __init__(self, source: FeatureSource, models: Sequence[ModelSpec], S: np.ndarray, families: Sequence,
                 readout: Readout, sigma: np.ndarray | None, weights: np.ndarray | None = None,
                 center: bool = True):
        self.source, self.models, self.families = source, list(models), np.asarray(families)
        self.S = np.asarray(S, dtype=np.float64)
        self.readout, self.sigma, self.weights, self.center = readout, sigma, weights, center

    def __call__(self, prompt: bytes) -> float:
        Phi = self.source.features(self.models, [prompt])[:, 0, :]
        return lofo_loss(Phi, self.S, self.families, self.readout, self.sigma, self.center, self.weights)
