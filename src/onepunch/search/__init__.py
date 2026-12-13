from __future__ import annotations

from typing import Any, Sequence

from hydra.utils import instantiate
from omegaconf import OmegaConf

from onepunch.search.best_of_n import BestOfN
from onepunch.search.constraints import PromptConstraints, roundtrip_ok
from onepunch.search.gcg import GCG
from onepunch.search.loop import SearchLoop, SearchResult
from onepunch.search.objective import EpisodicObjective, LofoSelector
from onepunch.search.random_swap import RandomSwap
from onepunch.search.surrogates import rotating_schedule

__all__ = ["SearchLoop", "SearchResult", "PromptConstraints", "roundtrip_ok", "RandomSwap", "BestOfN", "GCG",
           "EpisodicObjective", "LofoSelector", "build_optimizer", "build_constraints",
           "build_active_schedule", "rotating_schedule"]


def build_optimizer(cfg) -> Any | None:
    """Instantiate `cfg.search.optimizer` (None for search=none)."""
    return None if cfg.get("optimizer") is None else instantiate(cfg["optimizer"])


def build_constraints(cfg, min_bytes: int, tokenizers: Sequence[Any] = ()) -> PromptConstraints:
    """From `cfg.search.constraints`; min_bytes = d * L_chunk and the tokenizers come from the caller."""
    c = OmegaConf.to_container(cfg["constraints"], resolve=True) if not isinstance(cfg["constraints"], dict) \
        else dict(cfg["constraints"])
    return PromptConstraints(min_bytes=min_bytes, max_bytes=c["max_bytes"], max_tokens=c.get("max_tokens"),
                             tokenizers=tokenizers)


def build_active_schedule(cfg, surrogate_groups: Sequence, tokenizers: Sequence):
    """Rotating surrogate-group schedule from `cfg.search.surrogate` (None if the block is absent/null)."""
    sur = cfg.get("surrogate")
    if not sur:
        return None
    return rotating_schedule(surrogate_groups, tokenizers, list(sur.get("groups") or []) or None,
                             int(sur.get("rotate_every", 10)))
