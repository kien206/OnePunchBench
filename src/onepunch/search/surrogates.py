"""Rotating surrogate groups (formulation: Rotating surrogate groups): which tokenizer gives gradients."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Sequence

import numpy as np

log = logging.getLogger(__name__)


def rotating_schedule(surrogate_groups: Sequence, tokenizers: Sequence, groups: Sequence[str] | None = None,
                      rotate_every: int = 10):
    """`SearchLoop.active_schedule`: step -> (active mask over the training models, active tokenizer).

    surrogate_groups / tokenizers are aligned with the training models ("" = no group). `groups`
    lists the groups to rotate through (None: every group present). The active group changes every
    `rotate_every` steps; keep it equal to `episodes.redraw_pool_every`, since a new active group
    redraws the step model pool. The returned callable has a `groups` attribute.
    """
    sg = np.asarray([g if isinstance(g, str) else "" for g in surrogate_groups], dtype=object)
    tok = np.asarray(tokenizers)
    present = [g for g in dict.fromkeys(sg.tolist()) if g]
    wanted = list(groups) if groups else sorted(present)
    missing = [g for g in wanted if g not in present]
    if missing:
        log.warning("surrogate groups %s have no training models; skipped", missing)
    keep = [g for g in wanted if g in present]
    if not keep:
        raise ValueError(f"no training model belongs to the surrogate groups {wanted} (present: {present})")
    masks = [sg == g for g in keep]
    toks = []
    for g, m in zip(keep, masks):
        counts = Counter(tok[m].tolist())
        if len(counts) > 1:
            log.warning("surrogate group %s has %d tokenizers; using the most common", g, len(counts))
        toks.append(counts.most_common(1)[0][0])
    every = max(1, int(rotate_every))

    def schedule(step: int) -> tuple[np.ndarray, str]:
        r = (step // every) % len(keep)
        return masks[r] & (tok == toks[r]), toks[r]

    schedule.groups = keep  # type: ignore[attr-defined]
    log.info("surrogate groups: %s, rotating every %d steps", keep, every)
    return schedule
