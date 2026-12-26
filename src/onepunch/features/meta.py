"""Model metadata as readout columns (no forward pass): `meta_small` = log params, instruct flag, base year.

Ported from experiments/e1_metadata_readout.py. All data come from the registry (no network).
    log_params  log of the parameter count (billions)
    instruct    1.0 if the model's lm-eval run used the chat template (registry `chat_template`), else 0.0
    base_year   release date of the FIRST model of the family in the registry, as a fractional year
`AugmentedSource` appends these columns (and optionally removes the chunk mean) to a feature source;
`ScaledTailReadout` z-scores them with the training rows of every fit.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from onepunch.readout.base import FittedReadout, Readout

META_SMALL = ("log_params", "instruct", "base_year")
COLUMNS = META_SMALL


def _year(d) -> float:
    if d is None or (isinstance(d, float) and math.isnan(d)):
        return float("nan")
    d = pd.Timestamp(d).date()
    return d.year + (d - date(d.year, 1, 1)).days / 365.25


def meta_table(reg_df: pd.DataFrame, model_ids: Sequence[str], columns: Sequence[str] = META_SMALL) -> np.ndarray:
    """[N, len(columns)] raw metadata of `model_ids`, from the registry table `reg_df`."""
    unknown = [c for c in columns if c not in COLUMNS]
    if unknown:
        raise ValueError(f"unknown meta column(s) {unknown}; available: {list(COLUMNS)}")
    df = reg_df.drop_duplicates("model_id").set_index("model_id")
    fam_start = reg_df.groupby("family")["release_date"].min()
    rows = []
    for m in model_ids:
        if m not in df.index:
            raise ValueError(f"{m} is not in the registry")
        r = df.loc[m]
        full = {"log_params": math.log(float(r["params_b"])) if r["params_b"] else float("nan"),
                "instruct": float(bool(r["chat_template"])),
                "base_year": _year(fam_start.get(r["family"]))}
        rows.append([full[c] for c in columns])
    out = np.asarray(rows, dtype=np.float64).reshape(len(rows), len(columns))
    bad = ~np.isfinite(out).all(axis=1)
    if bad.any():
        raise ValueError(f"missing metadata for {[m for m, b in zip(model_ids, bad) if b][:5]}")
    return out


class AugmentedSource:
    """FeatureSource wrapper: `shape` (subtract the mean of the d chunk features of each model and prompt)
    and/or appended metadata columns [N, P, d + m]. Metadata come from `table` {model_id: row}.
    Other attributes (pool, cache, ...) are those of the wrapped source."""

    def __init__(self, inner: Any, table: dict[str, np.ndarray] | None = None, shape: bool = False):
        self.inner, self.table, self.shape = inner, dict(table or {}), bool(shape)
        self.m = len(next(iter(self.table.values()))) if self.table else 0
        self.d = inner.d + self.m

    def __getattr__(self, name: str):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def features(self, models: Sequence, prompts: Sequence[bytes]) -> np.ndarray:
        F = np.asarray(self.inner.features(models, prompts), dtype=np.float64)
        if self.shape:
            F = F - F.mean(axis=-1, keepdims=True)
        if self.m:
            M = np.stack([self.table[s.model_id] for s in models])          # [N, m]
            F = np.concatenate([F, np.broadcast_to(M[:, None, :], (F.shape[0], F.shape[1], self.m))], axis=-1)
        return F


class FittedScaledTail(FittedReadout):
    def __init__(self, inner: FittedReadout, scale: torch.Tensor):
        self.inner, self.scale = inner, scale

    def predict(self, Phi: torch.Tensor) -> torch.Tensor:
        return self.inner.predict(Phi.to(self.scale.dtype) / self.scale)

    def state_dict(self) -> dict[str, Any]:
        st = dict(self.inner.state_dict())
        if "W" in st:      # W in raw feature units, so FittedPredictor.predict works unchanged
            st["W"] = st["W"] / self.scale.detach().cpu().unsqueeze(-1)
        return st


class ScaledTailReadout(Readout):
    """Wraps a readout; divides the LAST `m` columns by their std over the rows given to `fit` (the
    training rows; columns arrive centered). Constant columns are left as they are."""

    def __init__(self, base: Readout, m: int):
        self.base, self.m = base, int(m)

    @property
    def closed_form(self) -> bool:  # type: ignore[override]
        return self.base.closed_form

    @property
    def supports_batch(self) -> bool:
        return bool(getattr(self.base, "supports_batch", False))

    @property
    def lambda0(self) -> float:
        return self.base.lambda0

    @lambda0.setter
    def lambda0(self, v: float) -> None:
        self.base.lambda0 = float(v)

    def fit(self, Phi: torch.Tensor, S: torch.Tensor) -> FittedScaledTail:
        Phi = Phi.to(torch.float64)
        scale = torch.ones(Phi.shape[-1], dtype=torch.float64, device=Phi.device)
        if self.m:
            sd = Phi[..., -self.m:].std(dim=-2, unbiased=False).detach()
            if sd.ndim > 1:
                sd = sd[0]       # metadata columns do not depend on the prompt
            scale[-self.m:] = torch.where(sd > 1e-9, sd, torch.ones_like(sd))
        return FittedScaledTail(self.base.fit(Phi / scale, S), scale)
