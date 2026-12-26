from __future__ import annotations

from typing import Any

from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from onepunch.readout.base import FittedReadout, Readout
from onepunch.readout.ridge import FittedRidge, RidgeReadout

__all__ = ["Readout", "FittedReadout", "RidgeReadout", "FittedRidge", "build_readout", "meta_columns",
           "lambda0_grid"]


def build_readout(cfg: DictConfig | dict) -> Readout:
    """Instantiate `cfg.readout`; the `cv:` block (lambda0 grid etc.) is not a constructor arg."""
    c = OmegaConf.to_container(OmegaConf.create(cfg) if isinstance(cfg, dict) else cfg, resolve=True)
    c.pop("cv", None)
    for k in ("meta_columns", "zscore_prompt"):   # pipeline switches, not constructor arguments
        c.pop(k, None)
    return instantiate(c)


def meta_columns(cfg: DictConfig | dict) -> list[str]:
    """`readout.meta_columns`: metadata columns appended to the prompt features (default: none)."""
    c: Any = OmegaConf.to_container(OmegaConf.create(cfg) if isinstance(cfg, dict) else cfg, resolve=True)
    return [str(x) for x in (c.get("meta_columns") or [])]


def lambda0_grid(cfg: DictConfig | dict) -> list[float]:
    """The λ0 grid for family-grouped CV from the readout config."""
    c: Any = OmegaConf.to_container(OmegaConf.create(cfg) if isinstance(cfg, dict) else cfg, resolve=True)
    return [float(x) for x in c["cv"]["lambda0_grid"]]
