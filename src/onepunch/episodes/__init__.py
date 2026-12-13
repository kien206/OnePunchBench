from onepunch.episodes.cv import family_folds, select_lambda0
from onepunch.episodes.loss import (benchmark_weights, episode_loss, episode_losses, fit_predict, lofo_loss,
                                    standardize_scales)
from onepunch.episodes.sampler import EpisodeSampler, partition_step_pools, sample_step_pool

__all__ = ["EpisodeSampler", "sample_step_pool", "partition_step_pools", "episode_loss", "episode_losses", "lofo_loss",
           "benchmark_weights", "standardize_scales", "fit_predict", "select_lambda0", "family_folds", "build_step_pool_cfg"]


def build_step_pool_cfg(cfg) -> dict | None:
    """Step-pool settings from the `episodes` config (None -> use all models every step)."""
    if not cfg.get("step_families"):
        return None
    mode = str(cfg.get("step_pool_mode", "random"))
    if mode not in ("random", "cyclic"):
        raise ValueError(f"episodes.step_pool_mode must be 'random' or 'cyclic', got {mode!r}")
    return {"mode": mode, "n_families": int(cfg["step_families"]), "models_per_family": int(cfg["step_models_per_family"]),
            "redraw_every": int(cfg.get("redraw_pool_every", 10))}
