"""Episodic outer loss: ridge fitted on the inner set, scored on the outer set.

Normalization lives here (not in the readout): features and scores are centered with the
INNER means and scores are divided by sigma, so every readout sees the same inputs.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from onepunch.readout.base import Readout
from onepunch.types import Episode


def standardize_scales(S_train: np.ndarray, standardize: bool = True, eps: float = 1e-8) -> np.ndarray:
    """sigma_k = std of benchmark k over all training models (ones if standardize=False)."""
    S = np.asarray(S_train, dtype=np.float64)
    if not standardize:
        return np.ones(S.shape[1])
    sig = S.std(axis=0)
    return np.where(sig < eps, 1.0, sig)


def benchmark_weights(S_train: np.ndarray, n_items, mode: str | None = "noise") -> np.ndarray:
    """Loss weight w_k of each benchmark, from the training scores only.

    mode None: ones. mode "noise": w_k = 1 - (sampling noise share), clipped to [0, 1]; the noise share
    is mean_M p(1-p)/n_k (binomial variance of the measured score) over the variance of the scores
    across the training models. A benchmark that mostly measures luck counts little.
    """
    S = np.asarray(S_train, dtype=np.float64)
    if mode is None:
        return np.ones(S.shape[1])
    if mode != "noise":
        raise ValueError(f"benchmark_weights must be null or 'noise', got {mode!r}")
    var = S.var(axis=0)
    noise = (S * (1.0 - S) / np.asarray(n_items, dtype=np.float64)).mean(axis=0)
    # constant column: sigma is 1 there and the loss is ~0, so its weight does not matter
    w = np.clip(1.0 - noise / np.where(var > 0, var, np.inf), 0.0, 1.0)
    if not w.any():
        raise ValueError("every benchmark is sampling noise on the training models (all weights are 0)")
    return w


def weighted_mean(err2, weights=None):
    """Mean of squared errors [..., N, K] over models and benchmarks, benchmarks weighted (None: equal)."""
    if weights is None:
        return err2.mean((-2, -1))
    w = torch.as_tensor(np.asarray(weights, dtype=np.float64))
    return (err2 * w).sum(-1).mean(-1) / w.sum()


def _t(x) -> torch.Tensor:
    return torch.as_tensor(x).to(torch.float64) if not isinstance(x, torch.Tensor) else x.to(torch.float64)


def fit_predict(Phi_in: torch.Tensor, S_in: torch.Tensor, Phi_out: torch.Tensor, readout: Readout,
                sigma=None, center: bool = True) -> torch.Tensor:
    """Fit on (Phi_in, S_in), predict Phi_out; return predictions in RAW score units.

    Phi_in [..., N_in, d] (optional leading prompt dim), S_in [N_in, K], Phi_out [..., N_out, d].
    Centering with inner means and sigma scaling are applied internally and undone on output.
    """
    Phi_in, S_in, Phi_out = _t(Phi_in), _t(S_in), _t(Phi_out)
    if Phi_in.ndim == 3 and not getattr(readout, "supports_batch", False):
        return torch.stack([fit_predict(Phi_in[i], S_in, Phi_out[i], readout, sigma, center)
                            for i in range(Phi_in.shape[0])])
    sig = torch.ones(S_in.shape[1], dtype=torch.float64) if sigma is None else _t(sigma)
    if center:
        mu_f, mu_s = Phi_in.mean(-2, keepdim=True), S_in.mean(0)
    else:
        mu_f, mu_s = torch.zeros_like(Phi_in[..., :1, :]), torch.zeros_like(S_in[0])
    fitted = readout.fit(Phi_in - mu_f, (S_in - mu_s) / sig)
    return mu_s + fitted.predict(Phi_out - mu_f) * sig


def _split_loss(Phi_in, S_in, Phi_out, S_out, readout, sigma, center, weights=None) -> torch.Tensor:
    """||(pred - S_out)/sigma||_F^2 / (N_out K), benchmarks weighted; [...,] over the leading prompt dim."""
    S_out = _t(S_out)
    pred = fit_predict(Phi_in, S_in, Phi_out, readout, sigma, center)
    sig = 1.0 if sigma is None else _t(sigma)
    return weighted_mean(((pred - S_out) / sig) ** 2, weights)


def episode_losses(Phi, S, episodes: Sequence[Episode], readout: Readout, sigma=None,
                   center: bool = True, weights=None) -> torch.Tensor:
    """Per-episode outer losses l_e.

    Phi: [N, d] -> returns [E];  Phi: [N, P, d] (P prompts) -> returns [E, P].
    weights: [K] benchmark weights of the outer loss (None: equal). The readout fit is not weighted.
    Gradients flow through centering and the readout fit back to Phi.
    """
    Phi, S = _t(Phi), _t(S)
    if Phi.ndim == 3:
        Phi = Phi.permute(1, 0, 2)  # [P, N, d]
    out = []
    for ep in episodes:
        i, o = torch.as_tensor(ep.in_idx), torch.as_tensor(ep.out_idx)
        out.append(_split_loss(Phi[..., i, :], S[i], Phi[..., o, :], S[o], readout, sigma, center, weights))
    return torch.stack(out)


def episode_loss(Phi, S, episodes: Sequence[Episode], readout: Readout, sigma=None,
                 center: bool = True, weights=None) -> torch.Tensor:
    """Mean over episodes of l_e: scalar for Phi [N, d], [P] for Phi [N, P, d]."""
    return episode_losses(Phi, S, episodes, readout, sigma, center, weights).mean(0)


def lofo_loss(Phi, S, families: Sequence, readout: Readout, sigma=None, center: bool = True,
              weights=None) -> float:
    """Leave-one-family-out loss of one prompt on the training models (no grad, unclipped).

    Each family is predicted by the readout fitted on all other families; the squared errors are then
    averaged over all models. Phi [N, d], S [N, K]. Same units, sigma and weights as the episodic loss.
    """
    Phi, S = _t(Phi), _t(S)
    fam = np.asarray(families)
    sig = 1.0 if sigma is None else _t(sigma)
    err2 = torch.empty_like(S)
    with torch.no_grad():
        for f in sorted(set(fam.tolist())):
            te, tr = torch.as_tensor(fam == f), torch.as_tensor(fam != f)
            pred = fit_predict(Phi[tr], S[tr], Phi[te], readout, sigma, center)
            err2[te] = ((pred - S[te]) / sig) ** 2
    return float(weighted_mean(err2, weights))
