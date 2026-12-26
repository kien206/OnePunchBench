"""Prompt-free reference points, reported next to the prompt's metrics in every training run.

    mean        predict the training-set mean score for every model
    log_params  ridge on log(parameter count) (features.params.ParamFeatures)
    meta_small  ridge on log params, instruct flag, base release year (features.meta; columns z-scored on the
                training rows of each fit). Needs `meta_fn`.

A prompt is only useful if its features beat these on held-out families (`train/lofo_loss`,
`train_lofo/*`) and on the evaluation splits. Losses are in the units of the search loss: squared error
divided by the training sigma, averaged over models and benchmarks.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import numpy as np

from onepunch.episodes import family_folds, select_lambda0, standardize_scales
from onepunch.eval.lofo import fit_predictor, lofo_predict
from onepunch.eval.metrics import split_metrics
from onepunch.features.meta import ScaledTailReadout
from onepunch.features.params import ParamFeatures
from onepunch.readout.base import Readout
from onepunch.readout.ridge import RidgeReadout

BASELINES = ("mean", "log_params", "meta_small")


def _mean_lofo_loss(S: np.ndarray, families: np.ndarray) -> float:
    """Held-out-family loss of predicting the mean of the other families (same folds as select_lambda0)."""
    sig = standardize_scales(S)
    sse, cnt = 0.0, 0
    for te in family_folds(families):
        err = (S[te] - S[~te].mean(0)) / sig
        sse, cnt = sse + float((err ** 2).sum()), cnt + err.size
    return sse / cnt


def baseline_metrics(names: Sequence[str], train: Any, splits: Mapping[str, Any],
                     make_readout: Callable[[], Readout], grid: Sequence[float],
                     standardize: bool = True, out_preds: dict | None = None,
                     groups: Sequence | None = None, meta_fn: Callable[[Any], np.ndarray] | None = None) -> dict[str, float]:
    """Flat dict `baseline/<name>/train/lofo_loss` and `baseline/<name>/<split>/{loss,mae,rmse,spearman,pearson}`
    for every split in `splits` plus `train_lofo` (leave-one-family-out predictions on `train`).

    train / splits values: populations with `.specs`, `.S`, `.families` (utils.experiment.Population).
    make_readout: a fresh readout of the run's config; its lambda0 is chosen by family-grouped CV.
    out_preds: if given, filled with `out_preds[name][split] = predictions [N, K]` (incl. `train_lofo`).
    groups: [N_train] labels of the held-out groups for lambda0 CV and `train_lofo` (default: families).
    meta_fn: population -> [N, 3] raw `meta_small` columns (required by the `meta_small` baseline).
    """
    unknown = [n for n in names if n not in BASELINES]
    if unknown:
        raise ValueError(f"unknown baseline(s) {unknown}; available: {list(BASELINES)}")
    sigma = standardize_scales(train.S, standardize)
    out: dict[str, float] = {}
    for name in names:
        fam = np.asarray(train.families if groups is None else groups)
        if name == "mean":
            s_bar = train.S.mean(0)
            predict = lambda p, s_bar=s_bar: np.tile(s_bar, (len(p.specs), 1))  # noqa: E731
            lofo = _mean_lofo_loss(train.S, fam)
            lofo_pred = np.empty_like(train.S, dtype=np.float64)
            for f in set(fam.tolist()):
                lofo_pred[fam == f] = train.S[fam != f].mean(0)
        else:
            if name == "meta_small":
                if meta_fn is None:
                    raise ValueError("baseline meta_small needs meta_fn (population -> metadata columns)")
                phi = lambda p: np.asarray(meta_fn(p), dtype=np.float64)  # noqa: E731
                m = phi(train).shape[1]
                wrap = lambda r, m=m: ScaledTailReadout(r, m)  # noqa: E731
                factory = lambda lambda0, wrap=wrap: wrap(RidgeReadout(lambda0=lambda0))  # noqa: E731
            else:
                src = ParamFeatures(["log_params"])
                phi = lambda p, src=src: src.features(p.specs, [b""])[:, 0]  # noqa: E731
                wrap, factory = (lambda r: r), RidgeReadout
            lam, table = select_lambda0(phi(train), train.S, fam, grid, readout_factory=factory)
            readout = wrap(make_readout())
            if hasattr(readout, "lambda0"):
                readout.lambda0 = lam
            fitted = fit_predictor(phi(train), train.S, readout, standardize)
            predict = lambda p, f=fitted, phi=phi: f.predict(phi(p))  # noqa: E731
            lofo = table[lam]
            lofo_pred = lofo_predict(phi(train), train.S, fam, readout, standardize)
        out[f"baseline/{name}/train/lofo_loss"] = lofo
        preds = {split: (predict(pop), pop.S) for split, pop in splits.items()}
        preds["train_lofo"] = (lofo_pred, train.S)
        if out_preds is not None:
            out_preds[name] = {split: np.asarray(pred) for split, (pred, _) in preds.items()}
        for split, (pred, S) in preds.items():
            out.update({f"baseline/{name}/{split}/{k}": v for k, v in split_metrics(pred, S, sigma).items()})
    return out
