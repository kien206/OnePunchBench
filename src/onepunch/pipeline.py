"""Training and inference, behind the entry points train.py and predict.py.

Training = prompt search (configs/search) on episodes of the training families, then one
final readout fit (formulation, Algorithm 1). It writes an artifact directory:

    <run>/artifact/prompt.txt       p* as raw bytes
                   predictor.npz    W*, feature means f_bar, score means s_bar, sigma, meta (d, p0, dtype, ...)
                   config.yaml      resolved config of the training run
                   train_models.txt models the readout was fitted on

Inference needs only the artifact: score p* once per model, chunk, center, apply W*.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from onepunch.data.registry import Registry, atomic_write, select_pool
from onepunch.data.scores import ScoreTable
from onepunch.episodes import (EpisodeSampler, benchmark_weights, build_step_pool_cfg, select_lambda0,
                               standardize_scales)
from onepunch.eval.bootstrap import family_bootstrap
from onepunch.eval.baselines import baseline_metrics
from onepunch.eval.lofo import FittedPredictor, fit_predictor, lofo_predict
from onepunch.eval.metrics import mean_pearson, mean_spearman, standardized_mse, summarize
from onepunch.features import build_feature_source
from onepunch.features.hf_backend import load_tokenizer
from onepunch.features.meta import AugmentedSource, ScaledTailReadout, meta_table
from onepunch.readout import build_readout, lambda0_grid, meta_columns
from onepunch.readout.ridge import RidgeReadout
from onepunch.search import (GCG, EpisodicObjective, LofoSelector, SearchLoop, build_active_schedule,
                             build_constraints, build_optimizer)
from onepunch.types import FeatureSource, ModelSpec
from onepunch.utils.experiment import Population, load_population, load_prompt, split_holdout, start_run

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- artifact

def save_artifact(out: Path, prompt: bytes, predictor: FittedPredictor, cfg: DictConfig,
                  train_models: Sequence[str]) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompt.txt").write_bytes(prompt)
    predictor.save(out / "predictor.npz")
    OmegaConf.save(cfg, out / "config.yaml", resolve=True)
    (out / "train_models.txt").write_text("\n".join(train_models) + "\n")
    return out


def load_artifact(path: str | Path) -> tuple[bytes, FittedPredictor]:
    path = Path(path)
    return (path / "prompt.txt").read_bytes(), FittedPredictor.load(path / "predictor.npz")


def _feature_cfg_from_meta(cfg: DictConfig, meta: dict[str, Any]) -> DictConfig:
    """Copy of cfg whose features/backend settings match the ones the artifact was trained with."""
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    if "features_cfg" in meta:   # the whole `features` group the artifact was trained with
        cfg.features = OmegaConf.create(meta["features_cfg"])
    else:                        # artifacts from before features._target_ existed
        cfg.features.d = int(meta["d"])
        cfg.features.prefix = meta["prefix"]
        cfg.features.l_chunk = int(meta.get("l_chunk", cfg.features.l_chunk))
    cfg.backend.dtype = meta.get("dtype", cfg.backend.dtype)
    return cfg


# --------------------------------------------------------------------------- evaluation

def prediction_metrics(pred: np.ndarray, pop: Population, sigma: np.ndarray, n_boot: int,
                       rng: np.random.Generator) -> dict[str, float]:
    """summarize() (spearman, pearson, rmse, mae, ...) + `loss` in search units + family-bootstrap CIs."""
    metrics = summarize(pred, pop.S, pop.families, pop.benchmarks)
    metrics["loss"] = standardized_mse(pred, pop.S, sigma)
    if len(set(pop.families)) > 1:
        for name, fn in (("spearman", mean_spearman), ("pearson", mean_pearson)):
            _, lo, hi = family_bootstrap(fn, pred, pop.S, pop.families, n_boot=n_boot, rng=rng)
            metrics.update({f"{name}/mean_ci_lo": lo, f"{name}/mean_ci_hi": hi})
    metrics["n_models"], metrics["n_families"] = len(pop), len(set(pop.families))
    return metrics


def _log_split(name: str, m: dict[str, float]) -> None:
    log.info("eval %-10s n=%-4d mae=%.2f rmse=%.2f spearman=%.3f pearson=%.3f loss=%.3f", name,
             int(m["n_models"]), m["mae/mean"], m["rmse/mean"], m["spearman/mean"], m["pearson/mean"], m["loss"])


def evaluate(predictor: FittedPredictor, extractor: FeatureSource, pop: Population, prompt: bytes,
             n_boot: int, rng: np.random.Generator) -> tuple[dict[str, float], np.ndarray, Population]:
    """Metrics of the predictor on `pop` (which has ground truth); returns (metrics, predictions, scored).

    Models the backend cannot load (e.g. custom code without trust_remote_code) are skipped and
    counted in `n_failed`; metrics and `scored` cover the remaining models. `loss` is in the units
    of the search loss (squared error / training sigma)."""
    rows, ok = [], []
    for i, spec in enumerate(pop.specs):
        try:
            rows.append(extractor.features([spec], [prompt])[0, 0])
            ok.append(i)
        except Exception as e:
            log.error("skipping %s: %s: %s", spec.model_id, type(e).__name__, str(e).splitlines()[0][:200])
    n_failed = len(pop) - len(ok)
    pop = pop.subset(np.isin(np.arange(len(pop)), ok))
    if len(pop) == 0:
        raise RuntimeError("no model of this split could be scored")
    pred = predictor.predict(np.stack(rows))
    metrics = prediction_metrics(pred, pop, predictor.sigma, n_boot, rng)
    metrics["n_failed"] = n_failed
    return metrics, pred, pop


# --------------------------------------------------------------------------- training

def write_search_checkpoint(out: Path, state: dict[str, Any]) -> None:
    """<run>/checkpoint/: the search so far (SearchLoop checkpoint hook, after every selection check).

    best_prompt.txt (lowest selection loss so far), current_prompt.txt, history.json (same format as the
    final <run>/history.json) and state.json. Every file is replaced atomically. To use a stopped run:
    train.init_prompt=<run>/checkpoint/best_prompt.txt (search=none: readout + evaluation only)."""
    ck = Path(out) / "checkpoint"
    atomic_write(ck / "best_prompt.txt", lambda t: t.write_bytes(state["best_prompt"]))
    atomic_write(ck / "current_prompt.txt", lambda t: t.write_bytes(state["current_prompt"]))
    init = state["init_select_loss"]
    hist = ([] if math.isnan(init) else [{"step": -1, "select_loss": init}]) + list(state["history"])
    atomic_write(ck / "history.json", lambda t: t.write_text(json.dumps(hist, indent=1, default=float)))
    checks = [(r["select_loss"], r["step"] + 1) for r in state["history"] if "select_loss" in r]
    best_at = min([(init, 0)] + checks)[1] if checks or not math.isnan(init) else None
    info = {"steps_done": state["steps_done"], "finished": state["finished"],
            "best_select_loss": state["best_select_loss"], "best_at_step": best_at,
            "init_select_loss": init, "stall": state["stall"], "wall_time_s": round(state["wall_time"], 1),
            "best_prompt_bytes": len(state["best_prompt"]),
            "prompt_changed": state["best_prompt"] != state.get("init_prompt")}
    atomic_write(ck / "state.json", lambda t: t.write_text(json.dumps(info, indent=1, default=float)))


def write_metrics(out: Path, summary: dict[str, Any], complete: bool) -> None:
    """<run>/metrics.json, replaced atomically. Written after the training metrics, after each evaluation
    split and at the end, so a run killed in the evaluation keeps the splits it finished.
    `metrics_complete` is false until the last write (all splits and the baselines are in)."""
    summary["metrics_complete"] = complete
    atomic_write(Path(out) / "metrics.json", lambda t: t.write_text(json.dumps(summary, indent=1, default=float)))


def write_predictions(out: Path, split: str, pop: Population, preds: dict[str, np.ndarray]) -> Path:
    """<run>/predictions/<split>.csv, replaced atomically: one row per (model, predictor).

    Columns: model_id, family, lineage, predictor, pred/<bench>..., true/<bench>.... `preds` maps a
    predictor name (prompt, mean, log_params) to its [N, K] scores, aligned with `pop`."""
    frames = []
    for name, pred in preds.items():
        pred = np.clip(np.asarray(pred, dtype=float), 0.0, 1.0)
        df = pd.DataFrame({"model_id": pop.model_ids, "family": list(pop.families),
                           "lineage": list(pop.lineages), "predictor": name})
        for k, b in enumerate(pop.benchmarks):
            df[f"pred/{b}"] = pred[:, k]
        for k, b in enumerate(pop.benchmarks):
            df[f"true/{b}"] = pop.S[:, k]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    path = Path(out) / "predictions" / f"{split}.csv"
    atomic_write(path, lambda t: df.to_csv(t, index=False))
    return path


def _shrink_model_pool(source: FeatureSource, capacity_gb: float) -> None:
    """Lower the host-RAM budget of the source's model pool (if it has one) before the evaluation."""
    pool = getattr(source, "pool", None)
    if pool is not None and hasattr(pool, "set_capacity"):
        pool.set_capacity(capacity_gb)


def select_group_labels(pop: Population, mode: str) -> np.ndarray:
    """Labels of the held-out groups of the selection (LOFO selector, lambda0 CV, train_lofo):
    `family` (default) or `lineage` (stricter: families of one pretraining line stay together)."""
    if mode == "family":
        return np.asarray(pop.families)
    if mode == "lineage":
        return np.asarray(pop.lineages).astype(str)
    raise SystemExit(f"train.select_groups must be 'family' or 'lineage', got {mode!r}")


def _cv_lambda0(readout, extractor: FeatureSource, pop: Population, prompt: bytes, grid,
                groups: Sequence | None = None) -> float:
    """Set readout.lambda0 by grouped CV (groups: default the families); returns the held-out-group loss
    at that lambda0."""
    if not hasattr(readout, "lambda0"):
        return math.nan
    Phi = extractor.features(pop.specs, [prompt])[:, 0]
    factory = RidgeReadout
    if isinstance(readout, ScaledTailReadout):   # same column scaling as the final readout
        factory = lambda lambda0: ScaledTailReadout(RidgeReadout(lambda0=lambda0), readout.m)  # noqa: E731
    readout.lambda0, table = select_lambda0(Phi, pop.S, pop.families if groups is None else groups, grid,
                                            readout_factory=factory)
    log.info("lambda0 = %g (CV mse: %s)", readout.lambda0, {k: round(v, 4) for k, v in table.items()})
    return table[readout.lambda0]


def train(cfg: DictConfig) -> Path:
    """Search p* and fit W*; returns the artifact directory."""
    run = start_run(cfg, "train")
    t, roles = cfg.train, cfg.roles
    pop = load_population(cfg)
    tr = pop.where(roles.train)
    xf: Population | None = None
    holdout = [str(x) for x in (t.get("holdout_lineages") or [])]
    if holdout:   # cross-fit fold: these lineages take no part in search, readout or lambda0 CV
        tr, xf = split_holdout(tr, holdout)
        log.info("crossfit: held out lineages %s: %d models (%d families); kept %d models",
                 holdout, len(xf), len(set(xf.families)), len(tr))
    if len(set(tr.families)) < 2:
        raise SystemExit(f"need >= 2 training families, got {len(set(tr.families))} (pool={cfg.pool})")
    log.info("train: %d models / %d families", len(tr), len(set(tr.families)))

    init = load_prompt(cfg, t.init_prompt)
    persistent = build_feature_source(cfg)                # named prompts -> disk cache
    source = build_feature_source(cfg, persist=False,     # search candidates -> memory only;
                                  share_with=persistent)  # one model pool = one RAM budget
    readout, grid = build_readout(cfg.readout), lambda0_grid(cfg.readout)
    # Optional readout-side switches (all off by default = the unchanged pipeline)
    mcols, shape = meta_columns(cfg.readout), bool(cfg.features.get("shape", False))
    meta_all: dict[str, np.ndarray] = {}
    zscore = bool(OmegaConf.to_container(cfg.readout, resolve=True).get("zscore_prompt", False))
    if mcols or shape or zscore:
        if cfg.search.get("optimizer") is not None:
            raise SystemExit("readout.meta_columns / features.shape / readout.zscore_prompt work with search=none only")
        if mcols:
            tab = meta_table(Registry.load(cfg.paths.registry).df, pop.model_ids, mcols)
            meta_all = {mid: row for mid, row in zip(pop.model_ids, tab)}
        persistent = AugmentedSource(persistent, meta_all, shape)
        if mcols or zscore:   # z-score the metadata (and the prompt columns if zscore_prompt) on training rows
            readout = ScaledTailReadout(readout, len(mcols) + (int(persistent.inner.d) if zscore else 0))
        log.info("readout switches: meta_columns=%s shape=%s zscore_prompt=%s", mcols, shape, zscore)
    groups = select_group_labels(tr, str(t.get("select_groups", "family")))
    if str(t.get("select_groups", "family")) != "family":
        log.info("selection groups: %s (%d groups)", t.select_groups, len(set(groups.tolist())))
    lofo = _cv_lambda0(readout, persistent, tr, init, grid, groups) if t.cv_lambda0 else math.nan
    sigma = standardize_scales(tr.S, bool(cfg.episodes.standardize))

    optimizer = build_optimizer(cfg.search)
    history: list[dict] = []
    init_sel = math.nan
    summary: dict[str, Any] = {"n_train_models": len(tr), "n_train_families": len(set(tr.families)),
                               "lambda0/init": getattr(readout, "lambda0", None)}
    if holdout:
        summary.update({"crossfit/holdout_lineages": holdout, "n_xfit_models": len(xf)})
    if optimizer is None:
        log.info("search=none: fixed-prompt training (readout only)")
        best = init
    else:
        weights = benchmark_weights(tr.S, tr.n_items, cfg.episodes.get("benchmark_weights"))
        log.info("benchmark weights of the search loss: %s",
                 {b: round(float(w), 3) for b, w in zip(tr.benchmarks, weights)})
        summary.update({f"search/benchmark_weight/{b}": float(w) for b, w in zip(tr.benchmarks, weights)})
        objective = EpisodicObjective(source, tr.specs, tr.S, tr.families, tr.tokenizers,
                                      EpisodeSampler.from_cfg(cfg.episodes), readout, sigma,
                                      step_pool=build_step_pool_cfg(cfg.episodes), weights=weights)
        selector = LofoSelector(source, tr.specs, tr.S, groups, readout, sigma, weights)
        reps = {tok: s for tok, s in zip(pop.tokenizers, pop.specs)}   # one model per tokenizer
        constraints = build_constraints(cfg.search, int(cfg.features.d) * int(cfg.features.get("l_chunk", 0)),
                                        [load_tokenizer(s) for s in reps.values()])
        schedule = build_active_schedule(cfg.search, tr.surrogate_groups, tr.tokenizers)
        if schedule is None and isinstance(optimizer, GCG):
            raise SystemExit("search=gcg needs search.surrogate.groups (surrogate groups that give gradients)")
        if schedule is not None:
            summary["search/surrogate_groups"] = list(schedule.groups)
        loop = SearchLoop(optimizer, objective, selector, constraints, logger=run.logger, active_schedule=schedule,
                          checkpoint=lambda st: write_search_checkpoint(run.out_dir, {**st, "init_prompt": init}),
                          **OmegaConf.to_container(cfg.search.loop, resolve=True))
        result = loop.run(init, run.rng)
        best, history, init_sel = result.best_prompt, result.history, result.init_select_loss
        summary.update({"select/init_loss": init_sel, "select/best_loss": result.best_select_loss,
                        "train/best_step_loss": result.best_step_loss, "stopped_early": len(history) < loop.steps})
        if t.cv_lambda0:   # formulation: lambda0 re-selected for p*
            lofo = _cv_lambda0(readout, persistent, tr, best, grid, groups)

    Phi = persistent.features(tr.specs, [best])[:, 0]
    meta = {"d": int(persistent.d), "features_cfg": OmegaConf.to_container(cfg.features, resolve=True),
            "prefix": str(cfg.features.get("prefix", "")), "l_chunk": int(cfg.features.get("l_chunk", 0)),
            "dtype": cfg.backend.dtype, "benchmarks": tr.benchmarks, "readout": cfg.readout.get("_target_"),
            "lambda0": getattr(readout, "lambda0", None), "meta_columns": mcols, "shape": shape, "zscore_prompt": zscore,
            "score_sources": list(cfg.scores.sources)}
    predictor = fit_predictor(Phi, tr.S, readout, bool(cfg.episodes.standardize), meta=meta)
    art = save_artifact(run.out_dir / "artifact", best, predictor, cfg, tr.model_ids)
    init_rec = [] if math.isnan(init_sel) else [{"step": -1, "select_loss": init_sel}]  # step -1: initial prompt
    (run.out_dir / "history.json").write_text(json.dumps(init_rec + history, indent=1, default=float))

    summary.update({"prompt_changed": best != init, "steps_run": len(history),
                    "lambda0/final": getattr(readout, "lambda0", None), "train/lofo_loss": lofo})
    # training metrics: in-sample fit of the final readout, and leave-one-family-out predictions
    standardize = bool(cfg.episodes.standardize)
    prompt_preds: dict[str, tuple[Population, np.ndarray]] = {}   # split -> (scored models, prompt predictions)
    for name, pred in (("train", predictor.predict(Phi)),
                       ("train_lofo", lofo_predict(Phi, tr.S, groups, readout, standardize))):
        prompt_preds[name] = (tr, pred)
        write_predictions(run.out_dir, name, tr, {"prompt": pred})
        metrics = prediction_metrics(pred, tr, predictor.sigma, int(t.n_boot), run.rng)
        metrics["n_failed"] = 0
        summary.update({f"eval/{name}/{k}": v for k, v in metrics.items()})
        _log_split(name, metrics)
    write_metrics(run.out_dir, summary, complete=False)
    # Each evaluation model is used once: the search's full model pool gives no speed here, but its host
    # copies plus the float32 load of a large model (testS) can exceed the RAM (a run was killed this way).
    _shrink_model_pool(persistent, float(t.get("eval_pool_ram_gb", 0) or 0))
    scored: dict[str, Population] = {"train": tr}   # per split, the models the prompt predictor was scored on
    eval_splits: list[tuple[str, Population]] = [("xfit", xf)] if xf is not None else []
    eval_splits += [(split, pop.where([split])) for split in dict.fromkeys(roles.eval or [])]
    for split, ev in eval_splits:
        if len(ev) == 0:
            continue
        try:
            metrics, pred, scored[split] = evaluate(predictor, persistent, ev, best, int(t.n_boot), run.rng)
        except Exception as e:  # e.g. an architecture the backend cannot load yet; the artifact is saved
            log.error("eval %s failed (%s: %s); skipping this split", split, type(e).__name__, e)
            summary[f"eval/{split}/error"] = f"{type(e).__name__}: {e}"
            write_metrics(run.out_dir, summary, complete=False)
            continue
        summary.update({f"eval/{split}/{k}": v for k, v in metrics.items()})
        _log_split(split, metrics)
        prompt_preds[split] = (scored[split], pred)
        write_predictions(run.out_dir, split, scored[split], {"prompt": pred})
        write_metrics(run.out_dir, summary, complete=False)
    if t.get("baselines"):   # prompt-free reference points on the same models
        base_preds: dict[str, dict[str, np.ndarray]] = {}
        base = baseline_metrics(list(t.baselines), tr, scored, lambda: build_readout(cfg.readout), grid,
                                standardize, out_preds=base_preds, groups=groups,
                                meta_fn=lambda p: meta_table(Registry.load(cfg.paths.registry).df, p.model_ids))
        for split, (sp, pred) in prompt_preds.items():   # rewrite the CSVs with the baseline rows added
            if all(split in bp for bp in base_preds.values()):
                allp = {"prompt": pred, **{n: bp[split] for n, bp in base_preds.items()}}
                write_predictions(run.out_dir, split, sp, allp)
        summary.update(base)
        for name in t.baselines:
            log.info("baseline %-10s train lofo=%.3f  %s", name, base[f"baseline/{name}/train/lofo_loss"],
                     "  ".join(f"{s} mae={base[f'baseline/{name}/{s}/mae']:.2f} "
                               f"pearson={base[f'baseline/{name}/{s}/pearson']:.3f}"
                               for s in ["train_lofo", *scored]))
    write_metrics(run.out_dir, summary, complete=True)
    run.logger.summary(summary)
    run.logger.log_artifact("onepunch_artifact", "model", [art / f for f in
                            ("prompt.txt", "predictor.npz", "config.yaml", "train_models.txt")])
    run.logger.finish()
    log.info("artifact: %s", art)
    return art


# --------------------------------------------------------------------------- inference

def _resolve_specs(cfg: DictConfig) -> list[ModelSpec]:
    reg = Registry.load(cfg.paths.registry)
    p = cfg.predict
    if p.model_ids:
        known = set(reg.model_ids())
        return [reg.spec(m) if m in known else ModelSpec(model_id=m) for m in p.model_ids]
    pool = select_pool(reg, cfg.pool)
    if p.splits:
        pool = pool.filter(split=list(p.splits))
    return pool.specs()


def predict(cfg: DictConfig) -> pd.DataFrame:
    """Predict all K scores for the requested models; adds ground truth and metrics where known."""
    if not cfg.predict.artifact:
        raise SystemExit("set predict.artifact=<run dir>/artifact")
    run = start_run(cfg, "predict")
    prompt, predictor = load_artifact(cfg.predict.artifact)
    meta = predictor.meta
    if meta.get("meta_columns") or meta.get("shape") or meta.get("zscore_prompt"):
        raise SystemExit("this artifact used readout.meta_columns / features.shape; predict.py does not support it")
    extractor = build_feature_source(_feature_cfg_from_meta(cfg, meta))
    specs = _resolve_specs(cfg)
    specs = [dataclasses.replace(s, dtype=meta.get("dtype") or s.dtype) for s in specs]

    Phi = extractor.features(specs, [prompt])[:, 0]
    pred = predictor.predict(Phi)
    benches = meta["benchmarks"]
    df = pd.DataFrame(pred, columns=benches)
    df.insert(0, "model_id", [s.model_id for s in specs])

    S, mask = ScoreTable.load(cfg.paths.scores).matrix(df["model_id"].tolist(), benches,
                                                       sources=tuple(cfg.scores.sources),
                                                       protocol_version=cfg.scores.protocol_version)
    for k, b in enumerate(benches):
        df[f"true/{b}"] = S[:, k]
    full = mask.all(axis=1)
    if full.sum() >= 3:
        fams = np.array([s.family or s.model_id for s in specs])[full]
        metrics = summarize(pred[full], S[full], fams, benches)
        (run.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
        run.logger.summary(metrics)
        log.info("ground truth for %d models: mae=%.2f rmse=%.2f spearman=%.3f pearson=%.3f", int(full.sum()),
                 metrics["mae/mean"], metrics["rmse/mean"], metrics["spearman/mean"], metrics["pearson/mean"])
    df.to_csv(run.out_dir / "predictions.csv", index=False)
    run.logger.log_table("predict/predictions", list(df.columns), df.itertuples(index=False))
    run.logger.finish()
    log.info("predictions: %s", run.out_dir / "predictions.csv")
    return df
