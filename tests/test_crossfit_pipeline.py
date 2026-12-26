"""Cross-fit support: holdout split, Population.lineages, prediction CSVs, baseline out_preds."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

import onepunch.pipeline as pipeline
from onepunch.eval import baseline_metrics
from onepunch.pipeline import write_predictions
from onepunch.readout import RidgeReadout
from onepunch.utils.experiment import Population, split_holdout

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")
GRID = [1e-3, 1e-2, 1e-1]


def _cfg(*overrides):
    with initialize_config_dir(config_dir=CONFIGS, version_base="1.3"):
        return compose("config", overrides=list(overrides))


def _pop(population, lineages=None) -> Population:
    n = len(population.specs)
    return Population(
        specs=population.specs, families=population.families, tokenizers=population.tokenizers,
        splits=np.array(["train"] * n), params_b=np.array([s.params_b for s in population.specs]),
        S=population.S, benchmarks=population.benchmarks, n_items=np.full(len(population.benchmarks), 100.0),
        lineages=lineages)


def test_lineages_default_to_families(population):
    pop = _pop(population)
    assert list(pop.lineages) == list(pop.families)
    lin = np.array(["labA" if f in ("fam0", "fam1") else f for f in population.families], dtype=object)
    assert list(_pop(population, lin).lineages[:10]) == ["labA"] * 10


def test_lineages_aligned_through_subset_and_where(population):
    lin = np.array([f"L{i % 3}" for i in range(len(population.specs))], dtype=object)
    pop = _pop(population, lin)
    mask = np.arange(len(pop)) % 2 == 0
    sub = pop.subset(mask)
    assert list(sub.lineages) == list(lin[mask]) and len(sub.lineages) == len(sub)
    assert list(pop.where(["train"]).lineages) == list(lin)
    assert len(pop.where(["nothing"]).lineages) == 0


def test_split_holdout(population):
    lin = np.array(["labA" if f in ("fam0", "fam1") else f for f in population.families], dtype=object)
    pop = _pop(population, lin)
    kept, xf = split_holdout(pop, ["labA"])
    assert len(xf) == 10 and len(kept) == len(pop) - 10
    assert set(xf.model_ids) | set(kept.model_ids) == set(pop.model_ids)
    assert not set(xf.model_ids) & set(kept.model_ids)
    assert set(xf.lineages) == {"labA"} and "labA" not in set(kept.lineages)


def test_split_holdout_unknown_lineage_lists_present(population):
    with pytest.raises(SystemExit, match="fam0"):
        split_holdout(_pop(population), ["nope"])


def test_split_holdout_needs_two_families(population):
    with pytest.raises(SystemExit):
        split_holdout(_pop(population), [f"fam{i}" for i in range(7)])


def test_write_predictions_format(population, tmp_path):
    pop = _pop(population)
    rng = np.random.default_rng(0)
    a, b = rng.uniform(size=pop.S.shape), rng.uniform(size=pop.S.shape)
    path = write_predictions(tmp_path, "xfit", pop, {"prompt": a, "mean": b})
    assert path == tmp_path / "predictions" / "xfit.csv"
    df = pd.read_csv(path)
    benches = pop.benchmarks
    assert list(df.columns) == (["model_id", "family", "lineage", "predictor"]
                                + [f"pred/{x}" for x in benches] + [f"true/{x}" for x in benches])
    assert len(df) == 2 * len(pop)
    assert list(df["predictor"].unique()) == ["prompt", "mean"]
    p = df[df.predictor == "mean"]
    assert list(p["model_id"]) == pop.model_ids
    np.testing.assert_allclose(p[[f"pred/{x}" for x in benches]].to_numpy(), b)
    np.testing.assert_allclose(p[[f"true/{x}" for x in benches]].to_numpy(), pop.S)


def test_baseline_out_preds_keeps_metrics(population):
    pop = _pop(population)
    args = (["mean", "log_params"], pop, {"xfit": pop}, lambda: RidgeReadout(0.1), GRID)
    plain = baseline_metrics(*args)
    out: dict = {}
    with_out = baseline_metrics(*args, out_preds=out)
    assert plain.keys() == with_out.keys()
    for k in plain:
        np.testing.assert_equal(plain[k], with_out[k])
    assert set(out) == {"mean", "log_params"}
    for name in out:
        assert set(out[name]) == {"xfit", "train_lofo"}
        assert out[name]["xfit"].shape == pop.S.shape == out[name]["train_lofo"].shape


def test_default_config_has_no_holdout():
    assert list(_cfg().train.holdout_lineages) == []


def _run_train(population, tmp_path, monkeypatch, *overrides):
    from conftest import FakeFeatureSource

    pop = _pop(population)
    pop.splits = np.array(["train"] * (len(pop) - 5) + ["dev"] * 5, dtype=object)
    pop.lineages = np.array(["labA" if f in ("fam0", "fam1") else f for f in pop.families], dtype=object)
    monkeypatch.setattr(pipeline, "load_population", lambda cfg, splits=None: pop)
    monkeypatch.setattr(pipeline, "build_feature_source",
                        lambda cfg, persist=True, share_with=None: FakeFeatureSource(population))
    cfg = _cfg("search=none", "logger.mode=disabled", f"paths.runs={tmp_path}", *overrides)
    monkeypatch.setattr(pipeline, "start_run", _fake_start(tmp_path))
    pipeline.train(cfg)
    return pop


def _fake_start(out):
    from onepunch.utils.experiment import RunContext
    from onepunch.utils.wandb_logger import Logger

    def start(cfg, name, exp_defaults=None):
        return RunContext(cfg, np.random.default_rng(0), Logger(cfg.logger, run_cfg=cfg), out)
    return start


def test_train_end_to_end_with_holdout(population, tmp_path, monkeypatch):
    import json

    _run_train(population, tmp_path, monkeypatch, "train.holdout_lineages=[labA]", "roles.eval=[]",
               "train.n_boot=5", "train.init_prompt=generic_passage")
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["crossfit/holdout_lineages"] == ["labA"] and m["n_xfit_models"] == 10
    assert "eval/xfit/loss" in m and "baseline/mean/xfit/loss" in m and m["metrics_complete"]
    for split in ("train_lofo", "xfit"):
        df = pd.read_csv(tmp_path / "predictions" / f"{split}.csv")
        assert set(df.predictor) == {"prompt", "mean", "log_params"}
    xf = pd.read_csv(tmp_path / "predictions" / "xfit.csv")
    assert set(xf.lineage) == {"labA"} and xf.model_id.nunique() == 10
    assert not (xf.model_id.isin(pd.read_csv(tmp_path / "predictions" / "train_lofo.csv").model_id)).any()
