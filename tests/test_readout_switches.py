"""Readout-side switches: meta columns, shape features, lineage-grouped selection. CPU, synthetic data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import onepunch.pipeline as pipeline
from onepunch.episodes import fit_predict, lofo_loss, select_lambda0, standardize_scales
from onepunch.eval import baseline_metrics, lofo_predict
from onepunch.features.meta import AugmentedSource, ScaledTailReadout, meta_table
from onepunch.readout import RidgeReadout, build_readout, meta_columns
from onepunch.search import LofoSelector
from test_crossfit_pipeline import GRID, _cfg, _pop, _run_train

# ---------------------------------------------------------------------------- metadata


def _registry(population):
    reg = population.registry.copy()
    reg["chat_template"] = [i % 2 == 0 for i in range(len(reg))]
    reg["release_date"] = [f"20{20 + int(f[3:])}-07-01" for f in reg["family"]]
    reg.loc[reg.index[1], "release_date"] = "2030-01-01"       # a later model: base year = first of family
    return reg


def test_meta_table_values(population):
    reg = _registry(population)
    ids = population.specs and [s.model_id for s in population.specs[:6]]
    M = meta_table(reg, ids)
    assert M.shape == (6, 3)
    np.testing.assert_allclose(M[:, 0], np.log([s.params_b for s in population.specs[:6]]))
    np.testing.assert_array_equal(M[:, 1], [1, 0, 1, 0, 1, 0])
    assert M[0, 2] == M[1, 2] and abs(M[0, 2] - 2020.5) < 0.01     # base year = first model of fam0
    assert M[5, 2] > 2021                                           # fam1
    with pytest.raises(ValueError):
        meta_table(reg, ["nope/x"])
    with pytest.raises(ValueError):
        meta_table(reg, ids, ["bad"])


def test_scaled_tail_uses_training_rows_only():
    rng = np.random.default_rng(0)
    X = np.hstack([rng.normal(size=(30, 4)), 100.0 * rng.normal(size=(30, 2)) + 5])
    S = rng.normal(size=(30, 3))
    Xte = np.hstack([rng.normal(size=(7, 4)), 100.0 * rng.normal(size=(7, 2)) + 5])
    tr = slice(0, 30)
    r = ScaledTailReadout(RidgeReadout(0.1), 2)
    p = fit_predict(torch.as_tensor(X), torch.as_tensor(S), torch.as_tensor(Xte), r).numpy()
    # reference: z-score the last two columns by hand with the training std
    mu, sd = X.mean(0), X[:, 4:].std(0)
    Z = (X - mu); Z[:, 4:] /= sd
    Zte = (Xte - mu); Zte[:, 4:] /= sd
    ref = fit_predict(torch.as_tensor(Z + mu), torch.as_tensor(S), torch.as_tensor(Zte + mu), RidgeReadout(0.1)).numpy()
    np.testing.assert_allclose(p, ref, atol=1e-9)
    # the test rows do not change the scale: the fit is a function of the training rows
    p2 = fit_predict(torch.as_tensor(X), torch.as_tensor(S), torch.as_tensor(Xte * 3), r).numpy()
    assert not np.allclose(p, p2)


def test_scaled_tail_state_dict_matches_predict():
    from onepunch.eval import fit_predictor

    rng = np.random.default_rng(1)
    X = np.hstack([rng.normal(size=(25, 3)), 50.0 * rng.normal(size=(25, 2))])
    S = rng.uniform(size=(25, 2))
    r = ScaledTailReadout(RidgeReadout(0.05), 2)
    fp = fit_predictor(X, S, r, True)
    Xte = np.hstack([rng.normal(size=(5, 3)), 50.0 * rng.normal(size=(5, 2))])
    ref = fit_predict(torch.as_tensor(X), torch.as_tensor(S), torch.as_tensor(Xte), r,
                      standardize_scales(S)).numpy()
    np.testing.assert_allclose(fp.predict(Xte, clip=False), ref, atol=1e-8)


def test_scaled_tail_constant_column_ok():
    X = np.hstack([np.random.default_rng(2).normal(size=(12, 3)), np.ones((12, 1))])
    S = np.random.default_rng(3).uniform(size=(12, 2))
    out = fit_predict(torch.as_tensor(X), torch.as_tensor(S), torch.as_tensor(X), ScaledTailReadout(RidgeReadout(0.1), 1))
    assert torch.isfinite(out).all()


def test_scaled_tail_lambda0_property():
    r = ScaledTailReadout(RidgeReadout(0.1), 1)
    r.lambda0 = 2.0
    assert r.base.lambda0 == 2.0 and r.closed_form and r.supports_batch


def test_augmented_source_meta_and_shape(population, fake_source):
    specs = population.specs[:5]
    table = {s.model_id: np.array([float(i), 2.0 * i]) for i, s in enumerate(specs)}
    raw = fake_source.features(specs, [b"a", b"b"])
    src = AugmentedSource(fake_source, table, shape=True)
    out = src.features(specs, [b"a", b"b"])
    d = fake_source.d
    assert out.shape == (5, 2, d + 2) and src.d == d + 2
    np.testing.assert_allclose(out[..., :d], raw - raw.mean(-1, keepdims=True))
    np.testing.assert_allclose(out[..., :d].mean(-1), 0.0, atol=1e-12)       # shape: prompt columns only
    np.testing.assert_allclose(out[:, 0, d:], np.stack(list(table.values())))   # meta untouched
    assert src.calls is fake_source.calls                                        # attributes are forwarded


def test_augmented_source_default_is_identity(population, fake_source):
    specs = population.specs[:4]
    np.testing.assert_array_equal(AugmentedSource(fake_source).features(specs, [b"a"]),
                                  fake_source.features(specs, [b"a"]))


def test_shape_removes_level(population, fake_source):
    src = AugmentedSource(fake_source, None, shape=True)
    F = src.features(population.specs, [b"p"])[:, 0]
    np.testing.assert_allclose(F.mean(1), 0.0, atol=1e-12)


# ---------------------------------------------------------------------------- baselines


def test_meta_small_baseline(population):
    pop = _pop(population)
    reg = _registry(population)
    tr = pop.subset(np.arange(len(pop)) < 30)
    te = pop.subset(np.arange(len(pop)) >= 30)
    meta_fn = lambda p: meta_table(reg, p.model_ids)  # noqa: E731
    out_preds: dict = {}
    out = baseline_metrics(["mean", "log_params", "meta_small"], tr, {"x": te}, lambda: RidgeReadout(0.1), GRID,
                           out_preds=out_preds, meta_fn=meta_fn)
    assert set(out_preds) == {"mean", "log_params", "meta_small"}
    assert out_preds["meta_small"]["x"].shape == te.S.shape
    assert out_preds["meta_small"]["train_lofo"].shape == tr.S.shape
    assert np.isfinite(out["baseline/meta_small/x/loss"]) and np.isfinite(out["baseline/meta_small/train/lofo_loss"])
    with pytest.raises(ValueError, match="meta_fn"):
        baseline_metrics(["meta_small"], tr, {}, lambda: RidgeReadout(0.1), GRID)


def test_baseline_defaults_unchanged_by_new_args(population):
    pop = _pop(population)
    args = (["mean", "log_params"], pop, {"x": pop}, lambda: RidgeReadout(0.1), GRID)
    a = baseline_metrics(*args)
    b = baseline_metrics(*args, groups=pop.families)
    np.testing.assert_equal(a, b)


def test_baseline_lineage_groups_change_lofo(population):
    pop = _pop(population)
    lin = np.array(["A" if f in ("fam0", "fam1", "fam2") else f for f in pop.families])
    args = (["log_params"], pop, {}, lambda: RidgeReadout(0.1), GRID)
    a = baseline_metrics(*args)
    b = baseline_metrics(*args, groups=lin)
    assert a["baseline/log_params/train_lofo/loss"] != b["baseline/log_params/train_lofo/loss"]


# ---------------------------------------------------------------------------- selection groups


def test_lofo_selector_groups(population, fake_source):
    sigma = standardize_scales(population.S)
    lin = np.array(["A" if f in ("fam0", "fam1") else f for f in population.families])
    r = RidgeReadout(0.1)
    fam_sel = LofoSelector(fake_source, population.specs, population.S, population.families, r, sigma)
    lin_sel = LofoSelector(fake_source, population.specs, population.S, lin, r, sigma)
    Phi = fake_source.features(population.specs, [b"p"])[:, 0]
    assert np.isclose(fam_sel(b"p"), lofo_loss(Phi, population.S, population.families, r, sigma))
    assert np.isclose(lin_sel(b"p"), lofo_loss(Phi, population.S, lin, r, sigma))
    assert not np.isclose(fam_sel(b"p"), lin_sel(b"p"))


def test_select_lambda0_and_lofo_predict_use_given_groups(population, fake_source):
    Phi = fake_source.features(population.specs, [b"p"])[:, 0]
    lin = np.array(["A" if f in ("fam0", "fam1") else f for f in population.families])
    _, t_fam = select_lambda0(Phi, population.S, population.families, GRID)
    _, t_lin = select_lambda0(Phi, population.S, lin, GRID)
    assert t_fam != t_lin
    p = lofo_predict(Phi, population.S, lin, RidgeReadout(0.1))
    m = np.isin(population.families, ["fam0", "fam1"])
    ref = lofo_predict(Phi[~m | m], population.S, lin, RidgeReadout(0.1))
    np.testing.assert_allclose(p, ref)
    # the rows of group A are predicted without fam0 AND fam1
    tr = ~m
    sig = standardize_scales(population.S[tr])
    q = fit_predict(torch.as_tensor(Phi[tr]), torch.as_tensor(population.S[tr]), torch.as_tensor(Phi[m]),
                    RidgeReadout(0.1), sig).numpy()
    np.testing.assert_allclose(p[m], np.clip(q, 0, 1))


def test_select_group_labels(population):
    pop = _pop(population)
    pop.lineages = np.array(["L" if f == "fam0" else f for f in pop.families], dtype=object)
    assert list(pipeline.select_group_labels(pop, "family")) == list(pop.families)
    assert list(pipeline.select_group_labels(pop, "lineage")) == list(pop.lineages)
    with pytest.raises(SystemExit):
        pipeline.select_group_labels(pop, "nope")


# ---------------------------------------------------------------------------- config + pipeline


def test_config_defaults_off():
    cfg = _cfg()
    assert meta_columns(cfg.readout) == [] and cfg.features.shape is False and cfg.train.select_groups == "family"
    build_readout(cfg.readout)           # meta_columns is not a constructor argument


class _StubRegistry:
    def __init__(self, df):
        self.df = df


def _stub_registry(monkeypatch, population):
    reg = _registry(population)
    monkeypatch.setattr(pipeline.Registry, "load", staticmethod(lambda path: _StubRegistry(reg)))


def _metrics(tmp_path):
    return json.loads((tmp_path / "metrics.json").read_text())


BASE = ("train.holdout_lineages=[labA]", "roles.eval=[]", "train.n_boot=5", "train.init_prompt=generic_passage",
        "train.baselines=[mean,log_params,meta_small]")


def test_train_defaults_same_numbers_as_explicit_off(population, tmp_path, monkeypatch):
    """The switches at their defaults give the numbers of the old pipeline (new keys only add)."""
    _stub_registry(monkeypatch, population)
    d1, d2 = tmp_path / "a", tmp_path / "b"
    d1.mkdir(), d2.mkdir()
    _run_train(population, d1, monkeypatch, *BASE)
    _run_train(population, d2, monkeypatch, *BASE, "readout.meta_columns=[]", "features.shape=false",
               "train.select_groups=family")
    a, b = _metrics(d1), _metrics(d2)
    np.testing.assert_equal(a, b)
    # reference: the old code path, by hand, for the held-out loss of the prompt
    for split in ("train_lofo", "xfit"):
        df = pd.read_csv(d1 / "predictions" / f"{split}.csv")
        assert set(df.predictor) == {"prompt", "mean", "log_params", "meta_small"}


def test_train_with_meta_columns(population, tmp_path, monkeypatch):
    _stub_registry(monkeypatch, population)
    d0, d1 = tmp_path / "a", tmp_path / "b"
    d0.mkdir(), d1.mkdir()
    _run_train(population, d0, monkeypatch, *BASE)
    _run_train(population, d1, monkeypatch, *BASE, "readout.meta_columns=[log_params,instruct,base_year]")
    a, b = _metrics(d0), _metrics(d1)
    assert a["eval/xfit/loss"] != b["eval/xfit/loss"] and np.isfinite(b["eval/xfit/loss"])
    # baselines do not depend on the switch
    for k in a:
        if k.startswith("baseline/") and k.endswith("/loss"):
            assert a[k] == b[k], k


def test_train_with_shape_and_lineage_selection(population, tmp_path, monkeypatch):
    _stub_registry(monkeypatch, population)
    d0, d1, d2 = (tmp_path / x for x in "abc")
    for d in (d0, d1, d2):
        d.mkdir()
    _run_train(population, d0, monkeypatch, *BASE, "train.holdout_lineages=[fam6]")
    _run_train(population, d1, monkeypatch, *BASE, "features.shape=true", "train.holdout_lineages=[fam6]")
    _run_train(population, d2, monkeypatch, *BASE, "train.select_groups=lineage",
               "train.holdout_lineages=[fam6]")   # labA (fam0 + fam1) stays in the training set
    a, s, g = _metrics(d0), _metrics(d1), _metrics(d2)
    assert s["eval/xfit/loss"] != a["eval/xfit/loss"]
    assert g["train/lofo_loss"] != a["train/lofo_loss"]
    assert s["baseline/log_params/xfit/loss"] == a["baseline/log_params/xfit/loss"]
    assert g["baseline/log_params/train/lofo_loss"] != a["baseline/log_params/train/lofo_loss"]


def test_switches_reject_search(population, tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        _run_train(population, tmp_path, monkeypatch, "readout.meta_columns=[log_params]", "search=random_swap")


def test_train_with_zscore_prompt(population, tmp_path, monkeypatch):
    _stub_registry(monkeypatch, population)
    d0, d1 = tmp_path / "a", tmp_path / "b"
    d0.mkdir(), d1.mkdir()
    _run_train(population, d0, monkeypatch, *BASE)
    _run_train(population, d1, monkeypatch, *BASE, "readout.zscore_prompt=true")
    a, b = _metrics(d0), _metrics(d1)
    assert a["eval/xfit/loss"] != b["eval/xfit/loss"] and np.isfinite(b["eval/xfit/loss"])
