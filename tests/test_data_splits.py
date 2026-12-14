import numpy as np
import pandas as pd
import pytest

from onepunch.data.splits import assign_splits, canonical_family, load_splits_config

CFG = {
    "cutoff_date": "2025-03-13",
    "family_aliases": {"org7/*": "alias7"},
    "testC": {"archs": ["*Mamba*", "*Moe*"], "use_moe_flag": True},
    "excluded_archs": ["T5*"],
    "val": ["fam1"], "calib": ["fam2"], "testA": ["fam3"],
    "train_min_models": 3,
    "surrogates": {"grpA": ["org0/model0-0"]},
    "overrides": {},
}


@pytest.fixture
def df(population):
    d = population.registry.copy()
    d["split"] = "train"
    d["family"] = None
    d["root_model"] = None  # families come from the parent links
    return d


def split_of(out, fam):
    s = out.loc[out["family"] == fam, "split"].unique()
    assert len(s) == 1, f"family {fam} spans {s}"
    return s[0]


def test_basic_assignment_and_family_chain(df):
    out = assign_splits(df, CFG)
    assert list(out.columns) == list(df.columns)
    assert out["root_model"].iloc[0] == "org0/model0-0"
    assert set(out["family"]) == {"org0/model0-0", "org1/model1-0", "org2/model2-0", "org3/model3-0",
                                  "org4/model4-0", "org5/model5-0", "org6/model6-0", "alias7"}
    # patterns match the lowercased family name, so use explicit ids here
    cfg = {**CFG, "val": ["org1/model1-0"], "calib": ["org2/model2-0"], "testA": ["org3/model3-0"]}
    out = assign_splits(df, cfg)
    assert split_of(out, "org1/model1-0") == "val"
    assert split_of(out, "org2/model2-0") == "calib"
    assert split_of(out, "org3/model3-0") == "testA"
    assert split_of(out, "org0/model0-0") == "train"
    assert split_of(out, "alias7") == "train"
    assert out["split"].isin(["train", "val", "calib", "testA"]).all()


def test_deterministic_and_idempotent(df):
    a = assign_splits(df, CFG)
    b = assign_splits(df.sample(frac=1.0, random_state=1).reset_index(drop=True), CFG)
    pd.testing.assert_frame_equal(a.sort_values("model_id").reset_index(drop=True),
                                  b.sort_values("model_id").reset_index(drop=True))
    c = assign_splits(a, CFG)  # re-running on its own output changes nothing
    pd.testing.assert_frame_equal(a, c)


def test_families_never_span_splits(df):
    cfg = {**CFG, "val": ["org1/model1-0"], "testC": {"archs": ["*Mamba*"], "use_moe_flag": True}}
    d = df.copy()
    d.loc[d["family"].isna() & d["model_id"].str.startswith("org4"), "arch"] = "MambaForCausalLM"
    d.loc[d["model_id"] == "org5/model5-1", "moe"] = True  # single MoE model inside a dense family
    d.loc[d["model_id"] == "org6/model6-0", "release_date"] = "2025-06-01"  # family min date stays old
    out = assign_splits(d, cfg)
    for fam, g in out.groupby("family"):
        assert g.loc[g["split"] != "excluded", "split"].nunique() <= 1
    assert split_of(out, "org4/model4-0") == "testC"
    # lone MoE model in a dense train family is excluded, not split off
    row = out[out["model_id"] == "org5/model5-1"].iloc[0]
    assert row["split"] == "excluded"
    assert (out[out["family"] == row["family"]]["split"] == "train").sum() == 4


def test_release_date_test_b(df):
    d = df.copy()
    fam3 = d["model_id"].str.startswith("org3")
    d.loc[fam3, "release_date"] = "2025-06-01"
    d.loc[d["model_id"] == "org0/model0-1", "release_date"] = "2025-06-01"  # new model in an old family
    out = assign_splits(d, CFG)
    assert split_of(out, "org3/model3-0") == "testB"
    assert split_of(out, "org0/model0-0") == "train"  # family first released before cutoff


def test_small_family_and_excluded(df):
    d = df.copy()
    d.loc[d["model_id"].str.startswith("org0"), "on_hub"] = False
    d.loc[d["model_id"] == "org1/model1-0", "loader"] = "unsupported_adapter"
    d.loc[d["model_id"] == "org2/model2-0", "arch"] = "T5ForConditionalGeneration"
    out = assign_splits(d, CFG)
    assert split_of(out, "org0/model0-0") == "excluded"  # < train_min_models on the hub
    o = out.set_index("model_id")["split"]
    assert o["org1/model1-0"] == "excluded" and o["org2/model2-0"] == "excluded" and o["org1/model1-1"] == "train"


def _set(d, model_id, **kw):
    i = d.index[d["model_id"] == model_id][0]
    for k, v in kw.items():
        d.at[i, k] = v


def test_merge_exclusion(df):
    d = df.copy()
    d["merged"] = d["merged"].astype(object)
    # two parents with a common root -> kept; parents with different roots -> excluded;
    # merge without known parents -> excluded, and so is its child
    _set(d, "org0/model0-1", merged=True, parents=["org0/model0-2", "org0/model0-3"])
    _set(d, "org1/model1-1", merged=True, parents=["org1/model1-2", "org2/model2-2"])
    _set(d, "org1/model1-2", merged=True, parents=[])
    _set(d, "org1/model1-3", parents=["org1/model1-2"])
    out = assign_splits(d.assign(merged=d["merged"].astype(bool)), CFG).set_index("model_id")
    assert out.loc["org0/model0-1", "split"] == "train" and out.loc["org0/model0-1", "root_model"] == "org0/model0-0"
    assert out.loc["org1/model1-1", "split"] == "excluded" and out.loc["org1/model1-1", "family"] == "org1/model1-1"
    assert out.loc["org1/model1-2", "split"] == "excluded"
    assert out.loc["org1/model1-3", "split"] == "excluded"


def test_extra_parents_from_hub_cache(df):
    d = df[df["model_id"] == "org0/model0-1"].copy()
    d["parents"] = [["hub/derived"]]
    d["root_model"] = None
    out = assign_splits(d, CFG, extra_parents={"hub/derived": ["hub/root"], "hub/root": []})
    assert out["root_model"].iloc[0] == "hub/root" and out["family"].iloc[0] == "hub/root"


def test_surrogate_groups(df):
    out = assign_splits(df, CFG)
    tok = out.loc[out["model_id"] == "org0/model0-0", "tokenizer_hash"].iloc[0]
    got = out[out["surrogate_group"] == "grpA"]
    assert set(got["tokenizer_hash"]) == {tok} and (got["split"] == "train").all()
    assert len(got) == (out["tokenizer_hash"] == tok).sum()
    d = df.copy()
    d.loc[d["model_id"].str.startswith("org6"), "arch"] = "T5ForConditionalGeneration"  # excluded -> no group
    out2 = assign_splits(d, CFG)
    assert out2.loc[out2["split"] == "excluded", "surrogate_group"].isna().all()


def test_canonical_family_and_real_config():
    assert canonical_family("Meta-Llama/Llama-3.2-1B", {"meta-llama/llama-3*": "llama3"}) == "llama3"
    assert canonical_family("Qwen/Qwen2.5-0.5B") == "qwen/qwen2.5-0.5b"
    cfg = load_splits_config("data/splits.yaml")
    assert {"lineages", "lineage_aliases", "cutoff_date"} <= set(cfg)
    lin = cfg["lineages"]
    listed = [p for k in ("train", "test", "dev") for p in lin[k]]
    assert len(listed) == len(set(listed))
    assert len(lin["seen_models"]) > 100 and "Qwen/Qwen2.5-0.5B" in lin["seen_models"]  # file was read


def test_listed_train_and_testb_beat_the_cutoff(df):
    d = df.copy()
    for pre in ("org3", "org0"):
        d.loc[d["model_id"].str.startswith(pre), "release_date"] = "2025-06-01"  # whole family after the cutoff
    base = {**CFG, "val": [], "calib": [], "testA": []}
    out = assign_splits(d, base)
    assert split_of(out, "org3/model3-0") == "testB" and split_of(out, "org0/model0-0") == "testB"  # default
    out = assign_splits(d, {**base, "train": ["org0/model0-0"], "testB": ["org3/model3-0"]})
    assert split_of(out, "org0/model0-0") == "train"   # listed train beats the cutoff
    assert split_of(out, "org3/model3-0") == "testB"
    d2 = df.copy()  # an old family listed in testB is testB although the cutoff does not apply
    out = assign_splits(d2, {**base, "testB": ["org3/model3-0"]})
    assert split_of(out, "org3/model3-0") == "testB" and split_of(out, "org0/model0-0") == "train"


def test_testb_list_beats_testa_list_and_order(df):
    cfg = {**CFG, "val": ["org1/model1-0"], "testA": ["org3/model3-*", "org4/model4-0"], "testB": ["org3/model3-0"],
           "train": ["org4/model4-0"]}
    out = assign_splits(df, cfg)
    assert split_of(out, "org3/model3-0") == "testB"   # testB is checked before testA
    assert split_of(out, "org4/model4-0") == "testA"   # testA is checked before train
    cfg = {**cfg, "calib": ["org1/model1-0"]}
    assert split_of(assign_splits(df, cfg), "org1/model1-0") == "val"  # val before calib


def test_tests_list_beats_testb_and_testa(df):
    cfg = {**CFG, "val": [], "calib": [], "testA": ["org3/model3-0"], "testB": ["org3/model3-0"],
           "testS": ["org3/model3-0"]}
    out = assign_splits(df, cfg)
    assert split_of(out, "org3/model3-0") == "testS" and split_of(out, "org0/model0-0") == "train"
    out = assign_splits(df, {**CFG, "val": [], "overrides": {"org0/model0-1": "testS"}})
    assert out.set_index("model_id").loc["org0/model0-1", "split"] == "testS"


def test_testc_arch_beats_lists_and_cutoff(df):
    d = df.copy()
    d.loc[d["model_id"].str.startswith("org4"), "arch"] = "MambaForCausalLM"
    d.loc[d["model_id"].str.startswith("org4"), "release_date"] = "2025-06-01"
    cfg = {**CFG, "testB": ["org4/model4-0"], "train": ["org4/model4-0"], "val": ["org4/model4-0"]}
    assert split_of(assign_splits(d, cfg), "org4/model4-0") == "testC"


def test_override_file_is_merged(tmp_path, df):
    (tmp_path / "splits.yaml").write_text(
        "cutoff_date: '2025-03-13'\ntestC: {archs: ['*Moe*']}\noverrides: {org1/model1-1: val, org1/model1-2: calib}\n")
    assert load_splits_config(tmp_path / "splits.yaml")["overrides"] == {"org1/model1-1": "val", "org1/model1-2": "calib"}
    (tmp_path / "split_overrides.yaml").write_text("org1/model1-1: testA\norg2/model2-1: val\n")
    cfg = load_splits_config(tmp_path / "splits.yaml")
    assert cfg["overrides"] == {"org1/model1-1": "testA", "org1/model1-2": "calib", "org2/model2-1": "val"}  # file wins
    out = assign_splits(df, {**CFG, "overrides": cfg["overrides"]}).set_index("model_id")["split"]
    assert out["org1/model1-1"] == "testA" and out["org1/model1-2"] == "calib" and out["org2/model2-1"] == "val"
    assert out["org1/model1-0"] == "train"


# ---- lineage rule (2026-12-14) ----

LCFG = {
    "cutoff_date": "2025-03-13",
    "testC": {"archs": ["*Mamba*", "*Moe*"], "use_moe_flag": True},
    "excluded_archs": ["T5*"],
    "lineage_aliases": {"org0/*": "linT", "org1/*": "linT", "org2/*": "linX", "org3/*": "linX", "org4/*": "linD"},
    "lineages": {"train": ["linT"], "test": ["linX"], "dev": ["linD"], "size_max_b": 15.0,
                 "seen_models": ["Org2/Model2-1"]},
    "surrogates": {"grpA": ["org0/model0-0"]},
    "overrides": {},
}


def test_lineage_rule(df):
    d = df.copy()
    _set(d, "org0/model0-1", params_b=30.0)                   # train lineage, large -> stressS
    _set(d, "org0/model0-2", arch="MambaForCausalLM")         # train lineage, hybrid -> still train
    _set(d, "org3/model3-1", params_b=30.0)                   # test lineage, large -> stressS
    _set(d, "org3/model3-2", arch="MambaForCausalLM")         # test lineage, hybrid -> stressC
    _set(d, "org3/model3-3", params_b=float("nan"))           # test lineage, size unknown -> dev
    _set(d, "org5/model5-0", arch="FooMoeForCausalLM")        # no lineage, MoE -> stressC
    d.loc[d["model_id"].str.startswith("org2"), "release_date"] = "2025-06-01"  # test family after the cutoff
    out = assign_splits(d, LCFG)
    assert list(out.columns) == list(df.columns)
    o = out.set_index("model_id")
    assert set(o.loc[o.index.str.startswith("org0"), "lineage"]) == {"linT"}
    assert o.loc["org0/model0-0", "split"] == "train" and o.loc["org0/model0-2", "split"] == "train"
    assert o.loc["org0/model0-1", "split"] == "stressS"
    assert (o.loc[o.index.str.startswith("org1"), "split"] == "train").all()
    assert o.loc["org2/model2-1", "split"] == "dev"         # seen (id matched case-insensitively)
    assert o.loc["org2/model2-0", "split"] == "stressT"     # family released after the cutoff
    assert o.loc["org3/model3-0", "split"] == "testI"
    assert o.loc["org3/model3-1", "split"] == "stressS"
    assert o.loc["org3/model3-2", "split"] == "stressC"
    assert o.loc["org3/model3-3", "split"] == "dev"
    assert (o.loc[o.index.str.startswith("org4"), "split"] == "dev").all()
    assert o.loc["org5/model5-0", "split"] == "stressC"
    assert (o.loc[o.index.str.startswith("org5") & (o.index != "org5/model5-0"), "split"] == "excluded").all()
    assert o.loc["org5/model5-1", "lineage"] == "org5/model5-0"   # no alias: lineage = family
    # a lineage is never both train and test; only train models get surrogate groups
    lin_split = out.groupby("lineage")["split"].agg(set)
    assert not (lin_split["linT"] & {"testI", "stressT", "stressC"})
    assert out.loc[out["split"] != "train", "surrogate_group"].isna().all()
    # deterministic and idempotent
    pd.testing.assert_frame_equal(out, assign_splits(out, LCFG))


def test_lineage_lists_must_not_overlap(df):
    bad = {**LCFG, "lineages": {**LCFG["lineages"], "dev": ["linT"]}}
    with pytest.raises(ValueError, match="more than one list"):
        assign_splits(df, bad)


def test_seen_models_file_is_read(tmp_path):
    (tmp_path / "seen.yaml").write_text("models:\n  - a/b\n  - c/d\n")
    (tmp_path / "splits.yaml").write_text("lineages: {train: [x], test: [y], seen_models: seen.yaml}\n")
    assert load_splits_config(tmp_path / "splits.yaml")["lineages"]["seen_models"] == ["a/b", "c/d"]


def test_registry_without_lineage_column_loads(tmp_path):
    import json

    from onepunch.data.registry import Registry
    from onepunch.types import REGISTRY_COLUMNS
    row = {c: None for c in REGISTRY_COLUMNS if c != "lineage"}
    row.update(model_id="a/b", revision="main", parents=[], split="train")
    (tmp_path / "r.json").write_text(json.dumps({"schema": "onepunch.registry/1", "models": [row]}))
    reg = Registry.load(tmp_path / "r.json")
    assert "lineage" in reg.df.columns and reg.df["lineage"].isna().all()
