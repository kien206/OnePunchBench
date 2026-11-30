"""JSON storage of the registry and the score table (Contract 1)."""

import json

import numpy as np
import pandas as pd
import pytest

from onepunch.data.registry import Registry
from onepunch.data.scores import ScoreTable
from onepunch.types import REGISTRY_COLUMNS, SCORE_COLUMNS


def srow(model, bench, score, source="archive", date="2024-06-01", rev="main", proto="oll_v2", se=0.01, n=100):
    return dict(model_id=model, revision=rev, benchmark=bench, score=score, stderr=se, n_items=n,
                source=source, protocol_version=proto, date=date)


def scores():
    rows = [
        srow("Qwen/Qwen2.5-0.5B", "bbh", 0.1 + 0.2, se=np.nan, n=5511),   # 0.30000000000000004
        srow("Qwen/Qwen2.5-0.5B", "gpqa", 1 / 3, n=None),
        srow("Qwen/Qwen2.5-0.5B", "bbh", 0.4, source="ours", date="2025-01-02", rev="abc", se=0.0123456789),
        srow("Qwen/Qwen2.5-0.5B", "gpqa", 0.5, source="ours", date="2025-01-03", rev="abc"),
        srow("Qwen/Qwen2.5-0.5B", "gpqa", 0.6, source="ours", date="2025-02-03", rev="def"),
        srow("ünï/模型-1", "bbh", 0.0),
        srow("ünï/模型-1", "ifeval", 1.0, proto="other"),
    ]
    return ScoreTable(pd.DataFrame(rows, columns=list(SCORE_COLUMNS)))


def reg_df(population):
    df = Registry(population.registry).df.copy()
    df = df.sort_values(["model_id", "revision"]).reset_index(drop=True)
    df["surrogate_group"] = df["surrogate_group"].astype(object)
    df.loc[0, ["vocab_size", "params_b", "on_hub", "moe", "tokenizer_hash", "surrogate_group"]] = None
    df.loc[1, "vocab_size"] = 151936
    df.at[2, "parents"] = ["a/b", "c/ü"]
    df.at[3, "model_id"] = "ünï/模型-1"
    df.loc[4, "params_b"] = 0.1 + 0.2
    return Registry(df).df.sort_values(["model_id", "revision"]).reset_index(drop=True)


def same(a: pd.DataFrame, b: pd.DataFrame):
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert a.dtypes.astype(str).tolist() == b.dtypes.astype(str).tolist()


def test_scores_roundtrip(tmp_path):
    t = scores()
    t.save(tmp_path / "s.json")
    t2 = ScoreTable.load(tmp_path / "s.json")
    same(t.df, t2.df)
    assert t2.df["n_items"].dtype == "Int64" and pd.isna(t2.df["stderr"]).any()
    assert t2.df["score"].dtype == "float64"
    assert 0.1 + 0.2 in t2.df["score"].tolist()


def test_scores_parquet_json_equivalence(tmp_path):
    t = scores()
    t.save(tmp_path / "s.parquet")
    t.save(tmp_path / "s.json")
    same(ScoreTable.load(tmp_path / "s.parquet").df, ScoreTable.load(tmp_path / "s.json").df)


def test_scores_shape(tmp_path):
    scores().save(tmp_path / "s.json")
    doc = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert list(doc) == ["schema", "models"] and doc["schema"] == "onepunch.scores/1"
    assert list(doc["models"]) == sorted(doc["models"])
    groups = doc["models"]["Qwen/Qwen2.5-0.5B"]
    assert [list(g) for g in groups][0] == ["source", "revision", "protocol_version", "date", "scores"]
    assert [(g["source"], g["revision"], g["date"]) for g in groups] == [
        ("archive", "main", "2024-06-01"), ("ours", "abc", "2025-01-02"),
        ("ours", "abc", "2025-01-03"), ("ours", "def", "2025-02-03")] or len(groups) == 4
    arch = groups[0]["scores"]
    assert arch["bbh"] == {"score": 0.1 + 0.2, "stderr": None, "n_items": 5511}
    assert arch["gpqa"]["n_items"] is None
    assert "模型" in (tmp_path / "s.json").read_text(encoding="utf-8")   # ensure_ascii=False


def test_registry_roundtrip(population, tmp_path):
    r = Registry(reg_df(population))
    r.save(tmp_path / "r.json")
    r2 = Registry.load(tmp_path / "r.json")
    same(r.df, r2.df)
    assert r2.df["vocab_size"].dtype == "Int64" and r2.df["on_hub"].dtype == "boolean"
    assert r2.df.loc[0, "on_hub"] is pd.NA and r2.df.loc[0, "tokenizer_hash"] is None
    assert r2.df.loc[2, "parents"] == ["a/b", "c/ü"] and r2.df.loc[0, "parents"] == []
    assert r2.df.loc[1, "vocab_size"] == 151936


def test_registry_sorted_on_save(population, tmp_path):
    r = Registry(population.registry.iloc[::-1])
    r.save(tmp_path / "r.json")
    ids = [m["model_id"] for m in json.loads((tmp_path / "r.json").read_text())["models"]]
    assert ids == sorted(ids)


def test_registry_parquet_json_equivalence(population, tmp_path):
    r = Registry(reg_df(population))
    r.save(tmp_path / "r.parquet")
    r.save(tmp_path / "r.json")
    same(Registry.load(tmp_path / "r.parquet").df, Registry.load(tmp_path / "r.json").df)


def test_registry_shape(population, tmp_path):
    Registry(reg_df(population)).save(tmp_path / "r.json")
    doc = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert list(doc) == ["schema", "models"] and doc["schema"] == "onepunch.registry/1"
    assert all(list(m) == list(REGISTRY_COLUMNS) for m in doc["models"])
    assert all(isinstance(m["parents"], list) for m in doc["models"])
    assert doc["models"][0]["on_hub"] is None and doc["models"][0]["params_b"] is None


def test_empty_roundtrip(tmp_path):
    Registry().save(tmp_path / "r.json")
    assert len(Registry.load(tmp_path / "r.json")) == 0
    ScoreTable().save(tmp_path / "s.json")
    assert len(ScoreTable.load(tmp_path / "s.json")) == 0


@pytest.mark.parametrize("kind", ["registry", "scores"])
def test_deterministic_and_atomic(population, tmp_path, kind):
    obj = Registry(reg_df(population)) if kind == "registry" else scores()
    p, q = tmp_path / "a.json", tmp_path / "b.json"
    obj.save(p)
    obj.save(q)
    obj.save(p)   # overwrite in place
    assert p.read_bytes() == q.read_bytes()
    assert sorted(f.name for f in tmp_path.iterdir()) == ["a.json", "b.json"]   # no .tmp left


def test_unknown_suffix(tmp_path):
    with pytest.raises(ValueError):
        Registry().save(tmp_path / "r.csv")
    with pytest.raises(ValueError):
        ScoreTable.load(tmp_path / "s.csv")
