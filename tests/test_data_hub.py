from types import SimpleNamespace as NS

import pandas as pd

from onepunch.data import hub
from onepunch.data.hub import apply_hub, enrich_models, new_row, parse_parents
from onepunch.data.registry import Registry


def info(mid, tags=(), base=None, sha="abc", total=5e8, arch="Qwen2ForCausalLM", gated=False):
    cd = NS(base_model=base, base_model_relation=None) if base else None
    return NS(id=mid, tags=list(tags), card_data=cd, sha=sha, safetensors=NS(total=total) if total else None,
              config={"architectures": [arch]}, created_at=pd.Timestamp("2025-01-02"), gated=gated)


class FakeApi:
    def __init__(self, infos, missing=(), gated=()):
        self.infos, self.missing, self.gated, self.calls = infos, set(missing), set(gated), []

    def model_info(self, mid, revision=None, **kw):
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
        self.calls.append(mid)
        if mid in self.missing:
            raise RepositoryNotFoundError("nope")
        if mid in self.gated:
            raise GatedRepoError("gated")
        return self.infos[mid]


def test_parse_parents_tags_and_card():
    i = info("a/b", tags=["base_model:finetune:x/y", "base_model:finetune:a/b"])
    assert parse_parents(i) == (["x/y"], "finetune")
    i = info("a/b", tags=["base_model:merge:p/q"], base=["x/y", "bad id"])
    assert parse_parents(i) == (["x/y"], "merge")  # tag not in card list is ignored; invalid ids dropped


def test_new_row_moe_and_apply_hub_chat_rule():
    row = new_row({"model_id": "o/m-Instruct", "moe": False, "family": "f"}, None)
    assert row["moe"] is False and row["root_model"] == "f"
    row = apply_hub(row, {"on_hub": True, "arch": "MixtralForCausalLM", "params_b": 1.0, "revision": "sha1"}, pin=True)
    assert row["moe"] is False  # explicit entry value wins over the arch rule
    assert row["chat_template"] is True and row["revision"] == "sha1" and row["tier"] == "S"
    row2 = apply_hub(new_row({"model_id": "o/m-base"}, None), {"on_hub": True, "arch": "MixtralForCausalLM"}, pin=False)
    assert row2["moe"] is True and row2["chat_template"] is False and row2["revision"] == "main"


def test_enrich_models_statuses_and_parents(monkeypatch):
    monkeypatch.setattr(hub, "tokenizer_hash", lambda t: "h")
    infos = {
        "o/child": info("o/child", tags=["base_model:finetune:o/root"]),
        "o/root": info("o/root", tags=["base_model:finetune:o/grand"]),
        "o/grand": info("o/grand"),
        "o/done": info("o/done"),
    }
    api = FakeApi(infos, missing={"o/gone"}, gated={"o/closed"})
    reg = Registry()
    reg.upsert(pd.DataFrame([new_row({"model_id": "o/done"}, None) | {"revision": "sha", "tokenizer_hash": "t",
                                                                      "on_hub": True}]), by_model=True)
    cache: dict = {}
    entries = [{"model_id": m} for m in ["o/child", "o/gone", "o/closed", "o/done"]] + [{"model_id": "o/child"}]
    st = enrich_models(entries, reg, cache, api=api, want_tokenizer=False, workers=2)
    assert st == {"o/child": "ok", "o/gone": "missing", "o/closed": "gated", "o/done": "cached"}
    assert cache["o/child"] == ["o/root"] and cache["o/root"] == ["o/grand"] and cache["o/grand"] == []
    d = reg.df.set_index("model_id")
    assert d.loc["o/child", "on_hub"] and d.loc["o/child", "revision"] == "abc"
    assert d.loc["o/gone", "on_hub"] == False and d.loc["o/closed", "on_hub"] == False  # noqa: E712
    assert "o/done" not in api.calls
    st = enrich_models([{"model_id": "o/done"}], reg, cache, api=api, want_tokenizer=False, refresh=True)
    assert st == {"o/done": "ok"}
