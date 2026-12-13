"""scripts/discover_finetunes.py with a fake HfApi (no network)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

_spec = importlib.util.spec_from_file_location("discover", Path(__file__).parents[1] / "scripts" / "discover_finetunes.py")
dis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dis)

ARCHS = {"Qwen3ForCausalLM"}


def info(mid, params=0.6e9, files=("model.safetensors",), arch="Qwen3ForCausalLM", tags=(), relation=None, downloads=10):
    return NS(id=mid, tags=list(tags), card_data=NS(base_model_relation=relation), downloads=downloads,
              siblings=[NS(rfilename=f) for f in files], config={"architectures": [arch]} if arch else {},
              safetensors=NS(total=params) if params else None)


class FakeApi:
    def __init__(self, infos):
        self.infos = {i.id: i for i in infos}
        self.listed: list[dict] = []

    def list_models(self, **kw):
        self.listed.append(kw)
        return [NS(id=i, downloads=self.infos[i].downloads) for i in self.infos][: kw.get("limit")]

    def model_info(self, mid, **kw):
        if mid == "x/broken":
            raise RuntimeError("boom")
        return self.infos[mid]


def test_filters_and_order():
    api = FakeApi([
        info("a/good-1", downloads=100),
        info("a/model-GGUF", downloads=90),                                  # name
        info("a/adapter", tags=["base_model:adapter:Qwen/Q"], downloads=80),  # adapter by tag
        info("a/merged", relation="merge", downloads=70),                     # merge by card relation
        info("a/no-st", files=("pytorch_model.bin",), downloads=60),          # no safetensors
        info("a/weird-arch", arch="FooForCausalLM", downloads=50),            # unknown architecture
        info("a/too-big", params=3e9, downloads=40),
        info("a/no-params", params=None, downloads=30),
        info("x/broken", downloads=20),                                       # model_info fails -> skipped
        info("a/good-2", downloads=10),
        info("a/good-3", downloads=5),
    ])
    out = dis.discover(api, "Qwen/Q", top=2, max_params_b=2.1, archs=ARCHS)
    assert [e["model_id"] for e in out] == ["a/good-1", "a/good-2"]
    assert out[0]["base"] == "Qwen/Q" and out[0]["params_b"] == pytest.approx(0.6) and out[0]["downloads"] == 100
    assert api.listed[0]["filter"] == "base_model:finetune:Qwen/Q" and api.listed[0]["sort"] == "downloads"


def test_reasons_and_skip_and_format():
    assert dis.reject_reason(info("a/ok"), 2.1, ARCHS) is None
    assert dis.reject_reason(info("a/x-awq"), 2.1, ARCHS) == "name"
    assert dis.reject_reason(info("a/q", tags=["gguf"]), 2.1, ARCHS) == "adapter/quantized/merge"
    api = FakeApi([info("a/one"), info("a/two")])
    out = dis.discover(api, "b/base", top=4, max_params_b=2.1, archs=ARCHS, skip=lambda i: i == "a/one")
    assert [e["model_id"] for e in out] == ["a/two"]
    assert dis.format_entry(out[0]) == "- model_id: a/two   # b/base / 0.60B / 10 downloads"


def test_main_prints_entries(monkeypatch, capsys):
    api = FakeApi([info("a/one", downloads=3), info("a/two", downloads=2)])
    monkeypatch.setattr(dis, "HfApi", lambda: api)
    monkeypatch.setattr(dis, "transformers_archs", lambda: ARCHS)
    assert dis.main(["Qwen/Q", "Qwen/Q2", "--top", "1"]) == 0
    out = capsys.readouterr().out
    assert "# fine-tunes of Qwen/Q: 1" in out and "- model_id: a/one   # Qwen/Q / 0.60B / 3 downloads" in out
    assert out.count("a/one") == 1 and "a/two" in out   # an id listed for one base is not repeated for the next
