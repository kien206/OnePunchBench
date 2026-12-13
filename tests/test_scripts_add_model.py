"""scripts/add_model.py with every external piece faked (Hub, weights, lm-eval)."""

import copy
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from onepunch.data.registry import Registry
from onepunch.data.scores import ScoreTable
from onepunch.groundtruth import lmeval_runner
from onepunch.groundtruth.lmeval_runner import RunResult
from onepunch.types import REGISTRY_COLUMNS

_spec = importlib.util.spec_from_file_location("add_model", Path(__file__).parents[1] / "scripts" / "add_model.py")
am = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(am)

# lm-eval results with all six benchmarks (shaped like tests/test_groundtruth_parse.py RESULTS)
RESULTS = {
    "results": {
        "leaderboard_bbh": {"acc_norm,none": 0.4, "acc_norm_stderr,none": 0.0066},
        "leaderboard_gpqa": {"acc_norm,none": 0.27, "acc_norm_stderr,none": "N/A"},
        "leaderboard_ifeval": {"prompt_level_strict_acc,none": 0.30, "prompt_level_strict_acc_stderr,none": 0.0197,
                               "inst_level_strict_acc,none": 0.42, "inst_level_strict_acc_stderr,none": "N/A"},
        "leaderboard_math_hard": {"exact_match,none": 0.05, "exact_match_stderr,none": 0.006},
        "leaderboard_mmlu_pro": {"acc,none": 0.15, "acc_stderr,none": 0.0033},
        "leaderboard_musr": {"acc_norm,none": 0.35, "acc_norm_stderr,none": 0.01},
    },
    "group_subtasks": {}, "n-samples": {},
}
PARAMS = {"org/small-a": 0.5, "org/small-b": 0.7, "org/big": 7.0, "org/missing": None}


class Fakes:
    def __init__(self):
        self.weights_calls: list[tuple] = []
        self.run_calls: list[tuple] = []
        self.results = RESULTS
        self.fail_run: set[str] = set()

    def enrich(self, entries, reg, cache, **kw):
        out = {}
        for e in entries:
            mid = e["model_id"]
            if mid == "org/missing":
                out[mid] = "missing"
                reg.upsert(self._row(e, on_hub=False), prefer="new", by_model=True)  # real code upserts these too
                continue
            reg.upsert(self._row(e), prefer="new", by_model=True)
            cache[mid] = []
            out[mid] = "ok"
        return out

    @staticmethod
    def _row(e, on_hub=True):
        row = {c: None for c in REGISTRY_COLUMNS}
        row.update(model_id=e["model_id"], revision="abc123", parents=[], params_b=PARAMS.get(e["model_id"], 0.5),
                   arch="LlamaForCausalLM", moe=False, merged=False, release_date="2024-01-01", dtype="bfloat16",
                   loader="hf", trust_remote_code=False, chat_template=bool(e.get("chat_template", False)),
                   on_hub=on_hub, tier="S", split="train")
        return pd.DataFrame([row], columns=list(REGISTRY_COLUMNS))

    def ensure_weights(self, model_id, revision="main", **kw):
        self.weights_calls.append((model_id, revision, kw))
        return type("W", (), {"location": "planned", "bytes": 1})()

    def run_model(self, spec, chat_template, cfg, *, force=False):
        self.run_calls.append((spec.model_id, chat_template, copy.copy(cfg), force))
        out = lmeval_runner.model_dir(spec.model_id, cfg.output_root)
        log = out / "lm_eval.log"
        if spec.model_id in self.fail_run:
            return RunResult(None, 1, False, 1.0, log)
        res = out / "sub" / "results_2026-01-01T00-00-00.json"
        res.parent.mkdir(parents=True, exist_ok=True)
        res.write_text(json.dumps(self.results))
        return RunResult(res, 0, False, 60.0, log)


@pytest.fixture
def env(tmp_path, monkeypatch):
    f = Fakes()
    monkeypatch.setattr(am.hub, "enrich_models", f.enrich)
    monkeypatch.setattr(am.weights, "ensure_weights", f.ensure_weights)
    monkeypatch.setattr(am.lmeval_runner, "run_model", f.run_model)
    (tmp_path / "splits.yaml").write_text("cutoff_date: '2099-01-01'\ntrain_min_models: 1\nexcluded_archs: ['T5*']\n")
    base = ["--registry", str(tmp_path / "reg.parquet"), "--scores", str(tmp_path / "scores.parquet"),
            "--hub-parents", str(tmp_path / "hub_parents.json"), "--splits", str(tmp_path / "splits.yaml"),
            "--out-dir", str(tmp_path / "runs"), "--store", str(tmp_path / "store"),
            "--benchmarks", "data/benchmarks.yaml"]
    f.base, f.tmp = base, tmp_path
    return f


def test_happy_path_writes_six_rows(env, capsys):
    code = am.main(["org/small-a", *env.base])
    assert code == 0
    t = ScoreTable.load(env.tmp / "scores.parquet").df
    assert len(t) == 6 and set(t["source"]) == {"ours"} and set(t["model_id"]) == {"org/small-a"}
    assert set(t["benchmark"]) == {"ifeval", "bbh", "math_lvl5", "gpqa", "mmlu_pro", "musr"}
    reg = Registry.load(env.tmp / "reg.parquet").df
    assert reg.loc[0, "split"] == "train" and reg.loc[0, "family"] == "org/small-a"
    assert env.weights_calls[0][0] == "org/small-a" and env.weights_calls[0][2]["dry_run"] is False
    out = capsys.readouterr().out
    assert "org/small-a" in out and "done" in out and "0.400" in out   # summary table, 3 decimals
    assert not (env.tmp / "split_overrides.yaml").exists()


def test_partial_results_need_allow_partial(env):
    env.results = {**RESULTS, "results": {k: v for k, v in RESULTS["results"].items() if k != "leaderboard_musr"}}
    assert am.main(["org/small-a", *env.base]) == 1
    assert not (env.tmp / "scores.parquet").exists()
    assert am.main(["org/small-a", "--allow-partial", *env.base]) == 0
    assert len(ScoreTable.load(env.tmp / "scores.parquet").df) == 5


def test_smoke_never_writes_scores(env):
    assert am.main(["org/small-a", "--smoke", "20", *env.base]) == 0
    assert not (env.tmp / "scores.parquet").exists()
    _, _, cfg, _ = env.run_calls[0]
    assert cfg.limit == 20 and cfg.output_root == am.paths.LMEVAL_SMOKE


def test_dry_run_writes_nothing(env, capsys):
    code = am.main(["org/small-a", "--dry-run", "--model-args", "enable_thinking=False", "--split", "val", *env.base])
    assert code == 0
    assert list(env.tmp.iterdir()) == [env.tmp / "splits.yaml"]   # no registry, scores, overrides, hub cache
    assert env.run_calls == [] and env.weights_calls[0][2]["dry_run"] is True
    out = capsys.readouterr().out
    assert "--model_args" in out and "enable_thinking=False" in out and "pretrained=org/small-a" in out


def test_size_check_rejects_large(env):
    assert am.main(["org/big", *env.base]) == 1
    assert env.run_calls == [] and env.weights_calls == []
    assert am.main(["org/big", "--allow-large", *env.base]) == 0
    assert len(env.run_calls) == 1


def test_failing_model_does_not_stop_the_batch(env, capsys):
    env.fail_run = {"org/small-a"}
    code = am.main(["org/small-a", "org/missing", "org/small-b", *env.base])
    assert code == 1
    assert [c[0] for c in env.run_calls] == ["org/small-a", "org/small-b"]
    t = ScoreTable.load(env.tmp / "scores.parquet").df
    assert set(t["model_id"]) == {"org/small-b"}
    reg = Registry.load(env.tmp / "reg.parquet").df
    assert "org/missing" not in set(reg["model_id"])   # unknown repos stay out of the registry
    out = capsys.readouterr().out
    assert "failed: missing" in out and "failed: lm-eval exit 1" in out and "done" in out


def test_exception_in_a_step_is_a_failure(env, monkeypatch):
    def boom(*a, **k):
        raise am.weights.WeightsError("no safetensors")
    monkeypatch.setattr(am.weights, "ensure_weights", boom)
    assert am.main(["org/small-a", "org/small-b", *env.base]) == 1
    assert env.run_calls == []


def test_split_flag_writes_override_file(env):
    assert am.main(["org/small-a", "--split", "val", "--skip-run", *env.base]) == 0
    text = (env.tmp / "split_overrides.yaml").read_text()
    assert text.startswith("#") and "machine" in text.splitlines()[1].lower() + text.splitlines()[0].lower()
    assert yaml.safe_load(text) == {"org/small-a": "val"}
    assert Registry.load(env.tmp / "reg.parquet").df.loc[0, "split"] == "val"
    assert env.run_calls == [] and not (env.tmp / "scores.parquet").exists()   # --skip-run
    assert am.main(["org/small-b", "--split", "testB", "--skip-run", *env.base]) == 0
    assert yaml.safe_load((env.tmp / "split_overrides.yaml").read_text()) == {"org/small-a": "val", "org/small-b": "testB"}


def test_list_entries_chat_template_args_split_and_only_split(env):
    lst = env.tmp / "list.yaml"
    lst.write_text(yaml.safe_dump({"models": [
        {"model_id": "org/small-a", "chat_template": True, "lmeval_model_args": {"enable_thinking": False}},
        {"model_id": "org/small-b", "chat_template": False, "split": "val"}]}))
    assert am.main(["--list", str(lst), "--only-split", "train", *env.base]) == 0
    assert [c[0] for c in env.run_calls] == ["org/small-a"]   # small-b is val -> skipped
    _, chat, cfg, _ = env.run_calls[0]
    assert chat is True and cfg.model_args_extra == {"enable_thinking": False}
    assert yaml.safe_load((env.tmp / "split_overrides.yaml").read_text()) == {"org/small-b": "val"}
    # CLI flags win over the entry
    env.run_calls.clear()
    assert am.main(["org/small-a", "--list", str(lst), "--chat-template", "off", "--model-args", "enable_thinking=True",
                    "--force-rerun", *env.base]) == 0
    _, chat, cfg, force = env.run_calls[0]
    assert chat is False and cfg.model_args_extra == {"enable_thinking": True} and force is True
    assert len(env.run_calls) == 1


def test_parse_model_args():
    assert am.parse_model_args("a=1,enable_thinking=False,name=x") == {"a": 1, "enable_thinking": False, "name": "x"}
    assert am.parse_model_args(None) == {}
