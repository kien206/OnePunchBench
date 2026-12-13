import json
import os

import pytest

from onepunch.groundtruth import lmeval_runner as lr
from onepunch.groundtruth.lmeval_runner import (
    LmEvalConfig, build_command, model_dir, read_status, run_model, write_status)
from onepunch.types import ModelSpec

SPEC = ModelSpec(model_id="o/m", revision="sha", dtype="bfloat16")


def test_build_command_extras(tmp_path):
    cfg = LmEvalConfig(output_root=str(tmp_path), model_args_extra={"enable_thinking": False, "x": 3}, limit=20)
    cmd = build_command(SPEC, True, cfg)
    ma = cmd[cmd.index("--model_args") + 1]
    assert ma.endswith(",enable_thinking=False,x=3")
    assert cmd[cmd.index("--limit") + 1] == "20"
    assert cmd[cmd.index("--use_cache") + 1] == str(tmp_path / "o__m" / "lm_cache") + "/"
    cmd = build_command(SPEC, False, LmEvalConfig(output_root=str(tmp_path), use_cache=False))
    assert "--limit" not in cmd and "--use_cache" not in cmd and "--apply_chat_template" not in cmd


def test_status_roundtrip(tmp_path):
    assert read_status(tmp_path) == {}
    write_status(tmp_path, a=1)
    write_status(tmp_path, b=2, a=3)
    assert read_status(tmp_path) == {"a": 3, "b": 2}


@pytest.fixture
def fake_run(monkeypatch):
    state = {"code": 0, "write": True, "n": 0}
    monkeypatch.setattr(lr, "lmeval_version", lambda: "0.4.13")

    def run(cmd, log_path=None, env=None):
        state["n"] += 1
        out = model_dir(SPEC.model_id, state["root"])
        (out / "lm_cache").mkdir(parents=True, exist_ok=True)
        (out / "lm_cache" / "_rank0.db").write_text("x")
        if state["write"]:
            d = out / "o__m"
            d.mkdir(exist_ok=True)
            (d / "results_2026.json").write_text("{}")
        return state["code"]

    monkeypatch.setattr(lr, "run_lmeval", run)
    return state


def test_run_model_reuse_and_force(tmp_path, fake_run):
    fake_run["root"] = str(tmp_path)
    cfg = LmEvalConfig(output_root=str(tmp_path), model_args_extra={"enable_thinking": False}, limit=5)
    r = run_model(SPEC, True, cfg)
    assert not r.reused and r.results is not None and r.exit_code == 0 and fake_run["n"] == 1
    st = read_status(model_dir("o/m", tmp_path))
    assert st["exit_code"] == 0 and st["lm_eval_version"] == "0.4.13" and st["chat_template"] is True
    assert st["limit"] == 5 and st["model_args_extra"] == {"enable_thinking": False}
    assert st["results"] == str(r.results) and isinstance(st["command"], list) and st["duration_s"] >= 0
    assert not (model_dir("o/m", tmp_path) / "lm_cache").exists()  # cleaned after success
    r2 = run_model(SPEC, True, cfg)
    assert r2.reused and r2.results == r.results and fake_run["n"] == 1
    r3 = run_model(SPEC, True, cfg, force=True)
    assert not r3.reused and fake_run["n"] == 2


def test_cache_kept_on_failure(tmp_path, fake_run):
    fake_run.update(root=str(tmp_path), code=1, write=False)
    r = run_model(SPEC, False, LmEvalConfig(output_root=str(tmp_path)))
    assert r.results is None and r.exit_code == 1
    out = model_dir("o/m", tmp_path)
    assert (out / "lm_cache" / "_rank0.db").exists() and read_status(out)["exit_code"] == 1
    fake_run.update(code=0)  # exit 0 but no results file: still keep the cache
    r = run_model(SPEC, False, LmEvalConfig(output_root=str(tmp_path)))
    assert r.results is None and (out / "lm_cache").exists()


def test_split_run_merges_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(lr, "lmeval_version", lambda: "0.4.13")
    calls = []
    fail = {"ll": True}

    def run(cmd, log_path=None, env=None):
        out = cmd[cmd.index("--output_path") + 1]
        tasks = cmd[cmd.index("--tasks") + 1]
        part = "gen" if "ifeval" in tasks else "ll"
        calls.append((part, cmd[cmd.index("--batch_size") + 1]))
        if part == "ll" and fail["ll"]:
            return 1
        d = os.path.join(out, "o__m")
        os.makedirs(d, exist_ok=True)
        blk = {f"leaderboard_{'ifeval' if part == 'gen' else 'bbh'}": {"x,none": 1.0}}
        with open(os.path.join(d, "results_2026.json"), "w") as f:
            json.dump({"results": blk, "n-samples": {part: {"effective": 1}}, "config": {"model": "hf"}}, f)
        return 0

    monkeypatch.setattr(lr, "run_lmeval", run)
    cfg = LmEvalConfig(output_root=str(tmp_path), gen_batch_size=32)
    r = run_model(SPEC, True, cfg)
    assert r.results is None and calls == [("gen", "32"), ("ll", "auto")]
    out = model_dir("o/m", tmp_path)
    assert read_status(out)["failed_part"] == "ll"
    fail["ll"] = False
    r = run_model(SPEC, True, cfg)  # gen part reused, ll part runs
    assert calls[2:] == [("ll", "auto")] and r.results == out / "results_merged.json"
    doc = json.loads(r.results.read_text())
    assert set(doc["results"]) == {"leaderboard_ifeval", "leaderboard_bbh"} and set(doc["n-samples"]) == {"gen", "ll"}
    assert doc["config"] == {"model": "hf"} and len(doc["merged_from"]) == 2
    st = read_status(out)
    assert st["exit_code"] == 0 and st["gen_batch_size"] == 32 and st["failed_part"] is None
    r2 = run_model(SPEC, True, cfg)
    assert r2.reused and len(calls) == 3


def test_split_only_for_full_suite(tmp_path, fake_run):
    fake_run["root"] = str(tmp_path)
    r = run_model(SPEC, False, LmEvalConfig(output_root=str(tmp_path), tasks="leaderboard_bbh", gen_batch_size=32))
    assert r.results is not None and fake_run["n"] == 1
