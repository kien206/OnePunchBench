"""Run lm-eval's `leaderboard` suite (OLL v2 protocol) and parse its results.

lm-eval lives in a separate conda env (its `math` extra conflicts with Hydra's antlr pin),
so it is only ever called through a subprocess; its path is `$ONEPUNCH_LMEVAL_BIN`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from onepunch.data.benchmarks import Benchmark, sampling_se
from onepunch.types import SCORE_COLUMNS, ModelSpec

DEFAULT_LMEVAL_BIN = "/media/volume/DoubleSteeringLLM/miniconda3/envs/onepunch-eval/bin/lm_eval"
PROTOCOL = "oll_v2"


def lmeval_bin() -> str:
    return os.environ.get("ONEPUNCH_LMEVAL_BIN", DEFAULT_LMEVAL_BIN)


@dataclass
class LmEvalConfig:
    tasks: str = "leaderboard"
    batch_size: str = "auto"
    output_root: str = "data/lmeval_runs"
    log_samples: bool = False
    device: str | None = None
    extra_args: list[str] = field(default_factory=list)
    model_args_extra: dict[str, Any] = field(default_factory=dict)  # appended to --model_args as k=v
    limit: int | None = None            # --limit (smoke runs)
    use_cache: bool = True              # --use_cache <out>/lm_cache/: a crashed run resumes
    # Fixed batch size for the generation tasks (IFEval, MATH-hard). With batch_size="auto", lm-eval sizes
    # the generation batch for the model's full context window and gets 1 (~11 h per model). If set and
    # tasks == "leaderboard", run_model runs the generation tasks with this batch size and the
    # loglikelihood tasks with `batch_size` (auto sizes them by the longest real request, so no OOM),
    # then merges both results files into <out>/results_merged.json.
    gen_batch_size: int | None = None


GEN_TASKS = ("leaderboard_ifeval", "leaderboard_math_hard")
LL_TASKS = ("leaderboard_bbh", "leaderboard_gpqa", "leaderboard_musr", "leaderboard_mmlu_pro")
MERGED = "results_merged.json"
_MERGE_KEYS = ("results", "groups", "group_subtasks", "configs", "versions", "n-shot", "higher_is_better", "n-samples")


@dataclass
class RunResult:
    results: Path | None
    exit_code: int | None
    reused: bool
    duration_s: float | None
    log: Path


def model_dir(model_id: str, output_root: str | Path) -> Path:
    """data/lmeval_runs/<org>__<name>; lm-eval then nests its own subfolder inside."""
    return Path(output_root) / model_id.replace("/", "__")


def build_command(spec: ModelSpec, chat_template: bool, cfg: LmEvalConfig | None = None) -> list[str]:
    """lm-eval command for one model under the pinned OLL v2 protocol.

    HF backend, the dtype and revision of the spec, task defaults for shots,
    chat template + multi-turn few-shot iff `chat_template` (the archive's column).
    """
    cfg = cfg or LmEvalConfig()
    model_args = f"pretrained={spec.model_id},revision={spec.revision},dtype={spec.dtype}"
    if spec.trust_remote_code:
        model_args += ",trust_remote_code=True"
    for k, v in cfg.model_args_extra.items():
        model_args += f",{k}={v}"   # bools print as True/False; lm-eval parses them case-insensitively
    cmd = [lmeval_bin(), "--model", "hf", "--model_args", model_args, "--tasks", cfg.tasks,
           "--batch_size", cfg.batch_size, "--output_path", str(model_dir(spec.model_id, cfg.output_root))]
    if chat_template:
        cmd += ["--apply_chat_template", "--fewshot_as_multiturn"]
    if spec.trust_remote_code:
        cmd += ["--trust_remote_code"]
    if cfg.log_samples:
        cmd += ["--log_samples"]
    if cfg.device:
        cmd += ["--device", cfg.device]
    if cfg.limit is not None:
        cmd += ["--limit", str(cfg.limit)]
    if cfg.use_cache:  # lm-eval appends "_rank0.db" to this prefix (it creates the folder)
        cmd += ["--use_cache", str(_cache_dir(spec.model_id, cfg)) + "/"]
    return cmd + list(cfg.extra_args)


def _cache_dir(model_id: str, cfg: LmEvalConfig) -> Path:
    return model_dir(model_id, cfg.output_root) / "lm_cache"


def run_lmeval(cmd: list[str], log_path: str | Path | None = None, env: dict | None = None) -> int:
    """Run lm-eval as a subprocess (stdout/stderr to log_path if given); return its exit code.

    `env` is merged over os.environ.
    """
    full_env = {**os.environ, **env} if env else None
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab") as f:
            return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=full_env).returncode
    return subprocess.run(cmd, env=full_env).returncode


_VERSIONS: dict[str, str] = {}


def lmeval_version() -> str | None:
    """Version of the lm_eval installed next to `lmeval_bin()` (asked from its own python; cached)."""
    binp = lmeval_bin()
    if binp in _VERSIONS:
        return _VERSIONS[binp]
    py = Path(binp).parent / "python"
    try:
        out = subprocess.run([str(py), "-c", "import importlib.metadata as m; print(m.version('lm_eval'))"],
                             capture_output=True, text=True, timeout=60)
        v = out.stdout.strip().splitlines()[-1] if out.returncode == 0 and out.stdout.strip() else None
    except Exception:
        v = None
    if v:
        _VERSIONS[binp] = v
    return v


def write_status(out_dir: str | Path, **fields: Any) -> Path:
    """Merge `fields` into <out_dir>/status.json (created if absent)."""
    path = Path(out_dir) / "status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = read_status(out_dir)
    data.update(fields)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=str))
    os.replace(tmp, path)
    return path


def read_status(out_dir: str | Path) -> dict:
    """<out_dir>/status.json as a dict; {} if absent or unreadable."""
    path = Path(out_dir) / "status.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def find_results(out_dir: str | Path) -> Path | None:
    """Newest results_*.json below out_dir (lm-eval writes <out>/<model>/results_<timestamp>.json)."""
    files = sorted(Path(out_dir).rglob("results_*.json"), key=lambda p: (p.stat().st_mtime, p.name))
    return files[-1] if files else None


def _num(x: Any) -> float:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else float("nan")


def _metric(res: Mapping[str, Any], name: str) -> tuple[float, float]:
    """(value, stderr) of one metric of an lm-eval result block; stderr NaN if "N/A"/absent."""
    return _num(res.get(f"{name},none")), _num(res.get(f"{name}_stderr,none"))


def parse_results(
    results: Mapping[str, Any] | str | Path,
    model_id: str,
    revision: str,
    benchmarks: Mapping[str, Benchmark],
    run_date: str | None = None,
) -> pd.DataFrame:
    """lm-eval 0.4 results JSON -> long-format score rows (source="ours").

    Per benchmark the block `results[bench.lm_eval_task]` (the group aggregate) is read.
    score = mean of bench.metrics (ifeval: prompt_level_strict_acc and inst_level_strict_acc);
    stderr = lm-eval's stderr if the benchmark has one metric and it is numeric, else
    the binomial sampling error with n_items. Benchmarks missing from the JSON are skipped.
    """
    if not isinstance(results, Mapping):
        results = json.loads(Path(results).read_text())
    blocks = {**(results.get("groups") or {}), **(results.get("results") or {})}
    n_samples = results.get("n-samples") or {}
    run_date = run_date or date.today().isoformat()
    rows = []
    for name, b in benchmarks.items():
        blk = blocks.get(b.lm_eval_task)
        if blk is None:
            continue
        vals = [_metric(blk, m) for m in b.metrics]
        if any(np.isnan(v) for v, _ in vals):
            continue
        score = float(np.mean([v for v, _ in vals]))
        se = vals[0][1] if len(vals) == 1 else float("nan")
        n = b.n_items
        leaves = (results.get("group_subtasks") or {}).get(b.lm_eval_task) or [b.lm_eval_task]
        sub = [n_samples[t] for t in leaves if t in n_samples]
        if sub:  # items actually evaluated (smaller than the full set under --limit)
            n = int(sum(s.get("effective", s.get("original", 0)) for s in sub))
        if np.isnan(se):
            se = float(sampling_se(score, n))
        rows.append({"model_id": model_id, "revision": revision, "benchmark": name, "score": score,
                     "stderr": se, "n_items": n, "source": "ours", "protocol_version": PROTOCOL,
                     "date": run_date})
    return pd.DataFrame(rows, columns=list(SCORE_COLUMNS))


def run_model(spec: ModelSpec, chat_template: bool, cfg: LmEvalConfig, *, force: bool = False) -> RunResult:
    """Run lm-eval for one model unless a results_*.json already exists (reused unless `force`).

    Writes <out>/status.json. The resumable lm_cache folder is deleted only after a successful run
    (exit code 0 and a new results file).
    """
    if cfg.gen_batch_size and cfg.tasks == "leaderboard":
        return _run_split(spec, chat_template, cfg, force=force)
    out = model_dir(spec.model_id, cfg.output_root)
    log = out / "lm_eval.log"
    existing = find_results(out)
    if existing is not None and not force:
        return RunResult(existing, None, True, None, log)
    cmd = build_command(spec, chat_template, cfg)
    started = time.time()
    code = run_lmeval(cmd, log_path=log)
    duration = time.time() - started
    res = find_results(out)
    if res is not None and res.stat().st_mtime < started - 1:  # stale file from an earlier run
        res = None
    ok = code == 0 and res is not None
    write_status(out, command=cmd, lm_eval_version=lmeval_version(), chat_template=chat_template,
                 model_args_extra=dict(cfg.model_args_extra), limit=cfg.limit,
                 started=datetime.fromtimestamp(started).isoformat(timespec="seconds"),
                 finished=datetime.now().isoformat(timespec="seconds"), duration_s=round(duration, 1),
                 exit_code=code, results=str(res) if res else None)
    if ok and cfg.use_cache:
        shutil.rmtree(_cache_dir(spec.model_id, cfg), ignore_errors=True)
    return RunResult(res if ok else None, code, False, duration, log)


def merge_results(paths: list[Path]) -> dict[str, Any]:
    """Union of several lm-eval results JSONs (disjoint task sets) in the shape parse_results reads."""
    docs = [json.loads(Path(p).read_text()) for p in paths]
    out: dict[str, Any] = {k: v for k, v in docs[0].items() if k not in _MERGE_KEYS}
    for k in _MERGE_KEYS:
        merged: dict[str, Any] = {}
        for d in docs:
            merged.update(d.get(k) or {})
        out[k] = merged
    out["merged_from"] = [str(p) for p in paths]
    return out


def _run_split(spec: ModelSpec, chat_template: bool, cfg: LmEvalConfig, *, force: bool = False) -> RunResult:
    """Generation tasks with cfg.gen_batch_size, loglikelihood tasks with cfg.batch_size, then merge.

    Parts live in <out>/gen/ and <out>/ll/ (each with its own log, status.json and lm_cache); a finished
    part is reused, so a crashed run resumes. The merged file <out>/results_merged.json is the result.
    """
    out = model_dir(spec.model_id, cfg.output_root)
    merged = out / MERGED
    if merged.exists() and not force:
        return RunResult(merged, None, True, None, out / "lm_eval.log")
    parts = {
        "gen": replace(cfg, tasks=",".join(GEN_TASKS), batch_size=str(cfg.gen_batch_size), gen_batch_size=None,
                       output_root=str(out / "gen")),
        "ll": replace(cfg, tasks=",".join(LL_TASKS), gen_batch_size=None, output_root=str(out / "ll")),
    }
    started, total, files, reused = time.time(), 0.0, {}, True
    for name, pcfg in parts.items():
        r = run_model(spec, chat_template, pcfg, force=force)
        total += r.duration_s or 0.0
        reused &= r.reused
        if r.results is None:
            write_status(out, failed_part=name, exit_code=r.exit_code, part_log=str(r.log), results=None,
                         gen_batch_size=cfg.gen_batch_size, batch_size=cfg.batch_size)
            return RunResult(None, r.exit_code, False, total, r.log)
        files[name] = r.results
    out.mkdir(parents=True, exist_ok=True)
    tmp = merged.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merge_results(list(files.values())), indent=1, default=str))
    os.replace(tmp, merged)
    write_status(out, parts={k: str(v) for k, v in files.items()}, gen_batch_size=cfg.gen_batch_size,
                 batch_size=cfg.batch_size, lm_eval_version=lmeval_version(), chat_template=chat_template,
                 model_args_extra=dict(cfg.model_args_extra), limit=cfg.limit, duration_s=round(total, 1),
                 finished=datetime.now().isoformat(timespec="seconds"), exit_code=0, results=str(merged),
                 failed_part=None)
    return RunResult(merged, 0, reused, total, out / "lm_eval.log")
