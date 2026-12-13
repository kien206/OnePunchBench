"""Add models to the registry and score them with our own lm-eval run (OLL v2 protocol).

    python scripts/add_model.py Qwen/Qwen3-0.6B --model-args enable_thinking=False
    python scripts/add_model.py --list data/models/expansion_r2.yaml --only-split train
    python scripts/add_model.py --list data/models/expansion_r2.yaml --dry-run       # plan only, writes nothing
    python scripts/add_model.py Qwen/Qwen3-0.6B --smoke 20                           # 20 items per task, never scored

Per model, in order (one failing model never stops the batch):
  1. Hub metadata -> registry row (gated / missing: report and skip);
  2. checks: size <= --max-params-b, loader hf, architecture not excluded;
  3. split: --split / entry `split` goes to data/split_overrides.yaml, then assign_splits on the whole
     registry and the registry is saved (--skip-run stops here);
  4. chat template: --chat-template on|off, or the entry field, or the registry value;
  5. weights into the second-volume store, linked into the HF cache;
  6. lm-eval (reused when a results file exists; --force-rerun). Generation tasks run with
     --gen-batch-size 32, loglikelihood tasks with --batch-size auto; the two results are merged;
  7. results -> the six benchmark rows (source=ours) -> scores saved after each model, so a batch resumes.
A table of all models is printed at the end; the exit code is 1 if any model failed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Sequence

import yaml

import onepunch  # noqa: F401,E402  (loads .env: HF_TOKEN, HF_HOME) before huggingface_hub
from onepunch.data import hub, paths, weights  # noqa: E402
from onepunch.data.benchmarks import load_benchmarks  # noqa: E402
from onepunch.data.registry import Registry  # noqa: E402
from onepunch.data.scores import ScoreTable  # noqa: E402
from onepunch.data.splits import assign_splits, load_splits_config  # noqa: E402
from onepunch.groundtruth import lmeval_runner  # noqa: E402
from onepunch.types import SPLITS  # noqa: E402

OVERRIDES_HEADER = ("# Per-model split overrides, written by scripts/add_model.py (--split or a model-list `split:`).\n"
                    "# Machine-written: edit with care. Merged into `overrides` of splits.yaml (this file wins).\n")
OK_STATUS = ("ok", "cached")


def parse_model_args(text: str | None) -> dict[str, Any]:
    """'a=1,enable_thinking=False' -> {'a': 1, 'enable_thinking': False} (values typed by YAML)."""
    out: dict[str, Any] = {}
    for part in filter(None, (text or "").split(",")):
        k, _, v = part.partition("=")
        out[k.strip()] = yaml.safe_load(v) if v.strip() else True
    return out


def read_overrides(path: Path) -> dict[str, str]:
    return dict(yaml.safe_load(path.read_text()) or {}) if path.exists() else {}


def write_overrides(path: Path, overrides: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(OVERRIDES_HEADER + yaml.safe_dump(dict(sorted(overrides.items())), sort_keys=True,
                                                      default_flow_style=False))


def fmt_table(rows: list[dict[str, Any]], bench: Sequence[str]) -> str:
    head = ["model", "family", "split", "status", "min", *bench]
    body = []
    for r in rows:
        body.append([r["model_id"], r.get("family") or "-", r.get("split") or "-", r["status"],
                     "-" if r.get("minutes") is None else f"{r['minutes']:.1f}",
                     *[f"{r['scores'][b]:.3f}" if b in r.get("scores", {}) else "-" for b in bench]])
    w = [max(len(str(x[i])) for x in [head, *body]) for i in range(len(head))]
    return "\n".join("  ".join(str(c).ljust(w[i]) for i, c in enumerate(line)) for line in [head, *body])


class Batch:
    """State shared by the models of one invocation (registry, scores, caches, paths)."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.dry = bool(args.dry_run)
        self.reg = Registry.load(args.registry) if Path(args.registry).exists() else Registry()
        hp = Path(args.hub_parents)
        self.cache: dict[str, list[str]] = json.loads(hp.read_text()) if hp.exists() else {}
        self.table = ScoreTable.load(args.scores) if Path(args.scores).exists() else ScoreTable()
        self.benchmarks = load_benchmarks(args.benchmarks)
        self.splits_path = Path(args.splits)
        self.overrides_path = Path(args.split_overrides) if args.split_overrides \
            else self.splits_path.with_name("split_overrides.yaml")
        self.overrides = read_overrides(self.overrides_path)

    # ---- step 3 ----
    def assign(self) -> None:
        cfg = load_splits_config(self.splits_path)
        cfg["overrides"] = {**(cfg.get("overrides") or {}), **self.overrides}
        self.reg = Registry(assign_splits(self.reg.df, cfg, self.cache))

    def save_registry(self) -> None:
        if self.dry:
            return
        self.reg.save(self.args.registry)
        hp = Path(self.args.hub_parents)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(json.dumps(self.cache, indent=0, sort_keys=True))

    def row(self, model_id: str) -> dict[str, Any]:
        d = self.reg.df
        return d[d["model_id"] == model_id].iloc[0].to_dict()

    # ---- one model ----
    def run(self, entry: dict[str, Any]) -> dict[str, Any]:
        mid = entry["model_id"]
        res: dict[str, Any] = {"model_id": mid, "family": None, "split": None, "status": "?", "minutes": None,
                               "scores": {}}
        t0 = time.time()
        try:
            self._run(entry, res)
        except Exception as e:  # one failing model never stops the batch
            res["status"] = f"failed: {type(e).__name__}: {e}"[:160]
        res["minutes"] = (time.time() - t0) / 60
        print(f"[{mid}] {res['status']} (split={res['split']}, {res['minutes']:.1f} min)", flush=True)
        return res

    def _run(self, entry: dict[str, Any], res: dict[str, Any]) -> None:
        a, mid = self.args, entry["model_id"]
        backup = (self.reg.df.copy(), {k: list(v) for k, v in self.cache.items()})
        status = hub.enrich_models([entry], self.reg, self.cache, want_tokenizer=not self.dry).get(mid, "error")
        if status.startswith("tokenizer_error"):
            print(f"[{mid}] warning: {status}", flush=True)
        elif status not in OK_STATUS:
            self.reg.df, self.cache = backup[0], backup[1]  # keep typos / gated repos out of the registry
            res["status"] = f"failed: {status}"
            return
        row = self.row(mid)
        # 2. checks
        p = row.get("params_b")
        if p is not None and p == p and p > a.max_params_b and not a.allow_large:
            res["status"] = f"failed: {p:.2f}B params > --max-params-b {a.max_params_b} (use --allow-large)"
            return
        if row.get("loader") not in (None, "hf"):
            res["status"] = f"failed: loader {row.get('loader')!r} is not supported"
            return
        excl = (load_splits_config(self.splits_path).get("excluded_archs")) or []
        arch = row.get("arch")
        if isinstance(arch, str) and any(fnmatchcase(arch, pat) for pat in excl):
            res["status"] = f"failed: architecture {arch} cannot be scored"
            return
        # 3. split
        split = a.split or entry.get("split")
        if split:
            if split not in SPLITS:
                raise ValueError(f"split {split!r} not in {SPLITS}")
            if self.overrides.get(mid) != split:
                self.overrides[mid] = split
                if not self.dry:
                    write_overrides(self.overrides_path, self.overrides)
        self.assign()
        self.save_registry()
        row = self.row(mid)
        res["family"], res["split"] = row["family"], row["split"]
        if row["split"] == "excluded":
            print(f"[{mid}] warning: split is 'excluded' (family too small or unscorable); scoring anyway", flush=True)
        if a.only_split and row["split"] != a.only_split:
            res["status"] = f"skipped: split {row['split']} != {a.only_split}"
            return
        if a.skip_run:
            res["status"] = "registered"
            return
        # 4. chat template
        chat = entry["chat_template"] if entry.get("chat_template") is not None else bool(row.get("chat_template"))
        # 5. weights
        spec = self.reg.spec(mid)
        info = weights.ensure_weights(mid, spec.revision, store=a.store, dry_run=self.dry)
        if self.dry and info is not None:
            print(f"[{mid}] weights: {getattr(info, 'location', '?')}, planned bytes {getattr(info, 'bytes', None)}")
        # 6. lm-eval
        extra = {**(entry.get("lmeval_model_args") or {}), **parse_model_args(a.model_args)}
        cfg = lmeval_runner.LmEvalConfig(
            batch_size=a.batch_size, output_root=paths.LMEVAL_SMOKE if a.smoke else a.out_dir,
            model_args_extra=extra, limit=a.smoke, gen_batch_size=a.gen_batch_size or None)
        if self.dry:
            if cfg.gen_batch_size:  # two lm-eval calls: generation tasks, then loglikelihood tasks
                out = lmeval_runner.model_dir(mid, cfg.output_root)
                cmds = [lmeval_runner.build_command(spec, chat, lmeval_runner.LmEvalConfig(
                            **{**cfg.__dict__, "tasks": ",".join(tasks), "batch_size": bs,
                               "gen_batch_size": None, "output_root": str(out / part)}))
                        for part, tasks, bs in (("gen", lmeval_runner.GEN_TASKS, str(cfg.gen_batch_size)),
                                                ("ll", lmeval_runner.LL_TASKS, cfg.batch_size))]
            else:
                cmds = [lmeval_runner.build_command(spec, chat, cfg)]
            print(f"[{mid}] chat_template={chat} split={row['split']}\n  " + "\n  ".join(" ".join(c) for c in cmds))
            res["status"] = "dry-run"
            return
        run = lmeval_runner.run_model(spec, chat, cfg, force=a.force_rerun)
        if run.results is None:
            res["status"] = f"failed: lm-eval exit {run.exit_code}, see {run.log}"
            return
        # 7. scores
        rows = lmeval_runner.parse_results(run.results, mid, spec.revision, self.benchmarks)
        res["scores"] = dict(zip(rows["benchmark"], rows["score"]))
        missing = [b for b in self.benchmarks if b not in res["scores"]]
        if a.smoke:
            res["status"] = "smoke" + (f" (missing {','.join(missing)})" if missing else "")
            return
        if missing and not a.allow_partial:
            res["status"] = f"failed: partial results, missing {','.join(missing)} (not written)"
            return
        self.table.append(rows)
        self.table.save(a.scores)
        res["status"] = "done" + (" (reused)" if run.reused else "") + (f" (partial: {','.join(missing)})" if missing else "")


def build_entries(args: argparse.Namespace) -> list[dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    if args.list:
        for e in hub.load_entries([args.list]):
            entries[e["model_id"]] = e
    for mid in args.models:  # CLI ids; CLI flags win over entry fields
        entries[mid] = dict(entries.get(mid, {"model_id": mid}))
    for mid in args.models or []:
        e = entries[mid]
        if args.family:
            e["family"] = args.family
        if args.trust_remote_code:
            e["trust_remote_code"] = True
    if args.models and args.list:  # ids on the command line select from the list
        entries = {m: entries[m] for m in args.models}
    return list(entries.values())


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="Hub model ids")
    ap.add_argument("--list", help="model-list YAML (data/models/*.yaml)")
    ap.add_argument("--only-split", help="with --list: run only models whose assigned split is this")
    ap.add_argument("--chat-template", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--model-args", help="extra lm-eval model args, e.g. enable_thinking=False,foo=1")
    ap.add_argument("--split", help="force this split for the given ids (written to split_overrides.yaml)")
    ap.add_argument("--family", help="family (root model) for the given ids")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--max-params-b", type=float, default=2.1)
    ap.add_argument("--allow-large", action="store_true", help="ignore --max-params-b")
    ap.add_argument("--dry-run", action="store_true", help="Hub metadata only; print the plan, write nothing")
    ap.add_argument("--smoke", type=int, metavar="N", help="N items per task into the smoke folder; never scored")
    ap.add_argument("--skip-run", action="store_true", help="stop after the registry / split step")
    ap.add_argument("--force-rerun", action="store_true", help="run lm-eval even if a results file exists")
    ap.add_argument("--allow-partial", action="store_true", help="write scores although some benchmarks are missing")
    ap.add_argument("--batch-size", default="auto", help="lm-eval batch size of the loglikelihood tasks")
    ap.add_argument("--gen-batch-size", type=int, default=32,
                    help="fixed batch size of the generation tasks (IFEval, MATH); 0 = one lm-eval call with --batch-size")
    ap.add_argument("--registry", default=paths.REGISTRY)
    ap.add_argument("--scores", default=paths.SCORES)
    ap.add_argument("--hub-parents", default=paths.HUB_PARENTS)
    ap.add_argument("--splits", default=paths.SPLITS)
    ap.add_argument("--split-overrides", help="default: split_overrides.yaml next to --splits")
    ap.add_argument("--benchmarks", default=paths.BENCHMARKS)
    ap.add_argument("--out-dir", default=paths.LMEVAL_RUNS)
    ap.add_argument("--store", default=paths.WEIGHTS_STORE, help="second-volume weights store")
    args = ap.parse_args(argv)
    if not args.models and not args.list:
        ap.error("give model ids or --list")

    entries = build_entries(args)
    batch = Batch(args)
    results = []
    for e in entries:
        if args.chat_template != "auto" and e["model_id"] in args.models:  # CLI flag wins over the entry
            e["chat_template"] = args.chat_template == "on"
        results.append(batch.run(e))
    print("\n" + fmt_table(results, list(batch.benchmarks)))
    failed = [r["model_id"] for r in results if r["status"].startswith("failed")]
    if failed:
        print(f"\n{len(failed)} model(s) failed: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
