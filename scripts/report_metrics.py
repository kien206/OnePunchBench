"""Print the metrics of a train.py run as a table (MAE / RMSE in score points, Spearman, Pearson), then
the prompt next to the prompt-free baselines (train.baselines) on the same models.

Rows `train` (in-sample fit of the final readout) and `train_lofo` (leave-one-family-out predictions
on the training models) are the training metrics; the other rows are the evaluation splits.

    python scripts/report_metrics.py runs/<date>/<time>_train          # one run
    python scripts/report_metrics.py runs/2026-10-17/*_train           # several runs, one block each
    python scripts/report_metrics.py RUN --per rmse                    # per-benchmark columns: rmse
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PER_METRICS = ("mae", "rmse", "spearman", "pearson")
_TRAIN = ("train", "train_lofo")


def _order(splits) -> list[str]:
    return [s for s in _TRAIN if s in splits] + sorted(s for s in splits if s not in _TRAIN)


def report(run_dir: Path, per: str = "mae") -> None:
    m = json.loads((run_dir / "metrics.json").read_text())
    splits = _order({k.split("/")[1] for k in m if k.startswith("eval/")})
    benches = sorted({k.split("/")[3] for k in m if k.startswith("eval/") and k.count("/") == 3
                      and k.split("/")[2] == "rmse" and k.split("/")[3] != "mean"})
    print(f"== {run_dir}  (steps run: {m.get('steps_run')}, prompt changed: {m.get('prompt_changed')})")
    if m.get("metrics_complete") is False:
        print("   INCOMPLETE: the run stopped during the evaluation; splits or baselines are missing")
    head = (f"{'split':10s} {'n':>4s} {'skip':>4s} {'MAE':>6s} {'RMSE':>6s} {'Spearman':>8s} {'Pearson':>8s} "
            f"{'Pearson 95% CI':>16s}  " + " ".join(f"{b[:8]:>8s}" for b in benches))
    print(head + "\n" + "-" * len(head))
    for s in splits:
        g = lambda k, d=float("nan"): m.get(f"eval/{s}/{k}", d)  # noqa: E731
        if f"eval/{s}/error" in m:
            print(f"{s:10s} failed: {m[f'eval/{s}/error']}")
            continue
        ci = f"[{g('pearson/mean_ci_lo'):.2f}, {g('pearson/mean_ci_hi'):.2f}]"
        fmt = "8.2f" if per in ("mae", "rmse") else "8.3f"
        print(f"{s:10s} {int(g('n_models', 0)):4d} {int(g('n_failed', 0)):4d} {g('mae/mean'):6.2f} "
              f"{g('rmse/mean'):6.2f} {g('spearman/mean'):8.3f} {g('pearson/mean'):8.3f} {ci:>16s}  "
              + " ".join(format(g(f"{per}/{b}"), fmt) for b in benches))
    print(f"(MAE / RMSE in score points on the 0-100 scale; per-benchmark columns are {per}; "
          "train = in-sample fit, train_lofo = held-out families)\n")
    report_baselines(m, splits)


def report_baselines(m: dict, splits: list[str]) -> None:
    names = sorted({k.split("/")[1] for k in m if k.startswith("baseline/")})
    if not names:
        return
    f = lambda x, w=8, p=3: f"{x:{w}.{p}f}" if x is not None else f"{'-':>{w}s}"  # noqa: E731
    lofo = "  ".join(f"{n} {f(m.get(f'baseline/{n}/train/lofo_loss'), 0)}" for n in names)
    print(f"train lofo loss (CV, lambda0 selection): prompt {f(m.get('train/lofo_loss'), 0)}  {lofo}"
          f"   selection loss: initial {f(m.get('select/init_loss'), 0)}, best {f(m.get('select/best_loss'), 0)}")
    head = f"{'split':10s} {'predictor':12s} {'loss':>8s} {'MAE':>8s} {'RMSE':>8s} {'Spearman':>8s} {'Pearson':>8s}"
    print(head + "\n" + "-" * len(head))
    for s in splits:
        if f"baseline/{names[0]}/{s}/loss" not in m:
            continue
        rows = [("prompt", f"eval/{s}/{{}}/mean", f"eval/{s}/loss")]
        rows += [(n, f"baseline/{n}/{s}/{{}}", f"baseline/{n}/{s}/loss") for n in names]
        for i, (name, key, loss) in enumerate(rows):
            vals = [m.get(key.format(k)) for k in ("mae", "rmse", "spearman", "pearson")]
            print(f"{s if i == 0 else '':10s} {name:12s} {f(m.get(loss))} {f(vals[0], 8, 2)} {f(vals[1], 8, 2)} "
                  f"{f(vals[2])} {f(vals[3])}")
    print("(loss = squared error / training sigma, as in the search; lower loss / MAE / RMSE and higher\n"
          " Spearman / Pearson are better)\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--per", choices=PER_METRICS, default="mae", help="metric of the per-benchmark columns")
    args = ap.parse_args()
    for d in args.run_dirs:
        report(d, args.per)


if __name__ == "__main__":
    main()
