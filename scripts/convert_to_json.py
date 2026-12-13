"""Convert the registry and the score table from parquet to JSON (the main format), and verify.

    python scripts/convert_to_json.py
    python scripts/convert_to_json.py --registry-in a.parquet --registry-out a.json --scores-in b.parquet --scores-out b.json

Loads the parquet files, writes the JSON files, loads the JSON back and checks that it equals the
parquet content (dtypes too). Never deletes the parquet files; exits 1 if a check fails.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

import onepunch  # noqa: F401  (loads .env)
from onepunch.data import paths
from onepunch.data.registry import Registry
from onepunch.data.scores import ScoreTable


def _convert(name: str, cls, src: str, dst: str) -> bool:
    t0 = time.perf_counter()
    a = cls.load(src)
    t1 = time.perf_counter()
    a.save(dst)
    t2 = time.perf_counter()
    b = cls.load(dst)
    t3 = time.perf_counter()
    try:
        pd.testing.assert_frame_equal(a.df, b.df, check_exact=True)
        ok = True
    except AssertionError as e:
        print(f"[{name}] MISMATCH: {e}")
        ok = False
    print(f"[{name}] {len(a)} rows  {src} ({Path(src).stat().st_size / 1e3:.0f} kB) -> "
          f"{dst} ({Path(dst).stat().st_size / 1e3:.0f} kB)  "
          f"read {t1 - t0:.2f}s write {t2 - t1:.2f}s reload {t3 - t2:.2f}s  round-trip {'OK' if ok else 'FAILED'}")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry-in", default="data/registry/registry.parquet")
    ap.add_argument("--registry-out", default=paths.REGISTRY)
    ap.add_argument("--scores-in", default="data/scores/scores.parquet")
    ap.add_argument("--scores-out", default=paths.SCORES)
    args = ap.parse_args(argv)
    ok = _convert("registry", Registry, args.registry_in, args.registry_out)
    ok &= _convert("scores", ScoreTable, args.scores_in, args.scores_out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
