"""Enrich HF model ids with Hub metadata and upsert them into the registry.

    python scripts/hf_to_registry.py data/models/smoke.yaml data/models/tier_s_round1.yaml
    python scripts/hf_to_registry.py --parents-only --max-params-b 4     # fill parent links of archive rows

Model list YAML: a list (or `models:` list) of entries; an entry is a repo id or a mapping with
`model_id` (required) and optional family, split, tier, loader, trust_remote_code, dtype, chat_template, moe.
For each model it records: on_hub, pinned revision sha, params_b (safetensors metadata), arch (config),
parents (card base_model tags), release date, tokenizer_hash + vocab_size (tokenizer files only, no weights).
Gated / missing repos get on_hub=False and the script continues. Idempotent: models that already have a
pinned revision and a tokenizer hash are skipped unless --refresh. Parent links of every visited repo are
cached in data/registry/hub_parents.json (read by assign_splits.py).
Run scripts/assign_splits.py afterwards.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import onepunch  # noqa: F401,E402  (loads .env: HF_TOKEN, HF_HOME) before huggingface_hub
from huggingface_hub import HfApi  # noqa: E402

from onepunch.data import paths  # noqa: E402
from onepunch.data.hub import enrich_models, fetch, load_entries, walk_parents  # noqa: E402
from onepunch.data.registry import Registry  # noqa: E402


def _parents_only(reg: Registry, cache: dict, api: HfApi, max_params_b: float, workers: int) -> None:
    """Fill empty `parents` of on-hub registry rows (no tokenizer, no pinning)."""
    d = reg.df
    sel = d[(d["on_hub"] != False) & (d["parents"].map(len) == 0) & ~d["model_id"].isin(cache)  # noqa: E712
            & ((d["params_b"] <= max_params_b) | d["params_b"].isna())]
    ids = list(sel["model_id"])
    print(f"parents-only: {len(ids)} registry models to query")
    by_id = {r["model_id"]: r for r in reg.df.to_dict("records")}
    known = set(by_id)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda m: fetch(api, m, want_tokenizer=False, trust=False), ids))
    rows, counts = [], {}
    for m, r in zip(ids, results):
        counts[r["status"].split(":")[0]] = counts.get(r["status"].split(":")[0], 0) + 1
        if r["status"] not in ("ok", "gated", "missing"):
            print(f"  skip {m}: {r['status']}", file=sys.stderr)
            continue
        if r["status"] != "ok":
            print(f"  {m}: {r['status']}", file=sys.stderr)
        if "parents" in r:
            cache[m] = r["parents"]
        row = dict(by_id[m])
        row["on_hub"] = r.get("on_hub", row["on_hub"])  # missing / gated -> False
        if r.get("parents"):
            row["parents"] = r["parents"]
            if r.get("relation") == "merge":
                row["merged"] = True
        rows.append(row)
    print("fetch status:", counts)
    walk_parents(api, [p for r in rows for p in r["parents"]], cache, known)
    if rows:
        import pandas as pd
        from onepunch.types import REGISTRY_COLUMNS
        reg.upsert(pd.DataFrame(rows, columns=list(REGISTRY_COLUMNS)), prefer="new", by_model=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="YAML model lists (data/models/*.yaml)")
    ap.add_argument("--registry", default=paths.REGISTRY)
    ap.add_argument("--hub-parents", default=paths.HUB_PARENTS)
    ap.add_argument("--refresh", action="store_true", help="re-fetch models that are already enriched")
    ap.add_argument("--no-pin", action="store_true", help="keep revision 'main' instead of the commit sha")
    ap.add_argument("--no-tokenizer", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--parents-only", action="store_true",
                    help="only fill empty `parents` of on-hub registry rows (no tokenizer, no pinning)")
    ap.add_argument("--max-params-b", type=float, default=4.0, help="with --parents-only: size limit")
    args = ap.parse_args(argv)

    api = HfApi()
    reg_path = Path(args.registry)
    reg = Registry.load(reg_path) if reg_path.exists() else Registry()
    hp = Path(args.hub_parents)
    cache: dict[str, list[str]] = json.loads(hp.read_text()) if hp.exists() else {}

    if args.parents_only:
        _parents_only(reg, cache, api, args.max_params_b, args.workers)
    else:
        entries = load_entries(args.models)
        if not entries:
            ap.error("no model lists given")
        statuses = enrich_models(entries, reg, cache, api=api, refresh=args.refresh, pin=not args.no_pin,
                                 want_tokenizer=not args.no_tokenizer, workers=args.workers)
        n_cached = sum(s == "cached" for s in statuses.values())
        print(f"{len(entries)} models listed, {len(entries) - n_cached} fetched, {n_cached} already enriched")
        counts: dict[str, int] = {}
        for m, s in statuses.items():
            if s == "cached":
                continue
            counts[s.split(":")[0]] = counts.get(s.split(":")[0], 0) + 1
            if s != "ok":
                print(f"  {'skip ' if s.startswith('error') else ''}{m}: {s}", file=sys.stderr)
        print("fetch status:", counts)

    reg.save(reg_path)
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text(json.dumps(cache, indent=0, sort_keys=True))
    print(f"registry now {len(reg)} models -> {reg_path}; hub parent links cached: {len(cache)}")


if __name__ == "__main__":
    main()
