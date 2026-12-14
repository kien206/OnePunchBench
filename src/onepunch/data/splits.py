"""Deterministic family -> split assignment (see data/splits.yaml)."""

from __future__ import annotations

import re
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from onepunch.data.census import norm_id, resolve_roots
from onepunch.types import SPLITS

# checked in this order; the first list that matches the family wins
# ("val" is retired; it stays here only so that an old splits.yaml keeps its meaning)
LISTED_SPLITS = ("val", "calib", "testS", "testB", "testA", "train")


def load_splits_config(path: str | Path = "data/splits.yaml") -> dict[str, Any]:
    """Read splits.yaml; `split_overrides.yaml` next to it (model_id: split) is merged into `overrides`.

    `lineages.seen_models`, if it is a file name, is read (relative to the folder of splits.yaml):
    a YAML file with a `models:` list of HF ids.
    """
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    extra = path.with_name("split_overrides.yaml")
    if extra.exists():
        cfg["overrides"] = {**(cfg.get("overrides") or {}), **(yaml.safe_load(extra.read_text()) or {})}
    lin = cfg.get("lineages") or {}
    seen = lin.get("seen_models")
    if isinstance(seen, str):
        lin["seen_models"] = list((yaml.safe_load(path.with_name(seen).read_text()) or {}).get("models") or [])
    return cfg


def _match(name: str | None, patterns: Sequence[str], ci: bool = False) -> bool:
    if not name:
        return False
    if ci:
        return any(fnmatchcase(name.lower(), p.lower()) for p in patterns)
    return any(fnmatchcase(name, p) for p in patterns)


def _truthy(x) -> bool:
    return x is not None and x is not pd.NA and bool(x)


def canonical_family(root: str, aliases: Mapping[str, str] | None = None) -> str:
    """Lowercased root id, replaced by the first matching alias pattern."""
    f = norm_id(root)
    for pat, name in (aliases or {}).items():
        if fnmatchcase(f, pat.lower()):
            return name
    return f


def lineage_of(family: str, aliases: Mapping[str, str] | None = None) -> str:
    """Lineage of a family: the first matching `lineage_aliases` pattern (case-insensitive), else the family."""
    for pat, name in (aliases or {}).items():
        if fnmatchcase(family.lower(), pat.lower()):
            return name
    return family


def recompute_roots(df: pd.DataFrame, extra_parents: Mapping[str, Sequence[str]] | None = None) -> pd.DataFrame:
    """Return df with root_model recomputed from the `parents` links.

    Links come from the registry rows plus `extra_parents` (Hub cache; used for
    models not in the registry, and for registry models without parents). A row
    with no parents but a root_model different from itself keeps that root.
    """
    extra = dict(extra_parents or {})
    pm: dict[str, list[str]] = {k: list(v) for k, v in extra.items()}
    for mid, parents, root in zip(df["model_id"], df["parents"], df["root_model"]):
        if isinstance(parents, (list, tuple, np.ndarray)) and len(parents):
            pm[mid] = list(parents)
        elif mid not in pm or not pm[mid]:
            keep = root if isinstance(root, str) and norm_id(root) != norm_id(mid) else None
            pm[mid] = [keep] if keep else list(pm.get(mid, []))
    merged = set(df.loc[df["merged"].fillna(False).astype(bool), "model_id"])
    roots = resolve_roots(pm, merged=merged)
    out = df.copy()
    out["root_model"] = [roots.get(m) for m in out["model_id"]]
    return out


def assign_splits(
    df: pd.DataFrame, cfg: Mapping[str, Any], extra_parents: Mapping[str, Sequence[str]] | None = None
) -> pd.DataFrame:
    """Set root_model, family, lineage, split and surrogate_group on a registry DataFrame.

    If `cfg` has a `lineages:` section, the lineage rule is used (see `_lineage_splits`).
    Else the family rule (before 2026-12-14). Rules, in order (the whole family always gets one split):
      0. per-model `overrides` win; unscorable models (loader "unsupported*",
         excluded_archs) and merges without a common root -> "excluded"
         (their family is the model itself);
      1. family whose majority of models is MoE / hybrid / recurrent -> testC;
      2. family matches a listed pattern -> that split; lists are checked in the order
         calib, testS, testB, testA, train (first match wins);
      3. family first released after cutoff_date -> testB (the cutoff is only a default for
         families that no list names);
      4. families with >= train_min_models hub models -> train, else "excluded".
    Models of a testC-free family that are individually MoE/hybrid -> "excluded".
    """
    df = recompute_roots(df, extra_parents)
    aliases = cfg.get("family_aliases") or {}
    fam = [canonical_family(r if isinstance(r, str) else m, aliases) for r, m in zip(df["root_model"], df["model_id"])]
    df["family"] = fam
    df["lineage"] = [lineage_of(f, cfg.get("lineage_aliases")) for f in fam]
    df = df.reset_index(drop=True)

    excl_archs = cfg.get("excluded_archs") or []
    unscorable = np.array([
        (isinstance(l, str) and l.startswith("unsupported")) or _match(a, excl_archs)
        for l, a in zip(df["loader"], df["arch"])
    ]) | df["root_model"].isna().to_numpy()

    c_archs = (cfg.get("testC") or {}).get("archs") or []
    use_moe = (cfg.get("testC") or {}).get("use_moe_flag", True)
    special = np.array([
        (use_moe and _truthy(m)) or _match(a, c_archs)
        for m, a in zip(df["moe"], df["arch"])
    ])

    ok = ~unscorable
    g = pd.DataFrame({"family": df["family"], "date": df["release_date"], "special": special,
                      "hub": (df["on_hub"] != False).fillna(True).astype(bool)})[ok]  # noqa: E712
    stats = g.groupby("family").agg(first=("date", lambda x: x.dropna().min() if x.notna().any() else None),
                                    frac_special=("special", "mean"), hub=("hub", "sum"))
    cutoff = str(cfg.get("cutoff_date", "2025-03-13"))
    min_n = int(cfg.get("train_min_models", 3))

    def family_split(f: str, row) -> str:
        if row["frac_special"] > 0.5:
            return "testC"
        for s in LISTED_SPLITS:
            if _match(f, cfg.get(s) or [], ci=True):
                return s
        if row["first"] is not None and str(row["first"]) > cutoff:
            return "testB"
        return "train" if row["hub"] >= min_n else "excluded"

    if cfg.get("lineages"):
        split = _lineage_splits(df, cfg, unscorable, special, stats["first"].to_dict(), cutoff)
    else:
        fsplit = {f: family_split(f, r) for f, r in stats.iterrows()}
        split = []
        for f, bad, sp in zip(df["family"], unscorable, special):
            if bad:
                split.append("excluded")
            else:
                s = fsplit[f]
                split.append("excluded" if (sp and s != "testC") else s)
    for mid, s in (cfg.get("overrides") or {}).items():
        if s not in SPLITS:
            raise ValueError(f"override split {s!r} for {mid} not in {SPLITS}")
        split = [s if m == mid else x for m, x in zip(df["model_id"], split)]
    df["split"] = split

    df["surrogate_group"] = surrogate_groups(df, cfg.get("surrogates") or {})
    return df


def _lineage_splits(df: pd.DataFrame, cfg: Mapping[str, Any], unscorable: np.ndarray, special: np.ndarray,
                    family_first: Mapping[str, Any], cutoff: str) -> list[str]:
    """Split per model from its lineage (a lineage is train or test, never both).

    `cfg["lineages"]`: `train`, `test`, `dev` (lists of lineage patterns), `size_max_b`, `seen_models`
    (ids whose results were already looked at). Rules, in order:
      unscorable -> excluded;
      train lineage: params_b > size_max_b -> stressS, else train (MoE / hybrid variants included);
      dev lineage -> dev;
      test lineage: seen -> dev; MoE / hybrid / recurrent -> stressC; params unknown -> dev;
        params_b > size_max_b -> stressS; family first released after `cutoff_date` -> stressT; else testI;
      lineage in no list (origin unknown): seen -> dev; MoE / hybrid / recurrent -> stressC; else excluded.
    """
    lin = cfg["lineages"]
    train_l, test_l, dev_l = (list(lin.get(k) or []) for k in ("train", "test", "dev"))
    overlap = {k for k in train_l if k in test_l or k in dev_l} | {k for k in test_l if k in dev_l}
    if overlap:
        raise ValueError(f"lineages in more than one list: {sorted(overlap)}")
    seen = {norm_id(m) for m in (lin.get("seen_models") or [])}
    size_max = float(lin.get("size_max_b", 15.0))
    out = []
    for mid, f, lineage, p, bad, sp in zip(df["model_id"], df["family"], df["lineage"], df["params_b"],
                                           unscorable, special):
        p = None if p is None or (isinstance(p, float) and np.isnan(p)) else float(p)
        big = p is not None and p > size_max
        was_seen = norm_id(mid) in seen
        if bad:
            s = "excluded"
        elif _match(lineage, train_l, ci=True):
            s = "stressS" if big else "train"
        elif _match(lineage, dev_l, ci=True):
            s = "dev"
        elif _match(lineage, test_l, ci=True):
            first = family_first.get(f)
            if was_seen:
                s = "dev"
            elif sp:
                s = "stressC"
            elif p is None:
                s = "dev"
            elif big:
                s = "stressS"
            elif first is not None and str(first) > cutoff:
                s = "stressT"
            else:
                s = "testI"
        else:
            s = "dev" if was_seen else ("stressC" if sp else "excluded")
        out.append(s)
    return out


def surrogate_groups(df: pd.DataFrame, surrogates: Mapping[str, Sequence[str]]) -> list[str | None]:
    """Group name per row: train models whose tokenizer_hash equals a surrogate's."""
    hash_to_group: dict[str, str] = {}
    by_id = dict(zip(df["model_id"], df["tokenizer_hash"]))
    for name, refs in surrogates.items():
        for ref in refs:
            h = by_id.get(ref)
            if isinstance(h, str) and h:
                hash_to_group.setdefault(h, name)
                break
    return [
        hash_to_group.get(h) if (s == "train" and isinstance(h, str)) else None
        for h, s in zip(df["tokenizer_hash"], df["split"])
    ]
