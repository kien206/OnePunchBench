"""Hub metadata for registry rows: repo facts, parent links, and `enrich_models`.

Used by `scripts/hf_to_registry.py` (batch CLI) and `scripts/add_model.py` (one model at a time).
Model-list entries: a repo id or a mapping with `model_id` and optional family, split, tier, loader,
trust_remote_code, dtype, chat_template, moe (other keys are ignored).
"""

from __future__ import annotations

import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

import onepunch  # noqa: F401  (loads .env: HF_TOKEN, HF_HOME) before huggingface_hub
from huggingface_hub import HfApi, get_token
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from onepunch.data.registry import Registry
from onepunch.types import REGISTRY_COLUMNS
from onepunch.utils.hashing import tokenizer_hash

REPO_RE = re.compile(r"^[\w.\-]+/[\w.\-]+$")
CHAT_RE = re.compile(r"(instruct|chat|[-_]it\b|[-_]dpo|[-_]sft)", re.I)
MAX_DEPTH = 6


def load_entries(paths: list[str]) -> list[dict[str, Any]]:
    """Read model lists; later files/entries do not duplicate earlier ids."""
    out, seen = [], set()
    for p in paths:
        raw = yaml.safe_load(Path(p).read_text())
        if isinstance(raw, dict):
            raw = raw.get("models", [])
        for e in raw or []:
            e = {"model_id": e} if isinstance(e, str) else dict(e)
            if e["model_id"] not in seen:
                seen.add(e["model_id"])
                out.append(e)
    return out


def parse_parents(info) -> tuple[list[str], str | None]:
    """Direct parents and relation ("finetune" | "merge" | "adapter" | "quantized" | None) from card/tags."""
    parents: list[str] = []
    cd = getattr(info, "card_data", None)
    bm = getattr(cd, "base_model", None) if cd else None
    for b in ([bm] if isinstance(bm, str) else list(bm or [])):
        parents.append(b)
    relation = getattr(cd, "base_model_relation", None) if cd else None
    rels = set()
    for t in info.tags or []:
        m = re.match(r"^base_model:(?:(finetune|merge|adapter|quantized):)?(.+)$", t)
        if m:
            if not parents or m.group(2) in parents:
                parents.append(m.group(2))
            if m.group(1):
                rels.add(m.group(1))
    if relation is None:
        for r in ("merge", "adapter", "finetune", "quantized"):
            if r in rels:
                relation = r
                break
    uniq = list(dict.fromkeys(p for p in parents if REPO_RE.match(p) and p.lower() != info.id.lower()))
    return uniq, relation


def fetch(api: HfApi, model_id: str, want_tokenizer: bool, trust: bool, revision: str | None = None) -> dict[str, Any]:
    """Hub facts for one repo. Never raises; `status` in ok | gated | missing | error."""
    res: dict[str, Any] = {"model_id": model_id, "status": "ok"}
    for attempt in range(6):  # retry rate limits / transient errors with backoff
        try:
            info = api.model_info(model_id, revision=revision)
            break
        except GatedRepoError:  # subclass of RepositoryNotFoundError: must come first
            return {**res, "status": "gated", "on_hub": False}
        except RepositoryNotFoundError:
            return {**res, "status": "missing", "on_hub": False}
        except Exception as e:
            if attempt == 5:
                return {**res, "status": f"error: {type(e).__name__}"}
            time.sleep(2 ** attempt + random.random())
    parents, relation = parse_parents(info)
    res.update(
        revision=info.sha,
        parents=parents,
        relation=relation,
        params_b=(info.safetensors.total / 1e9) if getattr(info, "safetensors", None) else None,
        arch=((info.config or {}).get("architectures") or [None])[0],
        release_date=info.created_at.date().isoformat() if info.created_at else None,
        on_hub=True,
    )
    if info.gated and get_token() is None:
        res.update(status="gated", on_hub=False)
        return res
    if want_tokenizer:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model_id, revision=info.sha, trust_remote_code=trust)
            res.update(tokenizer_hash=tokenizer_hash(tok), vocab_size=len(tok))
        except Exception as e:
            gated = "gated" in str(e).lower() or "401" in str(e)
            res["status"] = "gated" if gated else f"tokenizer_error: {type(e).__name__}"
            if gated:
                res["on_hub"] = False
    return res


def walk_parents(api: HfApi, start: list[str], cache: dict[str, list[str]], known: set[str]) -> None:
    """Fetch parent links of unknown ancestors (breadth first, depth-limited) into cache."""
    frontier = [p for p in start]
    for _ in range(MAX_DEPTH):
        todo = [p for p in dict.fromkeys(frontier) if p not in cache and p not in known]
        if not todo:
            return
        frontier = []
        for p in todo:
            r = fetch(api, p, want_tokenizer=False, trust=False)
            cache[p] = r.get("parents", []) if r["status"] in ("ok",) else []
            frontier += cache[p]


def new_row(entry: dict[str, Any], existing: dict[str, Any] | None) -> dict[str, Any]:
    row = {c: None for c in REGISTRY_COLUMNS}
    row.update({k: (None if v is pd.NA else v) for k, v in (existing or {}).items()})
    mid = entry["model_id"]
    row.update(model_id=mid)
    row.setdefault("revision", "main")
    if not row.get("revision"):
        row["revision"] = "main"
    row["parents"] = row.get("parents") if isinstance(row.get("parents"), list) else []
    for k in ("family", "split", "tier", "loader", "trust_remote_code", "dtype", "chat_template", "moe"):
        if k in entry:
            row[k] = entry[k]
    if "family" in entry:  # explicit family: it is the root of this model (kept by assign_splits)
        row["root_model"] = entry["family"]
    row["dtype"] = row.get("dtype") or "bfloat16"
    row["loader"] = row.get("loader") or "hf"
    row["trust_remote_code"] = bool(row.get("trust_remote_code") or False)
    return row


def apply_hub(row: dict[str, Any], r: dict[str, Any], pin: bool) -> dict[str, Any]:
    row["on_hub"] = r.get("on_hub", row.get("on_hub"))
    for k in ("params_b", "arch", "tokenizer_hash", "vocab_size"):
        if r.get(k) is not None:
            row[k] = r[k]
    if not row.get("release_date") and r.get("release_date"):
        row["release_date"] = r["release_date"]
    if pin and r.get("revision"):
        row["revision"] = r["revision"]
    if not row["parents"] and r.get("parents"):
        row["parents"] = r["parents"]
    if r.get("relation") == "merge" and not row.get("merged"):
        row["merged"] = True
    if r.get("relation") == "adapter":
        row["loader"] = "unsupported_adapter"
    if row.get("merged") is None:
        row["merged"] = False
    if row.get("moe") is None:
        row["moe"] = bool(row.get("arch") and re.search(r"moe|mixtral", str(row["arch"]), re.I))
    if row.get("chat_template") is None:
        row["chat_template"] = bool(CHAT_RE.search(row["model_id"]))
    if row.get("tier") is None:
        p = row.get("params_b")
        row["tier"] = "S" if (p is not None and not pd.isna(p) and p <= 4.0) else "R"
    if row.get("split") is None:
        row["split"] = "train"
    return row


def _already_enriched(row: dict[str, Any] | None, pin: bool, want_tokenizer: bool) -> bool:
    if row is None:
        return False
    tok_ok = (not want_tokenizer) or not pd.isna(row.get("tokenizer_hash"))
    pinned = (not pin) or row.get("revision") != "main"
    return bool(tok_ok and not pd.isna(row.get("on_hub")) and pinned)


def enrich_models(
    entries: list[dict[str, Any]],
    reg: Registry,
    cache: dict[str, list[str]],
    *,
    api: HfApi | None = None,
    refresh: bool = False,
    pin: bool = True,
    want_tokenizer: bool = True,
    workers: int = 4,
) -> dict[str, str]:
    """Fetch Hub facts for the entries, upsert their rows, walk unknown parents into `cache`.

    Returns {model_id: status}, status in ok | gated | missing | error: ... | tokenizer_error: ... | cached
    ("cached" = already enriched and refresh=False: not fetched). Rows are upserted in place for every
    status except `error: ...` (transient failure: the registry row is left untouched).
    """
    api = api or HfApi()
    by_id = {r["model_id"]: r for r in reg.df.to_dict("records")}
    known = set(by_id)
    statuses: dict[str, str] = {}
    work: list[dict[str, Any]] = []
    for e in entries:
        if e["model_id"] in statuses or any(w["model_id"] == e["model_id"] for w in work):
            continue
        if not refresh and _already_enriched(by_id.get(e["model_id"]), pin, want_tokenizer):
            statuses[e["model_id"]] = "cached"
        else:
            work.append(e)

    def job(e: dict[str, Any]) -> dict[str, Any]:
        prev = by_id.get(e["model_id"]) or {}
        trust = bool(e.get("trust_remote_code", prev.get("trust_remote_code") or False))
        return fetch(api, e["model_id"], want_tokenizer=want_tokenizer, trust=trust)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        results = list(ex.map(job, work))

    rows: list[dict[str, Any]] = []
    for e, r in zip(work, results):
        statuses[e["model_id"]] = r["status"]
        if r["status"].startswith("error"):
            continue
        if "parents" in r:
            cache[e["model_id"]] = r["parents"]
        rows.append(apply_hub(new_row(e, by_id.get(e["model_id"])), r, pin=pin))

    walk_parents(api, [p for row in rows for p in row["parents"]], cache, known)
    if rows:
        reg.upsert(pd.DataFrame(rows, columns=list(REGISTRY_COLUMNS)), prefer="new", by_model=True)
    return statuses
