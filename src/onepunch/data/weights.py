"""Weights store: new models are downloaded to the second volume and symlinked into the HF hub cache.

Each `models--org--name` folder of the store is linked into `HF_HUB_CACHE`, so every reader (features
backend, lm-eval) sees one cache. Only safetensors + config + tokenizer files are fetched.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import onepunch  # noqa: F401  (loads .env: HF_TOKEN, HF_HOME) before huggingface_hub
from huggingface_hub import HfApi, constants, snapshot_download

from onepunch.data import paths

PATTERNS = ["*.safetensors", "*.safetensors.index.json", "*.json", "tokenizer*", "*.model", "*.txt", "*.tiktoken"]


class WeightsError(RuntimeError):
    """No safetensors, not enough disk space, or a broken cache link."""


@dataclass
class WeightsInfo:
    model_id: str
    revision: str
    path: Path | None        # local snapshot folder (None on dry_run)
    bytes: int | None        # planned download size (safetensors + config + tokenizer files)
    location: str            # "hf_cache" (real folder already there) | "store" (symlinked) | "planned"


def planned_bytes(api: HfApi, model_id: str, revision: str) -> int | None:
    """Bytes of the files snapshot_download would fetch; None if the repo has no safetensors."""
    info = api.model_info(model_id, revision=revision, files_metadata=True)
    files = [(s.rfilename, s.size or 0) for s in info.siblings]
    if not any(f.endswith(".safetensors") for f, _ in files):
        return None
    return sum(sz for f, sz in files if any(fnmatch(f, p) for p in PATTERNS))


def _folder_name(model_id: str) -> str:
    try:
        from huggingface_hub.file_download import repo_folder_name
        return repo_folder_name(repo_id=model_id, repo_type="model")
    except Exception:  # pragma: no cover
        return "models--" + model_id.replace("/", "--")


def _has_weights(folder: Path) -> bool:
    """True if any snapshot of a hub-cache repo folder holds a *.safetensors file."""
    return any(folder.glob("snapshots/*/*.safetensors"))


def _free_bytes(path: Path) -> int:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def ensure_weights(model_id: str, revision: str = "main", *, store: str | Path = paths.WEIGHTS_STORE,
                   min_free_gb: float = 10.0, dry_run: bool = False, api: HfApi | None = None) -> WeightsInfo:
    """Make the weights of `model_id` available in the HF hub cache and return where they are.

    1. If HF_HUB_CACHE/models--org--name is a valid symlink, or a real folder that already holds
       safetensors: snapshot_download there. A real folder with metadata only is moved to the store.
    2. Else: check that `store` has bytes + min_free_gb free (else WeightsError), snapshot_download into
       <store>/hub, then symlink HF_HUB_CACHE/models--org--name -> <store>/hub/models--org--name.
    WeightsError if the repo has no safetensors. Idempotent. `dry_run` downloads and links nothing.
    """
    folder = _folder_name(model_id)
    hub_cache = Path(constants.HF_HUB_CACHE)
    link = hub_cache / folder
    if link.is_symlink() and not link.exists():
        raise WeightsError(f"{link} is a dangling symlink (-> {os.readlink(link)}); remove it or mount the store")

    # A real folder that holds only metadata (tokenizer / config, e.g. from the registry step) is moved
    # to the store first, so the weights land on the second volume.
    stub = link.exists() and not link.is_symlink() and not _has_weights(link)
    if link.exists() and not stub:
        location = "store" if link.is_symlink() else "hf_cache"
        if dry_run:
            return WeightsInfo(model_id, revision, None, None, location)
        path = Path(snapshot_download(model_id, revision=revision, cache_dir=hub_cache, allow_patterns=PATTERNS))
        return WeightsInfo(model_id, revision, path, None, location)

    api = api or HfApi()
    size = planned_bytes(api, model_id, revision)
    if size is None:
        raise WeightsError(f"{model_id}@{revision} has no *.safetensors files")
    store = Path(store)
    if _free_bytes(store) < size + min_free_gb * 1e9:
        raise WeightsError(f"not enough space in {store}: need {size / 1e9:.1f} GB + {min_free_gb} GB free, "
                           f"have {_free_bytes(store) / 1e9:.1f} GB")
    if dry_run:
        return WeightsInfo(model_id, revision, None, size, "planned")
    store.mkdir(parents=True, exist_ok=True)
    store_hub = store / "hub"
    if stub:
        dest = store_hub / folder
        if dest.exists():
            shutil.rmtree(link)          # metadata only; the store copy is complete or will be completed
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(link), str(dest))   # snapshot links are relative (../../blobs): they survive
    path = Path(snapshot_download(model_id, revision=revision, cache_dir=store_hub, allow_patterns=PATTERNS))
    hub_cache.mkdir(parents=True, exist_ok=True)
    if not link.is_symlink():
        os.symlink(store_hub / folder, link, target_is_directory=True)
    snap = hub_cache / folder / path.relative_to(store_hub / folder)
    return WeightsInfo(model_id, revision, snap, size, "store")
