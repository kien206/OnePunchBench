import os
from types import SimpleNamespace as NS

import pytest
from huggingface_hub import constants

from onepunch.data import weights
from onepunch.data.weights import WeightsError, ensure_weights, planned_bytes

MID = "org/name"
FOLDER = "models--org--name"


class Api:
    def __init__(self, files):
        self.files = files

    def model_info(self, mid, revision=None, files_metadata=False):
        return NS(siblings=[NS(rfilename=f, size=s) for f, s in self.files.items()])


FILES = {"model.safetensors": 1000, "config.json": 10, "tokenizer.json": 20, "README.md": 99, "pytorch_model.bin": 5}


@pytest.fixture
def env(tmp_path, monkeypatch):
    hub = tmp_path / "hub_cache"
    hub.mkdir()
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    calls = []

    def fake_download(model_id, revision=None, cache_dir=None, allow_patterns=None):
        snap = os.path.join(cache_dir, FOLDER, "snapshots", "sha1")
        os.makedirs(snap, exist_ok=True)
        os.makedirs(os.path.join(cache_dir, FOLDER, "blobs"), exist_ok=True)
        calls.append(str(cache_dir))
        return snap

    monkeypatch.setattr(weights, "snapshot_download", fake_download)
    return NS(hub=hub, store=tmp_path / "store", calls=calls)


def test_planned_bytes():
    assert planned_bytes(Api(FILES), MID, "main") == 1030
    assert planned_bytes(Api({"a.bin": 1}), MID, "main") is None


def test_download_to_store_and_link(env):
    info = ensure_weights(MID, store=env.store, min_free_gb=0, api=Api(FILES))
    assert info.location == "store" and info.bytes == 1030
    assert (env.hub / FOLDER).is_symlink()
    assert (env.hub / FOLDER / "snapshots" / "sha1").is_dir() and info.path.is_dir()
    assert env.calls == [str(env.store / "hub")]
    again = ensure_weights(MID, store=env.store, min_free_gb=0, api=Api(FILES))  # idempotent: uses the link
    assert again.location == "store" and env.calls[-1] == str(env.hub)


def test_real_folder_in_hf_cache(env):
    snap = env.hub / FOLDER / "snapshots" / "old"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"w")
    info = ensure_weights(MID, store=env.store, api=None)
    assert info.location == "hf_cache" and env.calls == [str(env.hub)] and not env.store.exists()


def test_metadata_only_folder_moves_to_store(env):
    # the registry step (tokenizer download) creates a real folder without weights
    snap = env.hub / FOLDER / "snapshots" / "sha1"
    snap.mkdir(parents=True)
    (snap / "tokenizer.json").write_text("{}")
    info = ensure_weights(MID, store=env.store, min_free_gb=0, api=Api(FILES))
    assert info.location == "store" and (env.hub / FOLDER).is_symlink()
    assert (env.store / "hub" / FOLDER / "snapshots" / "sha1" / "tokenizer.json").is_file()
    assert env.calls == [str(env.store / "hub")]
    dry = ensure_weights("org/other", store=env.store, dry_run=True, min_free_gb=0, api=Api(FILES))
    assert dry.location == "planned"


def test_dangling_link(env):
    os.symlink(env.store / "nowhere", env.hub / FOLDER)
    with pytest.raises(WeightsError, match="dangling"):
        ensure_weights(MID, store=env.store)


def test_no_safetensors_and_no_space(env):
    with pytest.raises(WeightsError, match="safetensors"):
        ensure_weights(MID, store=env.store, api=Api({"a.bin": 1}))
    with pytest.raises(WeightsError, match="space"):
        ensure_weights(MID, store=env.store, min_free_gb=1e9, api=Api(FILES))
    assert not (env.hub / FOLDER).exists() and env.calls == []


def test_dry_run(env):
    info = ensure_weights(MID, store=env.store, dry_run=True, min_free_gb=0, api=Api(FILES))
    assert (info.location, info.path, info.bytes) == ("planned", None, 1030)
    assert not env.store.exists() and env.calls == []
