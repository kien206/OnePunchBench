"""ModelPool RAM fix D (CPU): idle models are evicted BEFORE a new model loads, so the pool stays within its
budget during the load."""

import torch

import onepunch.features.model_pool as mp
from onepunch.types import ModelSpec


class StubBackend:
    def __init__(self, spec, device, model=None, tokenizer=None, **kw):
        self.model = model

    def close(self):
        self.model = None


def _model(n_params: int) -> torch.nn.Module:
    """One bf16-representable float32 parameter of n_params values: host copy = 2 * n_params bytes."""
    m = torch.nn.Linear(n_params, 1, bias=False)
    m.weight.data = torch.zeros_like(m.weight.data)
    return m.eval().requires_grad_(False)


def _pool(monkeypatch, capacity_bytes: int, log: list):
    def load(spec, device, attn):
        # what the pool holds at the moment the load starts (host copies of the cached models)
        log.append((spec.model_id, pool.host_bytes, sorted(k[0] for k in pool._entries)))
        return _model(int(spec.params_b * 1e9))

    monkeypatch.setattr(mp, "load_model", load)
    monkeypatch.setattr(mp, "load_tokenizer", lambda spec: None)
    pool = mp.ModelPool(capacity_bytes / 2**30, "cpu", backend_cls=StubBackend)
    return pool


def _spec(name: str, n_params: int, dtype: str = "float32") -> ModelSpec:
    return ModelSpec(name, dtype=dtype, params_b=n_params / 1e9)


def test_reserve_counts_load_dtype_and_compact_copy():
    pool = mp.ModelPool(1.0, "cpu", backend_cls=StubBackend)
    assert pool._load_reserve(_spec("a", 1000)) == 6000              # float32 load + bf16 copy
    assert pool._load_reserve(_spec("a", 1000, "bfloat16")) == 2000  # no compaction of bf16 loads
    assert pool._load_reserve(ModelSpec("a", dtype="float32")) == 0  # params_b unknown: no eviction
    assert mp.ModelPool(1.0, "cpu", backend_cls=StubBackend, compact_host=False)._load_reserve(
        _spec("a", 1000)) == 4000


def test_evicts_before_load_to_fit_the_load_peak(monkeypatch):
    log = []
    n = 1000  # host copy 2000 bytes, load peak 6000 bytes
    pool = _pool(monkeypatch, capacity_bytes=10_000, log=log)
    for name in ("a", "b", "c"):
        pool.acquire(_spec(name, n))
        pool.release(_spec(name, n))
    # a: empty pool. b: 2000 + 6000 <= 10000, keep a. c: 4000 + 6000 <= 10000, keep a and b.
    assert [x[1] for x in log] == [0, 2000, 4000]
    pool.acquire(_spec("d", n))
    # d: 6000 + 6000 > 10000 -> evict the least recently used (a) BEFORE the load
    assert log[-1] == ("d", 4000, ["b", "c"])
    assert pool.host_bytes <= 10_000
    pool.release(_spec("d", n))


def test_busy_models_are_never_evicted(monkeypatch):
    log = []
    n = 1000
    pool = _pool(monkeypatch, capacity_bytes=7_000, log=log)
    pool.acquire(_spec("a", n))  # stays acquired (busy)
    pool.acquire(_spec("b", n))
    assert log[-1] == ("b", 2000, ["a"])  # 2000 + 6000 > 7000 but `a` is busy: nothing to evict
    assert {k[0] for k in pool._entries} == {"a", "b"}
