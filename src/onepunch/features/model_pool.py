"""Keeps recently used models' weights in host RAM so reloading to GPU is fast."""

from __future__ import annotations

import ctypes
import gc
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import torch

from onepunch.features.hf_backend import HFBackend, load_model, load_tokenizer, torch_dtype
from onepunch.types import ModelSpec

log = logging.getLogger(__name__)
_Key = tuple[str, str, str, str]


def _key(spec: ModelSpec) -> _Key:
    return (spec.model_id, spec.revision, spec.dtype, spec.loader)


def trim_host_heap() -> bool:
    """Run the garbage collector, then ask glibc to give freed heap pages back to the OS (malloc_trim).

    Freed weights often stay in the heap of the process (RSS does not go down) after many load/evict
    cycles. Returns False when malloc_trim is not available (no glibc)."""
    gc.collect()
    try:
        return bool(ctypes.CDLL("libc.so.6").malloc_trim(0))
    except (OSError, AttributeError):
        return False


@dataclass
class _Entry:
    model: Any
    tokenizer: Any
    tensors: list[torch.Tensor]       # parameters + buffers of the model (their .data is swapped)
    host: list[torch.Tensor]          # the same data on the host (pinned when possible; maybe bf16, see compact_host)
    nbytes: int                       # bytes of the host copies
    cached: bool
    dtypes: list[torch.dtype] = field(default_factory=list)  # dtype of each tensor on the device
    backend: HFBackend | None = field(default=None)


class ModelPool:
    """LRU pool of models whose weights wait in host RAM between uses.

    ``acquire(spec)`` returns a backend with the weights on the GPU; ``release(spec)``
    moves them back to host RAM (weights are frozen, so no copy is needed on the way
    back) or, when ``capacity_gb == 0`` or the model does not fit, frees them (the next
    acquire reloads from disk). Idle models are evicted least-recently-used first
    once the host copies exceed ``capacity_gb``.
    """

    def __init__(self, capacity_gb: float = 0.0, device: str = "cuda", backend_cls: Any = None,
                 pin_memory: bool = False, compact_host: bool = True, **backend_kwargs: Any):
        """pin_memory: keep host copies in pinned memory (faster H2D copies). Off by default: torch's
        caching pinned allocator does not return freed blocks to the OS, so evicting models of varying
        sizes grows host RAM well past `capacity_gb` (a 115 GB host was OOM-killed this way).

        compact_host: store a float32 parameter's host copy in bfloat16 when that is lossless (bf16
        checkpoints upcast at load), and upcast again on the device: bit-identical weights, half the
        host RAM. Buffers (e.g. rotary inv_freq) are never compacted."""
        self.backend_cls = backend_cls or HFBackend
        self.pin_memory = pin_memory
        self.compact_host = compact_host
        self.capacity = int(capacity_gb * 2**30)
        self.device = device
        self.backend_kwargs = backend_kwargs
        self._entries: OrderedDict[_Key, _Entry] = OrderedDict()

    # -- helpers -----------------------------------------------------------
    @property
    def host_bytes(self) -> int:
        return sum(e.nbytes for e in self._entries.values() if e.cached)

    def _evict(self, reserve: int = 0) -> int:
        """Evict idle models, least recently used first, until host copies + `reserve` fit the budget.

        Returns the number of evicted models."""
        n = 0
        for k in list(self._entries):
            if self.host_bytes + reserve <= self.capacity:
                break
            e = self._entries[k]
            if e.backend is None and e.cached:  # idle
                del self._entries[k]
                n += 1
                log.info("pool: evicted %s", k[0])
        return n

    def _load_reserve(self, spec: ModelSpec) -> int:
        """Estimated host bytes at the peak of loading `spec` to the CPU: the loaded weights in spec.dtype,
        plus the bf16 host copies that `_host_copies` makes while the float32 weights still exist.
        0 when the parameter count is unknown (then nothing is evicted before the load)."""
        if not spec.params_b or spec.params_b <= 0:
            return 0
        width = torch.empty(0, dtype=torch_dtype(spec.dtype)).element_size()
        extra = 2 if self.compact_host and width == 4 else 0
        return int(spec.params_b * 1e9 * (width + extra))

    def _make_room(self, spec: ModelSpec) -> None:
        """RAM fix D: evict BEFORE a new model loads, so the pool stays within its budget during the load
        (before, it evicted only after the load and went over the budget by the size of the new model).
        Freed heap pages go back to the OS (malloc_trim) before the large allocation of the load."""
        reserve = self._load_reserve(spec)
        if reserve and self._evict(reserve):
            trim_host_heap()

    def _host_copies(self, model: Any) -> list[torch.Tensor]:
        """Host tensor per parameter/buffer; lossless bf16 copies of float32 parameters if compact_host."""
        params = list(model.parameters())
        out = []
        for i, t in enumerate(params + list(model.buffers())):
            h = t.data
            if self.compact_host and i < len(params) and h.dtype == torch.float32:
                c = h.to(torch.bfloat16)
                if torch.equal(c.float(), h):
                    h = c
            out.append(h)
        return out

    def _to_device(self, e: _Entry) -> None:
        for t, h, dt in zip(e.tensors, e.host, e.dtypes):
            t.data = h.to(self.device, non_blocking=True).to(dt)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # -- API ---------------------------------------------------------------
    def acquire(self, spec: ModelSpec) -> HFBackend:
        k = _key(spec)
        e = self._entries.get(k)
        if e is not None and e.backend is not None:
            return e.backend
        if e is None:
            tok = load_tokenizer(spec)
            if self.capacity == 0:
                model = load_model(spec, self.device, self.backend_kwargs.get("attn_implementation", "sdpa"))
                e = _Entry(model, tok, [], [], 0, cached=False)
            else:
                self._make_room(spec)
                model = load_model(spec, "cpu", self.backend_kwargs.get("attn_implementation", "sdpa"))
                tensors = list(model.parameters()) + list(model.buffers())
                host = self._host_copies(model)
                nbytes = sum(h.numel() * h.element_size() for h in host)
                if nbytes > self.capacity:
                    model = model.to(self.device)
                    e = _Entry(model, tok, [], [], nbytes, cached=False)
                else:
                    dtypes = [t.dtype for t in tensors]
                    for i, (t, h) in enumerate(zip(tensors, host)):
                        if self.pin_memory:
                            try:
                                h = h.pin_memory()
                            except RuntimeError:  # cannot pin: keep pageable memory
                                pass
                        t.data = host[i] = h  # frees the float32 copy of compacted tensors
                    e = _Entry(model, tok, tensors, host, nbytes, cached=True, dtypes=dtypes)
                    self._to_device(e)
            self._entries[k] = e
        elif e.cached:
            self._to_device(e)
        self._entries.move_to_end(k)
        e.backend = self.backend_cls(spec, self.device, model=e.model, tokenizer=e.tokenizer, **self.backend_kwargs)
        self._evict()
        return e.backend

    def release(self, spec: ModelSpec) -> None:
        k = _key(spec)
        e = self._entries.get(k)
        if e is None:
            return
        if e.backend is not None:
            e.backend.close()
            e.backend = None
        if e.cached:
            for t, h in zip(e.tensors, e.host):
                t.data = h
        else:
            del self._entries[k]
        del e
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._evict()

    def set_capacity(self, capacity_gb: float) -> None:
        """Set a new host-RAM budget, evict idle models down to it and give the freed memory back to the OS.

        capacity_gb=0: from now on every model loads straight to the device and is freed on release (no
        host copy). Use it before a pass where each model is used once (the final evaluation): a full pool
        gives no speed there but keeps its whole budget in RAM."""
        before = self.host_bytes
        self.capacity = int(capacity_gb * 2**30)
        self._evict()
        trim_host_heap()
        log.info("pool: capacity %.1f GB; host copies %.1f -> %.1f GB", capacity_gb, before / 2**30,
                 self.host_bytes / 2**30)

    def clear(self) -> None:
        """Release everything, including host copies."""
        for k in list(self._entries):
            self.release(ModelSpec(model_id=k[0], revision=k[1], dtype=k[2], loader=k[3]))
        self._entries.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
