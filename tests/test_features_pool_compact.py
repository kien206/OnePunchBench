"""ModelPool compact host copies (CPU): bf16 host storage must give bit-identical float32 weights."""

import pytest
import torch

import onepunch.features.model_pool as mp
from onepunch.types import ModelSpec

SPEC = ModelSpec("tiny/llama", dtype="float32")


class StubBackend:
    def __init__(self, spec, device, model=None, tokenizer=None, **kw):
        self.model = model

    def close(self):
        self.model = None


def _tiny(bf16_checkpoint: bool):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2)
    model = LlamaForCausalLM(cfg).float()
    if bf16_checkpoint:  # what loading a bf16 checkpoint at float32 looks like
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16).float()
        model.model.norm.weight.data += 1e-4  # one parameter that is NOT bf16-representable
    return model.eval().requires_grad_(False)


@pytest.mark.parametrize("compact", [True, False])
def test_compact_host_is_lossless(monkeypatch, compact):
    model = _tiny(bf16_checkpoint=True)
    ref = {k: v.clone() for k, v in model.state_dict().items()}
    monkeypatch.setattr(mp, "load_model", lambda spec, device, attn: model)
    monkeypatch.setattr(mp, "load_tokenizer", lambda spec: None)
    pool = mp.ModelPool(1.0, "cpu", backend_cls=StubBackend, compact_host=compact)
    fp32_bytes = sum(t.numel() * 4 for t in list(model.parameters()) + list(model.buffers()))
    for _ in range(2):  # first acquire builds the host copy, second one restores from it
        be = pool.acquire(SPEC)
        for k, v in be.model.state_dict().items():
            assert v.dtype == ref[k].dtype and torch.equal(v, ref[k]), k
        pool.release(SPEC)
    if compact:
        assert pool.host_bytes < 0.6 * fp32_bytes
        assert model.model.norm.weight.dtype == torch.float32          # not representable: kept
        assert model.model.layers[0].mlp.up_proj.weight.dtype == torch.bfloat16  # idle host copy
        assert model.model.rotary_emb.inv_freq.dtype == torch.float32  # buffers never compacted
    else:
        assert pool.host_bytes == fp32_bytes


def test_float32_checkpoint_is_not_compacted(monkeypatch):
    model = _tiny(bf16_checkpoint=False)
    monkeypatch.setattr(mp, "load_model", lambda spec, device, attn: model)
    monkeypatch.setattr(mp, "load_tokenizer", lambda spec: None)
    pool = mp.ModelPool(1.0, "cpu", backend_cls=StubBackend)
    pool.acquire(SPEC)
    pool.release(SPEC)
    # random float32 weights are not bf16-representable; norm weights (exactly 1.0) are, losslessly
    assert model.model.layers[0].mlp.up_proj.weight.dtype == torch.float32
    assert model.lm_head.weight.dtype == torch.float32


def test_set_capacity_zero_empties_pool_and_stops_caching(monkeypatch):
    """Before the final evaluation the pool is set to 0 GB: idle host copies go, busy models stay,
    and later models load straight to the device and are freed on release."""
    monkeypatch.setattr(mp, "load_model", lambda spec, device, attn: _tiny(bf16_checkpoint=False))
    monkeypatch.setattr(mp, "load_tokenizer", lambda spec: None)
    a, b, c = (ModelSpec(f"tiny/{n}", dtype="float32") for n in "abc")
    pool = mp.ModelPool(1.0, "cpu", backend_cls=StubBackend)
    pool.acquire(a)
    pool.release(a)
    pool.acquire(b)                      # busy: must survive the shrink
    assert pool.host_bytes > 0 and len(pool._entries) == 2

    pool.set_capacity(0)
    assert list(pool._entries) == [mp._key(b)]
    pool.release(b)
    assert pool.host_bytes == 0 and not pool._entries

    pool.acquire(c)
    assert not pool._entries[mp._key(c)].cached
    pool.release(c)
    assert not pool._entries


def test_trim_host_heap_does_not_raise():
    assert mp.trim_host_heap() in (True, False)
