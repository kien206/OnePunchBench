"""GCG token gradients: the embedding-gradient shortcut equals autograd through an explicit one-hot X."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from onepunch.features.chunking import chunk_features_torch, chunk_sizes, chunk_weights
from onepunch.features.gradients import prompt_token_grad, token_coefficients

DT = torch.float64


def tiny_llama(vocab=64, tie=False, seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tie)
    model = LlamaForCausalLM(cfg).to(DT)
    model.config._attn_implementation = "eager"
    return model.eval().requires_grad_(False)


def onehot_reference(model, ctx, ids, coef):
    """Textbook GCG gradient: X one-hot leaf, embeds = X @ W_E, logprob_u = <X_u, log_softmax(z_{u-1})>."""
    W = model.get_input_embeddings().weight
    full = torch.tensor(ctx + ids)
    s, V = len(ctx), W.shape[0]
    X = F.one_hot(full, V).to(DT).requires_grad_(True)
    with torch.enable_grad():
        logits = model(inputs_embeds=(X @ W)[None]).logits[0, s - 1 : -1]
        lp = (X[s:] * torch.log_softmax(logits, -1)).sum(-1)
        (torch.as_tensor(coef, dtype=DT) * lp).sum().backward()
    return X.grad[s:], lp.detach().numpy()


@pytest.mark.parametrize("tie", [False, True])
def test_prompt_token_grad_matches_onehot_autograd(tie):
    model = tiny_llama(tie=tie)
    rng = np.random.default_rng(0)
    ctx, ids = [1, 7], rng.integers(0, 64, size=11).tolist()
    coef = rng.normal(size=len(ids))
    got, lp = prompt_token_grad(model, ctx, ids, coef, fp32_head=False)
    ref, lp_ref = onehot_reference(model, ctx, ids, coef)
    assert got.shape == (len(ids), 64) and got.dtype == DT
    torch.testing.assert_close(got, ref, atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(lp, lp_ref, atol=1e-12)


def test_target_path_matters():
    """Dropping the target term (x_u is also scored) would change the gradient: guard against it."""
    model = tiny_llama()
    ctx, ids = [3], [5, 9, 2, 40]
    coef = np.ones(len(ids))
    full, _ = prompt_token_grad(model, ctx, ids, coef, fp32_head=False)
    e = model.get_input_embeddings()(torch.tensor([ctx + ids])).detach().requires_grad_(True)
    with torch.enable_grad():
        lp = torch.log_softmax(model(inputs_embeds=e).logits[0, :-1], -1)
        lp.gather(-1, torch.tensor(ids)[:, None]).sum().backward()
    input_only = e.grad[0, 1:] @ model.get_input_embeddings().weight.T
    assert not torch.allclose(full, input_only)


def test_token_coefficients_match_chunk_autograd():
    rng = np.random.default_rng(1)
    n_bytes, d = 97, 5
    lens = rng.integers(1, 7, size=40)
    ends = np.minimum(np.cumsum(lens), n_bytes)
    spans = np.stack([np.r_[0, ends[:-1]], ends], 1)
    spans = spans[spans[:, 0] < n_bytes]
    spans[-1, 1] = n_bytes
    g = rng.normal(size=d)
    lp = torch.tensor(rng.normal(size=len(spans)), dtype=DT, requires_grad=True)
    f = chunk_features_torch(lp, torch.as_tensor(chunk_weights(spans, n_bytes, d)),
                             torch.as_tensor(chunk_sizes(n_bytes, d), dtype=DT))
    (f @ torch.as_tensor(g)).backward()
    np.testing.assert_allclose(token_coefficients(spans, n_bytes, d, g), lp.grad.numpy(), atol=1e-12)


@pytest.mark.slow
@pytest.mark.gpu
def test_extractor_token_gradient_on_real_model(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from onepunch.features.cache import LogprobCache
    from onepunch.features.extractor import FeatureExtractor
    from onepunch.features.model_pool import ModelPool
    from onepunch.types import ModelSpec

    spec = ModelSpec("HuggingFaceTB/SmolLM2-135M", dtype="float32")
    pool = ModelPool(2.0, "cuda", batch_size=2)
    ex = FeatureExtractor(4, LogprobCache(tmp_path, persist=False), pool=pool, prefix=b"\n", l_chunk=8)
    p = b"The quick brown fox jumps over the lazy dog. " * 3
    try:
        tl = ex.token_logprobs([spec], [p])[0][0]
        ids, grad = ex.token_gradient([spec, spec], p, np.ones((2, 4)))
        assert len(ids) == len(tl.logprobs) and grad.shape[0] == len(ids)
        assert grad.shape[1] >= 49152 and torch.isfinite(grad).all()
        _, one = ex.token_gradient([spec], p, np.ones((1, 4)))
        torch.testing.assert_close(grad, 2 * one, rtol=1e-4, atol=1e-4)  # summed over models
    finally:
        pool.clear()
