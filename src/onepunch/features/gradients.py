"""Token gradients for GCG-style search (formulation: Surrogate hypergradient, Eq. surrogate-grad).

For one surrogate model M with feature gradient g = d(loss)/d f(M, p) in R^d, the scalar
<g, f(M, X)> is backpropagated to the one-hot relaxation X [n, V] of tok(p). Chunk weights
omega and chunk sizes |c_j| are held fixed, so <g, f> = sum_u a_u logprob_u with
a_u = sum_j omega_uj g_j / |c_j|.
"""

from __future__ import annotations

import contextlib
from typing import Any, Sequence

import numpy as np
import torch

from onepunch.features.chunking import chunk_sizes, chunk_weights
from onepunch.features.hf_backend import fp32_lm_head, torch_dtype


def token_coefficients(spans: np.ndarray, n_bytes: int, d: int, g: np.ndarray) -> np.ndarray:
    """a [n] with <g, f(M, p)> = sum_u a_u logprob_u (Eq. chunk with omega, |c_j| fixed)."""
    g = np.asarray(g, dtype=np.float64).reshape(d)
    return chunk_weights(spans, n_bytes, d) @ (g / chunk_sizes(n_bytes, d))


def prompt_token_grad(model: Any, ctx_ids: Sequence[int], ids: Sequence[int], coef: np.ndarray,
                      amp_dtype: str | None = None, fp32_head: bool = True) -> tuple[torch.Tensor, np.ndarray]:
    """d/dX of sum_u coef_u log P(x_u | ctx, x_<u) at the one-hot X of `ids`: [n, V_emb], float32
    (float64 for a float64 model).

    Equivalent to the textbook one-hot gradient (embeds = X @ W_E) without the [n, V] matmul in the
    forward: the input path is grad(embeds) @ W_E^T, and the target path (x_u is also the scored
    token) is coef_u * log_softmax(logits_{u-1}). Returns (grad on the model's device, logprobs [n]).
    """
    emb = model.get_input_embeddings()
    W = emb.weight
    full = torch.tensor([list(ctx_ids) + list(ids)], dtype=torch.long, device=W.device)
    s, L = len(ctx_ids), full.shape[1]
    if s < 1:
        raise ValueError("empty context: the first prompt token needs a predecessor")
    dt = torch.promote_types(W.dtype, torch.float32)
    a = torch.as_tensor(np.asarray(coef), dtype=dt, device=W.device)
    amp = (torch.autocast(W.device.type, dtype=torch_dtype(amp_dtype)) if amp_dtype
           else contextlib.nullcontext())
    with torch.enable_grad():
        e = emb(full).detach().requires_grad_(True)
        with amp, fp32_lm_head(model, fp32_head):
            logits = model(inputs_embeds=e).logits[0, s - 1 : L - 1]
        lp_full = torch.log_softmax(logits.to(dt), dim=-1)  # [n, V_out]
        lp = lp_full.gather(-1, full[0, s:, None]).squeeze(-1)
        (a * lp).sum().backward()
    grad = e.grad[0, s:].to(dt) @ W.detach().to(dt).T  # input path [n, V_emb]
    v = min(grad.shape[1], lp_full.shape[1])
    grad[:, :v] += a[:, None] * lp_full.detach()[:, :v]  # target path
    return grad, lp.detach().cpu().numpy()
