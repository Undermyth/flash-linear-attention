# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import torch.nn.functional as F


def naive_recurrent_gahd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    bk: torch.Tensor,
    bv: torch.Tensor,
    lamb: torch.Tensor,
    alpha: torch.Tensor,
    u_: torch.Tensor,
    v_: torch.Tensor,
    scale: float | None = None,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
):
    r"""Recurrent form of the gated anti-Hebbian rule with the delta-rule augmentation.

    Args:
        q (torch.Tensor):
            Queries of shape ``[B, T, H, K]``.
        k (torch.Tensor):
            Keys of shape ``[B, T, H, K]``.
        v (torch.Tensor):
            Values of shape ``[B, T, HV, V]``. ``HV`` must be divisible by ``H``.
        g (torch.Tensor):
            Per-dimension decay gates (log space) of shape ``[B, T, HV, K]``.
        bk (torch.Tensor):
            Input gating on the key side of shape ``[B, T, HV, K]``.
        bv (torch.Tensor):
            Input gating on the value side of shape ``[B, T, HV, V]``.
        lamb (torch.Tensor):
            Query gating of shape ``[B, T, HV, K]``.
        alpha (torch.Tensor):
            Alpha gating of shape ``[B, T, HV]``.
        u_ (torch.Tensor):
            Low-rank read-out of shape ``[HV, K, R]``.
        v_ (torch.Tensor):
            Low-rank write-in of shape ``[HV, R, K]``.
        scale (float, Optional):
            Scale factor. Default: ``1 / sqrt(K)``.
        initial_state (tuple[torch.Tensor, torch.Tensor], Optional):
            Initial states ``(H, S)`` of shapes ``[B, HV, K, K]`` and ``[B, HV, K, V]``.
            Default: `None`.
        output_final_state (bool, Optional):
            Whether to return the final states. Default: `False`.

    Returns:
        o (torch.Tensor):
            Output of shape ``[B, T, HV, V]``.
        final_state (tuple[torch.Tensor, torch.Tensor]):
            Final states ``(H_T, S_T)`` if ``output_final_state``, else ``(None, None)``.
    """
    dtype = v.dtype
    B, T, H, K, HV, V = *q.shape, v.shape[2], v.shape[-1]
    G = HV // H
    if scale is None:
        scale = K ** -0.5

    q, k, v, g, bk, bv, lamb, alpha, u_, v_ = map(
        lambda x: x.to(torch.float), (q, k, v, g, bk, bv, lamb, alpha, u_, v_),
    )
    q = q.repeat_interleave(G, dim=2) * scale
    k = k.repeat_interleave(G, dim=2)

    H_state = k.new_zeros(B, HV, K, K)
    S = k.new_zeros(B, HV, K, V)
    if initial_state is not None:
        H_initial_state, S_initial_state = initial_state
        H_state += H_initial_state.to(torch.float)
        S += S_initial_state.to(torch.float)

    o = torch.zeros_like(v)
    for i in range(T):
        q_i, k_i, v_i = q[:, i], k[:, i], v[:, i]
        g_i, bk_i, bv_i = g[:, i], bk[:, i], bv[:, i]
        lamb_i, alpha_i = lamb[:, i], alpha[:, i]
        k_tilde_i = bk_i * k_i
        v_tilde_i = bv_i * v_i

        # anti-Hebbian state: decayed, then the outer product of the gated key
        H_state = H_state * g_i.exp()[..., None, :]
        H_state = H_state + k_tilde_i[..., :, None] * k_tilde_i[..., None, :]

        # readout and the low-rank nonlinear modulation of the query
        d_i = q_i - torch.einsum('bhkq,bhq->bhk', H_state, q_i)
        q_star_i = torch.einsum('hrk,bhk->bhr', v_, d_i)
        q_star_i = F.gelu(q_star_i)
        q_star_i = torch.einsum('hkr,bhr->bhk', u_, q_star_i)
        q_star_i = lamb_i * q_i + q_star_i
        q_tilde_i = alpha_i[..., None] * q_i + (1 - alpha_i[..., None]) * q_star_i

        # delta-rule Hebbian state: the decayed state is read first, then written
        S = S * g_i.exp()[..., None]
        v_new_i = v_tilde_i - torch.einsum('bhk,bhkv->bhv', k_tilde_i, S)
        S = S + k_tilde_i[..., :, None] * v_new_i[..., None, :]
        o[:, i] = torch.einsum('bhk,bhkv->bhv', q_tilde_i, S)

    if not output_final_state:
        H_state, S = None, None

    return o.to(dtype), (H_state, S)
