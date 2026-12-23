# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Input gating preparation for the simple gated anti-Hebbian delta rule.

Before entering the two state loops, the preparation stage builds:

- ``q_hat = scale * q``, expanded from ``H`` to ``HV`` heads,
- ``k_hv = k``, expanded from ``H`` to ``HV`` heads (zero-copy when ``HV == H``),
- ``v_h = beta_h * k``, the scalar-gated value of the anti-Hebbian state.

Folding ``beta_h`` into the value side avoids taking ``sqrt(beta_h)`` while keeping
Stage 1 a plain GLA pass and Stage 2 a strict KDA pass.
"""

import torch
import triton
import triton.language as tl

from fla.utils import input_guard


@triton.jit(do_not_specialize=['T'])
def simple_gahd_prep_fwd_kernel(
    q,
    k,
    beta_h,
    q_hat,
    k_hv,
    v_h,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    EXPAND_K: tl.constexpr,
    USE_BETA_SIGMOID: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_k = tl.program_id(1).to(tl.int64)
    i_bhv = tl.program_id(2).to(tl.int64)
    i_b, i_hv = i_bhv // HV, i_bhv % HV
    i_h = i_hv // (HV // H)

    bos = i_b * T
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    beta_h += bos * HV + i_hv
    q_hat += (bos * HV + i_hv) * K
    v_h += (bos * HV + i_hv) * K
    if EXPAND_K:
        k_hv += (bos * HV + i_hv) * K

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
    m_t = o_t < T
    m_k = o_k < K
    m = m_t[:, None] & m_k[None, :]

    p_q = q + o_t[:, None] * (H * K) + o_k[None, :]
    p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
    p_bh = beta_h + o_t * HV
    p_q_hat = q_hat + o_t[:, None] * (HV * K) + o_k[None, :]
    p_v_h = v_h + o_t[:, None] * (HV * K) + o_k[None, :]

    b_q = tl.load(p_q, mask=m, other=0.0).to(tl.float32)
    b_k = tl.load(p_k, mask=m, other=0.0).to(tl.float32)
    b_bh = tl.load(p_bh, mask=m_t, other=0.0).to(tl.float32)
    b_beta = tl.sigmoid(b_bh) if USE_BETA_SIGMOID else b_bh

    tl.store(p_q_hat, (b_q * scale).to(p_q_hat.dtype.element_ty), mask=m)
    tl.store(p_v_h, (b_k * b_beta[:, None]).to(p_v_h.dtype.element_ty), mask=m)
    if EXPAND_K:
        p_k_hv = k_hv + o_t[:, None] * (HV * K) + o_k[None, :]
        tl.store(p_k_hv, b_k.to(p_k_hv.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=['T'])
def simple_gahd_prep_bwd_kernel(
    dq_hat,
    dq_A,
    dk_H,
    dk_S,
    dv_H,
    k,
    beta_h,
    dq,
    dk,
    dbeta_h_partial,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    USE_BETA_SIGMOID: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_k = tl.program_id(1).to(tl.int64)
    i_bh = tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    G: tl.constexpr = HV // H

    bos = i_b * T
    k += (bos * H + i_h) * K
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
    m_t = o_t < T
    m_k = o_k < K
    m = m_t[:, None] & m_k[None, :]

    p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
    b_k = tl.load(p_k, mask=m, other=0.0).to(tl.float32)

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    for i_g in range(G):
        i_hv = i_h * G + i_g
        base_hvk = (bos * HV + i_hv) * K + o_t[:, None] * (HV * K) + o_k[None, :]
        p_bh = beta_h + bos * HV + i_hv + o_t * HV

        b_bh = tl.load(p_bh, mask=m_t, other=0.0).to(tl.float32)
        b_beta = tl.sigmoid(b_bh) if USE_BETA_SIGMOID else b_bh

        b_dq_hat = tl.load(dq_hat + base_hvk, mask=m, other=0.0).to(tl.float32)
        b_dq_a = tl.load(dq_A + base_hvk, mask=m, other=0.0).to(tl.float32)
        b_dk_h = tl.load(dk_H + base_hvk, mask=m, other=0.0).to(tl.float32)
        b_dk_s = tl.load(dk_S + base_hvk, mask=m, other=0.0).to(tl.float32)
        b_dv_h = tl.load(dv_H + base_hvk, mask=m, other=0.0).to(tl.float32)

        b_dq += (b_dq_hat + b_dq_a) * scale
        b_dk += b_dk_h + b_dk_s + b_dv_h * b_beta[:, None]

        b_db = tl.sum(b_dv_h * b_k, axis=1)
        if USE_BETA_SIGMOID:
            b_db = b_db * b_beta * (1.0 - b_beta)
        # offset explicitly for [NK, B, T, HV] layout
        p_db = dbeta_h_partial + (i_k * (tl.num_programs(2).to(tl.int64) // H) * T + bos) * HV + o_t * HV + i_hv
        tl.store(p_db, b_db.to(p_db.dtype.element_ty), mask=m_t)

    p_dq = dq + o_t[:, None] * (H * K) + o_k[None, :]
    p_dk = dk + o_t[:, None] * (H * K) + o_k[None, :]
    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m)
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m)


@input_guard
def simple_gahd_prep_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    beta_h: torch.Tensor,
    scale: float = 1.0,
    use_beta_sigmoid_in_kernel: bool = False,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = q.shape
    HV = beta_h.shape[2]
    BT = chunk_size
    NT = triton.cdiv(T, BT)
    BK = min(triton.next_power_of_2(K), 128)
    expand_k = HV > H

    q_hat = torch.empty(B, T, HV, K, dtype=q.dtype, device=q.device)
    k_hv = torch.empty(B, T, HV, K, dtype=k.dtype, device=k.device) if expand_k else k
    v_h = torch.empty(B, T, HV, K, dtype=k.dtype, device=k.device)

    simple_gahd_prep_fwd_kernel[(NT, triton.cdiv(K, BK), B * HV)](
        q=q,
        k=k,
        beta_h=beta_h,
        q_hat=q_hat,
        k_hv=k_hv,
        v_h=v_h,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BK=BK,
        EXPAND_K=expand_k,
        USE_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
    )
    return q_hat, k_hv, v_h


@input_guard
def simple_gahd_prep_bwd(
    dq_hat: torch.Tensor,
    dq_A: torch.Tensor,
    dk_H: torch.Tensor,
    dk_S: torch.Tensor,
    dv_H: torch.Tensor,
    k: torch.Tensor,
    beta_h: torch.Tensor,
    scale: float = 1.0,
    use_beta_sigmoid_in_kernel: bool = False,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    HV = beta_h.shape[2]
    BT = chunk_size
    NT = triton.cdiv(T, BT)
    BK = min(triton.next_power_of_2(K), 128)
    NK = triton.cdiv(K, BK)

    dq = torch.empty(B, T, H, K, dtype=torch.float, device=dq_hat.device)
    dk = torch.empty(B, T, H, K, dtype=torch.float, device=k.device)
    dbeta_h_partial = torch.empty(NK, B, T, HV, dtype=torch.float, device=beta_h.device)

    simple_gahd_prep_bwd_kernel[(NT, NK, B * H)](
        dq_hat=dq_hat,
        dq_A=dq_A,
        dk_H=dk_H,
        dk_S=dk_S,
        dv_H=dv_H,
        k=k,
        beta_h=beta_h,
        dq=dq,
        dk=dk,
        dbeta_h_partial=dbeta_h_partial,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BK=BK,
        USE_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
    )
    dbeta_h = dbeta_h_partial.sum(0) if NK > 1 else dbeta_h_partial.squeeze(0)
    return dq, dk, dbeta_h
