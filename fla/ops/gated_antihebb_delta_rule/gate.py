# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Input gating preparation for the gated anti-Hebbian delta rule.

GAHD updates two states from the same gated key, but reads the query-side state with
a query that is expanded over the value heads. The preparation stage therefore does
three things before the two state loops:

- ``q_hat = scale * q``, expanded from ``H`` to ``HV`` heads,
- ``k_tilde = beta_k * k``, also expanded to ``HV`` heads,
- ``v_tilde = beta_v * v``.

Downstream kernels then run with a single shared head count, so the chunk kernels of
the delta-rule state are reused unchanged. The raw ``beta_k``/``beta_v`` logits are kept
as the signature inputs: applying ``sigmoid`` here (rather than outside the autograd
function) keeps the value-head expansion out of the graph.
"""

import torch
import triton
import triton.language as tl

from fla.ops.utils import prepare_chunk_indices
from fla.utils import input_guard


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def gahd_prep_fwd_k_kernel(
    q,
    k,
    bk,
    q_hat,
    k_tilde,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    USE_BETA_SIGMOID: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_k, i_bhv = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2).to(tl.int64)
    i_b, i_hv = i_bhv // HV, i_bhv % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    bk += (bos * HV + i_hv) * K
    q_hat += (bos * HV + i_hv) * K
    k_tilde += (bos * HV + i_hv) * K

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    m = (o_t[:, None] < T) & (o_k[None, :] < K)
    p_q = q + o_t[:, None] * (H * K) + o_k[None, :]
    p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
    p_bk = bk + o_t[:, None] * (HV * K) + o_k[None, :]
    p_q_hat = q_hat + o_t[:, None] * (HV * K) + o_k[None, :]
    p_k_tilde = k_tilde + o_t[:, None] * (HV * K) + o_k[None, :]

    b_q = tl.load(p_q, mask=m, other=0.0).to(tl.float32)
    b_k = tl.load(p_k, mask=m, other=0.0).to(tl.float32)
    b_bk = tl.load(p_bk, mask=m, other=0.0).to(tl.float32)
    b_beta = tl.sigmoid(b_bk) if USE_BETA_SIGMOID else b_bk

    tl.store(p_q_hat, (b_q * scale).to(p_q_hat.dtype.element_ty), mask=m)
    tl.store(p_k_tilde, (b_k * b_beta).to(p_k_tilde.dtype.element_ty), mask=m)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def gahd_prep_fwd_v_kernel(
    v,
    bv,
    v_tilde,
    cu_seqlens,
    chunk_indices,
    T,
    HV: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_BETA_SIGMOID: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_v, i_bhv = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2).to(tl.int64)
    i_b, i_hv = i_bhv // HV, i_bhv % HV
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    v += (bos * HV + i_hv) * V
    bv += (bos * HV + i_hv) * V
    v_tilde += (bos * HV + i_hv) * V

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m = (o_t[:, None] < T) & (o_v[None, :] < V)
    p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
    p_bv = bv + o_t[:, None] * (HV * V) + o_v[None, :]
    p_v_tilde = v_tilde + o_t[:, None] * (HV * V) + o_v[None, :]

    b_v = tl.load(p_v, mask=m, other=0.0).to(tl.float32)
    b_bv = tl.load(p_bv, mask=m, other=0.0).to(tl.float32)
    b_beta = tl.sigmoid(b_bv) if USE_BETA_SIGMOID else b_bv

    tl.store(p_v_tilde, (b_v * b_beta).to(p_v_tilde.dtype.element_ty), mask=m)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def gahd_prep_bwd_k_kernel(
    dq_hat,
    dk_tilde,
    k,
    bk,
    dq,
    dk,
    dbk,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    USE_BETA_SIGMOID: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_k, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    G: tl.constexpr = HV // H
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    k += (bos * H + i_h) * K
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K

    o_t = i_t * BT + tl.arange(0, BT)
    o_k = i_k * BK + tl.arange(0, BK)
    m = (o_t[:, None] < T) & (o_k[None, :] < K)
    p_k = k + o_t[:, None] * (H * K) + o_k[None, :]
    p_dq = dq + o_t[:, None] * (H * K) + o_k[None, :]
    p_dk = dk + o_t[:, None] * (H * K) + o_k[None, :]

    b_k = tl.load(p_k, mask=m, other=0.0).to(tl.float32)

    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    for i_g in range(G):
        i_hv = i_h * G + i_g
        p_dq_hat = dq_hat + (bos * HV + i_hv) * K + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dk_tilde = dk_tilde + (bos * HV + i_hv) * K + o_t[:, None] * (HV * K) + o_k[None, :]
        p_bk = bk + (bos * HV + i_hv) * K + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dbk = dbk + (bos * HV + i_hv) * K + o_t[:, None] * (HV * K) + o_k[None, :]

        b_bk = tl.load(p_bk, mask=m, other=0.0).to(tl.float32)
        b_dq_hat = tl.load(p_dq_hat, mask=m, other=0.0).to(tl.float32)
        b_dk_tilde = tl.load(p_dk_tilde, mask=m, other=0.0).to(tl.float32)

        # the beta activation is fused here so that the raw logits stay the graph input
        b_beta = tl.sigmoid(b_bk) if USE_BETA_SIGMOID else b_bk
        b_dq += b_dq_hat * scale
        b_dk += b_dk_tilde * b_beta
        b_dbk = b_dk_tilde * b_k * (b_beta * (1 - b_beta) if USE_BETA_SIGMOID else 1.0)
        tl.store(p_dbk, b_dbk.to(p_dbk.dtype.element_ty), mask=m)

    tl.store(p_dq, b_dq.to(p_dq.dtype.element_ty), mask=m)
    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), mask=m)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def gahd_prep_bwd_v_kernel(
    dv_tilde,
    v,
    bv,
    dv,
    dbv,
    cu_seqlens,
    chunk_indices,
    T,
    HV: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_BETA_SIGMOID: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t, i_v, i_bhv = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2).to(tl.int64)
    i_b, i_hv = i_bhv // HV, i_bhv % HV
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    v += (bos * HV + i_hv) * V
    bv += (bos * HV + i_hv) * V
    dv += (bos * HV + i_hv) * V
    dbv += (bos * HV + i_hv) * V
    dv_tilde += (bos * HV + i_hv) * V

    o_t = i_t * BT + tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    m = (o_t[:, None] < T) & (o_v[None, :] < V)
    p_v = v + o_t[:, None] * (HV * V) + o_v[None, :]
    p_bv = bv + o_t[:, None] * (HV * V) + o_v[None, :]
    p_dv = dv + o_t[:, None] * (HV * V) + o_v[None, :]
    p_dbv = dbv + o_t[:, None] * (HV * V) + o_v[None, :]
    p_dv_tilde = dv_tilde + o_t[:, None] * (HV * V) + o_v[None, :]

    b_v = tl.load(p_v, mask=m, other=0.0).to(tl.float32)
    b_bv = tl.load(p_bv, mask=m, other=0.0).to(tl.float32)
    b_dv_tilde = tl.load(p_dv_tilde, mask=m, other=0.0).to(tl.float32)

    b_beta = tl.sigmoid(b_bv) if USE_BETA_SIGMOID else b_bv
    b_dbv = b_dv_tilde * b_v * (b_beta * (1 - b_beta) if USE_BETA_SIGMOID else 1.0)
    tl.store(p_dv, (b_dv_tilde * b_beta).to(p_dv.dtype.element_ty), mask=m)
    tl.store(p_dbv, b_dbv.to(p_dbv.dtype.element_ty), mask=m)


@input_guard
def gahd_prep_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bk: torch.Tensor,
    bv: torch.Tensor,
    scale: float = 1.0,
    use_beta_sigmoid_in_kernel: bool = True,
    chunk_size: int = 64,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK = min(triton.next_power_of_2(K), 128)
    BV = min(triton.next_power_of_2(V), 128)

    q_hat = torch.empty(B, T, HV, K, dtype=q.dtype, device=q.device)
    k_tilde = torch.empty(B, T, HV, K, dtype=k.dtype, device=k.device)
    v_tilde = torch.empty_like(v)

    gahd_prep_fwd_k_kernel[(NT, triton.cdiv(K, BK), B * HV)](
        q=q,
        k=k,
        bk=bk,
        q_hat=q_hat,
        k_tilde=k_tilde,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BK=BK,
        USE_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
    )
    gahd_prep_fwd_v_kernel[(NT, triton.cdiv(V, BV), B * HV)](
        v=v,
        bv=bv,
        v_tilde=v_tilde,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        HV=HV,
        V=V,
        BT=BT,
        BV=BV,
        USE_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
    )
    return q_hat, k_tilde, v_tilde


@input_guard
def gahd_prep_bwd(
    dq_hat: torch.Tensor,
    dk_tilde: torch.Tensor,
    dv_tilde: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bk: torch.Tensor,
    bv: torch.Tensor,
    scale: float = 1.0,
    use_beta_sigmoid_in_kernel: bool = True,
    chunk_size: int = 64,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK = min(triton.next_power_of_2(K), 128)
    BV = min(triton.next_power_of_2(V), 128)

    # both are fully overwritten by the kernel below; zero-filling them first was a full
    # extra fp32 pass over `[B, T, H, K]`
    dq = torch.empty(B, T, H, K, dtype=torch.float, device=dq_hat.device)
    dk = torch.empty(B, T, H, K, dtype=torch.float, device=k.device)
    dbk = torch.empty(B, T, HV, K, dtype=torch.float, device=bk.device)
    dv = torch.empty(B, T, HV, V, dtype=v.dtype, device=v.device)
    dbv = torch.empty(B, T, HV, V, dtype=torch.float, device=bv.device)

    gahd_prep_bwd_k_kernel[(NT, triton.cdiv(K, BK), B * H)](
        dq_hat=dq_hat,
        dk_tilde=dk_tilde,
        k=k,
        bk=bk,
        dq=dq,
        dk=dk,
        dbk=dbk,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BT=BT,
        BK=BK,
        USE_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
    )
    gahd_prep_bwd_v_kernel[(NT, triton.cdiv(V, BV), B * HV)](
        dv_tilde=dv_tilde,
        v=v,
        bv=bv,
        dv=dv,
        dbv=dbv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        HV=HV,
        V=V,
        BT=BT,
        BV=BV,
        USE_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
    )
    return dq, dk, dv, dbk, dbv
