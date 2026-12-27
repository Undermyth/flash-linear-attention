# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Fused CCQ covariance read and query cleaning kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.ops.ccq.clean import _chunk_block_sums, _reshape_lambda_3d, _split_position_offset
from fla.ops.common.chunk_h import chunk_bwd_dh, chunk_fwd_h
from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, autotune_cache_kwargs, check_shared_mem, input_guard

BT_FUSED = 64
STATES_IN_FP32 = False


def _scan_chunks(x, dim):
    return x.movedim(dim, -1).cumsum(-1).movedim(-1, dim)


def _cumk_chunk_prefix(k, BT, cu_seqlens, chunk_indices, initial_state_K, need_final):
    B, T, H, K = k.shape
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    sums = _chunk_block_sums(k, BT, cu_seqlens, chunk_indices, NT)
    if cu_seqlens is None:
        sv = sums.view(B, NT, H, K)
        inc = _scan_chunks(sv, 1)
        prefix = inc - sv
        if initial_state_K is not None:
            prefix = prefix + initial_state_K.float()[:, None]
        final = None
        if need_final:
            final = inc[:, -1]
            if initial_state_K is not None:
                final = final + initial_state_K.float()
        return prefix.reshape(B * NT, H, K).contiguous(), final
    cs = _scan_chunks(sums, 0)
    ex = cs - sums
    co = prepare_chunk_offsets(cu_seqlens, BT).long()
    i_n = chunk_indices[:, 0].long()
    prefix = ex - ex.index_select(0, co[i_n])
    if initial_state_K is not None:
        prefix = prefix + initial_state_K.float()[i_n]
    final = None
    if need_final:
        final = cs.index_select(0, co[1:] - 1) - ex.index_select(0, co[:-1])
        if initial_state_K is not None:
            final = final + initial_state_K.float()
    return prefix.contiguous(), final


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'HAS_POS_OFFSET_TENSOR': lambda args: args['pos_offset_ptr'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [4, 8]
        for num_stages in [2, 3]
    ],
    key=['H', 'K', 'BT', 'BK', 'SUBTRACT_MEAN', 'IS_VARLEN', 'HAS_POS_OFFSET_TENSOR'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'NT', 'position_offset'])
def _ccq_fused_read_fwd_kernel(
    q,
    k,
    h,
    lam,
    prefix,
    pos_offset_ptr,
    qc,
    cu_seqlens,
    chunk_indices,
    T,
    NT,
    position_offset,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    SUBTRACT_MEAN: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_POS_OFFSET_TENSOR: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_local = eos - bos
    else:
        i_n = i_b
        T_local = tl.full((), T, dtype=tl.int64)
        i_tg = i_b * tl.full((), NT, dtype=tl.int64) + i_t
        bos = i_b * T_local

    if HAS_POS_OFFSET_TENSOR:
        pos_off = tl.load(pos_offset_ptr + i_n).to(tl.int64)
    else:
        pos_off = tl.full((), position_offset, dtype=tl.int64)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    qc += (bos * H + i_h) * K
    lam += bos * H + i_h
    h += (i_tg * H + i_h) * K * K
    prefix += (i_tg * H + i_h) * K

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    m_t = o_t < T_local
    pos = (o_t + 1 + pos_off).to(tl.float32)
    pos = tl.where(pos < 1.0, 1.0, pos)
    inv_pos = 1.0 / pos
    b_lam = tl.load(lam + o_t * H, mask=m_t, other=0.0).to(tl.float32)

    # pass 1: intra-chunk q k^T and s_t = m_t . q_t
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    b_s = tl.zeros([BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]
        b_q = tl.load(q + o_t[:, None] * H * K + o_k[None, :], mask=m_tk, other=0.0)
        b_k = tl.load(k + o_t[:, None] * H * K + o_k[None, :], mask=m_tk, other=0.0)
        b_A += tl.dot(b_q, tl.trans(b_k))
        if SUBTRACT_MEAN:
            b_pre = tl.load(prefix + o_k, mask=m_k, other=0.0)
            b_cum = b_pre[None, :] + tl.cumsum(b_k.to(tl.float32), axis=0)
            b_s += tl.sum(b_cum * b_q.to(tl.float32), axis=1)
    m_A = (o_t[:, None] >= o_t[None, :]) & m_t[:, None] & m_t[None, :]
    b_A = tl.where(m_A, b_A, 0.0).to(q.dtype.element_ty)
    b_sp = b_s * inv_pos * inv_pos

    # pass 2: per output tile, z = q C_prev + (A o M) k, then clean
    for i_v in range(tl.cdiv(K, BK)):
        o_v = i_v * BK + tl.arange(0, BK).to(tl.int64)
        m_v = o_v < K
        m_tv = m_t[:, None] & m_v[None, :]
        b_z = tl.zeros([BT, BK], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
            m_k = o_k < K
            b_q = tl.load(q + o_t[:, None] * H * K + o_k[None, :], mask=m_t[:, None] & m_k[None, :], other=0.0)
            b_h = tl.load(h + o_k[:, None] * K + o_v[None, :], mask=m_k[:, None] & m_v[None, :], other=0.0)
            b_z += tl.dot(b_q, b_h.to(b_q.dtype))
        b_kv = tl.load(k + o_t[:, None] * H * K + o_v[None, :], mask=m_tv, other=0.0)
        b_z += tl.dot(b_A, b_kv)
        b_qv = tl.load(q + o_t[:, None] * H * K + o_v[None, :], mask=m_tv, other=0.0).to(tl.float32)
        b_corr = b_z * inv_pos[:, None]
        if SUBTRACT_MEAN:
            b_pre = tl.load(prefix + o_v, mask=m_v, other=0.0)
            b_cum = b_pre[None, :] + tl.cumsum(b_kv.to(tl.float32), axis=0)
            b_corr -= b_sp[:, None] * b_cum
        b_out = b_qv - b_lam[:, None] * b_corr
        tl.store(qc + o_t[:, None] * H * K + o_v[None, :], b_out.to(qc.dtype.element_ty), mask=m_tv)


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'HAS_POS_OFFSET_TENSOR': lambda args: args['pos_offset_ptr'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in ([1, 2, 3] if check_shared_mem('hopper') else [1, 2])
    ],
    key=['H', 'K', 'BT', 'BK', 'SUBTRACT_MEAN', 'IS_VARLEN', 'HAS_POS_OFFSET_TENSOR'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'NT', 'position_offset', 'dlam_stride_v'])
def _ccq_fused_read_bwd_kernel(
    q,
    k,
    h,
    dh,
    lam,
    prefix,
    pos_offset_ptr,
    dqc,
    dq,
    dk,
    dlam,
    dm_tot,
    cu_seqlens,
    chunk_indices,
    T,
    NT,
    position_offset,
    dlam_stride_v,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    SUBTRACT_MEAN: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_POS_OFFSET_TENSOR: tl.constexpr,
):
    i_v = tl.program_id(0).to(tl.int64)
    i_t = tl.program_id(1).to(tl.int64)
    i_bh = tl.program_id(2).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_local = eos - bos
    else:
        i_n = i_b
        T_local = tl.full((), T, dtype=tl.int64)
        i_tg = i_b * tl.full((), NT, dtype=tl.int64) + i_t
        bos = i_b * T_local

    if HAS_POS_OFFSET_TENSOR:
        pos_off = tl.load(pos_offset_ptr + i_n).to(tl.int64)
    else:
        pos_off = tl.full((), position_offset, dtype=tl.int64)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    dqc += (bos * H + i_h) * K
    dq += (bos * H + i_h) * K
    dk += (bos * H + i_h) * K
    lam += bos * H + i_h
    dlam += i_v * tl.full((), dlam_stride_v, dtype=tl.int64) + bos * H + i_h
    h += (i_tg * H + i_h) * K * K
    dh += (i_tg * H + i_h) * K * K
    prefix += (i_tg * H + i_h) * K
    dm_tot += (i_tg * H + i_h) * K

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    m_t = o_t < T_local
    pos = (o_t + 1 + pos_off).to(tl.float32)
    pos = tl.where(pos < 1.0, 1.0, pos)
    inv_pos = 1.0 / pos
    b_lam = tl.load(lam + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    b_lp = b_lam * inv_pos
    o_v = i_v * BK + tl.arange(0, BK).to(tl.int64)
    m_v = o_v < K
    m_tv = m_t[:, None] & m_v[None, :]

    # pass 1 over K tiles: A = q k^T, B = dz k^T, s = m . q, w = m . dqc, and state products
    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    b_B = tl.zeros([BT, BT], dtype=tl.float32)
    b_s = tl.zeros([BT], dtype=tl.float32)
    b_w = tl.zeros([BT], dtype=tl.float32)
    b_z = tl.zeros([BT, BK], dtype=tl.float32)
    b_dq = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk = tl.zeros([BT, BK], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]
        m_kv = m_k[:, None] & m_v[None, :]
        b_q = tl.load(q + o_t[:, None] * H * K + o_k[None, :], mask=m_tk, other=0.0)
        b_k = tl.load(k + o_t[:, None] * H * K + o_k[None, :], mask=m_tk, other=0.0)
        b_g = tl.load(dqc + o_t[:, None] * H * K + o_k[None, :], mask=m_tk, other=0.0)
        b_dz = (-b_lp[:, None] * b_g.to(tl.float32)).to(b_k.dtype)
        b_A += tl.dot(b_q, tl.trans(b_k))
        b_B += tl.dot(b_dz, tl.trans(b_k))
        b_h = tl.load(h + o_k[:, None] * K + o_v[None, :], mask=m_kv, other=0.0).to(b_q.dtype)
        b_z += tl.dot(b_q, b_h)
        b_dq += tl.dot(b_dz, b_h)
        b_dh1 = tl.load(dh + o_k[:, None] * K + o_v[None, :], mask=m_kv, other=0.0)
        b_dh2 = tl.load(dh + o_v[:, None] * K + o_k[None, :], mask=m_v[:, None] & m_k[None, :], other=0.0)
        b_dk += tl.dot(b_k, (b_dh1 + tl.trans(b_dh2)).to(b_k.dtype))
        if SUBTRACT_MEAN:
            b_pre = tl.load(prefix + o_k, mask=m_k, other=0.0)
            b_cum = b_pre[None, :] + tl.cumsum(b_k.to(tl.float32), axis=0)
            b_s += tl.sum(b_cum * b_q.to(tl.float32), axis=1)
            b_w += tl.sum(b_cum * b_g.to(tl.float32), axis=1)
    m_A = (o_t[:, None] >= o_t[None, :]) & m_t[:, None] & m_t[None, :]
    b_A = tl.where(m_A, b_A, 0.0).to(q.dtype.element_ty)
    b_B = tl.where(m_A, b_B, 0.0).to(q.dtype.element_ty)
    b_ds = b_lam * b_w * inv_pos * inv_pos
    b_dm_g = b_lam * b_s * inv_pos * inv_pos

    b_gv = tl.load(dqc + o_t[:, None] * H * K + o_v[None, :], mask=m_tv, other=0.0)
    b_qv = tl.load(q + o_t[:, None] * H * K + o_v[None, :], mask=m_tv, other=0.0)
    b_kv = tl.load(k + o_t[:, None] * H * K + o_v[None, :], mask=m_tv, other=0.0)
    b_gvf = b_gv.to(tl.float32)

    b_z += tl.dot(b_A, b_kv)
    b_dq += tl.dot(b_B, b_kv) + b_gvf
    b_u = tl.sum(b_gvf * b_z, axis=1)
    if SUBTRACT_MEAN:
        b_pre = tl.load(prefix + o_v, mask=m_v, other=0.0)
        b_cum = b_pre[None, :] + tl.cumsum(b_kv.to(tl.float32), axis=0)
        b_dq += b_ds[:, None] * b_cum
    tl.store(dq + o_t[:, None] * H * K + o_v[None, :], b_dq.to(dq.dtype.element_ty), mask=m_tv)

    b_dzv = (-b_lp[:, None] * b_gvf).to(b_qv.dtype)
    b_dk += tl.dot(tl.trans(b_A), b_dzv) + tl.dot(tl.trans(b_B), b_qv)
    if SUBTRACT_MEAN:
        b_dm = b_dm_g[:, None] * b_gvf + b_ds[:, None] * b_qv.to(tl.float32)
        b_dm = tl.where(m_t[:, None], b_dm, 0.0)
        b_tot = tl.sum(b_dm, axis=0)
        b_dk += b_tot[None, :] - tl.cumsum(b_dm, axis=0) + b_dm
        tl.store(dm_tot + o_v, b_tot, mask=m_v)
    tl.store(dk + o_t[:, None] * H * K + o_v[None, :], b_dk, mask=m_tv)

    b_dl = -b_u * inv_pos
    if SUBTRACT_MEAN:
        b_dl += tl.where(i_v == 0, b_s * b_w * inv_pos * inv_pos, 0.0)
    tl.store(dlam + o_t * H, b_dl, mask=m_t)


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T', 'NT'])
def _ccq_add_carry_kernel(
    src,
    carry,
    dst,
    cu_seqlens,
    chunk_indices,
    T,
    NT,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_local = eos - bos
    else:
        T_local = tl.full((), T, dtype=tl.int64)
        i_tg = i_b * tl.full((), NT, dtype=tl.int64) + i_t
        bos = i_b * T_local
    src += (bos * H + i_h) * K
    dst += (bos * H + i_h) * K
    carry += (i_tg * H + i_h) * K
    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    m_t = o_t < T_local
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
        m_k = o_k < K
        m_tk = m_t[:, None] & m_k[None, :]
        b_x = tl.load(src + o_t[:, None] * H * K + o_k[None, :], mask=m_tk, other=0.0)
        b_c = tl.load(carry + o_k, mask=m_k, other=0.0)
        tl.store(dst + o_t[:, None] * H * K + o_k[None, :], (b_x + b_c[None, :]).to(dst.dtype.element_ty), mask=m_tk)


def _chunk_meta(T, B, cu_seqlens, BT):
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    return chunk_indices, NT, NT if cu_seqlens is None else 0


def _chunk_carry(dm_tot, B, NT, cu_seqlens, chunk_indices, BT, dfinal_mean):
    NTG, H, K = dm_tot.shape
    if cu_seqlens is None:
        tv = dm_tot.view(B, NT, H, K)
        inc = _scan_chunks(tv, 1)
        total = inc[:, -1]
        carry = total[:, None] - inc
        if dfinal_mean is not None:
            carry = carry + dfinal_mean.float()[:, None]
            total = total + dfinal_mean.float()
        return carry.reshape(NTG, H, K).contiguous(), total
    cs = _scan_chunks(dm_tot, 0)
    co = prepare_chunk_offsets(cu_seqlens, BT).long()
    i_n = chunk_indices[:, 0].long()
    seg_last = co[1:] - 1
    seg_first = co[:-1]
    total = cs.index_select(0, seg_last) - cs.index_select(0, seg_first) + dm_tot.index_select(0, seg_first)
    carry = cs.index_select(0, seg_last[i_n]) - cs
    if dfinal_mean is not None:
        carry = carry + dfinal_mean.float()[i_n]
        total = total + dfinal_mean.float()
    return carry.contiguous(), total


def _positions(T, B, H, cu_seqlens, position_offset, device):
    pos_scalar, pos_tensor = _split_position_offset(position_offset, device)
    if cu_seqlens is None:
        base = torch.arange(1, T + 1, device=device, dtype=torch.float32).view(1, T)
        if pos_tensor is not None:
            pos = base + pos_tensor.float().view(B, 1)
        else:
            pos = (base + pos_scalar).expand(B, T)
        return pos.clamp_min(1.0).unsqueeze(-1).expand(B, T, H)
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
    starts = torch.repeat_interleave(cu_seqlens[:-1].long(), lengths)
    pos = (torch.arange(T, device=device) - starts + 1).float()
    if pos_tensor is not None:
        pos = pos + torch.repeat_interleave(pos_tensor.float(), lengths)
    else:
        pos = pos + pos_scalar
    return pos.clamp_min(1.0).view(1, T, 1).expand(B, T, H)


def _fused_read_fwd(
    q,
    k,
    lam3,
    position_offset,
    initial_cov_state,
    initial_mean_state,
    output_final_state,
    subtract_mean,
    cu_seqlens,
):
    B, T, H, K = q.shape
    BT = BT_FUSED
    chunk_indices, NT, NT_arg = _chunk_meta(T, B, cu_seqlens, BT)
    pos_scalar, pos_tensor = _split_position_offset(position_offset, q.device)
    h, final_cov = chunk_fwd_h(
        k=k,
        v=k,
        h0=initial_cov_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
        states_in_fp32=False,
    )
    need_final = bool(output_final_state and subtract_mean)
    if subtract_mean or need_final:
        prefix, final_mean = _cumk_chunk_prefix(k, BT, cu_seqlens, chunk_indices, initial_mean_state, need_final)
    else:
        prefix, final_mean = torch.empty(0, device=q.device, dtype=torch.float32), None
    qc = torch.empty_like(q)
    max_bk = 32 if (q.dtype == torch.float32 and not check_shared_mem('hopper')) else 64
    BK = min(max_bk, triton.next_power_of_2(K))
    _ccq_fused_read_fwd_kernel[(NT, B * H)](
        q,
        k,
        h,
        lam3,
        prefix,
        pos_tensor,
        qc,
        cu_seqlens,
        chunk_indices,
        T,
        NT_arg,
        pos_scalar,
        H=H,
        K=K,
        BT=BT,
        BK=BK,
        SUBTRACT_MEAN=bool(subtract_mean),
    )
    return qc, final_cov, final_mean


def _fused_read_bwd(
    q,
    k,
    lam3,
    dqc,
    position_offset,
    initial_cov_state,
    initial_mean_state,
    subtract_mean,
    cu_seqlens,
    dfinal_cov,
    dfinal_mean,
):
    B, T, H, K = q.shape
    BT = BT_FUSED
    chunk_indices, NT, NT_arg = _chunk_meta(T, B, cu_seqlens, BT)
    pos_scalar, pos_tensor = _split_position_offset(position_offset, q.device)
    # keep covariance states in the activation dtype to match the GDN backbone
    h, _ = chunk_fwd_h(
        k=k,
        v=k,
        h0=initial_cov_state,
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
        states_in_fp32=STATES_IN_FP32,
    )
    pos = _positions(T, B, H, cu_seqlens, position_offset, q.device)
    dz = (-(lam3.float() / pos)[..., None] * dqc.float()).to(q.dtype)
    dh, dh0 = chunk_bwd_dh(
        q=q,
        k=k,
        v=k,
        do=dz,
        h0=initial_cov_state,
        dht=dfinal_cov,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
        states_in_fp32=STATES_IN_FP32,
    )
    if subtract_mean:
        prefix, _ = _cumk_chunk_prefix(k, BT, cu_seqlens, chunk_indices, initial_mean_state, False)
    else:
        prefix = torch.empty(0, device=q.device, dtype=torch.float32)
    dq = torch.empty_like(q)
    dk32 = torch.empty(B, T, H, K, device=q.device, dtype=torch.float32)
    max_bk = 32 if (q.dtype == torch.float32 and not check_shared_mem('hopper')) else 64
    BK = min(max_bk, triton.next_power_of_2(K))
    NV = triton.cdiv(K, BK)
    dlam_part = torch.empty(NV, B, T, H, device=q.device, dtype=torch.float32)
    NTG = B * NT if cu_seqlens is None else NT
    dm_tot = torch.zeros(NTG, H, K, device=q.device, dtype=torch.float32)
    _ccq_fused_read_bwd_kernel[(NV, NT, B * H)](
        q,
        k,
        h,
        dh,
        lam3,
        prefix,
        pos_tensor,
        dqc,
        dq,
        dk32,
        dlam_part,
        dm_tot,
        cu_seqlens,
        chunk_indices,
        T,
        NT_arg,
        pos_scalar,
        B * T * H,
        H=H,
        K=K,
        BT=BT,
        BK=BK,
        SUBTRACT_MEAN=bool(subtract_mean),
    )
    dlam = dlam_part.sum(0)
    dmean0 = None
    if subtract_mean or dfinal_mean is not None:
        carry, total = _chunk_carry(dm_tot, B, NT, cu_seqlens, chunk_indices, BT, dfinal_mean)
        if initial_mean_state is not None and initial_mean_state.requires_grad:
            dmean0 = total.to(initial_mean_state.dtype)
    else:
        carry = torch.zeros(NTG, H, K, device=q.device, dtype=torch.float32)
    dk = torch.empty_like(k)
    _ccq_add_carry_kernel[(NT, B * H)](
        dk32,
        carry,
        dk,
        cu_seqlens,
        chunk_indices,
        T,
        NT_arg,
        H=H,
        K=K,
        BT=BT,
        BK=BK,
    )
    if dh0 is not None and initial_cov_state is not None and initial_cov_state.requires_grad:
        dh0 = dh0.to(initial_cov_state.dtype)
    else:
        dh0 = None
    return dq, dk, dlam, dh0, dmean0


class FusedCCQCleanRead(torch.autograd.Function):
    """Fused covariance read and query cleaning returning (q_clean, final_cov, final_mean)."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q,
        k,
        lambda_h,
        position_offset,
        initial_cov_state,
        initial_mean_state,
        output_final_state,
        subtract_mean,
        cu_seqlens,
    ):
        lam3 = _reshape_lambda_3d(lambda_h, q)
        qc, final_cov, final_mean = _fused_read_fwd(
            q,
            k,
            lam3,
            position_offset,
            initial_cov_state,
            initial_mean_state,
            output_final_state,
            subtract_mean,
            cu_seqlens,
        )
        pos_scalar, pos_tensor = _split_position_offset(position_offset, q.device)
        ctx.save_for_backward(q, k, lam3, initial_cov_state, initial_mean_state, cu_seqlens, pos_tensor)
        ctx.lambda_h = lambda_h if isinstance(lambda_h, torch.Tensor) else None
        ctx.pos_scalar = pos_scalar
        ctx.subtract_mean = bool(subtract_mean)
        return qc, final_cov, final_mean

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, dqc, dfinal_cov, dfinal_mean):
        q, k, lam3, h0, m0, cu_seqlens, pos_tensor = ctx.saved_tensors
        pos_for_bwd = pos_tensor if pos_tensor is not None else ctx.pos_scalar
        dq, dk, dlam3, dh0, dm0 = _fused_read_bwd(
            q,
            k,
            lam3,
            dqc,
            pos_for_bwd,
            h0,
            m0,
            ctx.subtract_mean,
            cu_seqlens,
            dfinal_cov,
            dfinal_mean,
        )
        lam_t = ctx.lambda_h
        dl = None
        if lam_t is not None and lam_t.requires_grad:
            if lam_t.ndim == 0:
                dl = dlam3.sum()
            elif lam_t.ndim == 1:
                dl = dlam3.sum(dim=(0, 1))
            elif lam_t.ndim == 4 and lam_t.shape[-1] == 1:
                dl = dlam3.unsqueeze(-1)
            else:
                dl = dlam3
            dl = dl.to(lam_t.dtype)
        return (
            dq if q.requires_grad else None,
            dk if k.requires_grad else None,
            dl,
            None,
            dh0,
            dm0,
            None,
            None,
            None,
        )


def fused_ccq_clean_read(
    q,
    k,
    lambda_h,
    *,
    position_offset=0,
    initial_cov_state=None,
    initial_mean_state=None,
    output_final_state=False,
    subtract_mean=True,
    cu_seqlens=None,
):
    """Fused replacement for covariance read plus CCQ query cleaning."""
    qc, final_cov, final_mean = FusedCCQCleanRead.apply(
        q,
        k,
        lambda_h,
        position_offset,
        initial_cov_state,
        initial_mean_state,
        bool(output_final_state),
        bool(subtract_mean),
        cu_seqlens,
    )
    if not output_final_state:
        final_cov, final_mean = None, None
    return qc, final_cov, final_mean
