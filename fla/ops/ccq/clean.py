# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Shared CCQ cleaning kernels used by both CCQ-GDN and CCQ-GLA."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from fla.ops.gla.fused_recurrent import fused_recurrent_gla
from fla.ops.simple_gla import chunk_simple_gla
from fla.ops.utils.index import prepare_chunk_indices, prepare_chunk_offsets
from fla.utils import (
    autocast_custom_bwd,
    autocast_custom_fwd,
    autotune_cache_kwargs,
    check_shared_mem,
    input_guard,
)


def _split_position_offset(
    position_offset: int | torch.Tensor,
    device: torch.device,
) -> tuple[int, torch.Tensor | None]:
    """Normalize a scalar or per-sequence tensor position offset for Triton kernels."""
    if isinstance(position_offset, torch.Tensor):
        if position_offset.ndim != 1:
            raise ValueError(f"`position_offset` tensor must be 1D, got shape {tuple(position_offset.shape)}.")
        return 0, position_offset.to(device=device, dtype=torch.int64).contiguous()
    return int(position_offset), None


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T', 'NT'])
def _chunk_block_sum_kernel(
    x_ptr,
    out_ptr,
    cu_seqlens,
    chunk_indices,
    T,
    NT,
    stride_xb,
    stride_xt,
    stride_xh,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    s_xb = tl.full((), stride_xb, dtype=tl.int64)
    s_xt = tl.full((), stride_xt, dtype=tl.int64)
    s_xh = tl.full((), stride_xh, dtype=tl.int64)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_tl = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_local = eos - bos
        t_start = i_tl * BT
        row = i_t
        base = x_ptr + bos * s_xt + i_h * s_xh
    else:
        T_local = tl.full((), T, dtype=tl.int64)
        nt_i64 = tl.full((), NT, dtype=tl.int64)
        t_start = i_t * BT
        row = i_b * nt_i64 + i_t
        base = x_ptr + i_b * s_xb + i_h * s_xh

    offs_t = t_start + tl.arange(0, BT).to(tl.int64)
    mask_t = offs_t < T_local
    for i_k in range(tl.cdiv(K, BK)):
        offs_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
        mask_k = offs_k < K
        x = tl.load(
            base + offs_t[:, None] * s_xt + offs_k[None, :],
            mask=mask_t[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        s = tl.sum(tl.where(mask_t[:, None], x, 0.0), axis=0)
        tl.store(out_ptr + (row * H + i_h) * K + offs_k, s, mask=mask_k)


@triton.heuristics({'IS_VARLEN': lambda args: args['cu_seqlens'] is not None})
@triton.jit(do_not_specialize=['T', 'NT'])
def _suffix_apply_kernel(
    src_ptr,
    carry_ptr,
    dst_ptr,
    cu_seqlens,
    chunk_indices,
    T,
    NT,
    stride_sb,
    stride_st,
    stride_sh,
    stride_db,
    stride_dt,
    stride_dh,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    s_sb = tl.full((), stride_sb, dtype=tl.int64)
    s_st = tl.full((), stride_st, dtype=tl.int64)
    s_sh = tl.full((), stride_sh, dtype=tl.int64)
    s_db = tl.full((), stride_db, dtype=tl.int64)
    s_dt = tl.full((), stride_dt, dtype=tl.int64)
    s_dh = tl.full((), stride_dh, dtype=tl.int64)
    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_tl = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_local = eos - bos
        t_start = i_tl * BT
        row = i_t
        s_base = src_ptr + bos * s_st + i_h * s_sh
        d_base = dst_ptr + bos * s_dt + i_h * s_dh
    else:
        T_local = tl.full((), T, dtype=tl.int64)
        nt_i64 = tl.full((), NT, dtype=tl.int64)
        t_start = i_t * BT
        row = i_b * nt_i64 + i_t
        s_base = src_ptr + i_b * s_sb + i_h * s_sh
        d_base = dst_ptr + i_b * s_db + i_h * s_dh

    offs_t = t_start + tl.arange(0, BT).to(tl.int64)
    mask_t = offs_t < T_local
    for i_k in range(tl.cdiv(K, BK)):
        offs_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
        mask_k = offs_k < K
        td = mask_t[:, None] & mask_k[None, :]
        x = tl.load(s_base + offs_t[:, None] * s_st + offs_k[None, :], mask=td, other=0.0).to(tl.float32)
        x = tl.where(mask_t[:, None], x, 0.0)
        total = tl.sum(x, axis=0)
        suffix = total[None, :] - tl.cumsum(x, axis=0) + x
        carry = tl.load(carry_ptr + (row * H + i_h) * K + offs_k, mask=mask_k, other=0.0)
        tl.store(
            d_base + offs_t[:, None] * s_dt + offs_k[None, :],
            (suffix + carry[None, :]).to(dst_ptr.dtype.element_ty),
            mask=td,
        )


def _chunk_block_sums(x, BT, cu_seqlens, chunk_indices, NT):
    """Per-chunk fp32 sums of x over time: (NTG, H, K)."""
    B, T, H, K = x.shape
    NTG = B * NT if cu_seqlens is None else len(chunk_indices)
    out = torch.empty(NTG, H, K, device=x.device, dtype=torch.float32)
    BK = min(64, triton.next_power_of_2(K))
    _chunk_block_sum_kernel[(NT, B * H)](
        x,
        out,
        cu_seqlens,
        chunk_indices,
        T,
        NT if cu_seqlens is None else 0,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        H=H,
        K=K,
        BT=BT,
        BK=BK,
    )
    return out


def _cumk_chunk_prefix(k, BT, cu_seqlens, chunk_indices, initial_state_K, need_final):
    """Exclusive per-chunk prefix of the running key sum (fp32, includes initial_state_K)."""
    B, T, H, K = k.shape
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    sums = _chunk_block_sums(k, BT, cu_seqlens, chunk_indices, NT)
    if cu_seqlens is None:
        sv = sums.view(B, NT, H, K)
        prefix = sv.cumsum(1) - sv
        if initial_state_K is not None:
            prefix = prefix + initial_state_K.float()[:, None]
        final = None
        if need_final:
            final = sv.sum(1)
            if initial_state_K is not None:
                final = final + initial_state_K.float()
        return prefix.reshape(B * NT, H, K), final
    cs = sums.cumsum(0)
    ex = cs - sums
    co = prepare_chunk_offsets(cu_seqlens, BT).long()
    i_n = chunk_indices[:, 0].long()
    prefix = ex - ex.index_select(0, co[i_n])
    if initial_state_K is not None:
        prefix = prefix + initial_state_K.float()[i_n]
    final = None
    if need_final:
        last = co[1:] - 1
        final = cs.index_select(0, last) - ex.index_select(0, co[:-1])
        if initial_state_K is not None:
            final = final + initial_state_K.float()
    return prefix.contiguous(), final


def _rev_cumsum_time(x, BT, cu_seqlens, chunk_indices, out_dtype, d_final_state=None):
    """Segment-aware suffix sum along time plus optional final-state gradient."""
    B, T, H, K = x.shape
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    totals = _chunk_block_sums(x, BT, cu_seqlens, chunk_indices, NT)
    if cu_seqlens is None:
        tv = totals.view(B, NT, H, K)
        inc = tv.cumsum(1)
        total = inc[:, -1]
        carry = total[:, None] - inc
        if d_final_state is not None:
            carry = carry + d_final_state.float()[:, None]
            total = total + d_final_state.float()
        carry = carry.reshape(B * NT, H, K)
    else:
        cs = totals.cumsum(0)
        co = prepare_chunk_offsets(cu_seqlens, BT).long()
        i_n = chunk_indices[:, 0].long()
        seg_last = co[1:] - 1
        seg_first = co[:-1]
        total = cs.index_select(0, seg_last) - cs.index_select(0, seg_first) + totals.index_select(0, seg_first)
        carry = cs.index_select(0, seg_last[i_n]) - cs
        if d_final_state is not None:
            carry = carry + d_final_state.float()[i_n]
            total = total + d_final_state.float()
    out = torch.empty(B, T, H, K, device=x.device, dtype=out_dtype)
    BK = min(64, triton.next_power_of_2(K))
    _suffix_apply_kernel[(NT, B * H)](
        x,
        carry.contiguous(),
        out,
        cu_seqlens,
        chunk_indices,
        T,
        NT if cu_seqlens is None else 0,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        H=H,
        K=K,
        BT=BT,
        BK=BK,
    )
    return out, total


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'HAS_POS_OFFSET_TENSOR': lambda args: args['pos_offset_ptr'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3]
    ],
    key=['K', 'BT', 'SUBTRACT_MEAN', 'IS_VARLEN', 'HAS_POS_OFFSET_TENSOR'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'NT', 'position_offset'])
def _ccq_clean_q_fwd_kernel(
    q_ptr,
    k_ptr,
    z_ptr,
    lam_ptr,
    out_ptr,
    prefix_ptr,
    pos_offset_ptr,
    cu_seqlens,
    chunk_indices,
    T,
    NT,
    position_offset,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_zb,
    stride_zt,
    stride_zh,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_ob,
    stride_ot,
    stride_oh,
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
    s_qb, s_qt, s_qh = tl.full((), stride_qb, tl.int64), tl.full((), stride_qt, tl.int64), tl.full((), stride_qh, tl.int64)
    s_kb, s_kt, s_kh = tl.full((), stride_kb, tl.int64), tl.full((), stride_kt, tl.int64), tl.full((), stride_kh, tl.int64)
    s_zb, s_zt, s_zh = tl.full((), stride_zb, tl.int64), tl.full((), stride_zt, tl.int64), tl.full((), stride_zh, tl.int64)
    s_lb, s_lt, s_lh = tl.full((), stride_lb, tl.int64), tl.full((), stride_lt, tl.int64), tl.full((), stride_lh, tl.int64)
    s_ob, s_ot, s_oh = tl.full((), stride_ob, tl.int64), tl.full((), stride_ot, tl.int64), tl.full((), stride_oh, tl.int64)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_tl = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_local = eos - bos
        t_start = i_tl * BT
        prefix_row = i_t
        q_base = q_ptr + bos * s_qt + i_h * s_qh
        k_base = k_ptr + bos * s_kt + i_h * s_kh
        z_base = z_ptr + bos * s_zt + i_h * s_zh
        o_base = out_ptr + bos * s_ot + i_h * s_oh
        lam_base = lam_ptr + bos * s_lt + i_h * s_lh
    else:
        i_n = i_b
        T_local = tl.full((), T, dtype=tl.int64)
        nt_i64 = tl.full((), NT, dtype=tl.int64)
        t_start = i_t * BT
        prefix_row = i_b * nt_i64 + i_t
        q_base = q_ptr + i_b * s_qb + i_h * s_qh
        k_base = k_ptr + i_b * s_kb + i_h * s_kh
        z_base = z_ptr + i_b * s_zb + i_h * s_zh
        o_base = out_ptr + i_b * s_ob + i_h * s_oh
        lam_base = lam_ptr + i_b * s_lb + i_h * s_lh

    if HAS_POS_OFFSET_TENSOR:
        pos_off = tl.load(pos_offset_ptr + i_n).to(tl.int64)
    else:
        pos_off = tl.full((), position_offset, dtype=tl.int64)

    offs_t = t_start + tl.arange(0, BT).to(tl.int64)
    mask_t = offs_t < T_local
    lam_chunk = tl.load(lam_base + offs_t * s_lt, mask=mask_t, other=0.0).to(tl.float32)

    # position is segment-relative so the mean correction is exact per document
    pos = (offs_t + 1 + pos_off).to(tl.float32)
    pos = tl.where(pos < 1.0, 1.0, pos)
    inv_pos = 1.0 / pos

    inner = tl.zeros((BT,), dtype=tl.float32)
    if SUBTRACT_MEAN:
        for i_k in range(tl.cdiv(K, BK)):
            offs_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
            mask_k = offs_k < K
            td_mask = mask_t[:, None] & mask_k[None, :]
            q_chunk = tl.load(q_base + offs_t[:, None] * s_qt + offs_k[None, :], mask=td_mask, other=0.0).to(tl.float32)
            k_chunk = tl.load(k_base + offs_t[:, None] * s_kt + offs_k[None, :], mask=td_mask, other=0.0).to(tl.float32)
            state_k = tl.load(prefix_ptr + (prefix_row * H + i_h) * K + offs_k, mask=mask_k, other=0.0)
            cum_k = state_k[None, :] + tl.cumsum(k_chunk, axis=0)
            inner += tl.sum(cum_k * q_chunk, axis=1)

    for i_k in range(tl.cdiv(K, BK)):
        offs_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
        mask_k = offs_k < K
        td_mask = mask_t[:, None] & mask_k[None, :]
        q_chunk = tl.load(q_base + offs_t[:, None] * s_qt + offs_k[None, :], mask=td_mask, other=0.0).to(tl.float32)
        z_chunk = tl.load(z_base + offs_t[:, None] * s_zt + offs_k[None, :], mask=td_mask, other=0.0).to(tl.float32)
        correction = z_chunk * inv_pos[:, None]
        if SUBTRACT_MEAN:
            k_chunk = tl.load(k_base + offs_t[:, None] * s_kt + offs_k[None, :], mask=td_mask, other=0.0).to(tl.float32)
            state_k = tl.load(prefix_ptr + (prefix_row * H + i_h) * K + offs_k, mask=mask_k, other=0.0)
            cum_k = state_k[None, :] + tl.cumsum(k_chunk, axis=0)
            correction -= (inner * inv_pos * inv_pos)[:, None] * cum_k
        q_clean = q_chunk - lam_chunk[:, None] * correction
        tl.store(o_base + offs_t[:, None] * s_ot + offs_k[None, :], q_clean.to(out_ptr.dtype.element_ty), mask=td_mask)


def _reshape_lambda_3d(lam, q):
    """Coerce lambda to shape (B, T, H), broadcasting as needed."""
    B, T, H = q.shape[:3]
    if not isinstance(lam, torch.Tensor):
        return torch.full((B, T, H), float(lam), device=q.device, dtype=q.dtype)
    if lam.ndim == 0:
        return lam.expand(B, T, H).contiguous().to(q.dtype)
    if lam.ndim == 1 and lam.shape[0] == H:
        return lam.view(1, 1, H).expand(B, T, H).contiguous().to(q.dtype)
    if lam.ndim == 4 and lam.shape[-1] == 1:
        return lam.squeeze(-1).contiguous().to(q.dtype)
    return lam.to(q.dtype).contiguous()


def _ccq_clean_q_triton_fwd(
    q,
    k,
    z,
    lambda_h,
    position_offset,
    initial_state_K,
    output_final_state,
    subtract_mean,
    cu_seqlens=None,
):
    B, T, H, K = q.shape
    BK = min(64, triton.next_power_of_2(K))
    BT = 64

    q_c = q.contiguous()
    k_c = k.contiguous()
    z_c = z.contiguous()
    lam_3d = _reshape_lambda_3d(lambda_h, q)
    out = torch.empty_like(q_c)
    pos_scalar, pos_tensor = _split_position_offset(position_offset, q.device)

    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    need_final = bool(output_final_state and subtract_mean)
    if subtract_mean or need_final:
        prefix, final_state_K = _cumk_chunk_prefix(
            k_c, BT, cu_seqlens, chunk_indices, initial_state_K, need_final,
        )
    else:
        prefix, final_state_K = torch.empty(0, device=q.device, dtype=torch.float32), None

    _ccq_clean_q_fwd_kernel[(NT, B * H)](
        q_c,
        k_c,
        z_c,
        lam_3d,
        out,
        prefix,
        pos_tensor,
        cu_seqlens,
        chunk_indices,
        T,
        NT if cu_seqlens is None else 0,
        pos_scalar,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        z_c.stride(0),
        z_c.stride(1),
        z_c.stride(2),
        lam_3d.stride(0),
        lam_3d.stride(1),
        lam_3d.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        H=H,
        K=K,
        BT=BT,
        BK=BK,
        SUBTRACT_MEAN=bool(subtract_mean),
    )
    return out, final_state_K


@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'HAS_POS_OFFSET_TENSOR': lambda args: args['pos_offset_ptr'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in ([3, 2] if check_shared_mem('ampere') else [2, 1])
    ],
    key=['K', 'BT', 'SUBTRACT_MEAN', 'IS_VARLEN', 'HAS_POS_OFFSET_TENSOR'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T', 'NT', 'position_offset'])
def _ccq_clean_q_bwd_fwd_pass_kernel(
    q_ptr,
    k_ptr,
    z_ptr,
    lam_ptr,
    dq_clean_ptr,
    prefix_ptr,
    pos_offset_ptr,
    dq_ptr,
    dz_ptr,
    dlam_ptr,
    dcum_k_ptr,
    cu_seqlens,
    chunk_indices,
    T,
    NT,
    position_offset,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_zb,
    stride_zt,
    stride_zh,
    stride_lb,
    stride_lt,
    stride_lh,
    stride_dcb,
    stride_dct,
    stride_dch,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    SUBTRACT_MEAN: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_POS_OFFSET_TENSOR: tl.constexpr,
):
    BK_TILE: tl.constexpr = 64
    i_t = tl.program_id(0).to(tl.int64)
    i_bh = tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    s_qb, s_qt, s_qh = tl.full((), stride_qb, tl.int64), tl.full((), stride_qt, tl.int64), tl.full((), stride_qh, tl.int64)
    s_kb, s_kt, s_kh = tl.full((), stride_kb, tl.int64), tl.full((), stride_kt, tl.int64), tl.full((), stride_kh, tl.int64)
    s_zb, s_zt, s_zh = tl.full((), stride_zb, tl.int64), tl.full((), stride_zt, tl.int64), tl.full((), stride_zh, tl.int64)
    s_lb, s_lt, s_lh = tl.full((), stride_lb, tl.int64), tl.full((), stride_lt, tl.int64), tl.full((), stride_lh, tl.int64)
    s_dcb = tl.full((), stride_dcb, tl.int64)
    s_dct = tl.full((), stride_dct, tl.int64)
    s_dch = tl.full((), stride_dch, tl.int64)

    if IS_VARLEN:
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_tl = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T_local = eos - bos
        t_start = i_tl * BT
        prefix_row = i_t
        q_base = q_ptr + bos * s_qt + i_h * s_qh
        k_base = k_ptr + bos * s_kt + i_h * s_kh
        z_base = z_ptr + bos * s_zt + i_h * s_zh
        dqc_base = dq_clean_ptr + bos * s_qt + i_h * s_qh
        dq_base = dq_ptr + bos * s_qt + i_h * s_qh
        dz_base = dz_ptr + bos * s_qt + i_h * s_qh
        lam_base = lam_ptr + bos * s_lt + i_h * s_lh
        dlam_base = dlam_ptr + bos * s_lt + i_h * s_lh
        dcum_base = dcum_k_ptr + bos * s_dct + i_h * s_dch
    else:
        i_n = i_b
        T_local = tl.full((), T, dtype=tl.int64)
        nt_i64 = tl.full((), NT, dtype=tl.int64)
        t_start = i_t * BT
        prefix_row = i_b * nt_i64 + i_t
        q_base = q_ptr + i_b * s_qb + i_h * s_qh
        k_base = k_ptr + i_b * s_kb + i_h * s_kh
        z_base = z_ptr + i_b * s_zb + i_h * s_zh
        dqc_base = dq_clean_ptr + i_b * s_qb + i_h * s_qh
        dq_base = dq_ptr + i_b * s_qb + i_h * s_qh
        dz_base = dz_ptr + i_b * s_qb + i_h * s_qh
        lam_base = lam_ptr + i_b * s_lb + i_h * s_lh
        dlam_base = dlam_ptr + i_b * s_lb + i_h * s_lh
        dcum_base = dcum_k_ptr + i_b * s_dcb + i_h * s_dch

    if HAS_POS_OFFSET_TENSOR:
        pos_off = tl.load(pos_offset_ptr + i_n).to(tl.int64)
    else:
        pos_off = tl.full((), position_offset, dtype=tl.int64)

    offs_t = t_start + tl.arange(0, BT).to(tl.int64)
    mask_t = offs_t < T_local

    pos = (offs_t + 1 + pos_off).to(tl.float32)
    pos = tl.where(pos < 1.0, 1.0, pos)
    inv_pos = 1.0 / pos
    inv_pos_sq = inv_pos * inv_pos

    lam_chunk = tl.load(lam_base + offs_t * s_lt, mask=mask_t, other=0.0).to(tl.float32)
    pk_base = prefix_ptr + (prefix_row * H + i_h) * K

    # pass 1: accumulate K-wide per-token scalars
    s_t = tl.zeros((BT,), dtype=tl.float32)
    d_s_t = tl.zeros((BT,), dtype=tl.float32)
    dqc_z_t = tl.zeros((BT,), dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK_TILE)):
        ok = i_k * BK_TILE + tl.arange(0, BK_TILE).to(tl.int64)
        mk = ok < K
        td = mask_t[:, None] & mk[None, :]
        q_tile = tl.load(q_base + offs_t[:, None] * s_qt + ok[None, :], mask=td, other=0.0).to(tl.float32)
        dqc_tile = tl.load(dqc_base + offs_t[:, None] * s_qt + ok[None, :], mask=td, other=0.0).to(tl.float32)
        z_tile = tl.load(z_base + offs_t[:, None] * s_zt + ok[None, :], mask=td, other=0.0).to(tl.float32)
        dqc_z_t += tl.sum(dqc_tile * z_tile, axis=1)
        if SUBTRACT_MEAN:
            ck_state = tl.load(pk_base + ok, mask=mk, other=0.0)
            k_tile = tl.load(k_base + offs_t[:, None] * s_kt + ok[None, :], mask=td, other=0.0).to(tl.float32)
            ck = ck_state[None, :] + tl.cumsum(k_tile, axis=0)
            s_t += tl.sum(ck * q_tile, axis=1)
            d_s_t += tl.sum(ck * dqc_tile, axis=1)

    if SUBTRACT_MEAN:
        dlam_chunk = -dqc_z_t * inv_pos + s_t * d_s_t * inv_pos_sq
    else:
        dlam_chunk = -dqc_z_t * inv_pos
    tl.store(dlam_base + offs_t * s_lt, dlam_chunk.to(dlam_ptr.dtype.element_ty), mask=mask_t)

    f_t = lam_chunk * inv_pos_sq
    lam_invpos = lam_chunk * inv_pos

    # pass 2: emit dq, dz, and dcum_k per K tile
    for i_k in range(tl.cdiv(K, BK_TILE)):
        ok = i_k * BK_TILE + tl.arange(0, BK_TILE).to(tl.int64)
        mk = ok < K
        td = mask_t[:, None] & mk[None, :]
        dqc_tile = tl.load(dqc_base + offs_t[:, None] * s_qt + ok[None, :], mask=td, other=0.0).to(tl.float32)
        if SUBTRACT_MEAN:
            ck_state = tl.load(pk_base + ok, mask=mk, other=0.0)
            q_tile = tl.load(q_base + offs_t[:, None] * s_qt + ok[None, :], mask=td, other=0.0).to(tl.float32)
            k_tile = tl.load(k_base + offs_t[:, None] * s_kt + ok[None, :], mask=td, other=0.0).to(tl.float32)
            ck = ck_state[None, :] + tl.cumsum(k_tile, axis=0)
            dq_tile = dqc_tile + (f_t * d_s_t)[:, None] * ck
            dcum_tile = (f_t * s_t)[:, None] * dqc_tile + (f_t * d_s_t)[:, None] * q_tile
            tl.store(
                dcum_base + offs_t[:, None] * s_dct + ok[None, :],
                dcum_tile.to(dcum_k_ptr.dtype.element_ty),
                mask=td,
            )
        else:
            dq_tile = dqc_tile
        dz_tile = -lam_invpos[:, None] * dqc_tile
        tl.store(dq_base + offs_t[:, None] * s_qt + ok[None, :], dq_tile.to(dq_ptr.dtype.element_ty), mask=td)
        tl.store(dz_base + offs_t[:, None] * s_qt + ok[None, :], dz_tile.to(dz_ptr.dtype.element_ty), mask=td)


def _ccq_clean_q_bwd_triton(
    q,
    k,
    z,
    lambda_h,
    dq_clean,
    position_offset,
    initial_state_K,
    subtract_mean,
    cu_seqlens=None,
    d_final_state_K=None,
):
    """Chunk-parallel Triton backward. Returns (dq, dk, dz, dlam_3d, d_init_K)."""
    B, T, H, K = q.shape
    BT = 64

    q_c = q.contiguous()
    k_c = k.contiguous()
    z_c = z.contiguous()
    dqc_c = dq_clean.contiguous()
    lam_3d = _reshape_lambda_3d(lambda_h, q)
    pos_scalar, pos_tensor = _split_position_offset(position_offset, q.device)

    dq = torch.empty_like(q_c)
    dz = torch.empty_like(z_c)
    dlam = torch.empty_like(lam_3d)
    dcum_k = (
        torch.empty(B, T, H, K, device=q.device, dtype=torch.float32)
        if subtract_mean
        else torch.empty(0, device=q.device)
    )

    chunk_indices = prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    if subtract_mean:
        prefix, _ = _cumk_chunk_prefix(k_c, BT, cu_seqlens, chunk_indices, initial_state_K, False)
    else:
        prefix = torch.empty(0, device=q.device, dtype=torch.float32)

    _ccq_clean_q_bwd_fwd_pass_kernel[(NT, B * H)](
        q_c,
        k_c,
        z_c,
        lam_3d,
        dqc_c,
        prefix,
        pos_tensor,
        dq,
        dz,
        dlam,
        dcum_k,
        cu_seqlens,
        chunk_indices,
        T,
        NT if cu_seqlens is None else 0,
        pos_scalar,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        z_c.stride(0),
        z_c.stride(1),
        z_c.stride(2),
        lam_3d.stride(0),
        lam_3d.stride(1),
        lam_3d.stride(2),
        dcum_k.stride(0) if subtract_mean else 0,
        dcum_k.stride(1) if subtract_mean else 0,
        dcum_k.stride(2) if subtract_mean else 0,
        H=H,
        K=K,
        BT=BT,
        SUBTRACT_MEAN=bool(subtract_mean),
    )

    d_init_K = None
    if subtract_mean:
        dk, total = _rev_cumsum_time(
            dcum_k, BT, cu_seqlens, chunk_indices, k_c.dtype, d_final_state=d_final_state_K,
        )
        if initial_state_K is not None and initial_state_K.requires_grad:
            d_init_K = total.to(initial_state_K.dtype)
    else:
        dk = torch.zeros_like(k_c)

    return dq, dk, dz, dlam, d_init_K


class _CCQCleanQ(torch.autograd.Function):
    """Forward and backward of CCQ query cleaning in Triton."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q,
        k,
        z,
        lambda_h,
        position_offset,
        initial_state_K,
        output_final_state,
        subtract_mean,
        cu_seqlens,
    ):
        q_clean, final_state_K = _ccq_clean_q_triton_fwd(
            q,
            k,
            z,
            lambda_h,
            position_offset,
            initial_state_K,
            output_final_state,
            subtract_mean,
            cu_seqlens=cu_seqlens,
        )
        pos_scalar, pos_tensor = _split_position_offset(position_offset, q.device)
        lam_tensor = lambda_h if isinstance(lambda_h, torch.Tensor) else None
        ctx.save_for_backward(q, k, z, lam_tensor, initial_state_K, cu_seqlens, pos_tensor)
        ctx.lambda_scalar = None if lam_tensor is not None else float(lambda_h)
        ctx.pos_scalar = pos_scalar
        ctx.subtract_mean = bool(subtract_mean)
        return q_clean, final_state_K

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, dq_clean, d_final_state_K):
        q, k, z, lam_t, init_K, cu_seqlens, pos_tensor = ctx.saved_tensors
        lam_for_bwd = lam_t if lam_t is not None else ctx.lambda_scalar
        pos_for_bwd = pos_tensor if pos_tensor is not None else ctx.pos_scalar

        dq, dk, dz, dlam_3d, d_init_K = _ccq_clean_q_bwd_triton(
            q,
            k,
            z,
            lam_for_bwd,
            dq_clean,
            pos_for_bwd,
            init_K,
            ctx.subtract_mean,
            cu_seqlens=cu_seqlens,
            d_final_state_K=d_final_state_K,
        )

        dq = dq if q.requires_grad else None
        dk = dk if k.requires_grad else None
        dz = dz if z.requires_grad else None
        if lam_t is not None and lam_t.requires_grad:
            if lam_t.ndim == 0:
                dl = dlam_3d.sum()
            elif lam_t.ndim == 1:
                dl = dlam_3d.sum(dim=(0, 1))
            elif lam_t.ndim == 4 and lam_t.shape[-1] == 1:
                dl = dlam_3d.unsqueeze(-1)
            else:
                dl = dlam_3d
            dl = dl.to(lam_t.dtype)
        else:
            dl = None
        return dq, dk, dz, dl, None, d_init_K, None, None, None


def _ccq_compute_z_and_sum_kk(
    q,
    k,
    output_final_state,
    cu_seqlens,
    initial_state=None,
    use_chunk=True,
    chunk_size=64,
):
    """Compute z = (sum_{j<=t} k_j k_j^T) q_t and final Sum_KK = sum_j k_j k_j^T."""
    if use_chunk and q.shape[1] > chunk_size:
        return chunk_simple_gla(
            q=q,
            k=k,
            v=k,
            g=None,
            scale=1.0,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
        )
    return fused_recurrent_gla(
        q=q,
        k=k,
        v=k,
        scale=1.0,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
