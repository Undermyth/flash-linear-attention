# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import torch

from fla.modules.norm.l2norm import l2norm
from fla.ops.ccq.clean import _ccq_compute_z_and_sum_kk, _CCQCleanQ
from fla.ops.ccq.fused_read import fused_ccq_clean_read
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

if TYPE_CHECKING:
    from fla.ops.cp import FLACPContext


def _resolve_state_v_first(state_v_first: bool, kwargs: dict) -> bool:
    if 'transpose_state_layout' in kwargs:
        if state_v_first:
            raise ValueError("Cannot pass both `state_v_first` and the deprecated `transpose_state_layout`.")
        warnings.warn(
            "`transpose_state_layout` is deprecated and renamed to `state_v_first`.",
            DeprecationWarning,
            stacklevel=3,
        )
        return kwargs.pop('transpose_state_layout')
    return state_v_first


def chunk_ccq_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lambda_h: torch.Tensor | float,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    initial_cov_state: torch.Tensor | None = None,
    initial_mean_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
    state_v_first: bool = False,
    position_offset: int | torch.Tensor = 0,
    subtract_mean: bool = True,
    enable_ccq: bool = True,
    **kwargs,
):
    """Chunkwise CCQ-GDN attention returning `(o, final_state, final_cov_state, final_mean_state)`."""
    state_v_first = _resolve_state_v_first(state_v_first, kwargs)
    if not enable_ccq:
        o, final_state = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
            cp_context=cp_context,
            state_v_first=state_v_first,
            **kwargs,
        )
        return o, final_state, None, None

    if use_qk_l2norm_in_kernel:
        q = l2norm(q, eps=1e-6)
        k = l2norm(k, eps=1e-6)

    z, final_cov_state = _ccq_compute_z_and_sum_kk(
        q=q,
        k=k,
        initial_state=initial_cov_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )
    if not output_final_state:
        final_cov_state = None

    q_clean, final_mean_state = _CCQCleanQ.apply(
        q,
        k,
        z,
        lambda_h,
        position_offset,
        initial_mean_state if subtract_mean else None,
        bool(output_final_state),
        bool(subtract_mean),
        cu_seqlens,
    )

    o, final_state = chunk_gated_delta_rule(
        q=q_clean,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=cu_seqlens,
        cp_context=cp_context,
        state_v_first=state_v_first,
        **kwargs,
    )
    return o, final_state, final_cov_state, final_mean_state


def fused_chunk_ccq_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lambda_h: torch.Tensor | float,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    initial_cov_state: torch.Tensor | None = None,
    initial_mean_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cp_context: FLACPContext | None = None,
    state_v_first: bool = False,
    position_offset: int | torch.Tensor = 0,
    subtract_mean: bool = True,
    enable_ccq: bool = True,
    **kwargs,
):
    """Chunkwise CCQ-GDN using the fused covariance read and cleaning kernels."""
    state_v_first = _resolve_state_v_first(state_v_first, kwargs)
    if not enable_ccq:
        o, final_state = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
            cp_context=cp_context,
            state_v_first=state_v_first,
            **kwargs,
        )
        return o, final_state, None, None

    if use_qk_l2norm_in_kernel:
        q = l2norm(q, eps=1e-6)
        k = l2norm(k, eps=1e-6)

    q_clean, final_cov_state, final_mean_state = fused_ccq_clean_read(
        q,
        k,
        lambda_h,
        position_offset=position_offset,
        initial_cov_state=initial_cov_state,
        initial_mean_state=initial_mean_state if subtract_mean else None,
        output_final_state=output_final_state,
        subtract_mean=subtract_mean,
        cu_seqlens=cu_seqlens,
    )
    o, final_state = chunk_gated_delta_rule(
        q=q_clean,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=cu_seqlens,
        cp_context=cp_context,
        state_v_first=state_v_first,
        **kwargs,
    )
    return o, final_state, final_cov_state, final_mean_state


def fused_recurrent_ccq_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lambda_h: torch.Tensor | float,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    initial_cov_state: torch.Tensor | None = None,
    initial_mean_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    state_v_first: bool = False,
    position_offset: int | torch.Tensor = 0,
    subtract_mean: bool = True,
    enable_ccq: bool = True,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Recurrent CCQ-GDN for short sequences and autoregressive decoding."""
    state_v_first = _resolve_state_v_first(state_v_first, kwargs)
    if not enable_ccq:
        o, final_state = fused_recurrent_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            gk=gk,
            gv=gv,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
            state_v_first=state_v_first,
        )
        return o, final_state, None, None

    if use_qk_l2norm_in_kernel:
        q = l2norm(q, eps=1e-6)
        k = l2norm(k, eps=1e-6)

    z, final_cov_state = _ccq_compute_z_and_sum_kk(
        q=q,
        k=k,
        initial_state=initial_cov_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        use_chunk=False,
    )
    if not output_final_state:
        final_cov_state = None

    q_clean, final_mean_state = _CCQCleanQ.apply(
        q,
        k,
        z,
        lambda_h,
        position_offset,
        initial_mean_state if subtract_mean else None,
        bool(output_final_state),
        bool(subtract_mean),
        cu_seqlens,
    )
    o, final_state = fused_recurrent_gated_delta_rule(
        q=q_clean,
        k=k,
        v=v,
        g=g,
        gk=gk,
        gv=gv,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=cu_seqlens,
        state_v_first=state_v_first,
    )
    return o, final_state, final_cov_state, final_mean_state
