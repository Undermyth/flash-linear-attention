# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import torch

from fla.modules.norm.l2norm import l2norm
from fla.ops.ccq.clean import _ccq_compute_z_and_sum_kk, _CCQCleanQ
from fla.ops.ccq.fused_read import fused_ccq_clean_read
from fla.ops.gla.chunk import chunk_gla
from fla.ops.gla.fused_recurrent import fused_recurrent_gla


def chunk_ccq_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lambda_h: torch.Tensor | float,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    initial_cov_state: torch.Tensor | None = None,
    initial_mean_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    position_offset: int | torch.Tensor = 0,
    subtract_mean: bool = True,
    enable_ccq: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Chunkwise CCQ-GLA attention returning `(o, final_state, final_cov_state, final_mean_state)`."""
    if not enable_ccq:
        o, final_state = chunk_gla(
            q=q,
            k=k,
            v=v,
            g=g,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
        )
        return o, final_state, None, None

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

    o, final_state = chunk_gla(
        q=q_clean,
        k=k,
        v=v,
        g=g,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return o, final_state, final_cov_state, final_mean_state


def fused_chunk_ccq_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lambda_h: torch.Tensor | float,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    initial_cov_state: torch.Tensor | None = None,
    initial_mean_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    position_offset: int | torch.Tensor = 0,
    subtract_mean: bool = True,
    enable_ccq: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Chunkwise CCQ-GLA using the fused covariance read and cleaning kernels."""
    if not enable_ccq:
        o, final_state = chunk_gla(
            q=q,
            k=k,
            v=v,
            g=g,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
        )
        return o, final_state, None, None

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
    o, final_state = chunk_gla(
        q=q_clean,
        k=k,
        v=v,
        g=g,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return o, final_state, final_cov_state, final_mean_state


def fused_recurrent_ccq_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lambda_h: torch.Tensor | float,
    gk: torch.Tensor | None = None,
    gv: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    initial_cov_state: torch.Tensor | None = None,
    initial_mean_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    reverse: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    position_offset: int | torch.Tensor = 0,
    subtract_mean: bool = True,
    enable_ccq: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Recurrent CCQ-GLA for short sequences and autoregressive decoding."""
    if not enable_ccq:
        o, final_state = fused_recurrent_gla(
            q=q,
            k=k,
            v=v,
            gk=gk,
            gv=gv,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            reverse=reverse,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
        )
        return o, final_state, None, None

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
    o, final_state = fused_recurrent_gla(
        q=q_clean,
        k=k,
        v=v,
        gk=gk,
        gv=gv,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        reverse=reverse,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    return o, final_state, final_cov_state, final_mean_state
