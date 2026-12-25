# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Chunked forward pass of the simple gated anti-Hebbian rule.

Both stages reduce to plain GLA passes with independent decays ``g_h`` / ``g_s``
and scalar input gates ``beta_h`` / ``beta_s`` folded into the value sides
(``v_h = beta_h * k_hv``, ``v_s = beta_s * v``). Query scaling is applied before
Stage 1, so both GLA calls use ``scale = 1.0``.
"""

import torch

from fla.ops.common.chunk_h import chunk_fwd_h
from fla.ops.gla.chunk import chunk_gla_fwd_intra_gk, chunk_gla_fwd_o_gk
from fla.ops.kda.gate import kda_gate_chunk_cumsum
from fla.ops.simple_gahn.chunk_modulation import simple_gahn_modulation_fwd
from fla.ops.simple_gahn.gate import simple_gahn_prep_fwd
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2


def chunk_simple_gahn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_h: torch.Tensor,
    g_s: torch.Tensor,
    beta_h: torch.Tensor,
    beta_s: torch.Tensor,
    lamb: torch.Tensor,
    alpha: torch.Tensor,
    u_: torch.Tensor,
    v_: torch.Tensor,
    scale: float = 1.0,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    A_log_h: torch.Tensor | None = None,
    dt_bias_h: torch.Tensor | None = None,
    A_log_s: torch.Tensor | None = None,
    dt_bias_s: torch.Tensor | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
):
    h0, s0 = (None, None) if initial_state is None else initial_state

    if use_gate_in_kernel:
        g_h_cumsum = kda_gate_chunk_cumsum(
            g=g_h,
            A_log=A_log_h,
            dt_bias=dt_bias_h,
            scale=RCP_LN2,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
        )
        g_s_cumsum = kda_gate_chunk_cumsum(
            g=g_s,
            A_log=A_log_s,
            dt_bias=dt_bias_s,
            scale=RCP_LN2,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
        )
    else:
        g_h_cumsum = chunk_local_cumsum(
            g=g_h,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        g_s_cumsum = chunk_local_cumsum(
            g=g_s,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

    q_hat, k_hv, v_h, v_s = simple_gahn_prep_fwd(
        q=q,
        k=k,
        v=v,
        beta_h=beta_h,
        beta_s=beta_s,
        scale=scale,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        chunk_size=chunk_size,
    )

    # stage 1: anti-Hebbian state as plain GLA with v_h = beta_h * k_hv
    h_H, ht_H = chunk_fwd_h(
        k=k_hv,
        v=v_h,
        g=None,
        gk=g_h_cumsum,
        gv=None,
        h0=h0,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        states_in_fp32=False,
    )
    A_H = chunk_gla_fwd_intra_gk(
        q=q_hat,
        k=k_hv,
        g=g_h_cumsum,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    o_A = chunk_gla_fwd_o_gk(
        q=q_hat,
        v=v_h,
        g=g_h_cumsum,
        A=A_H,
        h=h_H,
        scale=1.0,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    q_tilde, d = simple_gahn_modulation_fwd(
        q_hat=q_hat,
        o_A=o_A,
        lamb=lamb,
        alpha=alpha,
        u_=u_,
        v_=v_,
    )

    # stage 2: Hebbian memory as plain GLA with v_s = beta_s * v
    h_S, ht_S = chunk_fwd_h(
        k=k_hv,
        v=v_s,
        g=None,
        gk=g_s_cumsum,
        gv=None,
        h0=s0,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        states_in_fp32=False,
    )
    A_S = chunk_gla_fwd_intra_gk(
        q=q_tilde,
        k=k_hv,
        g=g_s_cumsum,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    o = chunk_gla_fwd_o_gk(
        q=q_tilde,
        v=v_s,
        g=g_s_cumsum,
        A=A_S,
        h=h_S,
        scale=1.0,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    if disable_recompute is False:
        A_H, A_S = None, None
        if not return_intermediate_states:
            h_H, h_S = None, None
        if use_gate_in_kernel:
            g_h_cumsum, g_s_cumsum = None, None

    return (
        o, g_h_cumsum, g_s_cumsum, A_H, A_S,
        q_hat, k_hv, v_h, v_s, d, q_tilde, h_H, h_S, ht_H, ht_S,
    )
