# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Chunked forward pass of the simple gated anti-Hebbian delta rule.

Stage 1 updates and reads the anti-Hebbian state ``H`` with a scalar input gate
``beta_h`` folded into the value side, so it is a plain GLA pass. Stage 2 updates
and reads the delta memory ``S`` with independent decay ``g_s`` and scalar input
gate ``beta_s``, matching KDA strictly with ``scale = 1.0`` (since query scaling is
applied before Stage 1).
"""

import torch

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_h import chunk_fwd_h
from fla.ops.gla.chunk import chunk_gla_fwd_intra_gk, chunk_gla_fwd_o_gk
from fla.ops.kda.chunk_intra import chunk_kda_fwd_intra
from fla.ops.kda.gate import kda_gate_chunk_cumsum
from fla.ops.simple_gahd.chunk_modulation import simple_gahd_linear_modulation_fwd, simple_gahd_modulation_fwd
from fla.ops.simple_gahd.gate import simple_gahd_prep_fwd
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2


def chunk_simple_gahd_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_h: torch.Tensor,
    g_s: torch.Tensor,
    beta_h: torch.Tensor,
    beta_s: torch.Tensor,
    lamb: torch.Tensor | None,
    alpha: torch.Tensor,
    u_: torch.Tensor | None,
    v_: torch.Tensor | None,
    scale: float = 1.0,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    A_log_h: torch.Tensor | None = None,
    dt_bias_h: torch.Tensor | None = None,
    A_log_s: torch.Tensor | None = None,
    dt_bias_s: torch.Tensor | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    use_modulation: bool = True,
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

    q_hat, k_hv, v_h = simple_gahd_prep_fwd(
        q=q,
        k=k,
        beta_h=beta_h,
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

    if use_modulation:
        q_tilde, d = simple_gahd_modulation_fwd(
            q_hat=q_hat,
            o_A=o_A,
            lamb=lamb,
            alpha=alpha,
            u_=u_,
            v_=v_,
        )
    else:
        q_tilde = simple_gahd_linear_modulation_fwd(
            q_hat=q_hat,
            o_A=o_A,
            alpha=alpha,
        )
        # reuse the saved residual slot to carry `o_A` into backward
        d = o_A

    # stage 2: delta memory as strict KDA with scale = 1.0
    w, u, qg, kg, A_S, Akk = chunk_kda_fwd_intra(
        q=q_tilde,
        k=k_hv,
        v=v,
        gk=g_s_cumsum,
        beta=beta_s,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        safe_gate=safe_gate,
        disable_recompute=disable_recompute,
    )
    h_S, v_new, ht_S = chunk_gated_delta_rule_fwd_h(
        k=kg,
        w=w,
        u=u,
        gk=g_s_cumsum,
        initial_state=s0,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
    )
    o = chunk_gla_fwd_o_gk(
        q=q_tilde,
        v=v_new,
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
        A_H = None
        w, u, qg, kg, v_new = None, None, None, None, None
        if not return_intermediate_states:
            h_H, h_S = None, None
        if use_gate_in_kernel:
            g_h_cumsum, g_s_cumsum = None, None

    return (
        o, g_h_cumsum, g_s_cumsum, A_H, A_S, Akk,
        q_hat, k_hv, v_h, d, q_tilde, v_new,
        w, u, qg, kg, h_H, h_S, ht_H, ht_S,
    )
