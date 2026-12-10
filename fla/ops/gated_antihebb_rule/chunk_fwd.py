# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Chunked forward pass of the gated anti-Hebbian rule.

The forward pass is two GLA passes sharing one gated key, plus the low-rank query
modulation in between: the anti-Hebbian state ``H`` is read with the raw query to
produce the residual, the residual is pushed through the GELU bottleneck to build
``\tilde{q}``, and ``\tilde{q}`` then reads the Hebbian state ``S``.
"""

import torch

from fla.ops.common.chunk_h import chunk_fwd_h
from fla.ops.gated_antihebb_rule.chunk_modulation import gahn_modulation_fwd
from fla.ops.gated_antihebb_rule.gate import gahn_prep_fwd
from fla.ops.gla.chunk import chunk_gla_fwd_intra_gk, chunk_gla_fwd_o_gk
from fla.ops.kda.gate import kda_gate_chunk_cumsum
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2


def chunk_gahn_fwd(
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
    scale: float = 1.0,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = True,
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
):
    B, T, H, K = q.shape
    HV = v.shape[2]
    if initial_state is None:
        h0, s0 = None, None
    else:
        h0, s0 = initial_state

    if use_gate_in_kernel:
        g_cumsum = kda_gate_chunk_cumsum(
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            lower_bound=lower_bound,
        )
    else:
        g_cumsum = chunk_local_cumsum(
            g=g,
            chunk_size=chunk_size,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

    q_hat, k_tilde, v_tilde = gahn_prep_fwd(
        q=q,
        k=k,
        v=v,
        bk=bk,
        bv=bv,
        scale=scale,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        chunk_size=chunk_size,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    # Loop A: the anti-Hebbian state is stored value-first so that its GLA readout is `H_t q_hat_t`
    h_H, ht_H = chunk_fwd_h(
        k=k_tilde,
        v=k_tilde,
        g=None,
        gk=g_cumsum,
        gv=None,
        h0=h0,
        output_final_state=output_final_state,
        state_v_first=True,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        states_in_fp32=False,
    )
    A_H = chunk_gla_fwd_intra_gk(
        q=q_hat,
        k=k_tilde,
        g=g_cumsum,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    o_A = chunk_gla_fwd_o_gk(
        q=q_hat,
        v=k_tilde,
        g=g_cumsum,
        A=A_H,
        h=h_H,
        scale=1.0,
        state_v_first=True,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    q_tilde, d = gahn_modulation_fwd(
        q_hat=q_hat,
        o_A=o_A,
        lamb=lamb,
        alpha=alpha,
        u_=u_,
        v_=v_,
        chunk_size=chunk_size,
    )

    # Loop B: the Hebbian state
    h_S, ht_S = chunk_fwd_h(
        k=k_tilde,
        v=v_tilde,
        g=None,
        gk=g_cumsum,
        gv=None,
        h0=s0,
        output_final_state=output_final_state,
        state_v_first=False,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        states_in_fp32=False,
    )
    A_S = chunk_gla_fwd_intra_gk(
        q=q_tilde,
        k=k_tilde,
        g=g_cumsum,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    o = chunk_gla_fwd_o_gk(
        q=q_tilde,
        v=v_tilde,
        g=g_cumsum,
        A=A_S,
        h=h_S,
        scale=1.0,
        state_v_first=False,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    if disable_recompute is False:
        # the chunk states and the intra-chunk attention matrices are recomputed in the
        # backward pass, except the per-chunk states returned to the caller
        A_H, A_S = None, None
        if not return_intermediate_states:
            h_H, h_S = None, None
        if use_gate_in_kernel:
            g_cumsum = None
    return o, g_cumsum, A_H, A_S, q_hat, d, q_tilde, k_tilde, v_tilde, h_H, h_S, ht_H, ht_S
