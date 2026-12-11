# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Chunked forward pass of the gated anti-Hebbian delta rule.

Both states are written and read with the same gated key ``\tilde{k}``. The
anti-Hebbian state ``H`` is a plain GLA state: it is read with the raw query to
build the residual of the low-rank query modulation. The Hebbian state ``S`` is
augmented by the delta rule,

.. math::
    S_t = S_{t-1} \operatorname{Diag}(\gamma_t)(I - \tilde{k}_t \tilde{k}_t^T)
        + \tilde{v}_t \tilde{k}_t^T,

so its decorrelated writes are the KDA ones taken with a unit write weight: with
``beta = 1`` the KDA recurrence is exactly the delta rule above for key
``\tilde{k}``.
"""

import torch

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_h import chunk_fwd_h
from fla.ops.gated_antihebb_delta_rule.chunk_modulation import gahd_modulation_fwd
from fla.ops.gated_antihebb_delta_rule.gate import gahd_prep_fwd
from fla.ops.gla.chunk import chunk_gla_fwd_intra_gk, chunk_gla_fwd_o_gk
from fla.ops.kda.chunk_intra import chunk_kda_fwd_intra
from fla.ops.kda.gate import kda_gate_chunk_cumsum
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2


def chunk_gahd_fwd(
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

    q_hat, k_tilde, v_tilde = gahd_prep_fwd(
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

    # loop A: the anti-Hebbian state is stored value-first so that its GLA readout is `H_t q_hat_t`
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

    q_tilde, d = gahd_modulation_fwd(
        q_hat=q_hat,
        o_A=o_A,
        lamb=lamb,
        alpha=alpha,
        u_=u_,
        v_=v_,
    )

    # loop B: the delta-rule state writes `k_tilde` with a unit weight, so the KDA
    # intra-chunk factors apply unchanged
    beta = torch.ones(B, T, HV, dtype=k.dtype, device=k.device)
    w, u, qg, kg, A_S, Akk = chunk_kda_fwd_intra(
        q=q_tilde,
        k=k_tilde,
        v=v_tilde,
        gk=g_cumsum,
        beta=beta,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        disable_recompute=disable_recompute,
    )
    h_S, v_new, ht_S = chunk_gated_delta_rule_fwd_h(
        k=kg,
        w=w,
        u=u,
        gk=g_cumsum,
        initial_state=s0,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        state_v_first=False,
    )
    o = chunk_gla_fwd_o_gk(
        q=q_tilde,
        v=v_new,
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
        # the chunk states, the GLA score matrix and the WY factors are recomputed in the
        # backward pass, except the per-chunk states returned to the caller
        A_H = None
        if not return_intermediate_states:
            h_H, h_S = None, None
        # `A_S` and `Akk` are kept: they are the delta-rule score matrix and its solved WY
        # matrix, which the KDA implementation keeps for its own backward pass, and
        # rebuilding them would redo the triangular solve. `w`/`u`/`kg` are cheap to
        # rebuild from `Akk` instead.
        w, u, qg, kg = None, None, None, None
        if use_gate_in_kernel:
            g_cumsum = None
    return (o, g_cumsum, A_H, A_S, Akk, q_hat, d, q_tilde, v_new, k_tilde,
            v_tilde, w, u, qg, kg, h_H, h_S, ht_H, ht_S)
