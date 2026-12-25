# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Chunked backward pass of the simple gated anti-Hebbian delta rule.

Stage 2 reuses the KDA backward chain with independent gate ``g_s`` and scalar
``beta_s``. Stage 1 differentiates the anti-Hebbian state with the GLA backward
kernels using ``g_h`` and ``v_h = beta_h * k_hv``. Both stages reduce back to
``q``, ``k``, and ``beta_h`` in a single fused prep backward pass without atomics.
"""

import torch

from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu, chunk_gated_delta_rule_fwd_h
from fla.ops.common.chunk_h import chunk_bwd_dh, chunk_fwd_h
from fla.ops.gla.chunk import (
    chunk_gla_bwd_dA,
    chunk_gla_bwd_dqk_intra,
    chunk_gla_bwd_dqkg,
    chunk_gla_bwd_dv,
    chunk_gla_fwd_intra_gk,
)
from fla.ops.kda.chunk_bwd import chunk_kda_bwd_dAv, chunk_kda_bwd_wy_dqkg_fused
from fla.ops.kda.chunk_intra import chunk_kda_bwd_intra
from fla.ops.kda.gate import kda_gate_bwd, kda_gate_chunk_cumsum
from fla.ops.kda.wy_fast import recompute_w_u_fwd as recompute_w_u_fwd_kda
from fla.ops.simple_gahd.chunk_modulation import simple_gahd_linear_modulation_bwd, simple_gahd_modulation_bwd
from fla.ops.simple_gahd.gate import simple_gahd_prep_bwd
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2


def chunk_simple_gahd_bwd_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cumsum: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    h: torch.Tensor | None,
    A: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Backward pass of one GLA stage, matching ``chunk_gla_bwd``."""
    if A is None:
        A = chunk_gla_fwd_intra_gk(
            q=q,
            k=k,
            g=g_cumsum,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
    # GLA backward kernels contract `do` against the chunk-state dtype
    do = do.to(q.dtype)
    if h is None:
        h, _ = chunk_fwd_h(
            k=k,
            v=v,
            g=None,
            gk=g_cumsum,
            gv=None,
            h0=initial_state,
            output_final_state=False,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            states_in_fp32=True,
        )
    dh, dh0 = chunk_bwd_dh(
        q=q,
        k=k,
        v=v,
        g=None,
        gk=g_cumsum,
        gv=None,
        do=do,
        h0=initial_state,
        dht=dht,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        states_in_fp32=True,
        state_v_first=state_v_first,
    )
    dv = chunk_gla_bwd_dv(
        k=k,
        g=g_cumsum,
        A=A,
        do=do,
        dh=dh,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    dA = chunk_gla_bwd_dA(
        v=v,
        do=do,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    dq, dk = chunk_gla_bwd_dqk_intra(
        q=q,
        k=k,
        g=g_cumsum,
        dA=dA,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    dq, dk, dg = chunk_gla_bwd_dqkg(
        q=q,
        k=k,
        v=v,
        h=h,
        g=g_cumsum,
        do=do,
        dh=dh,
        dq=dq,
        dk=dk,
        scale=scale,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    return dq, dk, dv, dg, dh0


def chunk_simple_gahd_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_h: torch.Tensor,
    g_s: torch.Tensor,
    g_h_cumsum: torch.Tensor | None,
    g_s_cumsum: torch.Tensor | None,
    beta_h: torch.Tensor,
    beta_s: torch.Tensor,
    lamb: torch.Tensor | None,
    alpha: torch.Tensor,
    u_: torch.Tensor | None,
    v_: torch.Tensor | None,
    q_hat: torch.Tensor,
    k_hv: torch.Tensor,
    v_h: torch.Tensor,
    d: torch.Tensor,
    q_tilde: torch.Tensor,
    v_new: torch.Tensor | None,
    do: torch.Tensor,
    dht: tuple[torch.Tensor | None, torch.Tensor | None] | None,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None,
    A_H: torch.Tensor | None,
    A_S: torch.Tensor,
    Akk: torch.Tensor,
    h_H: torch.Tensor | None,
    h_S: torch.Tensor | None,
    w: torch.Tensor | None,
    u: torch.Tensor | None,
    qg: torch.Tensor | None,
    kg: torch.Tensor | None,
    scale: float = 1.0,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    A_log_h: torch.Tensor | None = None,
    dt_bias_h: torch.Tensor | None = None,
    A_log_s: torch.Tensor | None = None,
    dt_bias_s: torch.Tensor | None = None,
    use_modulation: bool = True,
):
    if g_h_cumsum is None:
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
        else:
            g_h_cumsum = chunk_local_cumsum(
                g=g_h,
                chunk_size=chunk_size,
                scale=RCP_LN2,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
    if g_s_cumsum is None:
        if use_gate_in_kernel:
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
            g_s_cumsum = chunk_local_cumsum(
                g=g_s,
                chunk_size=chunk_size,
                scale=RCP_LN2,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )

    h0, s0 = (None, None) if initial_state is None else initial_state
    dht_H, dht_S = (None, None) if dht is None else dht

    if qg is None:
        w, u, qg, kg = recompute_w_u_fwd_kda(
            k=k_hv,
            v=v,
            beta=beta_s,
            A=Akk,
            gk=g_s_cumsum,
            q=q_tilde,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
    if h_S is None or v_new is None:
        h_S, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=kg,
            w=w,
            u=u,
            gk=g_s_cumsum,
            initial_state=s0,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
        )

    # stage 2: delta memory backward (KDA chain)
    dAqk, dv_new = chunk_kda_bwd_dAv(
        q=q_tilde,
        k=k_hv,
        v=v_new,
        do=do,
        A=A_S,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    dh_S, ds0, dv_new = chunk_gated_delta_rule_bwd_dhu(
        q=qg,
        k=kg,
        w=w,
        gk=g_s_cumsum,
        h0=s0,
        dht=dht_S,
        do=do,
        dv=dv_new,
        scale=1.0,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        state_v_first=state_v_first,
    )
    dq_tilde, dk_S, dv, db_s, dg_S, dAkk = chunk_kda_bwd_wy_dqkg_fused(
        q=q_tilde,
        k=k_hv,
        v=v,
        v_new=v_new,
        g=g_s_cumsum,
        beta=beta_s,
        A=Akk,
        h=h_S,
        do=do,
        dh=dh_S,
        dv=dv_new,
        scale=1.0,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    dq_tilde, dk_S, db_s, dg_S = chunk_kda_bwd_intra(
        q=q_tilde,
        k=k_hv,
        g=g_s_cumsum,
        beta=beta_s,
        dAqk=dAqk,
        dAkk=dAkk,
        dq=dq_tilde,
        dk=dk_S,
        db=db_s,
        dg=dg_S,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        safe_gate=safe_gate,
    )
    # KDA intra kernels accumulate dg_S in cumsum space
    dg_S = chunk_local_cumsum(
        dg_S,
        chunk_size=chunk_size,
        reverse=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    # query modulation backward
    if use_modulation:
        dq_hat, do_A, dlamb, dalpha, dU_, dV_ = simple_gahd_modulation_bwd(
            q_hat=q_hat,
            d=d,
            lamb=lamb,
            alpha=alpha,
            u_=u_,
            v_=v_,
            dq_tilde=dq_tilde,
        )
    else:
        do_A, dalpha = simple_gahd_linear_modulation_bwd(
            o_A=d,
            alpha=alpha,
            dq_tilde=dq_tilde,
        )
        dq_hat = dq_tilde
        dlamb, dU_, dV_ = None, None, None

    # stage 1: anti-Hebbian state backward (GLA chain; dg_H is already in token space)
    dq_A, dk_H, dv_H, dg_H, dh0 = chunk_simple_gahd_bwd_gla(
        q=q_hat,
        k=k_hv,
        v=v_h,
        g_cumsum=g_h_cumsum,
        scale=1.0,
        initial_state=h0,
        h=h_H,
        A=A_H,
        do=do_A,
        dht=dht_H,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    dq, dk, db_h = simple_gahd_prep_bwd(
        dq_hat=dq_hat,
        dq_A=dq_A,
        dk_H=dk_H,
        dk_S=dk_S,
        dv_H=dv_H,
        k=k,
        beta_h=beta_h,
        scale=scale,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        chunk_size=chunk_size,
    )

    if use_gate_in_kernel:
        dg_H, dA_h, dbias_h = kda_gate_bwd(
            g=g_h,
            A_log=A_log_h,
            dt_bias=dt_bias_h,
            dyg=dg_H,
            lower_bound=lower_bound,
        )
        dg_S, dA_s, dbias_s = kda_gate_bwd(
            g=g_s,
            A_log=A_log_s,
            dt_bias=dt_bias_s,
            dyg=dg_S,
            lower_bound=lower_bound,
        )
    else:
        dA_h, dbias_h, dA_s, dbias_s = None, None, None, None

    return (
        dq, dk, dv, dg_H, dg_S, db_h, db_s, dlamb, dalpha,
        dh0, ds0, dU_, dV_, dA_h, dbias_h, dA_s, dbias_s,
    )
