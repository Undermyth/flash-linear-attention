# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Chunked backward pass of the gated anti-Hebbian rule.

The two GLA passes are differentiated with the GLA backward kernels.  The
anti-Hebbian state's key is the Hebbian state's key, so the gradient of the
shared ``\tilde{k}`` is the sum of three contributions: the key path of both
states and the value path of the anti-Hebbian state (whose value *is*
``\tilde{k}``).
"""

import torch

from fla.ops.common.chunk_h import chunk_bwd_dh, chunk_fwd_h
from fla.ops.gated_antihebb_rule.chunk_modulation import gahn_modulation_bwd
from fla.ops.gated_antihebb_rule.gate import gahn_prep_bwd
from fla.ops.gla.chunk import (
    chunk_gla_bwd_dA,
    chunk_gla_bwd_dqk_intra,
    chunk_gla_bwd_dqkg,
    chunk_gla_bwd_dv,
    chunk_gla_fwd_intra_gk,
)
from fla.ops.kda.gate import kda_gate_bwd, kda_gate_chunk_cumsum
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2


def chunk_gahn_bwd_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_cumsum: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    h: torch.Tensor | None,
    A: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Backward of one GLA pass, i.e. the body of ``chunk_gla_bwd``.

    The only difference from ``chunk_gla_bwd`` is that the intra-chunk matrix is
    recomputed when it was not kept by the forward pass, so that
    ``disable_recompute=True`` does not need the caller to special-case it.
    """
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
    # the GLA kernels contract `do` to the dtype of the chunk states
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
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        state_v_first=state_v_first,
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
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
        state_v_first=state_v_first,
    )
    return dq, dk, dv, dg, dh0


def chunk_gahn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    g_cumsum: torch.Tensor | None,
    bk: torch.Tensor,
    bv: torch.Tensor,
    lamb: torch.Tensor,
    alpha: torch.Tensor,
    u_: torch.Tensor,
    v_: torch.Tensor,
    k_tilde: torch.Tensor,
    v_tilde: torch.Tensor,
    q_hat: torch.Tensor,
    d: torch.Tensor,
    q_tilde: torch.Tensor,
    do: torch.Tensor,
    dht: tuple[torch.Tensor, torch.Tensor] | None,
    initial_state: tuple[torch.Tensor, torch.Tensor],
    h_H: torch.Tensor | None,
    h_S: torch.Tensor | None,
    A_H: torch.Tensor | None,
    A_S: torch.Tensor | None,
    scale: float = 1.0,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = True,
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
):
    if g_cumsum is None:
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
    h0, s0 = initial_state if initial_state is not None else (None, None)
    dht_H, dht_S = dht if dht is not None else (None, None)

    # Loop B: the Hebbian state read by the modulated query
    dq_tilde, dk_S, dv_tilde, dg_S, ds0 = chunk_gahn_bwd_gla(
        q=q_tilde,
        k=k_tilde,
        v=v_tilde,
        g_cumsum=g_cumsum,
        scale=1.0,
        initial_state=s0,
        h=h_S,
        A=A_S,
        do=do,
        dht=dht_S,
        state_v_first=False,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )

    # the query modulation
    dq_hat, do_A, dlamb, dalpha, dU_, dV_ = gahn_modulation_bwd(
        q_hat=q_hat,
        d=d,
        lamb=lamb,
        alpha=alpha,
        u_=u_,
        v_=v_,
        dq_tilde=dq_tilde,
        chunk_size=chunk_size,
    )

    # Loop A: the anti-Hebbian state read by the raw query
    dq_A, dk_H, dv_H, dg_H, dh0 = chunk_gahn_bwd_gla(
        q=q_hat,
        k=k_tilde,
        v=k_tilde,
        g_cumsum=g_cumsum,
        scale=1.0,
        initial_state=h0,
        h=h_H,
        A=A_H,
        do=do_A,
        dht=dht_H,
        state_v_first=True,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
        chunk_indices=chunk_indices,
    )
    dq_hat = dq_hat + dq_A
    # the anti-Hebbian state consumes the gated key as its value as well
    dk_tilde = dk_S + dk_H + dv_H
    dg = dg_S + dg_H

    dq, dk, dv, dbk, dbv = gahn_prep_bwd(
        dq_hat=dq_hat,
        dk_tilde=dk_tilde,
        dv_tilde=dv_tilde,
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

    if use_gate_in_kernel:
        # the GLA gate-gradient kernels already undo the chunk cumsum, so `dg` is
        # the gradient of the activated gate and can feed the gate kernel directly
        dg, dA, dbias = kda_gate_bwd(
            g=g,
            A_log=A_log,
            dt_bias=dt_bias,
            dyg=dg,
            lower_bound=lower_bound,
        )
    else:
        dA, dbias = None, None

    return dq, dk, dv, dbk, dbv, dg, dalpha, dlamb, dh0, ds0, dU_, dV_, dA, dbias
