# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Pure PyTorch differentiable reference implementation for AHN (GLA + AH-1)."""

from __future__ import annotations

import torch

from fla.ops.ahn.antihebb import (
    _unpack_initial_state,
    _validate_s_state,
    _validate_varlen,
    naive_ah1_query,
)
from fla.ops.gla.naive import naive_recurrent_gla


def naive_recurrent_ahn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_s: torch.Tensor,
    eta: torch.Tensor,
    g_h: torch.Tensor | None = None,
    beta_h: torch.Tensor | None = None,
    lam0: float = 1.0,
    scale: float | None = None,
    initial_state: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """Reference PyTorch implementation of AHN (GLA + AH-1).

    Returns ``(o, (H, Z, S))`` when ``output_final_state=True``, else ``(o, None)``.
    All states in ``initial_state`` and returned ``final_state`` are ``float32``.
    """
    if q.ndim != 4:
        raise ValueError(f"q must be 4-D [B, T, H, K], got shape {tuple(q.shape)}.")
    if v.ndim != 4:
        raise ValueError(f"v must be 4-D [B, T, HV, V], got shape {tuple(v.shape)}.")
    b, t_len, h, k_dim = q.shape
    if v.shape[:2] != (b, t_len):
        raise ValueError(f"v batch/seq shape {tuple(v.shape[:2])} must match q {(b, t_len)}.")
    hv, v_dim = v.shape[2], v.shape[3]
    if hv % h != 0:
        raise ValueError(f"Number of value heads (HV={hv}) must be divisible by H={h}.")
    if g_s.shape != (b, t_len, hv, k_dim):
        raise ValueError(
            f"g_s must have shape [B, T, HV, K]={[b, t_len, hv, k_dim]}, got {list(g_s.shape)}."
        )
    if eta.shape != (b, t_len, hv):
        raise ValueError(
            f"eta must have shape [B, T, HV]={[b, t_len, hv]}, got {list(eta.shape)}."
        )

    h0, z0, s0 = _unpack_initial_state(initial_state)
    n_seqs = _validate_varlen(
        b, t_len, cu_seqlens, initial_h_state=h0, initial_z_state=z0, initial_s_state=s0
    )
    _validate_s_state(s0, n_seqs, hv, k_dim, v_dim, state_v_first)

    q_tilde, k_hv, final_h, final_z = naive_ah1_query(
        q=q,
        k=k,
        eta=eta,
        g_h=g_h,
        beta_h=beta_h,
        lam0=lam0,
        initial_h_state=h0,
        initial_z_state=z0,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )

    # naive_recurrent_gla hardcodes scale = K ** -0.5 internally, always uses [B, HV, K, V],
    # and casts its output to q.dtype. Keeping q_stage2 in float32 avoids extra rounding/overflow.
    if scale is not None:
        q_stage2 = q_tilde.float() * (scale * (k_dim ** 0.5))
    else:
        q_stage2 = q_tilde.float()
    s0_kf = None if s0 is None else (s0.transpose(-2, -1) if state_v_first else s0)

    if cu_seqlens is None:
        o, final_s = naive_recurrent_gla(
            q=q_stage2,
            k=k_hv,
            v=v,
            gk=g_s,
            initial_state=s0_kf,
            output_final_state=output_final_state,
        )
        if output_final_state and state_v_first:
            final_s = final_s.transpose(-2, -1).contiguous()
        final_state = (final_h, final_z, final_s) if output_final_state else None
        return o.to(v.dtype), final_state

    outs, states = [], []
    for i in range(n_seqs):
        bos, eos = int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item())
        o_i, s_i = naive_recurrent_gla(
            q=q_stage2[:, bos:eos],
            k=k_hv[:, bos:eos],
            v=v[:, bos:eos],
            gk=g_s[:, bos:eos],
            initial_state=None if s0_kf is None else s0_kf[i : i + 1],
            output_final_state=output_final_state,
        )
        outs.append(o_i)
        if output_final_state:
            states.append(s_i.transpose(-2, -1).contiguous() if state_v_first else s_i)
    o = torch.cat(outs, dim=1).to(v.dtype)
    final_s = torch.cat(states, dim=0) if output_final_state else None
    final_state = (final_h, final_z, final_s) if output_final_state else None
    return o, final_state
