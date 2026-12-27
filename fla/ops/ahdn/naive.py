# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Pure PyTorch differentiable reference implementation for AHDN (KDA + AH-1)."""

from __future__ import annotations

import torch

from fla.ops.ahn.antihebb import (
    _unpack_initial_state,
    _validate_s_state,
    _validate_varlen,
    naive_ah1_query,
)
from fla.ops.kda.gate import naive_kda_gate, naive_kda_lowerbound_gate
from fla.ops.kda.naive import naive_recurrent_kda


def naive_recurrent_ahdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_s: torch.Tensor,
    beta_s: torch.Tensor,
    eta: torch.Tensor,
    g_h: torch.Tensor | None = None,
    beta_h: torch.Tensor | None = None,
    lam0: float = 1.0,
    A_log_s: torch.Tensor | None = None,
    dt_bias_s: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """Reference PyTorch implementation of AHDN (KDA + AH-1).

    Stage 1 is shared verbatim with AHN via ``fla.ops.ahn.antihebb.naive_ah1_query``.
    Stage 2 MUST NOT re-normalize ``q_tilde``; doing so would undo the amplitude
    attenuation along high-interference eigendirections.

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
    if beta_s.shape != (b, t_len, hv):
        raise ValueError(
            f"beta_s must have shape [B, T, HV]={[b, t_len, hv]}, got {list(beta_s.shape)}."
        )
    if eta.shape != (b, t_len, hv):
        raise ValueError(
            f"eta must have shape [B, T, HV]={[b, t_len, hv]}, got {list(eta.shape)}."
        )
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.")
    if lower_bound is not None and not use_gate_in_kernel:
        raise ValueError("`lower_bound` requires `use_gate_in_kernel=True`.")
    if use_gate_in_kernel and lower_bound is not None and not (-5.0 <= lower_bound < 0.0):
        raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")
    if use_gate_in_kernel:
        if A_log_s is not None and A_log_s.numel() != hv:
            raise ValueError(f"A_log_s must have {hv} elements, got {A_log_s.numel()}.")
        if dt_bias_s is not None and dt_bias_s.numel() != hv * k_dim:
            raise ValueError(f"dt_bias_s must have {hv * k_dim} elements, got {dt_bias_s.numel()}.")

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

    if use_gate_in_kernel:
        a_log_c = None if A_log_s is None else A_log_s.contiguous()
        dt_bias_c = None if dt_bias_s is None else dt_bias_s.contiguous()
        if lower_bound is None:
            g_s_act = naive_kda_gate(g_s, A_log=a_log_c, dt_bias=dt_bias_c, output_dtype=torch.float32)
        else:
            g_s_act = naive_kda_lowerbound_gate(
                g_s, A_log=a_log_c, dt_bias=dt_bias_c, lower_bound=lower_bound, output_dtype=torch.float32
            )
    else:
        g_s_act = g_s.float()

    if use_beta_sigmoid_in_kernel:
        beta_s_act = torch.sigmoid(beta_s.float()) * (2.0 if allow_neg_eigval else 1.0)
    else:
        beta_s_act = beta_s.float()

    # Do NOT re-normalize q_tilde; naive_recurrent_kda casts q, k to float32 internally
    # and always uses key-first [B, HV, K, V] state layout.
    s0_kf = None if s0 is None else (s0.transpose(-2, -1) if state_v_first else s0)

    if cu_seqlens is None:
        o, final_s = naive_recurrent_kda(
            q=q_tilde,
            k=k_hv,
            v=v,
            g=g_s_act,
            beta=beta_s_act,
            scale=scale,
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
        seg_len = eos - bos
        if seg_len == 0:
            outs.append(torch.empty(1, 0, hv, v_dim, device=v.device, dtype=v.dtype))
            if output_final_state:
                if s0_kf is None:
                    s_i = torch.zeros(1, hv, k_dim, v_dim, device=v.device, dtype=torch.float32)
                else:
                    s_i = s0_kf[i : i + 1].float()
                states.append(s_i.transpose(-2, -1).contiguous() if state_v_first else s_i)
            continue
        o_i, s_i = naive_recurrent_kda(
            q=q_tilde[:, bos:eos],
            k=k_hv[:, bos:eos],
            v=v[:, bos:eos],
            g=g_s_act[:, bos:eos],
            beta=beta_s_act[:, bos:eos],
            scale=scale,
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
