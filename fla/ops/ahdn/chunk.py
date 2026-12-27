# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Chunkwise AHDN (KDA + AH-1) built directly on `chunk_simple_gla` and `chunk_kda`."""

from __future__ import annotations

import torch

from fla.ops.ahn.antihebb import (
    _unpack_initial_state,
    _validate_s_state,
    _validate_varlen,
    chunk_ah1_query,
)
from fla.ops.kda import chunk_kda


def chunk_ahdn(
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
    safe_gate: bool = False,
    lower_bound: float | None = None,
    disable_recompute: bool = False,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    """Chunkwise AHDN attention returning ``(o, (H, Z, S))`` when ``output_final_state=True``.

    CRITICAL: Stage 2 passes ``use_qk_l2norm_in_kernel=False`` into ``chunk_kda`` so that
    ``q_tilde`` is NOT re-normalized (which would undo anti-Hebbian amplitude attenuation).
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
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("`allow_neg_eigval=True` requires `use_beta_sigmoid_in_kernel=True`.")
    if lower_bound is not None and not use_gate_in_kernel:
        raise ValueError("`lower_bound` requires `use_gate_in_kernel=True`.")

    h0, z0, s0 = _unpack_initial_state(initial_state)
    n_seqs = _validate_varlen(
        b, t_len, cu_seqlens, initial_h_state=h0, initial_z_state=z0, initial_s_state=s0
    )
    _validate_s_state(s0, n_seqs, hv, k_dim, v_dim, state_v_first)

    q_tilde, k_hv, ht, zt = chunk_ah1_query(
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
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_size=chunk_size,
    )

    o, st = chunk_kda(
        q=q_tilde,
        k=k_hv,
        v=v,
        g=g_s,
        beta=beta_s,
        A_log=A_log_s,
        dt_bias=dt_bias_s,
        scale=scale,
        initial_state=s0,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=use_gate_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        disable_recompute=disable_recompute,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_size=chunk_size,
    )
    if output_final_state:
        st = st.float() if st is not None else None
        return o.to(v.dtype), (ht, zt, st)
    return o.to(v.dtype), None
