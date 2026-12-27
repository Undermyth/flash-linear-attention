# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Shared Stage 1 (AH-1) trace-normalized symmetric anti-Hebbian query separation.

Reused verbatim by ``fla.ops.ahn`` and ``fla.ops.ahdn`` so both models share
bit-for-bit identical Stage 1 logic.
"""

from __future__ import annotations

import torch

from fla.modules.norm.l2norm import l2norm
from fla.ops.simple_gla import chunk_simple_gla, fused_recurrent_simple_gla


def _l2norm_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf / torch.sqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _expand_kv_heads(x: torch.Tensor, hv: int) -> torch.Tensor:
    h = x.shape[2]
    if h == hv:
        return x
    if hv % h != 0:
        raise ValueError(f"Number of value heads (HV={hv}) must be divisible by H={h}.")
    return x.repeat_interleave(hv // h, dim=2)


def _unpack_initial_state(
    initial_state: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if initial_state is None:
        return None, None, None
    if not isinstance(initial_state, tuple) or len(initial_state) != 3:
        raise ValueError(
            "initial_state must be None or a 3-tuple (H, Z, S) of float32 tensors."
        )
    h0, z0, s0 = initial_state
    for name, tensor in (("H", h0), ("Z", z0), ("S", s0)):
        if tensor is not None and tensor.dtype != torch.float32:
            raise ValueError(f"initial_state[{name}] must be float32, got {tensor.dtype}.")
    return h0, z0, s0


def _validate_varlen(
    b: int,
    t_len: int,
    cu_seqlens: torch.LongTensor | None,
    initial_h_state: torch.Tensor | None = None,
    initial_z_state: torch.Tensor | None = None,
    initial_s_state: torch.Tensor | None = None,
) -> int:
    """Validate fixed-length or varlen arguments and return effective batch size N."""
    if cu_seqlens is None:
        return b
    if b != 1:
        raise ValueError(f"Batch size must be 1 when using cu_seqlens, got B={b}.")
    if cu_seqlens.ndim != 1 or cu_seqlens.shape[0] < 2:
        raise ValueError(
            f"cu_seqlens must be a 1-D tensor with length >= 2, got shape {tuple(cu_seqlens.shape)}."
        )
    if int(cu_seqlens[0].item()) != 0 or int(cu_seqlens[-1].item()) != t_len:
        raise ValueError(
            f"cu_seqlens must start at 0 and end at T={t_len}, got "
            f"start={int(cu_seqlens[0].item())}, end={int(cu_seqlens[-1].item())}."
        )
    if bool((cu_seqlens[1:] < cu_seqlens[:-1]).any()):
        raise ValueError("cu_seqlens must be monotonically non-decreasing.")
    n_seqs = cu_seqlens.shape[0] - 1
    for name, st in (("H", initial_h_state), ("Z", initial_z_state), ("S", initial_s_state)):
        if st is not None and st.shape[0] != n_seqs:
            raise ValueError(
                f"initial_state[{name}] batch dimension ({st.shape[0]}) must equal "
                f"len(cu_seqlens) - 1 ({n_seqs})."
            )
    return n_seqs


def _validate_ah1_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    eta: torch.Tensor,
    g_h: torch.Tensor | None,
    beta_h: torch.Tensor | None,
    lam0: float,
    initial_h_state: torch.Tensor | None,
    initial_z_state: torch.Tensor | None,
    cu_seqlens: torch.LongTensor | None,
) -> tuple[int, int, int, int, int]:
    if not (lam0 > 0):
        raise ValueError(f"lam0 must be strictly positive, got {lam0}.")
    if q.ndim != 4:
        raise ValueError(f"q must be 4-D [B, T, H, K], got shape {tuple(q.shape)}.")
    if q.shape != k.shape:
        raise ValueError(f"q and k must have the same shape, got q={q.shape} vs k={k.shape}.")
    if eta.ndim != 3:
        raise ValueError(f"eta must be 3-D [B, T, HV], got shape {tuple(eta.shape)}.")
    b, t_len, h, k_dim = q.shape
    hv = eta.shape[2]
    if eta.shape != (b, t_len, hv):
        raise ValueError(f"eta must have shape [B, T, HV]={[b, t_len, hv]}, got {list(eta.shape)}.")
    if hv % h != 0:
        raise ValueError(f"Number of value heads (HV={hv}) must be divisible by H={h}.")
    if g_h is not None and g_h.shape != (b, t_len, hv):
        raise ValueError(f"g_h must have shape [B, T, HV]={[b, t_len, hv]}, got {list(g_h.shape)}.")
    if beta_h is not None and beta_h.shape != (b, t_len, hv):
        raise ValueError(
            f"beta_h must have shape [B, T, HV]={[b, t_len, hv]}, got {list(beta_h.shape)}."
        )
    if initial_h_state is not None and initial_h_state.dtype != torch.float32:
        raise ValueError(f"initial_h_state must be float32, got {initial_h_state.dtype}.")
    if initial_z_state is not None and initial_z_state.dtype != torch.float32:
        raise ValueError(f"initial_z_state must be float32, got {initial_z_state.dtype}.")
    n_seqs = _validate_varlen(
        b, t_len, cu_seqlens, initial_h_state=initial_h_state, initial_z_state=initial_z_state
    )
    if initial_h_state is not None and initial_h_state.shape != (n_seqs, hv, k_dim, k_dim):
        raise ValueError(
            f"initial_h_state must have shape {(n_seqs, hv, k_dim, k_dim)}, "
            f"got {tuple(initial_h_state.shape)}."
        )
    if initial_z_state is not None and initial_z_state.shape != (n_seqs, hv):
        raise ValueError(
            f"initial_z_state must have shape {(n_seqs, hv)}, got {tuple(initial_z_state.shape)}."
        )
    return b, t_len, h, hv, k_dim


def _validate_s_state(
    s0: torch.Tensor | None,
    n_seqs: int,
    hv: int,
    k_dim: int,
    v_dim: int,
    state_v_first: bool,
) -> None:
    if s0 is None:
        return
    expected = (n_seqs, hv, v_dim, k_dim) if state_v_first else (n_seqs, hv, k_dim, v_dim)
    if s0.shape != expected:
        raise ValueError(
            f"initial_state[S] must have shape {expected} for state_v_first={state_v_first}, "
            f"got {tuple(s0.shape)}."
        )


def _validate_z_scan_inputs(
    g_h: torch.Tensor | None,
    beta_h: torch.Tensor | None,
    z0: torch.Tensor | None,
    b: int,
    t_len: int,
    hv: int,
    cu_seqlens: torch.LongTensor | None,
) -> int:
    if g_h is not None and g_h.shape != (b, t_len, hv):
        raise ValueError(f"g_h must have shape [B, T, HV]={[b, t_len, hv]}, got {list(g_h.shape)}.")
    if beta_h is not None and beta_h.shape != (b, t_len, hv):
        raise ValueError(
            f"beta_h must have shape [B, T, HV]={[b, t_len, hv]}, got {list(beta_h.shape)}."
        )
    if z0 is not None and z0.dtype != torch.float32:
        raise ValueError(f"z0 must be float32, got {z0.dtype}.")
    n_seqs = _validate_varlen(b, t_len, cu_seqlens, initial_z_state=z0)
    if z0 is not None and z0.shape != (n_seqs, hv):
        raise ValueError(f"z0 must have shape {(n_seqs, hv)}, got {tuple(z0.shape)}.")
    return n_seqs


def _scan_trace_normalizer_recurrent_segment(
    g_seg: torch.Tensor | None,
    beta_seg: torch.Tensor | None,
    z_init: torch.Tensor | None,
    seq_len: int,
    hv: int,
    device: torch.device,
    output_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    z = torch.zeros(hv, device=device, dtype=torch.float32) if z_init is None else z_init.float()
    if seq_len == 0:
        out = torch.empty(0, hv, device=device, dtype=torch.float32)
        return out, (z if output_final_state else None)
    outs = []
    for t in range(seq_len):
        gamma_t = 1.0 if g_seg is None else torch.exp(g_seg[t].float())
        beta_t = 1.0 if beta_seg is None else beta_seg[t].float()
        z = gamma_t * z + beta_t
        outs.append(z)
    out = torch.stack(outs, dim=0)
    return out, (z if output_final_state else None)


def scan_trace_normalizer_recurrent(
    g_h: torch.Tensor | None,
    beta_h: torch.Tensor | None,
    z0: torch.Tensor | None,
    B: int,
    T: int,
    HV: int,
    device: torch.device,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pure PyTorch float32 step-by-step recurrence for scalar trace normalizer Z_t."""
    n_seqs = _validate_z_scan_inputs(g_h, beta_h, z0, B, T, HV, cu_seqlens)
    if cu_seqlens is None:
        z_state = torch.zeros(B, HV, device=device, dtype=torch.float32) if z0 is None else z0.float()
        if T == 0:
            out = torch.empty(B, 0, HV, device=device, dtype=torch.float32)
            return out, (z_state if output_final_state else None)
        outs = []
        for t in range(T):
            gamma_t = 1.0 if g_h is None else torch.exp(g_h[:, t].float())
            beta_t = 1.0 if beta_h is None else beta_h[:, t].float()
            z_state = gamma_t * z_state + beta_t
            outs.append(z_state)
        return torch.stack(outs, dim=1), (z_state if output_final_state else None)

    outs, finals = [], []
    for i in range(n_seqs):
        bos, eos = int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item())
        g_seg = None if g_h is None else g_h[0, bos:eos]
        b_seg = None if beta_h is None else beta_h[0, bos:eos]
        z_i = None if z0 is None else z0[i]
        out_i, z_f = _scan_trace_normalizer_recurrent_segment(
            g_seg=g_seg,
            beta_seg=b_seg,
            z_init=z_i,
            seq_len=eos - bos,
            hv=HV,
            device=device,
            output_final_state=output_final_state,
        )
        outs.append(out_i)
        if output_final_state:
            finals.append(z_f)
    z_all = torch.cat(outs, dim=0).unsqueeze(0)
    z_final = torch.stack(finals, dim=0) if output_final_state else None
    return z_all, z_final


def _scan_trace_chunk_batched(
    g_f: torch.Tensor,
    b_f: torch.Tensor,
    z_base: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise parallel scan for Z_t = exp(g_t) Z_{t-1} + beta_t in float32.

    Inputs:
        g_f: [N, T, HV] float32 (<= 0)
        b_f: [N, T, HV] float32
        z_base: [N, HV] float32
    Returns:
        (z_all: [N, T, HV], z_final: [N, HV])
    """
    n, t_len, hv = g_f.shape
    device = g_f.device
    if t_len == 0:
        return torch.empty(n, 0, hv, device=device, dtype=torch.float32), z_base

    c_sz = min(chunk_size, t_len)
    n_chunks = (t_len + c_sz - 1) // c_sz
    t_pad = n_chunks * c_sz
    pad_len = t_pad - t_len
    if pad_len > 0:
        g_pad = torch.cat(
            [g_f, torch.zeros(n, pad_len, hv, device=device, dtype=torch.float32)], dim=1
        )
        b_pad = torch.cat(
            [b_f, torch.zeros(n, pad_len, hv, device=device, dtype=torch.float32)], dim=1
        )
    else:
        g_pad = g_f
        b_pad = b_f

    g_chunk = g_pad.view(n, n_chunks, c_sz, hv)
    b_chunk = b_pad.view(n, n_chunks, c_sz, hv)
    g_cum = g_chunk.cumsum(dim=2)  # [N, NC, C, HV]

    # Mask upper triangle with -inf BEFORE exp to avoid inf * 0 = NaN in backward.
    diff = g_cum.unsqueeze(3) - g_cum.unsqueeze(2)  # [N, NC, C_i, C_j, HV]
    causal_mask = torch.tril(torch.ones(c_sz, c_sz, device=device, dtype=torch.bool))
    diff_masked = torch.where(
        causal_mask.view(1, 1, c_sz, c_sz, 1),
        diff.clamp(max=0.0),
        torch.full_like(diff, float("-inf")),
    )
    m_mat = torch.exp(diff_masked)
    z_intra = torch.einsum("nctkh,nckh->ncth", m_mat, b_chunk)
    g_exp = torch.exp(g_cum.clamp(max=0.0))

    carry = z_base
    z_chunks = []
    for c_idx in range(n_chunks):
        z_c = z_intra[:, c_idx] + g_exp[:, c_idx] * carry.unsqueeze(1)
        z_chunks.append(z_c)
        carry = z_c[:, -1]

    z_all = torch.cat(z_chunks, dim=1)[:, :t_len]
    return z_all, z_all[:, -1]


def scan_trace_normalizer_chunk(
    g_h: torch.Tensor | None,
    beta_h: torch.Tensor | None,
    z0: torch.Tensor | None,
    B: int,
    T: int,
    HV: int,
    device: torch.device,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact float32 chunkwise parallel scan for scalar trace normalizer Z_t."""
    n_seqs = _validate_z_scan_inputs(g_h, beta_h, z0, B, T, HV, cu_seqlens)
    if cu_seqlens is None:
        z_base = torch.zeros(B, HV, device=device, dtype=torch.float32) if z0 is None else z0.float()
        if T == 0:
            out = torch.empty(B, 0, HV, device=device, dtype=torch.float32)
            return out, (z_base if output_final_state else None)
        b_f = (
            torch.ones(B, T, HV, device=device, dtype=torch.float32)
            if beta_h is None
            else beta_h.float()
        )
        if g_h is None:
            z_all = z_base.unsqueeze(1) + b_f.cumsum(dim=1)
            return z_all, (z_all[:, -1] if output_final_state else None)
        z_all, z_final = _scan_trace_chunk_batched(g_h.float(), b_f, z_base, chunk_size=chunk_size)
        return z_all, (z_final if output_final_state else None)

    outs, finals = [], []
    for i in range(n_seqs):
        bos, eos = int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item())
        seg_len = eos - bos
        z_base = (
            torch.zeros(1, HV, device=device, dtype=torch.float32)
            if z0 is None
            else z0[i : i + 1].float()
        )
        if seg_len == 0:
            outs.append(torch.empty(0, HV, device=device, dtype=torch.float32))
            if output_final_state:
                finals.append(z_base[0])
            continue
        b_seg = (
            torch.ones(1, seg_len, HV, device=device, dtype=torch.float32)
            if beta_h is None
            else beta_h[:, bos:eos].float()
        )
        if g_h is None:
            z_seg = z_base.unsqueeze(1) + b_seg.cumsum(dim=1)
            z_f = z_seg[0, -1]
        else:
            z_seg, z_f_b = _scan_trace_chunk_batched(
                g_h[:, bos:eos].float(), b_seg, z_base, chunk_size=chunk_size
            )
            z_f = z_f_b[0]
        outs.append(z_seg[0])
        if output_final_state:
            finals.append(z_f)
    z_all = torch.cat(outs, dim=0).unsqueeze(0)
    z_final = torch.stack(finals, dim=0) if output_final_state else None
    return z_all, z_final


def _naive_ah1_segment(
    q_seg: torch.Tensor,
    k_seg: torch.Tensor,
    eta_seg: torch.Tensor,
    g_seg: torch.Tensor | None,
    beta_seg: torch.Tensor | None,
    lam0: float,
    h_init: torch.Tensor | None,
    z_init: torch.Tensor | None,
    output_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    # q_seg, k_seg: [T, HV, K] float32; eta_seg, g_seg, beta_seg: [T, HV] float32
    seq_len, hv, k_dim = q_seg.shape
    device = q_seg.device
    h_mat = (
        torch.zeros(hv, k_dim, k_dim, device=device, dtype=torch.float32)
        if h_init is None
        else h_init.float()
    )
    z_vec = (
        torch.zeros(hv, device=device, dtype=torch.float32)
        if z_init is None
        else z_init.float()
    )
    outs = []
    for t in range(seq_len):
        k_t = k_seg[t]  # [HV, K]
        q_t = q_seg[t]  # [HV, K]
        gamma_t = 1.0 if g_seg is None else torch.exp(g_seg[t])  # [HV] or scalar
        beta_t = 1.0 if beta_seg is None else beta_seg[t]        # [HV] or scalar
        outer_t = torch.einsum("hi,hj->hij", k_t, k_t)

        if g_seg is None:
            h_mat = h_mat + (outer_t if beta_seg is None else beta_t[:, None, None] * outer_t)
            z_vec = z_vec + beta_t
        else:
            h_mat = gamma_t[:, None, None] * h_mat + (
                outer_t if beta_seg is None else beta_t[:, None, None] * outer_t
            )
            z_vec = gamma_t * z_vec + beta_t

        p_t = torch.einsum("hkd,hd->hk", h_mat, q_t)
        step_t = eta_seg[t] / (z_vec + lam0)  # [HV]
        outs.append(q_t - step_t.unsqueeze(-1) * p_t)

    if seq_len == 0:
        q_tilde = torch.empty(0, hv, k_dim, device=device, dtype=torch.float32)
    else:
        q_tilde = torch.stack(outs, dim=0)
    final_h = h_mat if output_final_state else None
    final_z = z_vec if output_final_state else None
    return q_tilde, final_h, final_z


def naive_ah1_query(
    q: torch.Tensor,
    k: torch.Tensor,
    eta: torch.Tensor,
    g_h: torch.Tensor | None = None,
    beta_h: torch.Tensor | None = None,
    lam0: float = 1.0,
    initial_h_state: torch.Tensor | None = None,
    initial_z_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Pure PyTorch differentiable reference implementation of Stage 1 (AH-1)."""
    b, t_len, _, hv, k_dim = _validate_ah1_inputs(
        q, k, eta, g_h, beta_h, lam0, initial_h_state, initial_z_state, cu_seqlens
    )
    orig_dtype = q.dtype

    # For state_v_first=False (key-first), simple_gla stores H^T and computes H^T @ q.
    # Transposing H_0 on entry and H_T on exit keeps forward & backward (including dh0)
    # exact even for non-symmetric perturbations of H_0.
    h0_internal = (
        None
        if initial_h_state is None
        else (initial_h_state if state_v_first else initial_h_state.transpose(-1, -2))
    )

    if use_qk_l2norm_in_kernel:
        q_norm = _l2norm_ref(q, eps=1e-6)
        k_norm = _l2norm_ref(k, eps=1e-6)
    else:
        q_norm = q
        k_norm = k

    q_hv = _expand_kv_heads(q_norm, hv)
    k_hv = _expand_kv_heads(k_norm, hv)

    qf = q_hv.float()
    kf = k_hv.float()
    etaf = eta.float()
    gf = None if g_h is None else g_h.float()
    bf = None if beta_h is None else beta_h.float()

    if cu_seqlens is None:
        h_mat = (
            torch.zeros(b, hv, k_dim, k_dim, device=q.device, dtype=torch.float32)
            if h0_internal is None
            else h0_internal.float()
        )
        z_vec = (
            torch.zeros(b, hv, device=q.device, dtype=torch.float32)
            if initial_z_state is None
            else initial_z_state.float()
        )
        outs = []
        for t in range(t_len):
            k_t = kf[:, t]  # [B, HV, K]
            q_t = qf[:, t]  # [B, HV, K]
            outer_t = torch.einsum("bhi,bhj->bhij", k_t, k_t)
            if gf is None:
                h_mat = h_mat + (outer_t if bf is None else bf[:, t, :, None, None] * outer_t)
                z_vec = z_vec + (1.0 if bf is None else bf[:, t])
            else:
                gamma_t = torch.exp(gf[:, t])
                h_mat = gamma_t[:, :, None, None] * h_mat + (
                    outer_t if bf is None else bf[:, t, :, None, None] * outer_t
                )
                z_vec = gamma_t * z_vec + (1.0 if bf is None else bf[:, t])

            p_t = torch.einsum("bhkd,bhd->bhk", h_mat, q_t)
            step_t = etaf[:, t] / (z_vec + lam0)
            outs.append(q_t - step_t.unsqueeze(-1) * p_t)

        if t_len == 0:
            q_tilde = torch.empty(b, 0, hv, k_dim, device=q.device, dtype=orig_dtype)
        else:
            q_tilde = torch.stack(outs, dim=1).to(orig_dtype)
        final_h = (
            (h_mat if state_v_first else h_mat.transpose(-1, -2).contiguous())
            if output_final_state
            else None
        )
        final_z = z_vec if output_final_state else None
        return q_tilde, k_hv, final_h, final_z

    n_seqs = len(cu_seqlens) - 1
    qcs, hs, zs = [], [], []
    for i in range(n_seqs):
        bos, eos = int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item())
        qc_i, h_i, z_i = _naive_ah1_segment(
            q_seg=qf[0, bos:eos],
            k_seg=kf[0, bos:eos],
            eta_seg=etaf[0, bos:eos],
            g_seg=None if gf is None else gf[0, bos:eos],
            beta_seg=None if bf is None else bf[0, bos:eos],
            lam0=lam0,
            h_init=None if h0_internal is None else h0_internal[i],
            z_init=None if initial_z_state is None else initial_z_state[i],
            output_final_state=output_final_state,
        )
        qcs.append(qc_i)
        if output_final_state:
            hs.append(h_i if state_v_first else h_i.transpose(-1, -2).contiguous())
            zs.append(z_i)
    q_tilde = torch.cat(qcs, dim=0).unsqueeze(0).to(orig_dtype)
    final_h = torch.stack(hs, dim=0) if output_final_state else None
    final_z = torch.stack(zs, dim=0) if output_final_state else None
    return q_tilde, k_hv, final_h, final_z


def chunk_ah1_query(
    q: torch.Tensor,
    k: torch.Tensor,
    eta: torch.Tensor,
    g_h: torch.Tensor | None = None,
    beta_h: torch.Tensor | None = None,
    lam0: float = 1.0,
    initial_h_state: torch.Tensor | None = None,
    initial_z_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Chunkwise Stage 1 (AH-1) via `chunk_simple_gla` + float32 chunkwise trace scan."""
    b, t_len, _, hv, _ = _validate_ah1_inputs(
        q, k, eta, g_h, beta_h, lam0, initial_h_state, initial_z_state, cu_seqlens
    )
    orig_dtype = q.dtype

    if use_qk_l2norm_in_kernel:
        q_norm = l2norm(q, eps=1e-6)
        k_norm = l2norm(k, eps=1e-6)
    else:
        q_norm = q
        k_norm = k

    q_hv = _expand_kv_heads(q_norm, hv).contiguous()
    k_hv = _expand_kv_heads(k_norm, hv).contiguous()
    v_h = k_hv if beta_h is None else (k_hv * beta_h.unsqueeze(-1).to(k_hv.dtype))

    p, ht = chunk_simple_gla(
        q=q_hv,
        k=k_hv,
        v=v_h,
        g=g_h,
        scale=1.0,
        initial_state=initial_h_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_size=chunk_size,
    )
    if output_final_state and ht is not None:
        ht = ht.float()
    else:
        ht = None

    z, zt = scan_trace_normalizer_chunk(
        g_h=g_h,
        beta_h=beta_h,
        z0=initial_z_state,
        B=b,
        T=t_len,
        HV=hv,
        device=q.device,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_size=chunk_size,
    )

    denom = (z.float() + lam0).unsqueeze(-1)
    q_tilde = (q_hv.float() - (eta.float().unsqueeze(-1) / denom) * p.float()).to(orig_dtype)
    return q_tilde, k_hv, ht, zt


def fused_recurrent_ah1_query(
    q: torch.Tensor,
    k: torch.Tensor,
    eta: torch.Tensor,
    g_h: torch.Tensor | None = None,
    beta_h: torch.Tensor | None = None,
    lam0: float = 1.0,
    initial_h_state: torch.Tensor | None = None,
    initial_z_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Recurrent Stage 1 (AH-1) via `fused_recurrent_simple_gla` + float32 trace recurrence."""
    b, t_len, _, hv, _ = _validate_ah1_inputs(
        q, k, eta, g_h, beta_h, lam0, initial_h_state, initial_z_state, cu_seqlens
    )
    orig_dtype = q.dtype

    if use_qk_l2norm_in_kernel:
        q_norm = l2norm(q, eps=1e-6)
        k_norm = l2norm(k, eps=1e-6)
    else:
        q_norm = q
        k_norm = k

    q_hv = _expand_kv_heads(q_norm, hv).contiguous()
    k_hv = _expand_kv_heads(k_norm, hv).contiguous()
    v_h = k_hv if beta_h is None else (k_hv * beta_h.unsqueeze(-1).to(k_hv.dtype))

    p, ht = fused_recurrent_simple_gla(
        q=q_hv,
        k=k_hv,
        v=v_h,
        g=g_h,
        scale=1.0,
        initial_state=initial_h_state,
        output_final_state=output_final_state,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
    )
    if output_final_state and ht is not None:
        ht = ht.float()
    else:
        ht = None

    z, zt = scan_trace_normalizer_recurrent(
        g_h=g_h,
        beta_h=beta_h,
        z0=initial_z_state,
        B=b,
        T=t_len,
        HV=hv,
        device=q.device,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
    )

    denom = (z.float() + lam0).unsqueeze(-1)
    q_tilde = (q_hv.float() - (eta.float().unsqueeze(-1) / denom) * p.float()).to(orig_dtype)
    return q_tilde, k_hv, ht, zt
