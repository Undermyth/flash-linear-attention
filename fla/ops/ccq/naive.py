# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Pure PyTorch differentiable reference implementations for CCQ operators."""

from __future__ import annotations

import torch

from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
from fla.ops.gla.naive import naive_recurrent_gla


def _l2norm_ref(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf / torch.sqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _expand_lambda(lambda_h: torch.Tensor | float, q: torch.Tensor) -> torch.Tensor:
    B, T, H = q.shape[:3]
    if not isinstance(lambda_h, torch.Tensor):
        return torch.full((B, T, H), float(lambda_h), device=q.device, dtype=torch.float32)
    lam = lambda_h.float()
    if lam.ndim == 0:
        return lam.expand(B, T, H)
    if lam.ndim == 1 and lam.shape[0] == H:
        return lam.view(1, 1, H).expand(B, T, H)
    if lam.ndim == 4 and lam.shape[-1] == 1:
        return lam.squeeze(-1)
    return lam


def _pos_offset_for_seq(position_offset: int | torch.Tensor, idx: int) -> float:
    if isinstance(position_offset, torch.Tensor):
        return float(position_offset[idx].item())
    return float(position_offset)


def _naive_ccq_clean_segment(
    q: torch.Tensor,
    k: torch.Tensor,
    lam: torch.Tensor,
    initial_cov_state: torch.Tensor | None,
    initial_mean_state: torch.Tensor | None,
    output_final_state: bool,
    position_offset: float,
    subtract_mean: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    # q, k: [T, H, K] float32, lam: [T, H] float32
    T, H, K = q.shape
    dtype = q.dtype
    cov = torch.zeros(H, K, K, device=q.device, dtype=dtype) if initial_cov_state is None else initial_cov_state.to(dtype)
    mean = torch.zeros(H, K, device=q.device, dtype=dtype) if initial_mean_state is None else initial_mean_state.to(dtype)
    out = []
    for t in range(T):
        k_t = k[t]
        q_t = q[t]
        cov = cov + k_t.unsqueeze(-1) * k_t.unsqueeze(-2)
        mean = mean + k_t
        pos = max(1.0, float(t + 1) + position_offset)
        z_t = torch.einsum('hkd,hk->hd', cov, q_t)
        corr = z_t / pos
        if subtract_mean:
            s_t = (mean * q_t).sum(dim=-1, keepdim=True)
            corr = corr - (s_t / (pos * pos)) * mean
        out.append(q_t - lam[t].unsqueeze(-1) * corr)
    qc = torch.stack(out, dim=0)
    final_cov = cov if output_final_state else None
    final_mean = mean if (output_final_state and subtract_mean) else None
    return qc, final_cov, final_mean


def naive_ccq_clean(
    q: torch.Tensor,
    k: torch.Tensor,
    lambda_h: torch.Tensor | float,
    initial_cov_state: torch.Tensor | None = None,
    initial_mean_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    position_offset: int | torch.Tensor = 0,
    subtract_mean: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Reference PyTorch implementation of CCQ covariance read and query cleaning."""
    orig_dtype = q.dtype
    qf = q.float()
    kf = k.float()
    lam = _expand_lambda(lambda_h, q)

    if cu_seqlens is None:
        B = q.shape[0]
        qcs, covs, means = [], [], []
        for b in range(B):
            qc_b, cov_b, mean_b = _naive_ccq_clean_segment(
                q=qf[b],
                k=kf[b],
                lam=lam[b],
                initial_cov_state=None if initial_cov_state is None else initial_cov_state[b],
                initial_mean_state=None if initial_mean_state is None else initial_mean_state[b],
                output_final_state=output_final_state,
                position_offset=_pos_offset_for_seq(position_offset, b),
                subtract_mean=subtract_mean,
            )
            qcs.append(qc_b)
            if output_final_state:
                covs.append(cov_b)
                if subtract_mean:
                    means.append(mean_b)
        qc = torch.stack(qcs, dim=0).to(orig_dtype)
        final_cov = torch.stack(covs, dim=0) if output_final_state else None
        final_mean = torch.stack(means, dim=0) if (output_final_state and subtract_mean) else None
        return qc, final_cov, final_mean

    N = len(cu_seqlens) - 1
    qcs, covs, means = [], [], []
    for i in range(N):
        bos, eos = int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item())
        qc_i, cov_i, mean_i = _naive_ccq_clean_segment(
            q=qf[0, bos:eos],
            k=kf[0, bos:eos],
            lam=lam[0, bos:eos],
            initial_cov_state=None if initial_cov_state is None else initial_cov_state[i],
            initial_mean_state=None if initial_mean_state is None else initial_mean_state[i],
            output_final_state=output_final_state,
            position_offset=_pos_offset_for_seq(position_offset, i),
            subtract_mean=subtract_mean,
        )
        qcs.append(qc_i)
        if output_final_state:
            covs.append(cov_i)
            if subtract_mean:
                means.append(mean_i)
    qc = torch.cat(qcs, dim=0).unsqueeze(0).to(orig_dtype)
    final_cov = torch.stack(covs, dim=0) if output_final_state else None
    final_mean = torch.stack(means, dim=0) if (output_final_state and subtract_mean) else None
    return qc, final_cov, final_mean


def naive_ccq_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lambda_h: torch.Tensor | float,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    initial_cov_state: torch.Tensor | None = None,
    initial_mean_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    position_offset: int | torch.Tensor = 0,
    subtract_mean: bool = True,
    enable_ccq: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Reference PyTorch implementation of CCQ-GDN."""
    orig_dtype = q.dtype
    if use_qk_l2norm_in_kernel:
        q = _l2norm_ref(q, eps=1e-6)
        k = _l2norm_ref(k, eps=1e-6)

    if enable_ccq:
        q_clean, final_cov, final_mean = naive_ccq_clean(
            q=q,
            k=k,
            lambda_h=lambda_h,
            initial_cov_state=initial_cov_state,
            initial_mean_state=initial_mean_state if subtract_mean else None,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            position_offset=position_offset,
            subtract_mean=subtract_mean,
        )
    else:
        q_clean, final_cov, final_mean = q, None, None

    if cu_seqlens is None:
        o, final_state = naive_recurrent_gated_delta_rule(
            q=q_clean,
            k=k,
            v=v,
            beta=beta,
            g=g,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )
        return o.to(orig_dtype), final_state, final_cov, final_mean

    N = len(cu_seqlens) - 1
    outs, states = [], []
    for i in range(N):
        bos, eos = int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item())
        o_i, s_i = naive_recurrent_gated_delta_rule(
            q=q_clean[:, bos:eos],
            k=k[:, bos:eos],
            v=v[:, bos:eos],
            beta=beta[:, bos:eos],
            g=g[:, bos:eos],
            scale=scale,
            initial_state=None if initial_state is None else initial_state[i:i + 1],
            output_final_state=output_final_state,
        )
        outs.append(o_i)
        if output_final_state:
            states.append(s_i)
    o = torch.cat(outs, dim=1).to(orig_dtype)
    final_state = torch.cat(states, dim=0) if output_final_state else None
    return o, final_state, final_cov, final_mean


def naive_ccq_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lambda_h: torch.Tensor | float,
    g: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    initial_cov_state: torch.Tensor | None = None,
    initial_mean_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    position_offset: int | torch.Tensor = 0,
    subtract_mean: bool = True,
    enable_ccq: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Reference PyTorch implementation of CCQ-GLA."""
    orig_dtype = q.dtype
    if enable_ccq:
        q = _l2norm_ref(q, eps=1e-6)
        k = _l2norm_ref(k, eps=1e-6)
        q_clean, final_cov, final_mean = naive_ccq_clean(
            q=q,
            k=k,
            lambda_h=lambda_h,
            initial_cov_state=initial_cov_state,
            initial_mean_state=initial_mean_state if subtract_mean else None,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            position_offset=position_offset,
            subtract_mean=subtract_mean,
        )
    else:
        q_clean, final_cov, final_mean = q, None, None

    if scale is not None:
        q_scaled = q_clean * (scale * (q_clean.shape[-1] ** 0.5))
    else:
        q_scaled = q_clean

    if cu_seqlens is None:
        o, final_state = naive_recurrent_gla(
            q=q_scaled,
            k=k,
            v=v,
            gk=g,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )
        return o.to(orig_dtype), final_state, final_cov, final_mean

    N = len(cu_seqlens) - 1
    outs, states = [], []
    for i in range(N):
        bos, eos = int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item())
        o_i, s_i = naive_recurrent_gla(
            q=q_scaled[:, bos:eos],
            k=k[:, bos:eos],
            v=v[:, bos:eos],
            gk=g[:, bos:eos],
            initial_state=None if initial_state is None else initial_state[i:i + 1],
            output_final_state=output_final_state,
        )
        outs.append(o_i)
        if output_final_state:
            states.append(s_i)
    o = torch.cat(outs, dim=1).to(orig_dtype)
    final_state = torch.cat(states, dim=0) if output_final_state else None
    return o, final_state, final_cov, final_mean
