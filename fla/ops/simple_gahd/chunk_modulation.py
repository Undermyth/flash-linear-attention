# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Nonlinear query modulation of the simple gated anti-Hebbian delta rule.

The anti-Hebbian state is read with the raw scaled query and the residual is pushed
through a low-rank GELU bottleneck:

.. math::
    d_t = \hat{q}_t - H_t \hat{q}_t, \qquad
    q^*_t = \lambda_t \odot \hat{q}_t + U \operatorname{GeLU}(V d_t), \qquad
    \tilde{q}_t = \alpha_t \hat{q}_t + (1 - \alpha_t) q^*_t

The GELU is the exact ``erf`` form, matching the default of ``torch.nn.functional.gelu``.
Only the residual ``d`` is kept for the backward pass: ``V d_t`` is cheap to recompute,
while ``\hat{q}_t`` and ``\tilde{q}_t`` are large.

The token tile ``BT`` of these kernels is *not* tied to the chunk size of the surrounding
state loops: every token is processed on its own, and the only cross-dimension reductions
(``V d`` and ``U a``) live on the ``R``-sized axis. ``BT`` therefore only sets the register
footprint of a program -- it holds a handful of ``[BT, K]`` fp32 tiles at once -- so the
right value is a property of the GPU, not of the algorithm, and it is autotuned. Note that
a *small* ``BT`` wins by a lot: at ``BT == chunk_size == 64`` and ``K == 128`` the live
tensors of one program alone add up to ~200 KB, which nearly fills a 256 KB register file
and leaves a single program resident per SM.
"""

import torch
import triton
import triton.language as tl

from fla.ops.utils.cache import fla_cache_autotune
from fla.utils import autotune_cache_kwargs, input_guard

# Triton kernels can only read module-level globals declared as `tl.constexpr`.
_INV_SQRT_2 = tl.constexpr(0.7071067811865476)
_INV_SQRT_2PI = tl.constexpr(0.3989422804014327)

# The tile is a pure hardware knob, so it is autotuned over the register footprint of a
# program. 64 is included to keep the tuned value meaningful on very small `K`.
_MODULATION_CONFIGS = [
    triton.Config({'BT': BT}, num_warps=num_warps)
    for BT in [16, 32, 64]
    for num_warps in [2, 4, 8]
]


@triton.jit
def gelu(x):
    return 0.5 * x * (1.0 + tl.erf(x * _INV_SQRT_2))


@triton.jit
def gelu_grad(x):
    return 0.5 * (1.0 + tl.erf(x * _INV_SQRT_2)) + x * tl.exp(-0.5 * x * x) * _INV_SQRT_2PI


@fla_cache_autotune(
    configs=_MODULATION_CONFIGS,
    key=['K', 'R'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def simple_gahd_modulation_fwd_kernel(
    q_hat,
    o_A,
    lamb,
    alpha,
    u_,
    v_,
    d,
    q_tilde,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
):
    i_t, i_bhv = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bhv // HV, i_bhv % HV

    q_hat += (i_b * T * HV + i_hv) * K
    o_A += (i_b * T * HV + i_hv) * K
    lamb += (i_b * T * HV + i_hv) * K
    d += (i_b * T * HV + i_hv) * K
    q_tilde += (i_b * T * HV + i_hv) * K
    alpha += i_b * T * HV + i_hv
    u_ += i_hv * K * R
    v_ += i_hv * R * K

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_r = tl.arange(0, BR)
    m_r = o_r < R
    b_alpha = tl.load(alpha + o_t * HV, mask=m_t, other=0.0).to(tl.float32)

    b_r = tl.zeros([BT, BR], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m = m_t[:, None] & m_k[None, :]
        p_q_hat = q_hat + o_t[:, None] * (HV * K) + o_k[None, :]
        p_o_A = o_A + o_t[:, None] * (HV * K) + o_k[None, :]
        p_d = d + o_t[:, None] * (HV * K) + o_k[None, :]
        # [BR, BK] tile of `v_`
        p_v = v_ + o_r[:, None] * K + o_k[None, :]

        b_q_hat = tl.load(p_q_hat, mask=m, other=0.0).to(tl.float32)
        b_o_A = tl.load(p_o_A, mask=m, other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=m_r[:, None] & m_k[None, :], other=0.0).to(tl.float32)

        b_d = b_q_hat - b_o_A
        tl.store(p_d, b_d.to(p_d.dtype.element_ty), mask=m)
        # [BT, BK] @ [BK, BR]
        b_r = tl.dot(b_d, tl.trans(b_v), b_r)

    b_a = gelu(b_r)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m = m_t[:, None] & m_k[None, :]
        p_q_hat = q_hat + o_t[:, None] * (HV * K) + o_k[None, :]
        p_lamb = lamb + o_t[:, None] * (HV * K) + o_k[None, :]
        p_q_tilde = q_tilde + o_t[:, None] * (HV * K) + o_k[None, :]
        # [BK, BR] tile of `u_`
        p_u = u_ + o_k[:, None] * R + o_r[None, :]

        b_q_hat = tl.load(p_q_hat, mask=m, other=0.0).to(tl.float32)
        b_lamb = tl.load(p_lamb, mask=m, other=0.0).to(tl.float32)
        b_u = tl.load(p_u, mask=m_k[:, None] & m_r[None, :], other=0.0).to(tl.float32)

        b_m = tl.dot(b_a, tl.trans(b_u))
        b_q_star = b_lamb * b_q_hat + b_m
        b_q_tilde = b_alpha[:, None] * b_q_hat + (1.0 - b_alpha[:, None]) * b_q_star
        tl.store(p_q_tilde, b_q_tilde.to(p_q_tilde.dtype.element_ty), mask=m)


@fla_cache_autotune(
    configs=_MODULATION_CONFIGS,
    key=['K', 'R'],
    # `dU_`/`dV_` are the only stateful outputs (fp32 atomics accumulated over all
    # programs). Autotuning replays the kernel, so the accumulators must be zeroed
    # before every replay -- this also covers the final run that produces the result.
    reset_to_zero=['dU_', 'dV_'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def simple_gahd_modulation_bwd_kernel(
    q_hat,
    d,
    lamb,
    alpha,
    u_,
    v_,
    dq_tilde,
    dq_hat,
    do_A,
    dlamb,
    dalpha,
    dU_,
    dV_,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BR: tl.constexpr,
):
    i_t, i_bhv = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bhv // HV, i_bhv % HV

    q_hat += (i_b * T * HV + i_hv) * K
    d += (i_b * T * HV + i_hv) * K
    lamb += (i_b * T * HV + i_hv) * K
    dq_tilde += (i_b * T * HV + i_hv) * K
    dq_hat += (i_b * T * HV + i_hv) * K
    do_A += (i_b * T * HV + i_hv) * K
    dlamb += (i_b * T * HV + i_hv) * K
    alpha += i_b * T * HV + i_hv
    dalpha += i_b * T * HV + i_hv
    u_ += i_hv * K * R
    v_ += i_hv * R * K
    dU_ += i_hv * K * R
    dV_ += i_hv * R * K

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_r = tl.arange(0, BR)
    m_r = o_r < R
    b_alpha = tl.load(alpha + o_t * HV, mask=m_t, other=0.0).to(tl.float32)

    # recompute the low-rank residual projection from the saved residual
    b_r = tl.zeros([BT, BR], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m = m_t[:, None] & m_k[None, :]
        p_d = d + o_t[:, None] * (HV * K) + o_k[None, :]
        p_v = v_ + o_r[:, None] * K + o_k[None, :]
        b_d = tl.load(p_d, mask=m, other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=m_r[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_r = tl.dot(b_d, tl.trans(b_v), b_r)
    b_a = gelu(b_r)
    b_da = gelu_grad(b_r)

    # `dq_star_into_a` is the contraction of `dq_star` with `u_`, before the GELU derivative
    b_dq_star_u = tl.zeros([BT, BR], dtype=tl.float32)
    b_dalpha = tl.zeros([BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m = m_t[:, None] & m_k[None, :]
        p_q_hat = q_hat + o_t[:, None] * (HV * K) + o_k[None, :]
        p_lamb = lamb + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dq_tilde = dq_tilde + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dq_hat = dq_hat + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dlamb = dlamb + o_t[:, None] * (HV * K) + o_k[None, :]
        p_u = u_ + o_k[:, None] * R + o_r[None, :]

        b_q_hat = tl.load(p_q_hat, mask=m, other=0.0).to(tl.float32)
        b_lamb = tl.load(p_lamb, mask=m, other=0.0).to(tl.float32)
        b_dq_tilde = tl.load(p_dq_tilde, mask=m, other=0.0).to(tl.float32)
        b_u = tl.load(p_u, mask=m_k[:, None] & m_r[None, :], other=0.0).to(tl.float32)

        b_q_star = b_lamb * b_q_hat + tl.dot(b_a, tl.trans(b_u))
        b_dq_star = b_dq_tilde * (1.0 - b_alpha[:, None])

        b_dalpha += tl.sum(b_dq_tilde * (b_q_hat - b_q_star), axis=1)
        b_dq_star_u += tl.dot(b_dq_star, b_u)

        b_dq_hat = b_dq_tilde * b_alpha[:, None] + b_dq_star * b_lamb
        b_dlamb = b_dq_star * b_q_hat
        tl.store(p_dq_hat, b_dq_hat.to(p_dq_hat.dtype.element_ty), mask=m)
        tl.store(p_dlamb, b_dlamb.to(p_dlamb.dtype.element_ty), mask=m)

    tl.store(dalpha + o_t * HV, b_dalpha.to(dalpha.dtype.element_ty), mask=m_t)

    # gradient of the GELU input, pushed back through `V` into the query residual
    b_ga = b_dq_star_u * b_da
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        m = m_t[:, None] & m_k[None, :]
        p_d = d + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dq_tilde = dq_tilde + o_t[:, None] * (HV * K) + o_k[None, :]
        p_dq_hat = dq_hat + o_t[:, None] * (HV * K) + o_k[None, :]
        p_do_A = do_A + o_t[:, None] * (HV * K) + o_k[None, :]
        p_v = v_ + o_r[:, None] * K + o_k[None, :]
        p_u = u_ + o_k[:, None] * R + o_r[None, :]
        p_dU_ = dU_ + o_k[:, None] * R + o_r[None, :]
        p_dV_ = dV_ + o_r[:, None] * K + o_k[None, :]

        b_d = tl.load(p_d, mask=m, other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=m_r[:, None] & m_k[None, :], other=0.0).to(tl.float32)
        b_u = tl.load(p_u, mask=m_k[:, None] & m_r[None, :], other=0.0).to(tl.float32)
        b_dq_tilde = tl.load(p_dq_tilde, mask=m, other=0.0).to(tl.float32)
        b_dq_star = b_dq_tilde * (1.0 - b_alpha[:, None])

        # [BT, BR] @ [BR, BK]
        b_pre = tl.dot(b_ga, b_v)
        b_dq_hat = tl.load(p_dq_hat, mask=m, other=0.0).to(tl.float32)
        tl.store(p_dq_hat, (b_dq_hat + b_pre).to(p_dq_hat.dtype.element_ty), mask=m)
        tl.store(p_do_A, (-b_pre).to(p_do_A.dtype.element_ty), mask=m)

        # the parameter gradients are summed over both the batch and the time axis
        b_dU_ = tl.dot(tl.trans(b_dq_star), b_a)
        b_dV_ = tl.dot(tl.trans(b_ga), b_d)
        tl.atomic_add(p_dU_, b_dU_.to(p_dU_.dtype.element_ty), mask=m_k[:, None] & m_r[None, :])
        tl.atomic_add(p_dV_, b_dV_.to(p_dV_.dtype.element_ty), mask=m_r[:, None] & m_k[None, :])


@triton.jit(do_not_specialize=['T'])
def simple_gahd_linear_modulation_fwd_kernel(
    q_hat,
    o_A,
    alpha,
    q_tilde,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_k = tl.program_id(1).to(tl.int64)
    i_bhv = tl.program_id(2).to(tl.int64)
    i_b, i_hv = i_bhv // HV, i_bhv % HV

    base = (i_b * T * HV + i_hv) * K
    q_hat += base
    o_A += base
    q_tilde += base
    alpha += i_b * T * HV + i_hv

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
    m_t = o_t < T
    m_k = o_k < K
    m = m_t[:, None] & m_k[None, :]

    b_alpha = tl.load(alpha + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
    b_q_hat = tl.load(q_hat + o_t[:, None] * (HV * K) + o_k[None, :], mask=m, other=0.0).to(tl.float32)
    b_o_A = tl.load(o_A + o_t[:, None] * (HV * K) + o_k[None, :], mask=m, other=0.0).to(tl.float32)

    b_q_tilde = b_q_hat - (1.0 - b_alpha[:, None]) * b_o_A
    p_q_tilde = q_tilde + o_t[:, None] * (HV * K) + o_k[None, :]
    tl.store(p_q_tilde, b_q_tilde.to(p_q_tilde.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=['T'])
def simple_gahd_linear_modulation_bwd_kernel(
    o_A,
    alpha,
    dq_tilde,
    do_A,
    dalpha,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_bhv = tl.program_id(1).to(tl.int64)
    i_b, i_hv = i_bhv // HV, i_bhv % HV

    base = (i_b * T * HV + i_hv) * K
    o_A += base
    dq_tilde += base
    do_A += base
    alpha += i_b * T * HV + i_hv
    dalpha += i_b * T * HV + i_hv

    o_t = i_t * BT + tl.arange(0, BT).to(tl.int64)
    m_t = o_t < T
    b_alpha = tl.load(alpha + o_t * HV, mask=m_t, other=0.0).to(tl.float32)
    b_neg_step = -(1.0 - b_alpha[:, None])

    b_dalpha = tl.zeros([BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK).to(tl.int64)
        m_k = o_k < K
        m = m_t[:, None] & m_k[None, :]
        offs = o_t[:, None] * (HV * K) + o_k[None, :]

        b_o_A = tl.load(o_A + offs, mask=m, other=0.0).to(tl.float32)
        b_dq_tilde = tl.load(dq_tilde + offs, mask=m, other=0.0).to(tl.float32)

        p_do_A = do_A + offs
        tl.store(p_do_A, (b_neg_step * b_dq_tilde).to(p_do_A.dtype.element_ty), mask=m)
        b_dalpha += tl.sum(b_dq_tilde * b_o_A, axis=1)

    p_dalpha = dalpha + o_t * HV
    tl.store(p_dalpha, b_dalpha.to(p_dalpha.dtype.element_ty), mask=m_t)


@input_guard
def simple_gahd_linear_modulation_fwd(
    q_hat: torch.Tensor,
    o_A: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    B, T, HV, K = q_hat.shape
    BT = 64
    BK = min(triton.next_power_of_2(K), 128)
    q_tilde = torch.empty_like(q_hat)

    simple_gahd_linear_modulation_fwd_kernel[(triton.cdiv(T, BT), triton.cdiv(K, BK), B * HV)](
        q_hat=q_hat,
        o_A=o_A,
        alpha=alpha,
        q_tilde=q_tilde,
        T=T,
        HV=HV,
        K=K,
        BT=BT,
        BK=BK,
    )
    return q_tilde


@input_guard
def simple_gahd_linear_modulation_bwd(
    o_A: torch.Tensor,
    alpha: torch.Tensor,
    dq_tilde: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, HV, K = o_A.shape
    BT = 64
    BK = min(triton.next_power_of_2(K), 128)
    do_A = torch.empty(B, T, HV, K, dtype=o_A.dtype, device=o_A.device)
    dalpha = torch.empty(B, T, HV, dtype=torch.float, device=o_A.device)

    simple_gahd_linear_modulation_bwd_kernel[(triton.cdiv(T, BT), B * HV)](
        o_A=o_A,
        alpha=alpha,
        dq_tilde=dq_tilde,
        do_A=do_A,
        dalpha=dalpha,
        T=T,
        HV=HV,
        K=K,
        BT=BT,
        BK=BK,
    )
    return do_A, dalpha


@input_guard
def simple_gahd_modulation_fwd(
    q_hat: torch.Tensor,
    o_A: torch.Tensor,
    lamb: torch.Tensor,
    alpha: torch.Tensor,
    u_: torch.Tensor,
    v_: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, HV, K = q_hat.shape
    R = v_.shape[1]
    BK = min(triton.next_power_of_2(K), 128)
    BR = max(triton.next_power_of_2(R), 16)

    d = torch.empty_like(q_hat)
    q_tilde = torch.empty_like(q_hat)

    simple_gahd_modulation_fwd_kernel[lambda meta: (triton.cdiv(T, meta['BT']), B * HV)](
        q_hat=q_hat,
        o_A=o_A,
        lamb=lamb,
        alpha=alpha,
        u_=u_,
        v_=v_,
        d=d,
        q_tilde=q_tilde,
        T=T,
        HV=HV,
        K=K,
        R=R,
        BK=BK,
        BR=BR,
    )
    return q_tilde, d


@input_guard
def simple_gahd_modulation_bwd(
    q_hat: torch.Tensor,
    d: torch.Tensor,
    lamb: torch.Tensor,
    alpha: torch.Tensor,
    u_: torch.Tensor,
    v_: torch.Tensor,
    dq_tilde: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, HV, K = q_hat.shape
    R = v_.shape[1]
    BK = min(triton.next_power_of_2(K), 128)
    BR = max(triton.next_power_of_2(R), 16)

    # `do_A` is narrowed to the state-loop dtype by the caller and `dlamb` to the dtype of
    # `lamb`, so there is nothing to gain from materialising them in fp32 (that used to
    # cost two extra fp32 round trips over `[B, T, HV, K]`).
    dq_hat = torch.empty(B, T, HV, K, dtype=torch.float, device=q_hat.device)
    do_A = torch.empty(B, T, HV, K, dtype=q_hat.dtype, device=q_hat.device)
    dlamb = torch.empty(B, T, HV, K, dtype=lamb.dtype, device=q_hat.device)
    dalpha = torch.empty(B, T, HV, dtype=torch.float, device=q_hat.device)
    dU_ = torch.zeros_like(u_, dtype=torch.float)
    dV_ = torch.zeros_like(v_, dtype=torch.float)

    simple_gahd_modulation_bwd_kernel[lambda meta: (triton.cdiv(T, meta['BT']), B * HV)](
        q_hat=q_hat,
        d=d,
        lamb=lamb,
        alpha=alpha,
        u_=u_,
        v_=v_,
        dq_tilde=dq_tilde,
        dq_hat=dq_hat,
        do_A=do_A,
        dlamb=dlamb,
        dalpha=dalpha,
        dU_=dU_,
        dV_=dV_,
        T=T,
        HV=HV,
        K=K,
        R=R,
        BK=BK,
        BR=BR,
    )
    return dq_hat, do_A, dlamb, dalpha, dU_, dV_
