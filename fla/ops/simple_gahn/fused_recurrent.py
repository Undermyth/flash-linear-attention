# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Recurrent pass of the simple gated anti-Hebbian rule.

The token-at-a-time inference counterpart of ``chunk_simple_gahn``, replaying both
states and returning the same final states so chunk prefill and recurrent decode
chain over one sequence. Forward only.

1. ``simple_gahn_fused_recurrent_fwd_h_kernel`` replays Stage 1 (the anti-Hebbian
   state ``H`` with independent decay ``g_h`` and scalar input gate ``beta_h``),
   reads ``o_A = H_t q_hat_t``, and writes ``q_hat`` (plus expanded/normalized
   ``k_hv`` when needed by Stage 2).
2. ``simple_gahn_modulation_fwd`` transforms ``o_A`` into ``q_tilde_t``.
3. ``simple_gahn_fused_recurrent_fwd_s_kernel`` replays Stage 2 (the Hebbian
   memory ``S`` with independent decay ``g_s`` and scalar input gate ``beta_s``
   folded into the value load).
"""

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.simple_gahn.chunk_modulation import simple_gahn_modulation_fwd
from fla.ops.utils.op import exp
from fla.ops.utils.softplus import softplus
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'HAS_A': lambda args: args['A_log'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def simple_gahn_fused_recurrent_fwd_h_kernel(
    q,
    k,
    g,
    beta_h,
    A_log,
    dt_bias,
    o,
    q_hat,
    k_hv,
    h0,
    ht,
    cu_seqlens,
    lower_bound,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BI: tl.constexpr,
    BK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_BETA_SIGMOID: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    STORE_K_HV: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    # `b_h` holds `[BI, BK]` (row = output axis `o_i`, col = decayed key axis `o_k`) so
    # the full key contraction stays inside each program with no cross-program reduction.
    NI = tl.cdiv(K, BI)
    i_i, i_nh = pid % NI, pid // NI
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        T = tl.cast(T, tl.int64)
        bos = i_n * T

    o_i = i_i * BI + tl.arange(0, BI).to(tl.int64)
    o_k = tl.arange(0, BK).to(tl.int64)
    m_i = o_i < K
    m_k = o_k < K

    p_q = q + (bos * H + i_h) * K
    p_k = k + (bos * H + i_h) * K
    p_g = g + (bos * HV + i_hv) * K
    p_beta = beta_h + bos * HV + i_hv
    p_o = o + (bos * HV + i_hv) * K
    p_q_hat = q_hat + (bos * HV + i_hv) * K
    if STORE_K_HV:
        p_k_hv = k_hv + (bos * HV + i_hv) * K

    b_h = tl.zeros([BI, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0 = h0 + i_nh * K * K + o_i[:, None] * K + o_k[None, :]
        else:
            p_h0 = h0 + i_nh * K * K + o_k[None, :] * K + o_i[:, None]
        b_h += tl.load(p_h0, mask=m_i[:, None] & m_k[None, :], other=0.0).to(tl.float32)

    if USE_GATE_IN_KERNEL:
        b_A = exp(tl.load(A_log + i_hv).to(tl.float32)) if HAS_A else 1.0
        if HAS_BIAS:
            b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=m_k, other=0.0).to(tl.float32)

    for _ in range(0, T):
        b_q = tl.load(p_q + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_g = tl.load(p_g + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_beta = tl.load(p_beta).to(tl.float32)
        if USE_BETA_SIGMOID:
            b_beta = tl.sigmoid(b_beta)

        b_rstd_q, b_rstd_k = 1.0, 1.0
        if USE_QK_L2NORM_IN_KERNEL:
            b_rstd_q = 1.0 / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_rstd_k = 1.0 / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)

        # round once so Stage 1 and Stage 2 observe identical quantized q_hat and k_hv
        b_q_hat = (b_q * (b_rstd_q * scale)).to(p_q_hat.dtype.element_ty).to(tl.float32)
        b_k_norm = (b_k * b_rstd_k).to(k.dtype.element_ty).to(tl.float32)

        if USE_GATE_IN_KERNEL:
            if HAS_BIAS:
                b_g = b_g + b_bias
            if USE_LOWER_BOUND:
                b_g = lower_bound * tl.sigmoid(b_A * b_g)
            else:
                b_g = -b_A * softplus(b_g)

        b_h *= exp(b_g)[None, :]
        b_k_i = (tl.load(p_k + o_i, mask=m_i, other=0.0).to(tl.float32) * b_rstd_k).to(k.dtype.element_ty).to(tl.float32)
        b_h += (b_beta * b_k_i)[:, None] * b_k_norm[None, :]

        b_o = tl.sum(b_h * b_q_hat[None, :], 1)
        tl.store(p_o + o_i, b_o.to(p_o.dtype.element_ty), mask=m_i)

        b_q_hat_i = tl.load(p_q + o_i, mask=m_i, other=0.0).to(tl.float32) * (b_rstd_q * scale)
        tl.store(p_q_hat + o_i, b_q_hat_i.to(p_q_hat.dtype.element_ty), mask=m_i)
        if STORE_K_HV:
            tl.store(p_k_hv + o_i, b_k_i.to(p_k_hv.dtype.element_ty), mask=m_i)

        p_q += H * K
        p_k += H * K
        p_g += HV * K
        p_beta += HV
        p_o += HV * K
        p_q_hat += HV * K
        if STORE_K_HV:
            p_k_hv += HV * K

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = ht + i_nh * K * K + o_i[:, None] * K + o_k[None, :]
        else:
            p_ht = ht + i_nh * K * K + o_k[None, :] * K + o_i[:, None]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=m_i[:, None] & m_k[None, :])


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
    'HAS_A': lambda args: args['A_log'] is not None,
    'HAS_BIAS': lambda args: args['dt_bias'] is not None,
    'USE_LOWER_BOUND': lambda args: args['lower_bound'] is not None,
})
@triton.jit(do_not_specialize=['T'])
def simple_gahn_fused_recurrent_fwd_s_kernel(
    q,
    k,
    v,
    beta_s,
    g,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    cu_seqlens,
    lower_bound,
    T,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_BETA_SIGMOID: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    # `b_h` holds `[BK, BV]` (row = decayed key axis `o_k`, col = value/output axis `o_v`)
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, pid // NV
    i_n, i_hv = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        T = tl.cast(T, tl.int64)
        bos = i_n * T

    o_k = tl.arange(0, BK).to(tl.int64)
    o_v = i_v * BV + tl.arange(0, BV).to(tl.int64)
    m_k = o_k < K
    m_v = o_v < V

    p_q = q + (bos * HV + i_hv) * K
    p_k = k + (bos * HV + i_hv) * K
    p_g = g + (bos * HV + i_hv) * K
    p_v = v + (bos * HV + i_hv) * V
    p_beta = beta_s + bos * HV + i_hv
    p_o = o + (bos * HV + i_hv) * V

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        if STATE_V_FIRST:
            p_h0 = h0 + i_nh * V * K + o_v[None, :] * K + o_k[:, None]
        else:
            p_h0 = h0 + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        b_h += tl.load(p_h0, mask=m_k[:, None] & m_v[None, :], other=0.0).to(tl.float32)

    if USE_GATE_IN_KERNEL:
        b_A = exp(tl.load(A_log + i_hv).to(tl.float32)) if HAS_A else 1.0
        if HAS_BIAS:
            b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=m_k, other=0.0).to(tl.float32)

    for _ in range(0, T):
        b_q = tl.load(p_q + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_v = tl.load(p_v + o_v, mask=m_v, other=0.0).to(tl.float32)
        b_beta = tl.load(p_beta).to(tl.float32)
        b_g = tl.load(p_g + o_k, mask=m_k, other=0.0).to(tl.float32)

        if USE_BETA_SIGMOID:
            b_beta = tl.sigmoid(b_beta)
        b_v = b_v * b_beta

        if USE_GATE_IN_KERNEL:
            if HAS_BIAS:
                b_g = b_g + b_bias
            if USE_LOWER_BOUND:
                b_g = lower_bound * tl.sigmoid(b_A * b_g)
            else:
                b_g = -b_A * softplus(b_g)

        b_h *= exp(b_g)[:, None]
        b_h += b_k[:, None] * b_v[None, :]

        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o + o_v, b_o.to(p_o.dtype.element_ty), mask=m_v)

        p_q += HV * K
        p_k += HV * K
        p_g += HV * K
        p_v += HV * V
        p_beta += HV
        p_o += HV * V

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = ht + i_nh * V * K + o_v[None, :] * K + o_k[:, None]
        else:
            p_ht = ht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])


@dispatch
def fused_recurrent_simple_gahn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_h: torch.Tensor,
    g_s: torch.Tensor,
    beta_h: torch.Tensor,
    beta_s: torch.Tensor,
    lamb: torch.Tensor,
    alpha: torch.Tensor,
    u_: torch.Tensor,
    v_: torch.Tensor,
    A_log_h: torch.Tensor | None = None,
    dt_bias_h: torch.Tensor | None = None,
    A_log_s: torch.Tensor | None = None,
    dt_bias_s: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    if scale is None:
        scale = K ** -0.5

    h0, s0 = (None, None) if initial_state is None else initial_state

    o_A = torch.empty(B, T, HV, K, dtype=q.dtype, device=q.device)
    q_hat = torch.empty(B, T, HV, K, dtype=q.dtype, device=q.device)
    store_k_hv = (HV > H) or use_qk_l2norm_in_kernel
    k_hv = torch.empty(B, T, HV, K, dtype=k.dtype, device=k.device) if store_k_hv else k
    ht = q.new_empty(N, HV, K, K, dtype=torch.float32) if output_final_state else None

    BI = min(triton.next_power_of_2(K), 32)
    BK = triton.next_power_of_2(K)
    simple_gahn_fused_recurrent_fwd_h_kernel[(triton.cdiv(K, BI) * N * HV,)](
        q=q,
        k=k,
        g=g_h,
        beta_h=beta_h,
        A_log=A_log_h,
        dt_bias=dt_bias_h,
        o=o_A,
        q_hat=q_hat,
        k_hv=k_hv,
        h0=h0,
        ht=ht,
        cu_seqlens=cu_seqlens,
        lower_bound=lower_bound,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        BI=BI,
        BK=BK,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        USE_GATE_IN_KERNEL=use_gate_in_kernel,
        USE_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
        STATE_V_FIRST=state_v_first,
        STORE_K_HV=store_k_hv,
        num_warps=2,
        num_stages=3,
    )

    q_tilde, _ = simple_gahn_modulation_fwd(
        q_hat=q_hat,
        o_A=o_A,
        lamb=lamb,
        alpha=alpha,
        u_=u_,
        v_=v_,
    )

    o = torch.empty_like(v)
    BV = min(triton.next_power_of_2(V), 32)
    s_shape = (N, HV, V, K) if state_v_first else (N, HV, K, V)
    st = q.new_empty(*s_shape, dtype=torch.float32) if output_final_state else None
    simple_gahn_fused_recurrent_fwd_s_kernel[(triton.cdiv(V, BV) * N * HV,)](
        q=q_tilde,
        k=k_hv,
        v=v,
        beta_s=beta_s,
        g=g_s,
        A_log=A_log_s,
        dt_bias=dt_bias_s,
        o=o,
        h0=s0,
        ht=st,
        cu_seqlens=cu_seqlens,
        lower_bound=lower_bound,
        T=T,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        USE_GATE_IN_KERNEL=use_gate_in_kernel,
        USE_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
        STATE_V_FIRST=state_v_first,
        num_warps=4,
        num_stages=3,
    )
    return o, ht, st


class FusedRecurrentSimpleGAHNFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g_h: torch.Tensor,
        g_s: torch.Tensor,
        beta_h: torch.Tensor,
        beta_s: torch.Tensor,
        lamb: torch.Tensor,
        alpha: torch.Tensor,
        u_: torch.Tensor,
        v_: torch.Tensor,
        A_log_h: torch.Tensor | None,
        dt_bias_h: torch.Tensor | None,
        A_log_s: torch.Tensor | None,
        dt_bias_s: torch.Tensor | None,
        scale: float,
        h0: torch.Tensor | None,
        s0: torch.Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
        use_gate_in_kernel: bool,
        use_beta_sigmoid_in_kernel: bool,
        lower_bound: float | None,
        state_v_first: bool,
        cu_seqlens: torch.LongTensor | None,
    ):
        o, ht, st = fused_recurrent_simple_gahn_fwd(
            q=q,
            k=k,
            v=v,
            g_h=g_h,
            g_s=g_s,
            beta_h=beta_h,
            beta_s=beta_s,
            lamb=lamb,
            alpha=alpha,
            u_=u_,
            v_=v_,
            A_log_h=A_log_h,
            dt_bias_h=dt_bias_h,
            A_log_s=A_log_s,
            dt_bias_s=dt_bias_s,
            scale=scale,
            initial_state=(h0, s0) if h0 is not None else None,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            lower_bound=lower_bound,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
        )
        return o, ht, st

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor | None, dst: torch.Tensor | None):
        raise NotImplementedError(
            "The backward pass of `fused_recurrent_simple_gahn` is not implemented: `dg` needs the "
            "per-token states materialized. Use `chunk_simple_gahn` for training.",
        )


@torch.compiler.disable
@dispatch
def fused_recurrent_simple_gahn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_h: torch.Tensor,
    g_s: torch.Tensor,
    beta_h: torch.Tensor,
    beta_s: torch.Tensor,
    lamb: torch.Tensor,
    alpha: torch.Tensor,
    u_: torch.Tensor,
    v_: torch.Tensor,
    scale: float | None = None,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    A_log_h: torch.Tensor | None = None,
    dt_bias_h: torch.Tensor | None = None,
    A_log_s: torch.Tensor | None = None,
    dt_bias_s: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, tuple[torch.Tensor | None, torch.Tensor | None]]:
    r"""Recurrent simple gated anti-Hebbian rule.

    The inference counterpart of ``chunk_simple_gahn`` with matching arguments and final
    states, so chunk prefill and recurrent decode chain over one sequence. Forward only.

    Args:
        q (torch.Tensor):
            Queries of shape ``[B, T, H, K]``.
        k (torch.Tensor):
            Keys of shape ``[B, T, H, K]``.
        v (torch.Tensor):
            Values of shape ``[B, T, HV, V]``. ``HV`` must be divisible by ``H``.
        g_h (torch.Tensor):
            Decay gate (log space, or raw input when ``use_gate_in_kernel=True``) for Stage 1,
            of shape ``[B, T, HV, K]``.
        g_s (torch.Tensor):
            Decay gate (log space, or raw input when ``use_gate_in_kernel=True``) for Stage 2,
            of shape ``[B, T, HV, K]``.
        beta_h (torch.Tensor):
            Scalar input gate (or raw logits when ``use_beta_sigmoid_in_kernel=True``) for Stage 1,
            of shape ``[B, T, HV]``.
        beta_s (torch.Tensor):
            Scalar input gate (or raw logits when ``use_beta_sigmoid_in_kernel=True``) for Stage 2,
            of shape ``[B, T, HV]``.
        lamb (torch.Tensor):
            Query skip weight of shape ``[B, T, HV, K]``.
        alpha (torch.Tensor):
            Raw-query mixing weight of shape ``[B, T, HV]``.
        u_ (torch.Tensor):
            Low-rank read-out of shape ``[HV, K, R]``.
        v_ (torch.Tensor):
            Low-rank write-in of shape ``[HV, R, K]``.
        scale (float, Optional):
            Scale factor applied to ``q`` before Stage 1. Default: ``1 / sqrt(K)``.
        initial_state (tuple[torch.Tensor, torch.Tensor], Optional):
            Initial states ``(H0, S0)`` in ``float32``. Key-first (``[N, HV, K, K]``, ``[N, HV, K, V]``)
            when ``state_v_first=False``, or value-first (``[N, HV, K, K]``, ``[N, HV, V, K]``)
            when ``state_v_first=True``. Default: `None`.
        output_final_state (bool, Optional):
            Whether to return the final states ``(H_T, S_T)``. Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to L2-normalize ``q`` and ``k`` inside the kernel. Default: `False`.
        use_gate_in_kernel (bool, Optional):
            Whether ``g_h``/``g_s`` are raw inputs activated with Mamba2-style gating inside the kernel.
            Default: `False`.
        use_beta_sigmoid_in_kernel (bool, Optional):
            Whether ``beta_h``/``beta_s`` are raw logits activated with a sigmoid inside the kernel.
            Default: `False`.
        lower_bound (float, Optional):
            Lower bound in log space for both stages' forget gates when ``use_gate_in_kernel=True``.
            Must lie in ``[-5, 0)``. Default: `None`.
        state_v_first (bool, Optional):
            Whether ``initial_state`` and ``final_state`` use value-first layout instead of the default
            key-first layout. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape ``[N+1]`` for variable-length inputs. Default: `None`.
        A_log_h (torch.Tensor, Optional):
            Stage 1 gate scale parameter of shape ``[HV]`` for ``use_gate_in_kernel=True``. Default: `None`.
        dt_bias_h (torch.Tensor, Optional):
            Stage 1 gate bias parameter of shape ``[HV * K]`` for ``use_gate_in_kernel=True``. Default: `None`.
        A_log_s (torch.Tensor, Optional):
            Stage 2 gate scale parameter of shape ``[HV]`` for ``use_gate_in_kernel=True``. Default: `None`.
        dt_bias_s (torch.Tensor, Optional):
            Stage 2 gate bias parameter of shape ``[HV * K]`` for ``use_gate_in_kernel=True``. Default: `None`.

    Returns:
        o (torch.Tensor):
            Output of shape ``[B, T, HV, V]``.
        final_state (tuple[torch.Tensor | None, torch.Tensor | None]):
            Final states ``(H_T, S_T)`` in ``float32`` matching ``state_v_first`` if ``output_final_state``
            else ``(None, None)``.
    """
    assert q.ndim == 4, f"q must be 4D [B, T, H, K], got shape {tuple(q.shape)}"
    assert v.ndim == 4, f"v must be 4D [B, T, HV, V], got shape {tuple(v.shape)}"
    assert u_.ndim == 3, f"u_ must be 3D [HV, K, R], got shape {tuple(u_.shape)}"
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    R = u_.shape[-1]
    assert q.shape == k.shape, f"q and k must have the same shape, got q={q.shape} vs k={k.shape}"
    assert v.shape[:2] == (B, T), f"v must have leading shape {(B, T)}, got {tuple(v.shape[:2])}"
    assert K <= 256, f"Currently we only support key headdim <=256 for simple GAHN, got {K}."
    assert V <= 256, f"Currently we only support value headdim <=256 for simple GAHN, got {V}."
    assert HV % H == 0, (
        f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by num_qk_heads (H={H}), "
        f"but got HV % H = {HV % H}"
    )
    assert g_h.shape == (B, T, HV, K), f"g_h must have shape {(B, T, HV, K)}, got {tuple(g_h.shape)}"
    assert g_s.shape == (B, T, HV, K), f"g_s must have shape {(B, T, HV, K)}, got {tuple(g_s.shape)}"
    assert beta_h.shape == (B, T, HV), f"beta_h must have shape {(B, T, HV)}, got {tuple(beta_h.shape)}"
    assert beta_s.shape == (B, T, HV), f"beta_s must have shape {(B, T, HV)}, got {tuple(beta_s.shape)}"
    assert lamb.shape == (B, T, HV, K), f"lamb must have shape {(B, T, HV, K)}, got {tuple(lamb.shape)}"
    assert alpha.shape == (B, T, HV), f"alpha must have shape {(B, T, HV)}, got {tuple(alpha.shape)}"
    assert u_.shape == (HV, K, R), f"u_ must have shape {(HV, K, R)}, got {tuple(u_.shape)}"
    assert v_.shape == (HV, R, K), f"v_ must have shape {(HV, R, K)}, got {tuple(v_.shape)}"

    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`. "
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state[0].shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state[0].shape[0]}.",
            )
    if initial_state is not None:
        assert isinstance(initial_state, tuple) and len(initial_state) == 2, (
            "`initial_state` must be a tuple of (H0, S0)."
        )
        assert all(x.dtype == torch.float32 for x in initial_state), "initial_state must be in float32."
        N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
        expected_s_shape = (N, HV, V, K) if state_v_first else (N, HV, K, V)
        assert initial_state[0].shape == (N, HV, K, K), (
            f"H0 must have shape {(N, HV, K, K)}, got {tuple(initial_state[0].shape)}"
        )
        assert initial_state[1].shape == expected_s_shape, (
            f"S0 must have shape {expected_s_shape} for state_v_first={state_v_first}, "
            f"got {tuple(initial_state[1].shape)}"
        )

    if lower_bound is not None and use_gate_in_kernel:
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")

    if not use_gate_in_kernel:
        A_log_h, dt_bias_h, A_log_s, dt_bias_s = None, None, None, None

    if scale is None:
        scale = K ** -0.5

    h0, s0 = (None, None) if initial_state is None else initial_state
    o, ht, st = FusedRecurrentSimpleGAHNFunction.apply(
        q, k, v, g_h, g_s, beta_h, beta_s, lamb, alpha, u_, v_,
        A_log_h, dt_bias_h, A_log_s, dt_bias_s,
        scale, h0, s0, output_final_state,
        use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel,
        lower_bound, state_v_first, cu_seqlens,
    )
    return o, (ht, st)
