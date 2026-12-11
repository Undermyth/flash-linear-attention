# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Recurrent pass of the gated anti-Hebbian delta rule.

The token-at-a-time counterpart of ``chunk_gahd``: the two state machines are replayed one
token at a time, with the low-rank query modulation in between, and the same final states
so that a chunk forward and a recurrent forward chain over one sequence.

1. ``gahd_fused_recurrent_fwd_h_kernel`` replays the anti-Hebbian state ``H`` and reads it
   with the raw query, giving ``o_A = H_t q_hat_t``. It also writes the gated query and key
   the two later stages read.
2. ``gahd_modulation_fwd`` turns ``o_A`` into ``q_tilde_t``. The modulation acts per token,
   so it has no recurrent form and the chunk kernel is reused as is.
3. ``gahd_fused_recurrent_fwd_s_kernel`` replays the Hebbian state ``S`` as a delta rule:
   the decayed state is read to decorrelate the write, and the readout of ``S_t`` follows
   the write.

Unlike the chunk pass there is no preparation kernel: ``q_hat`` and ``k_tilde`` are the rows
the ``H`` kernel loads anyway, so it stores them instead of letting a separate pass re-read
``q``/``k``/``bk``, and the gated value is folded into the ``S`` kernel's streaming load.
That keeps a decode step at three launches.

The two loops do not share a program. ``q_tilde_t`` contracts the whole key dimension, so a
program that owns only a block of ``H`` -- the only way to keep a ``K x K`` state resident
for ``K <= 256`` -- cannot finish the modulation on its own, and holding both states of one
head in one program exceeds the register budget well before ``K = 256``.

There is no backward pass: ``dg`` needs the per-token states materialized, so training goes
through ``chunk_gahd``.
"""

import torch
import triton
import triton.language as tl

from fla.backends import dispatch
from fla.ops.gated_antihebb_delta_rule.chunk_modulation import gahd_modulation_fwd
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
def gahd_fused_recurrent_fwd_h_kernel(
    q,
    k,
    bk,
    g,
    A_log,
    dt_bias,
    o,
    q_hat,
    k_tilde,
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
):
    pid = tl.program_id(0).to(tl.int64)
    # `H` is read as `o_A[i] = sum_j H[i, j] q_hat[j]`, so the tiles are blocks of `i` and
    # the whole key axis stays inside the program; every readout element is then final here.
    # Splitting the key axis instead would need a cross-program reduction of `[BT, K]` rows.
    NI = tl.cdiv(K, BI)
    i_i, i_nh = pid % NI, pid // NI
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T

    o_i = i_i * BI + tl.arange(0, BI)
    o_k = tl.arange(0, BK)
    m_i = o_i < K
    m_k = o_k < K

    p_q = q + (bos * H + i_h) * K
    p_k = k + (bos * H + i_h) * K
    p_bk = bk + (bos * HV + i_hv) * K
    p_g = g + (bos * HV + i_hv) * K
    p_o = o + (bos * HV + i_hv) * K
    p_q_hat = q_hat + (bos * HV + i_hv) * K
    p_k_tilde = k_tilde + (bos * HV + i_hv) * K

    b_h = tl.zeros([BI, BK], dtype=tl.float32)
    if USE_INITIAL_STATE:
        p_h0 = h0 + i_nh * K * K + o_i[:, None] * K + o_k[None, :]
        b_h += tl.load(p_h0, mask=m_i[:, None] & m_k[None, :], other=0.0).to(tl.float32)

    if USE_GATE_IN_KERNEL:
        b_A = exp(tl.load(A_log + i_hv).to(tl.float32)) if HAS_A else 1.0
        if HAS_BIAS:
            b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=m_k, other=0.0).to(tl.float32)

    for _ in range(0, T):
        b_q = tl.load(p_q + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_bk = tl.load(p_bk + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_g = tl.load(p_g + o_k, mask=m_k, other=0.0).to(tl.float32)

        # the norms reduce over the whole head dimension, so the reciprocal is one scalar
        b_rstd_q, b_rstd_k = 1.0, 1.0
        if USE_QK_L2NORM_IN_KERNEL:
            b_rstd_q = 1.0 / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_rstd_k = 1.0 / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)

        # the gated query and key are rounded once, so the state update, the readout and the
        # stored rows all see the value the later stages read back from memory
        b_q_hat = (b_q * (b_rstd_q * scale)).to(p_q_hat.dtype.element_ty).to(tl.float32)
        b_kt = b_k * (b_rstd_k * (tl.sigmoid(b_bk) if USE_BETA_SIGMOID else b_bk))
        b_kt = b_kt.to(p_k_tilde.dtype.element_ty).to(tl.float32)

        if USE_GATE_IN_KERNEL:
            if HAS_BIAS:
                b_g = b_g + b_bias
            if USE_LOWER_BOUND:
                b_g = lower_bound * tl.sigmoid(b_A * b_g)
            else:
                b_g = -b_A * softplus(b_g)

        # [BI, BK], the decay acts on the key axis only; the gated key is this state's key
        # *and* its value
        b_h *= exp(b_g)[None, :]
        b_kt_i = tl.load(p_k + o_i, mask=m_i, other=0.0).to(tl.float32)
        b_bk_i = tl.load(p_bk + o_i, mask=m_i, other=0.0).to(tl.float32)
        b_kt_i = b_kt_i * (b_rstd_k * (tl.sigmoid(b_bk_i) if USE_BETA_SIGMOID else b_bk_i))
        b_kt_i = b_kt_i.to(p_k_tilde.dtype.element_ty).to(tl.float32)
        b_h += b_kt_i[:, None] * b_kt[None, :]

        # [BI], a contraction over the whole key axis, all of which this program holds
        b_o = tl.sum(b_h * b_q_hat[None, :], 1)
        tl.store(p_o + o_i, b_o.to(p_o.dtype.element_ty), mask=m_i)

        # the same rows the readout consumed, written out for the two later stages
        b_q_hat_i = tl.load(p_q + o_i, mask=m_i, other=0.0).to(tl.float32) * (b_rstd_q * scale)
        tl.store(p_q_hat + o_i, b_q_hat_i.to(p_q_hat.dtype.element_ty), mask=m_i)
        tl.store(p_k_tilde + o_i, b_kt_i.to(p_k_tilde.dtype.element_ty), mask=m_i)

        p_q += H * K
        p_k += H * K
        p_bk += HV * K
        p_g += HV * K
        p_o += HV * K
        p_q_hat += HV * K
        p_k_tilde += HV * K

    if STORE_FINAL_STATE:
        p_ht = ht + i_nh * K * K + o_i[:, None] * K + o_k[None, :]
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
def gahd_fused_recurrent_fwd_s_kernel(
    q,
    k,
    v,
    bv,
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
):
    pid = tl.program_id(0).to(tl.int64)
    # `S` is read as `o[v] = sum_k q_tilde[k] S[k, v]` and decorrelated as
    # `v_new[v] = v_tilde[v] - sum_k k_tilde[k] S[k, v]`: both contract the whole key axis,
    # so the tiles are blocks of the value axis and every column of `S` evolves inside the
    # program that owns it.
    NV = tl.cdiv(V, BV)
    i_v, i_nh = pid % NV, pid // NV
    i_n, i_hv = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos, eos = i_n * T, i_n * T + T

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V

    p_q = q + (bos * HV + i_hv) * K
    p_k = k + (bos * HV + i_hv) * K
    p_g = g + (bos * HV + i_hv) * K
    p_v = v + (bos * HV + i_hv) * V
    p_bv = bv + (bos * HV + i_hv) * V
    p_o = o + (bos * HV + i_hv) * V

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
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
        b_bv = tl.load(p_bv + o_v, mask=m_v, other=0.0).to(tl.float32)
        b_g = tl.load(p_g + o_k, mask=m_k, other=0.0).to(tl.float32)

        # the gated value is folded into the load: this state is its only consumer
        b_v = b_v * (tl.sigmoid(b_bv) if USE_BETA_SIGMOID else b_bv)

        if USE_GATE_IN_KERNEL:
            if HAS_BIAS:
                b_g = b_g + b_bias
            if USE_LOWER_BOUND:
                b_g = lower_bound * tl.sigmoid(b_A * b_g)
            else:
                b_g = -b_A * softplus(b_g)

        # [BK, BV], the decay acts on the key axis only
        b_h *= exp(b_g)[:, None]
        # the delta rule reads the decayed state before it writes, so the decorrelation
        # never needs a neighbour's value block
        b_v_new = b_v - tl.sum(b_h * b_k[:, None], 0)
        b_h += b_k[:, None] * b_v_new[None, :]

        # [BV]
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o + o_v, b_o.to(p_o.dtype.element_ty), mask=m_v)

        p_q += HV * K
        p_k += HV * K
        p_g += HV * K
        p_v += HV * V
        p_bv += HV * V
        p_o += HV * V

    if STORE_FINAL_STATE:
        p_ht = ht + i_nh * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=m_k[:, None] & m_v[None, :])


@dispatch
def fused_recurrent_gahd_fwd(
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
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    if scale is None:
        scale = K ** -0.5

    h0, s0 = (None, None) if initial_state is None else initial_state

    o_A = torch.empty(B, T, HV, K, dtype=q.dtype, device=q.device)
    q_hat = torch.empty(B, T, HV, K, dtype=q.dtype, device=q.device)
    k_tilde = torch.empty(B, T, HV, K, dtype=k.dtype, device=k.device)
    ht = q.new_empty(N, HV, K, K, dtype=torch.float) if output_final_state else None

    BI, BK = min(triton.next_power_of_2(K), 32), triton.next_power_of_2(K)
    gahd_fused_recurrent_fwd_h_kernel[(triton.cdiv(K, BI) * N * HV,)](
        q=q,
        k=k,
        bk=bk,
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
        o=o_A,
        q_hat=q_hat,
        k_tilde=k_tilde,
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
        num_warps=2,
        num_stages=3,
    )

    q_tilde, _ = gahd_modulation_fwd(
        q_hat=q_hat,
        o_A=o_A,
        lamb=lamb,
        alpha=alpha,
        u_=u_,
        v_=v_,
    )

    o = torch.empty_like(v)
    BV = min(triton.next_power_of_2(V), 32)
    st = q.new_empty(N, HV, K, V, dtype=torch.float) if output_final_state else None
    gahd_fused_recurrent_fwd_s_kernel[(triton.cdiv(V, BV) * N * HV,)](
        q=q_tilde,
        k=k_tilde,
        v=v,
        bv=bv,
        g=g,
        A_log=A_log,
        dt_bias=dt_bias,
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
        num_warps=4,
        num_stages=3,
    )
    return o, ht, st


class FusedRecurrentGAHDFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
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
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        h0: torch.Tensor,
        s0: torch.Tensor,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
        use_gate_in_kernel: bool,
        use_beta_sigmoid_in_kernel: bool,
        lower_bound: float,
        cu_seqlens: torch.LongTensor,
    ):
        o, ht, st = fused_recurrent_gahd_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            bk=bk,
            bv=bv,
            lamb=lamb,
            alpha=alpha,
            u_=u_,
            v_=v_,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=(h0, s0) if h0 is not None else None,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
        )
        # the two states stay flat here: autograd attaches no grad_fn to the elements of a
        # nested container, so a tuple would silently drop a future `dht`/`dst`
        return o, ht, st

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor, dst: torch.Tensor):
        raise NotImplementedError(
            "The backward pass of `fused_recurrent_gahd` is not implemented: `dg` needs the "
            "per-token states materialized. Use `chunk_gahd` for training.",
        )


@torch.compiler.disable
@input_guard
def fused_recurrent_gahd(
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
    scale: float = None,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    lower_bound: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | tuple[None, None]]:
    r"""Recurrent gated anti-Hebbian delta rule.

    The inference counterpart of ``chunk_gahd``, with the same arguments and the same
    final states, so a chunk forward and a recurrent forward chain over one sequence.
    Forward only.

    Args:
        q (torch.Tensor):
            Queries of shape ``[B, T, H, K]``.
        k (torch.Tensor):
            Keys of shape ``[B, T, H, K]``.
        v (torch.Tensor):
            Values of shape ``[B, T, HV, V]``.
        g (torch.Tensor):
            Log decay of shape ``[B, T, HV, K]``.
        bk (torch.Tensor):
            Key gate of shape ``[B, T, HV, K]``.
        bv (torch.Tensor):
            Value gate of shape ``[B, T, HV, V]``.
        lamb (torch.Tensor):
            Query skip weight of shape ``[B, T, HV, K]``.
        alpha (torch.Tensor):
            Raw-query mixing weight of shape ``[B, T, HV]``.
        u_ (torch.Tensor):
            Anti-Hebbian read-out of shape ``[HV, K, R]``.
        v_ (torch.Tensor):
            Anti-Hebbian write-in of shape ``[HV, R, K]``.
        scale (float, Optional):
            Scale of the query. Default: ``K ** -0.5``.
        initial_state (tuple[torch.Tensor, torch.Tensor], Optional):
            Initial states ``(H0, S0)`` of shapes ``[N, HV, K, K]`` and
            ``[N, HV, K, V]``. Default: `None`.
        output_final_state (bool, Optional):
            Whether to return the final states. Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to L2-normalize ``q`` and ``k`` before gating. Default: `False`.
        use_gate_in_kernel (bool, Optional):
            Whether ``g`` is the raw gate input activated in the kernel, rather than
            the log decay. Default: `False`.
        use_beta_sigmoid_in_kernel (bool, Optional):
            Whether ``bk``/``bv`` are logits to be activated with a sigmoid.
            Default: `False`.
        lower_bound (float, Optional):
            Lower bound of the Mamba2-style gate, only used when
            ``use_gate_in_kernel=True``. Default: `None`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape ``[N+1]`` for variable-length
            inputs. Default: `None`.

    Returns:
        o (torch.Tensor):
            Output of shape ``[B, T, HV, V]``.
        final_state (tuple[torch.Tensor, torch.Tensor]):
            Final states ``(H_T, S_T)`` of shapes ``[N, HV, K, K]`` and
            ``[N, HV, K, V]``, both ``None`` unless ``output_final_state``.
    """
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing.",
            )
        if initial_state is not None and initial_state[0].shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state[0].shape[0]}.",
            )
    if initial_state is not None:
        assert isinstance(initial_state, tuple) and len(initial_state) == 2, \
            "`initial_state` must be a tuple of the anti-Hebbian state and the Hebbian state."
        assert all(x.dtype == torch.float32 for x in initial_state), "initial_state must be in float32."

    if lower_bound is not None and use_gate_in_kernel:
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")

    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    assert q.shape == k.shape, f"q and k must have the same shape, got q={q.shape} vs k={k.shape}"
    assert K <= 256, f"Currently we only support key headdim <=256 for GAHD, got {K}."
    assert V <= 256, f"Currently we only support value headdim <=256 for GAHD, got {V}."
    assert HV % H == 0, (
        f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by num_qk_heads (H={H}), "
        f"but got HV % H = {HV % H}"
    )
    assert g.shape == (B, T, HV, K), f"g must have shape [B, T, HV, K]={[B, T, HV, K]}, got {list(g.shape)}"
    assert bk.shape == (B, T, HV, K), f"bk must have shape [B, T, HV, K]={[B, T, HV, K]}, got {list(bk.shape)}"
    assert bv.shape == (B, T, HV, V), f"bv must have shape [B, T, HV, V]={[B, T, HV, V]}, got {list(bv.shape)}"
    assert lamb.shape == (B, T, HV, K), \
        f"lamb must have shape [B, T, HV, K]={[B, T, HV, K]}, got {list(lamb.shape)}"
    assert alpha.shape == (B, T, HV), f"alpha must have shape [B, T, HV]={[B, T, HV]}, got {list(alpha.shape)}"
    assert u_.shape == (HV, K, u_.shape[-1]), f"u_ must have shape [HV, K, R], got {list(u_.shape)}"
    assert v_.shape == (HV, u_.shape[-1], K), f"v_ must have shape [HV, R, K], got {list(v_.shape)}"

    A_log, dt_bias = None, None
    if use_gate_in_kernel:
        A_log, dt_bias = kwargs.get("A_log"), kwargs.get("dt_bias")

    if scale is None:
        scale = K ** -0.5

    h0, s0 = (None, None) if initial_state is None else initial_state
    o, ht, st = FusedRecurrentGAHDFunction.apply(
        q, k, v, g, bk, bv, lamb, alpha, u_, v_, A_log, dt_bias, scale,
        h0, s0, output_final_state, use_qk_l2norm_in_kernel, use_gate_in_kernel,
        use_beta_sigmoid_in_kernel, lower_bound, cu_seqlens,
    )
    return o, (ht, st)
