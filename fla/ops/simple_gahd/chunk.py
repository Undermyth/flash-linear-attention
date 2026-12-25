# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Chunked simple gated anti-Hebbian delta rule."""

import torch

from fla.backends import dispatch
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.common.gate import fused_beta_sigmoid_bwd, fused_beta_sigmoid_fwd
from fla.ops.simple_gahd.chunk_bwd import chunk_simple_gahd_bwd
from fla.ops.simple_gahd.chunk_fwd import chunk_simple_gahd_fwd
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


class ChunkSimpleGAHDFunction(torch.autograd.Function):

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
        lamb: torch.Tensor | None,
        alpha: torch.Tensor,
        u_: torch.Tensor | None,
        v_: torch.Tensor | None,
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
        safe_gate: bool,
        lower_bound: float | None,
        state_v_first: bool,
        cu_seqlens: torch.LongTensor | None,
        cu_seqlens_cpu: torch.LongTensor | None,
        chunk_size: int,
        disable_recompute: bool,
        return_intermediate_states: bool,
        use_modulation: bool,
    ):
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        beta_h_raw = beta_h
        beta_s_raw = beta_s
        if use_beta_sigmoid_in_kernel:
            beta_s = fused_beta_sigmoid_fwd(x=beta_s_raw, scale=1.0)

        chunk_indices = None
        if cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )

        g_h_input = g_h
        g_s_input = g_s
        initial_state = (h0, s0) if h0 is not None else None

        (
            o, g_h_cumsum, g_s_cumsum, A_H, A_S, Akk,
            q_hat, k_hv, v_h, d, q_tilde, v_new,
            w, u, qg, kg, h_H, h_S, ht_H, ht_S,
        ) = chunk_simple_gahd_fwd(
            q=q,
            k=k,
            v=v,
            g_h=g_h_input,
            g_s=g_s_input,
            beta_h=beta_h_raw,
            beta_s=beta_s,
            lamb=lamb,
            alpha=alpha,
            u_=u_,
            v_=v_,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            A_log_h=A_log_h,
            dt_bias_h=dt_bias_h,
            A_log_s=A_log_s,
            dt_bias_s=dt_bias_s,
            disable_recompute=disable_recompute,
            return_intermediate_states=return_intermediate_states,
            use_modulation=use_modulation,
        )

        if return_intermediate_states:
            return o.type_as(v), ht_H, ht_S, h_H, h_S

        ctx.save_for_backward(
            q, q_rstd, k, k_rstd, v,
            g_h_cumsum, g_s_cumsum, g_h_input, g_s_input,
            beta_h_raw, beta_s_raw, beta_s,
            lamb, alpha, u_, v_,
            A_log_h, dt_bias_h, A_log_s, dt_bias_s,
            q_hat, k_hv, v_h, d, q_tilde, v_new,
            A_H, A_S, Akk, h_H, h_S, w, u, qg, kg,
            h0, s0, chunk_indices,
        )
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_size = chunk_size
        ctx.scale = scale
        ctx.safe_gate = safe_gate
        ctx.lower_bound = lower_bound
        ctx.state_v_first = state_v_first
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.use_modulation = use_modulation
        # return final states flat so autograd tracks gradients for both tensors
        return o.type_as(v), ht_H, ht_S

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht_H: torch.Tensor | None, dht_S: torch.Tensor | None):
        (
            q, q_rstd, k, k_rstd, v,
            g_h_cumsum, g_s_cumsum, g_h_input, g_s_input,
            beta_h_raw, beta_s_raw, beta_s,
            lamb, alpha, u_, v_,
            A_log_h, dt_bias_h, A_log_s, dt_bias_s,
            q_hat, k_hv, v_h, d, q_tilde, v_new,
            A_H, A_S, Akk, h_H, h_S, w, u, qg, kg,
            h0, s0, chunk_indices,
        ) = ctx.saved_tensors

        (
            dq, dk, dv, dg_h, dg_s, db_h, db_s, dlamb, dalpha,
            dh0, ds0, dU_, dV_, dA_h, dbias_h, dA_s, dbias_s,
        ) = chunk_simple_gahd_bwd(
            q=q,
            k=k,
            v=v,
            g_h=g_h_input,
            g_s=g_s_input,
            g_h_cumsum=g_h_cumsum,
            g_s_cumsum=g_s_cumsum,
            beta_h=beta_h_raw,
            beta_s=beta_s,
            lamb=lamb,
            alpha=alpha,
            u_=u_,
            v_=v_,
            q_hat=q_hat,
            k_hv=k_hv,
            v_h=v_h,
            d=d,
            q_tilde=q_tilde,
            v_new=v_new,
            do=do,
            dht=(dht_H, dht_S),
            initial_state=(h0, s0) if h0 is not None else None,
            A_H=A_H,
            A_S=A_S,
            Akk=Akk,
            h_H=h_H,
            h_S=h_S,
            w=w,
            u=u,
            qg=qg,
            kg=kg,
            scale=ctx.scale,
            use_gate_in_kernel=ctx.use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=ctx.use_beta_sigmoid_in_kernel,
            safe_gate=ctx.safe_gate,
            lower_bound=ctx.lower_bound,
            state_v_first=ctx.state_v_first,
            cu_seqlens=ctx.cu_seqlens,
            chunk_size=ctx.chunk_size,
            chunk_indices=chunk_indices,
            A_log_h=A_log_h,
            dt_bias_h=dt_bias_h,
            A_log_s=A_log_s,
            dt_bias_s=dt_bias_s,
            use_modulation=ctx.use_modulation,
        )

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)
        if ctx.use_beta_sigmoid_in_kernel:
            db_s = fused_beta_sigmoid_bwd(x=beta_s_raw, dy=db_s, scale=1.0)

        return (
            dq.to(q), dk.to(k), dv.to(v), dg_h.to(g_h_input), dg_s.to(g_s_input),
            db_h.to(beta_h_raw), db_s.to(beta_s_raw),
            dlamb.to(lamb) if dlamb is not None else None,
            dalpha.to(alpha),
            dU_.to(u_) if dU_ is not None else None,
            dV_.to(v_) if dV_ is not None else None,
            dA_h, dbias_h, dA_s, dbias_s,
            None, dh0, ds0, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


@torch.compiler.disable
@dispatch
def chunk_simple_gahd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_h: torch.Tensor,
    g_s: torch.Tensor,
    beta_h: torch.Tensor,
    beta_s: torch.Tensor,
    lamb: torch.Tensor | None = None,
    alpha: torch.Tensor | None = None,
    u_: torch.Tensor | None = None,
    v_: torch.Tensor | None = None,
    scale: float | None = None,
    initial_state: tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_size: int = 64,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    A_log_h: torch.Tensor | None = None,
    dt_bias_h: torch.Tensor | None = None,
    A_log_s: torch.Tensor | None = None,
    dt_bias_s: torch.Tensor | None = None,
    use_modulation: bool = True,
    **kwargs,
):
    r"""Chunked simple gated anti-Hebbian delta rule.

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
        lamb (torch.Tensor, Optional):
            Query skip weight of shape ``[B, T, HV, K]``. Required when ``use_modulation=True``.
        alpha (torch.Tensor):
            Raw-query mixing weight of shape ``[B, T, HV]``.
        u_ (torch.Tensor, Optional):
            Low-rank read-out of shape ``[HV, K, R]``. Required when ``use_modulation=True``.
        v_ (torch.Tensor, Optional):
            Low-rank write-in of shape ``[HV, R, K]``. Required when ``use_modulation=True``.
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
        safe_gate (bool, Optional):
            Whether to enable M=16 TensorCore acceleration in Stage 2 for gates bounded in ``[lower_bound, 0)``.
            With ``use_gate_in_kernel=True``, requires ``lower_bound``. Default: `False`.
        lower_bound (float, Optional):
            Lower bound in log space for both stages' forget gates when ``use_gate_in_kernel=True``.
            Must lie in ``[-5, 0)``. Default: `None`.
        state_v_first (bool, Optional):
            Whether ``initial_state``, ``final_state``, and intermediate states use value-first layout
            instead of the default key-first layout. Default: `False`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape ``[N+1]`` for variable-length inputs. Default: `None`.
        cu_seqlens_cpu (torch.LongTensor, Optional):
            Optional CPU mirror of ``cu_seqlens`` to avoid host-device syncs. Default: `None`.
        chunk_size (int, Optional):
            Chunk size, either 32 or 64. Default: 64.
        disable_recompute (bool, Optional):
            Whether to keep intermediate chunk states and WY factors for backward instead of recomputing.
            Default: `False`.
        return_intermediate_states (bool, Optional):
            Whether to return per-chunk entry states ``(h_H, h_S)`` as a third output. Requires gradients
            to be disabled and ``disable_recompute=False``. Default: `False`.
        A_log_h (torch.Tensor, Optional):
            Stage 1 gate scale parameter of shape ``[HV]`` for ``use_gate_in_kernel=True``. Default: `None`.
        dt_bias_h (torch.Tensor, Optional):
            Stage 1 gate bias parameter of shape ``[HV * K]`` for ``use_gate_in_kernel=True``. Default: `None`.
        A_log_s (torch.Tensor, Optional):
            Stage 2 gate scale parameter of shape ``[HV]`` for ``use_gate_in_kernel=True``. Default: `None`.
        dt_bias_s (torch.Tensor, Optional):
            Stage 2 gate bias parameter of shape ``[HV * K]`` for ``use_gate_in_kernel=True``. Default: `None`.
        use_modulation (bool, Optional):
            Whether to apply per-channel query scaling and low-rank nonlinear modulation.
            When `False`, uses linear anti-Hebbian readout ``q_hat - (1 - alpha) * H_t q_hat``.
            Default: `True`.

    Returns:
        - Normal mode (``return_intermediate_states=False``): ``(o, (H_T, S_T))``.
        - Intermediate-state mode (``return_intermediate_states=True``): ``(o, (H_T, S_T), (h_H, h_S))``.
    """
    if return_intermediate_states:
        assert not torch.is_grad_enabled(), "return_intermediate_states requires gradients to be disabled"
        assert disable_recompute is False, "return_intermediate_states must be used with disable_recompute=False"

    assert q.ndim == 4, f"q must be 4D [B, T, H, K], got shape {tuple(q.shape)}"
    assert v.ndim == 4, f"v must be 4D [B, T, HV, V], got shape {tuple(v.shape)}"
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    assert q.shape == k.shape, f"q and k must have the same shape, got q={q.shape} vs k={k.shape}"
    assert v.shape[:2] == (B, T), f"v must have leading shape {(B, T)}, got {tuple(v.shape[:2])}"
    assert K <= 256, f"Currently we only support key headdim <=256 for simple GAHD, got {K}."
    assert V <= 256, f"Currently we only support value headdim <=256 for simple GAHD, got {V}."
    assert HV % H == 0, (
        f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by num_qk_heads (H={H}), "
        f"but got HV % H = {HV % H}"
    )
    assert g_h.shape == (B, T, HV, K), f"g_h must have shape {(B, T, HV, K)}, got {tuple(g_h.shape)}"
    assert g_s.shape == (B, T, HV, K), f"g_s must have shape {(B, T, HV, K)}, got {tuple(g_s.shape)}"
    assert beta_h.shape == (B, T, HV), f"beta_h must have shape {(B, T, HV)}, got {tuple(beta_h.shape)}"
    assert beta_s.shape == (B, T, HV), f"beta_s must have shape {(B, T, HV)}, got {tuple(beta_s.shape)}"
    assert alpha is not None and alpha.shape == (B, T, HV), (
        f"alpha must have shape {(B, T, HV)}, got {None if alpha is None else tuple(alpha.shape)}"
    )
    if use_modulation:
        assert lamb is not None and lamb.shape == (B, T, HV, K), (
            f"lamb must have shape {(B, T, HV, K)}, got {None if lamb is None else tuple(lamb.shape)}"
        )
        assert u_ is not None and v_ is not None, "u_ and v_ must be provided when use_modulation=True"
        R = u_.shape[-1]
        assert u_.shape == (HV, K, R), f"u_ must have shape {(HV, K, R)}, got {tuple(u_.shape)}"
        assert v_.shape == (HV, R, K), f"v_ must have shape {(HV, R, K)}, got {tuple(v_.shape)}"
    else:
        lamb, u_, v_ = None, None, None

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

    if chunk_size not in (32, 64):
        raise ValueError(f"`chunk_size` must be either 32 or 64 for simple GAHD, got {chunk_size}.")

    if safe_gate and use_gate_in_kernel and lower_bound is None:
        raise ValueError("`lower_bound` must be specified when `safe_gate=True` and `use_gate_in_kernel=True`.")
    if lower_bound is not None and use_gate_in_kernel:
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")

    if not use_gate_in_kernel:
        A_log_h, dt_bias_h, A_log_s, dt_bias_s = None, None, None, None

    if scale is None:
        scale = K ** -0.5

    h0, s0 = (None, None) if initial_state is None else initial_state
    out = ChunkSimpleGAHDFunction.apply(
        q, k, v, g_h, g_s, beta_h, beta_s, lamb, alpha, u_, v_,
        A_log_h, dt_bias_h, A_log_s, dt_bias_s,
        scale, h0, s0, output_final_state,
        use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel,
        safe_gate, lower_bound, state_v_first,
        cu_seqlens, cu_seqlens_cpu, chunk_size, disable_recompute, return_intermediate_states,
        use_modulation,
    )
    if return_intermediate_states:
        return out[0], (out[1], out[2]), (out[3], out[4])
    return out[0], (out[1], out[2])
