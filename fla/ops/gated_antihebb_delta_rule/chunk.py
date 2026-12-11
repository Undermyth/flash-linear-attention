# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
r"""Chunked gated anti-Hebbian delta rule."""

import torch

from fla.backends import dispatch
from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
from fla.ops.gated_antihebb_delta_rule.chunk_bwd import chunk_gahd_bwd
from fla.ops.gated_antihebb_delta_rule.chunk_fwd import chunk_gahd_fwd
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard


class ChunkGAHDFunction(torch.autograd.Function):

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
        cu_seqlens_cpu: torch.LongTensor,
        chunk_size: int,
        disable_recompute: bool,
        return_intermediate_states: bool,
    ):
        q_rstd, k_rstd = None, None
        if use_qk_l2norm_in_kernel:
            q, q_rstd = l2norm_fwd(q)
            k, k_rstd = l2norm_fwd(k)

        # The beta sigmoid is *not* applied here: the prep kernels already load the raw
        # logits into registers and apply `sigmoid` there, so materialising the activated
        # gates first would cost two extra full-size passes (in fp32, no less).
        bk_raw, bv_raw = bk, bv

        if cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(
                cu_seqlens,
                chunk_size,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
        else:
            chunk_indices = None

        g_input = g
        initial_state = (h0, s0) if h0 is not None else None

        (o, g_cumsum, A_H, A_S, Akk, q_hat, d, q_tilde, v_new, k_tilde,
         v_tilde, w, u, qg, kg, h_H, h_S, ht_H, ht_S) = chunk_gahd_fwd(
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
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_gate_in_kernel=use_gate_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
            A_log=A_log,
            dt_bias=dt_bias,
            disable_recompute=disable_recompute,
            return_intermediate_states=return_intermediate_states,
        )

        if return_intermediate_states:
            return o.type_as(q), ht_H, ht_S, (h_H, h_S)

        ctx.save_for_backward(
            q, q_rstd, k, k_rstd, v, g_cumsum, g_input,
            bk_raw, bv_raw, lamb, alpha, u_, v_, A_log, dt_bias,
            k_tilde, v_tilde, q_hat, d, q_tilde, v_new,
            A_H, A_S, Akk, h_H, h_S, w, u, qg, kg, h0, s0, chunk_indices,
        )
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_size = chunk_size
        ctx.scale = scale
        ctx.lower_bound = lower_bound
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        # the two final states are returned flat: autograd does not attach a grad_fn to
        # the elements of a nested container, so a tuple would silently cut their gradient
        return o.type_as(q), ht_H, ht_S

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht_H: torch.Tensor, dht_S: torch.Tensor):
        (q, q_rstd, k, k_rstd, v, g_cumsum, g_input,
         bk_raw, bv_raw, lamb, alpha, u_, v_, A_log, dt_bias,
         k_tilde, v_tilde, q_hat, d, q_tilde, v_new,
         A_H, A_S, Akk, h_H, h_S, w, u, qg, kg, h0, s0, chunk_indices) = ctx.saved_tensors

        # the activated gates are not saved: when `bk`/`bv` are logits,
        # the prep kernel re-applies the sigmoid, so `dbk`/`dbv` are w.r.t. the raw inputs
        (dq, dk, dv, dbk, dbv, dg, dalpha, dlamb,
         dh0, ds0, dU_, dV_, dA, dbias) = chunk_gahd_bwd(
            q=q,
            k=k,
            v=v,
            g=g_input,
            g_cumsum=g_cumsum,
            bk=bk_raw,
            bv=bv_raw,
            lamb=lamb,
            alpha=alpha,
            u_=u_,
            v_=v_,
            k_tilde=k_tilde,
            v_tilde=v_tilde,
            q_hat=q_hat,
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
            lower_bound=ctx.lower_bound,
            cu_seqlens=ctx.cu_seqlens,
            chunk_size=ctx.chunk_size,
            chunk_indices=chunk_indices,
            A_log=A_log,
            dt_bias=dt_bias,
        )

        if ctx.use_qk_l2norm_in_kernel:
            dq = l2norm_bwd(q, q_rstd, dq)
            dk = l2norm_bwd(k, k_rstd, dk)

        return (
            dq.to(q), dk.to(k), dv.to(v), dg.to(g_input), dbk.to(bk_raw), dbv.to(bv_raw),
            dlamb.to(lamb), dalpha.to(alpha), dU_.to(u_), dV_.to(v_),
            dA, dbias, None, dh0, ds0, None, None, None, None, None,
            None, None, None, None, None,
        )


@torch.compiler.disable
@dispatch
def chunk_gahd(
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
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_size: int = 64,
    disable_recompute: bool = False,
    return_intermediate_states: bool = False,
    **kwargs,
):
    r"""Chunked gated anti-Hebbian delta rule.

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
            Key gate logits of shape ``[B, T, HV, K]``.
        bv (torch.Tensor):
            Value gate logits of shape ``[B, T, HV, V]``.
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
            Initial states ``(H0, S0)`` of shapes ``[B, HV, K, K]`` and
            ``[B, HV, K, V]``. Default: `None`.
        output_final_state (bool, Optional):
            Whether to return the final states. Default: `False`.
        use_qk_l2norm_in_kernel (bool, Optional):
            Whether to L2-normalize ``q`` and ``k`` before gating. Default: `False`.
        use_gate_in_kernel (bool, Optional):
            Whether ``g`` is the raw gate input activated in the kernel, rather than
            the (pre-cumsum) log decay. Default: `False`.
        use_beta_sigmoid_in_kernel (bool, Optional):
            Whether ``bk``/``bv`` are logits to be activated with a sigmoid.
            Default: `False`.
        lower_bound (float, Optional):
            Lower bound of the Mamba2-style gate, only used when
            ``use_gate_in_kernel=True``. Default: `None`.
        cu_seqlens (torch.LongTensor, Optional):
            Cumulative sequence lengths of shape ``[N+1]`` for variable-length
            inputs. Default: `None`.
        chunk_size (int, Optional):
            Chunk size, either 32 or 64. Default: 64.
        disable_recompute (bool, Optional):
            Whether to keep the chunk states and the intra-chunk matrices for the
            backward pass instead of recomputing them there. Default: `False`.
        return_intermediate_states (bool, Optional):
            Whether to return the per-chunk states. Default: `False`.

    Returns:
        o (torch.Tensor):
            Output of shape ``[B, T, HV, V]``.
        final_state (tuple[torch.Tensor, torch.Tensor]):
            Final states ``(H_T, S_T)`` of shapes ``[B, HV, K, K]`` and
            ``[B, HV, K, V]``.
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

    if chunk_size not in (32, 64):
        raise ValueError(f"`chunk_size` must be either 32 or 64 for GAHD, got {chunk_size}.")

    if lower_bound is not None and use_gate_in_kernel:
        if not (-5 <= lower_bound < 0):
            raise ValueError(f"`lower_bound` must be in the safe range [-5, 0), got {lower_bound}.")

    B, T, H, K = q.shape
    HV = v.shape[2]
    assert q.shape == k.shape, f"q and k must have the same shape, got q={q.shape} vs k={k.shape}"
    assert K <= 256, f"Currently we only support key headdim <=256 for GAHD, got {K}."
    assert HV % H == 0, (
        f"For GVA, num_v_heads (HV={HV}) must be evenly divisible by num_qk_heads (H={H}), "
        f"but got HV % H = {HV % H}"
    )
    assert g.shape == (B, T, HV, K), f"g must have shape [B, T, HV, K]={[B, T, HV, K]}, got {list(g.shape)}"
    assert bk.shape == (B, T, HV, K), f"bk must have shape [B, T, HV, K]={[B, T, HV, K]}, got {list(bk.shape)}"
    assert bv.shape == (B, T, HV, v.shape[-1]), \
        f"bv must have shape [B, T, HV, V]={[B, T, HV, v.shape[-1]]}, got {list(bv.shape)}"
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

    # the two states are passed as separate arguments rather than one tuple: autograd only
    # tracks tensors, so a tuple would silently drop the gradient w.r.t. the initial states
    h0, s0 = (None, None) if initial_state is None else initial_state
    out = ChunkGAHDFunction.apply(
        q, k, v, g, bk, bv, lamb, alpha, u_, v_, A_log, dt_bias, scale,
        h0, s0, output_final_state, use_qk_l2norm_in_kernel, use_gate_in_kernel,
        use_beta_sigmoid_in_kernel, lower_bound, cu_seqlens, cu_seqlens_cpu, chunk_size,
        disable_recompute, return_intermediate_states,
    )
    if return_intermediate_states:
        assert not torch.is_grad_enabled(), "return_intermediate_states requires gradients to be disabled"
        return out[0], (out[1], out[2]), out[3]
    return out[0], (out[1], out[2])
