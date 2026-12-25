# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.modules import FusedRMSNormGated, ShortConvolution
from fla.ops.simple_gahd import chunk_simple_gahd, fused_recurrent_simple_gahd

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


class SimpleGatedAntiHebbDeltaAttention(nn.Module):
    r"""Simple Gated Anti-Hebbian Delta Attention layer.

    Replays an anti-Hebbian self-correlation state ``H`` to modulate the query and a
    KDA-style delta memory ``S`` to produce the output. Unlike
    :class:`GatedAntiHebbDeltaAttention`, both stages use scalar input gates
    (``beta_h``, ``beta_s``) and independent per-dimension forget gates (``g_h``, ``g_s``),
    with a unified ``state_v_first`` state layout and native GVA / ``expand_v`` support.

    Forget gates use Mamba2-style parameterization inside the kernel, and ``q``/``k``
    L2 normalization and beta sigmoids are fused inside the kernel as well.

    Args:
        hidden_size (int, Optional):
            The hidden size of the input. Default: 2048.
        expand_v (float, Optional):
            Expansion ratio for the value head dimension. Default: 1.0.
        head_dim (int, Optional):
            Key head dimension ``K``. Default: 128.
        num_heads (int, Optional):
            Number of query/key heads ``H``. Default: 16.
        num_v_heads (int | None, Optional):
            Number of value heads ``HV``; equals ``num_heads`` when `None`.
            Must be divisible by ``num_heads`` for GVA. Default: `None`.
        mode (str, Optional):
            Which kernel to use: ``chunk`` or ``fused_recurrent``. Default: ``chunk``.
        use_short_conv (bool, Optional):
            Whether to use short convolutions on ``q``, ``k``, and ``v``. Default: `True`.
        conv_size (int, Optional):
            Kernel size of the short convolution. Default: 4.
        conv_bias (bool, Optional):
            Whether the short convolution has a bias. Default: `False`.
        antihebb_rank (int, Optional):
            Rank ``R`` of the low-rank query modulation. Default: 32.
        use_modulation (bool, Optional):
            Whether to apply per-channel query scaling (``lambda_proj``) and low-rank
            nonlinear modulation (``u``, ``v``, GeLU). When `False`, uses linear
            anti-Hebbian readout ``q_hat - (1 - alpha) * H_t q_hat`` without
            ``lambda_proj``, ``u``, or ``v``, and adds a bias initialized to
            ``log(9)`` to ``alpha_proj`` so the initial step size is ``0.1``.
            Default: `True`.
        safe_gate (bool, Optional):
            Whether to enable M=16 TensorCore acceleration in Stage 2 for gates bounded
            in ``[lower_bound, 0)``. Requires ``lower_bound``. Default: `False`.
        lower_bound (float | None, Optional):
            Lower bound in log space for both stages' forget gates, in ``[-5, 0)``.
            Default: `None`.
        state_v_first (bool, Optional):
            Whether both recurrent states use value-first layout instead of the default
            key-first layout. Default: `False`.
        layer_idx (int | None, Optional):
            Index of the layer in the model cache. Default: `None`.
        norm_eps (float, Optional):
            Epsilon value of the output normalization layer. Default: 1e-5.
        disable_recompute (bool, Optional):
            Whether to carry intermediate chunk states and WY factors into backward
            instead of recomputing them. Default: `False`.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: float = 1.0,
        head_dim: int = 128,
        num_heads: int = 16,
        num_v_heads: int | None = None,
        mode: str = "chunk",
        use_short_conv: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        antihebb_rank: int = 32,
        use_modulation: bool = True,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        state_v_first: bool = False,
        layer_idx: int | None = None,
        norm_eps: float = 1e-5,
        disable_recompute: bool = False,
        **kwargs,
    ) -> SimpleGatedAntiHebbDeltaAttention:
        super().__init__()

        self.mode = mode
        self.hidden_size = hidden_size
        self.expand_v = expand_v
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads if num_v_heads is not None else num_heads
        self.antihebb_rank = antihebb_rank
        self.use_modulation = use_modulation
        self.safe_gate = safe_gate
        self.lower_bound = lower_bound
        self.state_v_first = state_v_first
        self.layer_idx = layer_idx
        self.disable_recompute = disable_recompute

        self.head_k_dim = head_dim
        self.head_v_dim = int(self.head_dim * self.expand_v)
        self.key_dim = int(self.num_heads * self.head_k_dim)
        self.value_dim = int(self.num_v_heads * self.head_v_dim)
        self.gate_dim = int(self.num_v_heads * self.head_k_dim)

        if not math.isclose(self.num_v_heads * self.head_dim * expand_v, self.value_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by "
                f"num_v_heads * head_dim={self.num_v_heads * self.head_dim}. "
                f"Resulting value_dim would be {self.num_v_heads * self.head_dim * expand_v}.",
            )
        if not math.isclose(head_dim * expand_v, self.head_v_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by head_dim={head_dim}. "
                f"Resulting head_v_dim would be {head_dim * expand_v}, which is invalid for FusedRMSNormGated.",
            )
        if self.num_v_heads < self.num_heads or self.num_v_heads % self.num_heads != 0:
            raise ValueError(
                f"num_v_heads={self.num_v_heads} must be >= and divisible by num_heads={self.num_heads}.",
            )
        if safe_gate and lower_bound is None:
            raise ValueError("`lower_bound` must be specified when `safe_gate=True`.")
        assert mode in ["chunk", "fused_recurrent"], f"Not supported mode `{mode}`."

        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim, bias=False)

        if use_short_conv:
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )

        # independent low-rank forget-gate projections (bias-free to match KDA)
        self.fh_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_k_dim, bias=False),
            nn.Linear(self.head_k_dim, self.gate_dim, bias=False),
        )
        self.fs_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_k_dim, bias=False),
            nn.Linear(self.head_k_dim, self.gate_dim, bias=False),
        )

        # independent scalar input-gate projections (raw logits activated in kernel)
        self.bh_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)
        self.bs_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)

        self.A_log_h = self._init_A_log(safe_gate)
        self.A_log_s = self._init_A_log(safe_gate)
        self.dt_bias_h = self._init_dt_bias()
        self.dt_bias_s = self._init_dt_bias()

        # query modulation parameters at value-head count HV
        self.alpha_proj = nn.Linear(hidden_size, self.num_v_heads, bias=not use_modulation)
        if use_modulation:
            self.lambda_proj = nn.Sequential(
                nn.Linear(hidden_size, self.head_k_dim, bias=False),
                nn.Linear(self.head_k_dim, self.gate_dim, bias=True),
            )
            self.u = nn.Parameter(torch.empty(self.num_v_heads, self.head_k_dim, antihebb_rank))
            self.v = nn.Parameter(torch.empty(self.num_v_heads, antihebb_rank, self.head_k_dim))
            nn.init.xavier_uniform_(self.u)
            nn.init.xavier_uniform_(self.v)
        else:
            # initialize alpha ≈ 0.9 so the linear anti-Hebbian step size (1 - alpha) starts near 0.1
            nn.init.constant_(self.alpha_proj.bias, math.log(9.0))

        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.value_dim, bias=True),
        )
        self.o_norm = FusedRMSNormGated(self.head_v_dim, activation="sigmoid", eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def _init_A_log(self, safe_gate: bool) -> nn.Parameter:
        if safe_gate:
            param = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        else:
            param = nn.Parameter(torch.log(torch.empty(self.num_v_heads, dtype=torch.float32).uniform_(1, 16)))
        param._no_weight_decay = True
        return param

    def _init_dt_bias(self) -> nn.Parameter:
        dt = torch.exp(
            torch.rand(self.gate_dim, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        param = nn.Parameter(inv_dt)
        param._no_weight_decay = True
        return param

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        batch_size, q_len, _ = hidden_states.shape
        if torch.is_grad_enabled():
            mode = "chunk"
        elif q_len <= 64 and not self.training:
            mode = "fused_recurrent"
        else:
            mode = self.mode
        if self.training:
            assert mode == "chunk", "Only chunk mode is supported in training."

        last_state = get_layer_cache(self, past_key_values)

        cu_seqlens = kwargs.get("cu_seqlens")
        hidden_states, indices, cu_seqlens = unpad_hidden_states(hidden_states, cu_seqlens, attention_mask, q_len)

        if self.use_short_conv:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state["conv_state"]
            q, conv_state_q = self.q_conv1d(
                x=self.q_proj(hidden_states),
                cache=conv_state_q,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            k, conv_state_k = self.k_conv1d(
                x=self.k_proj(hidden_states),
                cache=conv_state_k,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
            v, conv_state_v = self.v_conv1d(
                x=self.v_proj(hidden_states),
                cache=conv_state_v,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
            )
        else:
            q = F.silu(self.q_proj(hidden_states))
            k = F.silu(self.k_proj(hidden_states))
            v = F.silu(self.v_proj(hidden_states))

        g_h = self.fh_proj(hidden_states)
        g_s = self.fs_proj(hidden_states)
        beta_h = self.bh_proj(hidden_states)
        beta_s = self.bs_proj(hidden_states)

        alpha = self.alpha_proj(hidden_states).sigmoid()

        q, k = (rearrange(x, "... (h d) -> ... h d", d=self.head_k_dim) for x in (q, k))
        v = rearrange(v, "... (h d) -> ... h d", d=self.head_v_dim)
        g_h, g_s = (rearrange(x, "... (h d) -> ... h d", d=self.head_k_dim) for x in (g_h, g_s))

        if self.use_modulation:
            lamb = rearrange(self.lambda_proj(hidden_states).sigmoid() * 2, "... (h d) -> ... h d", d=self.head_k_dim)
            u_, v_ = self.u, self.v
        else:
            lamb, u_, v_ = None, None, None

        if last_state is not None:
            h_state, s_state = last_state["recurrent_state"]
        else:
            h_state, s_state = None, None
        initial_state = (h_state, s_state) if h_state is not None else None

        if mode == "chunk":
            o, (h_state, s_state) = chunk_simple_gahd(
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
                A_log_h=self.A_log_h,
                dt_bias_h=self.dt_bias_h,
                A_log_s=self.A_log_s,
                dt_bias_s=self.dt_bias_s,
                initial_state=initial_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                safe_gate=self.safe_gate,
                lower_bound=self.lower_bound,
                state_v_first=self.state_v_first,
                cu_seqlens=cu_seqlens,
                disable_recompute=self.disable_recompute,
                use_modulation=self.use_modulation,
            )
        else:
            o, (h_state, s_state) = fused_recurrent_simple_gahd(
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
                A_log_h=self.A_log_h,
                dt_bias_h=self.dt_bias_h,
                A_log_s=self.A_log_s,
                dt_bias_s=self.dt_bias_s,
                initial_state=initial_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                lower_bound=self.lower_bound,
                state_v_first=self.state_v_first,
                cu_seqlens=cu_seqlens,
                use_modulation=self.use_modulation,
            )

        update_layer_cache(
            self,
            past_key_values,
            recurrent_state=(h_state, s_state),
            conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
            offset=q_len,
        )

        o = self.o_norm(o, rearrange(self.g_proj(hidden_states), "... (h d) -> ... h d", d=self.head_v_dim))
        o = rearrange(o, "b t h d -> b t (h d)")
        o = self.o_proj(o)
        o = repad_hidden_states(o, indices, batch_size, q_len)

        return o, None, past_key_values
