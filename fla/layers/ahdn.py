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
from fla.ops.ahdn import chunk_ahdn, fused_recurrent_ahdn

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


class AntiHebbDeltaAttention(nn.Module):
    r"""
    Anti-Hebbian Delta Network (AHDN) layer: Kimi Delta Attention (KDA) equipped with
    a trace-normalized symmetric 1-step anti-Hebbian query separator (`AH-1`).

    See ``fla/ops/ahdn/README.md`` for the full specification.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: float = 1,
        head_dim: int = 128,
        num_heads: int = 16,
        num_v_heads: int | None = None,
        mode: str = "chunk",
        use_short_conv: bool = True,
        allow_neg_eigval: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        conv_size: int = 4,
        conv_bias: bool = False,
        disable_recompute: bool = False,
        eta_max: float = 2.0,
        eta_init: float = 0.1,
        lam0: float = 1.0,
        use_h_decay: bool = True,
        use_beta_h: bool = False,
        state_v_first: bool = True,
        layer_idx: int | None = None,
        norm_eps: float = 1e-5,
        **kwargs,
    ) -> AntiHebbDeltaAttention:
        super().__init__()
        del kwargs

        if mode not in ("chunk", "fused_recurrent"):
            raise ValueError(f"Not supported mode `{mode}`.")
        if safe_gate and lower_bound is None:
            raise ValueError("`lower_bound` must be specified when `safe_gate=True`.")
        if not (0.0 < eta_init < eta_max):
            raise ValueError(f"Expected 0 < eta_init < eta_max, got eta_init={eta_init}, eta_max={eta_max}.")
        if lam0 <= 0.0:
            raise ValueError(f"lam0 must be strictly positive, got {lam0}.")

        self.mode = mode
        self.allow_neg_eigval = allow_neg_eigval
        self.safe_gate = safe_gate
        self.lower_bound = lower_bound
        self.disable_recompute = disable_recompute
        self.hidden_size = hidden_size
        self.expand_v = expand_v

        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads if num_v_heads is not None else num_heads

        self.head_k_dim = head_dim
        self.head_v_dim = int(self.head_dim * self.expand_v)
        self.key_dim = int(self.num_heads * self.head_k_dim)
        self.value_dim = int(self.num_v_heads * self.head_v_dim)
        self.eta_max = eta_max
        self.eta_init = eta_init
        self.lam0 = lam0
        self.use_h_decay = use_h_decay
        self.use_beta_h = use_beta_h
        self.state_v_first = state_v_first
        self.layer_idx = layer_idx

        if not math.isclose(self.num_v_heads * self.head_dim * expand_v, self.value_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by "
                f"num_v_heads * head_dim={self.num_v_heads * self.head_dim}."
            )
        if self.num_v_heads < self.num_heads or self.num_v_heads % self.num_heads != 0:
            raise ValueError(
                f"num_v_heads={self.num_v_heads} must be >= and divisible by num_heads={self.num_heads}."
            )
        if not math.isclose(head_dim * expand_v, self.head_v_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by head_dim={head_dim}."
            )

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

        # Stage 2 KDA gates
        self.gate_dim = int(self.num_v_heads * self.head_k_dim)
        self.f_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.gate_dim, bias=False),
        )
        self.b_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)

        if safe_gate:
            self.A_log = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
        else:
            self.A_log = nn.Parameter(
                torch.log(torch.empty(self.num_v_heads, dtype=torch.float32).uniform_(1, 16))
            )
        self.A_log._no_weight_decay = True
        dt = torch.exp(
            torch.rand(self.gate_dim, dtype=torch.float32) * (math.log(0.1) - math.log(0.001))
            + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        # Stage 1 AH-1 parameters (scalar per value head HV)
        self.eta_proj = nn.Linear(hidden_size, self.num_v_heads, bias=True)
        nn.init.normal_(self.eta_proj.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.eta_proj.bias, math.log(eta_init / (eta_max - eta_init)))

        if use_h_decay:
            self.ah_a_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)
            self.A_log_h = nn.Parameter(torch.zeros(self.num_v_heads, dtype=torch.float32))
            self.A_log_h._no_weight_decay = True
            dt_h = torch.exp(
                torch.rand(self.num_v_heads, dtype=torch.float32) * (math.log(0.05) - math.log(0.001))
                + math.log(0.001)
            ).clamp(min=1e-4)
            inv_dt_h = dt_h + torch.log(-torch.expm1(-dt_h))
            self.dt_bias_h = nn.Parameter(inv_dt_h)
            self.dt_bias_h._no_weight_decay = True

        if use_beta_h:
            self.ah_b_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)

        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_v_dim, bias=False),
            nn.Linear(self.head_v_dim, self.value_dim, bias=True),
        )
        self.o_norm = FusedRMSNormGated(self.head_v_dim, activation="sigmoid", eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, Cache | None]:
        del output_attentions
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
        hidden_states, indices, cu_seqlens = unpad_hidden_states(
            hidden_states, cu_seqlens, attention_mask, q_len
        )

        conv_state_q, conv_state_k, conv_state_v = None, None, None
        if self.use_short_conv:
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

        g_s = self.f_proj(hidden_states)
        beta_s = self.b_proj(hidden_states)
        eta = self.eta_max * torch.sigmoid(self.eta_proj(hidden_states))
        g_h = (
            -self.A_log_h.float().exp()
            * F.softplus(self.ah_a_proj(hidden_states).float() + self.dt_bias_h.float())
            if self.use_h_decay
            else None
        )
        beta_h = torch.sigmoid(self.ah_b_proj(hidden_states).float()) if self.use_beta_h else None

        q, k = (rearrange(x, "... (h d) -> ... h d", d=self.head_k_dim) for x in (q, k))
        g_s = rearrange(g_s, "... (h d) -> ... h d", d=self.head_k_dim)
        v = rearrange(v, "... (h d) -> ... h d", d=self.head_v_dim)

        initial_state = None
        if last_state is not None and last_state["recurrent_state"] is not None:
            initial_state = last_state["recurrent_state"]

        if mode == "chunk":
            o, final_state = chunk_ahdn(
                q=q,
                k=k,
                v=v,
                g_s=g_s,
                beta_s=beta_s,
                eta=eta,
                g_h=g_h,
                beta_h=beta_h,
                lam0=self.lam0,
                A_log_s=self.A_log,
                dt_bias_s=self.dt_bias,
                initial_state=initial_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                allow_neg_eigval=self.allow_neg_eigval,
                safe_gate=self.safe_gate,
                lower_bound=self.lower_bound,
                disable_recompute=self.disable_recompute,
                state_v_first=self.state_v_first,
                cu_seqlens=cu_seqlens,
            )
        else:
            o, final_state = fused_recurrent_ahdn(
                q=q,
                k=k,
                v=v,
                g_s=g_s,
                beta_s=beta_s,
                eta=eta,
                g_h=g_h,
                beta_h=beta_h,
                lam0=self.lam0,
                A_log_s=self.A_log,
                dt_bias_s=self.dt_bias,
                initial_state=initial_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                allow_neg_eigval=self.allow_neg_eigval,
                lower_bound=self.lower_bound,
                state_v_first=self.state_v_first,
                cu_seqlens=cu_seqlens,
            )

        update_layer_cache(
            self,
            past_key_values,
            recurrent_state=final_state,
            conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
            offset=q_len,
        )

        o = self.o_norm(o, rearrange(self.g_proj(hidden_states), "... (h d) -> ... h d", d=self.head_v_dim))
        o = rearrange(o, "b t h d -> b t (h d)")
        o = self.o_proj(o)
        o = repad_hidden_states(o, indices, batch_size, q_len)

        return o, None, past_key_values
