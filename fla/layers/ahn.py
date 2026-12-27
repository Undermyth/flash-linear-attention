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
import torch.nn.functional as F
from einops import rearrange, repeat

from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.modules.activations import ACT2FN
from fla.ops.ahn import chunk_ahn, fused_recurrent_ahn

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


class AntiHebbAttention(nn.Module):
    r"""
    Anti-Hebbian Network (AHN) layer: Gated Linear Attention (GLA) equipped with
    a trace-normalized symmetric 1-step anti-Hebbian query separator (`AH-1`).

    See ``fla/ops/ahn/README.md`` for the full specification.
    """

    def __init__(
        self,
        mode: str = "chunk",
        hidden_size: int = 1024,
        expand_k: float = 0.5,
        expand_v: float = 1.0,
        num_heads: int = 4,
        num_kv_heads: int | None = None,
        feature_map: str | None = None,
        use_short_conv: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        use_output_gate: bool = True,
        gate_fn: str = "swish",
        elementwise_affine: bool | None = True,
        norm_eps: float = 1e-5,
        gate_logit_normalizer: int = 16,
        gate_low_rank_dim: int = 16,
        clamp_min: float | None = None,
        fuse_norm: bool = True,
        eta_max: float = 2.0,
        eta_init: float = 0.1,
        lam0: float = 1.0,
        use_h_decay: bool = True,
        use_beta_h: bool = False,
        state_v_first: bool = True,
        layer_idx: int | None = None,
    ) -> AntiHebbAttention:
        super().__init__()

        if mode not in ("chunk", "fused_recurrent"):
            raise ValueError(f"Not supported mode `{mode}`.")
        if not (0.0 < eta_init < eta_max):
            raise ValueError(f"Expected 0 < eta_init < eta_max, got eta_init={eta_init}, eta_max={eta_max}.")
        if lam0 <= 0.0:
            raise ValueError(f"lam0 must be strictly positive, got {lam0}.")

        self.mode = mode
        self.hidden_size = hidden_size
        self.expand_k = expand_k
        self.expand_v = expand_v
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.feature_map_fn = ACT2FN[feature_map] if feature_map is not None else None

        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias
        self.use_output_gate = use_output_gate

        key_dim, value_dim = hidden_size * expand_k, hidden_size * expand_v
        self.key_dim, self.value_dim = round(key_dim), round(value_dim)
        if not math.isclose(key_dim, self.key_dim):
            raise ValueError(f"`hidden_size * expand_k` must be an integer, got {key_dim}.")
        if not math.isclose(value_dim, self.value_dim):
            raise ValueError(f"`hidden_size * expand_v` must be an integer, got {value_dim}.")
        self.key_dim_per_group = self.key_dim // self.num_kv_groups
        self.value_dim_per_group = self.value_dim // self.num_kv_groups
        self.clamp_min = clamp_min
        self.eta_max = eta_max
        self.eta_init = eta_init
        self.lam0 = lam0
        self.use_h_decay = use_h_decay
        self.use_beta_h = use_beta_h
        self.state_v_first = state_v_first
        self.layer_idx = layer_idx

        if self.key_dim % num_heads != 0:
            raise ValueError(f"key dim must be divisible by num_heads of {num_heads}")
        if self.value_dim % num_heads != 0:
            raise ValueError(f"value dim must be divisible by num_heads of {num_heads}")

        self.head_k_dim = self.key_dim // num_heads
        self.head_v_dim = self.value_dim // num_heads

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.key_dim_per_group, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.value_dim_per_group, bias=False)
        if self.use_output_gate:
            self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)

        if use_short_conv:
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.key_dim_per_group,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.value_dim_per_group,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )

        self.gk_proj = nn.Sequential(
            nn.Linear(hidden_size, gate_low_rank_dim, bias=False),
            nn.Linear(gate_low_rank_dim, self.key_dim_per_group, bias=True),
        )

        # AH-1 parameters (scalar per head)
        self.eta_proj = nn.Linear(hidden_size, self.num_heads, bias=True)
        nn.init.normal_(self.eta_proj.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.eta_proj.bias, math.log(eta_init / (eta_max - eta_init)))

        if use_h_decay:
            self.ah_a_proj = nn.Linear(hidden_size, self.num_heads, bias=False)
            self.A_log_h = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
            self.A_log_h._no_weight_decay = True
            dt = torch.exp(
                torch.rand(self.num_heads, dtype=torch.float32) * (math.log(0.05) - math.log(0.001))
                + math.log(0.001)
            ).clamp(min=1e-4)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias_h = nn.Parameter(inv_dt)
            self.dt_bias_h._no_weight_decay = True

        if use_beta_h:
            self.ah_b_proj = nn.Linear(hidden_size, self.num_heads, bias=False)

        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

        if gate_fn == "swish" and fuse_norm and use_output_gate:
            self.g_norm_swish_gate = FusedRMSNormGated(
                hidden_size=self.head_v_dim,
                elementwise_affine=elementwise_affine,
                eps=norm_eps,
            )
            self.fuse_norm_and_gate = True
        else:
            self.fuse_norm_and_gate = False
            self.g_norm = RMSNorm(
                hidden_size=self.head_v_dim,
                elementwise_affine=elementwise_affine,
                eps=norm_eps,
                dtype=torch.float32,
            )
            self.gate_fn = ACT2FN[gate_fn]

        self.gate_logit_normalizer = gate_logit_normalizer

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
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)

        gk = self.gk_proj(hidden_states)
        eta = self.eta_max * torch.sigmoid(self.eta_proj(hidden_states))
        g_h = (
            -self.A_log_h.float().exp()
            * F.softplus(self.ah_a_proj(hidden_states).float() + self.dt_bias_h.float())
            if self.use_h_decay
            else None
        )
        beta_h = torch.sigmoid(self.ah_b_proj(hidden_states).float()) if self.use_beta_h else None

        q = rearrange(q, "... (h d) -> ... h d", d=self.head_k_dim)
        if self.num_kv_groups > 1:
            k, gk = (
                repeat(x, "... (h d) -> ... (h g) d", g=self.num_kv_groups, d=self.head_k_dim)
                for x in (k, gk)
            )
            v = repeat(v, "... (h d) -> ... (h g) d", g=self.num_kv_groups, d=self.head_v_dim)
        else:
            k, gk = (rearrange(x, "... (h d) -> ... h d", d=self.head_k_dim) for x in (k, gk))
            v = rearrange(v, "... (h d) -> ... h d", d=self.head_v_dim)

        gk = F.logsigmoid(gk) / self.gate_logit_normalizer
        if self.clamp_min is not None:
            gk = torch.clamp_min(gk, self.clamp_min)

        if self.feature_map_fn is not None:
            q, k = map(self.feature_map_fn, (q, k))

        initial_state = None
        if last_state is not None and last_state["recurrent_state"] is not None:
            initial_state = last_state["recurrent_state"]

        if mode == "fused_recurrent":
            o, final_state = fused_recurrent_ahn(
                q=q,
                k=k,
                v=v,
                g_s=gk,
                eta=eta,
                g_h=g_h,
                beta_h=beta_h,
                lam0=self.lam0,
                initial_state=initial_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                state_v_first=self.state_v_first,
                cu_seqlens=cu_seqlens,
            )
        else:
            o, final_state = chunk_ahn(
                q=q,
                k=k,
                v=v,
                g_s=gk,
                eta=eta,
                g_h=g_h,
                beta_h=beta_h,
                lam0=self.lam0,
                initial_state=initial_state,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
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

        if self.use_output_gate:
            g = self.g_proj(hidden_states)
            if self.fuse_norm_and_gate:
                g = rearrange(g, "... (h d) -> ... h d", d=self.head_v_dim)
                o = self.g_norm_swish_gate(o, g)
                o = rearrange(o, "... h d -> ... (h d)")
            else:
                o = rearrange(self.g_norm(o), "... h d -> ... (h d)")
                o = o * self.gate_fn(g)
        else:
            o = rearrange(self.g_norm(o), "... h d -> ... (h d)")
        o = self.o_proj(o)
        o = repad_hidden_states(o, indices, batch_size, q_len)

        return o, None, past_key_values
