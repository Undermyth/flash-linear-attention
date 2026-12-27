# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange, repeat
from torch.nn import functional as F

from fla.layers.utils import get_layer_cache, get_unpad_data, index_first_axis, pad_input, update_layer_cache
from fla.modules import FusedRMSNormGated, RMSNorm, ShortConvolution
from fla.ops.ccq import (
    chunk_ccq_gdn,
    fused_chunk_ccq_gdn,
    fused_recurrent_ccq_gdn,
)

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


def _unpack_ccq_cache(last_state) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    int | torch.Tensor,
]:
    if last_state is not None and last_state['recurrent_state'] is not None:
        packed = last_state['recurrent_state']
        if isinstance(packed, tuple) and len(packed) == 4:
            recurrent_state, cov_state, mean_state, position_offset = packed
            if not isinstance(position_offset, torch.Tensor):
                position_offset = int(position_offset)
            return recurrent_state, cov_state, mean_state, position_offset
        if isinstance(packed, tuple) and len(packed) == 3:
            recurrent_state, cov_state, position_offset = packed
            if not isinstance(position_offset, torch.Tensor):
                position_offset = int(position_offset)
            return recurrent_state, cov_state, None, position_offset
        if isinstance(packed, tuple) and len(packed) == 2:
            recurrent_state, cov_state = packed
            return recurrent_state, cov_state, None, 0
    return None, None, None, 0


def _advance_position_offset(
    position_offset: int | torch.Tensor,
    q_len: int,
    attention_mask: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
) -> int | torch.Tensor:
    if attention_mask is not None and cu_seqlens is not None:
        seg_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(dtype=torch.int64)
        if isinstance(position_offset, int) and bool((seg_lens == q_len).all()):
            return position_offset + q_len
        base = position_offset.to(seg_lens.device) if isinstance(position_offset, torch.Tensor) else position_offset
        return base + seg_lens
    return position_offset + q_len


class CCQGDN(nn.Module):
    """
    The layer implementation for CCQ-GDN:
    [Don't Read Everything: A Curvature-Conditioned Query for Linear Attention](https://arxiv.org/abs/2606.01294)
    on a Gated DeltaNet backbone.

    Args:
        hidden_size (int, Optional):
            The hidden size of the input. Default: 2048.
        expand_v (float, Optional):
            The expansion ratio for the value dim. Default: 2.0.
        head_dim (int, Optional):
            The dimension of each head. Default: 256.
        num_heads (int, Optional):
            The number of heads. Default: 6.
        num_v_heads (int, Optional):
            The number of heads for the value projection, equal to `num_heads` if `None`.
            GVA is applied if `num_v_heads` > `num_heads`. Default: `None`.
        num_kv_heads (int, Optional):
            The number of key/value heads for GQA, equal to `num_heads` if `None`. Default: `None`.
        mode (str, Optional):
            Which CCQ-GDN kernel to use: `chunk`, `fused_chunk`, or `fused_recurrent`. Default: `chunk`.
        use_gate (bool, Optional):
            Whether to use output gate. Default: `True`.
        use_short_conv (bool, Optional):
            Whether to use short convolutions. Default: `True`.
        allow_neg_eigval (bool, Optional):
            Whether to allow negative eigenvalues by scaling `beta` by 2. Default: `False`.
        conv_size (int, Optional):
            The kernel size of the short convolution. Default: 4.
        conv_bias (bool, Optional):
            Whether to use bias in the short convolution. Default: `False`.
        erase_lambda_init (float, Optional):
            Initial value for the CCQ cleaning coefficient. Default: 0.01.
        subtract_mean (bool, Optional):
            Whether to subtract the running mean contribution in the covariance read. Default: `True`.
        enable_ccq (bool, Optional):
            Whether to enable CCQ query cleaning. Default: `True`.
        layer_idx (int, Optional):
            The index of the layer. Default: `None`.
        norm_eps (float, Optional):
            The epsilon value for the normalization layer. Default: 1e-5.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        expand_v: float = 2,
        head_dim: int = 256,
        num_heads: int = 6,
        num_v_heads: int | None = None,
        num_kv_heads: int | None = None,
        mode: str = 'chunk',
        use_gate: bool = True,
        use_short_conv: bool = True,
        allow_neg_eigval: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        erase_lambda_init: float = 0.01,
        subtract_mean: bool = True,
        enable_ccq: bool = True,
        layer_idx: int | None = None,
        norm_eps: float = 1e-5,
        **kwargs,
    ) -> CCQGDN:
        super().__init__()

        self.mode = mode
        self.subtract_mean = subtract_mean
        self.enable_ccq = enable_ccq
        self.allow_neg_eigval = allow_neg_eigval
        self.hidden_size = hidden_size
        self.expand_v = expand_v

        self.use_gate = use_gate
        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias

        self.head_dim = head_dim
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads if num_v_heads is not None else num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        if self.num_kv_heads > self.num_heads:
            raise ValueError(
                f"num_kv_heads={self.num_kv_heads} must be <= num_heads={self.num_heads}. "
                f"For more V heads than Q heads use num_v_heads (GVA), not num_kv_heads.",
            )
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads={self.num_heads} must be a multiple of num_kv_heads={self.num_kv_heads}.",
            )

        self.head_k_dim = head_dim
        self.head_v_dim = int(self.head_dim * self.expand_v)
        self.key_dim = int(self.num_heads * self.head_k_dim)
        self.value_dim = int(self.num_v_heads * self.head_v_dim)
        self.kv_key_dim = int(self.num_kv_heads * self.head_k_dim)
        self.kv_value_dim = int(self.num_kv_heads * self.head_v_dim)
        self.layer_idx = layer_idx

        if not math.isclose(self.num_v_heads * self.head_dim * expand_v, self.value_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by key_dim={self.key_dim}. "
                f"Resulting value_dim would be {self.num_v_heads * self.head_dim * expand_v}, which is invalid for nn.Linear.",
            )
        if self.num_v_heads > self.num_heads and self.num_v_heads % self.num_heads != 0:
            raise ValueError(
                f"num_v_heads={self.num_v_heads} must be divisible by num_heads={self.num_heads}.",
            )
        if not math.isclose(head_dim * expand_v, self.head_v_dim, rel_tol=1e-5):
            raise ValueError(
                f"expand_v={expand_v} does not produce an integer value when multiplied by head_dim={head_dim}. "
                f"Resulting head_v_dim would be {head_dim * expand_v}, which is invalid for FusedRMSNormGated.",
            )
        assert mode in ['chunk', 'fused_chunk', 'fused_recurrent'], f"Not supported mode `{mode}`."

        self.q_proj = nn.Linear(hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.kv_key_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.kv_value_dim, bias=False)
        self.erase_lambda_proj = nn.Linear(self.key_dim, self.num_heads, bias=True)
        self.erase_lambda_proj._is_ccq_lambda_proj = True
        _bias_mean = math.log(erase_lambda_init / (1.0 - erase_lambda_init))
        nn.init.normal_(self.erase_lambda_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.erase_lambda_proj.bias, mean=_bias_mean, std=0.1)
        self.a_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)
        self.b_proj = nn.Linear(hidden_size, self.num_v_heads, bias=False)

        A = torch.empty(self.num_v_heads, dtype=torch.float32).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        dt_min = 0.001
        dt_max = 0.1
        dt_init_floor = 1e-4
        dt = torch.exp(
            torch.rand(self.num_v_heads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min),
        ).clamp(min=dt_init_floor)
        # inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        if use_short_conv:
            self.conv_size = conv_size
            self.q_conv1d = ShortConvolution(
                hidden_size=self.key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=self.kv_key_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=self.kv_value_dim,
                kernel_size=conv_size,
                bias=conv_bias,
                activation='silu',
            )
        else:
            warnings.warn(
                "ShortConvolution is crucial to the performance. "
                "Do not turn it off, i.e., setting `use_short_conv=False` unless you know what you are doing.",
            )
        if use_gate:
            self.g_proj = nn.Linear(hidden_size, self.value_dim, bias=False)
            self.o_norm = FusedRMSNormGated(self.head_v_dim, eps=norm_eps)
        else:
            self.o_norm = RMSNorm(self.head_v_dim, eps=norm_eps, dtype=torch.float32)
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
        if attention_mask is not None:
            assert len(attention_mask.shape) == 2, (
                "Expected attention_mask as a 0-1 matrix with shape [batch_size, seq_len] "
                "for padding purposes (0 indicating padding). "
                "Arbitrary attention masks of shape [batch_size, seq_len, seq_len] are not allowed."
            )

        batch_size, q_len, _ = hidden_states.shape
        mode = 'fused_recurrent' if (q_len <= 64 and not self.training) else self.mode
        if self.training:
            assert mode in ('chunk', 'fused_chunk'), "Only chunk and fused_chunk modes are supported in training."

        last_state = get_layer_cache(self, past_key_values)

        cu_seqlens = kwargs.get('cu_seqlens')
        if attention_mask is not None:
            indices, cu_seqlens, _ = get_unpad_data(attention_mask[:, -q_len:])
            hidden_states = index_first_axis(rearrange(hidden_states, "b s ... -> (b s) ..."), indices).unsqueeze(0)

        if self.use_short_conv:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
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
        lambda_h = F.sigmoid(self.erase_lambda_proj(q))
        q = rearrange(q, '... (h d) -> ... h d', d=self.head_k_dim)
        k = rearrange(k, '... (h d) -> ... h d', d=self.head_k_dim)
        lambda_h = rearrange(lambda_h, '... h -> ... h 1')
        v = rearrange(v, '... (h d) -> ... h d', d=self.head_v_dim)

        if self.num_kv_heads < self.num_heads:
            g_kv = self.num_heads // self.num_kv_heads
            k = repeat(k, '... h d -> ... (h g) d', g=g_kv)
            v = repeat(v, '... h d -> ... (h g) d', g=g_kv)

        if self.num_v_heads > self.num_heads:
            g_v = self.num_v_heads // self.num_heads
            q, k = (repeat(x, '... h d -> ... (h g) d', g=g_v) for x in (q, k))
            lambda_h = repeat(lambda_h, '... h d -> ... (h g) d', g=g_v)

        beta = self.b_proj(hidden_states).sigmoid()
        if self.allow_neg_eigval:
            beta = beta * 2.

        g = -self.A_log.float().exp() * F.softplus(self.a_proj(hidden_states).float() + self.dt_bias)

        recurrent_state, cov_state, mean_state, position_offset = _unpack_ccq_cache(last_state)
        if mode == 'chunk':
            o, recurrent_state, cov_state, mean_state = chunk_ccq_gdn(
                q=q,
                k=k,
                v=v,
                lambda_h=lambda_h,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                initial_cov_state=cov_state,
                initial_mean_state=mean_state if self.subtract_mean else None,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=True,
                position_offset=position_offset,
                subtract_mean=self.subtract_mean,
                enable_ccq=self.enable_ccq,
            )
        elif mode == 'fused_chunk':
            o, recurrent_state, cov_state, mean_state = fused_chunk_ccq_gdn(
                q=q,
                k=k,
                v=v,
                lambda_h=lambda_h,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                initial_cov_state=cov_state,
                initial_mean_state=mean_state if self.subtract_mean else None,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=True,
                position_offset=position_offset,
                subtract_mean=self.subtract_mean,
                enable_ccq=self.enable_ccq,
            )
        elif mode == 'fused_recurrent':
            o, recurrent_state, cov_state, mean_state = fused_recurrent_ccq_gdn(
                q=q,
                k=k,
                v=v,
                lambda_h=lambda_h,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                initial_cov_state=cov_state,
                initial_mean_state=mean_state if self.subtract_mean else None,
                output_final_state=use_cache,
                cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=True,
                position_offset=position_offset,
                subtract_mean=self.subtract_mean,
                enable_ccq=self.enable_ccq,
            )
        else:
            raise NotImplementedError(f"Not supported mode `{mode}`.")

        next_position_offset = _advance_position_offset(position_offset, q_len, attention_mask, cu_seqlens)
        update_layer_cache(
            self,
            past_key_values,
            recurrent_state=(recurrent_state, cov_state, mean_state, next_position_offset),
            conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
            offset=q_len,
        )

        if self.use_gate:
            g = rearrange(self.g_proj(hidden_states), '... (h d) -> ... h d', d=self.head_v_dim)
            o = self.o_norm(o, g)
        else:
            o = self.o_norm(o)
        o = rearrange(o, 'b t h d -> b t (h d)')
        o = self.o_proj(o)
        if attention_mask is not None:
            o = pad_input(o.squeeze(0), indices, batch_size, q_len)

        return o, None, past_key_values
