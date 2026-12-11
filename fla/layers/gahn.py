from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn import functional as F

from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.modules import FusedRMSNormGated, ShortConvolution
from fla.ops.gated_antihebb_rule import chunk_gahn, fused_recurrent_gahn

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


class GatedAntiHebbAttention(nn.Module):
    r"""
    Gated Anti-Hebbian Attention (GAHN) layer.

    Two gated linear attention states are replayed back to back: an anti-Hebbian
    self-correlation state ``H`` used to modulate the query, and a Hebbian state ``S``
    that produces the output. The query modulation
    ``q* = lambda * q + U GeLU(V (q - H q))``, mixed with the raw query by ``alpha``, is
    folded into the operator, so this layer only builds the projections and the gates.

    The forget gate is Mamba2 style, as in KDA: ``g = -exp(A_log) * softplus(x + dt_bias)``,
    and ``q``/``k`` are L2 normalized, both inside the kernel
    (``use_qk_l2norm_in_kernel``, ``use_gate_in_kernel``, ``use_beta_sigmoid_in_kernel``).

    Args:
        hidden_size (int, Optional):
            The hidden size of the input. Default: 2048.
        head_dim (int, Optional):
            The dimension of each head. Default: 128.
        num_heads (int, Optional):
            The number of heads. Default: 16.
        mode (str, Optional):
            Which GAHN kernel to use: ``chunk`` or ``fused_recurrent``. Default: ``chunk``.
        use_short_conv (bool, Optional):
            Whether to use short convolutions. Default: ``True``.
        conv_size (int, Optional):
            The kernel size of the short convolution. Default: 4.
        conv_bias (bool, Optional):
            Whether the short convolution has a bias. Default: ``False``.
        antihebb_rank (int, Optional):
            The rank ``R`` of the low-rank query modulation. Default: 32.
        safe_gate (bool, Optional):
            Whether the gate values are assumed to lie in ``[lower_bound, 0)`` so the kernel
            can use TensorCore acceleration. Requires ``lower_bound``. Default: ``False``.
        lower_bound (float, Optional):
            Lower bound of the forget gate in log space, only used with ``safe_gate``.
            Default: ``None``.
        layer_idx (int, Optional):
            The index of the layer. Default: ``None``.
        norm_eps (float, Optional):
            The epsilon of the normalization layer. Default: 1e-5.
        disable_recompute (bool, Optional):
            Whether the chunk states and the intra-chunk score matrices of the two GLA
            passes are carried from the forward to the backward pass instead of being
            recomputed there. Saves ~5% of the layer step time at the cost of
            ``O(B * T/bt * H * K * (K + V))`` extra activations. Default: ``False``.
    """

    def __init__(
        self,
        hidden_size: int = 2048,
        head_dim: int = 128,
        num_heads: int = 16,
        mode: str = "chunk",
        use_short_conv: bool = True,
        conv_size: int = 4,
        conv_bias: bool = False,
        antihebb_rank: int = 32,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        layer_idx: int = None,
        norm_eps: float = 1e-5,
        disable_recompute: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.mode = mode
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.key_dim = num_heads * head_dim
        self.value_dim = num_heads * head_dim
        self.antihebb_rank = antihebb_rank
        self.safe_gate = safe_gate
        self.lower_bound = lower_bound
        self.layer_idx = layer_idx
        self.disable_recompute = disable_recompute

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

        # forget gating, low-rank in the head dimension
        # self.f_down_proj = nn.Linear(hidden_size, self.head_dim, bias=False)
        # self.f_up_proj = nn.Linear(self.head_dim, self.key_dim, bias=False)
        self.f_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, self.key_dim, bias=True)
        )

        # input gating: the key-side and value-side betas are separate fine-grained gates
        # self.bk_down_proj = nn.Linear(hidden_size, self.head_dim, bias=False)
        # self.b_kk_up_proj = nn.Linear(self.head_dim, self.key_dim, bias=False)
        # self.b_kv_up_proj = nn.Linear(self.head_dim, self.value_dim, bias=False)
        self.bk_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, self.key_dim, bias=True)
        )
        self.bv_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, self.key_dim, bias=True)
        )

        if safe_gate:
            self.A_log = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        else:
            self.A_log = nn.Parameter(torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16)))
        self.A_log._no_weight_decay = True

        dt = torch.exp(
            torch.rand(self.num_heads * self.head_dim, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        self.dt_bias._no_weight_decay = True

        # anti-Hebbian read-out / write-in of the query modulation
        self.lambda_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, self.key_dim, bias=True),
        )
        self.alpha_proj = nn.Linear(hidden_size, self.num_heads, bias=False)
        self.v = nn.Parameter(torch.empty(self.num_heads, self.head_dim, antihebb_rank))
        self.u = nn.Parameter(torch.empty(self.num_heads, antihebb_rank, self.head_dim))
        nn.init.xavier_uniform_(self.v)
        nn.init.xavier_uniform_(self.u)

        # output gating
        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, self.value_dim, bias=True),
        )
        self.o_norm = FusedRMSNormGated(self.head_dim, activation="sigmoid", eps=norm_eps)
        self.o_proj = nn.Linear(self.value_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        output_attentions: bool | None = False,
        **kwargs: Unpack[dict],
    ):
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

        # raw (pre-activation) forget gate and input gate logits, activated in the kernel
        # g = self.f_up_proj(self.f_down_proj(hidden_states))
        # bk = self.b_kk_up_proj(self.b_down_proj(hidden_states))
        # bv = self.b_kv_up_proj(self.b_down_proj(hidden_states))
        g = self.f_proj(hidden_states)
        bk = self.bk_proj(hidden_states)
        bv = self.bv_proj(hidden_states)

        lamb = self.lambda_proj(hidden_states).sigmoid() * 2
        alpha = self.alpha_proj(hidden_states).sigmoid()

        q, k, v, g, bk, bv, lamb = map(
            lambda x: rearrange(x, "... (h d) -> ... h d", d=self.head_dim), (q, k, v, g, bk, bv, lamb)
        )

        if last_state is not None:
            h_state, s_state = last_state["recurrent_state"]
        else:
            h_state, s_state = None, None
        # the op asserts on the dtype of both states, so an empty state is passed as None
        initial_state = (h_state, s_state) if h_state is not None else None

        # `u_` is the read-out [HV, K, R] and `v_` the write-in [HV, R, K] of the modulation
        gahn = chunk_gahn if mode == "chunk" else fused_recurrent_gahn
        o, (h_state, s_state) = gahn(
            q=q,
            k=k,
            v=v,
            g=g,
            bk=bk,
            bv=bv,
            lamb=lamb,
            alpha=alpha,
            u_=self.v,
            v_=self.u,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            initial_state=initial_state,
            output_final_state=use_cache,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            lower_bound=self.lower_bound,
            cu_seqlens=cu_seqlens,
            disable_recompute=self.disable_recompute,
        )

        update_layer_cache(
            self,
            past_key_values,
            recurrent_state=(h_state, s_state),
            conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
            offset=q_len,
        )

        o = self.o_norm(o, rearrange(self.g_proj(hidden_states), "... (h d) -> ... h d", d=self.head_dim))
        o = rearrange(o, "b t h d -> b t (h d)")
        o = self.o_proj(o)
        o = repad_hidden_states(o, indices, batch_size, q_len)

        return o, None, past_key_values
