from __future__ import annotations

from typing import TYPE_CHECKING
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from fla.layers.utils import get_layer_cache, repad_hidden_states, unpad_hidden_states, update_layer_cache
from fla.modules import FusedRMSNormGated, ShortConvolution
from fla.modules.norm.l2norm import l2norm
from fla.ops.gla import chunk_gla, fused_recurrent_gla

if TYPE_CHECKING:
    from transformers.processing_utils import Unpack

    from fla.models.cache_utils import Cache


class FusedGateFn(torch.autograd.Function):
    """g = -exp(A_log) * softplus(x + dt_bias), KDA-style.

    The fp32 arithmetic (softplus / exp) runs inside the function and the result
    is rounded to the input dtype once; autograd keeps only the raw bf16 input
    `x`. Doing this eagerly in PyTorch instead materializes a chain of fp32
    intermediates (softplus input/output) that autograd saves for backward,
    which costs ~2x more activation memory per gate.
    """

    @staticmethod
    def forward(ctx, x, A_log, dt_bias):
        e = A_log.float().exp().unsqueeze(-1)
        z = x.float() + dt_bias.float()
        g = -e * F.softplus(z)
        ctx.save_for_backward(x, A_log, dt_bias)
        return g.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_g):
        x, A_log, dt_bias = ctx.saved_tensors
        e = A_log.float().exp().unsqueeze(-1)
        z = x.float() + dt_bias.float()
        # softplus'(z) = sigmoid(z), exactly 1 beyond the threshold
        dg_dz = -e * torch.where(z > 20.0, torch.ones_like(z), torch.sigmoid(z))
        grad_g = grad_g.float()
        grad_x = (grad_g * dg_dz).to(x.dtype)
        # d g / d A_log = -exp(A_log) * softplus(z) = g
        grad_A_log = (grad_g * -e * F.softplus(z)).sum(dim=(0, 1, 3))
        grad_dt_bias = (grad_g * dg_dz).sum(dim=(0, 1))
        return grad_x, grad_A_log.to(A_log.dtype), grad_dt_bias.to(dt_bias.dtype)


class GatedAntiHebbAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int = 2048,
        head_dim: int = 128,
        num_heads: int = 16,
        mode: str = "chunk",
        use_short_conv: bool = True,
        allow_neg_eigval: bool = False,
        safe_gate: bool = False,
        conv_size: int = 4,
        conv_bias: bool = False,
        antihebb_rank: int = 32,
        layer_idx: int = None,
        norm_eps: float = 1e-5,
        **kwargs,
    ):
        super().__init__()

        self.mode = mode
        self.allow_neg_eigval = allow_neg_eigval
        self.hidden_size = hidden_size

        self.use_short_conv = use_short_conv
        self.conv_size = conv_size
        self.conv_bias = conv_bias

        self.head_dim = head_dim
        self.num_heads = num_heads

        self.antihebb_rank = antihebb_rank
        self.layer_idx = layer_idx

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        if use_short_conv:
            self.q_conv1d = ShortConvolution(
                hidden_size=hidden_size,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
            self.k_conv1d = ShortConvolution(
                hidden_size=hidden_size,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )
            self.v_conv1d = ShortConvolution(
                hidden_size=hidden_size,
                kernel_size=conv_size,
                bias=conv_bias,
                activation="silu",
            )

        # forget gating
        self.f_down_proj = nn.Linear(hidden_size, self.head_dim, bias=False)
        self.f_kk_up_proj = nn.Linear(self.head_dim, hidden_size, bias=False)
        self.f_kv_up_proj = nn.Linear(self.head_dim, hidden_size, bias=False)

        # input gating
        self.b_down_proj = nn.Linear(hidden_size, self.head_dim, bias=False)
        self.b_kk_up_proj = nn.Linear(self.head_dim, hidden_size, bias=False)
        self.b_kv_up_proj = nn.Linear(self.head_dim, hidden_size, bias=False)

        # TODO: A_log Parameterize
        if safe_gate:
            self.A_kk_log = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
            self.A_kv_log = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        else:
            self.A_kk_log = nn.Parameter(torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16)))
            self.A_kv_log = nn.Parameter(torch.log(torch.empty(self.num_heads, dtype=torch.float32).uniform_(1, 16)))
        self.A_kk_log._no_weight_decay = True
        self.A_kv_log._no_weight_decay = True

        dt_kk = torch.exp(
            torch.rand(self.num_heads, self.head_dim, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt_kk + torch.log(-torch.expm1(-dt_kk))
        self.dt_bias_kk = nn.Parameter(inv_dt)
        self.dt_bias_kk._no_weight_decay = True

        dt_kv = torch.exp(
            torch.rand(self.num_heads, self.head_dim, dtype=torch.float32) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt_kv + torch.log(-torch.expm1(-dt_kv))
        self.dt_bias_kv = nn.Parameter(inv_dt)
        self.dt_bias_kv._no_weight_decay = True

        # anti-hebbian parameters
        self.lambda_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, hidden_size, bias=True)
        )
        self.alpha_proj = nn.Linear(hidden_size, self.num_heads, bias=False)
        self.v = nn.Parameter(torch.empty(self.num_heads, self.head_dim, self.antihebb_rank))
        self.u = nn.Parameter(torch.empty(self.num_heads, self.antihebb_rank, self.head_dim))
        nn.init.xavier_uniform_(self.v)
        nn.init.xavier_uniform_(self.u)

        # output gating
        self.g_proj = nn.Sequential(
            nn.Linear(hidden_size, self.head_dim, bias=False),
            nn.Linear(self.head_dim, hidden_size, bias=True)
        )
        self.o_norm = FusedRMSNormGated(self.head_dim, activation="sigmoid", eps=norm_eps)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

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

        gr = self.f_down_proj(hidden_states)
        gkk = self.f_kk_up_proj(gr)
        gkv = self.f_kv_up_proj(gr)

        betar = self.b_down_proj(hidden_states)
        beta_kk = self.b_kk_up_proj(betar)
        beta_kv = self.b_kv_up_proj(betar)

        alpha = self.alpha_proj(hidden_states).sigmoid()
        lamb = self.lambda_proj(hidden_states).sigmoid() * 2

        q, k, v, gkk, gkv, beta_kk, beta_kv, lamb = map(lambda x: rearrange(x, '... (h d) -> ... h d', d=self.head_dim), (q, k, v, gkk, gkv, beta_kk, beta_kv, lamb))
        q = l2norm(q)
        k = l2norm(k)

        # change forget gating into log space.
        # training path: fused KDA-style gate computed in fp32 internally but rounded to bf16
        # once, so autograd only keeps the raw bf16 projection outputs (not fp32 intermediates).
        # decode path: original fp32 formula, memory is irrelevant without autograd.
        if torch.is_grad_enabled():
            gkk = FusedGateFn.apply(gkk, self.A_kk_log, self.dt_bias_kk)
            gkv = FusedGateFn.apply(gkv, self.A_kv_log, self.dt_bias_kv)
            beta_kk = beta_kk.sigmoid()
            beta_kv = beta_kv.sigmoid()
            k_kk = beta_kk * k
            k_kv = beta_kv * k
            v = beta_kv * v
        else:
            gkk = -self.A_kk_log.float().exp().unsqueeze(-1) * F.softplus(gkk.float() + self.dt_bias_kk)
            gkv = -self.A_kv_log.float().exp().unsqueeze(-1) * F.softplus(gkv.float() + self.dt_bias_kv)

            # beta_kk = torch.exp(0.5 * F.logsigmoid(beta_kk.float()))
            # beta_kv = torch.exp(0.5 * F.logsigmoid(beta_kv.float()))
            beta_kk = beta_kk.float().sigmoid()
            beta_kv = beta_kv.float().sigmoid()
            k_kk = (beta_kk * k).to(k.dtype)
            k_kv = (beta_kv * k).to(k.dtype)
            v = (beta_kv * v).to(k.dtype)

        if last_state is not None:
            h_kk_state, h_kv_state = last_state['recurrent_state']
        else:
            h_kk_state, h_kv_state = None, None
        if mode == 'fused_recurrent':
            q_star, h_kk_state = fused_recurrent_gla(
                q=q,
                k=k_kk,
                v=k_kk,
                gk=gkk,
                initial_state=h_kk_state,
                output_final_state=use_cache,
                state_v_first=True,
                cu_seqlens=cu_seqlens
            )
        elif mode == 'chunk':
            q_star, h_kk_state = chunk_gla(
                q=q,
                k=k_kk,
                v=k_kk,
                g=gkk,
                initial_state=h_kk_state,
                output_final_state=use_cache,
                state_v_first=True,
                cu_seqlens=cu_seqlens
            )
        else:
            raise NotImplementedError(f"Not supported mode `{mode}`.")

        # the correction/mixing chain (two tiny einsums + gelu + elementwise mix)
        def _correct(q_, q_star_, lamb_, alpha_):
            resid_ = q_ - q_star_
            corr_ = torch.einsum('hdr,bthd->bthr', self.v.to(resid_.dtype), resid_)
            corr_ = torch.einsum('hrd,bthr->bthd', self.u.to(resid_.dtype), F.gelu(corr_))
            # corr_ = resid_    # ablation
            return q_ + alpha_.unsqueeze(-1) * (lamb_ * q_ + corr_ - q_)

        # q_star = torch.utils.checkpoint.checkpoint(_correct, q, q_star, lamb, alpha, use_reentrant=False)
        q_star = _correct(q, q_star, lamb, alpha)

        if mode == 'fused_recurrent':
            o, h_kv_state = fused_recurrent_gla(
                q=q_star,
                k=k_kv,
                v=v,
                gk=gkv,
                initial_state=h_kv_state,
                output_final_state=use_cache,
                state_v_first=True,
                cu_seqlens=cu_seqlens
            )
        elif mode == 'chunk':
            o, h_kv_state = chunk_gla(
                q=q_star,
                k=k_kv,
                v=v,
                g=gkv,
                initial_state=h_kv_state,
                output_final_state=use_cache,
                state_v_first=True,
                cu_seqlens=cu_seqlens
            )
       
        update_layer_cache(
            self,
            past_key_values,
            recurrent_state=(h_kk_state, h_kv_state),
            conv_state=(conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
            offset=q_len,
        )

        o = self.o_norm(o, rearrange(self.g_proj(hidden_states), "... (h d) -> ... h d", d=self.head_dim))
        o = rearrange(o, "b t h d -> b t (h d)")
        o = self.o_proj(o)
        o = repad_hidden_states(o, indices, batch_size, q_len)

        return o, None, past_key_values

