from typing import Tuple
import torch
import torch.nn.functional as F

from fla.ops.gla import chunk_gla

def naive_recurrent_gahn(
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
    scale: float | None = None,
    initial_state: Tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
):
    r"""
    Args:
        q (torch.Tensor):
            Queries of shape ``[B, T, H, K]``.
        k (torch.Tensor):
            Keys of shape ``[B, T, H, K]``.
        v (torch.Tensor):
            Values of shape ``[B, T, HV, V]``. ``HV`` must be divisible by ``H``.
        g (torch.Tensor):
            Per-dimension decay gates (log-space) of shape ``[B, T, HV, K]``.
        bk (torch.Tensor):
            input gating on the key side of shape ``[B, T, HV, K]``.
        bv (torch.Tensor):
            input gating on the value side of shape ``[B, T, HV, V]``.
        lamb (torch.Tensor):
            query gating of shape ``[B, T, HV, K]``.
        alpha (torch.Tensor):
            alpha gating of shape ``[B, T, HV]``.
        u_ (torch.Tensor):
            low rank adaptor of shape ``[HV, K, R]``.
        v_ (torch.Tensor):
            low rank adaptor of shape ``[HV, R, K]``.
        scale (Optional[float]):
            Scale factor. Defaults to ``1 / sqrt(K)``.
        initial_state (Optional[Tuple[torch.Tensor, torch.Tensor]]):
            Initial states ``(H, S)`` of shapes ``[B, HV, K, K]`` and
            ``[B, HV, K, V]``.
        output_final_state (bool):
            Whether to return the final state.

    Returns:
        A tuple ``(o, (H, S))`` where ``o`` has shape ``[B, T, HV, V]`` and
        ``H``, ``S`` have shapes ``[B, HV, K, K]`` and ``[B, HV, K, V]`` if
        ``output_final_state`` else both ``None``.
    """
    dtype = v.dtype
    B, T, H, K, HV, V = *q.shape, v.shape[2], v.shape[-1]
    G = HV // H
    if scale is None:
        scale = K ** -0.5

    q, k, v, g, bk, bv, lamb, alpha, u_, v_ = map(lambda x: x.to(torch.float), [q, k, v, g, bk, bv, lamb, alpha, u_, v_])
    q = q.repeat_interleave(G, dim=2) * scale   # [B, T, HV, K]
    k = k.repeat_interleave(G, dim=2)           # [B, T, HV, K]

    H = k.new_zeros(B, HV, K, K).to(q)
    S = k.new_zeros(B, HV, K, V).to(q)
    if initial_state is not None:
        H_initial_state, S_initial_state = initial_state
        H += H_initial_state.to(torch.float)
        S += S_initial_state.to(torch.float)

    o = torch.zeros_like(v)
    for i in range(0, T):
        q_i, k_i, v_i, g_i, bk_i, bv_i, lamb_i, alpha_i = q[:, i], k[:, i], v[:, i], g[:, i], bk[:, i], bv[:, i], lamb[:, i], alpha[:, i]
        gk_i = bk_i * k_i
        gv_i = bv_i * v_i

        # state updating
        H = H * g_i.exp()[..., None, :]
        S = S * g_i.exp()[..., None]
        H = H + torch.einsum('b h k, b h K -> b h k K', gk_i, gk_i)
        S = S + torch.einsum('b h k, b h v -> b h k v', gk_i, gv_i)

        # H readout and nonlinear modulation
        q_star_i = q_i - torch.einsum('b h k q, b h q -> b h k', H, q_i)
        q_star_i = torch.einsum('h r k, b h k -> b h r', v_, q_star_i)
        q_star_i = F.gelu(q_star_i)
        q_star_i = torch.einsum('h k r, b h r -> b h k', u_, q_star_i)
        q_star_i = lamb_i * q_i + q_star_i
        q_tilde_i = alpha_i[..., None] * q_i + (1 - alpha_i[..., None]) * q_star_i

        # S readout
        o[:, i] = torch.einsum('b h k, b h k v -> b h v', q_tilde_i, S)

    if not output_final_state:
        H, S = None, None

    return o.to(dtype), (H, S)

def naive_chunk_gahn(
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
    scale: float | None = None,
    initial_state: Tuple[torch.Tensor, torch.Tensor] | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64
):
    r"""
    Args:
        q (torch.Tensor):
            Queries of shape ``[B, T, H, K]``.
        k (torch.Tensor):
            Keys of shape ``[B, T, H, K]``.
        v (torch.Tensor):
            Values of shape ``[B, T, HV, V]``. ``HV`` must be divisible by ``H``.
        g (torch.Tensor):
            Per-dimension decay gates (log-space) of shape ``[B, T, HV, K]``.
        bk (torch.Tensor):
            input gating on the key side of shape ``[B, T, HV, K]``.
        bv (torch.Tensor):
            input gating on the value side of shape ``[B, T, HV, V]``.
        lamb (torch.Tensor):
            query gating of shape ``[B, T, HV, K]``.
        alpha (torch.Tensor):
            alpha gating of shape ``[B, T, HV]``.
        u_ (torch.Tensor):
            low rank adaptor of shape ``[HV, K, R]``.
        v_ (torch.Tensor):
            low rank adaptor of shape ``[HV, R, K]``.
        scale (Optional[float]):
            Scale factor. Defaults to ``1 / sqrt(K)``.
        initial_state (Optional[Tuple[torch.Tensor, torch.Tensor]]):
            Initial states ``(H, S)`` of shapes ``[B, HV, K, K]`` and
            ``[B, HV, K, V]``.
        output_final_state (bool):
            Whether to return the final state.
        chunk_size (int):
            Chunk size for the chunked computation. Default: 64.

    Returns:
        A tuple ``(o, (H, S))`` where ``o`` has shape ``[B, T, HV, V]`` and
        ``H``, ``S`` have shapes ``[B, HV, K, K]`` and ``[B, HV, K, V]`` if
        ``output_final_state`` else both ``None``.
    """
    dtype = v.dtype
    B, T, H, K, HV, V = *q.shape, v.shape[2], v.shape[-1]
    G = HV // H
    if scale is None:
        scale = K ** -0.5

    q, k, v, g, bk, bv, lamb, alpha, u_, v_ = map(lambda x: x.to(torch.float), [q, k, v, g, bk, bv, lamb, alpha, u_, v_])
    q = q.repeat_interleave(G, dim=2) * scale   # [B, T, HV, K]
    k = k.repeat_interleave(G, dim=2)           # [B, T, HV, K]

    H_initial_state, S_initial_state = None, None
    if initial_state:
        H_initial_state, S_initial_state = initial_state

    '''
    unlike most other attention variants that need new kernel implementations, GAHN can be directly implemented
    with existing GLA kernels, which we utilize to implement the `naive chunk` here.
    However, using this implementation as the kernel implementation is not efficient enough, since
    1. Current GLA kernel does not support use_qk_l2norm_in_kernel, use_gate_in_kernel,
    use_beta_sigmoid_in_kernel options.
    2. Also the beta gatings (bk, bv) is not executed within the autograd function, so lower memory utilization.
    3. the nonlinear modulation on query requires lots of small torch operations.
    '''

    gk = bk * k
    gv = bv * v

    # H state anti-hebbian updating & readout
    # since `scale` is already folded into q
    # above, the internal GLA scale must be 1.0
    q_star, H_state = chunk_gla(
        q, gk, gk, g, 1.0,
        initial_state=H_initial_state.to(torch.float) if H_initial_state is not None else None,
        output_final_state=output_final_state,
        state_v_first=True,
    )

    # nonlinear modulation on the query
    q_star = q - q_star
    q_star = torch.einsum('h r k, b t h k -> b t h r', v_, q_star)
    q_star = F.gelu(q_star)
    q_star = torch.einsum('h k r, b t h r -> b t h k', u_, q_star)
    q_star = lamb * q + q_star
    q_tilde = alpha[..., None] * q + (1. - alpha[..., None]) * q_star

    # S state hebbian updating & readout
    o, S_state = chunk_gla(
        q_tilde, gk, gv, g, 1.0,
        initial_state=S_initial_state.to(torch.float) if S_initial_state is not None else None,
        output_final_state=output_final_state,
    )

    if not output_final_state:
        H_state, S_state = None, None

    return o.to(dtype), (H_state, S_state)
