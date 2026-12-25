# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import torch.nn.functional as F


def naive_recurrent_simple_gahd(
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
    state_v_first: bool = False,
    use_modulation: bool = True,
) -> tuple[torch.Tensor, tuple[torch.Tensor | None, torch.Tensor | None]]:
    r"""Recurrent reference implementation of the simple gated anti-Hebbian delta rule.

    Args:
        q (torch.Tensor):
            Queries of shape ``[B, T, H, K]``.
        k (torch.Tensor):
            Keys of shape ``[B, T, H, K]``.
        v (torch.Tensor):
            Values of shape ``[B, T, HV, V]``. ``HV`` must be divisible by ``H``.
        g_h (torch.Tensor):
            Per-dimension decay gates (log space) for the anti-Hebbian state of shape ``[B, T, HV, K]``.
        g_s (torch.Tensor):
            Per-dimension decay gates (log space) for the delta memory of shape ``[B, T, HV, K]``.
        beta_h (torch.Tensor):
            Scalar input gates for the anti-Hebbian state of shape ``[B, T, HV]``.
        beta_s (torch.Tensor):
            Scalar input gates for the delta memory of shape ``[B, T, HV]``.
        lamb (torch.Tensor, Optional):
            Query skip gating vector of shape ``[B, T, HV, K]``. Required when ``use_modulation=True``.
        alpha (torch.Tensor):
            Scalar mixing weight for the scaled query of shape ``[B, T, HV]``.
        u_ (torch.Tensor, Optional):
            Low-rank read-out of shape ``[HV, K, R]``. Required when ``use_modulation=True``.
        v_ (torch.Tensor, Optional):
            Low-rank write-in of shape ``[HV, R, K]``. Required when ``use_modulation=True``.
        scale (float, Optional):
            Scale factor applied to ``q`` before Stage 1. Default: ``1 / sqrt(K)``.
        initial_state (tuple[torch.Tensor, torch.Tensor], Optional):
            Initial states ``(H0, S0)`` in ``float32``. Both are stored key-first (``[B, HV, K, K]`` and
            ``[B, HV, K, V]``) when ``state_v_first=False``, or value-first (``[B, HV, K, K]`` and
            ``[B, HV, V, K]``) when ``state_v_first=True``. Default: `None`.
        output_final_state (bool, Optional):
            Whether to return the final states ``(H_T, S_T)``. Default: `False`.
        state_v_first (bool, Optional):
            Whether ``initial_state`` and ``final_state`` use value-first layout ``(H_t, S_t)`` instead of
            the default key-first layout ``(H_t^T, S_t^T)``. Default: `False`.
        use_modulation (bool, Optional):
            Whether to apply per-channel query scaling and low-rank nonlinear modulation.
            When `False`, uses linear anti-Hebbian readout ``q_hat - (1 - alpha) * H_t q_hat``.
            Default: `True`.

    Returns:
        o (torch.Tensor):
            Output of shape ``[B, T, HV, V]``.
        final_state (tuple[torch.Tensor | None, torch.Tensor | None]):
            Final states ``(H_T, S_T)`` in ``float32`` matching ``state_v_first`` if ``output_final_state``
            else ``(None, None)``.
    """
    dtype = v.dtype
    assert q.ndim == 4, f"q must be 4D [B, T, H, K], got shape {tuple(q.shape)}"
    assert v.ndim == 4, f"v must be 4D [B, T, HV, V], got shape {tuple(v.shape)}"
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    assert q.shape == k.shape, f"q and k must have the same shape, got q={q.shape} vs k={k.shape}"
    assert v.shape[:2] == (B, T), f"v must have leading shape {(B, T)}, got {tuple(v.shape[:2])}"
    assert HV % H == 0, f"HV ({HV}) must be divisible by H ({H})"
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

    if initial_state is not None:
        assert isinstance(initial_state, tuple) and len(initial_state) == 2, (
            "`initial_state` must be a tuple of (H0, S0)."
        )
        H_init, S_init = initial_state
        expected_s_shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
        assert H_init.shape == (B, HV, K, K), (
            f"H0 must have shape {(B, HV, K, K)}, got {tuple(H_init.shape)}"
        )
        assert S_init.shape == expected_s_shape, (
            f"S0 must have shape {expected_s_shape} for state_v_first={state_v_first}, got {tuple(S_init.shape)}"
        )
        assert H_init.dtype == torch.float32 and S_init.dtype == torch.float32, (
            f"initial_state tensors must be float32, got {H_init.dtype} and {S_init.dtype}"
        )

    G = HV // H
    if scale is None:
        scale = K ** -0.5

    q, k, v, g_h, g_s, beta_h, beta_s, alpha = map(
        lambda x: x.to(torch.float),
        (q, k, v, g_h, g_s, beta_h, beta_s, alpha),
    )
    if use_modulation:
        lamb, u_, v_ = (x.to(torch.float) for x in (lamb, u_, v_))
    q = q.repeat_interleave(G, dim=2) * scale
    k = k.repeat_interleave(G, dim=2)

    # internal states use key-first layout storing H_t^T [B, HV, K, K] and S_t^T [B, HV, K, V]
    H_state = k.new_zeros(B, HV, K, K)
    S = k.new_zeros(B, HV, K, V)
    if initial_state is not None:
        H_init, S_init = initial_state
        H_init = H_init.to(torch.float)
        S_init = S_init.to(torch.float)
        if state_v_first:
            H_init = H_init.transpose(-1, -2)
            S_init = S_init.transpose(-1, -2)
        H_state = H_state + H_init
        S = S + S_init

    o = torch.zeros_like(v)
    for i in range(T):
        q_i, k_i, v_i = q[:, i], k[:, i], v[:, i]
        g_h_i, g_s_i = g_h[:, i], g_s[:, i]
        beta_h_i, beta_s_i = beta_h[:, i], beta_s[:, i]
        alpha_i = alpha[:, i]

        # stage 1: anti-Hebbian state H_t^T = Diag(gamma^H_t) H_{t-1}^T + beta^H_t k_t k_t^T
        H_state = H_state * g_h_i.exp()[..., :, None]
        H_state = H_state + (beta_h_i[..., None] * k_i)[..., :, None] * k_i[..., None, :]

        # readout H_t q_hat_t and apply either nonlinear or linear anti-Hebbian modulation
        o_a_i = torch.einsum('bhj,bhji->bhi', q_i, H_state)
        if use_modulation:
            lamb_i = lamb[:, i]
            d_i = q_i - o_a_i
            q_star_i = torch.einsum('hrk,bhk->bhr', v_, d_i)
            q_star_i = F.gelu(q_star_i, approximate='none')
            q_star_i = torch.einsum('hkr,bhr->bhk', u_, q_star_i)
            q_star_i = lamb_i * q_i + q_star_i
            q_tilde_i = alpha_i[..., None] * q_i + (1 - alpha_i[..., None]) * q_star_i
        else:
            q_tilde_i = q_i - (1.0 - alpha_i[..., None]) * o_a_i

        # stage 2: delta memory S_t^T (exact KDA recurrence)
        S = S * g_s_i.exp()[..., :, None]
        v_new_i = v_i - torch.einsum('bhk,bhkv->bhv', k_i, S)
        S = S + (beta_s_i[..., None] * k_i)[..., :, None] * v_new_i[..., None, :]
        o[:, i] = torch.einsum('bhk,bhkv->bhv', q_tilde_i, S)

    if output_final_state:
        if state_v_first:
            H_state = H_state.transpose(-1, -2).contiguous()
            S = S.transpose(-1, -2).contiguous()
    else:
        H_state, S = None, None

    return o.to(dtype), (H_state, S)
