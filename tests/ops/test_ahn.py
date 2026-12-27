# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fla.ops.ahn import chunk_ahn, fused_recurrent_ahn, naive_recurrent_ahn
from fla.utils import IS_NPU, assert_close, device

pytestmark = pytest.mark.skipif(
    IS_NPU or not torch.cuda.is_available(),
    reason="AHN kernels require CUDA",
)


def _make_inputs(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    dtype: torch.dtype,
    with_g_h: bool = True,
    with_beta_h: bool = False,
    with_init: bool = False,
    state_v_first: bool = False,
    seed: int = 42,
):
    torch.manual_seed(seed)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, HV, V, device=device, dtype=dtype)
    g_s = (F.logsigmoid(torch.randn(B, T, HV, K, device=device, dtype=torch.float32)) / 4.0).to(dtype)
    eta = (2.0 * torch.sigmoid(torch.randn(B, T, HV, device=device, dtype=torch.float32))).to(dtype)
    g_h = (
        (F.logsigmoid(torch.randn(B, T, HV, device=device, dtype=torch.float32)) / 8.0).to(dtype)
        if with_g_h
        else None
    )
    beta_h = (
        torch.sigmoid(torch.randn(B, T, HV, device=device, dtype=torch.float32)).to(dtype)
        if with_beta_h
        else None
    )
    if with_init:
        h_raw = torch.randn(B, HV, K, K, device=device, dtype=torch.float32) * 0.1
        h0 = torch.matmul(h_raw, h_raw.transpose(-1, -2))
        z0 = torch.rand(B, HV, device=device, dtype=torch.float32) + 0.5
        s_shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
        s0 = torch.randn(s_shape, device=device, dtype=torch.float32) * 0.1
        init = (h0, z0, s0)
    else:
        init = None
    return q, k, v, g_s, eta, g_h, beta_h, init


@pytest.mark.parametrize("T", [1, 37, 64, 100, 192])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_g_h", [True, False])
@pytest.mark.parametrize("with_beta_h", [False, True])
@pytest.mark.parametrize("state_v_first", [False, True])
def test_chunk_ahn_matches_naive_fwd_bwd(
    T: int,
    dtype: torch.dtype,
    with_g_h: bool,
    with_beta_h: bool,
    state_v_first: bool,
):
    B, H, HV, K, V = 2, 2, 2, 64, 64
    q, k, v, g_s, eta, g_h, beta_h, init = _make_inputs(
        B, T, H, HV, K, V, dtype,
        with_g_h=with_g_h, with_beta_h=with_beta_h,
        with_init=True, state_v_first=state_v_first,
    )
    # Use fp32 reference with exact same inputs
    ref_args = dict(
        q=q.detach().float().requires_grad_(True),
        k=k.detach().float().requires_grad_(True),
        v=v.detach().float().requires_grad_(True),
        g_s=g_s.detach().float().requires_grad_(True),
        eta=eta.detach().float().requires_grad_(True),
        g_h=None if g_h is None else g_h.detach().float().requires_grad_(True),
        beta_h=None if beta_h is None else beta_h.detach().float().requires_grad_(True),
        initial_state=tuple(t.detach().clone().requires_grad_(True) for t in init),
        output_final_state=True,
        state_v_first=state_v_first,
    )
    tri_args = dict(
        q=q.detach().clone().requires_grad_(True),
        k=k.detach().clone().requires_grad_(True),
        v=v.detach().clone().requires_grad_(True),
        g_s=g_s.detach().clone().requires_grad_(True),
        eta=eta.detach().clone().requires_grad_(True),
        g_h=None if g_h is None else g_h.detach().clone().requires_grad_(True),
        beta_h=None if beta_h is None else beta_h.detach().clone().requires_grad_(True),
        initial_state=tuple(t.detach().clone().requires_grad_(True) for t in init),
        output_final_state=True,
        state_v_first=state_v_first,
    )

    o_ref, (h_ref, z_ref, s_ref) = naive_recurrent_ahn(**ref_args)
    o_tri, (h_tri, z_tri, s_tri) = chunk_ahn(**tri_args)

    do = torch.randn_like(o_ref)
    dh = torch.randn_like(h_ref) * 0.1
    dz = torch.randn_like(z_ref) * 0.1
    ds = torch.randn_like(s_ref) * 0.1

    loss_ref = (o_ref * do).sum() + (h_ref * dh).sum() + (z_ref * dz).sum() + (s_ref * ds).sum()
    loss_tri = (o_tri.float() * do).sum() + (h_tri * dh).sum() + (z_tri * dz).sum() + (s_tri * ds).sum()
    loss_ref.backward()
    loss_tri.backward()

    tol = 0.005 if dtype == torch.float32 else 0.05
    assert_close("o", o_ref, o_tri.float(), tol)
    assert_close("ht", h_ref, h_tri, tol)
    assert_close("zt", z_ref, z_tri, 1e-4)
    assert_close("st", s_ref, s_tri, tol)

    gtol = 0.01 if dtype == torch.float32 else 0.08
    for name in ("q", "k", "v", "g_s", "eta", "g_h", "beta_h"):
        if ref_args[name] is None:
            continue
        assert_close(f"d{name}", ref_args[name].grad, tri_args[name].grad.float(), gtol)
    for idx, name in enumerate(("h0", "z0", "s0")):
        assert_close(
            f"d{name}",
            ref_args["initial_state"][idx].grad,
            tri_args["initial_state"][idx].grad,
            gtol,
        )


@pytest.mark.parametrize("state_v_first", [False, True])
def test_chunk_ahn_gva_custom_scale_lam0(state_v_first: bool):
    B, T, H, HV, K, V = 2, 75, 2, 4, 64, 48
    q, k, v, g_s, eta, g_h, beta_h, init = _make_inputs(
        B, T, H, HV, K, V, torch.float32, with_g_h=True, with_beta_h=True,
        with_init=True, state_v_first=state_v_first, seed=7,
    )
    o_ref, (h_ref, z_ref, s_ref) = naive_recurrent_ahn(
        q, k, v, g_s, eta, g_h=g_h, beta_h=beta_h, lam0=0.5, scale=0.25,
        initial_state=init, output_final_state=True, state_v_first=state_v_first,
    )
    o_tri, (h_tri, z_tri, s_tri) = chunk_ahn(
        q, k, v, g_s, eta, g_h=g_h, beta_h=beta_h, lam0=0.5, scale=0.25,
        initial_state=init, output_final_state=True, state_v_first=state_v_first,
    )
    assert_close("o", o_ref, o_tri, 0.005)
    assert_close("ht", h_ref, h_tri, 0.005)
    assert_close("zt", z_ref, z_tri, 1e-4)
    assert_close("st", s_ref, s_tri, 0.005)


@pytest.mark.parametrize("with_g_h", [True, False])
def test_chunk_ahn_varlen_cu_seqlens(with_g_h: bool):
    torch.manual_seed(11)
    cu_seqlens = torch.tensor([0, 29, 93, 140], device=device, dtype=torch.long)
    T = int(cu_seqlens[-1].item())
    N = len(cu_seqlens) - 1
    H, HV, K, V = 2, 4, 64, 64
    q, k, v, g_s, eta, g_h, beta_h, _ = _make_inputs(
        1, T, H, HV, K, V, torch.float32, with_g_h=with_g_h, with_beta_h=True, seed=11
    )
    h_raw = torch.randn(N, HV, K, K, device=device, dtype=torch.float32) * 0.1
    h0 = torch.matmul(h_raw, h_raw.transpose(-1, -2))
    z0 = torch.rand(N, HV, device=device, dtype=torch.float32) + 0.5
    s0 = torch.randn(N, HV, K, V, device=device, dtype=torch.float32) * 0.1

    ref_q = q.detach().clone().requires_grad_(True)
    tri_q = q.detach().clone().requires_grad_(True)
    ref_g_h = None if g_h is None else g_h.detach().clone().requires_grad_(True)
    tri_g_h = None if g_h is None else g_h.detach().clone().requires_grad_(True)

    o_ref, (h_ref, z_ref, s_ref) = naive_recurrent_ahn(
        ref_q, k, v, g_s, eta, g_h=ref_g_h, beta_h=beta_h,
        initial_state=(h0, z0, s0), output_final_state=True, cu_seqlens=cu_seqlens,
    )
    o_tri, (h_tri, z_tri, s_tri) = chunk_ahn(
        tri_q, k, v, g_s, eta, g_h=tri_g_h, beta_h=beta_h,
        initial_state=(h0, z0, s0), output_final_state=True, cu_seqlens=cu_seqlens,
    )
    assert_close("o", o_ref, o_tri, 0.005)
    assert_close("ht", h_ref, h_tri, 0.005)
    assert_close("zt", z_ref, z_tri, 1e-4)
    assert_close("st", s_ref, s_tri, 0.005)

    do = torch.randn_like(o_ref)
    (o_ref * do).sum().backward()
    (o_tri * do).sum().backward()
    assert_close("dq", ref_q.grad, tri_q.grad, 0.01)
    if with_g_h:
        assert_close("dg_h", ref_g_h.grad, tri_g_h.grad, 0.01)


def test_chunk_ahn_repetitive_key_bf16_stability():
    torch.manual_seed(99)
    B, T, H, HV, K, V = 1, 2048, 4, 4, 128, 128
    base_k = F.normalize(torch.randn(B, 1, H, K, device=device), dim=-1)
    k = (base_k + 0.01 * torch.randn(B, T, H, K, device=device)).to(torch.bfloat16).requires_grad_(True)
    q = torch.randn(B, T, H, K, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, T, HV, V, device=device, dtype=torch.bfloat16, requires_grad=True)
    g_s = (F.logsigmoid(torch.randn(B, T, HV, K, device=device)) / 16.0).to(torch.bfloat16).requires_grad_(True)
    eta = torch.full((B, T, HV), 1.9, device=device, dtype=torch.bfloat16, requires_grad=True)
    g_h = torch.full((B, T, HV), -0.001, device=device, dtype=torch.bfloat16, requires_grad=True)

    o, (ht, zt, st) = chunk_ahn(q, k, v, g_s, eta, g_h=g_h, output_final_state=True)
    assert torch.isfinite(o).all() and torch.isfinite(ht).all() and torch.isfinite(zt).all() and torch.isfinite(st).all()
    assert o.float().norm().item() < 1e4
    o.float().pow(2).mean().backward()
    for name, t in (("q", q), ("k", k), ("v", v), ("g_s", g_s), ("eta", eta), ("g_h", g_h)):
        assert t.grad is not None and torch.isfinite(t.grad).all(), f"non-finite grad for {name}"


@pytest.mark.parametrize("with_g_h", [True, False])
@pytest.mark.parametrize("with_beta_h", [False, True])
@pytest.mark.parametrize("state_v_first", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_recurrent_ahn_matches_naive(
    with_g_h: bool,
    with_beta_h: bool,
    state_v_first: bool,
    dtype: torch.dtype,
):
    B, T, H, HV, K, V = 2, 73, 2, 4, 64, 48
    q, k, v, g_s, eta, g_h, beta_h, init = _make_inputs(
        B, T, H, HV, K, V, dtype,
        with_g_h=with_g_h, with_beta_h=with_beta_h,
        with_init=True, state_v_first=state_v_first, seed=21,
    )
    with torch.no_grad():
        o_ref, (h_ref, z_ref, s_ref) = naive_recurrent_ahn(
            q.float(), k.float(), v.float(), g_s.float(), eta.float(),
            g_h=None if g_h is None else g_h.float(),
            beta_h=None if beta_h is None else beta_h.float(),
            initial_state=init, output_final_state=True, state_v_first=state_v_first,
        )
        o_rec, (h_rec, z_rec, s_rec) = fused_recurrent_ahn(
            q, k, v, g_s, eta, g_h=g_h, beta_h=beta_h,
            initial_state=init, output_final_state=True, state_v_first=state_v_first,
        )
    tol = 1e-3 if dtype == torch.float32 else 0.03
    assert_close("o", o_ref, o_rec.float(), tol)
    assert_close("ht", h_ref, h_rec, tol)
    assert_close("zt", z_ref, z_rec, 1e-4)
    assert_close("st", s_ref, s_rec, tol)


@pytest.mark.parametrize("with_g_h", [True, False])
@pytest.mark.parametrize("state_v_first", [False, True])
def test_ahn_chunk_prefill_recurrent_decode_chaining(with_g_h: bool, state_v_first: bool):
    B, T, prefill, H, HV, K, V = 2, 90, 70, 2, 4, 64, 64
    q, k, v, g_s, eta, g_h, beta_h, init = _make_inputs(
        B, T, H, HV, K, V, torch.float32,
        with_g_h=with_g_h, with_beta_h=True,
        with_init=True, state_v_first=state_v_first, seed=31,
    )
    with torch.no_grad():
        o_full, (h_full, z_full, s_full) = chunk_ahn(
            q, k, v, g_s, eta, g_h=g_h, beta_h=beta_h,
            initial_state=init, output_final_state=True, state_v_first=state_v_first,
        )
        o_pre, state = chunk_ahn(
            q[:, :prefill], k[:, :prefill], v[:, :prefill], g_s[:, :prefill], eta[:, :prefill],
            g_h=None if g_h is None else g_h[:, :prefill],
            beta_h=beta_h[:, :prefill],
            initial_state=init, output_final_state=True, state_v_first=state_v_first,
        )
        outs = [o_pre]
        for t in range(prefill, T):
            o_t, state = fused_recurrent_ahn(
                q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1],
                g_s[:, t : t + 1], eta[:, t : t + 1],
                g_h=None if g_h is None else g_h[:, t : t + 1],
                beta_h=beta_h[:, t : t + 1],
                initial_state=state, output_final_state=True, state_v_first=state_v_first,
            )
            outs.append(o_t)
        o_chain = torch.cat(outs, dim=1)
        h_chain, z_chain, s_chain = state

    assert_close("o", o_full, o_chain, 1e-3)
    assert_close("ht", h_full, h_chain, 1e-3)
    assert_close("zt", z_full, z_chain, 1e-5)
    assert_close("st", s_full, s_chain, 1e-3)


def test_fused_recurrent_ahn_varlen_cu_seqlens():
    torch.manual_seed(17)
    cu_seqlens = torch.tensor([0, 19, 51, 88], device=device, dtype=torch.long)
    T = int(cu_seqlens[-1].item())
    N = len(cu_seqlens) - 1
    H, HV, K, V = 2, 4, 64, 64
    q, k, v, g_s, eta, g_h, beta_h, _ = _make_inputs(
        1, T, H, HV, K, V, torch.float32, with_g_h=True, with_beta_h=True, seed=17
    )
    h_raw = torch.randn(N, HV, K, K, device=device, dtype=torch.float32) * 0.1
    h0 = torch.matmul(h_raw, h_raw.transpose(-1, -2))
    z0 = torch.rand(N, HV, device=device, dtype=torch.float32) + 0.5
    s0 = torch.randn(N, HV, K, V, device=device, dtype=torch.float32) * 0.1
    with torch.no_grad():
        o_ref, (h_ref, z_ref, s_ref) = naive_recurrent_ahn(
            q, k, v, g_s, eta, g_h=g_h, beta_h=beta_h,
            initial_state=(h0, z0, s0), output_final_state=True, cu_seqlens=cu_seqlens,
        )
        o_rec, (h_rec, z_rec, s_rec) = fused_recurrent_ahn(
            q, k, v, g_s, eta, g_h=g_h, beta_h=beta_h,
            initial_state=(h0, z0, s0), output_final_state=True, cu_seqlens=cu_seqlens,
        )
    assert_close("o", o_ref, o_rec, 1e-3)
    assert_close("ht", h_ref, h_rec, 1e-3)
    assert_close("zt", z_ref, z_rec, 1e-5)
    assert_close("st", s_ref, s_rec, 1e-3)
