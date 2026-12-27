# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.ops.ccq import (
    chunk_ccq_gdn,
    chunk_ccq_gla,
    fused_chunk_ccq_gdn,
    fused_chunk_ccq_gla,
    fused_recurrent_ccq_gdn,
    fused_recurrent_ccq_gla,
)
from fla.ops.ccq.clean import _ccq_compute_z_and_sum_kk, _CCQCleanQ
from fla.ops.ccq.fused_read import fused_ccq_clean_read
from fla.ops.ccq.naive import naive_ccq_clean, naive_ccq_gdn, naive_ccq_gla
from fla.utils import assert_close, device


def _make_inputs(B: int, T: int, H: int, K: int, varlen: bool, dtype: torch.dtype):
    if varlen:
        assert B >= 2
        # split total length T into B non-empty segments
        base = T // B
        lens = [base] * B
        lens[-1] += T - base * B
        cu_seqlens = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.long, device=device)
        shape = (1, T, H, K)
        N = B
    else:
        cu_seqlens = None
        shape = (B, T, H, K)
        N = B
    return shape, N, cu_seqlens


def _tol_for_dtype(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 0.005, 0.01
    if dtype == torch.float16:
        return 0.008, 0.015
    return 0.02, 0.03


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'varlen', 'subtract_mean', 'use_init_state', 'pos_mode', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-var{}-mean{}-init{}-pos{}-{}".format(*test))
        for test in [
            (2, 63, 2, 64, False, True, False, 'zero', torch.float32),
            (2, 129, 3, 64, False, False, True, 'scalar', torch.float32),
            (2, 130, 2, 128, True, True, True, 'tensor', torch.float32),
            (1, 257, 2, 256, False, True, False, 'scalar', torch.bfloat16),
            (2, 193, 2, 320, True, True, True, 'tensor', torch.float32),
            (2, 128, 2, 128, False, True, True, 'zero', torch.float16),
            (2, 140, 2, 64, True, False, False, 'scalar', torch.bfloat16),
        ]
    ],
)
def test_clean_and_fused_read(
    B: int,
    T: int,
    H: int,
    K: int,
    varlen: bool,
    subtract_mean: bool,
    use_init_state: bool,
    pos_mode: str,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    shape, N, cu_seqlens = _make_inputs(B, T, H, K, varlen, dtype)
    q = F.normalize(torch.randn(shape, device=device, dtype=dtype), p=2, dim=-1).detach().requires_grad_(True)
    k = F.normalize(torch.randn(shape, device=device, dtype=dtype), p=2, dim=-1).detach().requires_grad_(True)
    lam = torch.rand(shape[:3] + (1,), device=device, dtype=dtype).detach().requires_grad_(True)
    cov0 = (
        torch.randn(N, H, K, K, device=device, dtype=torch.float32) * 0.05
        if use_init_state
        else None
    )
    mean0 = (
        torch.randn(N, H, K, device=device, dtype=torch.float32) * 0.1
        if (use_init_state and subtract_mean)
        else None
    )
    if cov0 is not None:
        cov0 = (cov0 @ cov0.transpose(-1, -2)).detach().requires_grad_(True)
    if mean0 is not None:
        mean0 = mean0.detach().requires_grad_(True)

    if pos_mode == 'zero':
        pos_off = 0
    elif pos_mode == 'scalar':
        pos_off = 17
    else:
        pos_off = torch.arange(1, N + 1, device=device, dtype=torch.int64) * 9

    do = torch.randn_like(q)
    d_cov_t = torch.randn(N, H, K, K, device=device, dtype=torch.float32) * 0.1
    d_mean_t = torch.randn(N, H, K, device=device, dtype=torch.float32) * 0.1 if subtract_mean else None

    def _run_bwd(qc, cov_t, mean_t):
        loss = (qc.float() * do.float()).sum()
        if cov_t is not None:
            loss = loss + (cov_t.float() * d_cov_t).sum()
        if mean_t is not None:
            loss = loss + (mean_t.float() * d_mean_t).sum()
        loss.backward()

    ref_q, ref_k, ref_l = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True), lam.detach().clone().requires_grad_(True)
    ref_cov0 = None if cov0 is None else cov0.detach().clone().requires_grad_(True)
    ref_mean0 = None if mean0 is None else mean0.detach().clone().requires_grad_(True)
    ref_qc, ref_cov, ref_mean = naive_ccq_clean(
        q=ref_q,
        k=ref_k,
        lambda_h=ref_l,
        initial_cov_state=ref_cov0,
        initial_mean_state=ref_mean0,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        position_offset=pos_off,
        subtract_mean=subtract_mean,
    )
    _run_bwd(ref_qc, ref_cov, ref_mean)

    fwd_tol, bwd_tol = _tol_for_dtype(dtype)

    for impl_name in ('stock', 'fused'):
        iq = q.detach().clone().requires_grad_(True)
        ik = k.detach().clone().requires_grad_(True)
        il = lam.detach().clone().requires_grad_(True)
        icov0 = None if cov0 is None else cov0.detach().clone().requires_grad_(True)
        imean0 = None if mean0 is None else mean0.detach().clone().requires_grad_(True)
        if impl_name == 'stock':
            z, cov_t = _ccq_compute_z_and_sum_kk(
                q=iq,
                k=ik,
                output_final_state=True,
                cu_seqlens=cu_seqlens,
                initial_state=icov0,
            )
            qc, mean_t = _CCQCleanQ.apply(
                iq, ik, z, il, pos_off, imean0, True, subtract_mean, cu_seqlens,
            )
        else:
            qc, cov_t, mean_t = fused_ccq_clean_read(
                iq,
                ik,
                il,
                position_offset=pos_off,
                initial_cov_state=icov0,
                initial_mean_state=imean0,
                output_final_state=True,
                subtract_mean=subtract_mean,
                cu_seqlens=cu_seqlens,
            )
        _run_bwd(qc, cov_t, mean_t)

        assert_close(f'{impl_name}.qc', ref_qc, qc, fwd_tol)
        assert_close(f'{impl_name}.cov', ref_cov, cov_t, fwd_tol)
        if subtract_mean:
            assert_close(f'{impl_name}.mean', ref_mean, mean_t, fwd_tol)
        else:
            assert mean_t is None
        assert_close(f'{impl_name}.dq', ref_q.grad, iq.grad, bwd_tol)
        assert_close(f'{impl_name}.dk', ref_k.grad, ik.grad, bwd_tol)
        assert_close(f'{impl_name}.dl', ref_l.grad, il.grad, bwd_tol)
        if icov0 is not None:
            assert_close(f'{impl_name}.dcov0', ref_cov0.grad, icov0.grad, bwd_tol)
        if imean0 is not None:
            assert_close(f'{impl_name}.dmean0', ref_mean0.grad, imean0.grad, bwd_tol)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'varlen', 'subtract_mean', 'enable_ccq', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-V{}-var{}-mean{}-ccq{}-{}".format(*test))
        for test in [
            (2, 129, 2, 64, 64, False, True, True, torch.float16),
            (2, 131, 2, 64, 128, True, True, True, torch.bfloat16),
            (1, 160, 2, 128, 128, False, False, True, torch.bfloat16),
            (2, 129, 2, 64, 64, False, True, False, torch.float16),
            (2, 130, 2, 64, 64, True, True, True, torch.float32),
        ]
    ],
)
def test_chunk_ccq_gdn(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    varlen: bool,
    subtract_mean: bool,
    enable_ccq: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    shape, N, cu_seqlens = _make_inputs(B, T, H, K, varlen, dtype)
    v_shape = (*shape[:3], V)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn(v_shape, device=device, dtype=dtype)
    lam = torch.rand(shape[:3] + (1,), device=device, dtype=dtype) * 0.2
    g = F.logsigmoid(torch.rand(shape[:3], device=device, dtype=torch.float32))
    beta = torch.rand(shape[:3], device=device, dtype=dtype).sigmoid()
    do = torch.randn(v_shape, device=device, dtype=dtype)

    ref_args = {name: t.detach().clone().requires_grad_(True) for name, t in (('q', q), ('k', k), ('v', v), ('lam', lam), ('g', g), ('beta', beta))}
    ref_o, ref_ht, ref_cov, ref_mean = naive_ccq_gdn(
        q=ref_args['q'],
        k=ref_args['k'],
        v=ref_args['v'],
        lambda_h=ref_args['lam'],
        g=ref_args['g'],
        beta=ref_args['beta'],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        subtract_mean=subtract_mean,
        enable_ccq=enable_ccq,
    )
    (ref_o.float() * do.float()).sum().backward()

    fwd_tol, bwd_tol = (0.008, 0.02) if dtype == torch.float16 else ((0.02, 0.04) if dtype == torch.bfloat16 else (0.005, 0.01))
    for name, fn in (('chunk', chunk_ccq_gdn), ('fused_chunk', fused_chunk_ccq_gdn)):
        args = {k_name: t.detach().clone().requires_grad_(True) for k_name, t in (('q', q), ('k', k), ('v', v), ('lam', lam), ('g', g), ('beta', beta))}
        o, ht, cov, mean = fn(
            q=args['q'],
            k=args['k'],
            v=args['v'],
            lambda_h=args['lam'],
            g=args['g'],
            beta=args['beta'],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
            subtract_mean=subtract_mean,
            enable_ccq=enable_ccq,
        )
        (o.float() * do.float()).sum().backward()
        assert_close(f'{name}.o', ref_o, o, fwd_tol)
        assert_close(f'{name}.ht', ref_ht, ht, fwd_tol)
        if enable_ccq:
            assert_close(f'{name}.cov', ref_cov, cov, fwd_tol)
            if subtract_mean:
                assert_close(f'{name}.mean', ref_mean, mean, fwd_tol)
            else:
                assert mean is None
            assert_close(f'{name}.dlam', ref_args['lam'].grad, args['lam'].grad, bwd_tol)
        else:
            assert cov is None and mean is None
        assert_close(f'{name}.dq', ref_args['q'].grad, args['q'].grad, bwd_tol)
        assert_close(f'{name}.dk', ref_args['k'].grad, args['k'].grad, bwd_tol)
        assert_close(f'{name}.dv', ref_args['v'].grad, args['v'].grad, bwd_tol)
        assert_close(f'{name}.dg', ref_args['g'].grad, args['g'].grad, bwd_tol)
        assert_close(f'{name}.dbeta', ref_args['beta'].grad, args['beta'].grad, bwd_tol)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'varlen', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-V{}-var{}-{}".format(*test))
        for test in [
            (2, 95, 2, 64, 64, False, torch.float32),
            (2, 96, 2, 64, 128, True, torch.float16),
            (1, 130, 2, 64, 64, False, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_ccq_gdn(B: int, T: int, H: int, K: int, V: int, varlen: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    shape, _, cu_seqlens = _make_inputs(B, T, H, K, varlen, dtype)
    v_shape = (*shape[:3], V)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn(v_shape, device=device, dtype=dtype)
    lam = torch.rand(shape[:3] + (1,), device=device, dtype=dtype) * 0.2
    g = F.logsigmoid(torch.rand(shape[:3], device=device, dtype=torch.float32))
    beta = torch.rand(shape[:3], device=device, dtype=dtype).sigmoid()

    ref_o, ref_ht, ref_cov, ref_mean = naive_ccq_gdn(
        q=q, k=k, v=v, lambda_h=lam, g=g, beta=beta,
        output_final_state=True, use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens,
    )
    tri_o, tri_ht, tri_cov, tri_mean = fused_recurrent_ccq_gdn(
        q=q, k=k, v=v, lambda_h=lam, g=g, beta=beta,
        output_final_state=True, use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens,
    )
    tol = 0.005 if dtype == torch.float32 else (0.008 if dtype == torch.float16 else 0.02)
    assert_close('o', ref_o, tri_o, tol)
    assert_close('ht', ref_ht, tri_ht, tol)
    assert_close('cov', ref_cov, tri_cov, tol)
    assert_close('mean', ref_mean, tri_mean, tol)

    if not varlen:
        split = T // 2
        o1, s1, c1, m1 = chunk_ccq_gdn(
            q=q[:, :split], k=k[:, :split], v=v[:, :split], lambda_h=lam[:, :split],
            g=g[:, :split], beta=beta[:, :split], output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        o2, s2, c2, m2 = fused_recurrent_ccq_gdn(
            q=q[:, split:], k=k[:, split:], v=v[:, split:], lambda_h=lam[:, split:],
            g=g[:, split:], beta=beta[:, split:],
            initial_state=s1, initial_cov_state=c1, initial_mean_state=m1,
            output_final_state=True, use_qk_l2norm_in_kernel=True, position_offset=split,
        )
        assert_close('handoff.o', ref_o, torch.cat([o1, o2], dim=1), tol)
        assert_close('handoff.ht', ref_ht, s2, tol)
        assert_close('handoff.cov', ref_cov, c2, tol)
        assert_close('handoff.mean', ref_mean, m2, tol)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'varlen', 'subtract_mean', 'enable_ccq', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-V{}-var{}-mean{}-ccq{}-{}".format(*test))
        for test in [
            (2, 129, 2, 64, 64, False, True, True, torch.float16),
            (2, 131, 2, 64, 128, True, True, True, torch.bfloat16),
            (1, 160, 2, 128, 128, False, False, True, torch.bfloat16),
            (2, 129, 2, 64, 64, False, True, False, torch.float16),
            (2, 130, 2, 64, 64, True, True, True, torch.float32),
        ]
    ],
)
def test_chunk_ccq_gla(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    varlen: bool,
    subtract_mean: bool,
    enable_ccq: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    shape, _, cu_seqlens = _make_inputs(B, T, H, K, varlen, dtype)
    v_shape = (*shape[:3], V)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn(v_shape, device=device, dtype=dtype)
    lam = torch.rand(shape[:3] + (1,), device=device, dtype=dtype) * 0.2
    g = F.logsigmoid(torch.rand(shape, device=device, dtype=torch.float32)) / 16.0
    do = torch.randn(v_shape, device=device, dtype=dtype)

    ref_args = {name: t.detach().clone().requires_grad_(True) for name, t in (('q', q), ('k', k), ('v', v), ('lam', lam), ('g', g))}
    ref_o, ref_ht, ref_cov, ref_mean = naive_ccq_gla(
        q=ref_args['q'],
        k=ref_args['k'],
        v=ref_args['v'],
        lambda_h=ref_args['lam'],
        g=ref_args['g'],
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        subtract_mean=subtract_mean,
        enable_ccq=enable_ccq,
    )
    (ref_o.float() * do.float()).sum().backward()

    fwd_tol, bwd_tol = (0.008, 0.02) if dtype == torch.float16 else ((0.02, 0.04) if dtype == torch.bfloat16 else (0.005, 0.01))
    for name, fn in (('chunk', chunk_ccq_gla), ('fused_chunk', fused_chunk_ccq_gla)):
        args = {k_name: t.detach().clone().requires_grad_(True) for k_name, t in (('q', q), ('k', k), ('v', v), ('lam', lam), ('g', g))}
        o, ht, cov, mean = fn(
            q=args['q'],
            k=args['k'],
            v=args['v'],
            lambda_h=args['lam'],
            g=args['g'],
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            subtract_mean=subtract_mean,
            enable_ccq=enable_ccq,
        )
        (o.float() * do.float()).sum().backward()
        assert_close(f'{name}.o', ref_o, o, fwd_tol)
        assert_close(f'{name}.ht', ref_ht, ht, fwd_tol)
        if enable_ccq:
            assert_close(f'{name}.cov', ref_cov, cov, fwd_tol)
            if subtract_mean:
                assert_close(f'{name}.mean', ref_mean, mean, fwd_tol)
            else:
                assert mean is None
            assert_close(f'{name}.dlam', ref_args['lam'].grad, args['lam'].grad, bwd_tol)
        else:
            assert cov is None and mean is None
        assert_close(f'{name}.dq', ref_args['q'].grad, args['q'].grad, bwd_tol)
        assert_close(f'{name}.dk', ref_args['k'].grad, args['k'].grad, bwd_tol)
        assert_close(f'{name}.dv', ref_args['v'].grad, args['v'].grad, bwd_tol)
        assert_close(f'{name}.dg', ref_args['g'].grad, args['g'].grad, bwd_tol)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'K', 'V', 'varlen', 'dtype'),
    [
        pytest.param(*test, id="B{}-T{}-H{}-K{}-V{}-var{}-{}".format(*test))
        for test in [
            (2, 95, 2, 64, 64, False, torch.float32),
            (2, 96, 2, 64, 128, True, torch.float16),
            (1, 130, 2, 64, 64, False, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent_ccq_gla(B: int, T: int, H: int, K: int, V: int, varlen: bool, dtype: torch.dtype):
    torch.manual_seed(42)
    shape, _, cu_seqlens = _make_inputs(B, T, H, K, varlen, dtype)
    v_shape = (*shape[:3], V)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn(v_shape, device=device, dtype=dtype)
    lam = torch.rand(shape[:3] + (1,), device=device, dtype=dtype) * 0.2
    g = F.logsigmoid(torch.rand(shape, device=device, dtype=torch.float32)) / 16.0

    ref_o, ref_ht, ref_cov, ref_mean = naive_ccq_gla(
        q=q, k=k, v=v, lambda_h=lam, g=g, output_final_state=True, cu_seqlens=cu_seqlens,
    )
    tri_o, tri_ht, tri_cov, tri_mean = fused_recurrent_ccq_gla(
        q=q, k=k, v=v, lambda_h=lam, gk=g, output_final_state=True, cu_seqlens=cu_seqlens,
    )
    tol = 0.005 if dtype == torch.float32 else (0.008 if dtype == torch.float16 else 0.02)
    assert_close('o', ref_o, tri_o, tol)
    assert_close('ht', ref_ht, tri_ht, tol)
    assert_close('cov', ref_cov, tri_cov, tol)
    assert_close('mean', ref_mean, tri_mean, tol)

    if not varlen:
        split = T // 2
        o1, s1, c1, m1 = chunk_ccq_gla(
            q=q[:, :split], k=k[:, :split], v=v[:, :split], lambda_h=lam[:, :split],
            g=g[:, :split], output_final_state=True,
        )
        o2, s2, c2, m2 = fused_recurrent_ccq_gla(
            q=q[:, split:], k=k[:, split:], v=v[:, split:], lambda_h=lam[:, split:],
            gk=g[:, split:], initial_state=s1, initial_cov_state=c1, initial_mean_state=m1,
            output_final_state=True, position_offset=split,
        )
        assert_close('handoff.o', ref_o, torch.cat([o1, o2], dim=1), tol)
        assert_close('handoff.ht', ref_ht, s2, tol)
        assert_close('handoff.cov', ref_cov, c2, tol)
        assert_close('handoff.mean', ref_mean, m2, tol)
