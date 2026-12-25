# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.ops.gated_antihebb_delta_rule.naive import naive_recurrent_gahd
from fla.ops.kda.gate import naive_kda_gate, naive_kda_lowerbound_gate
from fla.ops.kda.naive import naive_recurrent_kda
from fla.ops.simple_gahd import chunk_simple_gahd, fused_recurrent_simple_gahd, naive_recurrent_simple_gahd
from fla.utils import IS_NPU, assert_close, device

RATIO = 0.005
DG_RATIO = 0.01
GATE_RATIO = 0.02
CUDA_ONLY = pytest.mark.skipif(IS_NPU or not torch.cuda.is_available(), reason='simple GAHD chunk kernels require CUDA')


def _ratio(name: str) -> float:
    if name in ('g_h', 'g_s'):
        return DG_RATIO
    if name in ('beta_h', 'beta_s', 'u_', 'v_'):
        return RATIO * 2
    return RATIO


def _leaves(inputs: dict):
    out = {}
    for name, tensor in inputs.items():
        if isinstance(tensor, tuple):
            out[name] = tuple(x.clone().requires_grad_(True) for x in tensor)
        else:
            out[name] = tensor.clone().requires_grad_(True)
    return out


def _grads(inputs: dict, impl, loss_mask: torch.Tensor | None = None, **impl_kwargs):
    leaves = _leaves(inputs)
    flat_names, flat_leaves = [], []
    for name, leaf in leaves.items():
        if isinstance(leaf, tuple):
            for i, x in enumerate(leaf):
                flat_names.append(f'{name}{i}')
                flat_leaves.append(x)
        else:
            flat_names.append(name)
            flat_leaves.append(leaf)
    if loss_mask is None:
        B, T, HV, V = leaves['v'].shape
        loss_mask = torch.randn(B, T, HV, V, dtype=torch.float32, device=leaves['v'].device)
    out = impl(**leaves, **impl_kwargs)
    loss = (out[0].float() * loss_mask).sum()
    if out[1][0] is not None:
        loss = loss + out[1][0].sum() * 0.1 + out[1][1].sum() * 0.1
    grads = dict(zip(flat_names, torch.autograd.grad(loss, flat_leaves, retain_graph=True)))
    return out, grads


def _mask(B: int, T: int, HV: int, V: int):
    return torch.randn(B, T, HV, V, dtype=torch.float32, device=device)


def _saved_bytes(inputs: dict, **impl_kwargs) -> int:
    leaves = {name: tensor.clone().requires_grad_(True) for name, tensor in inputs.items()}
    total = [0]

    def pack(tensor):
        total[0] += tensor.numel() * tensor.element_size()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        o, _ = chunk_simple_gahd(**leaves, chunk_size=64, **impl_kwargs)
        torch.autograd.grad(o.float().sum(), list(leaves.values()))
    return total[0]


def _make_inputs(B: int, T: int, H: int, HV: int, K: int, V: int, R: int, dtype: torch.dtype, device: str = 'cpu'):
    def gen(*shape):
        return torch.randn(*shape, dtype=dtype, device=device)

    return dict(
        q=F.normalize(gen(B, T, H, K).float(), dim=-1).to(dtype),
        k=F.normalize(gen(B, T, H, K).float(), dim=-1).to(dtype),
        v=gen(B, T, HV, V) * 0.5,
        g_h=F.logsigmoid(gen(B, T, HV, K)),
        g_s=F.logsigmoid(gen(B, T, HV, K)),
        beta_h=torch.sigmoid(gen(B, T, HV)),
        beta_s=torch.sigmoid(gen(B, T, HV)),
        lamb=torch.sigmoid(gen(B, T, HV, K)) * 2.0,
        alpha=torch.sigmoid(gen(B, T, HV)),
        u_=gen(HV, K, R) * 0.2,
        v_=gen(HV, R, K) * 0.2,
    )


def _literal_matrix_form(
    q,
    k,
    v,
    g_h,
    g_s,
    beta_h,
    beta_s,
    lamb,
    alpha,
    u_,
    v_,
    scale=None,
    initial_state=None,
    output_final_state=False,
):
    r"""Direct matrix implementation of the README equations in value-first layout."""
    dtype = v.dtype
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    G = HV // H
    if scale is None:
        scale = K ** -0.5

    q, k, v, g_h, g_s, beta_h, beta_s, lamb, alpha, u_, v_ = map(
        lambda x: x.to(torch.float),
        (q, k, v, g_h, g_s, beta_h, beta_s, lamb, alpha, u_, v_),
    )
    q_hat = q.repeat_interleave(G, dim=2) * scale
    k = k.repeat_interleave(G, dim=2)

    H_mat = k.new_zeros(B, HV, K, K)
    S_mat = k.new_zeros(B, HV, V, K)
    if initial_state is not None:
        H0, S0 = initial_state
        H_mat = H_mat + H0.to(torch.float)
        S_mat = S_mat + S0.to(torch.float)

    eye_k = torch.eye(K, dtype=torch.float, device=q.device)
    o = torch.zeros_like(v)
    for t in range(T):
        qt = q_hat[:, t]
        kt = k[:, t]
        vt = v[:, t]
        diag_h = torch.diag_embed(g_h[:, t].exp())
        diag_s = torch.diag_embed(g_s[:, t].exp())
        bh = beta_h[:, t][..., None, None]
        bs = beta_s[:, t][..., None, None]

        # H_t = H_{t-1} Diag(gamma^H_t) + beta^H_t k_t k_t^T
        H_mat = H_mat @ diag_h + bh * torch.matmul(kt.unsqueeze(-1), kt.unsqueeze(-2))
        Hq = torch.matmul(H_mat, qt.unsqueeze(-1)).squeeze(-1)
        d = qt - Hq
        vd = torch.einsum('hrk,bhk->bhr', v_, d)
        q_star = lamb[:, t] * qt + torch.einsum('hkr,bhr->bhk', u_, F.gelu(vd, approximate='none'))
        q_tilde = alpha[:, t][..., None] * qt + (1.0 - alpha[:, t][..., None]) * q_star

        # S_t = S_{t-1} Diag(gamma^S_t) (I - beta^S_t k_t k_t^T) + beta^S_t v_t k_t^T
        kk = torch.matmul(kt.unsqueeze(-1), kt.unsqueeze(-2))
        vk = torch.matmul(vt.unsqueeze(-1), kt.unsqueeze(-2))
        S_mat = S_mat @ diag_s @ (eye_k - bs * kk) + bs * vk
        o[:, t] = torch.matmul(S_mat, q_tilde.unsqueeze(-1)).squeeze(-1)

    if not output_final_state:
        H_mat, S_mat = None, None
    return o.to(dtype), (H_mat, S_mat)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'R'),
    [
        (2, 12, 2, 4, 8, 12, 4),
        (1, 7, 1, 1, 16, 8, 6),
    ],
)
def test_matches_literal_readme_matrix_form_and_grads(B: int, T: int, H: int, HV: int, K: int, V: int, R: int):
    torch.manual_seed(0)
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.float32)
    h0 = torch.randn(B, HV, K, K, dtype=torch.float32) * 0.2
    s0 = torch.randn(B, HV, V, K, dtype=torch.float32) * 0.2
    loss_mask = torch.randn(B, T, HV, V, dtype=torch.float32)

    def run(fn):
        leaves = {name: t.clone().requires_grad_(True) for name, t in inputs.items()}
        h0_l = h0.clone().requires_grad_(True)
        s0_l = s0.clone().requires_grad_(True)
        o, (ht, st) = fn(**leaves, initial_state=(h0_l, s0_l), output_final_state=True)
        loss = (o * loss_mask).sum() + 0.1 * ht.sum() + 0.1 * st.sum()
        flat_leaves = [*leaves.values(), h0_l, s0_l]
        flat_names = [*leaves.keys(), 'h0', 's0']
        grads = dict(zip(flat_names, torch.autograd.grad(loss, flat_leaves)))
        return o, ht, st, grads

    ref_o, ref_ht, ref_st, ref_grads = run(_literal_matrix_form)
    got_o, got_ht, got_st, got_grads = run(
        lambda **kw: naive_recurrent_simple_gahd(**kw, state_v_first=True)
    )

    torch.testing.assert_close(got_o, ref_o, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_ht, ref_ht, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_st, ref_st, atol=1e-5, rtol=1e-5)
    for name in ref_grads:
        torch.testing.assert_close(got_grads[name], ref_grads[name], atol=1e-5, rtol=1e-5)


def test_state_v_first_layout_equivalence():
    torch.manual_seed(1)
    B, T, H, HV, K, V, R = 2, 10, 2, 4, 8, 12, 4
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.float32)
    h0_kf = torch.randn(B, HV, K, K, dtype=torch.float32) * 0.2
    s0_kf = torch.randn(B, HV, K, V, dtype=torch.float32) * 0.2
    loss_mask = torch.randn(B, T, HV, V, dtype=torch.float32)

    leaves_kf = {name: t.clone().requires_grad_(True) for name, t in inputs.items()}
    h0_kf_l = h0_kf.clone().requires_grad_(True)
    s0_kf_l = s0_kf.clone().requires_grad_(True)
    o_kf, (ht_kf, st_kf) = naive_recurrent_simple_gahd(
        **leaves_kf,
        initial_state=(h0_kf_l, s0_kf_l),
        output_final_state=True,
        state_v_first=False,
    )
    loss_kf = (o_kf * loss_mask).sum() + 0.1 * ht_kf.sum() + 0.1 * st_kf.sum()
    grads_kf = dict(
        zip(
            [*leaves_kf.keys(), 'h0', 's0'],
            torch.autograd.grad(loss_kf, [*leaves_kf.values(), h0_kf_l, s0_kf_l]),
        )
    )

    leaves_vf = {name: t.clone().requires_grad_(True) for name, t in inputs.items()}
    h0_vf_l = h0_kf.transpose(-1, -2).contiguous().clone().requires_grad_(True)
    s0_vf_l = s0_kf.transpose(-1, -2).contiguous().clone().requires_grad_(True)
    o_vf, (ht_vf, st_vf) = naive_recurrent_simple_gahd(
        **leaves_vf,
        initial_state=(h0_vf_l, s0_vf_l),
        output_final_state=True,
        state_v_first=True,
    )
    loss_vf = (o_vf * loss_mask).sum() + 0.1 * ht_vf.sum() + 0.1 * st_vf.sum()
    grads_vf = dict(
        zip(
            [*leaves_vf.keys(), 'h0', 's0'],
            torch.autograd.grad(loss_vf, [*leaves_vf.values(), h0_vf_l, s0_vf_l]),
        )
    )

    torch.testing.assert_close(o_kf, o_vf, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ht_kf, ht_vf.transpose(-1, -2), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(st_kf, st_vf.transpose(-1, -2), atol=1e-6, rtol=1e-6)
    for name in inputs:
        torch.testing.assert_close(grads_kf[name], grads_vf[name], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(grads_kf['h0'], grads_vf['h0'].transpose(-1, -2), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(grads_kf['s0'], grads_vf['s0'].transpose(-1, -2), atol=1e-6, rtol=1e-6)


def test_matches_naive_recurrent_kda_when_alpha_is_one():
    torch.manual_seed(2)
    B, T, H, HV, K, V, R = 2, 11, 2, 4, 8, 12, 4
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.float32)
    inputs['alpha'] = torch.ones(B, T, HV, dtype=torch.float32)
    s0 = torch.randn(B, HV, K, V, dtype=torch.float32) * 0.2
    h0 = torch.randn(B, HV, K, K, dtype=torch.float32) * 0.2

    o, (_, st) = naive_recurrent_simple_gahd(
        **inputs,
        initial_state=(h0, s0),
        output_final_state=True,
        state_v_first=False,
    )
    o_kda, st_kda = naive_recurrent_kda(
        q=inputs['q'],
        k=inputs['k'],
        v=inputs['v'],
        g=inputs['g_s'],
        beta=inputs['beta_s'],
        initial_state=s0,
        output_final_state=True,
    )

    torch.testing.assert_close(o, o_kda, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st, st_kda, atol=1e-5, rtol=1e-5)


def test_matches_naive_recurrent_gahd_when_gates_shared_and_betas_one():
    torch.manual_seed(3)
    B, T, H, HV, K, V, R = 2, 11, 2, 4, 8, 12, 4
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.float32)
    g_shared = inputs['g_h']
    inputs['g_s'] = g_shared
    inputs['beta_h'] = torch.ones(B, T, HV, dtype=torch.float32)
    inputs['beta_s'] = torch.ones(B, T, HV, dtype=torch.float32)

    # old naive_recurrent_gahd stores H value-first and S key-first
    h0_vf = torch.randn(B, HV, K, K, dtype=torch.float32) * 0.2
    s0_kf = torch.randn(B, HV, K, V, dtype=torch.float32) * 0.2

    o_simple, (ht_simple_kf, st_simple_kf) = naive_recurrent_simple_gahd(
        **inputs,
        initial_state=(h0_vf.transpose(-1, -2), s0_kf),
        output_final_state=True,
        state_v_first=False,
    )
    o_gahd, (ht_gahd_vf, st_gahd_kf) = naive_recurrent_gahd(
        q=inputs['q'],
        k=inputs['k'],
        v=inputs['v'],
        g=g_shared,
        bk=torch.ones(B, T, HV, K, dtype=torch.float32),
        bv=torch.ones(B, T, HV, V, dtype=torch.float32),
        lamb=inputs['lamb'],
        alpha=inputs['alpha'],
        u_=inputs['u_'],
        v_=inputs['v_'],
        initial_state=(h0_vf, s0_kf),
        output_final_state=True,
    )

    torch.testing.assert_close(o_simple, o_gahd, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ht_simple_kf, ht_gahd_vf.transpose(-1, -2), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st_simple_kf, st_gahd_kf, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('state_v_first', [False, True])
def test_sequence_chaining(state_v_first: bool):
    torch.manual_seed(4)
    B, T, H, HV, K, V, R = 2, 13, 2, 4, 8, 12, 4
    split = 5
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.float32)
    h0 = torch.randn(B, HV, K, K, dtype=torch.float32) * 0.2
    s0_shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
    s0 = torch.randn(*s0_shape, dtype=torch.float32) * 0.2

    o_full, (ht_full, st_full) = naive_recurrent_simple_gahd(
        **inputs,
        initial_state=(h0, s0),
        output_final_state=True,
        state_v_first=state_v_first,
    )

    def slice_inputs(start: int, end: int):
        return {
            name: tensor if name in ('u_', 'v_') else tensor[:, start:end]
            for name, tensor in inputs.items()
        }

    o1, mid_state = naive_recurrent_simple_gahd(
        **slice_inputs(0, split),
        initial_state=(h0, s0),
        output_final_state=True,
        state_v_first=state_v_first,
    )
    o2, (ht2, st2) = naive_recurrent_simple_gahd(
        **slice_inputs(split, T),
        initial_state=mid_state,
        output_final_state=True,
        state_v_first=state_v_first,
    )

    torch.testing.assert_close(torch.cat([o1, o2], dim=1), o_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ht2, ht_full, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(st2, st_full, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('T', [0, 1, 5])
def test_edge_lengths_and_dtypes(dtype: torch.dtype, T: int):
    torch.manual_seed(5)
    B, H, HV, K, V, R = 2, 2, 4, 8, 12, 4
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=dtype)
    leaves = {name: t.clone().requires_grad_(True) for name, t in inputs.items()}
    h0 = torch.randn(B, HV, K, K, dtype=torch.float32, requires_grad=True)
    s0 = torch.randn(B, HV, K, V, dtype=torch.float32, requires_grad=True)

    o, (ht, st) = naive_recurrent_simple_gahd(**leaves, initial_state=(h0, s0), output_final_state=True)
    assert o.shape == (B, T, HV, V)
    assert o.dtype == dtype
    assert ht.shape == (B, HV, K, K) and ht.dtype == torch.float32
    assert st.shape == (B, HV, K, V) and st.dtype == torch.float32

    loss = o.float().sum() + ht.sum() + st.sum()
    if T == 0:
        torch.testing.assert_close(ht, h0)
        torch.testing.assert_close(st, s0)
        dh0, ds0 = torch.autograd.grad(loss, [h0, s0])
        assert torch.isfinite(dh0).all() and torch.isfinite(ds0).all()
    else:
        grads = torch.autograd.grad(loss, [*leaves.values(), h0, s0])
        for grad in grads:
            assert torch.isfinite(grad).all()

    o_no_state, final_no_state = naive_recurrent_simple_gahd(**inputs, output_final_state=False)
    assert o_no_state.shape == (B, T, HV, V)
    assert final_no_state == (None, None)


def test_shape_validation():
    B, T, H, HV, K, V, R = 2, 4, 3, 4, 8, 12, 4
    bad_gva = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.float32)
    with pytest.raises(AssertionError, match='divisible'):
        naive_recurrent_simple_gahd(**bad_gva)

    good = _make_inputs(B, T, 2, 4, K, V, R, dtype=torch.float32)
    h0 = torch.zeros(B, 4, K, K)
    s0_kf = torch.zeros(B, 4, K, V)
    with pytest.raises(AssertionError, match='S0 must have shape'):
        naive_recurrent_simple_gahd(**good, initial_state=(h0, s0_kf), state_v_first=True)

    bad_v_batch = dict(good, v=torch.zeros(B + 1, T, 4, V))
    with pytest.raises(AssertionError, match='leading shape'):
        naive_recurrent_simple_gahd(**bad_v_batch)

    with pytest.raises(AssertionError, match='float32'):
        naive_recurrent_simple_gahd(**good, initial_state=(h0.bfloat16(), s0_kf))


@CUDA_ONLY
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'R', 'chunk_size', 'state_v_first', 'dtype'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-HV{}-K{}-V{}-R{}-BS{}-SVF{}-{}'.format(*test))
        for test in [
            (2, 130, 2, 4, 64, 96, 16, 64, False, torch.bfloat16),
            (2, 130, 2, 4, 64, 96, 16, 64, True, torch.bfloat16),
            (1, 33, 1, 2, 32, 48, 8, 32, False, torch.bfloat16),
            (1, 130, 2, 4, 64, 96, 16, 32, True, torch.bfloat16),
            (2, 64, 2, 2, 64, 64, 16, 64, False, torch.bfloat16),
            (4, 64, 2, 8, 64, 64, 16, 64, True, torch.bfloat16),
            (1, 40, 1, 1, 64, 64, 16, 64, False, torch.float32),
            (2, 130, 2, 4, 60, 100, 16, 64, False, torch.bfloat16),
            (1, 33, 1, 2, 256, 256, 32, 64, False, torch.bfloat16),
        ]
    ],
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    R: int,
    chunk_size: int,
    state_v_first: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=dtype, device=device)
    mask = _mask(B, T, HV, V)
    ref, ref_grads = _grads(
        inputs,
        naive_recurrent_simple_gahd,
        mask,
        output_final_state=True,
        state_v_first=state_v_first,
    )
    tri, tri_grads = _grads(
        inputs,
        chunk_simple_gahd,
        mask,
        output_final_state=True,
        chunk_size=chunk_size,
        state_v_first=state_v_first,
    )

    assert_close('o', ref[0], tri[0], RATIO)
    assert_close('H_T', ref[1][0], tri[1][0], RATIO)
    assert_close('S_T', ref[1][1], tri[1][1], RATIO)
    for name in inputs:
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], _ratio(name))


@CUDA_ONLY
@pytest.mark.parametrize('state_v_first', [False, True])
def test_chunk_initial_state(state_v_first: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 2, 97, 2, 4, 64, 96, 16
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)
    s0_shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
    inputs['initial_state'] = (
        torch.randn(B, HV, K, K, dtype=torch.float32, device=device) * 0.3,
        torch.randn(*s0_shape, dtype=torch.float32, device=device) * 0.3,
    )

    mask = _mask(B, T, HV, V)
    ref, ref_grads = _grads(
        inputs,
        naive_recurrent_simple_gahd,
        mask,
        output_final_state=True,
        state_v_first=state_v_first,
    )
    tri, tri_grads = _grads(
        inputs,
        chunk_simple_gahd,
        mask,
        output_final_state=True,
        chunk_size=64,
        state_v_first=state_v_first,
    )

    assert_close('o', ref[0], tri[0], RATIO)
    assert_close('H_T', ref[1][0], tri[1][0], RATIO)
    assert_close('S_T', ref[1][1], tri[1][1], RATIO)
    assert_close('dH0', ref_grads['initial_state0'], tri_grads['initial_state0'], RATIO)
    assert_close('dS0', ref_grads['initial_state1'], tri_grads['initial_state1'], RATIO)
    for name in inputs:
        if name == 'initial_state':
            continue
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], _ratio(name))


@CUDA_ONLY
@pytest.mark.parametrize('state_v_first', [False, True])
@pytest.mark.parametrize('with_state', [False, True])
def test_chunk_varlen(state_v_first: bool, with_state: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 1, 100, 2, 4, 64, 96, 16
    bounds = [0, 37, 100]
    N = len(bounds) - 1
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)
    cu_seqlens = torch.tensor(bounds, dtype=torch.int32, device=device)
    s0_shape = (N, HV, V, K) if state_v_first else (N, HV, K, V)
    if with_state:
        inputs['initial_state'] = (
            torch.randn(N, HV, K, K, dtype=torch.float32, device=device) * 0.2,
            torch.randn(*s0_shape, dtype=torch.float32, device=device) * 0.2,
        )

    mask = _mask(B, T, HV, V)
    tri, tri_grads = _grads(
        inputs,
        chunk_simple_gahd,
        mask,
        output_final_state=with_state,
        state_v_first=state_v_first,
        chunk_size=64,
        cu_seqlens=cu_seqlens,
    )

    ref_o = torch.zeros_like(tri[0])
    ref_ht = torch.zeros(N, HV, K, K, dtype=torch.float32, device=device) if with_state else None
    ref_st = torch.zeros(*s0_shape, dtype=torch.float32, device=device) if with_state else None
    param_grads = {name: torch.zeros_like(inputs[name]) for name in ('u_', 'v_')}
    seg_grads = {
        name: torch.zeros_like(inputs[name])
        for name in inputs
        if name not in ('u_', 'v_', 'initial_state')
    }
    dh0_ref = torch.zeros(N, HV, K, K, dtype=torch.float32, device=device) if with_state else None
    ds0_ref = torch.zeros(*s0_shape, dtype=torch.float32, device=device) if with_state else None
    for i in range(N):
        s, e = bounds[i], bounds[i + 1]
        seg = {
            name: tensor[:, s:e].clone()
            for name, tensor in inputs.items()
            if name not in ('u_', 'v_', 'initial_state')
        }
        seg['u_'] = inputs['u_'].clone()
        seg['v_'] = inputs['v_'].clone()
        if with_state:
            seg['initial_state'] = (
                inputs['initial_state'][0][i:i + 1].clone(),
                inputs['initial_state'][1][i:i + 1].clone(),
            )
        out_seg, grads_seg = _grads(
            seg,
            naive_recurrent_simple_gahd,
            mask[:, s:e],
            output_final_state=with_state,
            state_v_first=state_v_first,
        )
        ref_o[:, s:e] = out_seg[0]
        if with_state:
            ref_ht[i:i + 1] = out_seg[1][0]
            ref_st[i:i + 1] = out_seg[1][1]
            dh0_ref[i:i + 1] = grads_seg['initial_state0']
            ds0_ref[i:i + 1] = grads_seg['initial_state1']
        for name, grad in grads_seg.items():
            if name in ('initial_state0', 'initial_state1'):
                continue
            if name in param_grads:
                param_grads[name] += grad
            else:
                seg_grads[name][:, s:e] = grad
    seg_grads.update(param_grads)

    assert_close('o', ref_o, tri[0], RATIO)
    if with_state:
        assert_close('H_T', ref_ht, tri[1][0], RATIO)
        assert_close('S_T', ref_st, tri[1][1], RATIO)
        assert_close('dH0', dh0_ref, tri_grads['initial_state0'], RATIO)
        assert_close('dS0', ds0_ref, tri_grads['initial_state1'], RATIO)
    for name in seg_grads:
        assert_close(f'd{name}', seg_grads[name], tri_grads[name], _ratio(name))


@CUDA_ONLY
@pytest.mark.parametrize(
    ('use_qk_l2norm_in_kernel', 'use_beta_sigmoid_in_kernel'),
    [
        pytest.param(True, False, id='l2norm'),
        pytest.param(False, True, id='beta_sigmoid'),
        pytest.param(True, True, id='l2norm+beta_sigmoid'),
    ],
)
def test_chunk_kernel_options(use_qk_l2norm_in_kernel: bool, use_beta_sigmoid_in_kernel: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 2, 130, 2, 4, 64, 96, 16
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)
    if use_beta_sigmoid_in_kernel:
        inputs['beta_h'] = torch.randn_like(inputs['beta_h'])
        inputs['beta_s'] = torch.randn_like(inputs['beta_s'])

    ref_leaves = _leaves(inputs)
    ref_inputs = dict(ref_leaves)
    if use_beta_sigmoid_in_kernel:
        ref_inputs['beta_h'] = ref_leaves['beta_h'].sigmoid()
        ref_inputs['beta_s'] = ref_leaves['beta_s'].sigmoid()
    if use_qk_l2norm_in_kernel:
        ref_inputs['q'] = F.normalize(ref_leaves['q'].float(), dim=-1).to(ref_leaves['q'].dtype)
        ref_inputs['k'] = F.normalize(ref_leaves['k'].float(), dim=-1).to(ref_leaves['k'].dtype)
    ref_out = naive_recurrent_simple_gahd(**ref_inputs, output_final_state=True)
    mask = _mask(B, T, HV, V)
    ref_loss = (ref_out[0].float() * mask).sum() + ref_out[1][0].sum() * 0.1 + ref_out[1][1].sum() * 0.1
    ref_grads = dict(zip(ref_leaves, torch.autograd.grad(ref_loss, list(ref_leaves.values()), retain_graph=True)))

    tri, tri_grads = _grads(
        inputs,
        chunk_simple_gahd,
        mask,
        output_final_state=True,
        chunk_size=64,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
    )

    assert_close('o', ref_out[0], tri[0], RATIO)
    assert_close('H_T', ref_out[1][0], tri[1][0], RATIO)
    assert_close('S_T', ref_out[1][1], tri[1][1], RATIO)
    for name in ref_leaves:
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], _ratio(name))


@CUDA_ONLY
@pytest.mark.parametrize(
    ('lower_bound', 'safe_gate'),
    [
        pytest.param(None, False, id='softplus'),
        pytest.param(-5.0, False, id='lower_bound'),
        pytest.param(-5.0, True, id='lower_bound+safe_gate'),
    ],
)
def test_chunk_gate_in_kernel(lower_bound: float | None, safe_gate: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 1, 133, 2, 4, 64, 96, 16
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.float32, device=device)
    inputs['g_h'] = torch.randn(B, T, HV, K, dtype=torch.float32, device=device)
    inputs['g_s'] = torch.randn(B, T, HV, K, dtype=torch.float32, device=device)
    inputs['A_log_h'] = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1.0, 16.0))
    inputs['dt_bias_h'] = 0.1 * torch.rand(HV * K, dtype=torch.float32, device=device) - 0.05
    inputs['A_log_s'] = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1.0, 16.0))
    inputs['dt_bias_s'] = 0.1 * torch.rand(HV * K, dtype=torch.float32, device=device) - 0.05

    leaves = _leaves(inputs)
    gate = naive_kda_gate if lower_bound is None else naive_kda_lowerbound_gate
    gate_kwargs = {} if lower_bound is None else {'lower_bound': lower_bound}
    gate_param_names = ('A_log_h', 'dt_bias_h', 'A_log_s', 'dt_bias_s')
    ref_inputs = {name: leaves[name] for name in leaves if name not in gate_param_names}
    ref_inputs['g_h'] = gate(leaves['g_h'], leaves['A_log_h'], leaves['dt_bias_h'], **gate_kwargs)
    ref_inputs['g_s'] = gate(leaves['g_s'], leaves['A_log_s'], leaves['dt_bias_s'], **gate_kwargs)
    ref_out = naive_recurrent_simple_gahd(**ref_inputs, output_final_state=True)
    mask = _mask(B, T, HV, V)
    ref_loss = (ref_out[0].float() * mask).sum() + ref_out[1][0].sum() * 0.1 + ref_out[1][1].sum() * 0.1
    ref_grads = dict(zip(leaves, torch.autograd.grad(ref_loss, list(leaves.values()), retain_graph=True)))

    tri, tri_grads = _grads(
        inputs,
        chunk_simple_gahd,
        mask,
        output_final_state=True,
        chunk_size=64,
        use_gate_in_kernel=True,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
    )

    assert_close('o', ref_out[0], tri[0], RATIO)
    assert_close('H_T', ref_out[1][0], tri[1][0], RATIO)
    assert_close('S_T', ref_out[1][1], tri[1][1], RATIO)
    for name in leaves:
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], GATE_RATIO)


@CUDA_ONLY
def test_chunk_disable_recompute():
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 2, 130, 2, 4, 64, 96, 16
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)

    mask = _mask(B, T, HV, V)
    ref, ref_grads = _grads(inputs, naive_recurrent_simple_gahd, mask, output_final_state=True)
    tri, tri_grads = _grads(inputs, chunk_simple_gahd, mask, output_final_state=True, chunk_size=64, disable_recompute=True)

    assert_close('o', ref[0], tri[0], RATIO)
    assert_close('H_T', ref[1][0], tri[1][0], RATIO)
    assert_close('S_T', ref[1][1], tri[1][1], RATIO)
    for name in inputs:
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], _ratio(name))


@CUDA_ONLY
def test_chunk_recompute_policy():
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 2, 130, 2, 4, 64, 96, 16
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)

    recompute = _saved_bytes(inputs)
    carried = _saved_bytes(inputs, disable_recompute=True)
    NT = (T + 63) // 64
    states = B * NT * HV * K * (K + V) * inputs['k'].element_size()
    assert carried - recompute >= states, f'{carried - recompute} < {states}'


@CUDA_ONLY
@pytest.mark.parametrize('state_v_first', [False, True])
def test_chunk_return_intermediate_states(state_v_first: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 2, 130, 2, 4, 64, 96, 16
    chunk_size = 64
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)

    with torch.no_grad():
        o, (ht, st), (h_states, s_states) = chunk_simple_gahd(
            **inputs,
            output_final_state=True,
            chunk_size=chunk_size,
            state_v_first=state_v_first,
            return_intermediate_states=True,
        )

    NT = (T + chunk_size - 1) // chunk_size
    s_shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
    assert h_states.shape == (B, NT, HV, K, K)
    assert s_states.shape == (B, NT, *s_shape[1:])
    assert h_states.dtype == inputs['k'].dtype and s_states.dtype == inputs['k'].dtype
    assert ht.shape == (B, HV, K, K) and st.shape == s_shape
    assert o.dtype == inputs['v'].dtype

    cur_state = None
    for i in range(NT):
        expected_h = (
            torch.zeros(B, HV, K, K, dtype=torch.float32, device=device)
            if cur_state is None
            else cur_state[0]
        )
        expected_s = (
            torch.zeros(*s_shape, dtype=torch.float32, device=device)
            if cur_state is None
            else cur_state[1]
        )
        assert_close(f'h_chunk{i}', expected_h, h_states[:, i], RATIO)
        assert_close(f's_chunk{i}', expected_s, s_states[:, i], RATIO)
        start, end = i * chunk_size, min((i + 1) * chunk_size, T)
        seg = {name: tensor if name in ('u_', 'v_') else tensor[:, start:end] for name, tensor in inputs.items()}
        _, cur_state = naive_recurrent_simple_gahd(
            **seg,
            initial_state=cur_state,
            output_final_state=True,
            state_v_first=state_v_first,
        )


@CUDA_ONLY
@pytest.mark.parametrize('safe_gate', [False, True])
def test_chunk_causality(safe_gate: bool):
    torch.manual_seed(42)
    B, T, P, H, HV, K, V, R = 1, 70, 40, 2, 4, 64, 96, 16
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)
    if safe_gate:
        inputs['g_h'] = inputs['g_h'].clamp(min=-4.95, max=-0.01)
        inputs['g_s'] = inputs['g_s'].clamp(min=-4.95, max=-0.01)
    do = torch.randn(B, P, HV, V, dtype=torch.float32, device=device)

    edited = dict(inputs)
    for key in ('g_h', 'g_s'):
        t = inputs[key].clone()
        t[:, P:] = -4.95
        edited[key] = t
    for key in ('beta_h', 'beta_s'):
        t = inputs[key].clone()
        t[:, P:] = 0.01
        edited[key] = t

    names = ('q', 'k', 'v', 'g_h', 'g_s', 'beta_h', 'beta_s', 'lamb', 'alpha', 'u_', 'v_')
    outputs, grads = [], []
    for data in (inputs, edited):
        leaves = {name: tensor.clone().requires_grad_(True) for name, tensor in data.items()}
        o, _ = chunk_simple_gahd(**leaves, chunk_size=64, safe_gate=safe_gate)
        loss = (o[:, :P].float() * do).sum()
        outputs.append(o[:, :P].detach())
        grads.append(torch.autograd.grad(loss, [leaves[name] for name in names]))

    ref, tri = outputs
    assert torch.isfinite(ref).all() and torch.isfinite(tri).all()
    assert torch.equal(ref, tri), 'future tokens changed prefix outputs'
    for name, ref_g, tri_g in zip(names, *grads):
        assert torch.isfinite(ref_g).all() and torch.isfinite(tri_g).all(), name
        assert torch.equal(ref_g, tri_g), f'future tokens changed d{name} from a prefix-only loss'


@CUDA_ONLY
def test_chunk_validation():
    B, T, H, HV, K, V, R = 1, 64, 1, 2, 64, 96, 8
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.float32, device=device)

    with pytest.raises(ValueError, match=r'`chunk_size` must be either 32 or 64'):
        chunk_simple_gahd(**inputs, chunk_size=16)

    with pytest.raises(AssertionError, match=r'key headdim <=256'):
        bad_k = _make_inputs(B, T, H, HV, 260, V, R, dtype=torch.float32, device=device)
        chunk_simple_gahd(**bad_k)

    with pytest.raises(AssertionError, match=r'value headdim <=256'):
        bad_v = _make_inputs(B, T, H, HV, K, 260, R, dtype=torch.float32, device=device)
        chunk_simple_gahd(**bad_v)

    with pytest.raises(ValueError, match=r'`lower_bound` must be specified'):
        chunk_simple_gahd(**inputs, use_gate_in_kernel=True, safe_gate=True)

    with pytest.raises(ValueError, match=r'safe range'):
        chunk_simple_gahd(**inputs, use_gate_in_kernel=True, lower_bound=-6.0)

    h0 = torch.zeros(B, HV, K, K, dtype=torch.float32, device=device)
    s0_kf = torch.zeros(B, HV, K, V, dtype=torch.float32, device=device)
    with pytest.raises(AssertionError, match=r'S0 must have shape'):
        chunk_simple_gahd(**inputs, initial_state=(h0, s0_kf), state_v_first=True)

    cu_seqlens = torch.tensor([0, 32, 64], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match=r'batch size is expected to be 1'):
        bad_b = _make_inputs(2, T, H, HV, K, V, R, dtype=torch.float32, device=device)
        chunk_simple_gahd(**bad_b, cu_seqlens=cu_seqlens)

    with pytest.raises(AssertionError, match=r'gradients to be disabled'):
        chunk_simple_gahd(**inputs, return_intermediate_states=True)

    with torch.no_grad(), pytest.raises(AssertionError, match=r'disable_recompute=False'):
        chunk_simple_gahd(**inputs, return_intermediate_states=True, disable_recompute=True)


@CUDA_ONLY
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'R', 'state_v_first', 'dtype'),
    [
        pytest.param(*test, id='B{}-T{}-H{}-HV{}-K{}-V{}-R{}-SVF{}-{}'.format(*test))
        for test in [
            (2, 130, 2, 4, 60, 100, 16, False, torch.bfloat16),
            (2, 130, 2, 4, 60, 100, 16, True, torch.bfloat16),
            (1, 33, 1, 2, 32, 48, 8, False, torch.bfloat16),
            (4, 1, 2, 8, 64, 64, 16, True, torch.bfloat16),
            (2, 17, 2, 2, 16, 16, 4, False, torch.float32),
            (1, 40, 1, 1, 256, 256, 32, False, torch.bfloat16),
        ]
    ],
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    R: int,
    state_v_first: bool,
    dtype: torch.dtype,
):
    torch.manual_seed(42)
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=dtype, device=device)

    ref, (ref_h, ref_s) = naive_recurrent_simple_gahd(
        **inputs,
        output_final_state=True,
        state_v_first=state_v_first,
    )
    tri, (tri_h, tri_s) = fused_recurrent_simple_gahd(
        **inputs,
        output_final_state=True,
        state_v_first=state_v_first,
    )

    assert_close('o', ref, tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@CUDA_ONLY
@pytest.mark.parametrize('state_v_first', [False, True])
def test_fused_recurrent_initial_state(state_v_first: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 2, 33, 2, 4, 64, 96, 16
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)
    s0_shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
    inputs['initial_state'] = (
        torch.randn(B, HV, K, K, dtype=torch.float32, device=device) * 0.3,
        torch.randn(*s0_shape, dtype=torch.float32, device=device) * 0.3,
    )

    ref, (ref_h, ref_s) = naive_recurrent_simple_gahd(
        **inputs,
        output_final_state=True,
        state_v_first=state_v_first,
    )
    tri, (tri_h, tri_s) = fused_recurrent_simple_gahd(
        **inputs,
        output_final_state=True,
        state_v_first=state_v_first,
    )

    assert_close('o', ref, tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@CUDA_ONLY
@pytest.mark.parametrize('state_v_first', [False, True])
def test_fused_recurrent_varlen(state_v_first: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 1, 100, 2, 4, 64, 96, 16
    bounds = [0, 37, 100]
    N = len(bounds) - 1
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)
    cu_seqlens = torch.tensor(bounds, dtype=torch.int32, device=device)
    s0_shape = (N, HV, V, K) if state_v_first else (N, HV, K, V)
    initial_state = (
        torch.randn(N, HV, K, K, dtype=torch.float32, device=device) * 0.3,
        torch.randn(*s0_shape, dtype=torch.float32, device=device) * 0.3,
    )

    tri, (tri_h, tri_s) = fused_recurrent_simple_gahd(
        **inputs,
        cu_seqlens=cu_seqlens,
        initial_state=initial_state,
        output_final_state=True,
        state_v_first=state_v_first,
    )

    ref = torch.zeros_like(tri)
    for i in range(N):
        s, e = bounds[i], bounds[i + 1]
        seg = {name: tensor if name in ('u_', 'v_') else tensor[:, s:e] for name, tensor in inputs.items()}
        out, (ht_seg, st_seg) = naive_recurrent_simple_gahd(
            **seg,
            initial_state=(initial_state[0][i:i + 1], initial_state[1][i:i + 1]),
            output_final_state=True,
            state_v_first=state_v_first,
        )
        ref[:, s:e] = out
        assert_close(f'H_T{i}', ht_seg, tri_h[i:i + 1], RATIO)
        assert_close(f'S_T{i}', st_seg, tri_s[i:i + 1], RATIO)
    assert_close('o', ref, tri, RATIO)


@CUDA_ONLY
@pytest.mark.parametrize('state_v_first', [False, True])
def test_fused_recurrent_state_continuation(state_v_first: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R, P = 1, 100, 2, 4, 64, 96, 16, 37
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)
    prefix = {name: tensor if name in ('u_', 'v_') else tensor[:, :P] for name, tensor in inputs.items()}
    suffix = {name: tensor if name in ('u_', 'v_') else tensor[:, P:] for name, tensor in inputs.items()}

    ref, (ref_h, ref_s) = naive_recurrent_simple_gahd(
        **inputs,
        output_final_state=True,
        state_v_first=state_v_first,
    )
    _, (h0, s0) = fused_recurrent_simple_gahd(
        **prefix,
        output_final_state=True,
        state_v_first=state_v_first,
    )
    tri, (tri_h, tri_s) = fused_recurrent_simple_gahd(
        **suffix,
        initial_state=(h0, s0),
        output_final_state=True,
        state_v_first=state_v_first,
    )

    assert_close('o', ref[:, P:], tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@CUDA_ONLY
@pytest.mark.parametrize('state_v_first', [False, True])
@pytest.mark.parametrize('with_fused_options', [False, True])
def test_fused_recurrent_chunk_state_continuation(state_v_first: bool, with_fused_options: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R, P = 1, 100, 2, 4, 64, 96, 16, 37
    dtype = torch.float32 if with_fused_options else torch.bfloat16
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=dtype, device=device)
    gate_params = {}
    extra_kwargs = {}
    ref_inputs = dict(inputs)

    if with_fused_options:
        inputs['q'] = torch.randn_like(inputs['q'])
        inputs['k'] = torch.randn_like(inputs['k'])
        inputs['beta_h'] = torch.randn_like(inputs['beta_h'])
        inputs['beta_s'] = torch.randn_like(inputs['beta_s'])
        inputs['g_h'] = torch.randn_like(inputs['g_h'])
        inputs['g_s'] = torch.randn_like(inputs['g_s'])
        gate_params = {
            'A_log_h': torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1.0, 16.0)),
            'dt_bias_h': 0.1 * torch.rand(HV * K, dtype=torch.float32, device=device) - 0.05,
            'A_log_s': torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1.0, 16.0)),
            'dt_bias_s': 0.1 * torch.rand(HV * K, dtype=torch.float32, device=device) - 0.05,
        }
        extra_kwargs = {
            'use_qk_l2norm_in_kernel': True,
            'use_gate_in_kernel': True,
            'use_beta_sigmoid_in_kernel': True,
            'lower_bound': -5.0,
        }
        ref_inputs['q'] = F.normalize(inputs['q'].float(), dim=-1).to(dtype)
        ref_inputs['k'] = F.normalize(inputs['k'].float(), dim=-1).to(dtype)
        ref_inputs['beta_h'] = inputs['beta_h'].sigmoid()
        ref_inputs['beta_s'] = inputs['beta_s'].sigmoid()
        ref_inputs['g_h'] = naive_kda_lowerbound_gate(
            inputs['g_h'], gate_params['A_log_h'], gate_params['dt_bias_h'], lower_bound=-5.0
        )
        ref_inputs['g_s'] = naive_kda_lowerbound_gate(
            inputs['g_s'], gate_params['A_log_s'], gate_params['dt_bias_s'], lower_bound=-5.0
        )

    prefix = {name: tensor if name in ('u_', 'v_') else tensor[:, :P] for name, tensor in inputs.items()}
    suffix = {name: tensor if name in ('u_', 'v_') else tensor[:, P:] for name, tensor in inputs.items()}

    ref, (ref_h, ref_s) = naive_recurrent_simple_gahd(
        **ref_inputs,
        output_final_state=True,
        state_v_first=state_v_first,
    )
    with torch.no_grad():
        _, (h0, s0) = chunk_simple_gahd(
            **prefix,
            **gate_params,
            **extra_kwargs,
            output_final_state=True,
            chunk_size=64,
            state_v_first=state_v_first,
        )
        tri, (tri_h, tri_s) = fused_recurrent_simple_gahd(
            **suffix,
            **gate_params,
            **extra_kwargs,
            initial_state=(h0, s0),
            output_final_state=True,
            state_v_first=state_v_first,
        )

    assert_close('o', ref[:, P:], tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@CUDA_ONLY
@pytest.mark.parametrize(
    ('use_qk_l2norm_in_kernel', 'use_beta_sigmoid_in_kernel', 'H', 'HV'),
    [
        pytest.param(True, False, 2, 4, id='gva-l2norm'),
        pytest.param(False, True, 2, 4, id='gva-beta_sigmoid'),
        pytest.param(True, True, 2, 4, id='gva-l2norm+beta_sigmoid'),
        pytest.param(True, True, 2, 2, id='mha-l2norm+beta_sigmoid'),
    ],
)
def test_fused_recurrent_kernel_options(
    use_qk_l2norm_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    H: int,
    HV: int,
):
    torch.manual_seed(42)
    B, T, K, V, R = 2, 65, 64, 96, 16
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)
    if use_qk_l2norm_in_kernel:
        inputs['q'] = torch.randn_like(inputs['q'])
        inputs['k'] = torch.randn_like(inputs['k'])
    if use_beta_sigmoid_in_kernel:
        inputs['beta_h'] = torch.randn_like(inputs['beta_h'])
        inputs['beta_s'] = torch.randn_like(inputs['beta_s'])

    ref_inputs = dict(inputs)
    if use_beta_sigmoid_in_kernel:
        ref_inputs['beta_h'] = ref_inputs['beta_h'].sigmoid()
        ref_inputs['beta_s'] = ref_inputs['beta_s'].sigmoid()
    if use_qk_l2norm_in_kernel:
        ref_inputs['q'] = F.normalize(ref_inputs['q'].float(), dim=-1).to(ref_inputs['q'].dtype)
        ref_inputs['k'] = F.normalize(ref_inputs['k'].float(), dim=-1).to(ref_inputs['k'].dtype)
    ref, (ref_h, ref_s) = naive_recurrent_simple_gahd(**ref_inputs, output_final_state=True)

    tri, (tri_h, tri_s) = fused_recurrent_simple_gahd(
        **inputs,
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
    )

    assert_close('o', ref, tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@CUDA_ONLY
@pytest.mark.parametrize('lower_bound', [None, -5.0])
def test_fused_recurrent_gate_in_kernel(lower_bound: float | None):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 1, 133, 2, 4, 64, 96, 16
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.float32, device=device)
    inputs['g_h'] = torch.randn(B, T, HV, K, dtype=torch.float32, device=device)
    inputs['g_s'] = torch.randn(B, T, HV, K, dtype=torch.float32, device=device)
    A_log_h = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1.0, 16.0))
    dt_bias_h = 0.1 * torch.rand(HV * K, dtype=torch.float32, device=device) - 0.05
    A_log_s = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1.0, 16.0))
    dt_bias_s = 0.1 * torch.rand(HV * K, dtype=torch.float32, device=device) - 0.05

    gate = naive_kda_gate if lower_bound is None else naive_kda_lowerbound_gate
    gate_kwargs = {} if lower_bound is None else {'lower_bound': lower_bound}
    ref_inputs = dict(
        inputs,
        g_h=gate(inputs['g_h'], A_log_h, dt_bias_h, **gate_kwargs),
        g_s=gate(inputs['g_s'], A_log_s, dt_bias_s, **gate_kwargs),
    )
    ref, (ref_h, ref_s) = naive_recurrent_simple_gahd(**ref_inputs, output_final_state=True)

    tri, (tri_h, tri_s) = fused_recurrent_simple_gahd(
        **inputs,
        output_final_state=True,
        use_gate_in_kernel=True,
        lower_bound=lower_bound,
        A_log_h=A_log_h,
        dt_bias_h=dt_bias_h,
        A_log_s=A_log_s,
        dt_bias_s=dt_bias_s,
    )

    assert_close('o', ref, tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@CUDA_ONLY
def test_fused_recurrent_no_final_state():
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 1, 40, 2, 4, 64, 96, 16
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)

    ref, _ = naive_recurrent_simple_gahd(**inputs)
    tri, (ht, st) = fused_recurrent_simple_gahd(**inputs)

    assert ht is None and st is None
    assert_close('o', ref, tri, RATIO)


@CUDA_ONLY
def test_fused_recurrent_no_backward():
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 1, 16, 1, 2, 32, 48, 8
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.bfloat16, device=device)

    o, _ = fused_recurrent_simple_gahd(**_leaves(inputs))
    with pytest.raises(NotImplementedError, match=r'Use `chunk_simple_gahd` for training'):
        o.sum().backward()


@CUDA_ONLY
def test_fused_recurrent_validation():
    B, T, H, HV, K, V, R = 1, 16, 1, 2, 64, 96, 8
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.float32, device=device)

    with pytest.raises(AssertionError, match=r'key headdim <=256'):
        bad_k = _make_inputs(B, T, H, HV, 260, V, R, dtype=torch.float32, device=device)
        fused_recurrent_simple_gahd(**bad_k)

    with pytest.raises(AssertionError, match=r'value headdim <=256'):
        bad_v = _make_inputs(B, T, H, HV, K, 260, R, dtype=torch.float32, device=device)
        fused_recurrent_simple_gahd(**bad_v)

    with pytest.raises(ValueError, match=r'safe range'):
        fused_recurrent_simple_gahd(**inputs, use_gate_in_kernel=True, lower_bound=-6.0)

    h0 = torch.zeros(B, HV, K, K, dtype=torch.float32, device=device)
    s0_kf = torch.zeros(B, HV, K, V, dtype=torch.float32, device=device)
    with pytest.raises(AssertionError, match=r'S0 must have shape'):
        fused_recurrent_simple_gahd(**inputs, initial_state=(h0, s0_kf), state_v_first=True)

    with pytest.raises(AssertionError, match=r'float32'):
        fused_recurrent_simple_gahd(**inputs, initial_state=(h0.bfloat16(), s0_kf))

    cu_seqlens = torch.tensor([0, 8, 16], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match=r'batch size is expected to be 1'):
        bad_b = _make_inputs(2, T, H, HV, K, V, R, dtype=torch.float32, device=device)
        fused_recurrent_simple_gahd(**bad_b, cu_seqlens=cu_seqlens)


def _make_linear_inputs(B: int, T: int, H: int, HV: int, K: int, V: int, dtype: torch.dtype, device: str = 'cpu'):
    def gen(*shape):
        return torch.randn(*shape, dtype=dtype, device=device)

    return dict(
        q=F.normalize(gen(B, T, H, K).float(), dim=-1).to(dtype),
        k=F.normalize(gen(B, T, H, K).float(), dim=-1).to(dtype),
        v=gen(B, T, HV, V) * 0.5,
        g_h=F.logsigmoid(gen(B, T, HV, K)),
        g_s=F.logsigmoid(gen(B, T, HV, K)),
        beta_h=torch.sigmoid(gen(B, T, HV)),
        beta_s=torch.sigmoid(gen(B, T, HV)),
        alpha=torch.sigmoid(gen(B, T, HV)),
    )


def _literal_linear_matrix_form(
    q,
    k,
    v,
    g_h,
    g_s,
    beta_h,
    beta_s,
    alpha,
    scale=None,
    initial_state=None,
    output_final_state=False,
):
    dtype = v.dtype
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    G = HV // H
    if scale is None:
        scale = K ** -0.5

    q, k, v, g_h, g_s, beta_h, beta_s, alpha = map(
        lambda x: x.to(torch.float),
        (q, k, v, g_h, g_s, beta_h, beta_s, alpha),
    )
    q_hat = q.repeat_interleave(G, dim=2) * scale
    k = k.repeat_interleave(G, dim=2)

    H_mat = k.new_zeros(B, HV, K, K)
    S_mat = k.new_zeros(B, HV, V, K)
    if initial_state is not None:
        H0, S0 = initial_state
        H_mat = H_mat + H0.to(torch.float)
        S_mat = S_mat + S0.to(torch.float)

    eye_k = torch.eye(K, dtype=torch.float, device=q.device)
    o = torch.zeros_like(v)
    for t in range(T):
        qt, kt, vt = q_hat[:, t], k[:, t], v[:, t]
        diag_h = torch.diag_embed(g_h[:, t].exp())
        diag_s = torch.diag_embed(g_s[:, t].exp())
        bh = beta_h[:, t][..., None, None]
        bs = beta_s[:, t][..., None, None]

        H_mat = H_mat @ diag_h + bh * torch.matmul(kt.unsqueeze(-1), kt.unsqueeze(-2))
        Hq = torch.matmul(H_mat, qt.unsqueeze(-1)).squeeze(-1)
        q_tilde = qt - (1.0 - alpha[:, t][..., None]) * Hq

        kk = torch.matmul(kt.unsqueeze(-1), kt.unsqueeze(-2))
        vk = torch.matmul(vt.unsqueeze(-1), kt.unsqueeze(-2))
        S_mat = S_mat @ diag_s @ (eye_k - bs * kk) + bs * vk
        o[:, t] = torch.matmul(S_mat, q_tilde.unsqueeze(-1)).squeeze(-1)

    if not output_final_state:
        H_mat, S_mat = None, None
    return o.to(dtype), (H_mat, S_mat)


@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V'),
    [
        (2, 12, 2, 4, 8, 12),
        (1, 7, 1, 1, 16, 8),
    ],
)
def test_linear_matches_literal_matrix_form_and_grads(B: int, T: int, H: int, HV: int, K: int, V: int):
    torch.manual_seed(0)
    inputs = _make_linear_inputs(B, T, H, HV, K, V, dtype=torch.float32)
    h0 = torch.randn(B, HV, K, K, dtype=torch.float32) * 0.2
    s0 = torch.randn(B, HV, V, K, dtype=torch.float32) * 0.2
    loss_mask = torch.randn(B, T, HV, V, dtype=torch.float32)

    def run(fn):
        leaves = {name: t.clone().requires_grad_(True) for name, t in inputs.items()}
        h0_l = h0.clone().requires_grad_(True)
        s0_l = s0.clone().requires_grad_(True)
        o, (ht, st) = fn(**leaves, initial_state=(h0_l, s0_l), output_final_state=True)
        loss = (o * loss_mask).sum() + 0.1 * ht.sum() + 0.1 * st.sum()
        flat_leaves = [*leaves.values(), h0_l, s0_l]
        flat_names = [*leaves.keys(), 'h0', 's0']
        grads = dict(zip(flat_names, torch.autograd.grad(loss, flat_leaves)))
        return o, ht, st, grads

    ref_o, ref_ht, ref_st, ref_grads = run(_literal_linear_matrix_form)
    got_o, got_ht, got_st, got_grads = run(
        lambda **kw: naive_recurrent_simple_gahd(**kw, state_v_first=True, use_modulation=False)
    )

    torch.testing.assert_close(got_o, ref_o, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_ht, ref_ht, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_st, ref_st, atol=1e-5, rtol=1e-5)
    for name in ref_grads:
        torch.testing.assert_close(got_grads[name], ref_grads[name], atol=1e-5, rtol=1e-5, msg=name)


@CUDA_ONLY
@pytest.mark.parametrize(
    ('B', 'T', 'H', 'HV', 'K', 'V', 'dtype', 'state_v_first', 'disable_recompute'),
    [
        (2, 100, 2, 2, 64, 64, torch.bfloat16, False, False),
        (2, 100, 2, 4, 64, 96, torch.float16, True, False),
        (1, 130, 1, 2, 128, 128, torch.bfloat16, False, True),
    ],
)
def test_chunk_linear_matches_naive(
    B: int,
    T: int,
    H: int,
    HV: int,
    K: int,
    V: int,
    dtype: torch.dtype,
    state_v_first: bool,
    disable_recompute: bool,
):
    torch.manual_seed(42)
    inputs = _make_linear_inputs(B, T, H, HV, K, V, dtype=dtype, device=device)
    s0_shape = (B, HV, V, K) if state_v_first else (B, HV, K, V)
    inputs['initial_state'] = (
        torch.randn(B, HV, K, K, dtype=torch.float32, device=device) * 0.1,
        torch.randn(*s0_shape, dtype=torch.float32, device=device) * 0.1,
    )
    mask = _mask(B, T, HV, V)
    ref, ref_grads = _grads(
        inputs,
        naive_recurrent_simple_gahd,
        mask,
        output_final_state=True,
        state_v_first=state_v_first,
        use_modulation=False,
    )
    tri, tri_grads = _grads(
        inputs,
        chunk_simple_gahd,
        mask,
        output_final_state=True,
        state_v_first=state_v_first,
        disable_recompute=disable_recompute,
        use_modulation=False,
    )

    assert_close('o', ref[0], tri[0], RATIO)
    assert_close('H_T', ref[1][0], tri[1][0], RATIO)
    assert_close('S_T', ref[1][1], tri[1][1], RATIO)
    for name in ref_grads:
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], _ratio(name))


@CUDA_ONLY
@pytest.mark.parametrize('safe_gate', [False, True])
def test_chunk_linear_fused_flags_matches_naive(safe_gate: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V = 2, 100, 2, 4, 64, 96
    inputs = _make_linear_inputs(B, T, H, HV, K, V, dtype=torch.bfloat16, device=device)
    inputs['q'] = torch.randn(B, T, H, K, dtype=torch.bfloat16, device=device)
    inputs['k'] = torch.randn(B, T, H, K, dtype=torch.bfloat16, device=device)
    inputs['g_h'] = torch.randn(B, T, HV, K, dtype=torch.float32, device=device)
    inputs['g_s'] = torch.randn(B, T, HV, K, dtype=torch.float32, device=device)
    inputs['beta_h'] = torch.randn(B, T, HV, dtype=torch.float32, device=device)
    inputs['beta_s'] = torch.randn(B, T, HV, dtype=torch.float32, device=device)

    A_log_h = (torch.zeros(HV) if safe_gate else torch.log(torch.empty(HV).uniform_(1.0, 16.0))).to(device)
    dt_bias_h = (0.1 * torch.rand(HV * K, device=device) - 0.05).float()
    A_log_s = (torch.zeros(HV) if safe_gate else torch.log(torch.empty(HV).uniform_(1.0, 16.0))).to(device)
    dt_bias_s = (0.1 * torch.rand(HV * K, device=device) - 0.05).float()
    lower_bound = -5.0 if safe_gate else None

    gate_fn = naive_kda_lowerbound_gate if safe_gate else naive_kda_gate
    gate_kw = {'lower_bound': lower_bound} if safe_gate else {}

    def ref_impl(q, k, v, g_h, g_s, beta_h, beta_s, alpha, A_log_h, dt_bias_h, A_log_s, dt_bias_s):
        return naive_recurrent_simple_gahd(
            q=F.normalize(q.float(), dim=-1, eps=1e-6).to(q.dtype),
            k=F.normalize(k.float(), dim=-1, eps=1e-6).to(k.dtype),
            v=v,
            g_h=gate_fn(g_h, A_log_h, dt_bias_h, **gate_kw),
            g_s=gate_fn(g_s, A_log_s, dt_bias_s, **gate_kw),
            beta_h=torch.sigmoid(beta_h),
            beta_s=torch.sigmoid(beta_s),
            alpha=alpha,
            output_final_state=True,
            use_modulation=False,
        )

    full_inputs = dict(inputs, A_log_h=A_log_h, dt_bias_h=dt_bias_h, A_log_s=A_log_s, dt_bias_s=dt_bias_s)
    mask = _mask(B, T, HV, V)
    ref, ref_grads = _grads(full_inputs, ref_impl, mask)
    tri, tri_grads = _grads(
        full_inputs,
        chunk_simple_gahd,
        mask,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        use_modulation=False,
    )

    assert_close('o', ref[0], tri[0], RATIO)
    assert_close('H_T', ref[1][0], tri[1][0], RATIO)
    assert_close('S_T', ref[1][1], tri[1][1], RATIO)
    for name in ref_grads:
        tol = GATE_RATIO if name in ('A_log_h', 'dt_bias_h', 'A_log_s', 'dt_bias_s') else _ratio(name)
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], tol)


@CUDA_ONLY
def test_chunk_linear_varlen_matches_naive():
    torch.manual_seed(42)
    cu_seqlens = torch.tensor([0, 35, 99, 130], dtype=torch.int32, device=device)
    B, T, H, HV, K, V = 1, int(cu_seqlens[-1]), 2, 4, 64, 96
    inputs = _make_linear_inputs(B, T, H, HV, K, V, dtype=torch.bfloat16, device=device)
    mask = _mask(B, T, HV, V)

    def ref_impl(**leaves):
        outs, hts, sts = [], [], []
        for i in range(len(cu_seqlens) - 1):
            bos, eos = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
            seg = {name: t[:, bos:eos] for name, t in leaves.items()}
            o_i, (ht_i, st_i) = naive_recurrent_simple_gahd(**seg, output_final_state=True, use_modulation=False)
            outs.append(o_i)
            hts.append(ht_i)
            sts.append(st_i)
        return torch.cat(outs, dim=1), (torch.cat(hts, dim=0), torch.cat(sts, dim=0))

    ref, ref_grads = _grads(inputs, ref_impl, mask)
    tri, tri_grads = _grads(
        inputs,
        chunk_simple_gahd,
        mask,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_modulation=False,
    )

    assert_close('o', ref[0], tri[0], RATIO)
    assert_close('H_T', ref[1][0], tri[1][0], RATIO)
    assert_close('S_T', ref[1][1], tri[1][1], RATIO)
    for name in ref_grads:
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], _ratio(name))


@CUDA_ONLY
@pytest.mark.parametrize('state_v_first', [False, True])
def test_fused_recurrent_linear_prefill_decode_and_varlen(state_v_first: bool):
    torch.manual_seed(42)
    B, T, prefill, H, HV, K, V = 2, 96, 70, 2, 4, 64, 96
    inputs = _make_linear_inputs(B, T, H, HV, K, V, dtype=torch.bfloat16, device=device)

    ref, (ref_h, ref_s) = naive_recurrent_simple_gahd(
        **inputs, output_final_state=True, state_v_first=state_v_first, use_modulation=False,
    )
    tri_full, (tri_h, tri_s) = fused_recurrent_simple_gahd(
        **inputs, output_final_state=True, state_v_first=state_v_first, use_modulation=False,
    )
    assert_close('o_full', ref, tri_full, RATIO)
    assert_close('H_full', ref_h, tri_h, RATIO)
    assert_close('S_full', ref_s, tri_s, RATIO)

    with torch.no_grad():
        pre_inputs = {name: t[:, :prefill] for name, t in inputs.items()}
        dec_inputs = {name: t[:, prefill:] for name, t in inputs.items()}
        o_pre, (h0, s0) = chunk_simple_gahd(
            **pre_inputs, output_final_state=True, state_v_first=state_v_first, use_modulation=False,
        )
        o_dec, (ht, st) = fused_recurrent_simple_gahd(
            **dec_inputs,
            initial_state=(h0, s0),
            output_final_state=True,
            state_v_first=state_v_first,
            use_modulation=False,
        )
    assert_close('o_chain', ref, torch.cat([o_pre, o_dec], dim=1), RATIO)
    assert_close('H_chain', ref_h, ht, RATIO)
    assert_close('S_chain', ref_s, st, RATIO)

    cu_seqlens = torch.tensor([0, 25, 64], dtype=torch.int32, device=device)
    v_inputs = _make_linear_inputs(1, int(cu_seqlens[-1]), H, HV, K, V, dtype=torch.bfloat16, device=device)
    v_tri, (v_h, v_s) = fused_recurrent_simple_gahd(
        **v_inputs,
        output_final_state=True,
        state_v_first=state_v_first,
        cu_seqlens=cu_seqlens,
        use_modulation=False,
    )
    ref_outs, ref_hs, ref_ss = [], [], []
    for i in range(len(cu_seqlens) - 1):
        bos, eos = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        seg = {name: t[:, bos:eos] for name, t in v_inputs.items()}
        o_i, (h_i, s_i) = naive_recurrent_simple_gahd(
            **seg, output_final_state=True, state_v_first=state_v_first, use_modulation=False,
        )
        ref_outs.append(o_i)
        ref_hs.append(h_i)
        ref_ss.append(s_i)
    assert_close('o_varlen', torch.cat(ref_outs, dim=1), v_tri, RATIO)
    assert_close('H_varlen', torch.cat(ref_hs, dim=0), v_h, RATIO)
    assert_close('S_varlen', torch.cat(ref_ss, dim=0), v_s, RATIO)


@CUDA_ONLY
def test_modulation_argument_validation():
    B, T, H, HV, K, V, R = 1, 16, 1, 2, 32, 32, 8
    inputs = _make_inputs(B, T, H, HV, K, V, R, dtype=torch.float32, device=device)
    linear_inputs = _make_linear_inputs(B, T, H, HV, K, V, dtype=torch.float32, device=device)

    for fn in (naive_recurrent_simple_gahd, chunk_simple_gahd, fused_recurrent_simple_gahd):
        with pytest.raises(AssertionError, match=r'alpha must have shape'):
            fn(**{k: v for k, v in linear_inputs.items() if k != 'alpha'}, use_modulation=False)
        with pytest.raises(AssertionError, match=r'lamb must have shape'):
            fn(**{k: v for k, v in inputs.items() if k != 'lamb'}, use_modulation=True)
        with pytest.raises(AssertionError, match=r'u_ and v_ must be provided'):
            fn(**{k: v for k, v in inputs.items() if k != 'u_'}, use_modulation=True)
        with pytest.raises(AssertionError, match=r'u_ and v_ must be provided'):
            fn(**{k: v for k, v in inputs.items() if k != 'v_'}, use_modulation=True)
