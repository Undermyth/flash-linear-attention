# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch
import torch.nn.functional as F

from fla.ops.gated_antihebb_delta_rule import chunk_gahd, fused_recurrent_gahd
from fla.ops.gated_antihebb_delta_rule.naive import naive_recurrent_gahd
from fla.ops.kda.gate import naive_kda_gate, naive_kda_lowerbound_gate
from fla.utils import IS_NPU, assert_close, device

# tolerance for the bf16 comparisons (the standard op-test bar)
RATIO = 0.005
# `dg` is a signed sum of per-token products over the whole sequence, and both state loops
# contribute to it; in bf16 the cancellation of that sum dominates the residual, while the
# same comparison in float32 lands at the `dq`/`dk` level
DG_RATIO = 0.01
# the gate-parameter gradients are signed sums over the whole sequence, so their
# cancellation dominates the comparison in bf16
GATE_RATIO = 0.02


def _ratio(name: str) -> float:
    r"""Tolerance of the gradient of one input, by how much cancellation its reduction involves."""
    if name == 'g':
        return DG_RATIO
    if name in ('bk', 'bv', 'u_', 'v_'):
        return RATIO * 2
    return RATIO


def _inputs(B, T, H, HV, K, V, R, dtype):
    r"""Random but well-conditioned GAHD inputs, mirroring the layer's value ranges.

    The keys are L2-normalized as the layer does, which also keeps the delta-rule
    correction ``k k^T`` a proper contraction at these head dims.
    """
    def gen(*shape):
        return torch.randn(*shape, dtype=dtype, device=device)
    return dict(
        q=gen(B, T, H, K) * 0.5,
        k=F.normalize(gen(B, T, H, K).float(), dim=-1).to(dtype) * 0.5,
        v=gen(B, T, HV, V) * 0.5,
        g=F.logsigmoid(gen(B, T, HV, K)),
        bk=torch.sigmoid(gen(B, T, HV, K)),
        bv=torch.sigmoid(gen(B, T, HV, V)),
        lamb=torch.sigmoid(gen(B, T, HV, K)),
        alpha=torch.sigmoid(gen(B, T, HV)),
        u_=gen(HV, K, R) * 0.1,
        v_=gen(HV, R, K) * 0.1,
    )


def _leaves(inputs):
    r"""Detachable copies of every tensor, including the (H0, S0) pair."""
    out = {}
    for name, tensor in inputs.items():
        if isinstance(tensor, tuple):
            out[name] = tuple(x.clone().requires_grad_(True) for x in tensor)
        else:
            out[name] = tensor.clone().requires_grad_(True)
    return out


def _grads(inputs, impl, loss_mask=None, **impl_kwargs):
    r"""Gradients of a fixed masked loss for every differentiable input.

    ``loss_mask`` must be shared between the reference and the kernel under test, since
    the whole point is to differentiate the same scalar. Returns the outputs, a
    ``name -> gradient`` map, and the flat ``(name, leaf)`` list in a stable order; a
    nested state pair is flattened as ``initial_state0`` / ``initial_state1``.
    """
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
        loss_mask = torch.randn(B, T, HV, V, dtype=torch.float32, device=device)
    out = impl(**leaves, **impl_kwargs)
    loss = (out[0].float() * loss_mask).sum()
    if out[1][0] is not None:
        loss = loss + out[1][0].sum() * 0.1 + out[1][1].sum() * 0.1
    grads = dict(zip(flat_names, torch.autograd.grad(loss, flat_leaves, retain_graph=True)))
    return out, grads


def _mask(B, T, HV, V):
    r"""The loss mask shared by the reference and the kernel in one comparison."""
    return torch.randn(B, T, HV, V, dtype=torch.float32, device=device)


def _saved_bytes(inputs, **impl_kwargs):
    r"""Bytes the autograd graph keeps alive for one forward and backward pass.

    Both `disable_recompute` modes are numerically identical, so the amount of state the
    backward pass carries is the only observable effect of the flag.
    """
    leaves = {name: tensor.clone().requires_grad_(True) for name, tensor in inputs.items()}
    total = [0]

    def pack(tensor):
        total[0] += tensor.numel() * tensor.element_size()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        o, _ = chunk_gahd(**leaves, chunk_size=64, **impl_kwargs)
        torch.autograd.grad(o.float().sum(), list(leaves.values()))
    return total[0]


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "K", "V", "R", "chunk_size", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-K{}-V{}-R{}-BS{}-{}".format(*test))
        for test in [
            (2, 130, 2, 4, 64, 96, 16, 64, torch.bfloat16),
            (1, 33, 1, 2, 32, 48, 8, 32, torch.bfloat16),
            (2, 64, 2, 2, 64, 64, 16, 64, torch.bfloat16),
            (1, 130, 2, 4, 64, 96, 16, 32, torch.bfloat16),
        ]
    ],
)
@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk(B: int, T: int, H: int, HV: int, K: int, V: int, R: int, chunk_size: int, dtype: torch.dtype):
    torch.manual_seed(42)
    inputs = _inputs(B, T, H, HV, K, V, R, dtype)

    mask = _mask(B, T, HV, V)
    ref, ref_grads = _grads(inputs, naive_recurrent_gahd, mask, output_final_state=True)
    tri, tri_grads = _grads(inputs, chunk_gahd, mask, output_final_state=True, chunk_size=chunk_size)

    assert_close('o', ref[0], tri[0], RATIO)
    assert_close('H_T', ref[1][0], tri[1][0], RATIO)
    assert_close('S_T', ref[1][1], tri[1][1], RATIO)
    for name in inputs:
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], _ratio(name))


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "K", "V", "R", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-K{}-V{}-R{}-{}".format(*test))
        for test in [
            (1, 40, 2, 4, 64, 96, 16, torch.bfloat16),
            (2, 33, 1, 2, 32, 48, 8, torch.bfloat16),
        ]
    ],
)
@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk_initial_state(B: int, T: int, H: int, HV: int, K: int, V: int, R: int, dtype: torch.dtype):
    torch.manual_seed(42)
    inputs = _inputs(B, T, H, HV, K, V, R, dtype)
    # the initial states must be float32 per the public contract
    inputs['initial_state'] = (
        torch.randn(B, HV, K, K, dtype=torch.float32, device=device) * 0.3,
        torch.randn(B, HV, K, V, dtype=torch.float32, device=device) * 0.3,
    )

    mask = _mask(B, T, HV, V)
    ref, ref_grads = _grads(inputs, naive_recurrent_gahd, mask, output_final_state=True)
    tri, tri_grads = _grads(inputs, chunk_gahd, mask, output_final_state=True, chunk_size=64)

    assert_close('o', ref[0], tri[0], RATIO)
    assert_close('H_T', ref[1][0], tri[1][0], RATIO)
    assert_close('S_T', ref[1][1], tri[1][1], RATIO)
    assert_close('dH0', ref_grads['initial_state0'], tri_grads['initial_state0'], RATIO)
    assert_close('dS0', ref_grads['initial_state1'], tri_grads['initial_state1'], RATIO)
    for name in inputs:
        if name == 'initial_state':
            continue
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], _ratio(name))

@pytest.mark.parametrize(
    ("H", "HV", "K", "V", "R"),
    [
        pytest.param(*test, id="H{}-HV{}-K{}-V{}-R{}".format(*test))
        for test in [
            (2, 4, 64, 96, 16),
            (1, 2, 32, 48, 8),
        ]
    ],
)
@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk_varlen(H: int, HV: int, K: int, V: int, R: int):
    torch.manual_seed(42)
    B, T = 1, 100
    bounds = [0, 37, 100]
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)
    cu_seqlens = torch.tensor(bounds, dtype=torch.int32, device=device)

    # one packed call: the segments must not leak into one another. No `output_final_state`
    # here, since the per-segment reference below would otherwise need a shared final state.
    mask = _mask(B, T, HV, V)
    tri, tri_grads = _grads(inputs, chunk_gahd, mask, chunk_size=64, cu_seqlens=cu_seqlens)

    # per-segment reference, with the state-independent parameters accumulated over segments
    ref_o = torch.zeros_like(tri[0])
    param_grads = {name: torch.zeros_like(inputs[name]) for name in ('u_', 'v_')}
    seg_grads = {name: torch.zeros_like(inputs[name]) for name in inputs if name not in ('u_', 'v_')}
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        seg = {name: tensor[:, s:e] if name not in ('u_', 'v_') else tensor
               for name, tensor in inputs.items()}
        seg = {name: tensor.clone() for name, tensor in seg.items()}
        out_seg, grads_seg = _grads(seg, naive_recurrent_gahd, mask[:, s:e])
        ref_o[:, s:e] = out_seg[0]
        for name, grad in grads_seg.items():
            if name in param_grads:
                param_grads[name] += grad
            else:
                seg_grads[name][:, s:e] = grad
    seg_grads.update(param_grads)

    assert_close('o', ref_o, tri[0], RATIO)
    for name in seg_grads:
        assert_close(f'd{name}', seg_grads[name], tri_grads[name], _ratio(name))


@pytest.mark.parametrize(
    ("use_qk_l2norm_in_kernel", "use_beta_sigmoid_in_kernel"),
    [
        pytest.param(True, False, id="l2norm"),
        pytest.param(False, True, id="beta_sigmoid"),
        pytest.param(True, True, id="l2norm+beta_sigmoid"),
    ],
)
@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk_kernel_options(use_qk_l2norm_in_kernel: bool, use_beta_sigmoid_in_kernel: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 2, 130, 2, 4, 64, 96, 16
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)
    if use_beta_sigmoid_in_kernel:
        # with the activation fused, the projections are raw logits
        inputs = dict(inputs, bk=torch.randn_like(inputs['bk']), bv=torch.randn_like(inputs['bv']))

    # the reference has no in-kernel activation, so it must apply them inside its own graph:
    # normalizing or squashing a detached tensor would drop that part of the jacobian
    ref_leaves = _leaves(inputs)
    ref_inputs = dict(ref_leaves)
    if use_beta_sigmoid_in_kernel:
        ref_inputs['bk'] = ref_leaves['bk'].sigmoid()
        ref_inputs['bv'] = ref_leaves['bv'].sigmoid()
    if use_qk_l2norm_in_kernel:
        ref_inputs['q'] = F.normalize(ref_leaves['q'].float(), dim=-1).to(ref_leaves['q'].dtype)
        ref_inputs['k'] = F.normalize(ref_leaves['k'].float(), dim=-1).to(ref_leaves['k'].dtype)
    ref_out = naive_recurrent_gahd(**ref_inputs, output_final_state=True)
    mask = _mask(B, T, HV, V)
    ref_loss = ((ref_out[0].float() * mask).sum()
                + ref_out[1][0].sum() * 0.1 + ref_out[1][1].sum() * 0.1)
    ref_grads = dict(zip(ref_leaves, torch.autograd.grad(ref_loss, list(ref_leaves.values()), retain_graph=True)))

    tri, tri_grads = _grads(inputs, chunk_gahd, mask, output_final_state=True, chunk_size=64,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel)

    assert_close('o', ref_out[0], tri[0], RATIO)
    for name in ref_leaves:
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], _ratio(name))


@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk_gate_in_kernel(lower_bound: float | None):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 1, 133, 2, 4, 64, 96, 16
    # float32: the gate-parameter gradients are signed sums of `dg * g` over the whole
    # sequence, and in bf16 their cancellation dominates the comparison
    inputs = _inputs(B, T, H, HV, K, V, R, torch.float32)
    inputs['g'] = torch.randn(B, T, HV, K, dtype=torch.float32, device=device)
    inputs['A_log'] = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1.0, 16.0))
    inputs['dt_bias'] = 0.1 * torch.rand(HV * K, dtype=torch.float32, device=device) - 0.05

    # the reference applies the same Mamba2-style activation outside the kernel
    leaves = _leaves(inputs)
    gate = naive_kda_gate if lower_bound is None else naive_kda_lowerbound_gate
    gate_kwargs = {} if lower_bound is None else {'lower_bound': lower_bound}
    g_ref = gate(leaves['g'], leaves['A_log'], leaves['dt_bias'], **gate_kwargs)
    ref_inputs = {name: leaves[name] for name in leaves if name not in ('A_log', 'dt_bias')}
    ref_inputs['g'] = g_ref
    ref_out = naive_recurrent_gahd(**ref_inputs, output_final_state=True)
    mask = _mask(B, T, HV, V)
    ref_loss = ((ref_out[0].float() * mask).sum()
                + ref_out[1][0].sum() * 0.1 + ref_out[1][1].sum() * 0.1)
    ref_grads = dict(zip(leaves, torch.autograd.grad(ref_loss, list(leaves.values()), retain_graph=True)))

    tri, tri_grads = _grads(inputs, chunk_gahd, mask, output_final_state=True, chunk_size=64,
                            use_gate_in_kernel=True, lower_bound=lower_bound)

    assert_close('o', ref_out[0], tri[0], RATIO)
    for name in leaves:
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], GATE_RATIO,
                     warning=name in ('A_log', 'dt_bias'))


@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk_disable_recompute():
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 2, 130, 2, 4, 64, 96, 16
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)

    mask = _mask(B, T, HV, V)
    ref, ref_grads = _grads(inputs, naive_recurrent_gahd, mask, output_final_state=True)
    tri, tri_grads = _grads(inputs, chunk_gahd, mask, output_final_state=True, chunk_size=64,
                            disable_recompute=True)

    assert_close('o', ref[0], tri[0], RATIO)
    for name in inputs:
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], _ratio(name))


@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk_recompute_policy():
    r"""`disable_recompute` decides whether the backward pass carries the chunk state."""
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 2, 130, 2, 4, 64, 96, 16
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)

    recompute = _saved_bytes(inputs)
    carried = _saved_bytes(inputs, disable_recompute=True)
    # the two chunk states are the part that dominates at a real head dim; the WY factors
    # and the GLA score matrix are dropped along with them
    NT = (T + 63) // 64
    states = B * NT * HV * K * (K + V) * inputs['k'].element_size()
    assert carried - recompute >= states, f'{carried - recompute} < {states}'


@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk_return_intermediate_states():
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 2, 130, 2, 4, 64, 96, 16
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)
    with torch.no_grad():
        o, (ht, st), (h, s) = chunk_gahd(**inputs, output_final_state=True, chunk_size=64,
                                         return_intermediate_states=True)
    # 130 tokens with a chunk size of 64 gives three chunk states
    assert h.shape == (B, 3, HV, K, K)
    assert s.shape == (B, 3, HV, K, V)
    assert h.dtype == inputs['k'].dtype and s.dtype == inputs['k'].dtype
    # the last stored chunk state is the entry state of a chunk, not the final state
    assert ht.shape == (B, HV, K, K) and st.shape == (B, HV, K, V)
    assert o.dtype == inputs['q'].dtype


@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk_causality():
    r"""Future tokens must not influence prefix outputs or prefix-loss gradients."""
    torch.manual_seed(42)
    B, T, P, H, HV, K, V, R = 1, 70, 40, 2, 4, 64, 96, 16
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)
    do = torch.randn(B, P, HV, V, dtype=torch.float32, device=device)

    g_edited = inputs['g'].clone()
    g_edited[:, P:] = -4.95
    assert not torch.equal(inputs['g'][:, P:], g_edited[:, P:])

    outputs, grads = [], []
    names = ('q', 'k', 'v', 'g', 'bk', 'bv', 'lamb', 'alpha', 'u_', 'v_')
    for g in (inputs['g'], g_edited):
        leaves = {name: tensor.clone().requires_grad_(True) for name, tensor in inputs.items()}
        leaves['g'] = g.clone().requires_grad_(True)
        o, _ = chunk_gahd(**leaves, chunk_size=64)
        loss = (o[:, :P].float() * do).sum()
        outputs.append(o[:, :P].detach())
        grads.append(torch.autograd.grad(loss, [leaves[name] for name in names]))

    ref, tri = outputs
    assert torch.isfinite(ref).all() and torch.isfinite(tri).all()
    assert torch.equal(ref, tri), "future gates changed prefix outputs"
    for name, ref_g, tri_g in zip(names, *grads):
        assert torch.isfinite(ref_g).all() and torch.isfinite(tri_g).all(), name
        assert torch.equal(ref_g, tri_g), f"future gates changed d{name} from a prefix-only loss"


@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk_invalid_chunk_size():
    B, T, H, HV, K, V, R = 1, 64, 1, 1, 64, 64, 8
    inputs = _inputs(B, T, H, HV, K, V, R, torch.float)
    with pytest.raises(ValueError, match=r"`chunk_size` must be either 32 or 64"):
        chunk_gahd(**inputs, chunk_size=16)


@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk_invalid_shape():
    B, T, H, HV, K, V, R = 1, 64, 1, 2, 64, 64, 8
    inputs = _inputs(B, T, H, HV, K, V, R, torch.float)
    inputs['bv'] = inputs['bv'][..., :-1]
    with pytest.raises(AssertionError, match=r"bv must have shape"):
        chunk_gahd(**inputs)


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "K", "V", "R", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-K{}-V{}-R{}-{}".format(*test))
        for test in [
            # a non-power-of-2 head dim and a partial one-token tail
            (2, 130, 2, 4, 60, 100, 16, torch.bfloat16),
            (1, 33, 1, 2, 32, 48, 8, torch.bfloat16),
            # GVA with a grouped query, and a single head
            (4, 64, 2, 8, 64, 64, 16, torch.bfloat16),
            (1, 40, 1, 1, 64, 64, 16, torch.bfloat16),
        ]
    ],
)
@pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")
def test_chunk_shapes(B: int, T: int, H: int, HV: int, K: int, V: int, R: int, dtype: torch.dtype):
    r"""Representative shapes: partial chunks, non-power-of-2 head dims and GVA."""
    torch.manual_seed(42)
    inputs = _inputs(B, T, H, HV, K, V, R, dtype)

    mask = _mask(B, T, HV, V)
    ref, ref_grads = _grads(inputs, naive_recurrent_gahd, mask, output_final_state=True)
    tri, tri_grads = _grads(inputs, chunk_gahd, mask, output_final_state=True, chunk_size=64)

    assert_close('o', ref[0], tri[0], RATIO)
    assert_close('H_T', ref[1][0], tri[1][0], RATIO)
    assert_close('S_T', ref[1][1], tri[1][1], RATIO)
    for name in inputs:
        assert_close(f'd{name}', ref_grads[name], tri_grads[name], _ratio(name))


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "K", "V", "R", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-K{}-V{}-R{}-{}".format(*test))
        for test in [
            # a non-power-of-2 head dim and a partial one-token tail
            (2, 130, 2, 4, 60, 100, 16, torch.bfloat16),
            (1, 33, 1, 2, 32, 48, 8, torch.bfloat16),
            # GVA with a grouped query
            (4, 64, 2, 8, 64, 64, 16, torch.bfloat16),
            # the largest supported head dims
            (1, 40, 1, 1, 256, 256, 32, torch.bfloat16),
            (2, 17, 2, 2, 16, 16, 4, torch.float32),
        ]
    ],
)
@pytest.mark.skipif(IS_NPU, reason="GAHD kernels are CUDA-only for now")
def test_fused_recurrent(B: int, T: int, H: int, HV: int, K: int, V: int, R: int, dtype: torch.dtype):
    torch.manual_seed(42)
    inputs = _inputs(B, T, H, HV, K, V, R, dtype)

    ref, (ref_h, ref_s) = naive_recurrent_gahd(**inputs, output_final_state=True)
    tri, (tri_h, tri_s) = fused_recurrent_gahd(**inputs, output_final_state=True)

    assert_close('o', ref, tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "K", "V", "R", "dtype"),
    [
        pytest.param(*test, id="B{}-T{}-H{}-HV{}-K{}-V{}-R{}-{}".format(*test))
        for test in [
            (1, 40, 2, 4, 64, 96, 16, torch.bfloat16),
            (2, 33, 1, 2, 32, 48, 8, torch.bfloat16),
        ]
    ],
)
@pytest.mark.skipif(IS_NPU, reason="GAHD kernels are CUDA-only for now")
def test_fused_recurrent_initial_state(B: int, T: int, H: int, HV: int, K: int, V: int, R: int, dtype: torch.dtype):
    torch.manual_seed(42)
    inputs = _inputs(B, T, H, HV, K, V, R, dtype)
    inputs['initial_state'] = (
        torch.randn(B, HV, K, K, dtype=torch.float32, device=device) * 0.3,
        torch.randn(B, HV, K, V, dtype=torch.float32, device=device) * 0.3,
    )

    ref, (ref_h, ref_s) = naive_recurrent_gahd(**inputs, output_final_state=True)
    tri, (tri_h, tri_s) = fused_recurrent_gahd(**inputs, output_final_state=True)

    assert_close('o', ref, tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@pytest.mark.parametrize(
    ("H", "HV", "K", "V", "R"),
    [
        pytest.param(*test, id="H{}-HV{}-K{}-V{}-R{}".format(*test))
        for test in [
            (2, 4, 64, 96, 16),
            (1, 2, 32, 48, 8),
        ]
    ],
)
@pytest.mark.skipif(IS_NPU, reason="GAHD kernels are CUDA-only for now")
def test_fused_recurrent_varlen(H: int, HV: int, K: int, V: int, R: int):
    torch.manual_seed(42)
    B, T = 1, 100
    bounds = [0, 37, 100]
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)
    cu_seqlens = torch.tensor(bounds, dtype=torch.int32, device=device)
    initial_state = (
        torch.randn(len(bounds) - 1, HV, K, K, dtype=torch.float32, device=device) * 0.3,
        torch.randn(len(bounds) - 1, HV, K, V, dtype=torch.float32, device=device) * 0.3,
    )

    tri, (tri_h, tri_s) = fused_recurrent_gahd(
        **inputs, cu_seqlens=cu_seqlens, initial_state=initial_state, output_final_state=True,
    )

    # each segment is an independent recurrence, so the packed call must equal the
    # concatenation of the per-segment ones
    ref = torch.zeros_like(tri)
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        seg = {name: tensor[:, s:e] if name not in ('u_', 'v_') else tensor
               for name, tensor in inputs.items()}
        out, (ht_seg, st_seg) = naive_recurrent_gahd(
            **seg,
            initial_state=(initial_state[0][i:i + 1], initial_state[1][i:i + 1]),
            output_final_state=True,
        )
        ref[:, s:e] = out
        assert_close(f'H_T{i}', ht_seg, tri_h[i:i + 1], RATIO)
        assert_close(f'S_T{i}', st_seg, tri_s[i:i + 1], RATIO)
    assert_close('o', ref, tri, RATIO)


@pytest.mark.skipif(IS_NPU, reason="GAHD kernels are CUDA-only for now")
def test_fused_recurrent_state_continuation():
    r"""Splitting a sequence must not change the result: the final states feed the recurrence."""
    torch.manual_seed(42)
    B, T, H, HV, K, V, R, P = 1, 100, 2, 4, 64, 96, 16, 37
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)

    ref, (ref_h, ref_s) = naive_recurrent_gahd(**inputs, output_final_state=True)
    _, (h0, s0) = fused_recurrent_gahd(
        **{name: tensor[:, :P] if name not in ('u_', 'v_') else tensor
           for name, tensor in inputs.items()},
        output_final_state=True,
    )
    tri, (tri_h, tri_s) = fused_recurrent_gahd(
        **{name: tensor[:, P:] if name not in ('u_', 'v_') else tensor
           for name, tensor in inputs.items()},
        initial_state=(h0, s0),
        output_final_state=True,
    )

    assert_close('o', ref[:, P:], tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@pytest.mark.skipif(IS_NPU, reason="GAHD kernels are CUDA-only for now")
def test_fused_recurrent_chunk_state_continuation():
    r"""A chunk pass must hand the same entry states to the recurrence as a recurrent prefix."""
    torch.manual_seed(42)
    B, T, H, HV, K, V, R, P = 1, 100, 2, 4, 64, 96, 16, 37
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)
    prefix = {name: tensor[:, :P] if name not in ('u_', 'v_') else tensor
              for name, tensor in inputs.items()}
    suffix = {name: tensor[:, P:] if name not in ('u_', 'v_') else tensor
              for name, tensor in inputs.items()}

    ref, (ref_h, ref_s) = naive_recurrent_gahd(**inputs, output_final_state=True)
    with torch.no_grad():
        _, (h0, s0) = chunk_gahd(**prefix, output_final_state=True, chunk_size=64)
        tri, (tri_h, tri_s) = fused_recurrent_gahd(
            **suffix, initial_state=(h0, s0), output_final_state=True,
        )

    assert_close('o', ref[:, P:], tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@pytest.mark.parametrize(
    ("use_qk_l2norm_in_kernel", "use_beta_sigmoid_in_kernel"),
    [
        pytest.param(True, False, id="l2norm"),
        pytest.param(False, True, id="beta_sigmoid"),
        pytest.param(True, True, id="l2norm+beta_sigmoid"),
    ],
)
@pytest.mark.skipif(IS_NPU, reason="GAHD kernels are CUDA-only for now")
def test_fused_recurrent_kernel_options(use_qk_l2norm_in_kernel: bool, use_beta_sigmoid_in_kernel: bool):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 2, 130, 2, 4, 64, 96, 16
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)
    if use_beta_sigmoid_in_kernel:
        inputs = dict(inputs, bk=torch.randn_like(inputs['bk']), bv=torch.randn_like(inputs['bv']))

    ref_inputs = dict(inputs)
    if use_beta_sigmoid_in_kernel:
        ref_inputs['bk'] = ref_inputs['bk'].sigmoid()
        ref_inputs['bv'] = ref_inputs['bv'].sigmoid()
    if use_qk_l2norm_in_kernel:
        ref_inputs['q'] = F.normalize(ref_inputs['q'].float(), dim=-1).to(ref_inputs['q'].dtype)
        ref_inputs['k'] = F.normalize(ref_inputs['k'].float(), dim=-1).to(ref_inputs['k'].dtype)
    ref, (ref_h, ref_s) = naive_recurrent_gahd(**ref_inputs, output_final_state=True)

    tri, (tri_h, tri_s) = fused_recurrent_gahd(
        **inputs,
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
    )

    assert_close('o', ref, tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.skipif(IS_NPU, reason="GAHD kernels are CUDA-only for now")
def test_fused_recurrent_gate_in_kernel(lower_bound: float | None):
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 1, 133, 2, 4, 64, 96, 16
    inputs = _inputs(B, T, H, HV, K, V, R, torch.float32)
    inputs['g'] = torch.randn(B, T, HV, K, dtype=torch.float32, device=device)
    A_log = torch.log(torch.empty(HV, dtype=torch.float32, device=device).uniform_(1.0, 16.0))
    dt_bias = 0.1 * torch.rand(HV * K, dtype=torch.float32, device=device) - 0.05

    gate = naive_kda_gate if lower_bound is None else naive_kda_lowerbound_gate
    gate_kwargs = {} if lower_bound is None else {'lower_bound': lower_bound}
    g_ref = gate(inputs['g'], A_log, dt_bias, **gate_kwargs)
    ref, (ref_h, ref_s) = naive_recurrent_gahd(**dict(inputs, g=g_ref), output_final_state=True)

    tri, (tri_h, tri_s) = fused_recurrent_gahd(
        **inputs,
        output_final_state=True,
        use_gate_in_kernel=True,
        lower_bound=lower_bound,
        A_log=A_log,
        dt_bias=dt_bias,
    )

    assert_close('o', ref, tri, RATIO)
    assert_close('H_T', ref_h, tri_h, RATIO)
    assert_close('S_T', ref_s, tri_s, RATIO)


@pytest.mark.skipif(IS_NPU, reason="GAHD kernels are CUDA-only for now")
def test_fused_recurrent_no_final_state():
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 1, 40, 2, 4, 64, 96, 16
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)

    ref, _ = naive_recurrent_gahd(**inputs)
    tri, (ht, st) = fused_recurrent_gahd(**inputs)

    assert ht is None and st is None
    assert_close('o', ref, tri, RATIO)


@pytest.mark.skipif(IS_NPU, reason="GAHD kernels are CUDA-only for now")
def test_fused_recurrent_no_backward():
    torch.manual_seed(42)
    B, T, H, HV, K, V, R = 1, 16, 1, 2, 32, 48, 8
    inputs = _inputs(B, T, H, HV, K, V, R, torch.bfloat16)

    o, _ = fused_recurrent_gahd(**_leaves(inputs))
    with pytest.raises(NotImplementedError, match="Use `chunk_gahd` for training"):
        o.sum().backward()
