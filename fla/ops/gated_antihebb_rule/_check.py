"""Verification of naive_chunk_gahn against naive_recurrent_gahn (and the README math).

Run:  PYTHONPATH=. python fla/ops/gated_antihebb_rule/_check.py
Tolerances follow fla.utils.testing.assert_close (ratio 0.005, the standard op-test bar).
"""
import torch
import torch.nn.functional as F

from fla.ops.gated_antihebb_rule.naive import naive_recurrent_gahn, naive_chunk_gahn
from fla.utils.testing import get_abs_err, get_err_ratio

dev = 'cuda'


def row(name, a, b, ratio):
    ae, er = get_abs_err(b, a), get_err_ratio(b, a)
    ok = ae <= 1e-6 or er < ratio
    print(f"  {name:>16} diff: {ae:.6f} ratio: {er:.6f}  {'OK' if ok else 'FAIL'}")


def make_inputs(B, T, H, HV, K, V, R, dtype, seed):
    torch.manual_seed(seed)
    gen = lambda *s: torch.randn(*s, device=dev, dtype=dtype)
    return dict(
        q=gen(B, T, H, K) * 0.5, k=gen(B, T, H, K) * 0.5, v=gen(B, T, HV, V) * 0.5,
        g=F.logsigmoid(gen(B, T, HV, K)),
        bk=torch.sigmoid(gen(B, T, HV, K)), bv=torch.sigmoid(gen(B, T, HV, V)),
        lamb=torch.sigmoid(gen(B, T, HV, K)), alpha=torch.sigmoid(gen(B, T, HV)),
        u_=gen(HV, K, R) * 0.1, v_=gen(HV, R, K) * 0.1,
    )


def run_case(tag, B, T, H, HV, K, V, R, dtype, seed, initial_state=False, scale=None, ratio=0.005):
    print(f"== {tag} (B{B} T{T} H{H} HV{HV} K{K} V{V} R{R}, {str(dtype)[6:]}, state={initial_state}) ==")
    inp = make_inputs(B, T, H, HV, K, V, R, dtype, seed)
    if initial_state:
        Hi = torch.randn(B, HV, K, K, device=dev, dtype=torch.float32) * 0.3
        Si = torch.randn(B, HV, K, V, device=dev, dtype=torch.float32) * 0.3
        inp['initial_state'] = (Hi, Si)
    if scale is not None:
        inp['scale'] = scale
    o_r, (H_r, S_r) = naive_recurrent_gahn(output_final_state=True, **inp)
    o_c, (H_c, S_c) = naive_chunk_gahn(output_final_state=True, **inp)
    assert H_c.shape == H_r.shape and S_c.shape == S_r.shape, (S_c.shape, S_r.shape)
    row('o', o_c, o_r, ratio)
    row('H_state', H_c, H_r, ratio)
    row('S_state', S_c, S_r, ratio)
    if initial_state or scale is not None:
        return
    # gradient comparison (same random loss mask for both graphs)
    leaves = {n: t.clone().requires_grad_(True) for n, t in inp.items()}
    mask = torch.randn(B, T, HV, V, device=dev, dtype=torch.float32,
                       generator=torch.Generator(dev).manual_seed(3))
    out = naive_recurrent_gahn(**leaves, output_final_state=True)
    loss_r = (out[0] * mask).sum() + out[1][0].sum() * 0.1 + out[1][1].sum() * 0.1
    out = naive_chunk_gahn(**leaves, output_final_state=True)
    loss_c = (out[0] * mask).sum() + out[1][0].sum() * 0.1 + out[1][1].sum() * 0.1
    for n, leaf in leaves.items():
        g_c = torch.autograd.grad(loss_c, leaf, retain_graph=True)[0]
        g_r = torch.autograd.grad(loss_r, leaf, retain_graph=True)[0]
        row(f'grad {n}', g_c, g_r, ratio)


# forward + gradients at the standard 0.005 bar
run_case('multi-chunk + partial chunk', 2, 130, 2, 4, 64, 96, 16, torch.bfloat16, seed=0)
run_case('single partial chunk', 1, 33, 1, 2, 32, 48, 8, torch.bfloat16, seed=7)
run_case('with initial states', 1, 33, 1, 2, 32, 48, 8, torch.bfloat16, seed=7, initial_state=True)
run_case('custom scale=0.3', 2, 130, 2, 4, 64, 96, 16, torch.bfloat16, seed=0, scale=0.3)
