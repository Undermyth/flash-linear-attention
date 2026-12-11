# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.layers.gahd import GatedAntiHebbDeltaAttention
from fla.models.utils import Cache
from fla.utils import IS_NPU, assert_close, device

pytestmark = pytest.mark.skipif(IS_NPU, reason="GAHD chunk kernels are CUDA-only for now")

HIDDEN_SIZE = 128
HEAD_DIM = 64


def _layer(**kwargs) -> GatedAntiHebbDeltaAttention:
    return GatedAntiHebbDeltaAttention(
        hidden_size=HIDDEN_SIZE, head_dim=HEAD_DIM, num_heads=2, antihebb_rank=8, **kwargs,
    )


def test_gahd_forward_backward():
    r"""Every parameter must receive a finite gradient through the two state loops."""
    torch.manual_seed(42)
    layer = _layer().to(device=device, dtype=torch.bfloat16)
    x = torch.randn(2, 100, HIDDEN_SIZE, device=device, dtype=torch.bfloat16, requires_grad=True)

    o, _, _ = layer(x)
    assert o.shape == x.shape
    assert torch.isfinite(o).all()

    o.float().pow(2).mean().backward()
    assert torch.isfinite(x.grad).all()
    for name, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_gahd_chunk_matches_fused_recurrent():
    r"""The two kernels must agree on the same weights, including their final states."""
    torch.manual_seed(42)
    chunk = _layer(mode='chunk').to(device).eval()
    recurrent = _layer(mode='fused_recurrent').to(device).eval()
    recurrent.load_state_dict(chunk.state_dict())

    # longer than 64 tokens, so each layer runs its configured mode
    x = torch.randn(2, 100, HIDDEN_SIZE, device=device)
    with torch.no_grad():
        assert_close('o', chunk(x)[0], recurrent(x)[0], 0.02)


def test_gahd_decode_with_cache_matches_full_forward():
    r"""Prefill with the chunk kernel then decode token by token with the recurrent one."""
    torch.manual_seed(42)
    layer = _layer(layer_idx=0).to(device).eval()
    x = torch.randn(2, 90, HIDDEN_SIZE, device=device)

    with torch.no_grad():
        full = layer(x)[0]
        cache = Cache()
        outputs = [layer(x[:, :70], past_key_values=cache, use_cache=True)[0]]
        for t in range(70, 90):
            outputs.append(layer(x[:, t:t + 1], past_key_values=cache, use_cache=True)[0])

    assert_close('o', full, torch.cat(outputs, 1), 0.01)


def test_gahd_disable_recompute_matches_default():
    r"""Carrying the chunk state into the backward pass must not change the result."""
    torch.manual_seed(42)
    base = _layer().to(device=device, dtype=torch.bfloat16)
    kept = _layer(disable_recompute=True).to(device=device, dtype=torch.bfloat16)
    kept.load_state_dict(base.state_dict())

    x = torch.randn(2, 70, HIDDEN_SIZE, device=device, dtype=torch.bfloat16)
    outs, grads = [], []
    for layer in (base, kept):
        layer.zero_grad(set_to_none=True)
        o, _, _ = layer(x)
        o.float().pow(2).mean().backward()
        outs.append(o.detach())
        grads.append({name: p.grad.detach().clone() for name, p in layer.named_parameters()})

    # the forward pass is the same in both modes; only the backward pass carries more state
    assert torch.equal(outs[0], outs[1])
    for name, grad in grads[0].items():
        assert_close(f'd{name}', grad, grads[1][name], 0.02)
