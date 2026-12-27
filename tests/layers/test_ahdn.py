# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import pytest
import torch

from fla.layers import AntiHebbDeltaAttention, KimiDeltaAttention
from fla.models.utils import Cache
from fla.utils import IS_NPU, assert_close, device

pytestmark = pytest.mark.skipif(
    IS_NPU or not torch.cuda.is_available(),
    reason="AHDN layer kernels require CUDA",
)

HIDDEN_SIZE = 128
HEAD_DIM = 64


def _layer(**kwargs) -> AntiHebbDeltaAttention:
    return AntiHebbDeltaAttention(
        hidden_size=HIDDEN_SIZE,
        head_dim=HEAD_DIM,
        num_heads=2,
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="default"),
        pytest.param({"num_v_heads": 4, "expand_v": 1.5}, id="gva-expand-v"),
        pytest.param({"use_h_decay": False}, id="no-h-decay"),
        pytest.param({"use_beta_h": True}, id="with-beta-h"),
        pytest.param({"safe_gate": True, "lower_bound": -5.0}, id="safegate"),
        pytest.param({"allow_neg_eigval": True}, id="neg-eigval"),
        pytest.param({"state_v_first": False}, id="kf"),
        pytest.param({"state_v_first": True}, id="vf"),
        pytest.param({"use_short_conv": False}, id="no-short-conv"),
    ],
)
def test_ahdn_layer_forward_backward(kwargs: dict):
    torch.manual_seed(42)
    layer = _layer(**kwargs).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(2, 100, HIDDEN_SIZE, device=device, dtype=torch.bfloat16, requires_grad=True)

    o, _, _ = layer(x)
    assert o.shape == x.shape
    assert torch.isfinite(o).all()

    o.float().pow(2).mean().backward()
    assert torch.isfinite(x.grad).all()
    for name, p in layer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad for {name}"


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"state_v_first": False}, id="kf"),
        pytest.param({"state_v_first": True}, id="vf"),
        pytest.param({"use_h_decay": False, "use_beta_h": True}, id="no-h-decay-beta"),
        pytest.param({"num_v_heads": 4, "expand_v": 1.5, "safe_gate": True, "lower_bound": -5.0}, id="gva-safegate"),
    ],
)
def test_ahdn_layer_chunk_matches_fused_recurrent(kwargs: dict):
    torch.manual_seed(42)
    chunk = _layer(mode="chunk", **kwargs).to(device).eval()
    recurrent = _layer(mode="fused_recurrent", **kwargs).to(device).eval()
    recurrent.load_state_dict(chunk.state_dict())

    x = torch.randn(2, 100, HIDDEN_SIZE, device=device)
    with torch.no_grad():
        assert_close("o", chunk(x)[0], recurrent(x)[0], 0.02)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="default"),
        pytest.param({"use_h_decay": False}, id="no-h-decay"),
        pytest.param({"num_v_heads": 4, "expand_v": 1.5, "safe_gate": True, "lower_bound": -5.0}, id="gva-safegate"),
    ],
)
def test_ahdn_layer_decode_with_cache_matches_full_forward(kwargs: dict):
    torch.manual_seed(42)
    layer = _layer(layer_idx=0, **kwargs).to(device).eval()
    x = torch.randn(2, 90, HIDDEN_SIZE, device=device)

    with torch.no_grad():
        full = layer(x)[0]
        cache = Cache()
        outputs = [layer(x[:, :70], past_key_values=cache, use_cache=True)[0]]
        for t in range(70, 90):
            outputs.append(layer(x[:, t : t + 1], past_key_values=cache, use_cache=True)[0])

    assert_close("o", full, torch.cat(outputs, 1), 0.01)


def test_ahdn_layer_disable_recompute_matches_default():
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

    assert torch.equal(outs[0], outs[1])
    for name, grad in grads[0].items():
        assert_close(f"d{name}", grad, grads[1][name], 0.02)


@pytest.mark.parametrize("side", ["right", "left"])
def test_ahdn_layer_attention_mask(side: str):
    torch.manual_seed(42)
    layer = _layer(num_v_heads=4, expand_v=1.5).to(device).eval()
    lengths = [45, 73]
    max_len = max(lengths)
    x = torch.randn(2, max_len, HIDDEN_SIZE, device=device)
    mask = torch.zeros(2, max_len, dtype=torch.long, device=device)
    for i, length in enumerate(lengths):
        if side == "right":
            mask[i, :length] = 1
        else:
            mask[i, max_len - length :] = 1

    with torch.no_grad():
        padded_out = layer(x, attention_mask=mask)[0]
        for i, length in enumerate(lengths):
            if side == "right":
                seq = x[i : i + 1, :length]
                got = padded_out[i : i + 1, :length]
            else:
                seq = x[i : i + 1, max_len - length :]
                got = padded_out[i : i + 1, max_len - length :]
            ref = layer(seq)[0]
            assert_close(f"o_{side}_{i}", ref, got, 0.01)


def test_ahdn_layer_400m_param_overhead():
    kda = KimiDeltaAttention(hidden_size=1024, expand_v=1, head_dim=128, num_heads=8)
    ahdn = AntiHebbDeltaAttention(hidden_size=1024, expand_v=1, head_dim=128, num_heads=8, use_h_decay=True)
    ahdn_nd = AntiHebbDeltaAttention(hidden_size=1024, expand_v=1, head_dim=128, num_heads=8, use_h_decay=False)

    n_kda = sum(p.numel() for p in kda.parameters())
    n_ahdn = sum(p.numel() for p in ahdn.parameters())
    n_ahdn_nd = sum(p.numel() for p in ahdn_nd.parameters())

    assert n_ahdn_nd - n_kda == 1024 * 8 + 8
    assert n_ahdn - n_ahdn_nd == 1024 * 8 + 8 + 8
    assert (n_ahdn - n_kda) * 24 < 450_000
