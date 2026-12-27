# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from __future__ import annotations

import pytest
import torch

from fla.layers import AntiHebbAttention, CCQGLA, GatedLinearAttention
from fla.models.utils import Cache
from fla.utils import IS_NPU, assert_close, device

pytestmark = pytest.mark.skipif(
    IS_NPU or not torch.cuda.is_available(),
    reason="AHN layer kernels require CUDA",
)

HIDDEN_SIZE = 128
NUM_HEADS = 2


def _layer(**kwargs) -> AntiHebbAttention:
    return AntiHebbAttention(
        hidden_size=HIDDEN_SIZE,
        expand_k=1.0,
        expand_v=1.0,
        num_heads=NUM_HEADS,
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="default"),
        pytest.param({"use_h_decay": False}, id="no-h-decay"),
        pytest.param({"use_beta_h": True}, id="with-beta-h"),
        pytest.param({"use_short_conv": True}, id="short-conv"),
        pytest.param({"num_kv_heads": 1, "use_short_conv": True}, id="gqa-short-conv"),
        pytest.param({"state_v_first": False}, id="state-key-first"),
        pytest.param({"state_v_first": True}, id="state-val-first"),
    ],
)
def test_ahn_layer_forward_backward(kwargs: dict):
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
        pytest.param({"use_h_decay": False, "use_short_conv": True}, id="no-h-decay-conv"),
        pytest.param({"num_kv_heads": 1, "use_beta_h": True, "use_short_conv": True}, id="gqa-beta-conv"),
    ],
)
def test_ahn_layer_chunk_matches_fused_recurrent(kwargs: dict):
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
        pytest.param({"use_short_conv": True}, id="default-conv"),
        pytest.param({"use_h_decay": False, "use_short_conv": True}, id="no-h-decay"),
        pytest.param({"state_v_first": False, "use_beta_h": True, "use_short_conv": True}, id="kf-beta-h"),
    ],
)
def test_ahn_layer_decode_with_cache_matches_full_forward(kwargs: dict):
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


@pytest.mark.parametrize("side", ["right", "left"])
def test_ahn_layer_attention_mask(side: str):
    torch.manual_seed(42)
    layer = _layer(num_kv_heads=1, use_short_conv=True).to(device).eval()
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


def test_ahn_layer_400m_param_overhead():
    gla = GatedLinearAttention(hidden_size=1024, expand_k=1, expand_v=1, num_heads=8, use_short_conv=True)
    ccq = CCQGLA(hidden_size=1024, expand_k=1, expand_v=1, num_heads=8, use_short_conv=True)
    ahn_nodecay = AntiHebbAttention(
        hidden_size=1024, expand_k=1, expand_v=1, num_heads=8, use_short_conv=True, use_h_decay=False
    )
    ahn = AntiHebbAttention(
        hidden_size=1024, expand_k=1, expand_v=1, num_heads=8, use_short_conv=True, use_h_decay=True
    )

    n_gla = sum(p.numel() for p in gla.parameters())
    n_ccq = sum(p.numel() for p in ccq.parameters())
    n_ahn_nd = sum(p.numel() for p in ahn_nodecay.parameters())
    n_ahn = sum(p.numel() for p in ahn.parameters())

    assert n_ahn_nd == n_ccq, f"expected AHN (no decay) == CCQGLA, got {n_ahn_nd} vs {n_ccq}"
    assert n_ahn_nd - n_gla == 1024 * 8 + 8
    assert n_ahn - n_ccq == 1024 * 8 + 8 + 8  # ah_a_proj + A_log_h + dt_bias_h
    assert (n_ahn - n_gla) * 24 < 450_000
