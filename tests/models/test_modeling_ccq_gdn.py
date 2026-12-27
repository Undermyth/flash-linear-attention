# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor, distribute_tensor

from fla.layers.ccq_gdn import CCQGDN
from fla.models import CCQGDNConfig

from .utils import check_forward, check_generate, check_generation


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'attn_mode', 'use_l2warp', 'varlen', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-{}-l2{}-var{}-{}".format(*test))
        for test in [
            (2, 2, 256, 4, 64, 'chunk', False, False, torch.bfloat16),
            (2, 2, 256, 4, 64, 'chunk', False, True, torch.bfloat16),
            (2, 2, 256, 4, 64, 'chunk', True, False, torch.bfloat16),
            (2, 2, 256, 4, 64, 'fused_chunk', False, False, torch.bfloat16),
            (2, 2, 256, 4, 64, 'fused_chunk', False, True, torch.bfloat16),
        ]
    ],
)
def test_modeling(
    L: int,
    B: int,
    T: int,
    H: int,
    D: int,
    attn_mode: str,
    use_l2warp: bool,
    varlen: bool,
    dtype: torch.dtype,
):
    check_forward(
        L,
        B,
        T,
        H,
        D,
        CCQGDNConfig,
        use_l2warp=use_l2warp,
        attn_mode=attn_mode,
        head_dim=D,
        dtype=dtype,
        varlen=varlen,
    )


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 2, 512, 2, 64, torch.float16),
        ]
    ],
)
def test_generation(L: int, B: int, T: int, H: int, D: int, dtype: torch.dtype):
    check_generation(L, B, T, H, D, CCQGDNConfig, dtype)


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 2, 64, 2, 64, torch.float32),
        ]
    ],
)
def test_generate_prefill(L: int, B: int, T: int, H: int, D: int, dtype: torch.dtype):
    check_generate(L, B, T, H, D, CCQGDNConfig, dtype)


def test_initialization(init_layout, make_model):
    torch.manual_seed(42)
    model = make_model(CCQGDNConfig)
    with torch.device('meta'):
        layer = CCQGDN(hidden_size=64, head_dim=16, num_heads=4, use_short_conv=False)
    model._init_weights(layer)
    model._init_weights(layer.erase_lambda_proj)
    assert all(parameter.is_meta for parameter in layer.parameters())

    layer.to_empty(device='cpu')
    for name in ('A_log', 'dt_bias'):
        value = torch.full_like(getattr(layer, name), float('nan'))
        if init_layout is not None:
            mesh, placements = init_layout
            value = distribute_tensor(value, mesh, placements)
        setattr(layer, name, nn.Parameter(value))
    parameters = (layer.A_log, layer.dt_bias)
    model._init_weights(layer)
    values = []
    for parameter, actual in zip(parameters, (layer.A_log, layer.dt_bias), strict=True):
        assert actual is parameter
        if init_layout is not None:
            assert isinstance(actual, DTensor)
            assert actual.device_mesh == mesh
            assert actual.placements == placements
            actual = actual.to_local()
        assert torch.isfinite(actual).all()
        values.append(actual)
    assert ((values[0].exp() > 0) & (values[0].exp() <= 16)).all()
    assert layer.A_log._no_weight_decay
    assert layer.dt_bias._no_weight_decay
    dt = F.softplus(values[1])
    assert ((dt >= 0.001) & (dt <= 0.1)).all()

    model._init_weights(layer.erase_lambda_proj)
    assert torch.equal(layer.erase_lambda_proj.weight, torch.zeros_like(layer.erase_lambda_proj.weight))
    expected_bias = torch.full_like(
        layer.erase_lambda_proj.bias,
        math.log(math.expm1(model.config.erase_lambda_init)),
    )
    torch.testing.assert_close(layer.erase_lambda_proj.bias, expected_bias, rtol=1e-6, atol=1e-6)

    for parameter in parameters:
        parameter._is_hf_initialized = True
    expected = [parameter.detach().clone() for parameter in parameters]
    model._init_weights(layer)
    for actual, reference in zip(parameters, expected, strict=True):
        if init_layout is not None:
            actual, reference = actual.to_local(), reference.to_local()
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
