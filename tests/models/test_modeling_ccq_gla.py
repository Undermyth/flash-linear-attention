# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import pytest
import torch

from fla.models import CCQGLAConfig

from .utils import check_forward, check_generate, check_generation


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'attn_mode', 'use_l2warp', 'varlen', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-{}-l2{}-var{}-{}".format(*test))
        for test in [
            (2, 2, 256, 4, 64, 'chunk', False, False, torch.bfloat16),
            # stock chunk_gla has ~0.0017 bf16 dense-vs-varlen rounding diff, above check_forward's 1e-3 strict bar
            (2, 2, 256, 4, 64, 'chunk', False, True, torch.float32),
            (2, 2, 256, 4, 64, 'chunk', True, False, torch.bfloat16),
            (2, 2, 256, 4, 64, 'fused_chunk', False, False, torch.bfloat16),
            (2, 2, 256, 4, 64, 'fused_chunk', False, True, torch.float32),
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
        CCQGLAConfig,
        use_l2warp=use_l2warp,
        attn_mode=attn_mode,
        dtype=dtype,
        varlen=varlen,
    )


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 2, 512, 4, 64, torch.float16),
        ]
    ],
)
def test_generation(L: int, B: int, T: int, H: int, D: int, dtype: torch.dtype):
    check_generation(L, B, T, H, D, CCQGLAConfig, dtype)


@pytest.mark.parametrize(
    ['L', 'B', 'T', 'H', 'D', 'dtype'],
    [
        pytest.param(*test, id="L{}-B{}-T{}-H{}-D{}-{}".format(*test))
        for test in [
            (2, 2, 64, 4, 64, torch.float32),
        ]
    ],
)
def test_generate_prefill(L: int, B: int, T: int, H: int, D: int, dtype: torch.dtype):
    check_generate(L, B, T, H, D, CCQGLAConfig, dtype)
