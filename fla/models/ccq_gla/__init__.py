# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.ccq_gla.configuration_ccq_gla import CCQGLAConfig
from fla.models.ccq_gla.modeling_ccq_gla import CCQGLAForCausalLM, CCQGLAModel

AutoConfig.register(CCQGLAConfig.model_type, CCQGLAConfig, exist_ok=True)
AutoModel.register(CCQGLAConfig, CCQGLAModel, exist_ok=True)
AutoModelForCausalLM.register(CCQGLAConfig, CCQGLAForCausalLM, exist_ok=True)

__all__ = ['CCQGLAConfig', 'CCQGLAForCausalLM', 'CCQGLAModel']
