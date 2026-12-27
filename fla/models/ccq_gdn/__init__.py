# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.ccq_gdn.configuration_ccq_gdn import CCQGDNConfig
from fla.models.ccq_gdn.modeling_ccq_gdn import CCQGDNForCausalLM, CCQGDNModel

AutoConfig.register(CCQGDNConfig.model_type, CCQGDNConfig, exist_ok=True)
AutoModel.register(CCQGDNConfig, CCQGDNModel, exist_ok=True)
AutoModelForCausalLM.register(CCQGDNConfig, CCQGDNForCausalLM, exist_ok=True)

__all__ = ['CCQGDNConfig', 'CCQGDNForCausalLM', 'CCQGDNModel']
