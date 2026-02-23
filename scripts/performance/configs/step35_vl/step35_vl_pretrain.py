# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from utils.overrides import set_workload_base_configs
from utils.precision import get_precision_config

from megatron.bridge.recipes.step35_vl.step35_vl import step35_vl_196b_a11b_pretrain_config
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.config import ConfigContainer

from .step35_vl_workload_base_configs import (
    STEP35_VL_196B_A11B_PRETRAIN_CONFIG_B200_BF16,
    STEP35_VL_196B_A11B_PRETRAIN_CONFIG_GB200_BF16,
    STEP35_VL_196B_A11B_PRETRAIN_CONFIG_H100_BF16,
)


def _set_step35_vl_common_configs(cfg: ConfigContainer) -> None:
    cfg.model.bias_activation_fusion = True
    cfg.model.attention_dropout = 0.0
    cfg.model.hidden_dropout = 0.0
    cfg.model.seq_length = cfg.dataset.seq_length


def step35_vl_196b_a11b_pretrain_config_gb200(
    precision: str = "bf16", mock: bool = True, config_variant: str = "v1"
) -> ConfigContainer:
    if precision != "bf16":
        raise ValueError("step35_vl perf config currently supports bf16 only.")
    base_cfg = STEP35_VL_196B_A11B_PRETRAIN_CONFIG_GB200_BF16
    cfg = step35_vl_196b_a11b_pretrain_config(
        mock=mock,
        precision_config=get_precision_config(precision),
        comm_overlap_config=CommOverlapConfig(tp_comm_overlap=True),
    )
    set_workload_base_configs(cfg, base_cfg)
    _set_step35_vl_common_configs(cfg)
    return cfg


def step35_vl_196b_a11b_pretrain_config_b200(
    precision: str = "bf16", mock: bool = True, config_variant: str = "v1"
) -> ConfigContainer:
    if precision != "bf16":
        raise ValueError("step35_vl perf config currently supports bf16 only.")
    base_cfg = STEP35_VL_196B_A11B_PRETRAIN_CONFIG_B200_BF16
    cfg = step35_vl_196b_a11b_pretrain_config(
        mock=mock,
        precision_config=get_precision_config(precision),
        comm_overlap_config=CommOverlapConfig(tp_comm_overlap=True),
    )
    set_workload_base_configs(cfg, base_cfg)
    _set_step35_vl_common_configs(cfg)
    return cfg


def step35_vl_196b_a11b_pretrain_config_h100(
    precision: str = "bf16", mock: bool = True, config_variant: str = "v1"
) -> ConfigContainer:
    if precision != "bf16":
        raise ValueError("step35_vl perf config currently supports bf16 only.")
    base_cfg = STEP35_VL_196B_A11B_PRETRAIN_CONFIG_H100_BF16
    cfg = step35_vl_196b_a11b_pretrain_config(
        mock=mock,
        precision_config=get_precision_config(precision),
        comm_overlap_config=CommOverlapConfig(tp_comm_overlap=False),
    )
    set_workload_base_configs(cfg, base_cfg)
    _set_step35_vl_common_configs(cfg)
    return cfg
