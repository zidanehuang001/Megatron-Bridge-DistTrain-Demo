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

from utils.utils import WorkloadBaseConfig


STEP35_VL_196B_A11B_PRETRAIN_CONFIG_GB200_BF16 = WorkloadBaseConfig(
    num_gpus=64,
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=8,
    expert_model_parallel_size=8,
    global_batch_size=32,
    micro_batch_size=1,
)

STEP35_VL_196B_A11B_PRETRAIN_CONFIG_B200_BF16 = WorkloadBaseConfig(
    num_gpus=64,
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=8,
    expert_model_parallel_size=8,
    global_batch_size=32,
    micro_batch_size=1,
)

STEP35_VL_196B_A11B_PRETRAIN_CONFIG_H100_BF16 = WorkloadBaseConfig(
    num_gpus=64,
    tensor_model_parallel_size=1,
    pipeline_model_parallel_size=8,
    expert_model_parallel_size=8,
    global_batch_size=32,
    micro_batch_size=1,
)
