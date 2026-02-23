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

"""
Step-3.5 attention entrypoint for Megatron-Bridge.
"""

from copy import copy

from megatron.core.transformer.attention import AttnMaskType

from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention


class Step3p5SelfAttention(Qwen3VLSelfAttention):
    """Step-3.5 attention with per-layer mixed head-layout support."""

    def __init__(
        self,
        config,
        submodules,
        layer_number,
        attn_mask_type: AttnMaskType = AttnMaskType.padding,
        cp_comm_type=None,
        pg_collection=None,
    ):
        # Keep mixed-attention behavior local to step35_vl so qwen3_vl remains unchanged.
        local_config = config
        layer_types = getattr(config, "layer_types", None)
        other = getattr(config, "attention_other_setting", None)
        use_mixed = bool(getattr(config, "enable_mixed_attention_pattern", False))
        if (
            use_mixed
            and isinstance(layer_types, list)
            and (layer_number - 1) < len(layer_types)
            and isinstance(other, dict)
            and layer_types[layer_number - 1] == "sliding_attention"
        ):
            local_config = copy(config)
            if "num_attention_heads" in other:
                local_config.num_attention_heads = int(other["num_attention_heads"])
            if "num_attention_groups" in other:
                local_config.num_query_groups = int(other["num_attention_groups"])
            if "head_dim" in other:
                local_config.kv_channels = int(other["head_dim"])

        super().__init__(
            config=local_config,
            submodules=submodules,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
        )

