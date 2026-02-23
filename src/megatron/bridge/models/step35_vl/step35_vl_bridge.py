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

from typing import Any

import torch

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import AutoMapping, GatedMLPMapping, QKVMapping
from megatron.bridge.models.hf_pretrained.vlm import PreTrainedVLM
from megatron.bridge.models.step35_vl.model import Step35VLModel
from megatron.bridge.models.step35_vl.step35_vl_provider import Step35VLMoEModelProvider


def _cfg_get(cfg: Any, key: str, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


@MegatronModelBridge.register_bridge(
    source="StepVLForConditionalGeneration",
    target=Step35VLModel,
    provider=Step35VLMoEModelProvider,
    model_type="step35_vl",
)
@MegatronModelBridge.register_bridge(
    source="Step3VL10BForCausalLM",
    target=Step35VLModel,
    provider=Step35VLMoEModelProvider,
    model_type="step35_vl",
)
class Step35VLBridge(MegatronModelBridge):
    """AutoBridge support for StepVL architectures.

    Provides config translation and a best-effort mapping registry so AutoBridge
    can bootstrap step35_vl from Step3-VL style checkpoints.
    """

    def provider_bridge(self, hf_pretrained: PreTrainedVLM) -> Step35VLMoEModelProvider:
        hf_config = hf_pretrained.config
        text_cfg = _cfg_get(hf_config, "text_config", None)
        vision_cfg = _cfg_get(hf_config, "vision_config", None)

        model_dtype = self.dtype_from_hf(hf_config, default=torch.float32)
        provider = Step35VLMoEModelProvider(
            # Text
            num_layers=int(_cfg_get(text_cfg, "num_hidden_layers", 45)),
            hidden_size=int(_cfg_get(text_cfg, "hidden_size", 4096)),
            ffn_hidden_size=int(_cfg_get(text_cfg, "intermediate_size", 11264)),
            num_attention_heads=int(_cfg_get(text_cfg, "num_attention_heads", 64)),
            num_query_groups=int(_cfg_get(text_cfg, "num_attention_groups", _cfg_get(text_cfg, "num_key_value_heads", 8))),
            kv_channels=int(_cfg_get(text_cfg, "head_dim", 128)),
            vocab_size=int(_cfg_get(text_cfg, "vocab_size", _cfg_get(hf_config, "vocab_size", 151692))),
            params_dtype=model_dtype,
            fp16=(model_dtype == torch.float16),
            bf16=(model_dtype == torch.bfloat16),
            # Vision/token ids
            image_token_id=int(_cfg_get(hf_config, "image_token_id", 151679)),
            video_token_id=int(_cfg_get(hf_config, "video_token_id", 151656)),
            vision_start_token_id=int(_cfg_get(hf_config, "vision_start_token_id", 151652)),
            vision_end_token_id=int(_cfg_get(hf_config, "vision_end_token_id", 151653)),
        )

        if vision_cfg is not None:
            provider.vision_config = vision_cfg
        provider.hf_text_config = text_cfg
        return provider

    def mapping_registry(self) -> MegatronMappingRegistry:
        # Keep mapping intentionally conservative and parity-focused for the step35
        # composite model names.
        param_mappings = {
            "language_model.embedding.word_embeddings.weight": "model.language_model.embed_tokens.weight",
            "language_model.output_layer.weight": "lm_head.weight",
            "language_model.decoder.final_layernorm.weight": "model.language_model.norm.weight",
            "vision_model.patch_embed.proj.weight": "model.vision_model.patch_embed.proj.weight",
            "vision_model.patch_embed.proj.bias": "model.vision_model.patch_embed.proj.bias",
            "vit_large_projector.weight": "model.vit_large_projector.weight",
        }

        mapping_list = [AutoMapping(megatron_param=k, hf_param=v) for k, v in param_mappings.items()]
        mapping_list.extend(
            [
                QKVMapping(
                    megatron_param="language_model.decoder.layers.*.self_attention.linear_qkv.weight",
                    q="model.language_model.layers.*.self_attn.q_proj.weight",
                    k="model.language_model.layers.*.self_attn.k_proj.weight",
                    v="model.language_model.layers.*.self_attn.v_proj.weight",
                ),
                GatedMLPMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.linear_fc1.weight",
                    gate="model.language_model.layers.*.mlp.gate_proj.weight",
                    up="model.language_model.layers.*.mlp.up_proj.weight",
                ),
                AutoMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.linear_fc2.weight",
                    hf_param="model.language_model.layers.*.mlp.down_proj.weight",
                ),
                AutoMapping(
                    megatron_param="language_model.decoder.layers.*.self_attention.linear_proj.weight",
                    hf_param="model.language_model.layers.*.self_attn.o_proj.weight",
                ),
            ]
        )
        return MegatronMappingRegistry(*mapping_list)

