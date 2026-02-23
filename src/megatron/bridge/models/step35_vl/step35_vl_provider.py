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

from dataclasses import dataclass, field
from typing import Optional

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

from megatron.bridge.models.qwen_vl.qwen3_vl_provider import Qwen3VLMoEModelProvider
from megatron.bridge.models.step35_vl.model import Step35VLModel


def _step3_vl_10b_vision_config() -> Qwen3VLVisionConfig:
    """
    Build a vision config shaped like Step3-VL-10B while staying compatible with
    the existing Qwen3-VL Megatron implementation.

    Note: Step3-VL-10B and Qwen3-VL are not architecturally identical. We map the
    closest fields available in Qwen3VLVisionConfig.
    """
    cfg = Qwen3VLVisionConfig()
    # Step3-VL-10B vision encoder targets (best-effort mapping):
    # image_size=728, patch_size=14, width~1536, layers=47, heads=16.
    if hasattr(cfg, "hidden_size"):
        cfg.hidden_size = 1536
    if hasattr(cfg, "depth"):
        cfg.depth = 47
    if hasattr(cfg, "num_heads"):
        cfg.num_heads = 16
    if hasattr(cfg, "patch_size"):
        cfg.patch_size = 14
    if hasattr(cfg, "out_hidden_size"):
        cfg.out_hidden_size = 4096
    return cfg


def _step35_layer_types(num_layers: int = 45) -> list[str]:
    """Step-3.5-Flash attention pattern: 1 full layer followed by 3 sliding layers."""
    return ["full_attention" if i % 4 == 0 else "sliding_attention" for i in range(num_layers)]


def _step35_window_attention_flags(num_layers: int = 45) -> list[bool]:
    """Megatron window-attention flags aligned to layer_types (True => sliding/window)."""
    return [layer_type == "sliding_attention" for layer_type in _step35_layer_types(num_layers)]


@dataclass
class Step35VLMoEModelProvider(Qwen3VLMoEModelProvider):
    """
    Step-3.5-VL provider:
      - language side approximates Step-3.5-Flash (196B total / ~11B active),
      - vision side reuses Qwen3-VL implementation with Step3-VL-10B-like settings.

    This provider intentionally reuses the existing Qwen3-VL Megatron model codepath
    for stability and integration simplicity.
    """

    pretrained_model_name: str = "stepfun-ai/Step-3.5-Flash"

    # Language (Step-3.5-Flash-like)
    num_layers: int = 45
    hidden_size: int = 4096
    num_attention_heads: int = 64
    num_query_groups: int = 8
    kv_channels: int = 128
    ffn_hidden_size: int = 11264
    moe_ffn_hidden_size: int = 1280
    num_moe_experts: int = 288
    moe_router_topk: int = 8
    # Must be >= tokenizer vocab size. Step3-VL tokenizer used by recipe is 151692.
    vocab_size: int = 151692
    language_max_sequence_length: int = 262144
    seq_length: int = 262144
    max_position_embeddings: int = 262144
    rotary_base: float = 5000000.0

    # Step-3.5 per-layer mixed attention setup:
    # - full_attention layers: 64 heads / 8 groups
    # - sliding_attention layers: 96 heads / 8 groups
    # Sliding window uses left window of 512 with causal right window.
    layer_types: list[str] = field(default_factory=_step35_layer_types)
    attention_other_setting: dict = field(
        default_factory=lambda: {
            "num_attention_heads": 96,
            "num_attention_groups": 8,
            "head_dim": 128,
        }
    )
    enable_mixed_attention_pattern: bool = True
    window_size: tuple[int, int] = (512, 0)
    window_attn_skip_freq: list[bool] = field(default_factory=_step35_window_attention_flags)
    hetereogenous_dist_checkpoint: bool = True

    # Vision (Step3-VL-10B-like, mapped onto Qwen3VLVisionConfig)
    vision_config: Qwen3VLVisionConfig = field(default_factory=_step3_vl_10b_vision_config)

    # Step3-VL token id in HF config.json
    image_token_id: int = 151679
    # Keep video token placeholders for compatibility with shared qwen3_vl model path.
    video_token_id: int = 151656
    vision_start_token_id: int = 151652
    vision_end_token_id: int = 151653

    # Match Step-3.5 / Step3-VL defaults
    attention_dropout: float = 0.0
    attention_softmax_in_fp32: bool = True
    use_hf_vision_model: bool = False

    # Debug controls for vision/placeholder wiring in Step35VLModel.forward
    # - debug_vision_inputs: enable rank-0 info logs
    # - debug_vision_max_logs: cap total log lines per rank
    debug_vision_inputs: bool = False
    debug_vision_max_logs: int = 8

    # Optional text config container
    hf_text_config: Optional[object] = None

    def provide(self, pre_process=None, post_process=None, vp_stage=None):
        language_transformer_config = self
        language_transformer_config.apply_rope_fusion = False

        language_transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=self.num_moe_experts,
            moe_grouped_gemm=True,
            qk_layernorm=self.qk_layernorm,
            fp8=False,
        )

        model = Step35VLModel(
            language_transformer_config=language_transformer_config,
            language_transformer_layer_spec=language_transformer_layer_spec,
            vision_transformer_config=self.vision_config,
            pre_process=pre_process,
            post_process=post_process,
            pg_collection=self._pg_collection,
        )

        if self.freeze_language_model or self.freeze_vision_model or self.freeze_vision_projection:
            model.freeze(
                freeze_language_model=self.freeze_language_model,
                freeze_vision_model=self.freeze_vision_model,
                freeze_vision_projection=self.freeze_vision_projection,
            )

        return model
