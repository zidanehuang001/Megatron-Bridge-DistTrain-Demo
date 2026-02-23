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

from megatron.bridge.models.step35_vl import Step35VLMoEModelProvider
from megatron.bridge.recipes.qwen_vl.qwen3_vl import qwen3_vl_30b_a3b_pretrain_config
from megatron.bridge.training.config import ConfigContainer

_STEP35_VL_PROCESSOR_PATH = "stepfun-ai/Step3-VL-10B"
_STEP35_VL_BOOTSTRAP_PATH = "Qwen/Qwen3-VL-30B-A3B-Instruct"


def step35_vl_196b_a11b_pretrain_config(**user_kwargs: Any) -> ConfigContainer:
    """
    Step-3.5-VL pretrain recipe.

    Implementation strategy:
      1) start from the stable qwen3_vl training recipe scaffold (dataset/logger/optimizer),
      2) swap the model provider with Step35VLMoEModelProvider.
    """
    recommended_kwargs = {
        # Keep qwen_vl recipe untouched by bootstrapping from a native Qwen model.
        # Step35 provider replacement happens below.
        "hf_path": _STEP35_VL_BOOTSTRAP_PATH,
        # Keep Step3-VL processor behavior for VLM data formatting.
        "tokenizer_model": _STEP35_VL_PROCESSOR_PATH,
        "tensor_model_parallel_size": 8,
        "pipeline_model_parallel_size": 8,
        "pipeline_dtype": torch.bfloat16,
        "expert_model_parallel_size": 8,
        "freeze_language_model": False,
        "freeze_vision_model": False,
        "freeze_vision_projection": False,
        "seq_length": 4096,
    }
    kwargs = {**recommended_kwargs, **user_kwargs}

    # Reuse battle-tested VLM recipe setup from qwen3_vl.
    cfg = qwen3_vl_30b_a3b_pretrain_config(**kwargs)
    previous_model = cfg.model

    step35_model = Step35VLMoEModelProvider()

    # Preserve distributed/topology knobs already materialized by the base recipe.
    preserve_attrs = [
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "pipeline_dtype",
        "virtual_pipeline_model_parallel_size",
        "context_parallel_size",
        "expert_model_parallel_size",
        "expert_tensor_parallel_size",
        "sequence_parallel",
        "use_megatron_fsdp",
        "account_for_embedding_in_pipeline_split",
        "account_for_loss_in_pipeline_split",
        "freeze_language_model",
        "freeze_vision_model",
        "freeze_vision_projection",
        "recompute_granularity",
        "recompute_method",
        "recompute_num_layers",
        "cuda_graph_impl",
        "cuda_graph_scope",
        "vision_cuda_graph_impl",
        "vision_cuda_graph_scope",
        "max_vision_cuda_graph_seq_length",
        "moe_token_dispatcher_type",
    ]
    for attr in preserve_attrs:
        if hasattr(previous_model, attr) and hasattr(step35_model, attr):
            setattr(step35_model, attr, getattr(previous_model, attr))

    # Keep runtime sequence length user-controlled via recipe kwargs.
    if "seq_length" in kwargs:
        step35_model.seq_length = kwargs["seq_length"]

    cfg.model = step35_model
    # Step3-VL processor (used by VLM mock/hf dataset providers) requires
    # remote custom code on HF.
    if hasattr(cfg, "dataset") and hasattr(cfg.dataset, "trust_remote_code"):
        cfg.dataset.trust_remote_code = True
    # Keep tokenizer aligned with Step3-VL chat template/tokens to avoid
    # introducing Qwen tokenizer behavior when using Qwen only as bootstrap.
    if hasattr(cfg, "tokenizer"):
        cfg.tokenizer.tokenizer_model = _STEP35_VL_PROCESSOR_PATH
        if getattr(cfg.tokenizer, "hf_tokenizer_kwargs", None) is None:
            cfg.tokenizer.hf_tokenizer_kwargs = {}
        cfg.tokenizer.hf_tokenizer_kwargs["trust_remote_code"] = True
    return cfg
