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
Step-3.5 text stack entrypoint for Megatron-Bridge.

This module intentionally provides a step35-specific class boundary so the
step35_vl path no longer depends on qwen_vl symbols directly in the top-level
model composition. Internally it currently reuses Megatron GPT machinery.
"""

from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.text_model import Qwen3VLGPTModel


class Step3p5GPTModel(Qwen3VLGPTModel):
    """Step-3.5 text model facade.

    Behavior-compatible Megatron implementation used by step35_vl while keeping
    an explicit step3p5 class surface for continued parity migration.
    """

