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
Step3-VL vision stack entrypoint for Megatron-Bridge.

This class provides a step35-specific vision model surface and keeps the vision
composition logic isolated from qwen_vl package boundaries.
"""

from typing import Optional

import torch
import torch.nn.functional as F
from megatron.core import InferenceParams

from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.vision_model import Qwen3VLVisionModel


class Step3VLVisionModel(Qwen3VLVisionModel):
    """Step3-VL vision model with optional pre-merge feature output."""

    def forward(
        self,
        hidden_states: Optional[torch.Tensor],
        grid_thw: torch.Tensor,
        inference_params: Optional[InferenceParams] = None,
        extra_block_kwargs: dict = None,
        return_premerge: bool = False,
    ) -> torch.Tensor:
        """Forward pass with optional access to pre-merger vision features."""
        assert grid_thw is not None
        assert self.input_tensor is None
        assert inference_params is None

        hidden_states = self.patch_embed(hidden_states)

        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
        hidden_states = hidden_states + pos_embeds

        seq_len, _ = hidden_states.size()

        rotary_pos_emb = self.rot_pos_emb(grid_thw)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, 1, 1, -1).repeat(1, 1, 1, 2)

        use_cuda_graph_padding = self._uses_vision_cuda_graph()
        original_seq_len = seq_len

        if use_cuda_graph_padding:
            max_seq_len = self._get_max_vision_seq_length()
            if seq_len > max_seq_len:
                raise ValueError(
                    f"Vision input sequence length ({seq_len}) exceeds max_vision_cuda_graph_seq_length ({max_seq_len}). "
                    f"Increase max_vision_cuda_graph_seq_length in config or disable vision CUDA graphs."
                )

            if seq_len < max_seq_len:
                pad_len = max_seq_len - seq_len
                hidden_states = F.pad(hidden_states, (0, 0, 0, pad_len), value=0.0)
                rotary_pos_emb = F.pad(rotary_pos_emb, (0, 0, 0, 0, 0, 0, 0, pad_len), value=0.0)
                seq_len = max_seq_len

        hidden_states = hidden_states[:, None]

        if use_cuda_graph_padding:
            packed_seq_params = None
            if original_seq_len < seq_len:
                attention_mask = torch.ones(
                    (1, 1, seq_len, seq_len),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
                attention_mask[:, :, :, original_seq_len:] = 0
                attention_mask[:, :, original_seq_len:, :] = 0
                attention_mask = (1.0 - attention_mask) * torch.finfo(hidden_states.dtype).min
            else:
                attention_mask = None
        else:
            packed_seq_params = self.build_packed_seq_params(grid_thw)
            attention_mask = None

        hidden_states, deepstack_feature_lists = self.decoder(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            inference_params=inference_params,
            rotary_pos_emb=rotary_pos_emb,
            packed_seq_params=packed_seq_params,
            **(extra_block_kwargs or {}),
        )

        if use_cuda_graph_padding and original_seq_len < seq_len:
            hidden_states = hidden_states[:original_seq_len]
            original_merged_seq_len = original_seq_len // (self.spatial_merge_size ** 2)
            deepstack_feature_lists = [feat[:original_merged_seq_len] for feat in deepstack_feature_lists]

        if return_premerge:
            split_sizes = grid_thw.prod(-1).tolist()
            return torch.split(hidden_states, split_sizes), deepstack_feature_lists

        hidden_states = self.merger(hidden_states)

        split_sizes = (grid_thw.prod(-1) // self.spatial_merge_size**2).tolist()
        hidden_states = torch.split(hidden_states, split_sizes)
        hidden_states = torch.cat(hidden_states, dim=0)
        return hidden_states, deepstack_feature_lists

