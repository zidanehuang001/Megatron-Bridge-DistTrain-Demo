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

import logging
from typing import Optional

import torch
from megatron.core import InferenceParams
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.models.vision.vit_layer_specs import get_vit_layer_with_transformer_engine_spec
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig as Qwen3VLConfigHF

from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_config import (
    Qwen3VLTransformerConfig,
    get_vision_model_config,
)
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import (
    PatchMergerSubmodules,
    find_vision_id_index,
    reorganize_inputs,
)
from megatron.bridge.models.step35_vl.step3p5_attention import Step3p5SelfAttention
from megatron.bridge.models.step35_vl.step3_vl_vision_model import Step3VLVisionModel
from megatron.bridge.models.step35_vl.step3p5_text_model import Step3p5GPTModel

logger = logging.getLogger(__name__)


class Step35VLModel(MegatronModule):
    """Native step35_vl composition entrypoint.

    Phase A keeps the existing Megatron language stack for training compatibility,
    while swapping vision composition to a Step3-style downsample + projector path.
    """

    def __init__(
        self,
        language_transformer_config: Qwen3VLTransformerConfig,
        language_transformer_layer_spec: ModuleSpec,
        vision_transformer_config: Qwen3VLConfigHF,
        parallel_output: bool = True,
        pre_process: bool = True,
        post_process: bool = True,
        pg_collection: ProcessGroupCollection = None,
    ) -> None:
        super().__init__(config=language_transformer_config)

        language_transformer_layer_spec.submodules.self_attention.module = Step3p5SelfAttention

        self.pre_process = pre_process
        self.post_process = post_process
        self.pg_collection = pg_collection
        self.image_token_id = language_transformer_config.image_token_id
        self.video_token_id = language_transformer_config.video_token_id
        self.vision_start_token_id = language_transformer_config.vision_start_token_id
        self.vision_end_token_id = language_transformer_config.vision_end_token_id
        self.debug_vision_inputs = bool(getattr(language_transformer_config, "debug_vision_inputs", False))
        self.debug_vision_max_logs = max(0, int(getattr(language_transformer_config, "debug_vision_max_logs", 0)))
        self._debug_vision_log_count = 0
        self._forward_call_count = 0

        self.vision_model = None
        if self.pre_process:
            vision_transformer_layer_spec = get_vit_layer_with_transformer_engine_spec()
            vision_patch_merger_spec = PatchMergerSubmodules(
                patch_norm=TENorm,
                linear_fc1=TEColumnParallelLinear,
                linear_fc2=TERowParallelLinear,
            )
            vision_transformer_layer_spec.submodules.self_attention.module = Step3p5SelfAttention
            megatron_vision_transformer_config = get_vision_model_config(
                vision_transformer_config, megatron_config=language_transformer_config
            )
            # Step3-VL uses width=1536 and projector maps width*4 -> LM hidden.
            megatron_vision_transformer_config.out_hidden_size = vision_transformer_config.hidden_size
            self.vision_model = Step3VLVisionModel(
                megatron_vision_transformer_config,
                vision_transformer_layer_spec,
                vision_patch_merger_spec,
                pre_process=True,
                post_process=True,
                pg_collection=pg_collection,
            )

            vision_width = int(vision_transformer_config.hidden_size)
            self.vit_downsampler1 = torch.nn.Conv2d(vision_width, vision_width * 2, kernel_size=2, stride=2)
            self.vit_downsampler2 = torch.nn.Conv2d(vision_width * 2, vision_width * 4, kernel_size=2, stride=2)
            self.vit_large_projector = torch.nn.Linear(
                vision_width * 4, language_transformer_config.hidden_size, bias=False
            )

        self.language_model = Step3p5GPTModel(
            config=language_transformer_config,
            transformer_layer_spec=language_transformer_layer_spec,
            vocab_size=language_transformer_config.vocab_size,
            max_sequence_length=language_transformer_config.language_max_sequence_length,
            parallel_output=parallel_output,
            position_embedding_type="mrope",
            rotary_percent=language_transformer_config.rotary_percent,
            pre_process=self.pre_process,
            post_process=self.post_process,
            rotary_base=language_transformer_config.rotary_base,
            fp16_lm_cross_entropy=language_transformer_config.fp16_lm_cross_entropy,
            share_embeddings_and_output_weights=language_transformer_config.share_embeddings_and_output_weights,
            scatter_embedding_sequence_parallel=False,
            pg_collection=pg_collection,
        )

        self.share_embeddings_and_output_weights = self.language_model.share_embeddings_and_output_weights

    def shared_embedding_or_output_weight(self):
        if self.post_process:
            return self.language_model.shared_embedding_or_output_weight()
        return None

    def set_input_tensor(self, input_tensor) -> None:
        if not isinstance(input_tensor, list):
            input_tensor = [input_tensor]
        assert len(input_tensor) == 1
        if self.pre_process:
            self.encoder_hidden_state = input_tensor[0]
        else:
            self.language_model.set_input_tensor(input_tensor[0])

    def freeze(self, freeze_language_model: bool, freeze_vision_model: bool, freeze_vision_projection: bool):
        modules = []
        if freeze_language_model and self.language_model is not None:
            modules.append(self.language_model)
        if freeze_vision_model and self.vision_model is not None:
            modules.append(self.vision_model)
            modules.append(self.vit_downsampler1)
            modules.append(self.vit_downsampler2)
        if freeze_vision_projection and self.vision_model is not None:
            modules.append(self.vit_large_projector)
        for module in modules:
            for param in module.parameters():
                param.requires_grad = False

    def _process_image_features(self, image_features: torch.Tensor, thw: torch.Tensor) -> torch.Tensor:
        """Step3-style projector path: two stride-2 downsamples then linear projection."""
        t, h, w = [int(x) for x in thw.tolist()]
        c = image_features.shape[-1]
        x = image_features.view(t, h, w, c).permute(0, 3, 1, 2).contiguous()
        x = self.vit_downsampler1(x)
        x = self.vit_downsampler2(x)
        x = x.permute(0, 2, 3, 1).contiguous().view(-1, x.shape[1])
        return self.vit_large_projector(x)

    def _encode_step3_vision_batch(self, vision_values: torch.Tensor, grid_thw: torch.Tensor) -> list[torch.Tensor]:
        """Encode a batch of vision samples into LM-space embeddings per sample."""
        if (
            vision_values is None
            or grid_thw is None
            or vision_values.shape[0] == 0
            or grid_thw.shape[0] == 0
        ):
            return []

        vision_chunks, _ = self.vision_model(
            hidden_states=vision_values,
            grid_thw=grid_thw,
            return_premerge=True,
        )
        return [self._process_image_features(chunk, thw) for chunk, thw in zip(vision_chunks, grid_thw, strict=False)]

    def _normalize_num_patches(self, num_patches, expected_images: int) -> list[int]:
        if num_patches is None:
            return [0] * expected_images
        if isinstance(num_patches, torch.Tensor):
            values = num_patches.view(-1).tolist()
        elif isinstance(num_patches, (list, tuple)):
            values = list(num_patches)
        else:
            raise TypeError(f"Unsupported num_patches type: {type(num_patches)}")
        if len(values) != expected_images:
            raise ValueError(f"num_patches length ({len(values)}) must equal number of images ({expected_images}).")
        return [int(v) for v in values]

    def _build_patch_grid_thw(self, image_grid_thw: torch.Tensor, num_patches: list[int]) -> torch.Tensor:
        rows = []
        for thw, n in zip(image_grid_thw, num_patches, strict=False):
            if n > 0:
                rows.extend([thw] * n)
        if not rows:
            return torch.empty((0, image_grid_thw.size(-1)), dtype=image_grid_thw.dtype, device=image_grid_thw.device)
        return torch.stack(rows, dim=0)

    def _debug_log(self, msg: str) -> None:
        if not self.debug_vision_inputs:
            return
        if self.debug_vision_max_logs > 0 and self._debug_vision_log_count >= self.debug_vision_max_logs:
            return
        is_rank0 = True
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            is_rank0 = torch.distributed.get_rank() == 0
        if not is_rank0:
            return
        logger.info("[step35_vl_debug] %s", msg)
        self._debug_vision_log_count += 1

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        labels: torch.Tensor = None,
        loss_mask: torch.Tensor = None,
        inference_params: InferenceParams = None,
        packed_seq_params: PackedSeqParams = None,
        extra_block_kwargs: dict = None,
        pixel_values: torch.Tensor = None,
        patch_pixel_values: torch.Tensor = None,
        num_patches: torch.Tensor = None,
        pixel_values_videos: torch.Tensor = None,
        image_grid_thw: torch.Tensor = None,
        video_grid_thw: torch.Tensor = None,
        image_input_mask: torch.Tensor = None,
        video_input_mask: torch.Tensor = None,
        **kwargs,
    ):
        self._forward_call_count += 1
        input_shape = tuple(input_ids.shape) if isinstance(input_ids, torch.Tensor) else None
        self._debug_log(
            "forward=%d pre_process=%s has_images=%s has_patch=%s has_videos=%s input_shape=%s"
            % (
                self._forward_call_count,
                self.pre_process,
                pixel_values is not None,
                patch_pixel_values is not None,
                pixel_values_videos is not None,
                input_shape,
            )
        )

        combined_embeddings = None
        lm_input_ids = input_ids
        if self.pre_process:
            combined_embeddings = self.language_model.embedding(input_ids=input_ids, position_ids=None).clone()
            lm_input_ids = None

        if self.pre_process and self.vision_model is not None and combined_embeddings is not None:
            use_patch_path = patch_pixel_values is not None and image_grid_thw is not None
            if patch_pixel_values is not None and image_grid_thw is None:
                self._debug_log("patch_pixel_values provided but image_grid_thw is missing; skipping patch path")

            if use_patch_path:
                base_chunks = self._encode_step3_vision_batch(pixel_values, image_grid_thw)
                patch_counts = self._normalize_num_patches(num_patches, expected_images=len(base_chunks))
                total_patch_images = sum(patch_counts)
                patch_grid_thw = self._build_patch_grid_thw(image_grid_thw, patch_counts)
                patch_chunks = self._encode_step3_vision_batch(patch_pixel_values, patch_grid_thw)
                if len(patch_chunks) != total_patch_images:
                    raise ValueError(
                        f"Patch crop count mismatch: got {len(patch_chunks)} patch chunks, expected {total_patch_images}."
                    )

                # Group patch chunks per image.
                grouped_patch_chunks = []
                patch_idx = 0
                for patch_count in patch_counts:
                    if patch_count > 0:
                        grouped_patch_chunks.append(patch_chunks[patch_idx : patch_idx + patch_count])
                    else:
                        grouped_patch_chunks.append([])
                    patch_idx += patch_count

                # Optionally encode videos and merge all visual chunks in real token order.
                video_chunks = self._encode_step3_vision_batch(pixel_values_videos, video_grid_thw)
                image_thw_list = image_grid_thw.tolist()
                video_thw_list = video_grid_thw.tolist() if video_grid_thw is not None else []
                vision_ranges = find_vision_id_index(
                    input_ids.view(-1),
                    image_token_id=self.image_token_id,
                    video_token_id=self.video_token_id,
                )
                ordered_chunks = []
                image_idx = 0
                video_idx = 0
                range_idx = 0
                while range_idx < len(vision_ranges):
                    _, _, token_id = vision_ranges[range_idx]
                    if token_id == self.image_token_id:
                        if image_idx >= len(base_chunks):
                            raise ValueError("Image placeholders exceed encoded image chunk count.")
                        t = int(image_thw_list[image_idx][0])
                        ordered_chunks.extend(grouped_patch_chunks[image_idx])
                        ordered_chunks.append(base_chunks[image_idx])
                        image_idx += 1
                        range_idx += t
                    elif token_id == self.video_token_id:
                        if video_idx >= len(video_chunks):
                            raise ValueError("Video placeholders exceed encoded video chunk count.")
                        t = int(video_thw_list[video_idx][0]) if video_idx < len(video_thw_list) else 0
                        if t <= 0:
                            raise ValueError("Invalid video_grid_thw entry for video placeholder group.")
                        ordered_chunks.append(video_chunks[video_idx])
                        video_idx += 1
                        range_idx += t
                    else:
                        raise ValueError(f"Unexpected visual token id {token_id} in placeholder scan.")

                if image_idx != len(base_chunks):
                    raise ValueError(
                        f"Unused encoded image chunks: consumed {image_idx}, available {len(base_chunks)}."
                    )
                if video_idx != len(video_chunks):
                    raise ValueError(
                        f"Unused encoded video chunks: consumed {video_idx}, available {len(video_chunks)}."
                    )

                vision_embeds = torch.cat(ordered_chunks, dim=0) if ordered_chunks else None
                if image_input_mask is None:
                    image_input_mask = input_ids == self.image_token_id
                if video_input_mask is None:
                    video_input_mask = input_ids == self.video_token_id
                vision_mask = image_input_mask | video_input_mask
                expected = int(vision_mask.sum().item())
                produced = 0 if vision_embeds is None else vision_embeds.shape[0]
                self._debug_log(
                    "patch_mode images=%d videos=%d patch_total=%d produced=%d expected=%d"
                    % (len(base_chunks), len(video_chunks), total_patch_images, produced, expected)
                )
                if produced != expected:
                    raise ValueError(
                        f"Vision embedding/token mismatch (patch mode): produced {produced} features for {expected} placeholders."
                    )
                if vision_embeds is not None and produced > 0:
                    combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()
                    combined_embeddings[vision_mask] = vision_embeds
                    combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()
            else:
            # Step3-style placeholder accounting is 16x (two stride-2 downsamplers).
                vision_data, vision_grid_thw, vision_mask = reorganize_inputs(
                    input_ids=input_ids,
                    pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    image_input_mask=image_input_mask,
                    video_input_mask=video_input_mask,
                    image_token_id=self.image_token_id,
                    video_token_id=self.video_token_id,
                    square_merge_size=16,
                )
                if vision_grid_thw is not None and vision_grid_thw.shape[0] > 0 and vision_data.shape[0] > 0:
                    projected = self._encode_step3_vision_batch(vision_data, vision_grid_thw)
                    vision_embeds = torch.cat(projected, dim=0)
                    expected = int(vision_mask.sum().item())
                    self._debug_log(
                        "base_mode samples=%d produced=%d expected=%d"
                        % (len(projected), vision_embeds.shape[0], expected)
                    )
                    if vision_embeds.shape[0] != expected:
                        raise ValueError(
                            f"Vision embedding/token mismatch: produced {vision_embeds.shape[0]} features for {expected} placeholders."
                        )
                    combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()
                    combined_embeddings[vision_mask] = vision_embeds
                    combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()

        return self.language_model(
            input_ids=lm_input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=combined_embeddings,
            labels=labels,
            loss_mask=loss_mask,
            inference_params=inference_params,
            packed_seq_params=packed_seq_params,
            **(extra_block_kwargs or {}),
            **kwargs,
        )
