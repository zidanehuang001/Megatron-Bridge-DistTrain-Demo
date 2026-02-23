# Step-3.5-VL Recipe and Implementation Notes

This folder contains the recipe entrypoint for the `step35_vl` model family.

## Current implementation status

The current code is a native `step35_vl` model composition on Megatron-Bridge:

- Text path: Step-3.5-style mixed attention behavior on top of the Megatron text stack.
- Vision path: Step3-VL-style projector path with two stride-2 downsamplers and a final linear projector.

Parity status versus target HF references:

- LLM parity to `stepfun-ai/Step-3.5-Flash/modeling_step3p5.py`: partial (behavioral approximation, not strict module parity).
- Vision parity to `stepfun-ai/Step3-VL-10B/modeling_step_vl.py`: partial (projector/downsample semantics aligned, encoder stack still reused from Qwen3-VL Megatron path).

Recipe entrypoint:

- `step35_vl_196b_a11b_pretrain_config()` in `step35_vl.py`

This still reuses the stable VLM training scaffold (dataset/optimizer/logging/distributed setup) and swaps in the step35 model provider.

## Mixed attention behavior (Step-3.5 style)

Configured in:

- `src/megatron/bridge/models/step35_vl/step35_vl_provider.py`
- `src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/attention.py`
- `src/megatron/bridge/models/qwen_vl/modelling_qwen3_vl/transformer_config.py`

Active pattern:

- 45 text layers total.
- Layer types repeat every 4 layers:
  - layer `0`: `full_attention`
  - layers `1,2,3`: `sliding_attention`

Head layout:

- Full-attention layers: 64 heads / 8 groups.
- Sliding-attention layers: 96 heads / 8 groups.
- Sliding window: `window_size=(512, 0)`.

## Vision path behavior

Model wiring is in:

- `src/megatron/bridge/models/step35_vl/model.py`

Behavior:

- Vision encoder output is taken pre-merge.
- Then two conv downsamplers are applied (`stride=2` each).
- Effective spatial reduction is `16x`.
- Features are projected to language hidden size by `vit_large_projector`.

## Data/collate wiring (Phase B progress)

Visual input containers and collate mapping:

- `src/megatron/bridge/training/utils/visual_inputs.py`
- `src/megatron/bridge/data/vlm_datasets/collate.py`

Current support:

- Pass-through for `pixel_values` and `image_grid_thw`.
- Step processor names are mapped to VLM collate (`StepVLProcessor`, `Step3VLProcessor`).
- Optional Step fields `patch_pixel_values` and `num_patches` are preserved in `visual_inputs` and consumed by `Step35VLModel`.

## Known limitations

- Patch crops are currently defined for image placeholders only (no separate video patch-crop path).
- Language branch is still using the existing Megatron text model implementation (not yet a strict Step-3.5 HF-equivalent module-by-module port).
- MTP (multi-token prediction) layers from Step-3.5-Flash are not currently implemented/enabled in this Megatron `step35_vl` path.

## Strict parity gap list

This list tracks what is still missing for strict architectural parity with:

- `https://huggingface.co/stepfun-ai/Step-3.5-Flash/blob/main/modeling_step3p5.py`
- `https://huggingface.co/stepfun-ai/Step3-VL-10B/blob/main/modeling_step_vl.py`

### A) LLM path gaps (Step-3.5-Flash parity)

1. **Core module stack is different**
- Current: `Qwen3VLGPTModel` + Megatron GPT block path.
- Target: native `Step3p5Model` / `Step3p5DecoderLayer` / `Step3p5Attention` module behavior.

2. **Attention implementation differs**
- Current: Megatron self-attention with per-layer head-layout override in `Qwen3VLSelfAttention`.
- Target: Step3p5 attention implementation details (masking path, cache path, per-layer behavior in HF module) as defined in `modeling_step3p5.py`.

3. **MoE/router internals are not Step3p5-native**
- Current: Megatron MoE stack configured with Step3.5-like dimensions/top-k.
- Target: Step3p5 router/math behavior and layer composition parity from HF implementation.

4. **RoPE/mask plumbing is not strict Step3p5 port**
- Current: Megatron rope + qwen_vl multimodal rope utilities.
- Target: Step3p5 rope update and causal/sliding mask construction path as in HF file.

5. **Generation/cache semantics are not strict Step3p5 parity yet**
- Current: inference is allowed in `Step35VLModel`, but generation/cache behavior is still Megatron-native compatibility flow.
- Target: Step3p5-style generation/cache behavior parity.

### B) Vision + projection gaps (Step3-VL-10B parity)

1. **Vision encoder backbone is different**
- Current: `Qwen3VLVisionModel` reused.
- Target: `StepRoboticsVisionEncoder` behavior and module structure.

2. **Vision input contract is adapted, not identical**
- Current: Megatron VLM batching plus compatibility handling for `patch_pixel_values`/`num_patches`.
- Target: strict Step3-VL preprocessing and multimodal merge contract.

3. **Multimodal merge implementation differs**
- Current: explicit placeholder-mask replacement in Megatron model forward.
- Target: Step3-VL HF merge semantics and helper behavior.

4. **Vision-token handling around special placeholders is compatibility-oriented**
- Current: designed to integrate with existing Megatron training pipeline.
- Target: exact Step3-VL token flow and embedding composition order under all modes.

### C) Runtime/recipe integration gaps

1. **Recipe/bootstrap conversion still needs full checkpoint-level validation**
- Current: recipe bootstrap now uses Step3-VL path with StepVL bridge registration enabled.
- Target: complete, validated native bootstrap and conversion behavior across end-to-end load/save flows.

2. **Bridge mapping coverage is scaffold-level, not fully validated**
- Current: `Step35VLBridge` is registered for StepVL architectures with initial mapping registry.
- Target: exhaustive mapping coverage and checkpoint-level correctness validation for all required parameters.

## Parity implementation matrix

| Area | Target | Current status |
|---|---|---|
| LLM module boundary | Step3p5-specific text stack entrypoint | Implemented (`Step3p5GPTModel`, `Step3p5SelfAttention` facades under `step35_vl/`) |
| Vision module boundary | Step3-VL-specific vision entrypoint | Implemented (`Step3VLVisionModel` facade under `step35_vl/`) |
| Projection/downsample semantics | Step3-VL two stride-2 downsamplers + projector | Implemented in `Step35VLModel` |
| Patch-crop multimodal merge | Step3-VL-style patch/base merge order with placeholder accounting | Implemented for image placeholders; image+video ordering supported in merged path |
| Inference forward allowance | Remove hard block on inference params in step35 model | Implemented (assert removed; model forward no longer hard-blocks inference path) |
| AutoBridge architecture support | `StepVLForConditionalGeneration` bridge registration | Implemented via `Step35VLBridge` registration |
| Recipe bootstrap source | Direct Step3-VL bootstrap instead of Qwen workaround | Implemented (`hf_path=stepfun-ai/Step3-VL-10B`, `trust_remote_code=True`) |

Notes:
- The implementation remains Megatron-native and keeps compatibility-oriented internals where required for distributed execution.
- “Strict” in this matrix means the migration tasks in this repo are wired and executable; numerical equivalence against upstream HF checkpoints still requires dedicated checkpoint-level validation.

## Debug flags

For first-run validation, you can enable bounded rank-0 model logs:

- `model.debug_vision_inputs=True`
- `model.debug_vision_max_logs=16`

The logs are emitted from `Step35VLModel.forward` with prefix `[step35_vl_debug]` and include placeholder/embedding count checks.

## How to launch

With performance launcher (`run_script.py`), use:

- `model_family_name=step35_vl`
- `model_recipe_name=step35_vl_196b_a11b`
- `task=pretrain`
- `domain=vlm`

Then select a workload preset under:

- `scripts/performance/configs/step35_vl/`
