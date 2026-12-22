# AGENTS.md

Guidance for engineering agents working in this repository.

## Project Mission

Build a reusable, architecture-level LiteRT / LiteRT-LM implementation for the DeepSeek-OCR VLM family:
1. `baidu/Unlimited-SVG` (primary target, macOS first)
2. `deepseek-ai/DeepSeek-OCR`
3. `baidu/Unlimited-OCR` (secondary target)

Ultimate deployment targets: macOS (CPU + Metal/WebGPU), WebGPU browsers, Android, and iOS.

## Engineering Rules

- **Source of truth**: Always treat the original upstream PyTorch modeling code (`modeling_unlimitedsvg.py`, `modeling_deepseekv2.py`, `deepencoder.py`) as the mathematical ground truth. Secondary MLX/ONNX/community ports are reference data points only.
- **Architecture over wrappers**: Keep DeepSeek-OCR family architecture code separate from checkpoint-specific configuration (context length, preprocessing resolution, sliding window vs full causal attention, tokenizer overrides).
- **Correctness before optimization**: Establish FP32 numerical parity first, then evaluate BF16/FP16, INT8, INT4, and mixed-precision quantization. Never silently alter architecture math (e.g., RoPE style, MoE weight normalization, activation function) to improve speed.
- **Mandatory numerical parity**: Every exported block and pipeline stage must have automated parity tests against the PyTorch reference.
- **No fabricated data**: Never report benchmark numbers, backend compatibility, or operator support without direct execution evidence.
- **Keep docs synchronized**: Update `docs/feasibility.md`, `docs/architecture.md`, `docs/implementation-plan.md`, `docs/decisions.md`, `docs/benchmarks.md`, `docs/blockers.md`, and `PROGRESS.md` as milestones complete.
- **Never commit large binaries**: Model weights, `.tflite`, `.litertlm`, `.safetensors`, and temporary caches stay out of git.

## Environment & Commands

- Managed via `mise` (`mise.toml`) and `uv` (`pyproject.toml`, `uv.lock`) on macOS ARM64 with Python 3.12.
- Always run commands inside the project environment:
  - `uv run pytest` — run unit and numerical parity test suites.
  - `uv run python ...` — execute conversion, spike, and verification scripts.
- **Import ordering caveat on macOS**: Always `import litert_torch` before `transformers.models.*` and avoid importing `tensorflow-text` alongside `litert_converter` (upstream `litert-torch` issue #1049 `dyld` symbol collision).

## Critical Architecture Invariants

1. **Attention is standard Llama MHA (`use_mla=False`)**: 10 Q heads, 10 KV heads, `head_dim=128`, **no biases**, **half-split (NeoX) RoPE** (`rope_theta=10000.0`, `rope_scaling=None`) — NOT DeepSeek-V2 interleaved RoPE.
2. **MoE routing (`MoEGate`)**: `n_routed_experts=64`, `num_experts_per_tok=6`, `n_shared_experts=2` (fused single MLP width `1792`), `moe_intermediate_size=896`, `scoring_func="softmax"`, `topk_method="greedy"`, **`norm_topk_prob=False`**, `routed_scaling_factor=1.0`, FP32 router and FP32 weighted reduction, SwiGLU (`SiLU`).
3. **Vision (DeepEncoder)**: SAM ViT-B (`gelu`) → neck + 4× conv downsampler → CLIP-L-14-224 (`quick_gelu`, bypassing CLIP `patch_embedding`) → concat `[CLIP[:, 1:], SAM_flat]` → linear projector `2048→1280` → row-wise `image_newline` + trailing `view_seperator` (`1,057` tokens at `2048×2048`, `273` tokens at `1024×1024`).
4. **Converter / Runtime constraints**:
   - Use `torch.ops.tfl.topk_v2` (`int32` indices) instead of `torch.topk` (`int64` / `stablehlo.sort`).
   - Keep `renormalized_top_weights=True` in `tfl.custom "moe"` FlexBuffers option so the kernel does NOT renormalize unnormalized top-6 softmax probabilities.
   - Avoid `flatten(2).transpose` in vision graphs (Metal `TRANSPOSE→RESHAPE` miscompilation); use `permute(0, 2, 3, 1).reshape(...)`.
   - Keep `externalize_moe_weights=False` for GPU targets.
