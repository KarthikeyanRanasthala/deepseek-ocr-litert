# Phase 0 Technical Feasibility Assessment: DeepSeek-OCR & Unlimited-SVG for LiteRT / LiteRT-LM

**Assessment Date:** 2026-12-21  
**Target Host Environment:** Apple MacBook Pro M4 Pro (14-core CPU, 20-core Metal 4 GPU, 48 GB unified memory, macOS 27.3 `arm64`)  
**Target Models:**
- `baidu/Unlimited-SVG` (primary target, macOS first)
- `deepseek-ai/DeepSeek-OCR` (architecture baseline)
- `baidu/Unlimited-OCR` (secondary target)

> **Epistemic Convention:** Throughout this document, every claim is tagged as:
> - **[VERIFIED]** — directly inspected from upstream source code, Hugging Face binary safetensors headers, PyPI metadata, or executed on this host.
> - **[EXPERIMENTAL]** — measured empirically on this MacBook Pro M4 Pro or reproduced from published third-party hardware test reports (cited explicitly).
> - **[ASSUMPTION / OPEN]** — unverified hypothesis requiring empirical validation in Phase 1–7.

---

## 1. Executive Summary

**Verdict: Technically Feasible — Recommended Primary Path is an Out-of-Tree `litert-torch` `ModelExtension` Producing a Standard `.litertlm` Artifact.**

1. **Zero architectural divergence across all three checkpoints [VERIFIED]:** `baidu/Unlimited-SVG`, `deepseek-ai/DeepSeek-OCR`, and `baidu/Unlimited-OCR` share **100% identical 2,710 BF16 tensors (`3,336,106,240` parameters)** and byte-identical vision encoder code (`deepencoder.py`). One reusable architecture implementation covers all three checkpoints cleanly via configuration.
2. **Standard MHA, NOT MLA [VERIFIED]:** All three `config.json` files set `use_mla: false`, `q_lora_rank: null`, `kv_lora_rank: null`. The decoder uses standard 10-head Llama MHA (`head_dim = 128`, no bias) with **Llama half-split (NeoX) RoPE** (`rope_theta = 10000.0`), avoiding LiteRT's asymmetric K/V head-dim MLA blocker completely.
3. **Native Sparse MoE Support Exists Upstream [VERIFIED]:** As of `litert-torch==0.11.1`, `ai-edge-litert==2.4.1`/`2.5.0`, and `litert-lm==0.21.0`, the `CUSTOM "moe"` op supports `activation="silu"` (SwiGLU), arbitrary `num_experts=64` / `num_active_experts=6`, FP32/INT8/INT4 (per-channel and blockwise) weights, and unnormalized DeepSeek top-k probabilities (`norm_topk_prob=False` preserved when `renormalized_top_weights=True`) across **CPU (XNNPACK & YNNPACK)**, **Metal GPU (macOS/iOS)**, **WebGPU (browser/desktop Dawn)**, and **OpenCL (Android)**.
4. **Standard LiteRT-LM Pipeline Suffices (No `omni/` Fork Needed) [VERIFIED]:** Single-view `Unlimited-SVG` (`2048×2048` → `1,057` vision tokens) and single-view `DeepSeek-OCR`/`Unlimited-OCR` (`1024×1024` → `273` vision tokens) fit directly into standard LiteRT-LM (`TF_LITE_VISION_ENCODER`, `TF_LITE_VISION_ADAPTER`, `TF_LITE_EMBEDDER`, `TF_LITE_PREFILL_DECODE`, `HF_Tokenizer_Zlib`, `LlmMetadataProto`, `ExecutorMetadataProto`).
5. **Native macOS ARM64 Conversion & Runtime Toolchain Verified [VERIFIED / EXPERIMENTAL]:** All core packages (`litert-torch==0.11.1`, `litert-converter==0.6.0`, `litert-quantizer==0.12.0`, `ai-edge-litert==2.4.1`, `litert-lm==0.21.0`, `litert-lm-api==0.21.0`, `torch==2.14.1`) publish native `macosx_12_0_arm64` / pure-Python wheels, install cleanly via `uv` on Python 3.12, and execute on both **XNNPACK CPU** and **Metal GPU (`libLiteRtMetalAccelerator.dylib`)** without Docker, CUDA, or TensorFlow.
6. **Key Engineering Risks to Manage:**
   - **2048×2048 SAM global attention memory (`16,384` tokens):** Naive decomposed relative-position bias materializes 6.44–12.88 GB per layer; query-chunking or decomposed/augmented attention is mandatory.
   - **32,768 context length:** `Unlimited-SVG` uses full causal attention (no sliding window); complex SVGs routinely exceed 8,192 tokens (where an existing community port truncates).
   - **Active Metal blockwise INT4 `FULLY_CONNECTED` bug (`LiteRT #13133`):** Must test INT8 vs channelwise INT4 vs blockwise INT4 carefully on Metal.
   - **Mobile GPU / WebGPU / NPU constraints:** Adreno GPU OOM on native `moe` op, mobile WebGPU 128 MiB per-buffer limit, 2 GiB WASM heap limit, and zero mobile/Apple NPU support for MoE.

---

## 2. Exact Architecture Specifications [VERIFIED]

All specifications below were extracted directly from upstream Hugging Face repositories, source files, and safetensors binary headers inspected on 2026-12-21:

| Repository | Revision / Commit SHA | License | Total Params |
| :--- | :--- | :--- | ---: |
| `huggingface.co/baidu/Unlimited-SVG` | `63a509cb38ff64917dbc76662bf2fdf4856e47b2` | MIT (Baidu 2026) | `3,336,106,240` (BF16, 6.67 GB) |
| `github.com/baidu/Unlimited-SVG` | `0ec023b0ef3e421fb431acb64d753d6d4928c1f2` | MIT | Inference scripts (`infer_hf.py`, `infer_vllm.py`) |
| `huggingface.co/deepseek-ai/DeepSeek-OCR` | `9f30c71f441d010e5429c532364a86705536c53a` | MIT (DeepSeek) | `3,336,106,240` (BF16, 6.67 GB) |
| `github.com/deepseek-ai/DeepSeek-OCR` | `09eaf526153e7a01ed16c9dea8c96282aaea29c0` | MIT | Reference HF & vLLM code |
| `huggingface.co/baidu/Unlimited-OCR` | `17613a82366d5139300f00cf8984aef90dbfe57f` | MIT (Baidu 2026) | `3,336,106,240` (BF16, 6.67 GB) |

### 2.1 Cross-Checkpoint Comparison

| Property | `deepseek-ai/DeepSeek-OCR` | `baidu/Unlimited-SVG` | `baidu/Unlimited-OCR` |
| :--- | :--- | :--- | :--- |
| **Safetensors keys / shapes / dtypes** | 2,710 BF16 tensors | **100% identical (0 diffs)** | **100% identical (0 diffs)** |
| **Safetensors `__metadata__`** | `{"format": "pt"}` | `null` *(quirk: breaks lazy HF loader without explicit state_dict load)* | `{"format": "pt"}` |
| **`deepencoder.py`** | 38,008 B (`sha256: 0ae2fb6d1e5a`) | **Byte-identical** | **Byte-identical** |
| **`use_mla`** | `false` | `false` | `false` |
| **`max_position_embeddings`** | `8,192` | **`32,768`** | **`32,768`** |
| **Attention Mask / KV Cache** | Full causal attention | **Full causal attention** | **Prefill-anchored + 128-slot ring buffer** (`sliding_window_size = 128`) |
| **Tokenizer (`vocab_size = 129,280`)** | 830 added tokens (816 special) | **4,279 added tokens** (+3,449 SVG domain tokens in IDs `76415..127993`) | Same as DeepSeek-OCR |
| **Default Vision View** | Multi-mode: 512/640/1024/1280 or Gundam (`1024` + `640` crops) | **Single `2048×2048` global view (`crop_mode=False`) → `1,057` vision tokens** | Base `1024×1024` (`273` tokens) or Gundam (`max_num=32`) |
| **Default Prompt & Token IDs** | Task prompt with `<image>` (`128815`) | `"<image> SVG:"` → `[0] + [128815]*1057 + [125430, 28]` (**1,060 tokens**), EOS=`1` | Document layout prompt with `<image>` (`128815`) |

### 2.2 Text Decoder Specification (`modeling_deepseekv2.py` + `configuration_deepseek_v2.py`)

- **Dimensions:** `vocab_size = 129,280` (untied `embed_tokens` and `lm_head`), `hidden_size = 1,280`, `num_hidden_layers = 12`, `rms_norm_eps = 1e-6`, **zero biases in every decoder projection**.
- **Attention (`use_mla = False`):**
  - Instantiates `transformers.models.llama.modeling_llama.LlamaAttention` (NOT `DeepseekV2Attention`).
  - Standard 1:1 Multi-Head Attention: `num_attention_heads = 10`, `num_key_value_heads = 10`, `head_dim = 128`, `scale = 1 / sqrt(128)`.
  - $W_Q, W_K, W_V, W_O \in \mathbb{R}^{1280 \times 1280}$ (no bias).
  - **RoPE — CRITICAL:** Standard **Llama half-split (NeoX) RoPE** (`rotate_half(x) = [-x[64:128], x[0:64]]`), `rope_theta = 10000.0`, `rope_scaling = None`, `attention_scaling = 1.0`. **Do NOT use the interleaved `apply_rotary_pos_emb` in `modeling_deepseekv2.py:368-375`**, which is dead code for the unused MLA path.
- **Layer 0 (Dense SwiGLU MLP, `first_k_dense_replace = 1`):**
  - `intermediate_size = 6,848`, `hidden_act = "silu"`, no bias:
    $$\text{MLP}_0(x) = W_{\text{down}}\bigl(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\bigr)$$
- **Layers 1–11 (DeepSeek-V2 MoE, `moe_layer_freq = 1`):**
  - **Router (`MoEGate`):** $W_r \in \mathbb{R}^{64 \times 1280}$, no bias (`topk_method = "greedy"`, no `e_score_correction_bias`). Explicitly computed in **FP32**:
    $$s = \text{softmax}_{\text{fp32}}(x_{\text{fp32}} W_{r,\text{fp32}}^\top) \in \mathbb{R}^{64}, \qquad (w, I) = \text{TopK}(s, k = 6)$$
  - **`norm_topk_prob = False`, `routed_scaling_factor = 1.0`:** Top-6 probabilities are **NOT renormalized** to sum to 1!
  - **Routed Experts (`experts.{0..63}`):** 64 bias-free SwiGLU MLPs, `moe_intermediate_size = 896` ($W_{\text{gate},e}, W_{\text{up},e} \in \mathbb{R}^{896 \times 1280}$, $W_{\text{down},e} \in \mathbb{R}^{1280 \times 896}$).
  - **Weighted Reduction (FP32):** $y_{\text{routed}} = \text{cast}_{\text{act}}\!\left(\sum_{j=1}^{6} w_j \cdot \text{cast}_{\text{fp32}}(E_{I_j}(x))\right)$.
  - **Shared Experts (`shared_experts`):** `n_shared_experts = 2`, fused into a **single** bias-free SwiGLU MLP of width $2 \times 896 = 1,792$, added unconditionally: $y = y_{\text{routed}} + \text{MLP}_{\text{shared}}(x)$.
- **Final Output:** `RMSNorm(h_11, eps=1e-6)` → `lm_head` (`1280 → 129,280`, no bias).

### 2.3 Vision Encoder Specification — DeepEncoder (`deepencoder.py` + `modeling_unlimitedsvg.py`)

1. **Unlimited-SVG `2048×2048` Global-View Preprocessing (`infer_hf.py`):**
   - `ImageOps.exif_transpose(img)` → composite RGBA/LA/PA transparency onto white `(255, 255, 255)` → `ImageOps.pad(img, (2048, 2048), method=BICUBIC, color=(127, 127, 127))`.
   - Normalize: `(u8 / 255.0 - 0.5) / 0.5 = u8 / 127.5 - 1.0 ∈ [-1, 1]`.
2. **Stage 1 — SAM ViT-B (`model.sam_model`, 95.57M params):**
   - `PatchEmbed`: `Conv2d(3, 768, k=16, s=16, bias=True)` → `[1, 128, 128, 768]` at `2048×2048` (`[1, 64, 64, 768]` at `1024×1024`).
   - `pos_embed`: stored `[1, 64, 64, 768]`; at `2048×2048` interpolated in FP32 to `128×128` via `bicubic` (`antialias=True, align_corners=False`).
   - 12 blocks (`dim=768, heads=12, head_dim=64, mlp_dim=3072`, **exact `nn.GELU()`**, `LayerNorm(eps=1e-6)`, biases on all linear layers):
     - Window blocks `{0,1,3,4,6,7,9,10}`: `window_size=14` (pads `128×128` → `140×140` = 100 windows of 196 tokens); `rel_pos_{h,w}` `[27, 64]`.
     - Global blocks `{2,5,8,11}`: full `128×128` = **`16,384` tokens**; `rel_pos_{h,w}` stored `[127, 64]` linearly interpolated in FP32 to `[255, 64]`. Decomposed 2D relative position bias `(rel_h + rel_w)` added after $QK^\top/\sqrt{64}$.
   - Neck + 4× Conv Downsampler: `Conv2d(768→256, k=1)` → `LayerNorm2d(eps=1e-6)` → `Conv2d(256→256, k=3, p=1)` → `LayerNorm2d(eps=1e-6)` → `net_2: Conv2d(256→512, k=3, s=2, p=1)` → `net_3: Conv2d(512→1024, k=3, s=2, p=1)` → **`[1, 1024, 32, 32]`** (total stride 64).
3. **Stage 2 — CLIP-L-14-224 (`model.vision_model`, 303.18M params):**
   - **Bypasses `embeddings.patch_embedding`** (602,112 dead params); takes SAM's `[1, 1024, 32, 32]` flattened to `[1, 1024, 1024]`, prepends `class_embedding` → `[1, 1025, 1024]`.
   - `position_embedding.weight` (`[257, 1024]` = CLS + `16×16`): grid interpolated in FP32 to `32×32` (`bicubic, antialias=True, align_corners=False`).
   - `pre_layrnorm` *(exact key spelling)* `LayerNorm(1024, eps=1e-5)` → 24 bidirectional blocks (`16` heads, `head_dim=64`, `fc1` 1024→4096, **`quick_gelu(x) = x * sigmoid(1.702 * x)`**, `fc2` 4096→1024, `LayerNorm(eps=1e-5)`).
4. **Stage 3 — Concatenation, Projector & 2D Layout (`2.63M` params):**
   - Drop CLIP CLS (`[:, 1:]`), concatenate **`[CLIP_out[:, 1:], SAM_flat]`** (CLIP first, SAM second) → `[1, 1024, 2048]`.
   - Linear projector `model.projector.layers`: `Linear(2048, 1280, bias=True)` → `[1, 1024, 1280]`.
   - Reshape `[32, 32, 1280]`, append `model.image_newline` (`[1280]`) to each row → `[32, 33, 1280]`, flatten `[1056, 1280]`, append `model.view_seperator` *(exact key spelling)* (`[1280]`) → **`[1, 1057, 1280]`**.

### 2.4 Exact Parameter Breakdown [VERIFIED]

| Component | Tensors | Exact Params | Share |
| :--- | ---: | ---: | ---: |
| Vision: SAM ViT-B + Neck + Downsampler | 179 | `95,569,152` | 2.86% |
| Vision: CLIP-L-14-224 (incl. 602k unused patch conv) | 293 | `303,177,728` | 9.09% |
| Vision: Linear Projector + `image_newline` + `view_seperator` | 4 | `2,625,280` | 0.08% |
| **Vision Subtotal** | **476** | **`401,372,160`** | **12.03%** |
| Decoder: `embed_tokens` `[129280, 1280]` | 1 | `165,478,400` | 4.96% |
| Decoder: Layer 0 (Attn + Dense MLP `6848`) | 9 | `32,852,480` | 0.98% |
| Decoder: Layers 1–11 Attention + Norms | 66 | `72,117,760` | 2.16% |
| Decoder: Layers 1–11 MoE Routers (`[64, 1280]`) | 11 | `901,120` | 0.03% |
| Decoder: Layers 1–11 Shared Experts (`1792`) | 33 | `75,694,080` | 2.27% |
| Decoder: Layers 1–11 Routed Experts (`64 × 896`) | 2,112 | `2,422,210,560` | 72.61% |
| Decoder: Final `norm` + `lm_head` `[129280, 1280]` | 2 | `165,479,680` | 4.96% |
| **Decoder Subtotal** | **2,234** | **`2,934,734,080`** | **87.97%** |
| **Grand Total** | **2,710** | **`3,336,106,240`** | **100.00%** |
| **Active Decoder Params / Token** | — | **`574,127,360`** | *(408.65M excl. `lm_head`)* |

---

## 3. Survey of Existing Public Implementations & Community Ports [VERIFIED]

| Project / Artifact | Scope | Architecture / Quantization | Key Findings & Limitations |
| :--- | :--- | :--- | :--- |
| **`google-ai-edge/{LiteRT,LiteRT-LM,litert-torch,litert-samples}`** | Official upstream | `litert-torch/generative/examples/deepseek/` is dense Qwen2.5-Distill only. Qwen4 (`LiteRT-LM v0.21.0`) & Gemma 4 26B-A4B prove multimodal MoE runtime. `inkling2_loop` (`litert-torch main`) is best out-of-tree multimodal MoE `ModelExtension` blueprint. | **Zero upstream support** for `DeepSeek-OCR`, `Unlimited-SVG`, or `Unlimited-OCR`. |
| **`mlboydaisuke/Unlimited-SVG-LiteRT`** (`b35a1dfe`, 2026-12-17) | Standalone `.litertlm` (3.46 GB) | Routed experts INT4-b128, dense/embed INT8, vision/adapter/KV FP32. Standard 9-section `.litertlm`. | **CPU-only** (no Metal/GPU/WebGPU), **capped at 8,192 ctx** (complex SVGs truncate), 7.2–7.5 GB RSS on x86-64, passes SSIM ≥ 0.95 on 18/18 Xeon runs & 1/1 Galaxy S26. No reusable conversion codebase. |
| **`litert-community/Unlimited-OCR` & `Unlimited-OCR-2`** (`john-rocky/hf-to-litertlm`) | Standalone converters (`unlimitedocr1_work`, `unlimitedocr2_work/moeop`) | `Unlimited-OCR-2` ships both all-64-expert (`3.81 GB`) and native `CUSTOM "moe"` INT8 (`3.79 GB`) `.litertlm` files for `1024×1024` (273 tokens). | Proves **native `CUSTOM "moe"` yields 3.1× speedup on Apple Metal**: **95–98 tok/s** on iPhone 18 Pro, **179–181 tok/s** on Mac M4 Max GPU, **27–32 tok/s** on Galaxy S26 CPU. Reveals Adreno GPU OOM (5.95 GB) on native `moe`, QNN NPU rejection, and Metal `TRANSPOSE→RESHAPE` vision bug. No `Unlimited-SVG` or `DeepSeek-OCR` recipe. |
| **`Blaizzy/mlx-vlm`** (`658fdab8`) | Upstream MLX-VLM | Native `unlimited_svg`, `deepseekocr`, `unlimited_ocr` support; merged chunked SAM global attention (`chunk_size ≤ 1024`). | Ideal Phase 1 macOS baseline; note stock `MoEGate` runs linear/reduction in BF16 instead of FP32. |
| **`Anionex/unlimited-svg-mlx`** (`49e840ca`) | Specialized MLX Metal | FP32 router/reduction (`OfficialMoE`), chunked SAM global attention, custom Metal screened `GreedyHead` (accelerates `lm_head` which is 29% of active params). | Reaches 192 tok/s (BF16) / 278 tok/s (Q8) on M5 Pro, 16/16 byte-identical greedy SVGs. |
| **`Xylolabs/Unlimited-SVG-MLX-4bit`** & **`dennny123/Unlimited-SVG-mlx-8bit`** | Quantized MLX checkpoints | Empirical quantization Pareto study: 8-bit (3.92 GB, 96.3% top-1), 4-bit mixed (2.71 GB, 92.8% top-1, 8/8 valid SVGs), 3-bit (2.41 GB, 7/8 — breaks `</svg>` closure). | Establishes clear precision floor: **routed experts safe at INT4**, dense/embed/lm_head at **INT8**, vision/router/norms at **FP16/FP32**. |
| **`linoyts/Unlimited-SVG-ONNX`** (`d9f71597`) | Transformers.js WebGPU | Repackaged as `llava` + `llama` (`vision_encoder_fp16` 839 MB + `embed_q4f16` 93 MB + `decoder_q4f16` 1.57 GB = ~2.50 GB total, FP16 KV cache). | Useful browser WebGPU validation baseline in Phase 6–7. |

---

## 4. Upstream Source File References [VERIFIED]

### `google-ai-edge/litert-torch` (`v0.11.1` / `main` `53ff6bb73d`)
- `litert_torch/generative/layers/moe.py` — `moe_experts`, `litert_torch::moe_{fp32,int8,int4,int2}`, `_moe_custom_options`, `flatten_expert_weight`, `litert_moe_experts_forward`
- `litert_torch/generative/export_hf/model_ext/extension.py` — `ModelExtension` base class, `CompositeModelExtension`, `load_extension_file`, `resolve_model_extension`, `ENTRY_POINT_GROUP`
- `litert_torch/generative/export_hf/model_ext/inkling2_loop/` — multimodal MoE reference extension (128 experts / top-8, `tfl.topk_v2`, `tfl.custom "moe"`, static ViT vision export, W4B32 recipe)
- `litert_torch/generative/export_hf/model_ext/nemotron_h/patch.py` — `tfl.topk_v2` MoE router patching under Converter V2
- `litert_torch/generative/export_hf/core/quantization.py` — `dynamic_wi8_moe_afp32`, `dynamic_wi4_moe_afp32`, `dynamic_wi4b32_moe_afp32`
- `litert_torch/generative/export_hf/core/export_lib.py` & `litert_lm_builder.py` — multimodal `.litertlm` packaging
- `litert_torch/_convert/converter_v2.py` — V2 MLIR bytecode converter & TensorFlow flag check (`is_supported()`)

### `google-ai-edge/LiteRT` (`v2.5.0` / `main` `a8d19cf044`)
- `tflite/delegates/xnnpack/moe_delegate_kernel.cc` — XNNPACK CPU `CUSTOM "moe"` kernel (FP32 act; FP32/INT8/INT4/INT2 weights; `silu`, `gelu`, `gelu_tanh`; `externalize_moe_weights` supported)
- `tflite/delegates/ynnpack/moe.cc` — YNNPACK CPU `CUSTOM "moe"` and `STABLEHLO_COMPOSITE "odml.moe_experts"` (FP32/FP16/BF16 act; `int2` rejected on `CUSTOM "moe"`)
- `ml_drift_delegate/delegate/composite/moe_experts_{parser,kernel}.cc` & `ir/moe_experts_parser.cc` — ML Drift GPU (Metal, WebGPU, OpenCL) `CUSTOM "moe"` parser & kernel (`batch == 1`, `IsConstantTensor` required, `silu`/`gelu_tanh`, FP32/INT8/INT4/INT2)
- `ml_drift_delegate/tflite/support/support*.cc` — GPU operator constraint checks (`SLICE`/`STRIDED_SLICE` static-only, `GATHER` 1D INT32 only, no `GATHER_ND`/`SCATTER_ND`, `TOPK_V2`, `DYNAMIC_UPDATE_SLICE`, `odml.sdpa_*`)
- `litert/js/packages/core/src/streamed_loading.ts` — WebGPU external weight streaming past 2 GiB WASM limit

### `google-ai-edge/LiteRT-LM` (`v0.21.0` / `main` `41010c8051`)
- `models/qwen4/` & `runtime/conversation/model_data_processor/qwen4_data_processor.cc` — multimodal MoE metadata & patchified VLM processor
- `runtime/executor/vision_litert_compiled_model_executor.cc` — fixed-resolution (`[1, H, W, 3]`) and multi-signature (`vision_<N>`) vision executors
- `runtime/components/embedding_lookup/embedding_lookup_manager.cc` — `ExecutorVisionData::kSpecialToken` (`-1`) vision embedding injection
- `runtime/proto/llm_model_type.proto` & `runtime/proto/executor_metadata.proto` — `GenericModel` / `FastVlm` vision metadata, `ATTENTION_MASK_TYPE_VISION_BIDIRECTIONAL`, sliding-window local KV cache
- `omni/omni_engine.h`, `omni/multi_staged_session.h`, `omni/omni_registry.h` — experimental C++-only multi-stage pipeline framework
- `js/packages/core/src/readable_stream_data_stream_wrapper.ts` — browser WebGPU `.litertlm` streaming loader

### `google-ai-edge/litert-samples`
- `models/lfm/lfm3_vl_2b/converted/lfm3_vl_extension.py` — out-of-tree VLM `ModelExtension` producing stock `.litertlm`
- `skills/litert-conversion-workflow/references/{vlm-conversion.md,architecture-walls.md}` — folding vision markers (`image_newline`, `view_seperator`) into vision adapter output

---

## 5. Component-Level Compatibility Matrix

| Component | Target Math | `litert-torch 0.11.1` Export | CPU (XNNPACK / YNNPACK) | macOS/iOS GPU (Metal) | Browser GPU (WebGPU) | Android GPU (OpenCL / Vulkan) | Mobile / Apple NPU |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Token Embedder (`129280×1280`)** | `EMBEDDING_LOOKUP` | Supported (`TF_LITE_EMBEDDER`) | Supported (FP32/INT8) | Supported (INT8; watch `#13133` for FP32+sharing) | Supported (INT8 ~165 MB; watch 128 MB Adreno limit) | Supported (INT8/INT4) | Partial |
| **Decoder RMSNorm** | FP32 variance, `eps=1e-6` | Supported (`odml.rms_norm`) | Supported | Supported | Supported | Supported | Supported |
| **Decoder Llama MHA + NeoX RoPE** | 10 Q/KV heads, `head_dim=128`, no bias, `theta=10000` | Supported (`odml.sdpa_transposed` / standard SDPA + real `rotate_half`) | Supported (watch XNNPACK sin/cos drift → table/precomputed RoPE) | Supported | Supported | Supported | Partial (KV `DynamicUpdateSlice` rejected on QNN) |
| **Decoder Full KV Cache (8k–32k)** | 12L × 10H × 128D | Supported (`LiteRTLMCache`) | Supported (FP32: 4.0 GB @ 32k; 1.0 GB @ 8k) | Supported (FP16: 2.0 GB @ 32k; 503 MB @ 8k) | Supported (bound by browser GPU memory & buffer limits) | Memory-bound on 8–12 GB phones above 8k | Unsupported on QNN |
| **Unlimited-OCR Ring-Buffer SW Attn** | Prefill pinned + 128-slot ring | Needs custom mask/cache in `ModelExtension` | Supported (`input_attn_mask_local`) | Supported | Supported | Supported | Unsupported |
| **Layer 0 Dense SwiGLU (`6848`)** | `SiLU(gate) * up → down` | Supported | Supported (FP32/INT8/INT4) | Supported (watch `#13133` blockwise INT4 FC) | Supported | Supported | Supported |
| **MoE Router (`64`, top-6 softmax)** | FP32 linear + FP32 softmax + greedy top-6 (`norm_topk_prob=False`) | Supported via **`torch.ops.tfl.topk_v2`** (`INT32`) | Supported | Supported | Supported | Supported | N/A |
| **MoE Routed Experts (`64×896`, SwiGLU)** | `CUSTOM "moe"`, `activation="silu"`, `renormalized_top_weights=True` | Supported (`moe_fp32`, `moe_int8`, `moe_int4`) | **Supported** (XNNPACK FP32 act; YNNPACK FP32/FP16/BF16 act, no `int2`) | **Supported** (batch=1, `externalize_moe_weights=False`) | **Supported** (batch=1; INT8=73 MiB, INT4=37 MiB per weight tensor) | **OpenCL supported** (Adreno RAM OOM risk at INT8); Vulkan via Dawn WebGPU | **Unsupported** (NVIDIA TRT-RTX only; Apple CoreAI/QNN/MTK/Tensor = None) |
| **MoE Shared Experts (`1792`, SwiGLU)** | Dense SwiGLU added to routed output | Supported (`routed + shared`) | Supported | Supported (upstream PR `#13146` adds Metal folding) | Supported | Supported | N/A |
| **LM Head (`1280 → 129280`)** | Dense matmul, no bias | Supported | Supported (INT8 recommended) | Supported | Supported (INT8 = 165 MiB → check `maxStorageBufferBindingSize`) | Supported | Partial |
| **SAM ViT-B (Window + Global Attn)** | `16×16` patch, 8 window (`14×14`) + 4 global (`128×128`), decomposed rel-pos, exact `GELU` | Supported with **query-chunked global attn** + static pre-interpolated `pos_embed`/`rel_pos` | Supported (slow at `2048×2048` in FP32) | Supported (**avoid `flatten(2).transpose`** Metal bug) | Supported (must avoid dynamic slice & `GATHER_ND`) | Supported (watch memory at `2048×2048`) | Partial |
| **CLIP-L-14-224 + Projector + 2D Layout** | `quick_gelu`, concat `[CLIP, SAM]`, Linear `2048→1280`, fold `image_newline` + `view_seperator` | Supported (`TF_LITE_VISION_ENCODER` + `TF_LITE_VISION_ADAPTER`) | Supported | Supported (FP16 LayerNorm pre-scaling prevents overflow) | Supported | Supported | Partial |
| **Tokenizer (`HF_Tokenizer_Zlib`)** | BPE `129,280` vocab (+3,449 SVG tokens) | Supported (`tokenizer_path_override`) | Supported | Supported | Supported | Supported | N/A |

---

## 6. Supported vs. Unsupported Operators & Export Rules [VERIFIED]

### Supported Key Operators
- `CUSTOM "moe"` (`activation="silu"`, `fp32`/`int8`/`int4`/`int2`, per-channel & blockwise; `renormalized_top_weights=True` preserves unnormalized weights).
- `TOPK_V2` (emitted via `torch.ops.tfl.topk_v2`, outputs `INT32` indices).
- `odml.rms_norm`, `odml.group_norm`, `odml.scaled_dot_product_attention`, `odml.sdpa_transposed`, `odml.fused_sdpa_cache_update`, `odml.cache_update`, `DYNAMIC_UPDATE_SLICE`.
- `CONV_2D`, `FULLY_CONNECTED`, `BATCH_MATMUL`, `GELU`, `LOGISTIC` (for `SiLU` & `quick_gelu`), `SOFTMAX`, `EMBEDDING_LOOKUP`, `PAD`, `RESHAPE`, `TRANSPOSE`, `CONCATENATION`, `SPLIT`.

### Unsupported / Forbidden Patterns (Must Avoid in Exported Graphs)
1. **`torch.topk` directly:** Produces `INT64` indices (rejected by GPU delegates) and lowers to `stablehlo.sort` under V2. **Solution:** Always use `torch.ops.tfl.topk_v2`.
2. **Dynamic `SLICE` / `STRIDED_SLICE`:** ML Drift GPU requires compile-time constant `begin`/`end`/`size`/`strides`. **Solution:** Fixed-resolution vision graphs (`2048×2048` / `1024×1024`) and static chunk loops.
3. **`GATHER_ND` / `SCATTER_ND` / >1D `GATHER`:** Not implemented in ML Drift GPU (`support.cc`). **Solution:** Reshape/permute/strided static slices or 1D `INT32` `GATHER`.
4. **`INT64` tensors or rank > 4 tensors:** Rejected by ML Drift GPU. **Solution:** Keep all indices `INT32` and flatten intermediate dimensions to rank ≤ 4.
5. **Complex RoPE (`torch.polar` / `view_as_complex`):** Fails lowering. **Solution:** Explicit real-valued `cos`/`sin` half-split `rotate_half`.
6. **`flatten(2).transpose` in vision graphs:** Triggers a verified Metal `TRANSPOSE→RESHAPE` miscompilation (`hf-to-litertlm`). **Solution:** Use `permute(0, 2, 3, 1).reshape(...)`.
7. **TFLite builtin CPU (no delegate) for `CUSTOM "moe"`:** No builtin reference kernel exists in `tflite/kernels/`. **Solution:** Always execute with XNNPACK/YNNPACK CPU or ML Drift GPU delegate (and keep a dense PyTorch/TFLite fallback module strictly for unit cross-checking).
8. **`externalize_moe_weights=True` on GPU:** ML Drift checks `tflite::IsConstantTensor()`. **Solution:** Keep `externalize_moe_weights=False` for GPU/Metal/WebGPU bundles (only enable for CPU-only bundles).

---

## 7. Native macOS ARM64 Toolchain Verification [VERIFIED / EXPERIMENTAL]

Tested live on this Apple M4 Pro (macOS 27.3, `arm64`, Python 3.12.16 via `uv`):

| Check | Result | Evidence / Notes |
| :--- | :--- | :--- |
| Dependency resolution (`litert-torch==0.11.1`, `litert-lm==0.21.0`, `pytest`, `ruff`) | **PASS** | Resolved 106 packages / installed 80 packages cleanly into `.venv` (`uv.lock`). Zero source builds needed. |
| Installed core versions | **Verified** | `torch==2.14.1` (MPS available), `litert-torch==0.11.1`, `ai-edge-litert==2.4.1`, `litert-converter==0.6.0`, `litert-quantizer==0.12.0`, `litert-lm==0.21.0`, `litert-lm-api==0.21.0`, `litert-lm-builder==0.21.0`, `transformers==5.27.1`. |
| PyTorch → `.tflite` conversion (`litert_torch.convert`) | **PASS** | Converter V1 (`litert-converter==0.6.0`) converted test `Linear+SiLU` module in 6s with **zero TensorFlow dependency**. |
| `ai_edge_litert.CompiledModel` CPU execution | **PASS** | `XNNPACK CPU accelerator` registered and ran (`max_abs_diff = 1.19e-07` vs PyTorch FP32). |
| `ai_edge_litert.CompiledModel` GPU execution | **PASS** | `libLiteRtMetalAccelerator.dylib` (`GPU Metal`, Metal Residency Set initialized) ran natively (`max_abs_diff = 1.46e-03`, default FP16 GPU compute). |
| Converter V2 (`converter_v2.is_supported()`) | **False (without TF)** | Requires `tensorflow==2.22.0` (or `tf-nightly` on Python 3.11) with `convert_mlir_bytecode`. **Not needed** for our 3.3B model on 48 GB unified memory (Converter V1 handles 3.3B comfortably and supports `moe_exports_implementation`). |
| `mlx-vlm` coexistence | **Separate group / venv recommended** | On PyPI, `mlx==0.33.0` (`macosx_27_0_arm64`) and `mlx-vlm==0.8.5` exist natively, but cross-platform resolution pinned older `mlx==0.29.3`. Keeping MLX baseline dependencies in an optional `mlx` group (or separate uv environment) prevents dependency downgrades. |
| Known macOS runtime/tooling caveats | **Documented** | 1) Always `import litert_torch` before `transformers.models.*` and never mix `tensorflow-text` (`litert-torch #1049`). 2) **[CORRECTED IN M1–M7]:** The published macOS `litert-lm==0.21.0` / `litert-lm-api==0.21.0` wheel executes GPU models via **Dawn WebGPU-over-Metal** (logging `Selected adapter: Apple M4 Pro, arch=metal-3, vendor=apple, backend=Metal` through Dawn), whereas `ai-edge-litert==2.4.1` (`libLiteRtMetalAccelerator.dylib`) and iOS `CLiteRTLM.xcframework v0.21.0` execute directly on **native Metal**. |

---

## 8. Known Blockers, Risks & Proposed Solutions

| # | Blocker / Risk | Severity | Root Cause | Proposed Solution |
| :--- | :--- | :--- | :--- | :--- |
| **B1** | **SAM global attention OOM at `2048×2048`** | High | 4 global blocks have `L = 16,384` tokens; full `[1, 12, 16384, 16384]` decomposed rel-pos bias = 6.44–12.88 GB. | Implement static **query-chunked attention** (`chunk_size = 512` or `1024`, matching `mlx-vlm`/`nemotron_parse_2`) OR augmented matmul (`[q*s | rel_h | rel_w] @ [k | Eh | Ew]^T`), keeping peak attention scratch ≤ 64 MB. Pre-interpolate `pos_embed` and `rel_pos_{h,w}` at export time. |
| **B2** | **Metal blockwise INT4 FC heap overwrite (`LiteRT #13133`)** | High | Upstream bug in `RearrangeWeightsInt8AsUint4` on Metal for blockwise INT4 `FULLY_CONNECTED` (and FP32 `EMBEDDING_LOOKUP` with `constant_tensor_sharing`). | Test FP32, INT8 channelwise, INT4 channelwise, and INT4 blockwise-32 individually on Metal in Phase 2/5. Default dense layers + `embed_tokens` + `lm_head` to **INT8 channelwise** (which also matches `Xylolabs`'s optimal accuracy sweet spot!) and use INT4 only on `CUSTOM "moe"` routed experts (different kernel path — verify in Phase 2!). |
| **B3** | **Long-context KV cache memory (up to 32k tokens for complex SVGs)** | Medium | Unlimited-SVG uses full causal attention (no sliding window). At 32k context, FP32 KV cache = 4.03 GB, FP16 KV cache = 2.01 GB. | Target **16,384** or **32,768** context on 48 GB Mac (with FP16 GPU activations/KV cache where supported) and provide configurable export context presets (`8192` for mobile/browser, `16384`/`32768` for desktop). |
| **B4** | **GenericModel lacks custom normalization proto fields** | Low | `LlmModelType.GenericModel` / `FastVlm` feeds `[1, H, W, 3]` NHWC in `[0, 1]`, while DeepEncoder requires `(x - 0.5) / 0.5`. | Fold `x * 2.0 - 1.0` and NHWC→NCHW permute directly into the front of `TF_LITE_VISION_ENCODER` (and fold `image_newline` / `view_seperator` into `TF_LITE_VISION_ADAPTER`) so stock LiteRT-LM needs **zero C++ patches**. |
| **B5** | **XNNPACK zero block-scale failure & RoPE sin/cos drift** | Medium | XNNPACK rejects `scale == 0.0` in blockwise INT4; XNNPACK `SIN`/`COS` can drift vs PyTorch over 32k positions. | Post-quantization scale floor at `2^-14` (`6.1e-5`); precompute FP32 RoPE `cos`/`sin` table in model graph (`RopeTable` lookup via `GATHER` or unquantized FC) instead of runtime `SIN`/`COS`. |
| **B6** | **Adreno GPU OOM on native `moe` op & WebGPU 128 MiB per-buffer limit** | Medium (Phase 7) | Mobile Adreno GPUs OOM'd at 5.95 GB on INT8 native `moe` (`Unlimited-OCR-2`), and Adreno 750 caps `maxStorageBufferBindingSize` at 128 MiB. | INT4 routed experts cut each expert tensor to **36.7 MiB** (well under 128 MiB) and total model size to **~2.2–2.6 GB**. For `embed_tokens` / `lm_head` (`129280×1280` = 165 MiB in INT8), evaluate INT4 (83 MiB) or split vocab projection if targeting 128 MiB WebGPU adapters. |
| **B7** | **Multi-crop Gundam mode (`DeepSeek-OCR` / `Unlimited-OCR`)** | Low (Phase 4+) | Standard single-image LiteRT-LM VLM executor runs one contiguous image embedding block per image. | Ship fixed-resolution single-view (`2048×2048` for Unlimited-SVG; `1024×1024` for DeepSeek-OCR/Unlimited-OCR) in stock `.litertlm` first. Support Gundam multi-crop later via either multi-image prompt tokens (`N` crop images + 1 global image) or a thin host-side `CompiledModel` / `Omni` orchestrator. |
| **B8** | **`AutoImageProcessor` missing `trust_remote_code`** | Low | `litert_torch/generative/export_hf/core/export_lib.py:879` omits `trust_remote_code=True`; `Unlimited-SVG` safetensors also has `__metadata__: null`. | Load weights explicitly from safetensors in our `ModelExtension` and supply synthetic sample inputs in `VisionExportable` without calling `AutoImageProcessor`. |

---

## 9. Recommended Conversion & Runtime Architecture

### Architecture Separation
1. **Architecture-generic package (`src/deepseek_ocr_litert/`):**
   - `config.py`: Unified `DeepSeekOCRFamilyConfig` + checkpoint profile presets (`unlimited_svg`, `deepseek_ocr`, `unlimited_ocr`).
   - `reference/`: Exact PyTorch ground-truth implementations (`modeling_deepseekv2.py` + `deepencoder.py` math) for parity testing without requiring `transformers==4.46.3` remote code.
   - `litert/`: LiteRT-exportable PyTorch modules:
     - `decoder.py`: Llama MHA + precomputed NeoX RoPE + KV cache + dense Layer 0 + sparse `CUSTOM "moe"` (`tfl.topk_v2` + `litert_torch.generative.layers.moe.moe_experts(..., activation="silu")`) + fused shared expert + optional sliding-window mask (for `Unlimited-OCR`).
     - `vision.py`: Query-chunked SAM ViT-B + CLIP-L-14-224 (`TF_LITE_VISION_ENCODER`) and Linear Projector + folded `image_newline`/`view_seperator` (`TF_LITE_VISION_ADAPTER`), with `[0, 1]` NHWC → `[-1, 1]` NCHW folded at input.
   - `extension.py`: Out-of-tree `litert_torch` `ModelExtension` subclass producing a stock `.litertlm` bundle:
     - `TF_LITE_VISION_ENCODER` (FP16/FP32)
     - `TF_LITE_VISION_ADAPTER` (FP16/FP32)
     - `TF_LITE_EMBEDDER` (INT8 channelwise)
     - `TF_LITE_PREFILL_DECODE` (INT4 routed experts + INT8 dense/attn/shared/lm_head + FP32 router/norms/RoPE table)
     - `HF_Tokenizer_Zlib` (raw `tokenizer.json` preserving all 3,449 SVG tokens)
     - `LlmMetadataProto` (`GenericModel` or `FastVlm` vision contract, stop token `1`, BOS `0`) & `ExecutorMetadataProto`
2. **Runtime Execution:**
   - **Primary:** Stock `litert-lm` (`v0.21.0+`) via Python API (`litert_lm.Engine` / `Conversation`), CLI (`litert-lm`), Swift (iOS/macOS), Kotlin (Android), and `@litert-lm/core` (browser WebGPU) — **zero upstream runtime patches required**.
   - **Direct testing / micro-benchmarking:** `ai_edge_litert.compiled_model.CompiledModel` on XNNPACK CPU and Metal GPU for isolated block/stage numerical parity tests.

### Alternatives If Standard LiteRT-LM Integration Hits a Blocker
1. **Alternative A — Direct `CompiledModel` Host Orchestrator (Python/C++/TS):** Run the exported `.tflite` subgraphs (`vision_encoder`, `vision_adapter`, `embedder`, `prefill_decode`) directly through `ai_edge_litert.compiled_model.CompiledModel` (or `@litertjs/core` in browser) with a ~150-line host KV-cache/sampling loop. Unlocks multi-crop Gundam mode, custom `2048×2048` aspect-preserving padding, and arbitrary context/quantization experiments immediately even if `LlmMetadataProto` has a quirk.
2. **Alternative B — All-64-Experts Dense Fallback:** If a specific target delegate (e.g., an older Android GPU or NPU) fails on `CUSTOM "moe"`, swap `moe_experts` for a fused `FULLY_CONNECTED` + masked reduction path (proven by `litert-community/Unlimited-OCR`), accepting ~2–3× lower decode speed for universal delegate compatibility.
3. **Alternative C — `Any2Any` + LiteRT Omni C++ Stage Pipeline:** Only if dynamic multi-tile Gundam streaming or custom C++ image preprocessing must be encapsulated inside a single C++ Omni runner.

---

## 10. Estimated Implementation Complexity

| Phase | Scope | Complexity | Primary Risks |
| :--- | :--- | :--- | :--- |
| **Phase 1: Repo & MLX/PyTorch Baseline** | `mise`/`uv` repo, fixtures, MLX-VLM & PyTorch reference captures | Low (1–2 days) | Downloading 6.67 GB checkpoint; isolating `mlx-vlm` deps from `litert-torch`. |
| **Phase 2: Decoder MoE Feasibility Spike** | 1 Attention + 1 MoE block (`64` experts, `top-6`, shared experts, `SiLU`) on CPU + Metal | Low–Medium (1 day) | Confirming Metal GPU `CUSTOM "moe"` parity, unnormalized `top_weights`, and INT8/INT4 quantization (`#13133`). |
| **Phase 3: Vision Encoder (DeepEncoder)** | Chunked SAM ViT-B + CLIP-L + Projector + `image_newline`/`view_seperator` at `2048×2048` | Medium–High (2–4 days) | Memory-safe query-chunked 16k-token global attention; Metal `TRANSPOSE→RESHAPE` & FP16 LayerNorm overflow. |
| **Phase 4: End-to-End LiteRT-LM Integration** | Full 12-layer decoder + Vision + Embedder + `ModelExtension` → stock `.litertlm` | Medium (2–3 days) | Exact `GenericModel`/`FastVlm` prompt & vision preprocessing alignment; 16k–32k KV cache export size. |
| **Phase 5: Quantization & Performance** | Mixed INT4-routed / INT8-dense / FP16-vision recipes, Metal tuning, long context | Medium (2–3 days) | Balancing SVG XML validity & SSIM vs size/speed; avoiding `#13133` & XNNPACK zero-scale pitfalls. |
| **Phase 6: Validation & Benchmarks** | Parity + SVG SSIM/validity + throughput/memory vs PyTorch, MLX, ONNX | Low–Medium (1–2 days) | Reproducible multi-context harness (1k–16k+ tokens). |
| **Phase 7: Browser WebGPU, Android, iOS** | `@litert-lm/core` / `@litertjs/core` TS integration + mobile validation | Medium–High (3–5 days) | 2 GiB WASM heap / streaming loader, 128 MiB mobile WebGPU buffer limit, Adreno GPU memory budget. |

---

## 11. Open Experimental Items for Immediate Phase 2 Spike [ASSUMPTION / OPEN]

The following items must be confirmed empirically right now in the Phase 2 feasibility spike on this M4 Pro before scaling to the full 12-layer decoder:
1. Verify `litert_torch.generative.layers.moe.moe_experts(..., activation="silu", weight_type="fp32")` + `torch.ops.tfl.topk_v2` exports cleanly via Converter V1 (`litert-converter==0.6.0`) and runs on **both XNNPACK CPU and Metal GPU (`ai-edge-litert==2.4.1`)** at exact production dimensions (`D=1280, E=64, top_k=6, H_moe=896, H_shared=1792`).
2. Empirically prove that `renormalized_top_weights=True` does **NOT** renormalize `top_weights` at runtime (tested with unnormalized top-6 softmax probabilities summing to `< 0.5`).
3. Verify numerical parity of a full representative **DeepSeek-V2 Decoder Block** (RMSNorm + Llama MHA with NeoX RoPE + KV Cache + RMSNorm + Sparse MoE + Shared Experts) for both prefill (`S > 1`) and single-token decode (`S = 1`) on CPU and Metal GPU.
4. Test `litert-quantizer==0.12.0` MoE recipes (`dynamic_wi8_moe_afp32`, `dynamic_wi4_moe_afp32`, `dynamic_wi4b32_moe_afp32`) on CPU and Metal GPU to detect any Metal kernel or `#13133` failures early.

---

## 12. Milestone 8A Extension: `deepseek-ai/DeepSeek-OCR-2` (`DeepEncoderV2`) [VERIFIED]

Extended the standalone architecture package cleanly to `deepseek-ai/DeepSeek-OCR-2` (Apache-2.0) by reusing the identical 12-layer sparse MoE decoder (`2,234` keys) and SAM ViT-B backbone (`out_channels=896`) while implementing the 24-layer `Qwen2-0.5B` visual causal-flow encoder (`src/deepseek_ocr_litert/vision_encoder_v2.py`) with zero `BROADCAST_TO` ops, grouped 3D-BMM GQA, and adaptive max-normalized FP16 RMSNorm. Verified end-to-end across **macOS M4 Pro (GPU + CPU)**, **Chrome WebGPU**, **physical iPhone 15 (A16 Metal GPU + CPU 4t, zero cold-launch jetsam)**, and **physical OnePlus Pad Lite (Helio G100 CPU 6t + ARM Mali-G57 MC2 OpenCL GPU with `3,332/3,332` vision nodes and `711/711` + `684/684` decoder nodes in single `LITERT_CL` partitions)**. Released 1024 px artifacts execute single-view global OCR (`257` vision tokens); upstream's multi-crop `crop_mode=True` dynamic tiling and `no_repeat_ngram_size=20` are outside the stock single-view `.litertlm` contract.
