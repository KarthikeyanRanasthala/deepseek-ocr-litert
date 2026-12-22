# Architecture: Unlimited-SVG Sparse GPU Decoder for LiteRT-LM

## 1. Model Architecture Summary (`baidu/Unlimited-SVG`)

Verified directly from `baidu/Unlimited-SVG` (`config.json`, `configuration_deepseek_v2.py`, `modeling_deepseekv2.py`, `modeling_unlimitedsvg.py`, `deepencoder.py`, revision `63a509cb`, MIT License):

- **Total parameters:** `3,336,106,240` (`2,710` BF16 tensors: `401.37M` vision + `2,934.73M` decoder)
- **Active decoder parameters per token:** `574.13M` (`408.65M` excluding `lm_head`)
- **Vision Encoder (DeepEncoder — 100% standalone FP16 export in Milestone 4, `841.25 MB`):**
  - `2048×2048` single global view (`EXIF transpose → alpha on white → BICUBIC pad (127, 127, 127) → (x / 255 - 0.5) / 0.5`).
  - SAM ViT-B (12 blocks: 8 window-14 + 4 global 128×128, exact GELU, neck + 4× conv downsampler → `[1, 1024, 32, 32]`) → CLIP-L-14-224 (`quick_gelu`, bypassing `patch_embedding`) → concat `[CLIP[:, 1:], SAM_flat]` (`2048`) → linear projector (`2048 → 1280`) → GPU-native `DeepEncoderVisionAdapter` adding row-wise `image_newline` + trailing `view_seperator` → `1,057` vision tokens (`1,060` prompt tokens total with BOS + `" SVG:"`).
  - See Section 3 below for exact LiteRT GPU lowering, K-tiled global attention, FP16 constant compression, and DFS scheduling.
- **Text Decoder (12 layers, `hidden_size = 1280`, `vocab_size = 129,280`, zero biases; 8K / 16K / 32K context):**
  - **Attention (`use_mla = False`):** Standard Llama MHA (`10` Q heads, `10` KV heads, `head_dim = 128`, `rms_norm_eps = 1e-6`), **Llama half-split (NeoX) RoPE** (`rope_theta = 10000.0`, `rope_scaling = None`).
  - **Layer 0 (`first_k_dense_replace = 1`):** Dense SwiGLU MLP (`intermediate_size = 6848`, `silu`).
  - **Layers 1–11 (11 MoE layers):**
    - Router (`MoEGate`): FP32 linear `[64, 1280]` (no bias) → FP32 `softmax` → greedy `top_k = 6` (**`norm_topk_prob = False`**, `routed_scaling_factor = 1.0`).
    - Routed experts: 64 bias-free SwiGLU MLPs (`moe_intermediate_size = 896`, `silu`), weighted reduction in FP32.
    - Shared experts: 2 fused into one bias-free SwiGLU MLP (`intermediate_size = 1792`, `silu`), added unconditionally.

---

## 2. LiteRT / LiteRT-LM Sparse GPU Decoder Design (Milestones 2–3)

### 2.1 Operator Lowering & GPU Delegate Contract
| Decoder Component | PyTorch / LiteRT-Torch Op | Lowered TFLite Op | Weight / Activation Precision | Key GPU Invariants |
| :--- | :--- | :--- | :--- | :--- |
| **RoPE Lookup** | `F.embedding(input_pos, table)` (`[C, 128]` cos/sin half) | `EMBEDDING_LOOKUP` | **Inline constant FP32** (`4.19 MB` @ 8K) | **Must stay inline** (not externalized) — ML Drift GPU rejects externalized FP32 `EMBEDDING_LOOKUP` (Milestone 1 / `LiteRT#13133`). |
| **KV Cache Update** | `litert_torch.generative.export_hf.experimental.composites.cache_update` (`odml.cache_update`) or `dynamic_update_slice` | `STABLEHLO_COMPOSITE("odml.cache_update")` (decomposes to `DYNAMIC_UPDATE_SLICE` on CPU) | FP32 (`K: [1,10,C,128]`, `V: [1,10,128,C]`) | In-place GPU KV buffer update via `param_tensor` (`INT32[1,1,1,7]`, automatically supplied by stock `litert-lm`). |
| **Attention** | `litert_torch.generative.export_hf.experimental.composites.sdpa` (`odml.sdpa_transposed`, `is_causal=True`, `from_cache_update=True`) or unfused `bmm_4d` | `STABLEHLO_COMPOSITE("odml.sdpa_transposed")` (decomposes to `BATCH_MATMUL`+`SOFTMAX` on CPU) | FP32 activations | Fused GPU Flash-Attention attending only to active `[0, active_tokens)` slots (eliminates reading unused KV cache slots; **3.7× faster decode** vs unfused `bmm_4d`). |
| **Linear Projections (Attn, Layer 0, Shared, LM Head)** | `nn.Linear(..., bias=False)` | `FULLY_CONNECTED` | Dynamic **INT8 channelwise** weights, **FP32 activations**, externalized in `TFLiteWeights` | `prefer_activation_type: fp32` mandatory (FP16 activations cause token repetition loops). |
| **MoE Router** | `nn.Linear(1280, 64, bias=False)` + `softmax` + `torch.ops.tfl.topk_v2` | `FULLY_CONNECTED` + `SOFTMAX` + `TOPK_V2` | **FP32 weights & compute** (`no_quantize` regex) | `tfl.topk_v2` emits `INT32` indices directly (required by GPU delegates). |
| **MoE Routed Experts** | `litert_torch.generative.layers.moe.moe_experts(..., activation="silu")` | `CUSTOM "moe"` (10 inputs quantized) | **INT8 channelwise** or **INT4 channelwise/blockwise** `(0, 1)` weights, **inline/appended** (`externalize_moe_weights=False`), **FP32 activations** | `renormalized_top_weights=True` satisfies parser validation while preserving DeepSeek's unnormalized top-6 softmax weights (`norm_topk_prob=False`). Requires `constant_tensor_sharing=True` on `CompiledModel` (enabled automatically by `litert-lm`). |

### 2.2 Multi-Signature Stub-and-Graft Conversion Pipeline
Materializing all 11 MoE layers in FP32 inside one `.tflite` FlatBuffer would require `~9.24 GiB` (`> 2 GiB` FlatBuffer limit). To keep conversion fast, memory-safe, and reproducible on macOS ARM64 with stock `litert-torch==0.11.1` + `litert-quantizer==0.12.0` (zero TensorFlow, zero shadow-venv hacks):

1. **Stub export (`SparseUnlimitedSVGDecoder(placeholder_moe=True)`):** Replaces each layer's 3 expert weight inputs with unique 4-element FP32 marker tensors (`layer * 1000 + slot * 10`) using stock `litert_torch.generative.layers.moe.moe_experts` (whose fake kernel does not enforce weight shapes during tracing). Multi-signature export (`prefill_1060` + `decode`) produces a `~1.4 GB` FP32 stub.
2. **Non-MoE FC quantization:** `litert-quantizer==0.12.0` quantizes attention, layer-0 MLP, shared experts, and `lm_head` to dynamic INT8 channelwise while preserving `router` FCs, `RopeTable`, and `CUSTOM "moe"` placeholders in FP32.
3. **Direct checkpoint MoE grafting (`graft_moe_weights`):** Loads 64 experts one layer at a time from `baidu/Unlimited-SVG/model-00001-of-000001.safetensors`, stacks into OHWI `[out, 64, 1, in]`, quantizes per `(output_row, expert)` (`quantized_dimensions=(0, 1)`, flooring scales at `2^-14`), shares each quantized buffer across `prefill_1060` and `decode`, updates `CUSTOM "moe"` ops via `ModelModifier._update_quantized_moe_ops`, and serializes via `_PackedBufferData`.
4. **GPU-safe externalization & `.litertlm` bundling:** Externalizes only non-MoE quantized FCs (`externalize_moe_weights=False`), explicitly keeping `FLOAT32` `EMBEDDING_LOOKUP` (`RopeTable`) inline, and packs with `LitertLmFileBuilder.build(..., weights_in_model_graph=True)` alongside the standalone FP16 vision encoder, GPU-native vision adapter, INT8 embedder, `HF_Tokenizer_Zlib`, and `LlmMetadataProto` (`prefer_activation_type: fp32` on decoder, `prefer_activation_type: fp16` on vision encoder).

---

## 3. Standalone `841 MB` FP16 `2048 × 2048` DeepEncoder & GPU-Native Adapter (Milestone 4)

Implemented in `src/deepseek_ocr_litert/vision_encoder.py`, `src/deepseek_ocr_litert/vision_export.py`, and `scripts/build_unlimited_svg.py` directly from `baidu/Unlimited-SVG` safetensors (`0` third-party `.litertlm` dependencies):

| Vision Stage | PyTorch / Export Design | Lowered TFLite / GPU Properties | Size |
| :--- | :--- | :--- | ---: |
| **SAM Patch Embed + Pos Embed** | `Conv2d(3, 768, 16, 16)` + bicubic-interpolated `[1, 128, 128, 768]` abs pos embed | `FLOAT_CASTING` FP16 conv weights + FlatBuffer `FLOAT16`→`DEQUANTIZE` pos embed (`50.33 → 25.17 MB`, avoids GPU-unsupported constant-only `CAST`) | ~26.4 MB |
| **SAM 8 × Local Window-14 Blocks** | Strictly rank ≤ 4 window partition (`reshape(nw, ws, nw, ws*C).permute(0, 2, 1, 3)`), `torch.split` QKV, decomposed `[14, 14, 64]` rel-pos | `FLOAT_CASTING` FP16 FC weights, 100% GPU delegated (`51.2 ms/block` FP16) | ~114.6 MB |
| **SAM 4 × Global `128 × 128` Blocks** | Compact 1D `[255, 64]` rel-pos tables (`64×` smaller than pre-expanded `[128, 128, 64]`), query chunking (`chunk_h = 4`, 32 chunks × 512 queries), **exact K-tiled `P @ V` (`pv_tiles = 64`, `K_tile = 256`)** | Eliminates both `K=16,384` FP16 accumulation collapse (`cos 0.9813 → 0.999985`, `55×` lower error) AND ML Drift buffer fusion (`6.44 GB` Dawn WebGPU OOM) | ~90.6 MB |
| **SAM Neck + 4× Downsampler** | `Conv2d(768→256→256)` + LayerNorm2d + two stride-2 convs (`256→512→1024`) | `FLOAT_CASTING` FP16 conv weights, `permute(0,2,3,1).reshape` (avoids Metal `TRANSPOSE→RESHAPE` bug) | ~13.4 MB |
| **CLIP-L 24 Blocks (`1,025` tokens)** | Bypasses CLIP `patch_embedding`, prepends CLS + interpolated `[1, 1025, 1024]` pos embed (`4.20→2.10 MB` FP16 `DEQUANTIZE`), `quick_gelu`, fused `odml.scaled_dot_product_attention` | `FLOAT_CASTING` FP16 FC weights, strictly rank ≤ 4, `132 ms` total FP16 | ~591.0 MB |
| **Linear Projector (`2048 → 1280`)** | Concat `[CLIP[:, 1:], SAM_flat]` → `nn.Linear(2048, 1280)` | `FLOAT_CASTING` FP16 weight (`5.25 MB`), `1.00 ms` | ~5.3 MB |
| **DFS Low-Memory Op Scheduler** | `schedule_ops_dfs_low_memory()` reorders TFLite subgraph ops to minimize live intermediate tensors across chunks | Total standalone vision encoder = **`841.25 MB`** (`2.00×` smaller than FP32 `1,678.59 MB`), `3.20 s` warm GPU | **841.25 MB** |
| **GPU-Native Vision Adapter** | Pre-tiled `[1, 32, 1, 1280]` `image_newline_col` + `[1, 1, 1280]` `view_seperator_tok` (zero `BROADCAST_TO`) | 100% GPU delegated (`0.68 ms`, eliminates community adapter CPU fallback) | 0.17 MB |

---

## 4. Long-Context Scaling Design (8K / 16K / 32K, Milestone 5)

- **Parameterization (`--max-seq-len {8192,16384,32768}`):** Scales only (1) the inline FP32 NeoX `RopeTable` (`[C, 128]`: `4.19 / 8.39 / 16.78 MB`), (2) static `kv_cache_{k,v}_*` buffer shapes (`[1, 10, C, 128]` / `[1, 10, 128, C]`), and (3) `LlmMetadataProto.max_num_tokens`.
- **Constant decode speed across context lengths:** Because `odml.sdpa_transposed` reads only active `[0, active_tokens)` slots via LiteRT-LM's `param_tensor`, decode throughput remains invariant (`198–206 tok/s` short, `150.7–150.9 tok/s` at 7,350 tokens) from 8K through 32K while unified `phys_footprint` scales cleanly with FP32 KV cache allocation (`3.70 GB` @ 8K → `5.14 GB` @ 16K → `8.02 GB` @ 32K), validated cleanly through `18,863` output tokens (`19,923` total tokens) on `anime-083.jpg`.

---

## 5. Cross-Platform Packaging Presets & Physical Memory Architecture (Milestone 7)

`scripts/build_unlimited_svg.py` supports three first-class presets (`--preset {desktop,browser,mobile}`) plus independent overrides (`--moe-quant`, `--vocab-quant`, `--weights-layout`, `--max-seq-len`, `--vision-chunk-h`):

| Target Platform | Exporter Preset & `.litertlm` Layout | Active GPU Buffer Ceiling | Physically Verified Execution & Memory Profile |
| :--- | :--- | :---: | :--- |
| **macOS Apple Silicon** (`litert-lm==0.21.0`) | `--preset desktop` (externalized non-MoE FCs, inline `CUSTOM "moe"` + inline FP32 `RopeTable`, `int4_b32` or `int8_ch`, `8K/16K/32K`) | `4 GiB+` (Metal / Dawn) | **Verified on physical MacBook Pro M4 Pro (48 GB):** `198–210 tok/s` (`m4-8k`/`m5-16k`/`m5-32k`), up to **`224.1 tok/s`** (`m7-mobile-4k`, `3.24 GB` unified memory), `3.70 / 5.14 / 8.02 GB` across 8K / 16K / 32K, `0` CPU fallback. |
| **Chrome WebGPU Browser** (`@litert-lm/core@0.22.0-nightly.20261220`) | `--preset browser` (`weights_in_model_graph=True` all-inline, `--vocab-quant int4_b32`, `--vision-chunk-h 2`, `8K` or `4K`, `2.51–2.74 GB`) | **`<= 96.0 MiB`** (`< 128 MiB`) | **Verified live in Chrome WebGPU on MacBook Pro M4 Pro:** **`179.9–193.1 tok/s`** (`2.2×–2.3×` ONNX WebGPU), `9.05–10.67 GB` 7-proc Chrome `phys_footprint` (`−0.93` to `−2.55 GB` vs M6), `SSIM = 0.9919`, end-to-end Playwright demo pass ([examples/browser/](../examples/browser/)). |
| **iOS (6 GB iPhone 15)** (`CLiteRTLM.xcframework v0.21.0`) | `--preset mobile` (`4K` ctx, `int4_b32` MoE + vocab, `--vision-chunk-h 2`, `2.734 GB`, `increased-memory-limit` entitlement, `enable_metal_residency_set=false`, `autoreleasepool`) | **`<= 96.0 MiB`** (`< 128 MiB`) | **Verified live on physical iPhone 15 (A16 Bionic, 5.55 GiB RAM, iOS 27.3):** **2/2 Metal GPU PASS**, `0.72 s` warm init, **`323.6 tok/s`** prefill, **`11.63 / 4.06 tok/s`** decode, `2,327–2,328 MiB` `phys_footprint` (`1,768 MiB` free), byte-identical **`SSIM = 0.9935`**. |
| **Android (Mali OpenCL & CPU)** (`litertlm-android:0.21.0`) | `--preset mobile` (`4K` ctx, `int4_b32` MoE + vocab, `--vision-chunk-h 2`, `2.734 GB`, `<uses-native-library android:name="libOpenCL.so" android:required="false"/>`, app-private `filesDir` staging) | **`<= 96.0 MiB`** (`< 128 MiB`) | **Verified live on physical iQOO Z10R (Dimensity 7400 / Mali-G615 MC2, 8 GB, Android 16):** Mali-G615 GPU **0 CPU fallback** (`711/711` + `684/684` + `6555/6555` → `LITERT_CL`), `6.84 s` warm init, `79.7 s` warm vision, **`243.6 tok/s`** prefill, **`12.58 tok/s`** decode, `4.47 GiB` GPU + `2.24 GiB` host (`SSIM = 0.9845`); CPU 4t **`13.69 tok/s`** (`SSIM = 0.9921`).<br>**Verified live on physical OnePlus Pad Lite (Helio G100 / Mali-G57 MC2, 8 GB, Android 16):** Mali-G57 GPU **0 CPU fallback**, `76.4 tok/s` prefill, **`8.33 tok/s`** decode, `4.39 GiB` GPU (`SSIM = 0.9912`); CPU 6t **`8.34 tok/s`** (`SSIM = 0.9921`). MediaTek NPU audited & rejected on both devices (silent CPU fallback). |

