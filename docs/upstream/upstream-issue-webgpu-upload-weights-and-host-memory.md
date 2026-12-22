# [WebGPU/WASM] Inline quantized shared weights fail UploadWeightsOnWeb with missing WeightInfo when model also has external weights

> **Filed Upstream:** [`google-ai-edge/LiteRT#13458`](https://github.com/google-ai-edge/LiteRT/issues/13458) (filed 2026-12-22)

## Summary

On WebGPU/WASM (`@litert-lm/core@0.22.0-nightly.20261220` and `@litert-lm/core@0.22.0-nightly.20261221` in Chrome), whenever a `.litertlm` model contains **both** at least one externalized weight (`TFLiteWeights`) **and** at least one **inline quantized** shared weight (for example, an `INT8` `FULLY_CONNECTED` tensor below `num_elements_threshold`, or an inline `INT8`/`INT4` `CUSTOM "moe"` expert tensor), `Engine.create({ backend: Backend.GPU })` fails during delegate compilation with:

```text
ERROR: [external_weight_loader_litert.cc:1152] WeightLoader::UploadWeightsOnWeb failed: Could not find WeightInfo for buffer ID.
E... delegate_webgpu.cc:505] Failed to create litert::ml_drift::DelegateKernelLiteRt: INTERNAL: Failed to upload external weights on web: kLiteRtStatusErrorRuntimeFailure
=== Source Location Trace: ===
third_party/odml/litert/ml_drift/delegate/gpu_backend_webgpu.cc:622
third_party/odml/litert/ml_drift/delegate/delegate_kernel.cc:969
third_party/odml/litert/ml_drift/delegate/delegate_kernel.cc:519
third_party/odml/litert/ml_drift/delegate/delegate_kernel_litert.cc:145
ERROR: [litert_compiled_model.cc:82] Failed to create compiled model: Failed to modify graph with delegate
└ Could not find WeightInfo for buffer ID.
```

This is **not** specific to MoE: a **`106 KB` dense-only INT8 model** with two inline `FULLY_CONNECTED` weights and one external `FULLY_CONNECTED` weight reproduces the failure, while the exact same model with all three `FULLY_CONNECTED` weights externalized (`114 KB`) **passes** on WebGPU.

In real-world MoE deployments, this blocks standard `.litertlm` packages built with `litert-lm-builder`'s default GPU layout (`weights_in_model_graph=False, moe_weights_in_model_graph=True`), because `moe v1` requires inline quantized expert weights (`moe_weights_in_model_graph=False` is not a workaround — it fails with `moe v1 expects constant quantized weights`).

## Environment

- **Browser runtime:** `@litert-lm/core@0.22.0-nightly.20261220` and `@litert-lm/core@0.22.0-nightly.20261221` (both reproduce identically)
- **Packager / export stack:** `litert-lm-builder==0.21.0`, `litert-torch==0.11.1`, `litert-quantizer==0.12.0`, `torch==2.14.1`
- **Browser / OS / GPU:** Google Chrome `159.0.8154.113` (`--use-gl=angle --use-angle=metal --enable-unsafe-webgpu`), macOS 27.3 `arm64`, Apple M4 Pro (48 GB unified memory, `apple metal-3`, `shader-f16 = true`, subgroups enabled)

## Controlled Experimental Matrix (Chrome 159 WebGPU)

All models below use the same runtime and fail identically even when loaded first in a fresh page:

| Test Model | Quantized Weight Placement | Package Size | `20261220` | `20261221` |
| :--- | :--- | ---: | :---: | :---: |
| **Dense-only (`dense_all_external.litertlm`)** | `num_elements_threshold=256`: all 3 INT8 FC external + INT8 embedder external | `114,688 B` (`112 KiB`) | **PASS** | **PASS** |
| **Dense-only (`dense_mixed_inline_and_ext.litertlm`)** | `num_elements_threshold=4096`: two 4,096-elem INT8 FC inline + one 8,192-elem INT8 FC external + INT8 embedder external | `106,496 B` (`104 KiB`) | **FAIL** | **FAIL** |
| Minimal MoE+FC (`weights_in_model_graph=True`) | All weights inline (zero `TFLiteWeights`) | `305.6 KB` | **PASS** | **PASS** |
| Minimal MoE+FC (mixed, inline **FP32** MoE) | External INT8 FC + inline FP32 MoE | — | **PASS** | **PASS** |
| Minimal MoE+FC (mixed, inline **INT8** MoE) | External INT8 FC + inline INT8 MoE | `320.5 KB` | **FAIL** | **FAIL** |
| Minimal MoE+FC (mixed, inline **INT4** MoE) | External INT8 FC + inline INT4 MoE | — | **FAIL** | **FAIL** |
| Full multimodal 64-expert MoE (`weights_in_model_graph=False, moe_weights_in_model_graph=True`) | External FCs (`349.7 MB`) + inline INT4-b128 MoE (`1.296 GB`) | `2.657 GB` | **FAIL** | — |

External `FULLY_CONNECTED` weights already load and stream cleanly on WebGPU when no inline quantized shared weights coexist with them.

## Minimal Self-Contained Reproducer (`106 KB` vs `114 KB`, Dense-Only)

### Step 1: Generate `dense_all_external.litertlm` (`114,688 B`) and `dense_mixed_inline_and_ext.litertlm` (`106,496 B`)

```bash
pip install litert-torch==0.11.1 litert-quantizer==0.12.0 litert-lm-builder==0.21.0
```

```python
import json
from pathlib import Path

import litert_torch
import torch
import torch.nn as nn
from litert_lm_builder import externalize_tflite_flatbuffer as ext_mod
from litert_lm_builder import litertlm_builder
from litert_lm_builder.runtime.proto import llm_metadata_pb2
from litert_quantizer import quantizer as qlib
from litert_quantizer import qtyping, recipe as recipe_lib, recipe_manager

OUT_DIR = Path("repro_webgpu_dense")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Minimal 64-token WordLevel tokenizer (no duplicate IDs) + LlmMetadata
vocab = {"<bos>": 0, "<eos>": 1, **{f"<tok_{i}>": i for i in range(2, 64)}}
tok_path = OUT_DIR / "tokenizer.json"
tok_path.write_text(json.dumps({
    "version": "1.0", "truncation": None, "padding": None,
    "added_tokens": [
        {"id": 0, "content": "<bos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 1, "content": "<eos>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
    ],
    "normalizer": None, "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": None, "decoder": None,
    "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<tok_2>"},
}))
meta = llm_metadata_pb2.LlmMetadata(max_num_tokens=16)
meta.start_token.token_ids.ids.append(0)
meta.stop_tokens.add().token_ids.ids.append(1)
meta_path = OUT_DIR / "llm_metadata.pb"
meta_path.write_bytes(meta.SerializeToString())


# 2. Pure dense 3-linear decoder (two 4,096-elem weights, one 8,192-elem weight)
class TinyDenseDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(128, 32, bias=False)      # 4,096 elements
        self.reproj = nn.Linear(32, 128, bias=False)    # 4,096 elements
        self.lm_head = nn.Linear(128, 64, bias=False)   # 8,192 elements

    def forward(self, embeddings, input_pos, mask, kv_cache_k_0, kv_cache_v_0):
        h = self.reproj(torch.relu(self.proj(embeddings)))
        y = h + (input_pos.to(embeddings.dtype).reshape(1, -1, 1) * 0.0) + (mask.sum() * 0.0)
        return {"logits": self.lm_head(y), "kv_cache_k_0": kv_cache_k_0, "kv_cache_v_0": kv_cache_v_0}


class PrefillWrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, embeddings, input_pos, mask, kv_cache_k_0, kv_cache_v_0):
        out = self.m(embeddings, input_pos, mask, kv_cache_k_0, kv_cache_v_0)
        return {"kv_cache_k_0": out["kv_cache_k_0"], "kv_cache_v_0": out["kv_cache_v_0"]}


class TinyEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(64, 128)  # 8,192 elements

    def forward(self, tokens):
        return self.emb(torch.clamp(tokens, min=0))


torch.manual_seed(0)
dec, emb = TinyDenseDecoder().eval(), TinyEmbedder().eval()
pf_kw = dict(
    embeddings=torch.randn(1, 4, 128),
    input_pos=torch.arange(4, dtype=torch.int32),
    mask=torch.zeros(1, 1, 4, 16),
    kv_cache_k_0=torch.zeros(1, 1, 16, 128),
    kv_cache_v_0=torch.zeros(1, 1, 16, 128),
)
dc_kw = dict(
    embeddings=torch.randn(1, 1, 128),
    input_pos=torch.zeros(1, dtype=torch.int32),
    mask=torch.zeros(1, 1, 1, 16),
    kv_cache_k_0=torch.zeros(1, 1, 16, 128),
    kv_cache_v_0=torch.zeros(1, 1, 16, 128),
)

dec_fp32, dec_q = OUT_DIR / "dec_fp32.tflite", OUT_DIR / "dec_int8.tflite"
(
    litert_torch.signature("prefill_4", PrefillWrap(dec).eval(), sample_kwargs=pf_kw)
    .signature("decode", dec, sample_kwargs=dc_kw)
    .convert()
    .export(str(dec_fp32))
)
rm = recipe_manager.RecipeManager()
rm.add_dynamic_config(
    regex=".*",
    operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
    num_bits=8,
    granularity=qtyping.QuantGranularity.CHANNELWISE,
)
qt = qlib.Quantizer(str(dec_fp32))
qt.load_quantization_recipe(rm.get_quantization_recipe())
qt.quantize().export_model(str(dec_q), overwrite=True)

emb_fp32, emb_q = OUT_DIR / "emb_fp32.tflite", OUT_DIR / "emb_int8.tflite"
litert_torch.convert(emb, (torch.zeros(1, 1, dtype=torch.int32),)).export(str(emb_fp32))
rm_e = recipe_manager.RecipeManager()
rm_e.add_dynamic_config(
    regex=".*",
    operation_name=recipe_lib.TFLOperationName.EMBEDDING_LOOKUP,
    num_bits=8,
    granularity=qtyping.QuantGranularity.CHANNELWISE,
)
qt_e = qlib.Quantizer(str(emb_fp32))
qt_e.load_quantization_recipe(rm_e.get_quantization_recipe())
qt_e.quantize().export_model(str(emb_q), overwrite=True)

# 3. Toggle ONLY num_elements_threshold: 256 (all external) vs 4096 (two 4,096-elem FC inline + one 8,192-elem FC external)
orig_ext = ext_mod.externalize
for name, thresh in [
    ("dense_all_external.litertlm", 256),
    ("dense_mixed_inline_and_ext.litertlm", 4096),
]:
    def _patched_ext(*args, _t=thresh, **kwargs):
        kwargs["num_elements_threshold"] = _t
        return orig_ext(*args, **kwargs)

    ext_mod.externalize = _patched_ext
    b = litertlm_builder.LitertLmFileBuilder()
    b.add_llm_metadata(str(meta_path))
    b.add_hf_tokenizer(str(tok_path))
    b.add_tflite_model(str(dec_q), model_type="tf_lite_prefill_decode", prefer_activation_type="fp32")
    b.add_tflite_model(str(emb_q), model_type="tf_lite_embedder", prefer_activation_type="fp32")
    out = OUT_DIR / name
    with out.open("wb") as f:
        b.build(f, weights_in_model_graph=False)
    print(f"Wrote {out} ({out.stat().st_size:,} bytes, threshold={thresh})")
ext_mod.externalize = orig_ext
```

### Step 2: Run in Chrome WebGPU

In the same directory containing `repro_webgpu_dense/`, install `@litert-lm/core` and serve `index.html` over HTTP (WebGPU + ES modules require HTTP/localhost rather than `file://`):

```bash
npm init -y
npm install @litert-lm/core@0.22.0-nightly.20261221
python3 -m http.server 8000
# Open http://127.0.0.1:8000/index.html in Chrome with WebGPU enabled and inspect DevTools Console
```

```html
<!doctype html>
<meta charset="utf-8" />
<script type="importmap">
{
  "imports": {
    "@litert-lm/core": "./node_modules/@litert-lm/core/dist/index.js",
    "@litertjs/utils": "./node_modules/@litertjs/utils/dist/index.js"
  }
}
</script>
<script type="module">
import { Backend, Engine, loadLiteRtLm } from '@litert-lm/core';

await loadLiteRtLm('./node_modules/@litert-lm/core/wasm/');
for (const modelUrl of [
  './repro_webgpu_dense/dense_all_external.litertlm',
  './repro_webgpu_dense/dense_mixed_inline_and_ext.litertlm',
]) {
  try {
    const engine = await Engine.create({
      model: modelUrl,
      backend: Backend.GPU,
      maxNumTokens: 16,
      modelCache: false,
    });
    console.log(modelUrl, '-> PASS');
    await engine.close();
  } catch (err) {
    console.error(modelUrl, '-> FAIL:', err.message);
  }
}
</script>
```

### Verified Output (Chrome `159.0.8154.113`, Apple M4 Pro)

```text
WARNING: [shared_memory_manager_webgpu_litert.cc:149] maybe_bind_data: External weight not found for external_buffer_id=2147483648 (continuing as weights may be streamed)
WARNING: [shared_memory_manager_webgpu_litert.cc:149] maybe_bind_data: External weight not found for external_buffer_id=2147483649 (continuing as weights may be streamed)
WARNING: [shared_memory_manager_webgpu_litert.cc:149] maybe_bind_data: External weight not found for external_buffer_id=2147483650 (continuing as weights may be streamed)
./repro_webgpu_dense/dense_all_external.litertlm -> PASS

WARNING: [shared_memory_manager_webgpu_litert.cc:149] maybe_bind_data: External weight not found for external_buffer_id=2147483648 (continuing as weights may be streamed)
ERROR: [external_weight_loader_litert.cc:1152] WeightLoader::UploadWeightsOnWeb failed: Could not find WeightInfo for buffer ID.
E... delegate_webgpu.cc:505] Failed to create litert::ml_drift::DelegateKernelLiteRt: INTERNAL: Failed to upload external weights on web: kLiteRtStatusErrorRuntimeFailure
=== Source Location Trace: ===
third_party/odml/litert/ml_drift/delegate/gpu_backend_webgpu.cc:622
third_party/odml/litert/ml_drift/delegate/delegate_kernel.cc:969
third_party/odml/litert/ml_drift/delegate/delegate_kernel.cc:519
third_party/odml/litert/ml_drift/delegate/delegate_kernel_litert.cc:145
ERROR: [litert_compiled_model.cc:82] Failed to create compiled model: Failed to modify graph with delegate
└ Could not find WeightInfo for buffer ID.
./repro_webgpu_dense/dense_mixed_inline_and_ext.litertlm -> FAIL: ERROR: [third_party/odml/litert_lm/runtime/core/engine_advanced_impl.cc:176]
└ Failed to compile model
└ Failed to modify graph with delegate
└ Could not find WeightInfo for buffer ID.
```

*(Note: The `maybe_bind_data: External weight not found for external_buffer_id=2147483648... (continuing as weights may be streamed)` warnings also appear in the **passing** `dense_all_external.litertlm` run; they are expected during streaming, and IDs `>= 2^31` are valid canonical IDs assigned by the externalizer.)*

## Root Cause (Source Analysis at `f9c19c65`)

1. **`delegate_kernel.cc` enables GPU weight conversion whenever any external weight exists:** At [`ml_drift_delegate/delegate/delegate_kernel.cc#L614-L630`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/delegate/delegate_kernel.cc#L614-L630), `#ifdef __EMSCRIPTEN__` disables `convert_weights_on_gpu` only when `delegate_data_->weight_loader == nullptr` (which is why all-inline models pass — added in PR `#10761`). When a model has *any* externalized weight, `weight_loader != nullptr` and `shared_mem_manager->SetWeightsManager(weights_manager)` is set.
2. **`SharedMemoryManager` registers inline quantized weights with `kInvalidExternalBufferId`:** In [`ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.cc#L668-L682`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.cc#L668-L682) (INT8; same pattern at [`#L734-L756`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.cc#L734-L756) for INT4 and [`#L808-L822`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.cc#L808-L822) for INT2), whenever `weights_manager_` is non-null it calls `MaybeGetExternalBufferId(shared_tensor_id)`, stores the result into `weight_id_to_external_buffer_id_[shared_tensor_id]`, and calls `weights_manager_->RegisterWeightsConversion(...)` **without checking `IsValidExternalBufferId(external_buffer_id)`**. For inline tensors, [`MaybeGetExternalBufferId` (`#L2420-L2434`)](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.cc#L2420-L2434) returns `kInvalidExternalBufferId`.
3. **`GpuInferenceContextWebGpu::UploadWeightsOnWeb` forwards every conversion entry to the external loader:** [`ml_drift_delegate/delegate/gpu_backend_webgpu.cc#L589-L628`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/delegate/gpu_backend_webgpu.cc#L589-L628) builds `tfl_id_to_wgpu_buffer` from `weight_id_to_external_buffer_id` and calls `weight_loader->UploadWeightsOnWeb(...)`.
4. **`ExternalWeightLoader::UploadWeightsOnWebImpl` fails lookup on the invalid sentinel ID:** [`weight_loader/external_weight_loader_litert.cc#L1330-L1341`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/weight_loader/external_weight_loader_litert.cc#L1330-L1341) (line `1152` in the packaged WASM) looks up `GetCanonicalExternalBufferId(id)` in `entries_` and returns `"Could not find WeightInfo for buffer ID."`.

*(Related but distinct issue: `#13030` part 2 involves LiteRT.js Conv2D out-of-bounds failures rather than mixed inline/external quantized shared weights.)*

## Expected Behavior & Suggested Fix

1. Separate inline quantized shared weight uploads from external streamed weight uploads on `__EMSCRIPTEN__`: when `!IsValidExternalBufferId(external_buffer_id)`, either fall through to the existing CPU prepacking path (matching `!weights_manager_`) or upload the inline tensor's raw bytes directly to its `wgpu::Buffer` rather than forwarding `kInvalidExternalBufferId` to `ExternalWeightLoader::UploadWeightsOnWeb`.
2. Include the offending buffer ID in [`external_weight_loader_litert.cc#L1340`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/weight_loader/external_weight_loader_litert.cc#L1340)'s error message for diagnostics.

## Workaround

Pack models with `weights_in_model_graph=True` (all-inline, zero `TFLiteWeights` sections), which keeps `weight_loader == nullptr` and disables GPU weight conversion on WebGPU — at the cost of disabling streamed external weight loading. For MoE models, `moe_weights_in_model_graph=False` is not a workaround because `moe v1` requires inline constant quantized weights.
