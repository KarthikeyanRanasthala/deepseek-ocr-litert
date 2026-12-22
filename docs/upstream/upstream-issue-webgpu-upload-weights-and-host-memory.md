# Upstream Bug Draft: `WeightLoader::UploadWeightsOnWeb` Fails with `Could not find WeightInfo for buffer ID` on Mixed Inline + Externalized (`TFLiteWeights`) `.litertlm` Models

> **Status:** Local draft — NOT submitted externally (awaiting approval).  
> **Target Repositories:**
> - Primary (`ExternalWeightLoader` owner): `google-ai-edge/LiteRT` (`weight_loader/external_weight_loader_litert.cc:1330–1341` on `main`; built as `external_weight_loader_litert.cc:1152` in `@litert-lm/core@0.22.0-nightly.20261220`)
> - Cross-reference (WebGPU runtime consumer): `google-ai-edge/LiteRT-LM` (`@litert-lm/core`)
> - Related separate optimization request: [upstream-issue-webgpu-decoder-host-memory.md](upstream-issue-webgpu-decoder-host-memory.md)

---

## Summary

When a `.litertlm` package is built with `litert-lm-builder`'s default OSS GPU-compatible layout (`weights_in_model_graph=False, moe_weights_in_model_graph=True`) — which externalizes non-MoE `FULLY_CONNECTED` weights into `TFLiteWeights:tf_lite_prefill_decode` while keeping `CUSTOM "moe"` weights inline inside `TFLiteModel:tf_lite_prefill_decode` — `Engine.create({ backend: Backend.GPU })` in `@litert-lm/core@0.22.0-nightly.20261220` (Chrome WebGPU) fails during delegate compilation with:

```text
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
```

Packing the **exact same quantized `.tflite` graphs** with `weights_in_model_graph=True` (all-inline, zero `TFLiteWeights` sections) passes `Engine.create()` immediately on the same Chrome WebGPU runtime.

---

## Environment

- **Runtime:** `@litert-lm/core@0.22.0-nightly.20261220`
- **Packager:** `litert-lm-builder==0.21.0`, `litert-torch==0.11.1`, `litert-quantizer==0.12.0`
- **Browser / OS / GPU:** Google Chrome (`--use-gl=angle --use-angle=metal --enable-unsafe-webgpu`), macOS 27.3 `arm64`, Apple M4 Pro (48 GB unified memory, `apple metal-3`, `shader-f16 = true`, `Subgroups Enabled!`)

---

## Controlled A/B Evidence (Identical Graphs, Only `weights_in_model_graph` Toggled)

| Test Case | Model Layout | Size | Chrome WebGPU Result | Exact Measured Diagnostic |
| :--- | :--- | ---: | :---: | :--- |
| **Minimal 1-layer MoE+FC (`tiny_all_inline.litertlm`)** | `weights_in_model_graph=True` (all-inline) | `305.6 KB` | **PASS** | `Engine.create()` succeeds (`0` errors) |
| **Minimal 1-layer MoE+FC (`tiny_mixed.litertlm`)** | `weights_in_model_graph=False, moe_weights_in_model_graph=True` (mixed) | `320.5 KB` | **FAIL** | `external_weight_loader_litert.cc:1152: WeightLoader::UploadWeightsOnWeb failed: Could not find WeightInfo for buffer ID.` |
| **Full multimodal MoE (`unlimited-svg-m4-8k-int4_b128.litertlm`, text-only & multimodal GPU)** | Mixed (`TFLiteModel` `1.296 GB` inline MoE + `TFLiteWeights` `349.7 MB` externalized FCs) | `2.657 GB` (`2.474 GiB`) | **FAIL** | `external_weight_loader_litert.cc:1152: WeightLoader::UploadWeightsOnWeb failed: Could not find WeightInfo for buffer ID.` (`engine_advanced_impl.cc:176`) |

---

## Minimal Self-Contained Reproducer (`< 350 KB`, Zero External Checkpoints)

### Step 1: Generate both `tiny_all_inline.litertlm` (`306 KB`) and `tiny_mixed.litertlm` (`321 KB`)

```bash
pip install litert-torch==0.11.1 litert-quantizer==0.12.0 litert-lm-builder==0.21.0
```

```python
import json
from pathlib import Path

import litert_torch
import torch
import torch.nn as nn
from litert_lm_builder import litertlm_builder
from litert_lm_builder.runtime.proto import llm_metadata_pb2
from litert_quantizer import quantizer as qlib
from litert_quantizer import qtyping, recipe as recipe_lib, recipe_manager
from litert_torch.generative.layers import moe as litert_moe

OUT_DIR = Path("repro_webgpu_mixed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Minimal 64-token WordLevel HF tokenizer + LlmMetadata proto
vocab = {f"<tok_{i}>": i for i in range(64)}
vocab["<bos>"], vocab["<eos>"] = 0, 1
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

# 2. Minimal 1-layer decoder with externalizable FCs + inline CUSTOM "moe"
class TinyMixedDecoder(nn.Module):
    def __init__(self, d=128, h=64, e=8, k=2, vocab_size=64):
        super().__init__()
        self.d, self.h, self.e, self.k = d, h, e, k
        self.router = nn.Linear(d, e, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.register_buffer("w_gate", torch.randn(h, e, 1, d) * 0.05)
        self.register_buffer("w_up", torch.randn(h, e, 1, d) * 0.05)
        self.register_buffer("w_down", torch.randn(d, e, 1, h) * 0.05)
        self.register_buffer("scale", torch.ones(1, 1, 1, e))

    def forward(self, embeddings, input_pos, mask, kv_cache_k_0, kv_cache_v_0):
        b, s, d = embeddings.shape
        h = self.proj(embeddings)
        probs = torch.softmax(self.router(h.reshape(b * s, d)), dim=-1)
        tw, ti = torch.ops.tfl.topk_v2(probs, self.k)
        moe_out = litert_moe.moe_experts(
            h, tw.reshape(b, s, self.k), ti.reshape(b, s, self.k),
            self.w_gate, self.w_up, self.w_down, self.scale,
            num_experts=self.e, num_active_experts=self.k,
            model_dim=self.d, hidden_dim=self.h, weight_type="fp32", activation="silu",
        )
        y = h + moe_out + (input_pos.to(embeddings.dtype).reshape(1, -1, 1) * 0.0) + (mask.sum() * 0.0)
        return {"logits": self.lm_head(y), "kv_cache_k_0": kv_cache_k_0, "kv_cache_v_0": kv_cache_v_0}

class PrefillWrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, embeddings, input_pos, mask, kv_cache_k_0, kv_cache_v_0):
        out = self.m(embeddings, input_pos, mask, kv_cache_k_0, kv_cache_v_0)
        return {"kv_cache_k_0": out["kv_cache_k_0"], "kv_cache_v_0": out["kv_cache_v_0"]}

class TinyEmbedder(nn.Module):
    def __init__(self, vocab_size=64, d=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
    def forward(self, tokens):
        return self.emb(torch.clamp(tokens, min=0))

torch.manual_seed(0)
dec, emb = TinyMixedDecoder().eval(), TinyEmbedder().eval()
pf_kw = dict(embeddings=torch.randn(1, 4, 128), input_pos=torch.arange(4, dtype=torch.int32), mask=torch.zeros(1, 1, 4, 16), kv_cache_k_0=torch.zeros(1, 1, 16, 128), kv_cache_v_0=torch.zeros(1, 1, 16, 128))
dc_kw = dict(embeddings=torch.randn(1, 1, 128), input_pos=torch.zeros(1, dtype=torch.int32), mask=torch.zeros(1, 1, 1, 16), kv_cache_k_0=torch.zeros(1, 1, 16, 128), kv_cache_v_0=torch.zeros(1, 1, 16, 128))

dec_fp32, dec_q = OUT_DIR / "dec_fp32.tflite", OUT_DIR / "dec_int8.tflite"
litert_torch.signature("prefill_4", PrefillWrap(dec).eval(), sample_kwargs=pf_kw).signature("decode", dec, sample_kwargs=dc_kw).convert().export(str(dec_fp32))

rm = recipe_manager.RecipeManager()
rm.add_dynamic_config(regex=".*", operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED, num_bits=8, granularity=qtyping.QuantGranularity.CHANNELWISE)
rm.add_quantization_config(regex=".*", operation_name=recipe_lib.TFLOperationName.CUSTOM_OP, op_config=qtyping.OpQuantizationConfig(weight_tensor_config=qtyping.TensorQuantizationConfig(num_bits=8, symmetric=True, granularity=qtyping.QuantGranularity.CHANNELWISE, quantized_dimensions=(0, 1)), compute_precision=qtyping.ComputePrecision.INTEGER, explicit_dequantize=False))
qt = qlib.Quantizer(str(dec_fp32))
qt.load_quantization_recipe(rm.get_quantization_recipe())
qt.quantize().export_model(str(dec_q), overwrite=True)

emb_fp32, emb_q = OUT_DIR / "emb_fp32.tflite", OUT_DIR / "emb_int8.tflite"
litert_torch.convert(emb, (torch.zeros(1, 1, dtype=torch.int32),)).export(str(emb_fp32))
rm_e = recipe_manager.RecipeManager()
rm_e.add_dynamic_config(regex=".*", operation_name=recipe_lib.TFLOperationName.EMBEDDING_LOOKUP, num_bits=8, granularity=qtyping.QuantGranularity.CHANNELWISE)
qt_e = qlib.Quantizer(str(emb_fp32))
qt_e.load_quantization_recipe(rm_e.get_quantization_recipe())
qt_e.quantize().export_model(str(emb_q), overwrite=True)

# 3. Strictly controlled A/B build: ONLY toggle `weights_in_model_graph`
for name, weights_inline in [("tiny_all_inline.litertlm", True), ("tiny_mixed.litertlm", False)]:
    b = litertlm_builder.LitertLmFileBuilder()
    b.add_llm_metadata(str(meta_path))
    b.add_hf_tokenizer(str(tok_path))
    b.add_tflite_model(str(dec_q), model_type="tf_lite_prefill_decode", prefer_activation_type="fp32")
    b.add_tflite_model(str(emb_q), model_type="tf_lite_embedder", prefer_activation_type="fp32")
    out = OUT_DIR / name
    with out.open("wb") as f:
        b.build(f, weights_in_model_graph=weights_inline, moe_weights_in_model_graph=True)
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")
```

### Step 2: Load in Chrome WebGPU with `@litert-lm/core@0.22.0-nightly.20261220`

```js
import { Backend, Engine, loadLiteRtLm } from '@litert-lm/core';

await loadLiteRtLm('/node_modules/@litert-lm/core/wasm/');
for (const modelUrl of ['/repro_webgpu_mixed/tiny_all_inline.litertlm', '/repro_webgpu_mixed/tiny_mixed.litertlm']) {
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
```

### Verified Output (Apple M4 Pro Chrome WebGPU)

```text
/repro_webgpu_mixed/tiny_all_inline.litertlm -> PASS
WARNING: [shared_memory_manager_webgpu_litert.cc:149] maybe_bind_data: External weight not found for external_buffer_id=2147483650 (continuing as weights may be streamed)
WARNING: [shared_memory_manager_webgpu_litert.cc:149] maybe_bind_data: External weight not found for external_buffer_id=2147483648 (continuing as weights may be streamed)
WARNING: [shared_memory_manager_webgpu_litert.cc:149] maybe_bind_data: External weight not found for external_buffer_id=2147483649 (continuing as weights may be streamed)
ERROR: [external_weight_loader_litert.cc:1152] WeightLoader::UploadWeightsOnWeb failed: Could not find WeightInfo for buffer ID.
/repro_webgpu_mixed/tiny_mixed.litertlm -> FAIL: ERROR: [third_party/odml/litert_lm/runtime/core/engine_advanced_impl.cc:176]
└ Failed to compile model
└ Failed to modify graph with delegate
└ Could not find WeightInfo for buffer ID.
```

---

## Expected Behavior & Suggested Direction

- `ExternalWeightLoader` (`google-ai-edge/LiteRT` `weight_loader/external_weight_loader_litert.cc:1330–1341`) and `@litert-lm/core`'s WebGPU weight-registration path should register every `external_buffer_id` referenced by `TFLiteModel` subgraphs against the model's `TFLiteWeights` section (and safely ignore inline constant tensors that remain inside the `TFLiteModel` FlatBuffer), so standard `.litertlm` artifacts packed with `weights_in_model_graph=False, moe_weights_in_model_graph=True` load on WebGPU without requiring a separate all-inline repack.
- **Current workaround:** Pack models with `weights_in_model_graph=True` (zero `TFLiteWeights` sections).
