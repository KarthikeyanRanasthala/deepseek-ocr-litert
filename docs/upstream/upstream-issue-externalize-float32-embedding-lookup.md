# Upstream Issue Draft: `externalize_tflite_flatbuffer.py` Externalizes `FLOAT32` `EMBEDDING_LOOKUP` Weights Rejected by ML Drift GPU Delegate

> **Status:** Draft prepared locally — NOT submitted externally (awaiting approval).  
> **Upstream Audit Date:** `2026-12-22` — Verified still unfixed on live `google-ai-edge/LiteRT` `main` (`litert/tools/externalize_tflite_flatbuffer.py`) and `google-ai-edge/LiteRT-LM` `main` (`python/litert_lm_builder/externalize_tflite_flatbuffer.py`). Verified `externalize_tflite_flatbuffer.patch` applies cleanly (`patch --dry-run` exit code `0`, hunk lines `257`/`279`).  
> **Target Repositories:**
> - Primary: `google-ai-edge/LiteRT` (`litert/tools/externalize_tflite_flatbuffer.py`, plus complementary support guard in `ml_drift_delegate/tflite/support/support_embedding_lookup.cc`)
> - Mirror copy: `google-ai-edge/LiteRT-LM` (`python/litert_lm_builder/externalize_tflite_flatbuffer.py`)
> - Secondary awareness note: `john-rocky/hf-to-litertlm` / `mlboydaisuke/Unlimited-SVG-LiteRT`
> - Related open issue: `google-ai-edge/LiteRT#13133`

---

## Summary

`litert/tools/externalize_tflite_flatbuffer.py` (and its bundled copy in `litert-lm-builder`) unconditionally externalizes `inputs[1]` of every `EMBEDDING_LOOKUP` op whose element count exceeds `num_elements_threshold` (`256`), **regardless of tensor dtype**.

However, ML Drift's GPU delegates (both the legacy `GraphFloat32` parser used by `litert-lm-api==0.21.0` WebGPU-over-Metal and the new IR converter in `ml_drift_delegate/tflite/convert/convert_embedding_lookup.cc:198-219`) **only support quantized (`INT2`, `INT4`, `INT8`) external/shared `EMBEDDING_LOOKUP` weights** and reject or abort on externalized `FLOAT32` weights:

1. **Legacy `GraphFloat32` delegate (reproduced on `litert-lm==0.21.0`, macOS Apple M4 Pro Dawn WebGPU-over-Metal):**
   ```text
   ERROR: Following operations are not supported by GPU delegate:
   EMBEDDING_LOOKUP: EMBEDDING_LOOKUP: Float32 weights must be a constant tensor.
   902 operations will run on the GPU, and the remaining 35 operations will run on the CPU.
   ERROR: Hint fully delegated to single delegate is set, but the graph is not fully delegated.
   ERROR: [litert_compiled_model.cc:82] Failed to create compiled model: Failed to modify graph with delegate
   ```
2. **ML Drift IR converter (`ml_drift_delegate/tflite/convert/convert_embedding_lookup.cc:217-219`, also observed in `LiteRT#13133`):**
   - `IsEmbeddingLookupSupported` (`ml_drift_delegate/tflite/support/support_embedding_lookup.cc:145-150`) returns `true` for `kTfLiteFloat32` without checking whether the weights are external/shared.
   - `ConvertEmbeddingLookup` then enters the `buffer_source.is_shared` branch and calls:
     ```cpp
     ABSL_LOG(FATAL) << "EMBEDDING_LOOKUP: Unsupported external weights type: "
                     << weights_tensor->type;
     ```

---

## Real-World Impact (Affected Models)

Any `.litertlm` model packed with default externalization (`weights_in_model_graph=False`, default since `litert-lm-builder 0.19.2`) that contains a `FLOAT32` `EMBEDDING_LOOKUP` table with `> 256` elements fails GPU initialization on stock `litert-lm`, including:

- **Models using `EMBEDDING_LOOKUP` for FP32 RoPE tables** (e.g., `mlboydaisuke/Unlimited-SVG-LiteRT`, revision `b35a1dfe`, which stores `model.Decoder/model.RopeTable_rope` as `FLOAT32[8192, 256]`, `8.39 MB`).
  - Moving **only** that single `FLOAT32[8192, 256]` RoPE table back inline inside `tf_lite_prefill_decode` (zero weight edits, zero graph edits) immediately enabled 100% single-delegate GPU execution (`0` CPU-fallback ops) on stock `litert-lm==0.21.0` on Apple M4 Pro (`28.1 → 42.2 tok/s` decode, `374 → 722 tok/s` prefill, `10.86 → 2.27 GB` warm host RSS, 3/3 valid XML SVGs).
- **Models with unquantized FP32 token or positional embedding tables** (reproduced independently in `LiteRT#13133` with `constant_tensor_sharing=True`).
- *(Note: `litert-community/Unlimited-OCR` and `Unlimited-OCR-2` avoided this bug only because `john-rocky/hf-to-litertlm` implemented `RopeTable` as a one-hot `FULLY_CONNECTED` rather than `EMBEDDING_LOOKUP`, and quantized `tf_lite_embedder` to `INT8`.)*

---

## Root Cause Attribution

| Component | Responsibility | Fix |
| :--- | :--- | :--- |
| **`google-ai-edge/LiteRT`** (`litert/tools/externalize_tflite_flatbuffer.py`) & **`google-ai-edge/LiteRT-LM`** (`python/litert_lm_builder/externalize_tflite_flatbuffer.py`) | **Primary packaging root cause.** `_shareable_weight_tensor_indices()` already keeps GPU-incompatible weights inline via `inline_weight_tensors` (`DEPTHWISE_CONV_2D` with `depthMultiplier != 1`, `CUSTOM "moe"` CPU-copied inputs), but does not filter non-quantized `EMBEDDING_LOOKUP` weights. | Keep `EMBEDDING_LOOKUP` weights inline unless `tensor.type` is in `{INT2, INT4, INT8}` (see `externalize_tflite_flatbuffer.patch`). |
| **`google-ai-edge/LiteRT`** (`ml_drift_delegate/tflite/support/support_embedding_lookup.cc`) | **Secondary runtime safety gap.** Accepts external/shared `kTfLiteFloat32` `EMBEDDING_LOOKUP` weights in `IsEmbeddingLookupSupported()`, causing `ABSL_LOG(FATAL)` in `ConvertEmbeddingLookup()`. | Either implement external/shared `kTfLiteFloat32` upload in `ConvertEmbeddingLookup()` OR reject external `kTfLiteFloat32` cleanly in `IsEmbeddingLookupSupported()` instead of crashing with `LOG(FATAL)`. |
| **`john-rocky/hf-to-litertlm`** / **`mlboydaisuke/Unlimited-SVG-LiteRT`** | **Downstream consumer hit by the packager bug.** Not a bug in `hf-to-litertlm`'s published `Unlimited-OCR` recipes (which used one-hot `FC`), but affected `mlboydaisuke/Unlimited-SVG-LiteRT` when packed with `litert-lm-builder`. | Downstream recipes can either apply the upstream `externalize_tflite_flatbuffer.py` patch, keep `RopeTable` inline post-externalization (`scripts/repair_rope_gpu.py`), or upgrade once upstream ships the fix. |

---

## Minimal Proposed Patch

See [externalize_tflite_flatbuffer.patch](externalize_tflite_flatbuffer.patch).

In `_shareable_weight_tensor_indices()` (`litert/tools/externalize_tflite_flatbuffer.py`), check `EMBEDDING_LOOKUP`'s weight tensor dtype using the exact same `inline_weight_tensors` pattern already used for `DEPTHWISE_CONV_2D`:

- Externalize `EMBEDDING_LOOKUP` `inputs[1]` only when `tensor.type` is quantized (`INT2`, `INT4`, `INT8`).
- Add non-quantized (`FLOAT32`, `FLOAT16`, etc.) `EMBEDDING_LOOKUP` weight tensors to `inline_weight_tensors` so they remain constant tensors inside the `.tflite` FlatBuffer and never fail ML Drift GPU delegation.

### Verification Plan for Upstream PR
1. Add unit test in `litert/tools/externalize_tflite_flatbuffer_test.py` verifying that a model with both `FLOAT32` and `INT8` `EMBEDDING_LOOKUP` ops (>256 elements each) externalizes **only** the `INT8` table while keeping the `FLOAT32` table inline.
2. Verify `litert-lm` GPU compilation succeeds with single-delegate mode on a model containing an unquantized `FLOAT32` `EMBEDDING_LOOKUP` RoPE table.
