# Upstream Issue Draft: `externalize_tflite_flatbuffer.py` Externalizes `FLOAT32` `EMBEDDING_LOOKUP` Weights Rejected by ML Drift GPU Delegate

> **Status:** Draft prepared locally — NOT submitted externally (awaiting approval).  
> **Target Repositories:**
> - Primary: `google-ai-edge/LiteRT` (`litert/tools/externalize_tflite_flatbuffer.py`, `ml_drift_delegate/tflite/support/support_embedding_lookup.cc`, `ml_drift_delegate/tflite/convert/convert_embedding_lookup.cc`)
> - Mirror copy: `google-ai-edge/LiteRT-LM` (`python/litert_lm_builder/externalize_tflite_flatbuffer.py`)
> - Related open issue: `google-ai-edge/LiteRT#13133`

---

## Summary

`litert/tools/externalize_tflite_flatbuffer.py` (and its bundled copy in `litert-lm-builder==0.21.0`) externalizes eligible constant `EMBEDDING_LOOKUP` weight tensors (`inputs[1]` with `> num_elements_threshold` elements, excluding subgraph inputs, biases, variable tensors, already-external tensors, and empty buffers), **regardless of tensor dtype**.

However, ML Drift's GPU delegate paths only support external/shared `EMBEDDING_LOOKUP` weights for quantized (`INT2`, `INT4`, `INT8`) tables and fail or abort on externalized `FLOAT32` weights (see also `google-ai-edge/LiteRT#13133`):

1. **ML Drift legacy `GraphFloat32` GPU delegate** (reproduced on `ai-edge-litert==2.4.1` Metal and `litert-lm==0.21.0` Dawn WebGPU-over-Metal on Apple M4 Pro):
   - Inline `FLOAT32` `EMBEDDING_LOOKUP` compiles with `is_fully_accelerated() == True`.
   - Externalized `FLOAT32` `EMBEDDING_LOOKUP` is rejected with:
     ```text
     ERROR: Following operations are not supported by GPU delegate:
     EMBEDDING_LOOKUP: EMBEDDING_LOOKUP: Float32 weights must be a constant tensor.
     ```
     causing partial CPU fallback and failing single-delegate GPU compilation (`Hint fully delegated to single delegate is set, but the graph is not fully delegated` / `Some ops are not accelerated`).
2. **ML Drift IR converter** (source inspection on `google-ai-edge/LiteRT` `main`; also tracked in `LiteRT#13133`):
   - `IsEmbeddingLookupSupported` (`ml_drift_delegate/tflite/support/support_embedding_lookup.cc:91–153`) accepts `kTfLiteFloat32` without checking whether the weights are external/shared. (Note: `support_embedding_lookup.cc:91–153` does **not** accept `kTfLiteFloat16` weights at all, inline or external, so this issue applies specifically to `FLOAT32`.)
   - `ConvertEmbeddingLookup` (`ml_drift_delegate/tflite/convert/convert_embedding_lookup.cc:207–235`) then enters the shared/external buffer branch and aborts with `ABSL_LOG(FATAL)` for `kTfLiteFloat32`:
     ```cpp
     ABSL_LOG(FATAL) << "EMBEDDING_LOOKUP: Unsupported external weights type: "
                     << weights_tensor->type;
     ```

---

## Real-World Impact

Any `.litertlm` decoder packaged with default externalization (`weights_in_model_graph=False`, the OSS default in `litert-lm-builder`) that contains an unquantized `FLOAT32` `EMBEDDING_LOOKUP` table with `> 256` elements — most commonly FP32 RoPE sin/cos lookup tables (e.g., `FLOAT32[8192, 256]`, `8.39 MB`) or unquantized positional/token embeddings (`LiteRT#13133`) — fails GPU single-delegate compilation on stock `litert-lm`, whereas keeping that single `FLOAT32` lookup table inline restores 100% single-delegate GPU execution (`0` CPU-fallback ops).

---

## Minimal Self-Contained Reproduction

```bash
pip install ai-edge-litert==2.4.1 litert-torch==0.11.1 litert-lm-builder==0.21.0
```

```python
import tempfile
from pathlib import Path

import litert_torch
import torch
import torch.nn as nn
import torch.nn.functional as F
from ai_edge_litert import compiled_model as cm
from litert_lm_builder import externalize_tflite_flatbuffer as ext_mod
from litert_lm_builder import tflite_schema_py_generated as schema


class TinyRopeLookup(nn.Module):
    def __init__(self, max_pos: int = 512, dim: int = 64):
        super().__init__()
        self.register_buffer("rope_table", torch.randn(max_pos, dim))

    def forward(self, pos_ids: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # 1D index lookup lowers to TFLite EMBEDDING_LOOKUP with FLOAT32[512, 64]
        return x + F.embedding(pos_ids, self.rope_table)


torch.manual_seed(0)
model = TinyRopeLookup().eval()
pos_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
x = torch.randn(4, 64)

with tempfile.TemporaryDirectory() as td:
    td_path = Path(td)
    inline_tflite = td_path / "rope_inline.tflite"
    litert_torch.convert(model, (pos_ids, x)).export(str(inline_tflite))

    ext_dir = td_path / "ext"
    ext_mod.externalize(
        input_model=inline_tflite,
        output_dir=ext_dir,
        group_name="tflite_weights",
        num_elements_threshold=256,
    )
    ext_tflite = ext_dir / "model.tflite"
    fb = schema.ModelT.InitFromPackedBuf(ext_tflite.read_bytes(), 0)
    print(f"After externalize(): externalBuffers={len(fb.externalBuffers or [])}")

    opts = cm.Options(
        hardware_accelerators=cm.HardwareAccelerator.GPU,
        gpu_options=cm.GpuOptions(constant_tensor_sharing=True),
    )
    for label, path in [("inline", inline_tflite), ("externalized", ext_tflite)]:
        try:
            compiled = cm.CompiledModel.from_file(str(path), options=opts)
            print(f"{label:12s} -> is_fully_accelerated={compiled.is_fully_accelerated()}")
            compiled.close()
        except Exception as exc:
            print(f"{label:12s} -> {type(exc).__name__}: {exc}")
```

### Verified Output (Apple M4 Pro, macOS 27.3 `arm64`, `ai-edge-litert==2.4.1`, `litert-lm-builder==0.21.0`)

```text
After externalize(): externalBuffers=1
inline       -> is_fully_accelerated=True
ERROR: Following operations are not supported by GPU delegate:
EMBEDDING_LOOKUP: EMBEDDING_LOOKUP: Float32 weights must be a constant tensor.
1 operations will run on the GPU, and the remaining 1 operations will run on the CPU.
externalized -> RuntimeError: ERROR: [./litert/cc/litert_compiled_model.h:2090]
└ Some ops are not accelerated. Add kLiteRtHwAcceleratorCpu to the compilation accelerator set to allow using the CPU to run those.
```

---

## Design Constraint for `externalize_tflite_flatbuffer.py`

A naive patch that unconditionally keeps *all* float `EMBEDDING_LOOKUP` tables inline would regress legitimate CPU and cross-model workflows because `externalize()` is backend-agnostic:

1. **Large CPU `tf_lite_embedder` models:** A 256K-vocab FP32 token embedding table (e.g. `[256000, 2048]`) is `~2.1 GB`, which can exceed the `2 GiB` FlatBuffer size limit if forced inline.
2. **Tied `EMBEDDING_LOOKUP` + `FULLY_CONNECTED` (`lm_head`) weights and `redirect_external_weights()`:** Models that tie token embeddings with `lm_head` rely on externalizing the shared payload so `redirect_external_weights()` can deduplicate it across `tf_lite_embedder` and `tf_lite_prefill_decode`.

---

## Two-Part Recommended Fix

### Part 1 (Primary C++ Runtime Fix — `google-ai-edge/LiteRT`)
Update ML Drift's `EMBEDDING_LOOKUP` support predicate and converter:
- In `ml_drift_delegate/tflite/support/support_embedding_lookup.cc:91–153` (`IsEmbeddingLookupSupported`) and `ml_drift_delegate/tflite/convert/convert_embedding_lookup.cc:207–235` (`ConvertEmbeddingLookup`), **never `ABSL_LOG(FATAL)` on external/shared `kTfLiteFloat32` weights**:
  - **Preferred:** Implement external/shared `kTfLiteFloat32` buffer upload in `ConvertEmbeddingLookup` (and the legacy `GraphFloat32` parser) so externalized `FLOAT32` tables run natively on GPU.
  - **Minimum safety fix:** If external `kTfLiteFloat32` is intentionally unsupported, reject external/shared `kTfLiteFloat32` in `IsEmbeddingLookupSupported` so delegation falls back cleanly instead of aborting.

### Part 2 (Safe, Bounded / Opt-In Packager Guard — `externalize_tflite_flatbuffer.py`)
Until Part 1 ships across all GPU delegates (including legacy `GraphFloat32` builds), add a safe, size-bounded and tied-weight-aware guard in `_shareable_weight_tensor_indices()` / `externalize()` (see [externalize_tflite_flatbuffer.patch](externalize_tflite_flatbuffer.patch)):

- Add `externalize_float_embedding_lookup: bool = False` and `max_inline_float_embedding_bytes: int = 64 * 1024 * 1024` (`64 MiB`).
- When `externalize_float_embedding_lookup` is `False`, keep a `FLOAT32` `EMBEDDING_LOOKUP` weight tensor inline **only if**:
  1. It is **not** tied to any `FULLY_CONNECTED` weight (neither by `(subgraph_idx, tensor_idx)` nor by shared positive `buffer` index across subgraphs), **and**
  2. Its byte size is `<= max_inline_float_embedding_bytes` (`64 MiB` — easily covering `8–32 MiB` FP32 RoPE tables while leaving large `> 64 MiB` CPU float embedders externalized).
- Quantized (`INT2`, `INT4`, `INT8`) `EMBEDDING_LOOKUP` tables, `FLOAT16` tables, FC-tied tables, `> 64 MiB` float embedders, and callers opting into `--externalize_float_embedding_lookup` continue to externalize and work with `redirect_external_weights()`.
- *(Scope note: the automatic tied-weight check inspects shared tensors/buffers within a single FlatBuffer; small `<= 64 MiB` `FLOAT32` embeddings tied across separate `embedder` and `decoder` FlatBuffers remain governed by the explicit `--externalize_float_embedding_lookup` opt-in for cross-file deduplication.)*
- *(Maintainer policy note: `externalize_float_embedding_lookup=False` with the `64 MiB` + non-FC-tied guard mirrors the existing `externalize_moe_weights=False` default in the same file; alternatively, maintainers can default `externalize_float_embedding_lookup=True` in `externalize()` and opt out only for GPU-targeted decoder graphs in `litert_lm_builder`.)*

### Verification Plan for Upstream PR
1. Verify `externalize_tflite_flatbuffer.patch` applies cleanly to `litert/tools/externalize_tflite_flatbuffer.py` and `python/litert_lm_builder/externalize_tflite_flatbuffer.py` (`patch --dry-run --fuzz=0` and `git apply --check` both pass).
2. Unit tests covering:
   - Small untied `FLOAT32` `EMBEDDING_LOOKUP` RoPE table stays inline (`<= 64 MiB`),
   - Quantized `{INT2, INT4, INT8}` (and `FLOAT16`) `EMBEDDING_LOOKUP` still externalizes,
   - Tied `FLOAT32` `EMBEDDING_LOOKUP` + `FULLY_CONNECTED` (same tensor index or shared buffer across subgraphs) still externalizes,
   - Huge `> 64 MiB` `FLOAT32` embedder and explicit `externalize_float_embedding_lookup=True` externalize and preserve `redirect_external_weights()`,
   - `<= 256`-element threshold, multi-subgraph sharing, and unaffected `FULLY_CONNECTED`/`CONV_2D`/`DEPTHWISE_CONV_2D` behavior.
3. End-to-end GPU compilation test verifying `TinyRopeLookup` above passes `is_fully_accelerated() == True` after `externalize()`.
