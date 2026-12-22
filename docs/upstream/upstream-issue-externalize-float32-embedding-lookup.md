# GPU delegate rejects externalized FLOAT32 EMBEDDING_LOOKUP weights produced by LiteRT's externalizer

> **Filed Upstream:** [`google-ai-edge/LiteRT#13459`](https://github.com/google-ai-edge/LiteRT/issues/13459) (filed 2026-12-22; legacy local `externalize_tflite_flatbuffer.patch` archived and NOT submitted)

## Summary

LiteRT's weight externalizer ([`litert/tools/externalize_tflite_flatbuffer.py#L262-L285`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/litert/tools/externalize_tflite_flatbuffer.py#L262-L285), mirrored in `LiteRT-LM`'s `python/litert_lm_builder/externalize_tflite_flatbuffer.py`) externalizes constant `EMBEDDING_LOOKUP` weight tensors (`inputs[1]` with `> num_elements_threshold` elements) **regardless of tensor dtype**, including unquantized `FLOAT32` tables such as RoPE sin/cos lookup tables (e.g., `FLOAT32[8192, 256]`, `8.39 MB`).

However, ML Drift's GPU delegate does not support externalized `FLOAT32` `EMBEDDING_LOOKUP` weights:

1. **Default legacy `GraphFloat32` GPU delegate (reproduced live):**
   - Inline `FLOAT32` `EMBEDDING_LOOKUP` compiles with `is_fully_accelerated() == True`.
   - Externalized `INT8` `EMBEDDING_LOOKUP` (control) compiles with `is_fully_accelerated() == True`.
   - Externalized `FLOAT32` `EMBEDDING_LOOKUP` is rejected by design in [`ml_drift_delegate/tflite/model_builder.cc#L3567-L3574`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/tflite/model_builder.cc#L3567-L3574) (`"Parse() copies these at build time; runtime weights have no data yet"`, see also PR `#11497`) with:
     ```text
     ERROR: Following operations are not supported by GPU delegate:
     EMBEDDING_LOOKUP: EMBEDDING_LOOKUP: Float32 weights must be a constant tensor.
     ```
     which breaks GPU-only / single-delegate compilation (`Some ops are not accelerated`).
2. **Non-default IR pipeline (`use_ir_model = true`, source inspection only):**
   - `use_ir_model` defaults to `false` ([`ml_drift_delegate/delegate/delegate_options.h#L340`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/delegate/delegate_options.h#L340)).
   - On that path, [`IsEmbeddingLookupSupported` (`support_embedding_lookup.cc#L91-L153`)](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/tflite/support/support_embedding_lookup.cc#L91-L153) accepts `kTfLiteFloat32` without checking whether the weights are external/shared, while [`ConvertEmbeddingLookup` (`convert_embedding_lookup.cc#L207-L235`)](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/tflite/convert/convert_embedding_lookup.cc#L207-L235) calls `ABSL_LOG(FATAL)` for non-integer shared/external weights (`"EMBEDDING_LOOKUP: Unsupported external weights type"`).

**Relation to `#13133` (related, distinct):** Item 3 of `#13133` reported an abort on an *inline* `FLOAT32` embedding table with constant tensor sharing enabled, and the author's December 14 retest confirmed that inline abort no longer reproduces on `2.4.1` and nightly. This report isolates a **distinct mismatch on actual externalized `FLOAT32` buffers** produced by `externalize_tflite_flatbuffer.py`, which still fails on `2.4.1`, `2.5.0`, and `2.6.0.dev20261221`.

## Environment

- **Hardware:** Apple MacBook Pro M4 Pro (20-core Metal GPU, 48 GB unified memory)
- **OS:** macOS 27.3 (`Darwin 27.3.0 arm64`)
- **Verified `ai-edge-litert` versions (all reproduce identically):**
  - `ai-edge-litert==2.4.1`
  - `ai-edge-litert==2.5.0` (latest stable)
  - `ai-edge-litert-nightly==2.6.0.dev20261221`
- **Export / packaging stack:** `litert-torch==0.11.1`, `litert-quantizer==0.12.0`, `litert-lm-builder==0.21.0`, `torch==2.14.1`, Python `3.12.16`

## Minimal Self-Contained Reproducer

Includes both the inline `FLOAT32` baseline and an externalized `INT8` control proving that externalization itself works for quantized `EMBEDDING_LOOKUP` tables:

```bash
pip install ai-edge-litert==2.5.0 litert-torch==0.11.1 litert-quantizer==0.12.0 litert-lm-builder==0.21.0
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
from litert_quantizer import quantizer as qlib
from litert_quantizer import qtyping, recipe as recipe_lib, recipe_manager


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
    fp32_inline = td_path / "rope_fp32_inline.tflite"
    litert_torch.convert(model, (pos_ids, x)).export(str(fp32_inline))

    # INT8-quantized control (proves externalized EMBEDDING_LOOKUP works for quantized weights)
    int8_inline = td_path / "rope_int8_inline.tflite"
    rm = recipe_manager.RecipeManager()
    rm.add_dynamic_config(
        regex=".*",
        operation_name=recipe_lib.TFLOperationName.EMBEDDING_LOOKUP,
        num_bits=8,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
    )
    qt = qlib.Quantizer(str(fp32_inline))
    qt.load_quantization_recipe(rm.get_quantization_recipe())
    qt.quantize().export_model(str(int8_inline), overwrite=True)

    ext_fp32_dir, ext_int8_dir = td_path / "ext_fp32", td_path / "ext_int8"
    ext_mod.externalize(fp32_inline, ext_fp32_dir, group_name="tflite_weights", num_elements_threshold=256)
    ext_mod.externalize(int8_inline, ext_int8_dir, group_name="tflite_weights", num_elements_threshold=256)

    fp32_ext = ext_fp32_dir / "model.tflite"
    int8_ext = ext_int8_dir / "model.tflite"
    for name, p in [("fp32_ext", fp32_ext), ("int8_ext", int8_ext)]:
        fb = schema.ModelT.InitFromPackedBuf(p.read_bytes(), 0)
        print(f"{name}: externalBuffers={len(fb.externalBuffers or [])}")

    opts = cm.Options(
        hardware_accelerators=cm.HardwareAccelerator.GPU,
        gpu_options=cm.GpuOptions(constant_tensor_sharing=True),
    )
    for label, path in [("fp32_inline", fp32_inline), ("int8_ext", int8_ext), ("fp32_ext", fp32_ext)]:
        try:
            compiled = cm.CompiledModel.from_file(str(path), options=opts)
            print(f"{label:12s} -> is_fully_accelerated={compiled.is_fully_accelerated()}")
            compiled.close()
        except Exception as exc:
            print(f"{label:12s} -> {type(exc).__name__}: {exc}")
```

### Verified Output (Apple M4 Pro; reproduces identically on `2.4.1`, `2.5.0`, and `2.6.0.dev20261221`)

```text
fp32_ext: externalBuffers=1
int8_ext: externalBuffers=1
fp32_inline  -> is_fully_accelerated=True
int8_ext     -> is_fully_accelerated=True
ERROR: Following operations are not supported by GPU delegate:
EMBEDDING_LOOKUP: EMBEDDING_LOOKUP: Float32 weights must be a constant tensor.
1 operations will run on the GPU, and the remaining 1 operations will run on the CPU.
fp32_ext     -> RuntimeError: ERROR: [./litert/cc/litert_compiled_model.h:2090]
└ Some ops are not accelerated. Add kLiteRtHwAcceleratorCpu to the compilation accelerator set to allow using the CPU to run those.
```

## Real-World Impact

When packaging GPU-targeted `.litertlm` decoders with default externalization (`weights_in_model_graph=False`), any unquantized `FLOAT32` `EMBEDDING_LOOKUP` table exceeding 256 elements — most commonly FP32 RoPE sin/cos tables (e.g., `FLOAT32[8192, 256]`) — gets externalized automatically and causes GPU-only / single-delegate compilation to reject the op, whereas keeping that single `FLOAT32` table inline restores 100% GPU single-delegate acceleration. (CPU-backed / mixed-delegate configurations that permit CPU fallback or CPU weight restoration are not blocked.)

## Expected Behavior & Suggested Direction

1. **Primary (C++ runtime in `google-ai-edge/LiteRT`):**
   - Support external/shared `kTfLiteFloat32` weights in `EMBEDDING_LOOKUP` in both the legacy `GraphFloat32` parser ([`model_builder.cc#L3567-L3574`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/tflite/model_builder.cc#L3567-L3574)) and the IR converter ([`convert_embedding_lookup.cc#L207-L235`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/tflite/convert/convert_embedding_lookup.cc#L207-L235)).
   - At minimum on the non-default IR path, reject external/shared `kTfLiteFloat32` in [`IsEmbeddingLookupSupported` (`support_embedding_lookup.cc#L144-L149`)](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/tflite/support/support_embedding_lookup.cc#L144-L149) so delegation returns a recoverable error rather than calling `ABSL_LOG(FATAL)`.
2. **Secondary (optional packaging policy if runtime support is deferred):**
   - Because `externalize_tflite_flatbuffer.py` is backend-agnostic, changing its default unconditionally would regress CPU embedders (e.g., a `[256000, 2048]` FP32 embedding is `1.95 GiB` of payload alone, which combined with other model tensors can approach the `2 GiB` FlatBuffer limit) and cross-file weight deduplication / tied weights (including `FULLY_CONNECTED` and `odml.rotated_linear` ties).
   - If a packaging guard is preferred alongside the existing `DEPTHWISE_CONV_2D` GPU inline guard ([`externalize_tflite_flatbuffer.py#L280-L285`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/litert/tools/externalize_tflite_flatbuffer.py#L280-L285)), keeping `externalize()`'s existing default and exposing an explicit opt-in forwarded only for GPU-targeted decoder graphs from `LitertLmFileBuilder` avoids regressing CPU embedders. Happy to contribute a PR with unit tests if maintainers prefer that approach.

## Workaround

Keep untied `FLOAT32` `EMBEDDING_LOOKUP` tables inline (either by packing with `weights_in_model_graph=True` or restoring those specific buffers inline when targeting GPU single-delegate execution).
