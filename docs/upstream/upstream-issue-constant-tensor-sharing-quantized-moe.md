# Upstream Issue Draft: `google-ai-edge/LiteRT` — Quantized `CUSTOM "moe"` Silently Outputs Zeros (INT8) or Fails in `merge_nodes.cc:668` (INT4) When `GpuOptions.constant_tensor_sharing=False`

> **Status:** Local draft — NOT published or submitted (awaiting user approval).  
> **Upstream Audit Date:** `2026-12-22` — Re-verified against `ai-edge-litert==2.4.1` (`libLiteRtMetalAccelerator.dylib`) and current upstream `google-ai-edge/LiteRT` `main`. Note: Phase C browser WebGPU probing also surfaced a related upstream `CUSTOM "moe"` weight-binding gap (`b/585390762`, `CUSTOM moe: moe v1 expects constant quantized weights.`) in `@litert-lm/core@0.22.0-nightly.20261220`; see `docs/browser-webgpu-feasibility.md`.  
> **Target Repository:** `google-ai-edge/LiteRT` (ML Drift Metal GPU Delegate / `ai-edge-litert`)

---

## Summary

When running a single-subgraph `.tflite` containing a quantized `CUSTOM "moe"` op (`litert_torch.generative.layers.moe.moe_experts(..., activation="silu")`, quantized via `litert-quantizer==0.12.0` with `quantized_dimensions=(0, 1)`) on Apple Silicon Metal GPU via `ai_edge_litert.CompiledModel` (`ai-edge-litert==2.4.1`, `libLiteRtMetalAccelerator.dylib`):

1. With the default **`GpuOptions(constant_tensor_sharing=False)`**:
   - **INT8 channelwise (`int8`) `CUSTOM "moe"`** compiles and reports `is_fully_accelerated() == True`, but **silently returns all zeros (`0.0`)** for the routed MoE output (as if quantized constant weights were never uploaded/bound to the Metal kernel).
   - **INT4 channelwise / blockwise-32 / blockwise-128 (`int4`) `CUSTOM "moe"`** fails at GPU delegate compilation inside ML Drift's `merge_nodes.cc:668`.
2. Setting **`GpuOptions(constant_tensor_sharing=True)`** (which `litert-lm==0.21.0` enables by default) **immediately resolves both failures** on the exact same `.tflite` files:
   - **FP32, INT8 channelwise, INT4 channelwise, INT4 blockwise-32, and INT4 blockwise-128** all compile with `is_fully_accelerated() == True` and match the PyTorch FP32 reference (`cos = 0.99995` for INT8, `0.9982` for INT4-b32, `0.9977` for INT4-b128 on real 64-expert / top-6 `baidu/Unlimited-SVG` Layer 1 weights).

## Environment

- **Hardware:** Apple MacBook Pro M4 Pro (20-core Metal GPU, 48 GB unified memory)
- **OS:** macOS 27.3 (`Darwin 27.3.0 arm64`)
- **Packages:**
  - `ai-edge-litert==2.4.1` (`libLiteRtMetalAccelerator.dylib`)
  - `litert-torch==0.11.1`
  - `litert-quantizer==0.12.0`
  - Python `3.12.16`

## Minimal Independently Reproducible Script

```python
import tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import litert_torch
from litert_torch.generative.layers import moe as litert_moe
from litert_quantizer import qtyping, recipe as recipe_lib, recipe_manager, quantizer as qlib
from ai_edge_litert import compiled_model as cm

class MinimalSparseMoE(nn.Module):
    def __init__(self, d=128, h=64, e=8, k=2):
        super().__init__()
        self.e, self.k, self.d, self.h = e, k, d, h
        self.router = nn.Linear(d, e, bias=False)
        self.register_buffer("w_gate", torch.randn(h, e, 1, d) * 0.05)
        self.register_buffer("w_up", torch.randn(h, e, 1, d) * 0.05)
        self.register_buffer("w_down", torch.randn(d, e, 1, h) * 0.05)
        self.register_buffer("scale", torch.ones(1, 1, 1, e))

    def forward(self, x):
        b, s, d = x.shape
        probs = torch.softmax(self.router(x.reshape(b * s, d)), dim=-1)
        tw, ti = torch.ops.tfl.topk_v2(probs, self.k)
        return litert_moe.moe_experts(
            x, tw.reshape(b, s, self.k), ti.reshape(b, s, self.k),
            self.w_gate, self.w_up, self.w_down, self.scale,
            num_experts=self.e, num_active_experts=self.k,
            model_dim=self.d, hidden_dim=self.h,
            weight_type="fp32", activation="silu",
        )

torch.manual_seed(0)
m = MinimalSparseMoE().eval()
x = torch.randn(1, 4, 128)

with tempfile.TemporaryDirectory() as td:
    p_fp32 = Path(td) / "moe_fp32.tflite"
    litert_torch.convert(m, (x,)).export(str(p_fp32))

    for tag, bits, gran in [
        ("int8_ch", 8, qtyping.QuantGranularity.CHANNELWISE),
        ("int4_b32", 4, qtyping.QuantGranularity.BLOCKWISE_32),
    ]:
        rm = recipe_manager.RecipeManager()
        rm.add_quantization_config(
            regex=".*",
            operation_name=recipe_lib.TFLOperationName.CUSTOM_OP,
            op_config=qtyping.OpQuantizationConfig(
                weight_tensor_config=qtyping.TensorQuantizationConfig(
                    num_bits=bits, symmetric=True, granularity=gran, quantized_dimensions=(0, 1)
                ),
                compute_precision=qtyping.ComputePrecision.INTEGER,
                explicit_dequantize=False,
            ),
        )
        p_q = Path(td) / f"moe_{tag}.tflite"
        qt = qlib.Quantizer(str(p_fp32))
        qt.load_quantization_recipe(rm.get_quantization_recipe())
        qt.quantize().export_model(str(p_q), overwrite=True)

        for cts in (False, True):
            try:
                opts = cm.Options(
                    hardware_accelerators=cm.HardwareAccelerator.GPU,
                    gpu_options=cm.GpuOptions(enforce_f32=True, constant_tensor_sharing=cts),
                )
                c = cm.CompiledModel.from_file(str(p_q), options=opts)
                in_b, out_b = c.create_input_buffers(0), c.create_output_buffers(0)
                in_b[0].write(x.numpy())
                c.run_by_index(0, in_b, out_b)
                y = out_b[0].read(x.numel(), np.float32).reshape(x.shape)
                print(f"{tag:8s} constant_tensor_sharing={str(cts):5s} -> full_accel={c.is_fully_accelerated()} max_abs(y)={np.abs(y).max():.6f}")
                c.close()
            except Exception as exc:
                first_line = str(exc).strip().splitlines()[0]
                print(f"{tag:8s} constant_tensor_sharing={str(cts):5s} -> ERROR: {first_line}")
```

### Verified Output (Apple M4 Pro, `ai-edge-litert==2.4.1`)

```text
int8_ch  constant_tensor_sharing=False -> full_accel=True max_abs(y)=0.000000
int8_ch  constant_tensor_sharing=True  -> full_accel=True max_abs(y)=0.107250
E0000 ... delegate_metal.mm:129] Failed to create DelegateKernelLiteRtMetal: NOT_FOUND: BufferDescriptor Read require one argument, but 4 was passed; selector object=src, selector=Read, args=[W, H, i_slice, o_slice * 4 + 0], template_args=[float], descriptor=
=== Source Location Trace: ===
third_party/ml_drift/common/task/gpu_operation.cc:960
third_party/ml_drift/common/task/gpu_operation.cc:1478
third_party/ml_drift/common/merge_nodes.cc:668
third_party/ml_drift/common/gpu_model_builder.cc:4024
third_party/odml/litert/ml_drift/delegate/delegate_kernel.cc:1033
third_party/odml/litert/ml_drift/delegate/delegate_kernel.cc:1062
third_party/odml/litert/ml_drift/delegate/delegate_kernel.cc:382
third_party/odml/litert/ml_drift/delegate/delegate_kernel_litert.cc:145
int4_b32 constant_tensor_sharing=False -> ERROR: ERROR: [./litert/cc/litert_compiled_model.h:2090]
int4_b32 constant_tensor_sharing=True  -> full_accel=True max_abs(y)=0.104211
```

## Observed Behavior vs Expected Behavior

| MoE Quantization | `constant_tensor_sharing=False` (default) | `constant_tensor_sharing=True` |
| :--- | :--- | :--- |
| `fp32` | Pass (`cos = 1.000000`) | Pass (`cos = 1.000000`) |
| `int8` channelwise | **Silent corruption: outputs all `0.0`** (`max_abs(y) == 0.0`, `is_fully_accelerated == True`) | **Pass** (`cos = 0.99995` on real Layer 1 `E=64, k=6`) |
| `int4` channelwise / blockwise-32 / blockwise-128 | **Delegate compile crash** (`merge_nodes.cc:668`) | **Pass** (`cos = 0.9977–0.9982` on real Layer 1 `E=64, k=6`) |

## Impact & Suggested Fix

- **Silent wrong output for INT8** is especially hazardous for developers evaluating or unit-testing MoE models directly through `ai_edge_litert.CompiledModel` (outside `litert-lm`), because compilation succeeds without any warning or error while returning zeros.
- **Suggested fix:** Either (1) ensure `MoeExpertsOperationParser` uploads/binds quantized constant buffers properly when `constant_tensor_sharing=False`, or (2) fail loudly with a clear diagnostic requiring `constant_tensor_sharing=True` (or auto-enable constant tensor sharing for graphs containing quantized `CUSTOM "moe"` ops).
