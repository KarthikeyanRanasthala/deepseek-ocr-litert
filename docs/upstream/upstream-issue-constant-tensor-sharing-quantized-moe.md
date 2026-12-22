# Upstream Issue Draft: `google-ai-edge/LiteRT` — Quantized `CUSTOM "moe"` Silently Outputs Zeros (INT8) or Fails Delegate Compilation in `merge_nodes.cc:668` (INT4) When `GpuOptions.constant_tensor_sharing=False`

> **Status:** Local draft — NOT published or submitted (awaiting user approval).  
> **Verification Scope:** Executed live against PyPI wheels (`ai-edge-litert==2.4.1` / `libLiteRtMetalAccelerator.dylib`, `litert-torch==0.11.1`, `litert-quantizer==0.12.0`) on Apple M4 Pro; checked against `google-ai-edge/LiteRT` `main` by source inspection only (not live-executed from `main` source).  
> **Target Repository:** `google-ai-edge/LiteRT` (ML Drift Metal GPU Delegate / `ai-edge-litert`)

---

## Summary

When running a single-subgraph `.tflite` containing a quantized `CUSTOM "moe"` op (`litert_torch.generative.layers.moe.moe_experts(..., activation="silu")`, quantized via `litert-quantizer==0.12.0` with `quantized_dimensions=(0, 1)`) on Apple Silicon Metal GPU via `ai_edge_litert.CompiledModel` (`ai-edge-litert==2.4.1`, `libLiteRtMetalAccelerator.dylib`):

1. With the default **`GpuOptions(constant_tensor_sharing=False)`**:
   - **FP32 `CUSTOM "moe"` (control)** passes with `is_fully_accelerated() == True` and matches the PyTorch reference (`cos = 1.000000`, `max_err = 2.05e-08`).
   - **INT8 channelwise (`int8`) `CUSTOM "moe"`** compiles and reports `is_fully_accelerated() == True`, but **silently returns all exact zeros** (`np.count_nonzero(y) == 0 / 512`, `max_abs(y) == 0.0`, as if quantized constant weights were never uploaded/bound to the Metal kernel).
   - **INT4 channelwise / blockwise-32 / blockwise-128 (`int4`) `CUSTOM "moe"`** fails delegate compilation cleanly with a caught C++ `NOT_FOUND` error inside ML Drift's `merge_nodes.cc:668` (surfaced in Python as `RuntimeError: ERROR: [./litert/cc/litert_compiled_model.h:2090] Failed to modify graph with delegate` — not a segfault or process crash).
2. Setting **`GpuOptions(constant_tensor_sharing=True)`** (which `litert-lm==0.21.0` enables internally) **immediately resolves both failures** on the exact same `.tflite` files:
   - **FP32, INT8 channelwise, INT4 channelwise, INT4 blockwise-32, and INT4 blockwise-128** all compile with `is_fully_accelerated() == True` and match the PyTorch FP32 reference. On a full 64-expert / top-6 sparse MoE decoder layer (`S=1` decode, `d=1280, h=896`), cosine similarity against the PyTorch FP32 reference is `1.000000` (FP32), `0.999929` (INT8 channelwise), and `0.996223–0.998230` across INT4 variants (`0.996223` channelwise, `0.997650` blockwise-128, `0.998230` blockwise-32).

## Environment

- **Hardware:** Apple MacBook Pro M4 Pro (20-core Metal GPU, 48 GB unified memory)
- **OS:** macOS 27.3 (`Darwin 27.3.0 arm64`)
- **Packages (PyPI wheels):**
  - `ai-edge-litert==2.4.1` (`libLiteRtMetalAccelerator.dylib`)
  - `litert-torch==0.11.1`
  - `litert-quantizer==0.12.0`
  - Python `3.12.16`

## Minimal Self-Contained Reproducer

```bash
pip install ai-edge-litert==2.4.1 litert-torch==0.11.1 litert-quantizer==0.12.0
```

```python
import tempfile
from pathlib import Path

import litert_torch
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ai_edge_litert import compiled_model as cm
from litert_quantizer import quantizer as qlib
from litert_quantizer import qtyping, recipe as recipe_lib, recipe_manager
from litert_torch.generative.layers import moe as litert_moe


class MinimalSparseMoE(nn.Module):
    def __init__(self, d: int = 128, h: int = 64, e: int = 8, k: int = 2):
        super().__init__()
        self.e, self.k, self.d, self.h = e, k, d, h
        self.router = nn.Linear(d, e, bias=False)
        self.register_buffer("w_gate", torch.randn(h, e, 1, d) * 0.05)
        self.register_buffer("w_up", torch.randn(h, e, 1, d) * 0.05)
        self.register_buffer("w_down", torch.randn(d, e, 1, h) * 0.05)
        self.register_buffer("scale", torch.ones(1, 1, 1, e))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        probs = torch.softmax(self.router(x.reshape(b * s, d)), dim=-1)
        tw, ti = torch.ops.tfl.topk_v2(probs, self.k)
        return litert_moe.moe_experts(
            x,
            tw.reshape(b, s, self.k),
            ti.reshape(b, s, self.k),
            self.w_gate,
            self.w_up,
            self.w_down,
            self.scale,
            num_experts=self.e,
            num_active_experts=self.k,
            model_dim=self.d,
            hidden_dim=self.h,
            weight_type="fp32",
            activation="silu",
        )

    @torch.no_grad()
    def reference_forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        probs = torch.softmax(self.router(x.reshape(b * s, d)), dim=-1)
        tw, ti = torch.topk(probs, self.k, dim=-1)
        x_flat = x.reshape(b * s, d)
        out = torch.zeros(b * s, d, dtype=x.dtype)
        for tok in range(b * s):
            for slot in range(self.k):
                e_idx = int(ti[tok, slot])
                w = tw[tok, slot]
                wg = self.w_gate[:, e_idx, 0, :]
                wu = self.w_up[:, e_idx, 0, :]
                wd = self.w_down[:, e_idx, 0, :]
                h = F.silu(x_flat[tok] @ wg.T) * (x_flat[tok] @ wu.T)
                out[tok] += w * (h @ wd.T)
        return out.reshape(b, s, d)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / denom) if denom > 0 else 0.0


torch.manual_seed(0)
m = MinimalSparseMoE().eval()
x = torch.randn(1, 4, 128)
ref = m.reference_forward(x).numpy()
assert np.count_nonzero(ref) == ref.size
print(f"pytorch_ref: nonzero={np.count_nonzero(ref)}/{ref.size} max_abs={np.abs(ref).max():.6f}")

with tempfile.TemporaryDirectory(prefix="repro_moe_cts_") as td:
    td_path = Path(td)
    p_fp32 = td_path / "moe_fp32.tflite"
    litert_torch.convert(m, (x,)).export(str(p_fp32))

    cases: list[tuple[str, Path, float]] = [("fp32", p_fp32, 0.99999)]
    for tag, bits, gran, min_cos in [
        ("int8_ch", 8, qtyping.QuantGranularity.CHANNELWISE, 0.999),
        ("int4_b32", 4, qtyping.QuantGranularity.BLOCKWISE_32, 0.98),
    ]:
        rm = recipe_manager.RecipeManager()
        rm.add_quantization_config(
            regex=".*",
            operation_name=recipe_lib.TFLOperationName.CUSTOM_OP,
            op_config=qtyping.OpQuantizationConfig(
                weight_tensor_config=qtyping.TensorQuantizationConfig(
                    num_bits=bits,
                    symmetric=True,
                    granularity=gran,
                    quantized_dimensions=(0, 1),
                ),
                compute_precision=qtyping.ComputePrecision.INTEGER,
                explicit_dequantize=False,
            ),
        )
        p_q = td_path / f"moe_{tag}.tflite"
        qt = qlib.Quantizer(str(p_fp32))
        qt.load_quantization_recipe(rm.get_quantization_recipe())
        qt.quantize().export_model(str(p_q), overwrite=True)
        cases.append((tag, p_q, min_cos))

    for tag, path, min_cos in cases:
        for cts in (False, True):
            try:
                opts = cm.Options(
                    hardware_accelerators=cm.HardwareAccelerator.GPU,
                    gpu_options=cm.GpuOptions(
                        enforce_f32=True,
                        constant_tensor_sharing=cts,
                    ),
                )
                c = cm.CompiledModel.from_file(str(path), options=opts)
                try:
                    in_b, out_b = c.create_input_buffers(0), c.create_output_buffers(0)
                    in_b[0].write(x.numpy())
                    c.run_by_index(0, in_b, out_b)
                    y = out_b[0].read(x.numel(), np.float32).reshape(x.shape)
                    nz = int(np.count_nonzero(y))
                    cos = cosine_sim(ref, y)
                    max_err = float(np.abs(ref - y).max())
                    full_accel = c.is_fully_accelerated()
                    print(
                        f"{tag:8s} cts={str(cts):5s} -> full_accel={full_accel} "
                        f"nonzero={nz}/{y.size} max_abs(y)={np.abs(y).max():.6f} "
                        f"cos={cos:.6f} max_err={max_err:.6e}"
                    )
                    if cts or tag == "fp32":
                        assert full_accel, f"Expected full GPU acceleration for {tag} cts={cts}"
                        assert nz == y.size, f"Unexpected zero entries for {tag} cts={cts}"
                        assert cos >= min_cos, f"Expected cos >= {min_cos}, got {cos:.6f}"
                    elif tag == "int8_ch":
                        assert full_accel, "Bug expects INT8 cts=False to report full_accel=True"
                        assert nz == 0, f"Expected all-zero silent corruption, got {nz} nonzeros"
                    elif tag == "int4_b32":
                        raise AssertionError("Bug expects INT4 cts=False to fail during Metal compilation")
                finally:
                    c.close()
            except RuntimeError as exc:
                details = "\n".join(f"    {line}" for line in str(exc).strip().splitlines())
                print(f"{tag:8s} cts={str(cts):5s} -> {type(exc).__name__}:\n{details}")
                assert tag == "int4_b32" and not cts, f"Unexpected failure for {tag} cts={cts}"
                assert any(
                    tok in str(exc) for tok in ("DelegateKernel", "CompiledModel", "compile", "Failed")
                ), f"Unexpected RuntimeError text for INT4 cts=False: {exc}"
```

### Verified Output (Apple M4 Pro, `ai-edge-litert==2.4.1`)

```text
pytorch_ref: nonzero=512/512 max_abs=0.106885
fp32     cts=False -> full_accel=True nonzero=512/512 max_abs(y)=0.106885 cos=1.000000 max_err=2.048910e-08
fp32     cts=True  -> full_accel=True nonzero=512/512 max_abs(y)=0.106885 cos=1.000000 max_err=2.048910e-08
int8_ch  cts=False -> full_accel=True nonzero=0/512 max_abs(y)=0.000000 cos=0.000000 max_err=1.068850e-01
int8_ch  cts=True  -> full_accel=True nonzero=512/512 max_abs(y)=0.107250 cos=0.999954 max_err=9.543709e-04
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
int4_b32 cts=False -> RuntimeError:
    ERROR: [./litert/cc/litert_compiled_model.h:2090]
    └ Failed to modify graph with delegate
int4_b32 cts=True  -> full_accel=True nonzero=512/512 max_abs(y)=0.104211 cos=0.986708 max_err=1.707372e-02
```

## Observed Behavior vs Expected Behavior

| MoE Quantization | `constant_tensor_sharing=False` (default) | `constant_tensor_sharing=True` |
| :--- | :--- | :--- |
| `fp32` (control) | **Pass** (`nonzero = 512/512`, `cos = 1.000000`) | **Pass** (`nonzero = 512/512`, `cos = 1.000000`) |
| `int8` channelwise | **Silent corruption: outputs exact all-zeros** (`nonzero = 0/512`, `is_fully_accelerated == True`) | **Pass** (`cos = 0.999954` on synthetic repro; `cos = 0.999929` on 64-expert / top-6 `S=1` decode layer) |
| `int4` channelwise / blockwise-32 / blockwise-128 | **Caught delegate compilation error** (`NOT_FOUND` in `merge_nodes.cc:668` -> Python `RuntimeError`) | **Pass** (`cos = 0.986708` on synthetic repro; `cos = 0.996223–0.998230` across channelwise `0.996223`, b128 `0.997650`, b32 `0.998230` on 64-expert / top-6 `S=1` decode layer) |

## Impact & Suggested Fix

- **Silent wrong output for INT8** is especially hazardous for developers evaluating or unit-testing MoE models directly through `ai_edge_litert.CompiledModel` (outside `litert-lm`), because compilation succeeds without any warning or error while returning exact zeros (`0/512` nonzeros).
- **Suggested fix:** Either (1) ensure `MoeExpertsOperationParser` uploads/binds quantized constant buffers properly when `constant_tensor_sharing=False`, or (2) fail loudly with a clear diagnostic requiring `constant_tensor_sharing=True` (or auto-enable constant tensor sharing for graphs containing quantized `CUSTOM "moe"` ops).
