# [Metal] Quantized CUSTOM moe silently returns all zeros for INT8 and fails compilation for INT4 with default constant_tensor_sharing=False

> **Filed Upstream:** [`google-ai-edge/LiteRT#13457`](https://github.com/google-ai-edge/LiteRT/issues/13457) (filed 2026-12-22)

## Summary

When compiling and running a `.tflite` model containing a quantized `CUSTOM "moe"` op (`litert_torch.generative.layers.moe.moe_experts(..., activation="silu")`, quantized via `litert-quantizer` with `quantized_dimensions=(0, 1)`) on Apple Silicon Metal GPU via `ai_edge_litert.CompiledModel`:

1. With the default **`GpuOptions(constant_tensor_sharing=False)`** ([`gpu_options.py#L26`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/litert/python/litert_wrapper/compiled_model_wrapper/gpu_options.py#L26)):
   - **FP32 `CUSTOM "moe"` (control)** passes with `is_fully_accelerated() == True` and matches the PyTorch reference (`cos = 1.000000`, `max_err = 2.05e-08`).
   - **INT8 channelwise (`int8`) `CUSTOM "moe"`** compiles without error and reports `is_fully_accelerated() == True`, but **silently returns exact all-zeros** (`0/512` nonzero elements, `max_abs(y) = 0.0`).
   - **INT4 (`int4` channelwise, blockwise-32, and blockwise-128) `CUSTOM "moe"`** fails Metal delegate compilation with a caught C++ `NOT_FOUND` error (`BufferDescriptor Read require one argument, but 4 was passed ... descriptor=`, surfaced in Python as `RuntimeError`, not a process crash).
2. Setting **`GpuOptions(constant_tensor_sharing=True)`** (which `LiteRT-LM` enables at [`litert_compiled_model_executor_utils.cc#L1299`](https://github.com/google-ai-edge/LiteRT-LM/blob/fc17a81321127fa4c75e377980af1991c6f475a2/runtime/executor/litert_compiled_model_executor_utils.cc#L1299)) **immediately resolves both failures** on the exact same `.tflite` files.

## Environment

- **Hardware:** Apple MacBook Pro M4 Pro (20-core Metal GPU, 48 GB unified memory)
- **OS:** macOS 27.3 (`Darwin 27.3.0 arm64`)
- **Verified `ai-edge-litert` versions (all reproduce identically):**
  - `ai-edge-litert==2.4.1`
  - `ai-edge-litert==2.5.0` (latest stable)
  - `ai-edge-litert-nightly==2.6.0.dev20261221`
- **Export / quantization stack:** `litert-torch==0.11.1`, `litert-quantizer==0.12.0`, `torch==2.14.1`, `numpy==2.5.5`, Python `3.12.16`

## Minimal Self-Contained Reproducer

```bash
# Reproduces on ai-edge-litert 2.4.1 with just the first command; for 2.5.0 add the second
# (litert-torch==0.11.1 constrains ai-edge-litert<2.5.0).
pip install litert-torch==0.11.1 litert-quantizer==0.12.0
pip install --no-deps ai-edge-litert==2.5.0
```

```python
import sys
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
print(f"pytorch_ref: nonzero={np.count_nonzero(ref)}/{ref.size} max_abs={np.abs(ref).max():.6f}")

failures = []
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
                    ok = full_accel and nz == y.size and cos >= min_cos
                    status = "PASS" if ok else "FAIL"
                    print(
                        f"{tag:8s} cts={str(cts):5s} -> [{status}] full_accel={full_accel} "
                        f"nonzero={nz}/{y.size} max_abs(y)={np.abs(y).max():.6f} "
                        f"cos={cos:.6f} max_err={max_err:.6e}"
                    )
                    if not ok:
                        failures.append(f"{tag} cts={cts}: nonzero={nz}/{y.size} cos={cos:.6f}")
                finally:
                    c.close()
            except RuntimeError as exc:
                details = "\n".join(f"    {line}" for line in str(exc).strip().splitlines())
                print(f"{tag:8s} cts={str(cts):5s} -> [FAIL] {type(exc).__name__}:\n{details}")
                failures.append(f"{tag} cts={cts}: RuntimeError")

print(f"\nSummary: {len(failures)} failure(s): {failures}")
sys.exit(1 if failures else 0)
```

### Verified Output (Apple M4 Pro; reproduces identically on `2.4.1`, `2.5.0`, and `2.6.0.dev20261221`)

```text
pytorch_ref: nonzero=512/512 max_abs=0.106885
fp32     cts=False -> [PASS] full_accel=True nonzero=512/512 max_abs(y)=0.106885 cos=1.000000 max_err=2.048910e-08
fp32     cts=True  -> [PASS] full_accel=True nonzero=512/512 max_abs(y)=0.106885 cos=1.000000 max_err=2.048910e-08
int8_ch  cts=False -> [FAIL] full_accel=True nonzero=0/512 max_abs(y)=0.000000 cos=0.000000 max_err=1.068850e-01
int8_ch  cts=True  -> [PASS] full_accel=True nonzero=512/512 max_abs(y)=0.107250 cos=0.999954 max_err=9.543709e-04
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
int4_b32 cts=False -> [FAIL] RuntimeError:
    ERROR: [./litert/cc/litert_compiled_model.h:2090]
    └ Failed to modify graph with delegate
int4_b32 cts=True  -> [PASS] full_accel=True nonzero=512/512 max_abs(y)=0.104211 cos=0.986708 max_err=1.707372e-02

Summary: 2 failure(s): ['int8_ch cts=False: nonzero=0/512 cos=0.000000', 'int4_b32 cts=False: RuntimeError']
```

*(We also tested `d=256, h=256` with `int4` channelwise, blockwise-32, and blockwise-128 on both stable and nightly wheels: all three fail delegate compilation with `constant_tensor_sharing=False` and pass with `constant_tensor_sharing=True`.)*

### Summary Table (Minimal Synthetic Reproducer)

| MoE Quantization | `constant_tensor_sharing=False` (default) | `constant_tensor_sharing=True` |
| :--- | :--- | :--- |
| `fp32` (control) | **PASS** (`512/512` nonzero, `cos = 1.000000`) | **PASS** (`512/512` nonzero, `cos = 1.000000`) |
| `int8` channelwise | **Silent corruption: exact all-zeros** (`0/512` nonzero, `is_fully_accelerated == True`) | **PASS** (`512/512` nonzero, `cos = 0.999954`) |
| `int4` blockwise-32 (and `d=h=256` ch / b32 / b128) | **Delegate compilation error** (`NOT_FOUND` with empty `descriptor=`) | **PASS** (`512/512` nonzero, `cos = 0.986708` on b32) |

*(Additional real-model observation, not covered by the minimal script above: on a separate 64-expert / top-6 sparse MoE decoder layer (`d=1280, h=896`), `constant_tensor_sharing=False` showed the same silent all-zeros for INT8 and compile error for INT4, whereas `constant_tensor_sharing=True` achieved `cos = 0.999929` for INT8 and `0.996223–0.998230` across INT4 channelwise / b128 / b32.)*

## Likely Root Cause (Source Inspection at `f9c19c65`)

In [`ml_drift_delegate/delegate/composite/moe_experts_parser.cc#L543-L563`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/delegate/composite/moe_experts_parser.cc#L543-L563), `AddQuantizedConstInputPreserveShape` (called for all three expert weight matrices at [`#L885-L897`](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/delegate/composite/moe_experts_parser.cc#L885-L897)) creates the graph `Value` and adds it as a node consumer, but only binds tensor data inside `if (share.IsShared())` with **no `else` branch**:

```cpp
  const ObjectReader::ConstantInputSharingInfo share =
      reader->GetSharingInfoByNodeInputIndex(node_input_index);
  if (share.IsShared()) {
    reader->SetSharedTensor(input->id, share.PreferredId(),
                            reader->GetTensorId(node_input_index),
                            /*dequant_forced=*/false,
                            /*layout=*/std::nullopt);
  }
```

By contrast, the sibling helper [`AddBlockScaleConstInput` (`moe_experts_parser.cc#L580-L607`)](https://github.com/google-ai-edge/LiteRT/blob/f9c19c65a397131bc688452eb20e307de9a30b4c/ml_drift_delegate/delegate/composite/moe_experts_parser.cc#L580-L607) explicitly handles `!share.IsShared()` by reading the tensor and calling `AddConstInput(...)`.

When `constant_tensor_sharing=False`, `share.IsShared()` is false, leaving the quantized expert weight inputs unbound — which plausibly explains both the silent all-zero INT8 outputs and the empty `descriptor=` failure in the wheel's runtime trace (`merge_nodes.cc:668`, internal path).

*(Related PRs checked: `#12606` addresses multi-consumer shared weights and MoE block scales when sharing is active, and open PR `#10175` covers blockwise MoE on GPU; neither addresses the `constant_tensor_sharing=False` path.)*

## Expected Behavior & Suggested Fix

1. **Preferred:** Implement the missing non-shared constant fallback in `AddQuantizedConstInputPreserveShape` (mirroring `AddBlockScaleConstInput`) so quantized `CUSTOM "moe"` produces accurate results under the default `GpuOptions()`.
2. **Minimum safety fix:** If non-shared quantized `CUSTOM "moe"` is intentionally unsupported, reject it explicitly in `MoeExpertsOperationParser::IsSupported` with a clear diagnostic rather than silently returning all-zero tensors for INT8.

## Workaround

Enable `GpuOptions(constant_tensor_sharing=True)` when compiling quantized `CUSTOM "moe"` models directly with `ai_edge_litert.CompiledModel`.
