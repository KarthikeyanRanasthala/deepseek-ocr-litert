"""LiteRT export, quantization, FlatBuffer inspection, and CPU/GPU execution harness."""

from __future__ import annotations

import collections
import dataclasses
import time
from pathlib import Path
from typing import Any

import litert_torch
import numpy as np
import torch
from ai_edge_litert import compiled_model as cm
from flatbuffers import flexbuffers
from litert_lm_builder import tflite_schema_py_generated as tfl
from litert_quantizer import qtyping
from litert_quantizer import quantizer as quantizer_lib
from litert_quantizer import recipe as recipe_lib
from litert_quantizer import recipe_manager

from deepseek_ocr_litert.parity import get_macos_memory_snapshot

BUILTIN_OP_NAMES = {v: k for k, v in vars(tfl.BuiltinOperator).items() if not k.startswith("_")}
TENSOR_TYPE_NAMES = {v: k for k, v in vars(tfl.TensorType).items() if not k.startswith("_")}
QUANT_DETAILS_NAMES = {v: k for k, v in vars(tfl.QuantizationDetails).items() if not k.startswith("_")}


def export_module_to_tflite(
    module: torch.nn.Module,
    sample_inputs: tuple[torch.Tensor, ...],
    output_path: Path,
) -> Path:
    """Exports a single-signature PyTorch module to `.tflite` via litert-torch Converter V1."""
    module.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    edge_model = litert_torch.convert(module, sample_inputs)
    edge_model.export(str(output_path))
    return output_path


def inspect_tflite_graph(tflite_path: Path) -> dict[str, Any]:
    """Inspects operators, CUSTOM 'moe' FlexBuffers metadata, and tensor quantization in a .tflite file."""
    data = tflite_path.read_bytes()
    model = tfl.Model.GetRootAs(data, 0)
    opcodes: list[tuple[str, str]] = []
    for i in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(i)
        bc = oc.BuiltinCode() or oc.DeprecatedBuiltinCode()
        bname = BUILTIN_OP_NAMES.get(bc, f"OP_{bc}")
        cname = oc.CustomCode().decode("utf-8", errors="replace") if oc.CustomCode() else ""
        opcodes.append((bname, cname))

    op_counts: collections.Counter[str] = collections.Counter()
    moe_ops: list[dict[str, Any]] = []
    fc_weights: list[dict[str, Any]] = []

    for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        for oi in range(sg.OperatorsLength()):
            op = sg.Operators(oi)
            bname, cname = opcodes[op.OpcodeIndex()]
            full = f"{bname}({cname})" if cname else bname
            op_counts[full] += 1

            if bname == "CUSTOM" and cname == "moe":
                opts = None
                if op.CustomOptionsLength() > 0:
                    raw_opts = bytes(op.CustomOptionsAsNumpy().tobytes())
                    opts = flexbuffers.Loads(raw_opts)
                in_descs = []
                for ii in range(op.InputsLength()):
                    ti = op.Inputs(ii)
                    if ti < 0:
                        in_descs.append({"index": ii, "optional": True})
                        continue
                    t = sg.Tensors(ti)
                    shape = [t.Shape(d) for d in range(t.ShapeLength())]
                    tname = TENSOR_TYPE_NAMES.get(t.Type(), str(t.Type()))
                    q = t.Quantization()
                    qdesc = "none"
                    if q is not None:
                        qdt = QUANT_DETAILS_NAMES.get(q.DetailsType(), str(q.DetailsType()))
                        if q.DetailsType() == tfl.QuantizationDetails.BlockwiseQuantization:
                            bq = tfl.BlockwiseQuantization()
                            bq.Init(q.Details().Bytes, q.Details().Pos)
                            qdesc = f"Blockwise(bs={bq.BlockSize()},qdim={q.QuantizedDimension()})"
                        elif qdt != "NONE":
                            qdesc = f"{qdt}(qdim={q.QuantizedDimension()})"
                        elif q.ScaleLength() > 0:
                            qdesc = f"Affine(n_scales={q.ScaleLength()},qdim={q.QuantizedDimension()})"
                    in_descs.append(
                        {
                            "index": ii,
                            "dtype": tname,
                            "shape": shape,
                            "quant": qdesc,
                            "name": t.Name().decode("utf-8", errors="replace") if t.Name() else "",
                        }
                    )
                moe_ops.append({"subgraph": sg_idx, "op_index": oi, "options": opts, "inputs": in_descs})
            elif bname == "FULLY_CONNECTED" and op.InputsLength() >= 2:
                w = sg.Tensors(op.Inputs(1))
                shape = [w.Shape(d) for d in range(w.ShapeLength())]
                tname = TENSOR_TYPE_NAMES.get(w.Type(), str(w.Type()))
                wname = w.Name().decode("utf-8", errors="replace") if w.Name() else ""
                fc_weights.append({"subgraph": sg_idx, "dtype": tname, "shape": shape, "name": wname})

    return {
        "path": str(tflite_path),
        "size_bytes": tflite_path.stat().st_size,
        "num_subgraphs": model.SubgraphsLength(),
        "operator_counts": dict(op_counts.most_common()),
        "moe_op_count": len(moe_ops),
        "moe_ops": moe_ops,
        "fc_weights": fc_weights,
    }


def build_moe_quantization_recipe(
    *,
    moe_bits: int,
    moe_granularity: qtyping.QuantGranularity = qtyping.QuantGranularity.CHANNELWISE,
    dense_bits: int = 8,
    dense_granularity: qtyping.QuantGranularity = qtyping.QuantGranularity.CHANNELWISE,
    keep_router_fp32: bool = True,
    router_regex: str = r".*router.*",
) -> list[dict[str, Any]]:
    """Constructs a litert-quantizer recipe with independent MoE/dense precision and FP32 router."""
    rm = recipe_manager.RecipeManager()
    rm.add_dynamic_config(
        regex=".*",
        operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
        num_bits=dense_bits,
        granularity=dense_granularity,
    )
    rm.add_quantization_config(
        regex=".*",
        operation_name=recipe_lib.TFLOperationName.CUSTOM_OP,
        op_config=qtyping.OpQuantizationConfig(
            weight_tensor_config=qtyping.TensorQuantizationConfig(
                num_bits=moe_bits,
                symmetric=True,
                granularity=moe_granularity,
                quantized_dimensions=(0, 1),
            ),
            compute_precision=qtyping.ComputePrecision.INTEGER,
            explicit_dequantize=False,
        ),
    )
    if keep_router_fp32:
        rm.add_quantization_config(
            regex=router_regex,
            operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
            algorithm_key=recipe_lib.AlgorithmName.NO_QUANTIZE,
            op_config=qtyping.OpQuantizationConfig(),
        )
    return rm.get_quantization_recipe()


def build_dense_moe_quantization_recipe(
    *,
    expert_bits: int,
    expert_granularity: qtyping.QuantGranularity = qtyping.QuantGranularity.CHANNELWISE,
    dense_bits: int = 8,
    keep_router_fp32: bool = True,
) -> list[dict[str, Any]]:
    """Recipe for DenseAllExpertsMoE (experts_gate_up / experts_down vs shared / router)."""
    rm = recipe_manager.RecipeManager()
    rm.add_dynamic_config(
        regex=".*",
        operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
        num_bits=dense_bits,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
    )
    rm.add_dynamic_config(
        regex=r".*experts_(gate_up|down).*",
        operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
        num_bits=expert_bits,
        granularity=expert_granularity,
    )
    if keep_router_fp32:
        rm.add_quantization_config(
            regex=r".*router.*",
            operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
            algorithm_key=recipe_lib.AlgorithmName.NO_QUANTIZE,
            op_config=qtyping.OpQuantizationConfig(),
        )
    return rm.get_quantization_recipe()


def quantize_tflite(src_path: Path, dst_path: Path, recipe: list[dict[str, Any]]) -> Path:
    """Runs litert-quantizer on `src_path` with `recipe` and writes `dst_path`."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    qt = quantizer_lib.Quantizer(str(src_path))
    qt.load_quantization_recipe(recipe)
    qt.quantize().export_model(str(dst_path), overwrite=True)
    return dst_path


@dataclasses.dataclass
class CompiledRunResult:
    outputs: list[np.ndarray]
    is_fully_accelerated: bool
    init_s: float
    latency_ms_median: float
    latency_ms_mean: float
    latency_ms_p95: float
    memory: dict[str, float]


def run_compiled_model(
    tflite_path: Path,
    inputs: list[np.ndarray],
    *,
    backend: str = "gpu",
    enforce_f32: bool = True,
    constant_tensor_sharing: bool = True,
    cpu_threads: int = 4,
    warmup: int = 3,
    iters: int = 20,
    signature_index: int = 0,
) -> CompiledRunResult:
    """Compiles and runs a `.tflite` file via ai_edge_litert.CompiledModel on CPU or GPU."""
    t0 = time.perf_counter()
    if backend == "gpu":
        opts = cm.Options(
            hardware_accelerators=cm.HardwareAccelerator.GPU,
            gpu_options=cm.GpuOptions(
                enforce_f32=enforce_f32,
                constant_tensor_sharing=constant_tensor_sharing,
            ),
        )
        compiled = cm.CompiledModel.from_file(str(tflite_path), options=opts)
    elif backend == "cpu":
        opts = cm.Options(
            hardware_accelerators=cm.HardwareAccelerator.CPU,
            cpu_options=cm.CpuOptions(num_threads=cpu_threads),
        )
        compiled = cm.CompiledModel.from_file(str(tflite_path), options=opts)
    else:
        raise ValueError(f"Unsupported backend: {backend}")
    init_s = time.perf_counter() - t0

    sig_key = list(compiled.get_signature_list().keys())[signature_index]
    fully_accel = bool(compiled.is_fully_accelerated())
    in_bufs = compiled.create_input_buffers(signature_index)
    out_bufs = compiled.create_output_buffers(signature_index)
    out_details = list(compiled.get_output_tensor_details(sig_key).values())

    for buf, arr in zip(in_bufs, inputs):
        buf.write(np.ascontiguousarray(arr))

    # Warmup
    for _ in range(warmup):
        compiled.run_by_index(signature_index, in_bufs, out_bufs)

    # Timed iterations
    times_ms: list[float] = []
    for _ in range(iters):
        t_s = time.perf_counter()
        compiled.run_by_index(signature_index, in_bufs, out_bufs)
        times_ms.append((time.perf_counter() - t_s) * 1000.0)

    outputs: list[np.ndarray] = []
    for buf, detail in zip(out_bufs, out_details):
        shape = tuple(detail["shape"])
        dtype = np.dtype(detail["dtype"])
        n_elem = int(np.prod(shape))
        outputs.append(buf.read(n_elem, dtype).reshape(shape))

    mem = get_macos_memory_snapshot()
    compiled.close()

    arr_t = np.asarray(times_ms, dtype=np.float64)
    return CompiledRunResult(
        outputs=outputs,
        is_fully_accelerated=fully_accel,
        init_s=round(init_s, 4),
        latency_ms_median=float(np.median(arr_t)) if arr_t.size else 0.0,
        latency_ms_mean=float(np.mean(arr_t)) if arr_t.size else 0.0,
        latency_ms_p95=float(np.percentile(arr_t, 95)) if arr_t.size else 0.0,
        memory=mem,
    )
