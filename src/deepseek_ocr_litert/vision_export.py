"""Standalone export, FP16 quantization, constant compression, and FlatBuffer scheduling
for the DeepEncoder vision pipeline, GPU-native vision adapter, INT8 embedder, and
LiteRT-LM `LlmMetadataProto` directly from `baidu/Unlimited-SVG`.
"""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

import litert_torch
import numpy as np
import torch
from litert_lm_builder import externalize_tflite_flatbuffer as ext_mod
from litert_lm_builder import tflite_schema_py_generated as tfl_s
from litert_lm_builder.runtime.proto import llm_metadata_pb2, sampler_params_pb2
from litert_quantizer import model_modifier as mm_mod
from litert_quantizer import qtyping
from litert_quantizer import recipe as recipe_lib
from litert_quantizer import recipe_manager
from litert_quantizer.utils import tfl_flatbuffer_utils as tfu

from deepseek_ocr_litert.config import DeepEncoderV2Config
from deepseek_ocr_litert.litert_runner import quantize_tflite
from deepseek_ocr_litert.vision_encoder import (
    DeepEncoderVisionAdapter,
    DeepEncoderVisionEncoder,
    UnlimitedSVGEmbedder,
)
from deepseek_ocr_litert.vision_encoder_v2 import (
    DeepEncoderV2VisionAdapter,
    DeepEncoderV2VisionEncoder,
)


def build_vision_fp16_weight_recipe() -> list[dict[str, Any]]:
    """Weight-only FLOAT16 casting for FULLY_CONNECTED and CONV_2D."""
    rm = recipe_manager.RecipeManager()
    for op_name in (recipe_lib.TFLOperationName.FULLY_CONNECTED, recipe_lib.TFLOperationName.CONV_2D):
        rm.add_weight_only_config(
            regex=".*",
            operation_name=op_name,
            num_bits=16,
            granularity=qtyping.QuantGranularity.CHANNELWISE,
            algorithm_key=recipe_lib.AlgorithmName.FLOAT_CASTING,
        )
    return rm.get_quantization_recipe()


def build_embedder_recipe(quant: str = "int8_ch") -> list[dict[str, Any]]:
    """Dynamic quantization recipe for `tf_lite_embedder` (`EMBEDDING_LOOKUP`).

    Supported presets:
      - `int8_ch`  : INT8 channelwise (`157.81 MiB`, desktop default)
      - `int4_b32` : INT4 blockwise-32 (`78.91 MiB` weights + `4.93 MiB` scales, `< 128 MiB` mobile/WebGPU)
      - `int4_ch`  : INT4 channelwise (`78.91 MiB` weights, `< 128 MiB`)
    """
    specs = {
        "int8_ch": (8, qtyping.QuantGranularity.CHANNELWISE),
        "int4_b32": (4, qtyping.QuantGranularity.BLOCKWISE_32),
        "int4_ch": (4, qtyping.QuantGranularity.CHANNELWISE),
    }
    if quant not in specs:
        raise ValueError(f"Unsupported embedder quant {quant!r}; expected one of {sorted(specs)}")
    num_bits, granularity = specs[quant]
    rm = recipe_manager.RecipeManager()
    rm.add_dynamic_config(
        regex=".*",
        operation_name=recipe_lib.TFLOperationName.EMBEDDING_LOOKUP,
        num_bits=num_bits,
        granularity=granularity,
    )
    return rm.get_quantization_recipe()


def build_embedder_int8_recipe() -> list[dict[str, Any]]:
    """Dynamic INT8 channelwise quantization for `tf_lite_embedder` (`EMBEDDING_LOOKUP`)."""
    return build_embedder_recipe("int8_ch")


def _get_or_add_builtin_opcode(model, builtin_code: int) -> int:
    for idx, oc in enumerate(model.operatorCodes or []):
        code = oc.builtinCode or oc.deprecatedBuiltinCode
        if code == builtin_code:
            return idx
    oc = tfl_s.OperatorCodeT()
    oc.builtinCode = builtin_code
    oc.deprecatedBuiltinCode = builtin_code if builtin_code < 127 else 127
    oc.version = 1
    model.operatorCodes.append(oc)
    return len(model.operatorCodes) - 1


_FP16_DEQUANT_ALLOWED_CONSUMERS = frozenset(
    {
        tfl_s.BuiltinOperator.ADD,
        tfl_s.BuiltinOperator.SUB,
        tfl_s.BuiltinOperator.MUL,
    }
)

_FP16_DEQUANT_ALLOWED_CONSUMERS_V1 = frozenset(
    {
        tfl_s.BuiltinOperator.ADD,
        tfl_s.BuiltinOperator.SUB,
        tfl_s.BuiltinOperator.MUL,
        tfl_s.BuiltinOperator.BATCH_MATMUL,
    }
)


def compress_large_fp32_constants_to_fp16_dequant(
    src_tflite: Path,
    dst_tflite: Path,
    *,
    min_bytes: int = 1_000_000,
    allowed_consumers: frozenset[int] = _FP16_DEQUANT_ALLOWED_CONSUMERS,
) -> dict[str, Any]:
    """Converts large inline FP32 constant tensors (e.g. interpolated pos_embed) to FLOAT16 + DEQUANTIZE.

    Restricted strictly to constants whose consumers are ALL in `allowed_consumers` (default
    elementwise `ADD`, `SUB`, `MUL`; DeepEncoder v1 also enables `BATCH_MATMUL` for the 8
    `[128, 128, 64]` SAM global rel-pos tables, saving 16.78 MB) so `EMBEDDING_LOOKUP`,
    `CONV_2D`, `FULLY_CONNECTED`, or `CUSTOM` weights are never altered.
    Also verifies that every converted FP16 value is finite before serializing.

    Unlike `CAST(const_fp16)` (which ML Drift GPU rejects because `CAST` requires a runtime input),
    `DEQUANTIZE(const_fp16)` is natively supported and folded by ML Drift Metal & WebGPU delegates,
    cutting `sam_patch.pos_embed` (`50.33 MB -> 25.17 MB`), `SAMGlobalBlock` rel-pos tables
    (`33.55 MB -> 16.78 MB`), and `clip.pos_embed` (`4.20 MB -> 2.10 MB`).
    """
    model = tfu.read_model(tfu.get_model_content(str(src_tflite)))
    deq_oc = _get_or_add_builtin_opcode(model, tfl_s.BuiltinOperator.DEQUANTIZE)
    converted: list[dict[str, Any]] = []

    def _op_builtin_code(op) -> int:
        oc = model.operatorCodes[int(op.opcodeIndex)]
        if oc.customCode:
            return -1
        return int(oc.builtinCode or oc.deprecatedBuiltinCode)

    for sg in model.subgraphs or []:
        # Precompute ALL consumer opcodes for every tensor so we never convert constants
        # consumed by non-elementwise ops (e.g., EMBEDDING_LOOKUP, CONV_2D, CUSTOM).
        consumers_by_tensor: dict[int, list[int]] = collections.defaultdict(list)
        for op in sg.operators or []:
            bc = _op_builtin_code(op)
            for ti in op.inputs or []:
                ti_int = int(ti)
                if ti_int >= 0:
                    consumers_by_tensor[ti_int].append(bc)
        sg_outputs = {int(ti) for ti in (sg.outputs or []) if int(ti) >= 0}

        # Map constant tensor -> consumers so each eligible constant is dequantized once right before first use.
        seen_const: set[int] = set()
        new_ops = []
        for op in sg.operators or []:
            for ti in op.inputs or []:
                ti = int(ti)
                if ti < 0 or ti in seen_const or ti in sg_outputs:
                    continue
                consumers = consumers_by_tensor.get(ti, [])
                if not consumers or not all(bc in allowed_consumers for bc in consumers):
                    continue
                t = sg.tensors[ti]
                if t.type != tfl_s.TensorType.FLOAT32 or t.buffer <= 0:
                    continue
                data = tfu.get_tensor_data(t, model.buffers)
                if data is None or data.nbytes < min_bytes:
                    continue
                base_name = (
                    t.name.decode("utf-8", errors="replace")
                    if isinstance(t.name, (bytes, bytearray))
                    else str(t.name or f"const_{ti}")
                )
                raw_f32 = np.frombuffer(data.tobytes(), dtype=np.float32)
                with np.errstate(over="ignore", invalid="ignore"):
                    fp16_arr = raw_f32.astype(np.float16)
                if not np.isfinite(fp16_arr).all():
                    raise ValueError(
                        f"FP16 conversion produced non-finite values for constant tensor {base_name!r} "
                        f"(f32 finite={bool(np.isfinite(raw_f32).all())}, max_abs={float(np.nanmax(np.abs(raw_f32))):.3e})."
                    )
                seen_const.add(ti)
                fp16_u8 = fp16_arr.view(np.uint8).copy()

                # Free old FP32 buffer payload (check no other tensor shares it)
                old_buf_idx = int(t.buffer)
                shared_elsewhere = any(
                    (ot is not t and int(ot.buffer) == old_buf_idx)
                    for osg in model.subgraphs
                    for ot in osg.tensors
                )
                if not shared_elsewhere:
                    model.buffers[old_buf_idx].data = None
                    model.buffers[old_buf_idx].offset = 0
                    model.buffers[old_buf_idx].size = 0

                b_new = tfl_s.BufferT()
                b_new.data = fp16_u8
                model.buffers.append(b_new)
                fp16_buf_idx = len(model.buffers) - 1

                t_fp16 = tfl_s.TensorT()
                t_fp16.shape = list(t.shape)
                t_fp16.type = tfl_s.TensorType.FLOAT16
                t_fp16.buffer = fp16_buf_idx
                t_fp16.name = f"{base_name}_fp16".encode("utf-8")
                sg.tensors.append(t_fp16)
                fp16_ti = len(sg.tensors) - 1

                # Original tensor becomes the runtime FP32 output of DEQUANTIZE
                t.buffer = 0

                deq_op = tfl_s.OperatorT()
                deq_op.opcodeIndex = deq_oc
                deq_op.inputs = [fp16_ti]
                deq_op.outputs = [ti]
                new_ops.append(deq_op)
                converted.append(
                    {
                        "name": base_name,
                        "shape": list(t.shape),
                        "old_bytes": int(data.nbytes),
                        "new_bytes": int(fp16_u8.nbytes),
                    }
                )
            new_ops.append(op)
        sg.operators = new_ops

    dst_tflite.parent.mkdir(parents=True, exist_ok=True)
    modifier = mm_mod.ModelModifier(model)
    modifier._serialize_model(model, mm_mod._PackedBufferData(model), serialize_to_path=str(dst_tflite))
    return {
        "converted_count": len(converted),
        "saved_bytes": sum(c["old_bytes"] - c["new_bytes"] for c in converted),
        "converted": converted,
        "dst_size_bytes": dst_tflite.stat().st_size,
    }


def schedule_ops_dfs_low_memory(src_tflite: Path, dst_tflite: Path) -> dict[str, Any]:
    """Reorders subgraph operators using a post-order DFS from outputs to minimize live peak memory.

    Prevents breadth-first scheduling of independent attention query chunks (which can otherwise
    keep all chunks' score matrices live simultaneously). Preserves exact data dependencies.
    """
    model = tfu.read_model(tfu.get_model_content(str(src_tflite)))
    moved_ops = 0

    for sg in model.subgraphs or []:
        ops = list(sg.operators or [])
        n_ops = len(ops)
        if n_ops <= 2:
            continue
        producer: dict[int, int] = {}
        for oi, op in enumerate(ops):
            for ti in op.outputs or []:
                if int(ti) >= 0:
                    producer[int(ti)] = oi

        # Build dependency list (preserving original input order so chunk 0 completes before chunk 1!)
        deps: list[list[int]] = [[] for _ in range(n_ops)]
        for oi, op in enumerate(ops):
            seen_d: set[int] = set()
            for ti in op.inputs or []:
                ti = int(ti)
                if ti in producer:
                    p_oi = producer[ti]
                    if p_oi != oi and p_oi not in seen_d:
                        seen_d.add(p_oi)
                        deps[oi].append(p_oi)

        # Iterative post-order DFS from subgraph outputs (plus any unvisited ops in original order)
        visited = [False] * n_ops
        order: list[int] = []

        roots = [producer[int(ti)] for ti in (sg.outputs or []) if int(ti) in producer]
        roots.extend(range(n_ops))

        for root in roots:
            if visited[root]:
                continue
            stack: list[tuple[int, int]] = [(root, 0)]
            visited[root] = True
            while stack:
                node, child_idx = stack[-1]
                node_deps = deps[node]
                if child_idx < len(node_deps):
                    stack[-1] = (node, child_idx + 1)
                    nxt = node_deps[child_idx]
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append((nxt, 0))
                else:
                    stack.pop()
                    order.append(node)

        assert len(order) == n_ops
        if order != list(range(n_ops)):
            moved_ops += sum(1 for a, b in zip(order, range(n_ops)) if a != b)
            sg.operators = [ops[i] for i in order]

    dst_tflite.parent.mkdir(parents=True, exist_ok=True)
    modifier = mm_mod.ModelModifier(model)
    modifier._serialize_model(model, mm_mod._PackedBufferData(model), serialize_to_path=str(dst_tflite))
    return {"moved_ops": moved_ops, "dst_size_bytes": dst_tflite.stat().st_size}


def export_vision_encoder_standalone(
    safetensors_path: Path,
    out_tflite: Path,
    work_dir: Path,
    *,
    image_size: int = 2048,
    global_chunk_h: int = 8,
    pv_tiles: int = 128,
    use_clip_sdpa: bool = True,
    weight_precision: str = "fp16",
    compress_pos_embed: bool = True,
    dfs_schedule: bool = True,
) -> dict[str, Any]:
    """Exports `tf_lite_vision_encoder` directly from `baidu/Unlimited-SVG` safetensors."""
    enc = DeepEncoderVisionEncoder(
        image_size=image_size,
        global_chunk_h=global_chunk_h,
        use_clip_sdpa=use_clip_sdpa,
        pv_tiles=pv_tiles,
        compact_rel_pos=True,
        fp16_pos_embed=False,
    ).eval()
    enc.load_from_safetensors(safetensors_path)

    sample = torch.zeros((1, image_size, image_size, 3), dtype=torch.float32)
    raw_p = work_dir / "vision_raw_fp32.tflite"
    edge = litert_torch.signature(
        "serving_default",
        enc,
        sample_kwargs={"images": sample},
    ).convert()
    edge.export(str(raw_p))
    del enc, edge

    cur_p = raw_p
    info: dict[str, Any] = {"raw_fp32_bytes": raw_p.stat().st_size}

    if weight_precision == "fp16":
        q_p = work_dir / "vision_w_fp16.tflite"
        quantize_tflite(cur_p, q_p, build_vision_fp16_weight_recipe())
        info["after_float_casting_bytes"] = q_p.stat().st_size
        cur_p = q_p
        if compress_pos_embed:
            c_p = work_dir / "vision_w_fp16_pos16.tflite"
            c_info = compress_large_fp32_constants_to_fp16_dequant(
                cur_p,
                c_p,
                min_bytes=1_000_000,
                allowed_consumers=_FP16_DEQUANT_ALLOWED_CONSUMERS_V1,
            )
            if image_size == 2048 and c_info["converted_count"] != 10:
                raise RuntimeError(
                    f"Expected 10 compressed FP32 constants in 2048px DeepEncoder v1 "
                    f"(2 pos_embed ADD + 8 SAM global rel-pos BATCH_MATMUL), got {c_info['converted_count']}."
                )
            info["pos_embed_compression"] = c_info
            cur_p = c_p
    elif weight_precision != "fp32":
        raise ValueError(f"Unsupported vision weight_precision: {weight_precision}")

    if dfs_schedule:
        s_info = schedule_ops_dfs_low_memory(cur_p, out_tflite)
        info["dfs_schedule"] = s_info
    else:
        out_tflite.parent.mkdir(parents=True, exist_ok=True)
        out_tflite.write_bytes(cur_p.read_bytes())

    info["final_bytes"] = out_tflite.stat().st_size
    return info


def export_vision_adapter_standalone(
    safetensors_path: Path,
    out_tflite: Path,
    *,
    grid_size: int = 32,
    hidden_size: int = 1280,
) -> dict[str, Any]:
    """Exports GPU-native `tf_lite_vision_adapter` (`[1, 1024, 1280] -> [1, 1057, 1280]`, zero BROADCAST_TO)."""
    adp = DeepEncoderVisionAdapter(grid_size=grid_size, hidden_size=hidden_size).eval()
    adp.load_from_safetensors(safetensors_path)
    sample = torch.zeros((1, grid_size * grid_size, hidden_size), dtype=torch.float32)
    out_tflite.parent.mkdir(parents=True, exist_ok=True)
    edge = litert_torch.convert(adp, (sample,))
    edge.export(str(out_tflite))
    return {"final_bytes": out_tflite.stat().st_size}


def export_vision_encoder_v2_standalone(
    safetensors_path: Path,
    out_tflite: Path,
    work_dir: Path,
    *,
    image_size: int = 1024,
    global_chunk_h: int = 8,
    pv_tiles: int = 16,
    sam_var_scale: float = 1.0,
    qwen2_adaptive_fp16: bool = True,
    qwen2_var_scale: float | None = None,
    weight_precision: str = "fp16",
    compress_pos_embed: bool = True,
    dfs_schedule: bool = True,
) -> dict[str, Any]:
    """Exports DeepEncoderV2 (`SAM ViT-B` + `Qwen2-0.5B` + `896->1280` projector) directly from safetensors."""
    vcfg = DeepEncoderV2Config(image_size=image_size)
    enc = DeepEncoderV2VisionEncoder(
        vcfg,
        global_chunk_h=global_chunk_h,
        pv_tiles=pv_tiles,
        sam_var_scale=sam_var_scale,
        qwen2_var_scale=qwen2_var_scale,
        qwen2_adaptive_fp16=qwen2_adaptive_fp16,
        compact_rel_pos=True,
        fp16_pos_embed=False,
    ).eval()
    enc.load_from_safetensors(safetensors_path)

    sample = torch.zeros((1, image_size, image_size, 3), dtype=torch.float32)
    raw_p = work_dir / "vision_v2_raw_fp32.tflite"
    edge = litert_torch.signature(
        "serving_default",
        enc,
        sample_kwargs={"images": sample},
    ).convert()
    edge.export(str(raw_p))
    del enc, edge

    cur_p = raw_p
    info: dict[str, Any] = {
        "raw_fp32_bytes": raw_p.stat().st_size,
        "image_size": image_size,
        "sam_var_scale": sam_var_scale,
        "qwen2_adaptive_fp16": qwen2_adaptive_fp16 and qwen2_var_scale is None,
        "qwen2_var_scale": qwen2_var_scale,
    }

    if weight_precision == "fp16":
        q_p = work_dir / "vision_v2_w_fp16.tflite"
        quantize_tflite(cur_p, q_p, build_vision_fp16_weight_recipe())
        info["after_float_casting_bytes"] = q_p.stat().st_size
        cur_p = q_p
        if compress_pos_embed:
            c_p = work_dir / "vision_v2_w_fp16_pos16.tflite"
            c_info = compress_large_fp32_constants_to_fp16_dequant(cur_p, c_p, min_bytes=1_000_000)
            info["pos_embed_compression"] = c_info
            cur_p = c_p
    elif weight_precision != "fp32":
        raise ValueError(f"Unsupported vision weight_precision: {weight_precision}")

    if dfs_schedule:
        s_info = schedule_ops_dfs_low_memory(cur_p, out_tflite)
        info["dfs_schedule"] = s_info
    else:
        out_tflite.parent.mkdir(parents=True, exist_ok=True)
        out_tflite.write_bytes(cur_p.read_bytes())

    info["final_bytes"] = out_tflite.stat().st_size
    return info


def export_vision_adapter_v2_standalone(
    safetensors_path: Path,
    out_tflite: Path,
    *,
    num_queries: int = 256,
    hidden_size: int = 1280,
) -> dict[str, Any]:
    """Exports GPU-native DeepEncoderV2 `tf_lite_vision_adapter` (`[1, 256, 1280] -> [1, 257, 1280]`)."""
    adp = DeepEncoderV2VisionAdapter(num_queries=num_queries, hidden_size=hidden_size).eval()
    adp.load_from_safetensors(safetensors_path)
    sample = torch.zeros((1, num_queries, hidden_size), dtype=torch.float32)
    out_tflite.parent.mkdir(parents=True, exist_ok=True)
    edge = litert_torch.convert(adp, (sample,))
    edge.export(str(out_tflite))
    return {"final_bytes": out_tflite.stat().st_size}


def export_embedder_standalone(
    safetensors_path: Path,
    out_dir: Path,
    *,
    vocab_size: int = 129280,
    hidden_size: int = 1280,
    quant: str = "int8_ch",
    externalize: bool = True,
) -> tuple[Path, Path | None, dict[str, Any]]:
    """Exports quantized `tf_lite_embedder` (inline or externalized) directly from safetensors."""
    out_dir.mkdir(parents=True, exist_ok=True)
    emb = UnlimitedSVGEmbedder(vocab_size=vocab_size, hidden_size=hidden_size).eval()
    emb.load_from_safetensors(safetensors_path)
    raw_p = out_dir / "embedder_fp32.tflite"
    q_p = out_dir / f"embedder_{quant}.tflite"

    class _EmbedWrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, token_ids: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"embeddings": self.m(token_ids)}

    edge = litert_torch.signature(
        "embedder",
        _EmbedWrap(emb).eval(),
        sample_kwargs={"token_ids": torch.zeros((1, 1), dtype=torch.int32)},
    ).convert()
    edge.export(str(raw_p))
    del emb, edge

    quantize_tflite(raw_p, q_p, build_embedder_recipe(quant))
    raw_p.unlink(missing_ok=True)

    if not externalize:
        return q_p, None, {"quant": quant, "model_bytes": q_p.stat().st_size, "weights_bytes": 0}

    ext_dir = out_dir / "ext"
    ext_mod.externalize(
        input_model=q_p,
        output_dir=ext_dir,
        group_name="tflite_weights",
        num_elements_threshold=256,
        externalize_moe_weights=False,
    )
    q_p.unlink(missing_ok=True)
    m_p = ext_dir / "model.tflite"
    w_p = ext_dir / "tflite_weights"
    return m_p, w_p, {"quant": quant, "model_bytes": m_p.stat().st_size, "weights_bytes": w_p.stat().st_size}


def build_deepseek_ocr_jinja_template(image_separator: str = "\n") -> str:
    """Builds the LiteRT-LM MiniJinja prompt template for DeepSeek-OCR / Unlimited-SVG.

    Behavior:
    - Plain string ``message['content']`` is passed through verbatim.
    - Structured list ``message['content']`` preserves explicit ``<image_soft_token>``
      placeholders verbatim (100% backwards-compatible with legacy CLI/Web/mobile callers).
    - When a message contains more structured ``{"type": "image"}`` parts than explicit
      ``<image_soft_token>`` occurrences in that message's text parts (e.g. Google AI Edge
      Gallery or standard LiteRT-LM ``Contents.of(Image, Text)`` callers), missing
      ``<image_soft_token>`` placeholders are prepended image-first using ``image_separator``
      (``"\\n"`` for DeepSeek-OCR-2, ``" "`` for Unlimited-SVG) without doubling a leading
      separator (including leading ``\\r\\n`` for the ``\\n`` separator).
    - Uses ``.split(...) | list | length`` so older MiniJinja runtimes (``litert-lm``
      ``0.19.0`` and ``0.20.x``, where ``str.split()`` returns an iterator) render
      identically to ``litert-lm>=0.21.0`` and Python Jinja2.
    """
    if image_separator not in ("\n", " "):
        raise ValueError(f"Unsupported image_separator {image_separator!r}; expected '\\n' or ' '")
    sep_lit = repr(image_separator)
    return (
        "{%- set sep = " + sep_lit + " -%}\n"
        "{%- for message in messages -%}\n"
        "{%- if 'content' in message and message['content'] is string -%}{{ message['content'] }}\n"
        "{%- elif 'content' in message and message['content'] -%}\n"
        "{%- set ns = namespace(images=0, text='') -%}\n"
        "{%- for item in message['content'] -%}\n"
        "{%- if 'type' in item and item['type'] == 'image' -%}{%- set ns.images = ns.images + 1 -%}\n"
        "{%- elif 'type' in item and item['type'] == 'text' and 'text' in item and item['text'] is string -%}"
        "{%- set ns.text = ns.text + item['text'] -%}\n"
        "{%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- set explicit = (ns.text.split('<image_soft_token>') | list | length) - 1 -%}\n"
        "{%- set missing = ns.images - explicit -%}\n"
        "{%- if missing > 0 -%}\n"
        "{%- for _ in range(missing) -%}<image_soft_token>{%- if not loop.last -%}{{ sep }}{%- endif -%}{%- endfor -%}\n"
        "{%- if ns.text and not ns.text.startswith(sep) and not (sep == '\\n' and ns.text.startswith('\\r\\n')) -%}{{ sep }}{%- endif -%}\n"
        "{%- endif -%}\n"
        "{{ ns.text }}\n"
        "{%- endif -%}\n"
        "{%- endfor -%}\n"
    )


def write_deepseek_ocr_llm_metadata(
    out_pb: Path,
    *,
    max_num_tokens: int = 8192,
    image_size: int = 1024,
    bos_token_id: int = 0,
    eos_token_id: int = 1,
    min_runtime_version: str = "0.19.0",
    image_separator: str = "\n",
) -> Path:
    """Writes stock LiteRT-LM `LlmMetadataProto` for the DeepSeek-OCR VLM family."""
    meta = llm_metadata_pb2.LlmMetadata()
    meta.start_token.token_ids.ids.append(bos_token_id)
    stop = meta.stop_tokens.add()
    stop.token_ids.ids.append(eos_token_id)
    # Empty prompt templates (plain prompt pass-through matching DeepSeek-OCR / DeepSeek-OCR-2 / Unlimited-SVG)
    meta.prompt_templates.user.prefix = ""
    meta.prompt_templates.user.suffix = ""
    meta.prompt_templates.model.prefix = ""
    meta.prompt_templates.model.suffix = ""
    meta.prompt_templates.system.prefix = ""
    meta.prompt_templates.system.suffix = ""
    meta.sampler_params.type = sampler_params_pb2.SamplerParameters.GREEDY
    meta.max_num_tokens = int(max_num_tokens)
    meta.llm_model_type.fast_vlm.image_tensor_height = int(image_size)
    meta.llm_model_type.fast_vlm.image_tensor_width = int(image_size)
    meta.jinja_prompt_template = build_deepseek_ocr_jinja_template(image_separator=image_separator)
    meta.supports_thinking = False
    meta.supports_function_calling = False
    meta.min_runtime_version = min_runtime_version

    out_pb.parent.mkdir(parents=True, exist_ok=True)
    out_pb.write_bytes(meta.SerializeToString())
    return out_pb


def write_unlimited_svg_llm_metadata(
    out_pb: Path,
    *,
    max_num_tokens: int = 8192,
    image_size: int = 2048,
    bos_token_id: int = 0,
    eos_token_id: int = 1,
    min_runtime_version: str = "0.19.0",
    image_separator: str = " ",
) -> Path:
    """Writes stock LiteRT-LM `LlmMetadataProto` for Unlimited-SVG / DeepSeek-OCR."""
    return write_deepseek_ocr_llm_metadata(
        out_pb,
        max_num_tokens=max_num_tokens,
        image_size=image_size,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        min_runtime_version=min_runtime_version,
        image_separator=image_separator,
    )
