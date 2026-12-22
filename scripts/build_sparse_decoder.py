#!/usr/bin/env python3
"""Milestone 3: Reproducible full Unlimited-SVG sparse GPU decoder `.litertlm` builder.

Builds a stock-runtime-compatible `.litertlm` artifact with:
- Full 12-layer Unlimited-SVG sparse `CUSTOM "moe"` decoder loaded directly from
  `baidu/Unlimited-SVG/model-00001-of-000001.safetensors` (MIT License, Copyright (c) 2026 Baidu;
  base `deepseek-ai/DeepSeek-OCR`, MIT License, Copyright (c) 2023 DeepSeek).
- 8K context profile (`max_seq_len=8192`, `prefill_1060` + `decode`), FP32 decoder activations
  (`prefer_activation_type: fp32`), FP32 routers, inline constant FP32 NeoX RoPE table.
- Reuses unchanged FP32 vision encoder, vision adapter, INT8 embedder, HF tokenizer, and
  `LlmMetadataProto` from the Milestone 1 baseline to cleanly isolate the sparse decoder delta.

Multi-signature placeholder-grafting pattern adapted from `john-rocky/hf-to-litertlm` (Apache-2.0).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import mmap
import os
import struct
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from flatbuffers import flexbuffers
import litert_torch
from litert_lm_builder import externalize_tflite_flatbuffer as ext_mod
from litert_lm_builder import litertlm_builder
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_builder import tflite_schema_py_generated as tfl
from litert_lm_builder.runtime.proto import llm_metadata_pb2
from litert_quantizer import qtyping
from litert_quantizer import recipe as recipe_lib
from litert_quantizer import recipe_manager

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repair_rope_gpu  # noqa: E402

from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig
from deepseek_ocr_litert.litert_runner import quantize_tflite
from deepseek_ocr_litert.sparse_decoder import (
    DecoderSignatureWrapper,
    SparseUnlimitedSVGDecoder,
    graft_moe_weights,
    is_moe_layer,
    make_safetensors_moe_loader,
    make_sample_kwargs,
)


MOE_QUANT_PRESETS: dict[str, tuple[int | None, str]] = {
    "int8_ch": (8, "CHANNELWISE"),
    "int4_ch": (4, "CHANNELWISE"),
    "int4_b32": (4, "BLOCKWISE_32"),
    "int4_b128": (4, "BLOCKWISE_128"),
}


def build_non_moe_fc_int8_recipe(lm_head_quant: str = "int8_ch") -> list[dict]:
    """Quantizes non-MoE dense/attention/shared FCs to dynamic INT8; keeps router & CUSTOM_OP FP32.

    `lm_head_quant`:
      - `int8_ch`   : single INT8 channelwise `lm_head` (`157.81 MiB`, desktop default; `embed_tokens` INT8-ch)
      - `split_int8`: splits `lm_head` into two INT8 channelwise halves (`78.91 MiB` each, `< 128 MiB`),
                      paired with INT4 blockwise-32 `embed_tokens` in `build_unlimited_svg.py`
      - `int4_b32`  : INT4 blockwise-32 on `lm_head` (`78.91 MiB` weights, `< 128 MiB` mobile/WebGPU)
      - `int4_ch`   : INT4 channelwise on `lm_head` (`78.91 MiB` weights, `< 128 MiB`)
    """
    rm = recipe_manager.RecipeManager()
    rm.add_dynamic_config(
        regex=".*",
        operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
        num_bits=8,
        granularity=qtyping.QuantGranularity.CHANNELWISE,
    )
    if lm_head_quant in ("int4_b32", "int4_ch"):
        gran = (
            qtyping.QuantGranularity.BLOCKWISE_32
            if lm_head_quant == "int4_b32"
            else qtyping.QuantGranularity.CHANNELWISE
        )
        rm.add_dynamic_config(
            regex=r".*(lm_head|logits).*",
            operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
            num_bits=4,
            granularity=gran,
        )
    elif lm_head_quant not in ("int8_ch", "split_int8"):
        raise ValueError(f"Unsupported lm_head_quant: {lm_head_quant!r}")
    rm.add_quantization_config(
        regex=".*",
        operation_name=recipe_lib.TFLOperationName.CUSTOM_OP,
        algorithm_key=recipe_lib.AlgorithmName.NO_QUANTIZE,
        op_config=qtyping.OpQuantizationConfig(),
    )
    rm.add_quantization_config(
        regex=r".*router.*",
        operation_name=recipe_lib.TFLOperationName.FULLY_CONNECTED,
        algorithm_key=recipe_lib.AlgorithmName.NO_QUANTIZE,
        op_config=qtyping.OpQuantizationConfig(),
    )
    return rm.get_quantization_recipe()


def externalize_keeping_float_embeddings_and_moe_inline(
    src_tflite: Path,
    out_dir: Path,
    group_name: str = "tflite_weights",
    threshold: int = 256,
) -> tuple[Path, Path]:
    """Externalizes quantized non-MoE FCs while keeping MoE weights AND Float32 EMBEDDING_LOOKUP inline.

    Applies the exact fix from `docs/upstream/externalize_tflite_flatbuffer.patch` dynamically
    without modifying installed site-packages.
    """
    orig_fn = ext_mod._shareable_weight_tensor_indices

    def _patched_shareable(model, externalize_moe_weights: bool = False):
        tensors = set(orig_fn(model, externalize_moe_weights))
        embed_op = ext_mod._enum_value(ext_mod.schema.BuiltinOperator, "EMBEDDING_LOOKUP")
        quant_types = {
            ext_mod._enum_value(ext_mod.schema.TensorType, "INT2"),
            ext_mod._enum_value(ext_mod.schema.TensorType, "INT4"),
            ext_mod._enum_value(ext_mod.schema.TensorType, "INT8"),
        }
        drop: set[tuple[int, int]] = set()
        for sg_idx, sg in enumerate(model.subgraphs or []):
            for op in sg.operators or []:
                if op.inputs is None or len(op.inputs) <= 1:
                    continue
                if ext_mod._builtin_code(model.operatorCodes[int(op.opcodeIndex)]) == embed_op:
                    w_idx = int(op.inputs[1])
                    if w_idx >= 0 and int(sg.tensors[w_idx].type) not in quant_types:
                        drop.add((sg_idx, w_idx))
        return tensors - drop

    ext_mod._shareable_weight_tensor_indices = _patched_shareable
    try:
        ext_mod.externalize(
            input_model=src_tflite,
            output_dir=out_dir,
            group_name=group_name,
            num_elements_threshold=threshold,
            externalize_moe_weights=False,
        )
    finally:
        ext_mod._shareable_weight_tensor_indices = orig_fn

    return out_dir / "model.tflite", out_dir / group_name


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def _source_date_epoch_env(source_date_epoch: int | None):
    if source_date_epoch is None:
        yield
        return
    prev = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = str(int(source_date_epoch))
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("SOURCE_DATE_EPOCH", None)
        else:
            os.environ["SOURCE_DATE_EPOCH"] = prev


def _atomic_tmp_path(dst: Path) -> Path:
    return dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def _tensor_block_size(tensor) -> int:
    q = tensor.Quantization()
    if q is None or q.DetailsType() != tfl.QuantizationDetails.BlockwiseQuantization:
        return 0
    bq = tfl.BlockwiseQuantization()
    bq.Init(q.Details().Bytes, q.Details().Pos)
    return int(bq.BlockSize())


def _expected_vocab_spec(vocab_quant: str) -> tuple[int, int, int, int, int]:
    """Returns (lm_head_count, lm_head_dtype, lm_head_bs, embed_dtype, embed_bs)."""
    specs = {
        "int8_ch": (1, tfl.TensorType.INT8, 0, tfl.TensorType.INT8, 0),
        "int4_b32": (1, tfl.TensorType.INT4, 32, tfl.TensorType.INT4, 32),
        "int4_ch": (1, tfl.TensorType.INT4, 0, tfl.TensorType.INT4, 0),
        "split_int8": (2, tfl.TensorType.INT8, 0, tfl.TensorType.INT4, 32),
    }
    if vocab_quant not in specs:
        raise ValueError(f"Unsupported vocab_quant={vocab_quant!r}; expected one of {sorted(specs)}.")
    return specs[vocab_quant]


def validate_exported_decoder_graph(
    decoder_tflite_path: Path,
    *,
    config: UnlimitedSVGDecoderConfig,
    moe_quant: str,
    vocab_quant: str = "int8_ch",
    max_seq_len: int = 8192,
    use_gpu_sdpa_composites: bool = True,
    embedder_tflite_path: Path | None = None,
    llm_metadata_pb_path: Path | None = None,
) -> dict[str, Any]:
    """Mandatory post-export graph validator raising ValueError on ANY structural/quantization defect.

    Never uses removable `assert` statements. Verifies:
      1. Exact MoE op count (`10` prefill + `11` decode for GPU SDPA, `11+11` unfused for 12-layer config)
      2. FlexBuffers options (`num_experts`, `num_active_experts`, `activation=='silu'`,
         `renormalized_top_weights is True`, `weight_type`, `model_dim`, `hidden_dim`)
      3. INT32 routing indices on every `CUSTOM "moe"` op
      4. Zero externalized MoE weights/scales + MoE weight dtype/block size match `moe_quant`
      5. Shared expert weight & scale buffers across prefill and decode subgraphs
      6. Every router FC stays FP32 with exact expected count
      7. Vocab FC (`lm_head`) & optional embedder dtype/block size match `vocab_quant`
      8. Inline FP32 RoPE table (`[max_seq_len, head_dim]`) with `externalBuffer == 0`
      9. KV cache tensor shapes and optional `LlmMetadataProto.max_num_tokens` match `max_seq_len`
    """
    if moe_quant not in MOE_QUANT_PRESETS:
        raise ValueError(f"Unknown moe_quant={moe_quant!r}.")
    moe_bits, moe_gran = MOE_QUANT_PRESETS[moe_quant]
    expected_moe_dtype = tfl.TensorType.INT8 if moe_bits == 8 else tfl.TensorType.INT4
    expected_moe_bs = 32 if moe_gran == "BLOCKWISE_32" else (128 if moe_gran == "BLOCKWISE_128" else 0)
    lm_cnt_exp, lm_dtype_exp, lm_bs_exp, emb_dtype_exp, emb_bs_exp = _expected_vocab_spec(vocab_quant)

    raw = decoder_tflite_path.read_bytes()
    if len(raw) < 8 or raw[4:8] != b"TFL3":
        raise ValueError(f"{decoder_tflite_path} is not a valid TFL3 FlatBuffer.")
    model = tfl.Model.GetRootAs(raw, 0)

    # Locate prefill and decode signature subgraphs
    prefill_sig = None
    decode_sig = None
    for s_i in range(model.SignatureDefsLength()):
        sd = model.SignatureDefs(s_i)
        key = sd.SignatureKey().decode("utf-8", errors="replace")
        if key.startswith("prefill"):
            prefill_sig = sd
        elif key == "decode":
            decode_sig = sd
    if prefill_sig is None or decode_sig is None:
        raise ValueError(
            f"Decoder graph must expose both 'prefill*' and 'decode' signatures; found "
            f"{[model.SignatureDefs(i).SignatureKey().decode('utf-8', errors='replace') for i in range(model.SignatureDefsLength())]}."
        )

    opcodes: list[tuple[int, str]] = []
    for oi in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(oi)
        bc = int(oc.BuiltinCode() or oc.DeprecatedBuiltinCode())
        cc = oc.CustomCode().decode("utf-8", errors="replace") if oc.CustomCode() else ""
        opcodes.append((bc, cc))

    n_moe_layers = sum(1 for li in range(config.num_hidden_layers) if is_moe_layer(li, config))
    last_is_moe = is_moe_layer(config.num_hidden_layers - 1, config)
    expected_prefill_moe = (n_moe_layers - 1) if (use_gpu_sdpa_composites and last_is_moe) else n_moe_layers
    expected_decode_moe = n_moe_layers

    def _inspect_sig_subgraph(sig_def, role: str) -> dict[str, Any]:
        sg_idx = int(sig_def.SubgraphIndex())
        sg = model.Subgraphs(sg_idx)

        # Verify KV cache input/output tensor shapes match max_seq_len
        kv_k_seen: set[int] = set()
        kv_v_seen: set[int] = set()
        for tmap_len, tmap_fn in (
            (sig_def.InputsLength(), sig_def.Inputs),
            (sig_def.OutputsLength(), sig_def.Outputs),
        ):
            for idx in range(tmap_len):
                tm = tmap_fn(idx)
                name = tm.Name().decode("utf-8", errors="replace")
                t = sg.Tensors(tm.TensorIndex())
                sh = [int(t.Shape(d)) for d in range(t.ShapeLength())]
                if name.startswith("kv_cache_k_"):
                    li = int(name.split("_")[-1])
                    kv_k_seen.add(li)
                    exp = [1, config.num_key_value_heads, max_seq_len, config.head_dim]
                    if sh != exp:
                        raise ValueError(f"{role} {name} shape {sh} != expected {exp} (max_seq_len={max_seq_len}).")
                elif name.startswith("kv_cache_v_"):
                    li = int(name.split("_")[-1])
                    kv_v_seen.add(li)
                    exp = [1, config.num_key_value_heads, config.head_dim, max_seq_len]
                    if sh != exp:
                        raise ValueError(f"{role} {name} shape {sh} != expected {exp} (max_seq_len={max_seq_len}).")
        expected_layers_set = set(range(config.num_hidden_layers))
        if kv_k_seen != expected_layers_set or kv_v_seen != expected_layers_set:
            raise ValueError(
                f"{role} missing KV cache tensors: k={sorted(kv_k_seen)}, v={sorted(kv_v_seen)}, expected 0..{config.num_hidden_layers - 1}."
            )

        moe_weight_buf_tuples: list[tuple[int, ...]] = []
        moe_scale_buf_tuples: list[tuple[int, ...]] = []
        router_count = 0
        lm_head_fcs: list[tuple[list[int], int, int]] = []
        rope_tables: list[tuple[list[int], int]] = []

        half_vocab = config.vocab_size // 2
        lm_expected_rows = (
            {half_vocab, config.vocab_size - half_vocab}
            if vocab_quant == "split_int8"
            else {config.vocab_size}
        )

        for oi in range(sg.OperatorsLength()):
            op = sg.Operators(oi)
            bc, cc = opcodes[op.OpcodeIndex()]

            if bc == tfl.BuiltinOperator.CUSTOM and cc == "moe":
                if op.CustomOptionsLength() <= 0:
                    raise ValueError(f"{role}:sg{sg_idx}:op{oi} CUSTOM 'moe' missing FlexBuffers custom options.")
                opts = flexbuffers.Loads(bytes(op.CustomOptionsAsNumpy().tobytes()))
                if opts.get("num_experts") != config.n_routed_experts:
                    raise ValueError(f"{role}:op{oi} moe num_experts={opts.get('num_experts')} != {config.n_routed_experts}.")
                if opts.get("num_active_experts") != config.num_experts_per_tok:
                    raise ValueError(
                        f"{role}:op{oi} moe num_active_experts={opts.get('num_active_experts')} != {config.num_experts_per_tok}."
                    )
                if opts.get("activation") != "silu":
                    raise ValueError(f"{role}:op{oi} moe activation={opts.get('activation')!r} != 'silu'.")
                if opts.get("renormalized_top_weights") is not True:
                    raise ValueError(
                        f"{role}:op{oi} moe renormalized_top_weights={opts.get('renormalized_top_weights')!r} != True."
                    )
                if opts.get("weight_type") != f"int{moe_bits}":
                    raise ValueError(f"{role}:op{oi} moe weight_type={opts.get('weight_type')!r} != 'int{moe_bits}'.")
                if opts.get("model_dim") != config.hidden_size or opts.get("hidden_dim") != config.moe_intermediate_size:
                    raise ValueError(
                        f"{role}:op{oi} moe dims=({opts.get('model_dim')}, {opts.get('hidden_dim')}) "
                        f"!= ({config.hidden_size}, {config.moe_intermediate_size})."
                    )

                if op.InputsLength() != 10:
                    raise ValueError(f"{role}:op{oi} quantized CUSTOM 'moe' expected 10 inputs, got {op.InputsLength()}.")

                # Input 2: INT32 routing indices
                idx_t = sg.Tensors(op.Inputs(2))
                if idx_t.Type() != tfl.TensorType.INT32:
                    raise ValueError(f"{role}:op{oi} moe routing indices dtype={idx_t.Type()} != INT32.")

                # Inputs 3, 5, 7 = quantized weights; 4, 6, 8 = weight scales; 9 = per_expert_scale
                w_bufs = []
                s_bufs = []
                for w_pos in (3, 5, 7):
                    wt = sg.Tensors(op.Inputs(w_pos))
                    if wt.ExternalBuffer() != 0:
                        raise ValueError(f"{role}:op{oi} moe weight input[{w_pos}] is externalized (ext_id={wt.ExternalBuffer()}).")
                    if wt.Buffer() <= 0:
                        raise ValueError(f"{role}:op{oi} moe weight input[{w_pos}] has empty buffer index {wt.Buffer()}.")
                    if wt.Type() != expected_moe_dtype:
                        raise ValueError(f"{role}:op{oi} moe weight input[{w_pos}] dtype={wt.Type()} != expected {expected_moe_dtype}.")
                    bs = _tensor_block_size(wt)
                    if expected_moe_bs > 0:
                        if bs != expected_moe_bs:
                            raise ValueError(
                                f"{role}:op{oi} moe weight input[{w_pos}] block_size={bs} != expected {expected_moe_bs}."
                            )
                    else:
                        # Multi-axis CHANNELWISE MoE weights encode block_size == in_dim (or 0 for affine).
                        in_dim = int(wt.Shape(wt.ShapeLength() - 1)) if wt.ShapeLength() > 0 else 0
                        if bs not in (0, in_dim):
                            raise ValueError(
                                f"{role}:op{oi} channelwise moe weight input[{w_pos}] block_size={bs} "
                                f"expected 0 or full in_dim={in_dim}."
                            )
                    w_bufs.append(int(wt.Buffer()))
                for s_pos in (4, 6, 8):
                    st = sg.Tensors(op.Inputs(s_pos))
                    if st.ExternalBuffer() != 0:
                        raise ValueError(f"{role}:op{oi} moe scale input[{s_pos}] is externalized (ext_id={st.ExternalBuffer()}).")
                    if st.Buffer() <= 0:
                        raise ValueError(f"{role}:op{oi} moe scale input[{s_pos}] has empty buffer index {st.Buffer()}.")
                    s_bufs.append(int(st.Buffer()))
                pes_t = sg.Tensors(op.Inputs(9))
                if pes_t.ExternalBuffer() != 0 or pes_t.Buffer() <= 0:
                    raise ValueError(f"{role}:op{oi} moe per_expert_scale must be inline (buf={pes_t.Buffer()}, ext={pes_t.ExternalBuffer()}).")

                moe_weight_buf_tuples.append(tuple(w_bufs))
                moe_scale_buf_tuples.append(tuple(s_bufs))

            elif bc == tfl.BuiltinOperator.FULLY_CONNECTED and op.InputsLength() >= 2:
                wt = sg.Tensors(op.Inputs(1))
                sh = [int(wt.Shape(d)) for d in range(wt.ShapeLength())]
                wname = wt.Name().decode("utf-8", errors="replace") if wt.Name() else ""
                if sh == [config.n_routed_experts, config.hidden_size] or "router" in wname:
                    router_count += 1
                    if wt.Type() != tfl.TensorType.FLOAT32:
                        raise ValueError(
                            f"{role}:op{oi} router FC {wname!r} shape={sh} was quantized (dtype={wt.Type()}); routers MUST stay FLOAT32."
                        )
                elif len(sh) == 2 and sh[1] == config.hidden_size and sh[0] in lm_expected_rows:
                    lm_head_fcs.append((sh, int(wt.Type()), _tensor_block_size(wt)))

            elif bc == tfl.BuiltinOperator.EMBEDDING_LOOKUP and op.InputsLength() >= 2:
                wt = sg.Tensors(op.Inputs(1))
                sh = [int(wt.Shape(d)) for d in range(wt.ShapeLength())]
                if wt.Type() != tfl.TensorType.FLOAT32:
                    raise ValueError(f"{role}:op{oi} RoPE EMBEDDING_LOOKUP dtype={wt.Type()} != FLOAT32.")
                if wt.ExternalBuffer() != 0:
                    raise ValueError(
                        f"{role}:op{oi} RoPE table is externalized (ext_id={wt.ExternalBuffer()}); MUST remain inline FLOAT32."
                    )
                if wt.Buffer() <= 0:
                    raise ValueError(f"{role}:op{oi} RoPE table has empty buffer index 0.")
                buf = model.Buffers(wt.Buffer())
                if buf is None or (buf.DataLength() == 0 and buf.Size() == 0):
                    raise ValueError(f"{role}:op{oi} RoPE table inline buffer[{wt.Buffer()}] has 0 bytes.")
                if sh != [max_seq_len, config.head_dim]:
                    raise ValueError(
                        f"{role}:op{oi} RoPE table shape {sh} != expected {[max_seq_len, config.head_dim]}."
                    )
                rope_tables.append((sh, int(wt.Buffer())))

        if not rope_tables:
            raise ValueError(f"{role} subgraph missing inline FLOAT32 RoPE EMBEDDING_LOOKUP table.")

        return {
            "subgraph_index": sg_idx,
            "moe_count": len(moe_weight_buf_tuples),
            "moe_weight_buf_tuples": moe_weight_buf_tuples,
            "moe_scale_buf_tuples": moe_scale_buf_tuples,
            "router_count": router_count,
            "lm_head_fcs": lm_head_fcs,
            "rope_buffers": [rb for _, rb in rope_tables],
        }

    p_info = _inspect_sig_subgraph(prefill_sig, "prefill")
    d_info = _inspect_sig_subgraph(decode_sig, "decode")

    # Verify no stray CUSTOM "moe" ops in other subgraphs and exact counts in prefill/decode
    total_moe_ops = 0
    for sg_idx in range(model.SubgraphsLength()):
        sg = model.Subgraphs(sg_idx)
        for oi in range(sg.OperatorsLength()):
            bc, cc = opcodes[sg.Operators(oi).OpcodeIndex()]
            if bc == tfl.BuiltinOperator.CUSTOM and cc == "moe":
                total_moe_ops += 1

    if p_info["moe_count"] != expected_prefill_moe:
        raise ValueError(f"Expected {expected_prefill_moe} prefill CUSTOM 'moe' ops, got {p_info['moe_count']}.")
    if d_info["moe_count"] != expected_decode_moe:
        raise ValueError(f"Expected {expected_decode_moe} decode CUSTOM 'moe' ops, got {d_info['moe_count']}.")
    if total_moe_ops != expected_prefill_moe + expected_decode_moe:
        raise ValueError(
            f"Expected {expected_prefill_moe + expected_decode_moe} total CUSTOM 'moe' ops, got {total_moe_ops}."
        )
    if p_info["router_count"] != expected_prefill_moe:
        raise ValueError(f"Expected {expected_prefill_moe} FP32 prefill router FCs, got {p_info['router_count']}.")
    if d_info["router_count"] != expected_decode_moe:
        raise ValueError(f"Expected {expected_decode_moe} FP32 decode router FCs, got {d_info['router_count']}.")

    # Verify MoE weight & scale buffers are shared across prefill and decode
    if not set(p_info["moe_weight_buf_tuples"]).issubset(set(d_info["moe_weight_buf_tuples"])):
        raise ValueError("Prefill and decode CUSTOM 'moe' ops do not share expert weight buffers!")
    if not set(p_info["moe_scale_buf_tuples"]).issubset(set(d_info["moe_scale_buf_tuples"])):
        raise ValueError("Prefill and decode CUSTOM 'moe' ops do not share expert scale buffers!")

    # Verify vocab lm_head FC(s) in decode (and prefill when not GPU SDPA)
    if len(d_info["lm_head_fcs"]) != lm_cnt_exp:
        raise ValueError(
            f"Expected {lm_cnt_exp} lm_head FC(s) in decode for vocab_quant={vocab_quant!r}, found {d_info['lm_head_fcs']}."
        )
    for sh, dt, bs in d_info["lm_head_fcs"]:
        if dt != lm_dtype_exp or bs != lm_bs_exp:
            raise ValueError(
                f"Decode lm_head FC shape={sh} has (dtype={dt}, block_size={bs}), "
                f"expected (dtype={lm_dtype_exp}, block_size={lm_bs_exp}) for vocab_quant={vocab_quant!r}."
            )

    # Verify optional embedder graph matches vocab_quant
    if embedder_tflite_path is not None:
        emb_raw = embedder_tflite_path.read_bytes()
        if len(emb_raw) < 8 or emb_raw[4:8] != b"TFL3":
            raise ValueError(f"{embedder_tflite_path} is not a valid TFL3 FlatBuffer.")
        emb_m = tfl.Model.GetRootAs(emb_raw, 0)
        emb_opcodes = [
            int(emb_m.OperatorCodes(i).BuiltinCode() or emb_m.OperatorCodes(i).DeprecatedBuiltinCode())
            for i in range(emb_m.OperatorCodesLength())
        ]
        found_emb = False
        for sg_i in range(emb_m.SubgraphsLength()):
            esg = emb_m.Subgraphs(sg_i)
            for oi in range(esg.OperatorsLength()):
                op = esg.Operators(oi)
                if emb_opcodes[op.OpcodeIndex()] == tfl.BuiltinOperator.EMBEDDING_LOOKUP and op.InputsLength() >= 2:
                    wt = esg.Tensors(op.Inputs(1))
                    sh = [int(wt.Shape(d)) for d in range(wt.ShapeLength())]
                    if sh == [config.vocab_size, config.hidden_size]:
                        found_emb = True
                        bs = _tensor_block_size(wt)
                        if wt.Type() != emb_dtype_exp or bs != emb_bs_exp:
                            raise ValueError(
                                f"Embedder EMBEDDING_LOOKUP weight has (dtype={wt.Type()}, block_size={bs}), "
                                f"expected (dtype={emb_dtype_exp}, block_size={emb_bs_exp}) for vocab_quant={vocab_quant!r}."
                            )
        if not found_emb:
            raise ValueError(
                f"Embedder {embedder_tflite_path} missing EMBEDDING_LOOKUP weight with shape {[config.vocab_size, config.hidden_size]}."
            )

    # Verify optional LlmMetadataProto.max_num_tokens matches max_seq_len
    if llm_metadata_pb_path is not None:
        proto = llm_metadata_pb2.LlmMetadata()
        proto.ParseFromString(llm_metadata_pb_path.read_bytes())
        if int(proto.max_num_tokens) != int(max_seq_len):
            raise ValueError(
                f"LlmMetadataProto.max_num_tokens ({proto.max_num_tokens}) != decoder max_seq_len ({max_seq_len})."
            )

    return {
        "prefill_moe_ops": p_info["moe_count"],
        "decode_moe_ops": d_info["moe_count"],
        "total_moe_ops": total_moe_ops,
        "prefill_fp32_routers": p_info["router_count"],
        "decode_fp32_routers": d_info["router_count"],
        "lm_head_count": len(d_info["lm_head_fcs"]),
        "max_seq_len": max_seq_len,
        "moe_quant": moe_quant,
        "vocab_quant": vocab_quant,
    }


def build_sparse_litertlm(
    checkpoint_dir: Path,
    base_litertlm: Path,
    output_litertlm: Path,
    *,
    moe_quant: str = "int8_ch",
    prefill_len: int = 1060,
    max_seq_len: int = 8192,
    two_consumer_guard: bool = False,
    use_gpu_sdpa_composites: bool = False,
    keep_work_dir: Path | None = None,
    source_date_epoch: int | None = None,
) -> dict:
    if moe_quant not in MOE_QUANT_PRESETS:
        raise ValueError(f"Unknown --moe-quant {moe_quant}; choose from {sorted(MOE_QUANT_PRESETS)}")
    moe_bits, moe_gran = MOE_QUANT_PRESETS[moe_quant]

    st_path = checkpoint_dir / "model-00001-of-000001.safetensors"
    if not st_path.exists():
        raise FileNotFoundError(f"Checkpoint safetensors not found: {st_path}")
    if not base_litertlm.exists():
        raise FileNotFoundError(f"Base .litertlm for unchanged vision/embedder/tokenizer not found: {base_litertlm}")

    cfg = UnlimitedSVGDecoderConfig(export_max_seq_len=max_seq_len)
    t_start = time.perf_counter()

    ctx_mgr = (
        tempfile.TemporaryDirectory(prefix=f"build_sparse_{moe_quant}_")
        if keep_work_dir is None
        else None
    )
    work = Path(ctx_mgr.name) if ctx_mgr is not None else keep_work_dir
    work.mkdir(parents=True, exist_ok=True)

    try:
        # Step 1: Load non-MoE weights into stub decoder and export prefill_1060 + decode
        t0 = time.perf_counter()
        print(
            f"[1/5] Loading non-MoE decoder weights from {st_path} "
            f"(placeholder_moe=True, guard={two_consumer_guard}, gpu_sdpa={use_gpu_sdpa_composites})..."
        )
        stub_dec = SparseUnlimitedSVGDecoder(
            cfg,
            max_seq_len=max_seq_len,
            placeholder_moe=True,
            two_consumer_guard=two_consumer_guard,
            use_gpu_sdpa_composites=use_gpu_sdpa_composites,
        ).eval()
        stub_dec.load_from_safetensors(st_path, load_moe_experts=False)

        prefill_wrap = DecoderSignatureWrapper(stub_dec, return_logits=not use_gpu_sdpa_composites).eval()
        decode_wrap = DecoderSignatureWrapper(stub_dec, return_logits=True).eval()
        prefill_kw = make_sample_kwargs(
            cfg, seq_len=prefill_len, max_seq_len=max_seq_len, use_gpu_sdpa_composites=use_gpu_sdpa_composites
        )
        decode_kw = make_sample_kwargs(
            cfg, seq_len=1, max_seq_len=max_seq_len, use_gpu_sdpa_composites=use_gpu_sdpa_composites
        )

        stub_path = work / "decoder_stub_fp32.tflite"
        print(f"[1/5] Exporting multi-signature stub (prefill_{prefill_len} + decode, max_seq_len={max_seq_len})...")
        edge = (
            litert_torch.signature(f"prefill_{prefill_len}", prefill_wrap, sample_kwargs=prefill_kw)
            .signature("decode", decode_wrap, sample_kwargs=decode_kw)
            .convert()
        )
        edge.export(str(stub_path))
        print(f"      Exported stub: {stub_path.stat().st_size / 1e6:.2f} MB in {time.perf_counter() - t0:.1f}s")
        del stub_dec, prefill_wrap, decode_wrap, edge

        # Step 2: Quantize non-MoE FCs (attention, layer-0 MLP, shared experts, lm_head) to INT8
        t1 = time.perf_counter()
        quant_stub_path = work / "decoder_stub_fc_int8.tflite"
        print("[2/5] Quantizing non-MoE FCs to INT8 channelwise (keeping router & CUSTOM_OP FP32)...")
        quantize_tflite(stub_path, quant_stub_path, build_non_moe_fc_int8_recipe())
        print(f"      Quantized stub: {quant_stub_path.stat().st_size / 1e6:.2f} MB in {time.perf_counter() - t1:.1f}s")

        # Step 3: Graft all 11 MoE layers' 64 routed experts directly from safetensors
        t2 = time.perf_counter()
        grafted_path = work / f"decoder_sparse_{moe_quant}.tflite"
        print(f"[3/5] Grafting 11 MoE layers x 64 experts ({moe_bits}-bit {moe_gran})...")
        loader, st_handle = make_safetensors_moe_loader(st_path, cfg)
        try:
            graft_info = graft_moe_weights(
                quant_stub_path,
                grafted_path,
                loader,
                cfg,
                num_bits=moe_bits,
                granularity_name=moe_gran,
            )
        finally:
            del st_handle
        print(f"      Grafted decoder: {grafted_path.stat().st_size / 1e6:.2f} MB in {time.perf_counter() - t2:.1f}s")

        # Step 4: Externalize dense INT8 FCs while keeping MoE weights AND Float32 RopeTable inline
        t3 = time.perf_counter()
        ext_dir = work / "ext_decoder"
        print("[4/5] Externalizing non-MoE INT8 FCs (keeping CUSTOM 'moe' weights and Float32 RopeTable inline)...")
        ext_model_path, ext_weights_path = externalize_keeping_float_embeddings_and_moe_inline(
            grafted_path, ext_dir, group_name="tflite_weights", threshold=256
        )
        print(
            f"      Externalized: model={ext_model_path.stat().st_size / 1e6:.2f} MB, "
            f"weights={ext_weights_path.stat().st_size / 1e6:.2f} MB in {time.perf_counter() - t3:.1f}s"
        )

        # Mandatory post-export decoder graph validation (raises ValueError, never removable asserts)
        dec_val = validate_exported_decoder_graph(
            ext_model_path,
            config=cfg,
            moe_quant=moe_quant,
            vocab_quant="int8_ch",
            max_seq_len=max_seq_len,
            use_gpu_sdpa_composites=use_gpu_sdpa_composites,
        )
        print(
            f"      Decoder validation passed: {dec_val['prefill_moe_ops']}+{dec_val['decode_moe_ops']} CUSTOM(moe) ops, "
            f"{dec_val['prefill_fp32_routers']}+{dec_val['decode_fp32_routers']} FP32 routers"
        )

        # Step 5: Pack into .litertlm reusing unchanged vision, embedder, tokenizer, metadata from base_litertlm
        t4 = time.perf_counter()
        print(f"[5/5] Packing stock .litertlm bundle -> {output_litertlm}...")
        with base_litertlm.open("rb") as bf:
            mm = mmap.mmap(bf.fileno(), 0, access=mmap.ACCESS_READ)
            mv = memoryview(mm)
            try:
                sections = repair_rope_gpu._read_sections(mv)
                dec_model_sha = _sha256_file(ext_model_path)
                dec_weights_sha = _sha256_file(ext_weights_path)
                base_sig = "|".join(
                    f"{dt}:{e - b}:{items.get('model_type', '')}:{items.get('sha256', '')}"
                    for dt, b, e, items in sections
                )
                det_uuid = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"unlimited-svg:sparse_decoder:{moe_quant}:{max_seq_len}:{prefill_len}:"
                        f"{two_consumer_guard}:{use_gpu_sdpa_composites}:{dec_model_sha}:{dec_weights_sha}:{base_sig}",
                    )
                )
                builder = litertlm_builder.LitertLmFileBuilder()
                builder.add_system_metadata(
                    litertlm_builder.Metadata(
                        key="uuid",
                        value=det_uuid,
                        dtype=litertlm_builder.DType.STRING,
                    )
                )
                builder.add_system_metadata(
                    litertlm_builder.Metadata(
                        key="SparseDecoderBuild",
                        value=f"baidu/Unlimited-SVG sparse CUSTOM(moe) {moe_quant} ctx={max_seq_len} guard={two_consumer_guard}",
                        dtype=litertlm_builder.DType.STRING,
                    )
                )
                for idx, (dt, b, e, items) in enumerate(sections):
                    mtype = items.get("model_type", "")
                    if dt == schema.AnySectionDataType.LlmMetadataProto:
                        mp = work / "llm_metadata.pb"
                        raw_meta = bytes(mv[b:e])
                        proto = llm_metadata_pb2.LlmMetadata()
                        proto.ParseFromString(raw_meta)
                        if int(proto.max_num_tokens) != int(max_seq_len):
                            proto.max_num_tokens = int(max_seq_len)
                            mp.write_bytes(proto.SerializeToString())
                        else:
                            mp.write_bytes(raw_meta)
                        # Verify metadata matches decoder KV cache & RoPE table
                        validate_exported_decoder_graph(
                            ext_model_path,
                            config=cfg,
                            moe_quant=moe_quant,
                            vocab_quant="int8_ch",
                            max_seq_len=max_seq_len,
                            use_gpu_sdpa_composites=use_gpu_sdpa_composites,
                            llm_metadata_pb_path=mp,
                        )
                        builder.add_llm_metadata(str(mp))
                    elif dt == schema.AnySectionDataType.HF_Tokenizer_Zlib:
                        tp = work / "tokenizer.zlib"
                        tp.write_bytes(bytes(mv[b:e]))
                        builder.add_hf_tokenizer(str(tp))
                    elif dt == schema.AnySectionDataType.TFLiteModel:
                        if mtype == "tf_lite_prefill_decode":
                            builder.add_tflite_model(
                                str(ext_model_path),
                                model_type="tf_lite_prefill_decode",
                                prefer_activation_type="fp32",
                            )
                        else:
                            mp = work / f"base_{mtype or idx}.tflite"
                            mp.write_bytes(bytes(mv[b:e]))
                            builder.add_tflite_model(
                                str(mp),
                                model_type=mtype,
                                backend_constraint=items.get("backend_constraint"),
                                prefer_activation_type=items.get("prefer_activation_type"),
                            )
                    elif dt == schema.AnySectionDataType.TFLiteWeights:
                        if mtype == "tf_lite_prefill_decode":
                            builder.add_tflite_weights(str(ext_weights_path), model_type="tf_lite_prefill_decode")
                        else:
                            wp = work / f"base_{mtype or idx}.weights"
                            with wp.open("wb") as wf:
                                pos = b
                                while pos < e:
                                    nxt = min(pos + 32 * 1024 * 1024, e)
                                    wf.write(mv[pos:nxt])
                                    pos = nxt
                            builder.add_tflite_weights(str(wp), model_type=mtype)
                    else:
                        raise ValueError(f"Unexpected section type {dt} items={items}")

                output_litertlm.parent.mkdir(parents=True, exist_ok=True)
                tmp_out = _atomic_tmp_path(output_litertlm)
                try:
                    with _source_date_epoch_env(source_date_epoch):
                        with tmp_out.open("wb") as out_f:
                            builder.build(out_f, weights_in_model_graph=True)
                    os.replace(tmp_out, output_litertlm)
                except BaseException:
                    tmp_out.unlink(missing_ok=True)
                    raise
            finally:
                mv.release()
                mm.close()

        summary = {
            "output": str(output_litertlm),
            "size_bytes": output_litertlm.stat().st_size,
            "sha256": _sha256_file(output_litertlm),
            "moe_quant": moe_quant,
            "moe_bits": moe_bits,
            "moe_granularity": moe_gran,
            "max_seq_len": max_seq_len,
            "prefill_len": prefill_len,
            "two_consumer_guard": two_consumer_guard,
            "decoder_model_bytes": ext_model_path.stat().st_size,
            "decoder_weights_bytes": ext_weights_path.stat().st_size,
            "graft_info": graft_info,
            "total_build_s": round(time.perf_counter() - t_start, 2),
        }
        print(
            f"DONE in {summary['total_build_s']}s: {output_litertlm} "
            f"({summary['size_bytes'] / 1e9:.3f} GB, sha256={summary['sha256'][:16]}...)"
        )
        return summary
    finally:
        if ctx_mgr is not None:
            ctx_mgr.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/baidu-unlimited-svg"))
    parser.add_argument(
        "--base-litertlm",
        type=Path,
        default=Path("artifacts/mlboydaisuke-unlimited-svg-litert/unlimited-svg.litertlm"),
    )
    parser.add_argument("--moe-quant", choices=sorted(MOE_QUANT_PRESETS), default="int8_ch")
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--prefill-len", type=int, default=1060)
    parser.add_argument("--two-consumer-guard", action="store_true")
    parser.add_argument(
        "--gpu-sdpa",
        action="store_true",
        help="Emit odml.cache_update + odml.sdpa_transposed GPU Flash-Attention composites with param_tensor.",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--keep-work-dir", type=Path, default=None)
    parser.add_argument(
        "--source-date-epoch",
        type=int,
        default=None,
        help="Fixed Unix timestamp for deterministic whole-file .litertlm output (also honors SOURCE_DATE_EPOCH env var).",
    )
    args = parser.parse_args()

    suffix = f"{args.moe_quant}-sdpa" if args.gpu_sdpa else args.moe_quant
    out_path = args.out or Path(f"artifacts/unlimited-svg-sparse-gpu-{suffix}.litertlm")
    summary = build_sparse_litertlm(
        args.checkpoint,
        args.base_litertlm,
        out_path,
        moe_quant=args.moe_quant,
        prefill_len=args.prefill_len,
        max_seq_len=args.max_seq_len,
        two_consumer_guard=args.two_consumer_guard,
        use_gpu_sdpa_composites=args.gpu_sdpa,
        keep_work_dir=args.keep_work_dir,
        source_date_epoch=args.source_date_epoch,
    )
    meta_out = out_path.with_suffix(".build.json")
    meta_out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
