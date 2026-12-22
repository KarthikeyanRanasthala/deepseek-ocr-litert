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
import hashlib
import json
import mmap
import struct
import sys
import tempfile
import time
from pathlib import Path

import litert_torch
from litert_lm_builder import externalize_tflite_flatbuffer as ext_mod
from litert_lm_builder import litertlm_builder
from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_quantizer import qtyping
from litert_quantizer import recipe as recipe_lib
from litert_quantizer import recipe_manager

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repair_rope_gpu  # noqa: E402

from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig
from deepseek_ocr_litert.litert_runner import inspect_tflite_graph, quantize_tflite
from deepseek_ocr_litert.sparse_decoder import (
    DecoderSignatureWrapper,
    SparseUnlimitedSVGDecoder,
    graft_moe_weights,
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
      - `int8_ch` / `split_int8`: INT8 channelwise (desktop default / lossless `< 128 MiB` split)
      - `int4_b32`: INT4 blockwise-32 on `lm_head` (`78.91 MiB` weights, `< 128 MiB` mobile/WebGPU)
      - `int4_ch`: INT4 channelwise on `lm_head` (`78.91 MiB` weights, `< 128 MiB`)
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

        # Audit decoder graph before packing
        dec_audit = inspect_tflite_graph(ext_model_path)
        expected_moe_ops = 21 if use_gpu_sdpa_composites else 22
        assert dec_audit["moe_op_count"] == expected_moe_ops, (
            f"Expected {expected_moe_ops} CUSTOM 'moe' ops, got {dec_audit['moe_op_count']}"
        )
        for op_d in dec_audit["moe_ops"]:
            opts = op_d["options"]
            assert opts["activation"] == "silu"
            assert opts["num_experts"] == 64
            assert opts["num_active_experts"] == 6
            assert opts["renormalized_top_weights"] is True
            assert opts["weight_type"] == f"int{moe_bits}"
        print(f"      Decoder audit passed: {dec_audit['moe_op_count']} CUSTOM(moe) ops ({dec_audit['moe_ops'][0]['options']})")

        # Step 5: Pack into .litertlm reusing unchanged vision, embedder, tokenizer, metadata from base_litertlm
        t4 = time.perf_counter()
        print(f"[5/5] Packing stock .litertlm bundle -> {output_litertlm}...")
        with base_litertlm.open("rb") as bf:
            mm = mmap.mmap(bf.fileno(), 0, access=mmap.ACCESS_READ)
            mv = memoryview(mm)
            try:
                sections = repair_rope_gpu._read_sections(mv)
                builder = litertlm_builder.LitertLmFileBuilder()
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
                        mp.write_bytes(bytes(mv[b:e]))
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
                with output_litertlm.open("wb") as out_f:
                    builder.build(out_f, weights_in_model_graph=True)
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
    )
    meta_out = out_path.with_suffix(".build.json")
    meta_out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
