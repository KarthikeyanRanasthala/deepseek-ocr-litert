#!/usr/bin/env python3
"""End-to-end 100% standalone Unlimited-SVG `.litertlm` builder (Milestones 4 & 5).

Exports EVERY component directly from `baidu/Unlimited-SVG` (`model-00001-of-000001.safetensors`
and `tokenizer.json`, MIT License) with ZERO dependency on third-party community `.litertlm` files:
1. `LlmMetadataProto` (`FastVlm 2048x2048`, `GREEDY`, configurable `max_num_tokens` = 8K/16K/32K)
2. `HF_Tokenizer_Zlib` (compressed directly from `baidu/Unlimited-SVG/tokenizer.json`)
3. `tf_lite_embedder` + externalized INT8 `TFLiteWeights` (165.48 MB)
4. `tf_lite_vision_encoder` (`841.25 MB` FP16 weights + FP16 `DEQUANTIZE` pos_embed + compact 1D
   rel-pos + exact K-tiled `P@V` (`chunk_h=4, pv_tiles=64`) + CLIP `odml.scaled_dot_product_attention` +
   DFS low-memory op scheduling; configurable `prefer_activation_type` = `fp16` or `fp32`)
5. `tf_lite_vision_adapter` (GPU-native pre-tiled newline + separator, 0 `BROADCAST_TO`, 0.17 MB)
6. `tf_lite_prefill_decode` (12-layer sparse `CUSTOM "moe"` INT8/INT4-b32/INT4-b128 +
   `odml.cache_update` + `odml.sdpa_transposed` + inline FP32 NeoX RoPE table +
   mandatory `prefer_activation_type: fp32` on the decoder).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import litert_torch
from litert_lm_builder import litertlm_builder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sparse_decoder import (  # noqa: E402
    MOE_QUANT_PRESETS,
    build_non_moe_fc_int8_recipe,
    externalize_keeping_float_embeddings_and_moe_inline,
)
from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig
from deepseek_ocr_litert.litert_runner import inspect_tflite_graph, quantize_tflite
from deepseek_ocr_litert.sparse_decoder import (
    DecoderSignatureWrapper,
    SparseUnlimitedSVGDecoder,
    graft_moe_weights,
    make_safetensors_moe_loader,
    make_sample_kwargs,
)
from deepseek_ocr_litert.vision_export import (
    export_embedder_standalone,
    export_vision_adapter_standalone,
    export_vision_encoder_standalone,
    write_unlimited_svg_llm_metadata,
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def build_standalone_unlimited_svg(
    checkpoint_dir: Path,
    output_litertlm: Path,
    *,
    moe_quant: str = "int4_b32",
    max_seq_len: int = 8192,
    prefill_len: int = 1060,
    vision_weight_precision: str = "fp16",
    vision_act_dtype: str = "fp16",
    vision_chunk_h: int = 4,
    vision_pv_tiles: int = 64,
    vision_clip_sdpa: bool = True,
    vision_dfs_schedule: bool = True,
    use_gpu_sdpa_composites: bool = True,
    reuse_vision_dir: Path | None = None,
) -> dict:
    if moe_quant not in MOE_QUANT_PRESETS:
        raise ValueError(f"Unknown --moe-quant {moe_quant}")
    if vision_act_dtype not in ("fp16", "fp32"):
        raise ValueError(f"Unsupported --vision-act-dtype {vision_act_dtype}")

    st_path = checkpoint_dir / "model-00001-of-000001.safetensors"
    tok_path = checkpoint_dir / "tokenizer.json"
    if not st_path.exists():
        raise FileNotFoundError(f"Missing safetensors: {st_path}")
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing tokenizer.json: {tok_path}")

    moe_bits, moe_gran = MOE_QUANT_PRESETS[moe_quant]
    cfg = UnlimitedSVGDecoderConfig(export_max_seq_len=max_seq_len)
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"standalone_{moe_quant}_{max_seq_len}_") as td:
        work = Path(td)

        # 1. Vision encoder, adapter, embedder (optionally cached in reuse_vision_dir across decoder presets)
        cache_v = reuse_vision_dir
        if cache_v is not None:
            cache_v.mkdir(parents=True, exist_ok=True)
        v_key = f"vis_{vision_weight_precision}_ch{vision_chunk_h}_t{vision_pv_tiles}_sdpa{int(vision_clip_sdpa)}_dfs{int(vision_dfs_schedule)}"
        vis_enc_path = (cache_v / f"{v_key}.tflite") if cache_v else (work / "vision_encoder.tflite")
        vis_adp_path = (cache_v / "vision_adapter.tflite") if cache_v else (work / "vision_adapter.tflite")
        emb_dir = (cache_v / "embedder") if cache_v else (work / "embedder")
        emb_model_path = emb_dir / "ext" / "model.tflite"
        emb_weights_path = emb_dir / "ext" / "tflite_weights"

        t0 = time.perf_counter()
        if not vis_enc_path.exists():
            print(f"[1/6] Exporting standalone 2048x2048 DeepEncoder ({v_key}) from {st_path.name}...", flush=True)
            vis_info = export_vision_encoder_standalone(
                st_path,
                vis_enc_path,
                work / "vis_tmp",
                image_size=2048,
                global_chunk_h=vision_chunk_h,
                pv_tiles=vision_pv_tiles,
                use_clip_sdpa=vision_clip_sdpa,
                weight_precision=vision_weight_precision,
                compress_pos_embed=(vision_weight_precision == "fp16"),
                dfs_schedule=vision_dfs_schedule,
            )
            print(f"      Vision encoder: {vis_enc_path.stat().st_size / 1e6:.2f} MB in {time.perf_counter() - t0:.1f}s", flush=True)
        else:
            vis_info = {"reused_cache": str(vis_enc_path), "final_bytes": vis_enc_path.stat().st_size}
            print(f"[1/6] Reusing cached standalone DeepEncoder: {vis_enc_path} ({vis_enc_path.stat().st_size / 1e6:.2f} MB)", flush=True)

        if not vis_adp_path.exists():
            print("[2/6] Exporting GPU-native vision adapter (zero BROADCAST_TO)...", flush=True)
            adp_info = export_vision_adapter_standalone(st_path, vis_adp_path)
        else:
            adp_info = {"reused_cache": str(vis_adp_path), "final_bytes": vis_adp_path.stat().st_size}

        if not (emb_model_path.exists() and emb_weights_path.exists()):
            print("[3/6] Exporting standalone INT8 token embedder...", flush=True)
            emb_model_path, emb_weights_path, emb_info = export_embedder_standalone(st_path, emb_dir)
        else:
            emb_info = {
                "reused_cache": str(emb_dir),
                "model_bytes": emb_model_path.stat().st_size,
                "weights_bytes": emb_weights_path.stat().st_size,
            }

        # 4. Export multi-signature sparse decoder stub (prefill_1060 + decode, configurable max_seq_len)
        t1 = time.perf_counter()
        print(
            f"[4/6] Exporting sparse decoder stub (moe={moe_quant}, max_seq_len={max_seq_len}, "
            f"prefill={prefill_len}, gpu_sdpa={use_gpu_sdpa_composites})...",
            flush=True,
        )
        stub_dec = SparseUnlimitedSVGDecoder(
            cfg,
            max_seq_len=max_seq_len,
            placeholder_moe=True,
            two_consumer_guard=False,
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
        edge = (
            litert_torch.signature(f"prefill_{prefill_len}", prefill_wrap, sample_kwargs=prefill_kw)
            .signature("decode", decode_wrap, sample_kwargs=decode_kw)
            .convert()
        )
        edge.export(str(stub_path))
        del stub_dec, prefill_wrap, decode_wrap, edge

        quant_stub_path = work / "decoder_stub_fc_int8.tflite"
        quantize_tflite(stub_path, quant_stub_path, build_non_moe_fc_int8_recipe())
        stub_path.unlink(missing_ok=True)
        print(f"      Quantized stub: {quant_stub_path.stat().st_size / 1e6:.2f} MB in {time.perf_counter() - t1:.1f}s", flush=True)

        # 5. Graft 11 MoE layers & externalize non-MoE FCs (keeping MoE + Float32 RopeTable inline)
        t2 = time.perf_counter()
        grafted_path = work / f"decoder_sparse_{moe_quant}.tflite"
        print(f"[5/6] Grafting 11 MoE layers x 64 experts ({moe_bits}-bit {moe_gran})...", flush=True)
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
        quant_stub_path.unlink(missing_ok=True)

        ext_dir = work / "ext_decoder"
        ext_model_path, ext_weights_path = externalize_keeping_float_embeddings_and_moe_inline(
            grafted_path, ext_dir, group_name="tflite_weights", threshold=256
        )
        grafted_path.unlink(missing_ok=True)

        dec_audit = inspect_tflite_graph(ext_model_path)
        expected_moe_ops = 21 if use_gpu_sdpa_composites else 22
        assert dec_audit["moe_op_count"] == expected_moe_ops, f"Expected {expected_moe_ops} moe ops, got {dec_audit['moe_op_count']}"
        print(
            f"      Decoder ready ({time.perf_counter() - t2:.1f}s): model={ext_model_path.stat().st_size / 1e6:.2f} MB, "
            f"weights={ext_weights_path.stat().st_size / 1e6:.2f} MB, moe_ops={dec_audit['moe_op_count']}",
            flush=True,
        )

        # 6. Write LlmMetadataProto and pack stock .litertlm bundle
        print(f"[6/6] Packing standalone .litertlm -> {output_litertlm}...", flush=True)
        meta_pb = write_unlimited_svg_llm_metadata(
            work / "llm_metadata.pb", max_num_tokens=max_seq_len, image_size=2048
        )
        builder = litertlm_builder.LitertLmFileBuilder()
        builder.add_system_metadata(
            litertlm_builder.Metadata(
                key="StandaloneBuild",
                value=(
                    f"baidu/Unlimited-SVG standalone sparse-moe={moe_quant} ctx={max_seq_len} "
                    f"vis_w={vision_weight_precision} vis_act={vision_act_dtype} "
                    f"vis_ch={vision_chunk_h} vis_pvt={vision_pv_tiles} sdpa={use_gpu_sdpa_composites}"
                ),
                dtype=litertlm_builder.DType.STRING,
            )
        )
        builder.add_llm_metadata(str(meta_pb))
        builder.add_hf_tokenizer(str(tok_path))
        # Decoder MUST keep prefer_activation_type="fp32" (Task 2 invariant!)
        builder.add_tflite_model(
            str(ext_model_path),
            model_type="tf_lite_prefill_decode",
            prefer_activation_type="fp32",
        )
        builder.add_tflite_model(
            str(emb_model_path),
            model_type="tf_lite_embedder",
            prefer_activation_type="fp32",
        )
        builder.add_tflite_model(
            str(vis_enc_path),
            model_type="tf_lite_vision_encoder",
            prefer_activation_type=vision_act_dtype,
        )
        builder.add_tflite_model(
            str(vis_adp_path),
            model_type="tf_lite_vision_adapter",
            prefer_activation_type="fp32",
        )
        builder.add_tflite_weights(str(ext_weights_path), model_type="tf_lite_prefill_decode")
        builder.add_tflite_weights(str(emb_weights_path), model_type="tf_lite_embedder")

        output_litertlm.parent.mkdir(parents=True, exist_ok=True)
        with output_litertlm.open("wb") as out_f:
            builder.build(out_f, weights_in_model_graph=True)

        summary = {
            "output": str(output_litertlm),
            "size_bytes": output_litertlm.stat().st_size,
            "sha256": _sha256_file(output_litertlm),
            "standalone_from_baidu_checkpoint": True,
            "moe_quant": moe_quant,
            "max_seq_len": max_seq_len,
            "prefill_len": prefill_len,
            "decoder_prefer_activation_type": "fp32",
            "vision_weight_precision": vision_weight_precision,
            "vision_prefer_activation_type": vision_act_dtype,
            "vision_chunk_h": vision_chunk_h,
            "vision_pv_tiles": vision_pv_tiles,
            "vision_clip_sdpa": vision_clip_sdpa,
            "vision_dfs_schedule": vision_dfs_schedule,
            "vision_encoder_bytes": vis_enc_path.stat().st_size,
            "vision_adapter_bytes": vis_adp_path.stat().st_size,
            "embedder_bytes": emb_model_path.stat().st_size + emb_weights_path.stat().st_size,
            "decoder_model_bytes": ext_model_path.stat().st_size,
            "decoder_weights_bytes": ext_weights_path.stat().st_size,
            "vision_export_info": vis_info,
            "total_build_s": round(time.perf_counter() - t_start, 2),
        }
        print(
            f"DONE in {summary['total_build_s']}s: {output_litertlm} "
            f"({summary['size_bytes'] / 1e9:.3f} GB, vis={summary['vision_encoder_bytes'] / 1e6:.1f} MB, "
            f"sha256={summary['sha256'][:16]}...)",
            flush=True,
        )
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/baidu-unlimited-svg"))
    parser.add_argument("--moe-quant", choices=sorted(MOE_QUANT_PRESETS), default="int4_b32")
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--prefill-len", type=int, default=1060)
    parser.add_argument("--vision-weights", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--vision-act-dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--vision-chunk-h", type=int, default=4)
    parser.add_argument("--vision-pv-tiles", type=int, default=64)
    parser.add_argument("--no-clip-sdpa", action="store_true")
    parser.add_argument("--no-dfs-schedule", action="store_true")
    parser.add_argument("--reuse-vision-dir", type=Path, default=Path("artifacts/m4_vision_cache"))
    parser.add_argument(
        "--no-vision-cache",
        action="store_true",
        help="Export vision encoder, vision adapter, and embedder completely from scratch (ignores --reuse-vision-dir).",
    )
    parser.add_argument("--out", "--output", dest="out", type=Path, required=True)
    args = parser.parse_args()

    summary = build_standalone_unlimited_svg(
        args.checkpoint,
        args.out,
        moe_quant=args.moe_quant,
        max_seq_len=args.max_seq_len,
        prefill_len=args.prefill_len,
        vision_weight_precision=args.vision_weights,
        vision_act_dtype=args.vision_act_dtype,
        vision_chunk_h=args.vision_chunk_h,
        vision_pv_tiles=args.vision_pv_tiles,
        vision_clip_sdpa=not args.no_clip_sdpa,
        vision_dfs_schedule=not args.no_dfs_schedule,
        reuse_vision_dir=None if args.no_vision_cache else args.reuse_vision_dir,
    )
    args.out.with_suffix(".build.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
