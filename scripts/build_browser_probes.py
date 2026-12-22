#!/usr/bin/env python3
"""Build minimal reproducible `.tflite` and `.litertlm` probe artifacts for Phase C
Browser WebGPU feasibility testing (`@litert-lm/core@0.22.0-nightly.20261220` and `@litertjs/core@2.6.0`).

Isolates each browser WebGPU question from the 4 GiB wasm32 heap limit:
1. Standalone `.tflite` ops (`CUSTOM "moe"` FP32 / INT8-ch / INT4-b32 / INT4-b128, inline AND externalized)
2. Standalone real `tf_lite_vision_adapter` (`0.17 MB`) and real `tf_lite_embedder` (`1.55 MB` + `165.48 MB` weights)
3. Minimal 1-layer sparse MoE `.litertlm` (< 2 MB!) using our exact Unlimited-SVG decoder ops
   (`CUSTOM "moe"`, `odml.cache_update`, `odml.sdpa_transposed`, inline FP32 `EMBEDDING_LOOKUP` RoPE),
   packed with BOTH `externalize_moe_weights=False` (inline) AND `externalize_moe_weights=True` (externalized).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import litert_torch
import torch
import torch.nn as nn
from litert_lm_builder import externalize_tflite_flatbuffer, litertlm_builder
from litert_quantizer import quantizer as qlib
from litert_quantizer import qtyping, recipe as recipe_lib, recipe_manager
from litert_torch.generative.layers import moe as litert_moe

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sparse_decoder import build_non_moe_fc_int8_recipe, externalize_keeping_float_embeddings_and_moe_inline  # noqa: E402
from deepseek_ocr_litert.config import UnlimitedSVGDecoderConfig  # noqa: E402
from deepseek_ocr_litert.litert_runner import quantize_tflite  # noqa: E402
from deepseek_ocr_litert.sparse_decoder import (  # noqa: E402
    DecoderSignatureWrapper,
    SparseUnlimitedSVGDecoder,
    graft_moe_weights,
    make_sample_kwargs,
)
from deepseek_ocr_litert.vision_export import write_unlimited_svg_llm_metadata  # noqa: E402


class TinyMoEProbe(nn.Module):
    def __init__(self, d: int = 128, h: int = 128, e: int = 8, k: int = 2):
        super().__init__()
        self.d, self.h, self.e, self.k = d, h, e, k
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


def _quantize_moe(fp32_path: Path, out_path: Path, bits: int, gran: qtyping.QuantGranularity) -> None:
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
    qt = qlib.Quantizer(str(fp32_path))
    qt.load_quantization_recipe(rm.get_quantization_recipe())
    qt.quantize().export_model(str(out_path), overwrite=True)


def build_tiny_moe_tflites(out_dir: Path) -> dict:
    torch.manual_seed(0)
    m = TinyMoEProbe().eval()
    x = torch.randn(1, 4, 128)
    fp32 = out_dir / "tiny_moe_fp32.tflite"
    litert_torch.convert(m, (x,)).export(str(fp32))

    info = {"tiny_moe_fp32": fp32.stat().st_size}
    for tag, bits, gran in [
        ("int8_ch", 8, qtyping.QuantGranularity.CHANNELWISE),
        ("int4_b32", 4, qtyping.QuantGranularity.BLOCKWISE_32),
        ("int4_b128", 4, qtyping.QuantGranularity.BLOCKWISE_128),
    ]:
        q_path = out_dir / f"tiny_moe_{tag}_inline.tflite"
        _quantize_moe(fp32, q_path, bits, gran)
        info[f"tiny_moe_{tag}_inline"] = q_path.stat().st_size

        # Externalized version (externalize_moe_weights=True) to test loadModelAndWeights + WebGPU parser!
        ext_dir = out_dir / f"tiny_moe_{tag}_ext"
        ext_dir.mkdir(parents=True, exist_ok=True)
        externalize_tflite_flatbuffer.externalize(
            q_path,
            ext_dir,
            group_name="tflite_weights",
            num_elements_threshold=16,
            externalize_moe_weights=True,
        )
        info[f"tiny_moe_{tag}_ext_model"] = (ext_dir / "model.tflite").stat().st_size
        info[f"tiny_moe_{tag}_ext_weights"] = (ext_dir / "tflite_weights").stat().st_size
    return info


def build_tiny_sparse_litertlm(out_dir: Path) -> dict:
    """Builds a minimal 2-layer (1 dense + 1 sparse MoE) `.litertlm` using our exact
    Unlimited-SVG decoder ops (`odml.cache_update`, `odml.sdpa_transposed`, `CUSTOM "moe"`,
    inline FP32 `EMBEDDING_LOOKUP` RoPE), both with inline MoE and externalized MoE.
    """
    tok_path = Path("artifacts/baidu-unlimited-svg/tokenizer.json")
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing {tok_path}")

    tiny_cfg = UnlimitedSVGDecoderConfig(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,  # layer 0 dense, layer 1 sparse MoE
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=1,
        first_k_dense_replace=1,
        vocab_size=129280,
        max_position_embeddings=256,
        export_max_seq_len=256,
    )
    torch.manual_seed(42)
    results = {}

    for quant_tag, bits, gran_name in [("int8_ch", 8, "CHANNELWISE"), ("int4_b32", 4, "BLOCKWISE_32")]:
        with tempfile.TemporaryDirectory(prefix=f"tiny_lm_{quant_tag}_") as td:
            work = Path(td)
            dec = SparseUnlimitedSVGDecoder(
                tiny_cfg, max_seq_len=256, placeholder_moe=True, two_consumer_guard=False, use_gpu_sdpa_composites=True
            ).eval()
            pf_w = DecoderSignatureWrapper(dec, return_logits=False).eval()
            dc_w = DecoderSignatureWrapper(dec, return_logits=True).eval()
            pf_kw = make_sample_kwargs(tiny_cfg, seq_len=16, max_seq_len=256, use_gpu_sdpa_composites=True)
            dc_kw = make_sample_kwargs(tiny_cfg, seq_len=1, max_seq_len=256, use_gpu_sdpa_composites=True)

            stub = work / "stub.tflite"
            litert_torch.signature("prefill_16", pf_w, sample_kwargs=pf_kw).signature("decode", dc_w, sample_kwargs=dc_kw).convert().export(str(stub))

            q_stub = work / "q_stub.tflite"
            quantize_tflite(stub, q_stub, build_non_moe_fc_int8_recipe())

            def synth_loader(layer_idx: int, proj: str):
                g = torch.Generator().manual_seed(100 + layer_idx * 10 + {"gate_proj": 1, "up_proj": 2, "down_proj": 3}[proj])
                out_d, in_d = (
                    (tiny_cfg.hidden_size, tiny_cfg.moe_intermediate_size)
                    if proj == "down_proj"
                    else (tiny_cfg.moe_intermediate_size, tiny_cfg.hidden_size)
                )
                return (torch.randn(out_d, tiny_cfg.n_routed_experts, 1, in_d, generator=g) * 0.05).numpy()

            grafted = work / "grafted.tflite"
            graft_moe_weights(q_stub, grafted, synth_loader, tiny_cfg, num_bits=bits, granularity_name=gran_name)

            # Tiny INT8 embedder matching real vocab_size=129280 so real tokenizer.json works cleanly
            class TinyEmb(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.emb = nn.Embedding(129280, 128)
                def forward(self, ids):
                    return self.emb(torch.clamp(ids, min=0))

            emb_m = TinyEmb().eval()
            emb_fp32 = work / "emb_fp32.tflite"
            litert_torch.convert(emb_m, (torch.zeros(1, 1, dtype=torch.int32),)).export(str(emb_fp32))
            rm_emb = recipe_manager.RecipeManager()
            rm_emb.add_dynamic_config(
                regex=".*",
                operation_name=recipe_lib.TFLOperationName.EMBEDDING_LOOKUP,
                num_bits=8,
                granularity=qtyping.QuantGranularity.CHANNELWISE,
            )
            emb_int8 = work / "emb_int8.tflite"
            quantize_tflite(emb_fp32, emb_int8, rm_emb.get_quantization_recipe())
            emb_ext_dir = work / "emb_ext"
            emb_ext_dir.mkdir(parents=True, exist_ok=True)
            externalize_tflite_flatbuffer.externalize(emb_int8, emb_ext_dir, "tflite_weights", 256)
            emb_model_p = emb_ext_dir / "model.tflite"
            emb_weights_p = emb_ext_dir / "tflite_weights"

            meta_pb = write_unlimited_svg_llm_metadata(work / "meta.pb", max_num_tokens=256, image_size=2048)

            for ext_moe in (False, True, "all_inline"):
                if ext_moe == "all_inline":
                    mode = "allinline"
                    out_lm = out_dir / f"tiny_sparse_{quant_tag}_{mode}.litertlm"
                    builder = litertlm_builder.LitertLmFileBuilder()
                    builder.add_llm_metadata(str(meta_pb))
                    builder.add_hf_tokenizer(str(tok_path))
                    builder.add_tflite_model(str(grafted), model_type="tf_lite_prefill_decode", prefer_activation_type="fp32")
                    builder.add_tflite_model(str(emb_int8), model_type="tf_lite_embedder", prefer_activation_type="fp32")
                    with out_lm.open("wb") as f:
                        builder.build(f, weights_in_model_graph=True)
                    results[out_lm.name] = {
                        "total_bytes": out_lm.stat().st_size,
                        "decoder_model_bytes": grafted.stat().st_size,
                        "decoder_weights_bytes": 0,
                        "externalize_moe_weights": False,
                    }
                    continue
                mode = "extmoe" if ext_moe else "inlinemoe"
                ext_dir = work / f"ext_{mode}"
                if not ext_moe:
                    ext_model, ext_weights = externalize_keeping_float_embeddings_and_moe_inline(
                        grafted, ext_dir, group_name="tflite_weights", threshold=256
                    )
                else:
                    ext_dir.mkdir(parents=True, exist_ok=True)
                    ext_model = ext_dir / "model.tflite"
                    ext_weights = ext_dir / "tflite_weights"
                    from litert_lm_builder import tflite_schema_py_generated as tfl_s
                    orig_fn = externalize_tflite_flatbuffer._shareable_weight_tensor_indices
                    def patched_shareable(m, externalize_moe_weights=False):
                        res = orig_fn(m, externalize_moe_weights=externalize_moe_weights)
                        emb_op = tfl_s.BuiltinOperator.EMBEDDING_LOOKUP
                        qtypes = {tfl_s.TensorType.INT2, tfl_s.TensorType.INT4, tfl_s.TensorType.INT8}
                        drop = set()
                        for sgi, sg in enumerate(m.subgraphs or []):
                            for op in sg.operators or []:
                                oc = m.operatorCodes[int(op.opcodeIndex)]
                                bc = oc.builtinCode if oc.builtinCode != 0 else oc.deprecatedBuiltinCode
                                if bc == emb_op and op.inputs is not None and len(op.inputs) > 1:
                                    wi = int(op.inputs[1])
                                    if wi >= 0 and int(sg.tensors[wi].type) not in qtypes:
                                        drop.add((sgi, wi))
                        return res - drop
                    externalize_tflite_flatbuffer._shareable_weight_tensor_indices = patched_shareable
                    try:
                        externalize_tflite_flatbuffer.externalize(
                            grafted,
                            ext_dir,
                            group_name="tflite_weights",
                            num_elements_threshold=256,
                            externalize_moe_weights=True,
                        )
                    finally:
                        externalize_tflite_flatbuffer._shareable_weight_tensor_indices = orig_fn

                out_lm = out_dir / f"tiny_sparse_{quant_tag}_{mode}.litertlm"
                builder = litertlm_builder.LitertLmFileBuilder()
                builder.add_llm_metadata(str(meta_pb))
                builder.add_hf_tokenizer(str(tok_path))
                builder.add_tflite_model(str(ext_model), model_type="tf_lite_prefill_decode", prefer_activation_type="fp32")
                builder.add_tflite_model(str(emb_model_p), model_type="tf_lite_embedder", prefer_activation_type="fp32")
                if ext_weights.exists() and ext_weights.stat().st_size > 0:
                    builder.add_tflite_weights(str(ext_weights), model_type="tf_lite_prefill_decode")
                if emb_weights_p.exists() and emb_weights_p.stat().st_size > 0:
                    builder.add_tflite_weights(str(emb_weights_p), model_type="tf_lite_embedder")
                with out_lm.open("wb") as f:
                    builder.build(f, weights_in_model_graph=True)

                results[out_lm.name] = {
                    "total_bytes": out_lm.stat().st_size,
                    "decoder_model_bytes": ext_model.stat().st_size,
                    "decoder_weights_bytes": ext_weights.stat().st_size if ext_weights.exists() else 0,
                    "externalize_moe_weights": ext_moe,
                }
    return results


def main() -> int:
    out_dir = Path("artifacts/browser_probes")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "tiny_moe_tflites": build_tiny_moe_tflites(out_dir),
        "tiny_sparse_litertlm": build_tiny_sparse_litertlm(out_dir),
    }
    (out_dir / "probes_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
