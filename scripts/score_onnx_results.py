#!/usr/bin/env python3
"""Score saved SVGs from `scripts/benchmark_onnx_browser.mjs` using the project's
exact SVG validator and headless Chrome SSIM/PSNR/text-recall evaluator.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from deepseek_ocr_litert.svg_validation import validate_svg_generation
from deepseek_ocr_litert.visual_eval import evaluate_svg_visual_similarity


def main() -> int:
    in_path = Path("artifacts/bench_onnx_webgpu_results.json")
    out_path = Path("artifacts/bench_onnx_webgpu_scored.json")
    ren_dir = Path("artifacts/bench_onnx_renders")
    onnx_dir = Path("artifacts/linoyts-unlimited-svg-onnx/onnx")
    manifest = json.loads(Path("tests/fixtures/eval_manifest.json").read_text())
    expected_labels = {f["file"]: f.get("expected_labels", []) for f in manifest}

    report = json.loads(in_path.read_text())
    model_bytes = sum(p.stat().st_size for p in onnx_dir.glob("*") if p.is_file())
    report["model_size_gb"] = round(model_bytes / 1e9, 3)

    for r in report["results"]:
        sp = Path(r["svg_path"]) if r.get("svg_path") else None
        text = sp.read_text(encoding="utf-8") if sp and sp.exists() else r.get("raw_text", "")
        r.pop("raw_text", None)
        vrep = validate_svg_generation(text, output_tokens=r["out_tokens"], max_output_tokens=7000)
        r["svg_valid"] = vrep.valid
        r["xml_valid"] = vrep.xml_valid
        r["svg_chars"] = vrep.svg_chars
        r["svg_elements"] = vrep.element_count
        r["is_repetitive"] = vrep.is_repetitive
        r["hit_output_cap"] = vrep.hit_output_cap
        r["validation_errors"] = list(vrep.errors)

        if sp and sp.exists():
            img_path = Path("tests/fixtures") / r["image"]
            ren_p = ren_dir / f"onnx_{img_path.stem}_{r['cache_state']}.png"
            ve = evaluate_svg_visual_similarity(
                img_path, text, expected_labels=expected_labels.get(r["image"], []), save_render_path=ren_p
            )
            r["visual_eval"] = ve.to_dict()
        else:
            r["visual_eval"] = {}

        ve_d = r["visual_eval"]
        tf_rec = ve_d.get("text_fidelity", {}).get("recall") if ve_d else None
        print(
            f"  [ONNX-WebGPU | {r['cache_state']:4s} | {r['image']:22s}] "
            f"init={r['init_s']:5.2f}s ttft={r['wall_ttft_s']:5.2f}s tok={r['out_tokens']:5d} "
            f"dec={r['decode_tok_s']:5.1f}t/s wall={r['wall_total_s']:5.1f}s "
            f"valid={str(r['svg_valid']):5s} SSIM={ve_d.get('ssim', -1):.4f} "
            f"text_rec={tf_rec}",
            flush=True,
        )

    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved scored ONNX WebGPU report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
