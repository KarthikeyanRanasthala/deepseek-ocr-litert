#!/usr/bin/env python3
"""Expanded Milestone 4 & 5 `.litertlm` evaluation suite across all 8 fixtures.

Measures latency, throughput, cold/warm init, host RSS & unified `phys_footprint`,
zero GPU->CPU fallback, SVG validity/completion, rendered visual similarity (SSIM,
PSNR, pixel MAE via headless Chrome), and XML `<text>` label recall.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_litertlm  # noqa: E402
from deepseek_ocr_litert.visual_eval import evaluate_svg_visual_similarity  # noqa: E402


def eval_models(
    models: list[Path],
    manifest_path: Path,
    *,
    max_ctx: int = 8192,
    max_out: int = 7000,
    svg_dir: Path,
    render_dir: Path,
    out_json: Path,
    only_fixtures: list[str] | None = None,
    decoder_backend: str = "gpu",
    vision_backend: str = "gpu",
) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text())
    if only_fixtures:
        allowed = set(only_fixtures)
        manifest = [m for m in manifest if m["file"] in allowed]

    all_rows: list[dict[str, Any]] = []
    for model_path in models:
        tag = model_path.stem
        size_gb = round(model_path.stat().st_size / 1e9, 3)
        with tempfile.TemporaryDirectory(prefix=f"exp_eval_{tag}_") as cdir_s:
            cdir = Path(cdir_s)
            # Cold run on first fixture
            first = manifest[0]
            first_img = manifest_path.parent / first["file"]
            print(f"\n>>> [{tag} ({size_gb} GB)] COLD {first['file']} (ctx={max_ctx}, max_out={max_out})", flush=True)
            cold_svg = svg_dir / f"{tag}_{first_img.stem}_cold.svg"
            r_cold = benchmark_litertlm.run_one(
                model_path,
                first_img,
                decoder_backend=decoder_backend,
                vision_backend=vision_backend,
                max_ctx=max_ctx,
                max_out=max_out,
                cache_dir=cdir,
                out_svg=cold_svg,
            )
            r_cold["cache_state"] = "cold"
            r_cold["category"] = first["category"]
            r_cold["model_size_gb"] = size_gb
            if r_cold.get("status") == "ok" and cold_svg.exists():
                r_cold["non_decoder_ttft_s"] = round(r_cold["wall_ttft_s"] - r_cold["decoder_ttft_s"], 3)
                ve = evaluate_svg_visual_similarity(
                    first_img,
                    cold_svg.read_text(encoding="utf-8"),
                    expected_labels=first.get("expected_labels", []),
                    save_render_path=render_dir / f"{tag}_{first_img.stem}_cold.png",
                )
                r_cold["visual_eval"] = ve.to_dict()
            all_rows.append(r_cold)
            _print_row(tag, r_cold)
            if r_cold.get("status") != "ok":
                continue

            # Warm runs across all fixtures in manifest
            for item in manifest:
                img_p = manifest_path.parent / item["file"]
                warm_svg = svg_dir / f"{tag}_{img_p.stem}_warm.svg"
                r_warm = benchmark_litertlm.run_one(
                    model_path,
                    img_p,
                    decoder_backend=decoder_backend,
                    vision_backend=vision_backend,
                    max_ctx=max_ctx,
                    max_out=max_out,
                    cache_dir=cdir,
                    out_svg=warm_svg,
                )
                r_warm["cache_state"] = "warm"
                r_warm["category"] = item["category"]
                r_warm["model_size_gb"] = size_gb
                if r_warm.get("status") == "ok":
                    r_warm["non_decoder_ttft_s"] = round(r_warm["wall_ttft_s"] - r_warm["decoder_ttft_s"], 3)
                    if warm_svg.exists():
                        ve = evaluate_svg_visual_similarity(
                            img_p,
                            warm_svg.read_text(encoding="utf-8"),
                            expected_labels=item.get("expected_labels", []),
                            save_render_path=render_dir / f"{tag}_{img_p.stem}_warm.png",
                        )
                        r_warm["visual_eval"] = ve.to_dict()
                all_rows.append(r_warm)
                _print_row(tag, r_warm)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(all_rows, indent=2) + "\n")
    print(f"\nSaved expanded evaluation report to {out_json}", flush=True)
    return all_rows


def _print_row(tag: str, r: dict[str, Any]) -> None:
    if r.get("status") != "ok":
        print(f"  [{tag} | {r.get('cache_state','?'):4s} | {r.get('image','?'):24s}] {r.get('status')}", flush=True)
        return
    ve = r.get("visual_eval", {})
    ssim = ve.get("ssim", -1.0)
    psnr = ve.get("psnr_db", -1.0)
    tf = ve.get("text_fidelity", {})
    recall = tf.get("recall")
    rec_s = f" txt={recall:.2f}" if recall is not None else ""
    mem = r.get("memory", {})
    print(
        f"  [{r['cache_state']:4s} | {r['image']:24s}] init={r['init_s']:5.2f}s "
        f"vis={r.get('non_decoder_ttft_s',-1):5.2f}s dec_ttft={r['decoder_ttft_s']:4.2f}s "
        f"wall_ttft={r['wall_ttft_s']:5.2f}s tok={r['out_tokens']:5d} dec={r['decode_tok_s']:6.1f}t/s "
        f"phys={mem.get('phys_footprint_gb',-1):4.2f}GB valid={str(r['svg_valid']):5s} "
        f"fb={r.get('gpu_cpu_fallback_detected')} SSIM={ssim:.4f} PSNR={psnr:5.1f}dB{rec_s}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, default=Path("tests/fixtures/eval_manifest.json"))
    parser.add_argument("--only-fixtures", nargs="*", default=None)
    parser.add_argument("--max-ctx", type=int, default=8192)
    parser.add_argument("--max-out", type=int, default=7000)
    parser.add_argument("--svg-dir", type=Path, default=Path("artifacts/milestone4_svgs"))
    parser.add_argument("--render-dir", type=Path, default=Path("artifacts/milestone4_renders"))
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/milestone4_expanded_eval.json"))
    args = parser.parse_args()

    eval_models(
        args.models,
        args.manifest,
        max_ctx=args.max_ctx,
        max_out=args.max_out,
        svg_dir=args.svg_dir,
        render_dir=args.render_dir,
        out_json=args.out_json,
        only_fixtures=args.only_fixtures,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
