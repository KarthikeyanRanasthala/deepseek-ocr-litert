#!/usr/bin/env python3
"""Minimal streaming image-to-SVG example using unmodified upstream `litert-lm`.

Usage:
    uv run python examples/generate_svg.py \
        --model artifacts/unlimited-svg-m4-8k-int4_b32.litertlm \
        --image tests/fixtures/play_icon.png \
        --out output.svg
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import litert_lm as lm
from PIL import Image, ImageOps


def prepare_canvas_2048(image_path: Path, out_png: Path) -> Path:
    """Reproduces Baidu Unlimited-SVG's exact 2048x2048 global-view preprocessing:
    EXIF auto-orientation -> alpha composited on white -> bicubic pad with (127, 127, 127).
    """
    img = ImageOps.exif_transpose(Image.open(image_path))
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        img = bg
    else:
        img = img.convert("RGB")
    padded = ImageOps.pad(img, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    padded.save(out_png)
    return out_png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to Unlimited-SVG .litertlm artifact.")
    parser.add_argument("--image", type=Path, required=True, help="Input raster image (PNG, JPEG, WebP).")
    parser.add_argument("--out", type=Path, required=True, help="Output .svg path.")
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu", help="Execution backend (default: gpu).")
    parser.add_argument("--threads", type=int, default=8, help="CPU thread count when --backend=cpu.")
    parser.add_argument("--max-num-tokens", type=int, default=8192, help="Match artifact profile (8192, 16384, 32768).")
    parser.add_argument("--max-output-tokens", type=int, default=7000, help="Max generated SVG tokens.")
    parser.add_argument("--cache-dir", type=Path, default=Path(".litertlm_cache"), help="Persistent GPU shader/weight cache.")
    parser.add_argument("--stream", action="store_true", help="Print SVG tokens to stdout as they stream.")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    be = lm.Backend.GPU() if args.backend == "gpu" else lm.Backend.CPU(thread_count=args.threads)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="unlimited_svg_") as td:
        prep_png = prepare_canvas_2048(args.image, Path(td) / "canvas_2048.png")
        t0 = time.perf_counter()
        # IMPORTANT: Do NOT override decoder activation precision to FLOAT16;
        # the artifact specifies fp32 decoder activations and fp16 vision activations per section.
        with lm.Engine(
            str(args.model),
            backend=be,
            vision_backend=be,
            max_num_images=1,
            max_num_tokens=args.max_num_tokens,
            cache_dir=str(args.cache_dir),
            enable_benchmark=True,
        ) as engine:
            init_s = time.perf_counter() - t0
            msg = lm.Message.user(
                lm.Contents.of(lm.Content.ImageFile(str(prep_png)), "<image_soft_token> SVG:")
            )
            t_gen0 = time.perf_counter()
            t_first = None
            chunks: list[str] = []
            with engine.create_conversation(max_output_tokens=args.max_output_tokens) as chat:
                for chunk in chat.send_message_stream(msg):
                    if t_first is None:
                        t_first = time.perf_counter()
                    piece = str(chunk)
                    chunks.append(piece)
                    if args.stream:
                        sys.stdout.write(piece)
                        sys.stdout.flush()
                binfo = chat.get_benchmark_info()
            t_end = time.perf_counter()

    text = "".join(chunks)
    match = re.search(r"<svg\b.*?</svg>", text, flags=re.DOTALL)
    if not match:
        print(f"\nERROR: Incomplete SVG output ({len(chunks)} chunks; consider using a 16K/32K profile).", file=sys.stderr)
        return 1

    svg = match.group()
    try:
        ET.fromstring(svg)
    except ET.ParseError as exc:
        print(f"\nERROR: Invalid XML in generated SVG: {exc}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg, encoding="utf-8")

    ttft_s = (t_first - t_gen0) if t_first is not None else (t_end - t_gen0)
    out_tok = int(getattr(binfo, "last_decode_token_count", len(chunks)))
    dec_tps = float(getattr(binfo, "last_decode_tokens_per_second", 0.0))
    print(
        f"\nSaved valid SVG ({len(svg)} chars, {out_tok} tokens) -> {args.out}\n"
        f"  init={init_s:.2f}s | wall_ttft={ttft_s:.2f}s | decode={dec_tps:.1f} tok/s | total={t_end - t0:.2f}s",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
