#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal streaming image-to-SVG example using unmodified upstream `litert-lm`.

Usage (standalone):
    uv run --no-project --python 3.12 --with litert-lm==0.21.0 --with pillow \\
        python generate_svg.py \\
        --model unlimited-svg-m5-16k-int4_b32.litertlm \\
        --image samples/play_icon.png \\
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


DRAWABLE_SVG_TAGS = frozenset(
    {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "use"}
)


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower() if isinstance(tag, str) else ""


def detect_model_max_num_tokens(model_path: Path, default: int = 8192) -> int:
    """Auto-detect native max_context_tokens from .litertlm metadata via lm.ModelInfo."""
    try:
        with lm.ModelInfo(str(model_path)) as info:
            ctx = getattr(info, "max_context_tokens", None)
            if isinstance(ctx, int) and ctx > 0:
                return ctx
    except Exception:
        pass
    return default


def prepare_canvas_2048(image_path: Path, out_png: Path) -> Path:
    """Reproduces Baidu Unlimited-SVG's exact 2048x2048 global-view preprocessing:
    EXIF auto-orientation -> alpha composited on white -> bicubic pad with (127, 127, 127).
    """
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            img = bg
        else:
            img = img.convert("RGB")
        padded = ImageOps.pad(
            img, (2048, 2048), method=Image.Resampling.BICUBIC, color=(127, 127, 127)
        )
        padded.save(out_png)
    return out_png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to Unlimited-SVG .litertlm artifact.")
    parser.add_argument("--image", type=Path, required=True, help="Input raster image (PNG, JPEG, WebP).")
    parser.add_argument("--out", type=Path, required=True, help="Output .svg path.")
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu", help="Execution backend (default: gpu).")
    parser.add_argument("--threads", type=int, default=8, help="CPU thread count when --backend=cpu.")
    parser.add_argument(
        "--max-num-tokens",
        type=int,
        default=None,
        help="Match artifact profile (4096, 8192, 16384, 32768; auto-detected from .litertlm if omitted).",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Max generated SVG tokens (default: max(512, max_num_tokens - 1200)).",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".litertlm_cache"), help="Persistent GPU shader/weight cache.")
    parser.add_argument("--stream", action="store_true", help="Print SVG tokens to stdout as they stream.")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")

    max_num_tokens = (
        args.max_num_tokens
        if args.max_num_tokens is not None
        else detect_model_max_num_tokens(args.model, default=8192)
    )
    if max_num_tokens <= 0:
        parser.error(f"--max-num-tokens must be positive, got {max_num_tokens}")

    max_output_tokens = (
        args.max_output_tokens
        if args.max_output_tokens is not None
        else max(512, max_num_tokens - 1200)
    )
    if max_output_tokens <= 0:
        parser.error(f"--max-output-tokens must be positive, got {max_output_tokens}")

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
            max_num_tokens=max_num_tokens,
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
            with engine.create_conversation(max_output_tokens=max_output_tokens) as chat:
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
    match = re.search(r"<svg\b.*</svg>", text, flags=re.DOTALL | re.IGNORECASE)
    if not match:
        print(f"\nERROR: Incomplete SVG output ({len(chunks)} chunks; consider using a 16K/32K profile).", file=sys.stderr)
        return 1

    svg = match.group()
    if re.search(r"<!\s*(DOCTYPE|ENTITY)\b", svg, flags=re.IGNORECASE):
        print("\nERROR: Disallowed DOCTYPE/ENTITY declaration in generated SVG.", file=sys.stderr)
        return 1

    try:
        root = ET.fromstring(svg)
    except ET.ParseError as exc:
        print(f"\nERROR: Invalid XML in generated SVG: {exc}", file=sys.stderr)
        return 1

    if _local_tag(root.tag) != "svg":
        print(f"\nERROR: Expected root <svg> element, got <{root.tag}>.", file=sys.stderr)
        return 1
    if not any(_local_tag(el.tag) in DRAWABLE_SVG_TAGS for el in root.iter()):
        print("\nERROR: Generated SVG contains no drawable elements.", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg, encoding="utf-8")

    ttft_s = (t_first - t_gen0) if t_first is not None else (t_end - t_gen0)
    out_tok = int(getattr(binfo, "last_decode_token_count", len(chunks)))
    dec_tps = float(getattr(binfo, "last_decode_tokens_per_second", 0.0))
    print(
        f"\nSaved valid SVG ({len(svg)} chars, {out_tok} tokens, ctx={max_num_tokens}) -> {args.out}\n"
        f"  init={init_s:.2f}s | wall_ttft={ttft_s:.2f}s | decode={dec_tps:.1f} tok/s | total={t_end - t0:.2f}s",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
