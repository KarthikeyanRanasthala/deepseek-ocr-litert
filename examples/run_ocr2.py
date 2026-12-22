#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal streaming document OCR example for DeepSeek-OCR-2 using unmodified upstream `litert-lm`.

Usage (standalone):
    uv run --no-project --python 3.12 --with litert-lm==0.21.0 --with pillow \\
        python examples/run_ocr2.py \\
        --model artifacts/deepseek-ocr-2-8k-int4_b32.litertlm \\
        --image path/to/document.png \\
        --mode markdown \\
        --stream
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import litert_lm as lm
from PIL import Image, ImageOps, UnidentifiedImageError


# Stripped prompt suffixes matching upstream `modeling_deepseekocr2.py:251-252` (`.strip()`).
OCR_PROMPT_MODES: dict[str, str] = {
    "markdown": "\n<|grounding|>Convert the document to markdown.",
    "ocr": "\n<|grounding|>OCR this image.",
    "free": "\nFree OCR.",
    "figure": "\nParse the figure.",
    "layout": "\n<|grounding|>Given the layout of the image.",
}


def detect_model_max_num_tokens(model_path: Path, default: int = 8192) -> int:
    try:
        with lm.ModelInfo(str(model_path)) as info:
            ctx = getattr(info, "max_context_tokens", None)
            if isinstance(ctx, int) and ctx > 0:
                return ctx
    except Exception:
        pass
    return default


def prepare_canvas(image_path: Path, out_png: Path, image_size: int = 1024) -> Path:
    """Prepares a square RGB input canvas for DeepSeek-OCR-2 global-view inference.

    EXIF auto-orientation -> alpha composited on white -> bicubic letterbox pad with
    neutral gray `(127, 127, 127)` for 1024x1024 global-view bundles (or direct bicubic
    square resize for non-crop 768x768 bundles, matching upstream `modeling_deepseekocr2.py`).
    """
    try:
        with Image.open(image_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                img = bg
            else:
                img = img.convert("RGB")
            if image_size == 768:
                canvas = img.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)
            else:
                canvas = ImageOps.pad(
                    img,
                    (image_size, image_size),
                    method=Image.Resampling.BICUBIC,
                    color=(127, 127, 127),
                )
            canvas.save(out_png)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Failed to read input image {image_path}: {exc}") from exc
    return out_png


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to DeepSeek-OCR-2 .litertlm artifact.")
    parser.add_argument("--image", type=Path, required=True, help="Input document image (PNG, JPEG, WebP).")
    parser.add_argument(
        "--mode",
        choices=sorted(OCR_PROMPT_MODES),
        default="markdown",
        help="Built-in DeepSeek-OCR-2 prompt mode (ignored if --prompt is given).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Custom prompt suffix after <image_soft_token> (for preset prompts, prefer --mode free|markdown|ocr|figure|layout).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional file path to save extracted text/markdown.")
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu", help="Execution backend (default: gpu).")
    parser.add_argument("--threads", type=int, default=8, help="CPU thread count when --backend=cpu.")
    parser.add_argument(
        "--image-size",
        type=int,
        choices=(1024, 768),
        default=1024,
        help="Preprocess canvas size matching the bundle's exported vision resolution (1024 for released bundles).",
    )
    parser.add_argument("--max-num-tokens", type=int, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path(".litertlm_cache"))
    parser.add_argument("--stream", action="store_true", help="Stream tokens to stdout.")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    if args.image_size == 768 and "768" not in args.model.name:
        print(
            "Warning: --image-size 768 uses direct square resize for 768px bundles; released 1024px bundles expect --image-size 1024.",
            file=sys.stderr,
        )

    if args.max_num_tokens is not None and args.max_num_tokens <= 0:
        parser.error(f"--max-num-tokens must be > 0 (got {args.max_num_tokens})")
    if args.max_output_tokens is not None and args.max_output_tokens <= 0:
        parser.error(f"--max-output-tokens must be > 0 (got {args.max_output_tokens})")
    if args.threads <= 0:
        parser.error(f"--threads must be > 0 (got {args.threads})")

    max_num_tokens = (
        args.max_num_tokens
        if args.max_num_tokens is not None
        else detect_model_max_num_tokens(args.model, default=8192)
    )
    max_output_tokens = (
        args.max_output_tokens
        if args.max_output_tokens is not None
        else max(512, max_num_tokens - 384)
    )
    prompt_suffix = args.prompt.rstrip() if args.prompt is not None else OCR_PROMPT_MODES[args.mode]
    full_prompt = (
        prompt_suffix
        if "<image_soft_token>" in prompt_suffix
        else f"<image_soft_token>{prompt_suffix}"
    )

    be = lm.Backend.GPU() if args.backend == "gpu" else lm.Backend.CPU(thread_count=args.threads)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="deepseek_ocr2_") as td:
        try:
            prep_png = prepare_canvas(args.image, Path(td) / "canvas.png", image_size=args.image_size)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        t0 = time.perf_counter()
        try:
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
                    lm.Contents.of(lm.Content.ImageFile(str(prep_png)), full_prompt)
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
        except Exception as exc:
            print(f"ERROR: Failed to run LiteRT-LM model {args.model}: {exc}", file=sys.stderr)
            return 1

    text = "".join(chunks)
    if args.stream:
        sys.stdout.write("\n")
    else:
        print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")

    ttft_s = (t_first - t_gen0) if t_first is not None else (t_end - t_gen0)
    prefill_tps = getattr(binfo, "last_prefill_tokens_per_second", 0.0)
    decode_tps = getattr(binfo, "last_decode_tokens_per_second", 0.0)
    out_tok = getattr(binfo, "last_decode_token_count", len(chunks))
    print(
        f"[metrics] init={init_s:.2f}s ttft={ttft_s:.2f}s wall={t_end - t_gen0:.2f}s "
        f"prefill={prefill_tps:.1f} tok/s decode={decode_tps:.1f} tok/s out_tokens={out_tok}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
