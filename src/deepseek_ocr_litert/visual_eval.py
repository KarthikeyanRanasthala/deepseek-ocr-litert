"""Rendered SVG visual similarity (SSIM, PSNR, pixel MAE) and text fidelity evaluator.

Uses local headless Google Chrome (when available) or macOS `qlmanage` fallback to rasterize
generated SVGs to PNG at matching dimensions, then computes perceptual and pixel metrics
against the source input image plus XML `<text>` recall against ground-truth labels.
"""

from __future__ import annotations

import dataclasses
import math
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import uniform_filter


CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def _extract_svg_viewbox_size(svg_text: str) -> tuple[int, int]:
    """Extracts intrinsic aspect ratio (width, height) from an SVG root tag."""
    try:
        root = ET.fromstring(svg_text)
        vb = root.attrib.get("viewBox")
        if vb:
            parts = [float(x) for x in re.split(r"[\s,]+", vb.strip()) if x]
            if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
                return max(1, int(round(parts[2]))), max(1, int(round(parts[3])))
        w_s = re.sub(r"[^0-9.]", "", root.attrib.get("width", ""))
        h_s = re.sub(r"[^0-9.]", "", root.attrib.get("height", ""))
        if w_s and h_s and float(w_s) > 0 and float(h_s) > 0:
            return max(1, int(round(float(w_s)))), max(1, int(round(float(h_s))))
    except Exception:
        pass
    return 512, 512


def rasterize_svg_to_png(svg_text: str, out_png: Path, width: int = 512, height: int = 512) -> Path:
    """Rasterizes an SVG string onto a white canvas at `(width, height)` via headless Chrome."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if CHROME_BIN.exists():
        with tempfile.TemporaryDirectory(prefix="svg_render_") as td:
            html_path = Path(td) / "render.html"
            # Fit SVG preserving aspect ratio centered on white canvas
            html = (
                "<!doctype html><html><head><meta charset='utf-8'><style>"
                f"html,body{{margin:0;padding:0;width:{width}px;height:{height}px;"
                "background:#ffffff;overflow:hidden;display:flex;align-items:center;justify-content:center;}"
                f"svg{{max-width:{width}px;max-height:{height}px;width:100%;height:100%;display:block;}}"
                "</style></head><body>"
                f"{svg_text}"
                "</body></html>"
            )
            html_path.write_text(html, encoding="utf-8")
            cmd = [
                str(CHROME_BIN),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                f"--window-size={width},{height}",
                f"--screenshot={out_png}",
                html_path.as_uri(),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if proc.returncode == 0 and out_png.exists() and out_png.stat().st_size > 0:
                img = Image.open(out_png).convert("RGB")
                if img.size != (width, height):
                    img = img.resize((width, height), Image.Resampling.BICUBIC)
                    img.save(out_png)
                return out_png

    # Fallback: macOS qlmanage
    if shutil.which("qlmanage"):
        with tempfile.TemporaryDirectory(prefix="svg_ql_") as td:
            svg_p = Path(td) / "input.svg"
            svg_p.write_text(svg_text, encoding="utf-8")
            subprocess.run(
                ["qlmanage", "-t", "-s", str(max(width, height)), "-o", td, str(svg_p)],
                capture_output=True,
                timeout=30,
                check=True,
            )
            thumb = Path(td) / "input.svg.png"
            img = Image.open(thumb)
            if img.mode in ("RGBA", "LA"):
                bg = Image.new("RGB", img.size, (255, 255, 255))
                bg.paste(img.convert("RGBA"), mask=img.convert("RGBA").getchannel("A"))
                img = bg
            else:
                img = img.convert("RGB")
            img = ImageOps.pad(img, (width, height), method=Image.Resampling.BICUBIC, color=(255, 255, 255))
            img.save(out_png)
            return out_png

    raise RuntimeError("No SVG rasterizer available (Google Chrome or qlmanage required).")


def _load_rgb_white_bg(path: Path) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(path))
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert("RGB")


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray, win_size: int = 7) -> float:
    """Computes mean structural similarity (SSIM) over RGB images in [0, 255]."""
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    scores = []
    for ch in range(3):
        x = a[..., ch]
        y = b[..., ch]
        mu_x = uniform_filter(x, size=win_size)
        mu_y = uniform_filter(y, size=win_size)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x2 = np.maximum(uniform_filter(x * x, size=win_size) - mu_x2, 0.0)
        sigma_y2 = np.maximum(uniform_filter(y * y, size=win_size) - mu_y2, 0.0)
        sigma_xy = uniform_filter(x * y, size=win_size) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        scores.append(float(np.mean(num / (den + 1e-12))))
    return float(np.mean(scores))


def extract_svg_text_tokens(svg_text: str) -> list[str]:
    """Extracts visible text strings from `<text>` / `<tspan>` elements in an SVG."""
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return []
    out: list[str] = []
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag in ("text", "tspan"):
            txt = "".join(el.itertext()).strip()
            if txt:
                out.append(txt)
    return out


def compute_text_fidelity(svg_text: str, expected_labels: list[str]) -> dict[str, Any]:
    """Measures exact and case-insensitive substring recall of expected text labels in SVG `<text>`."""
    if not expected_labels:
        return {"expected_count": 0, "matched_count": 0, "recall": None, "extracted_texts": extract_svg_text_tokens(svg_text)}
    extracted = extract_svg_text_tokens(svg_text)
    joined = " ".join(extracted).lower()
    raw_lower = svg_text.lower()
    matched = []
    for lbl in expected_labels:
        norm = lbl.strip().lower()
        if norm in joined or norm in raw_lower:
            matched.append(lbl)
    return {
        "expected_count": len(expected_labels),
        "matched_count": len(matched),
        "recall": round(len(matched) / len(expected_labels), 4),
        "matched_labels": matched,
        "extracted_texts": extracted[:30],
    }


@dataclasses.dataclass(frozen=True)
class VisualEvalResult:
    ssim: float
    psnr_db: float
    pixel_mae: float
    eval_size: tuple[int, int]
    text_fidelity: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def evaluate_svg_visual_similarity(
    source_image_path: Path,
    svg_text: str,
    *,
    expected_labels: list[str] | None = None,
    max_side: int = 512,
    save_render_path: Path | None = None,
) -> VisualEvalResult:
    """Rasterizes `svg_text` to match `source_image_path` dimensions and computes SSIM, PSNR, MAE, text recall."""
    src_img = _load_rgb_white_bg(source_image_path)
    sw, sh = src_img.size
    scale = min(max_side / max(sw, sh), 1.0)
    ew = max(64, int(round(sw * scale)))
    eh = max(64, int(round(sh * scale)))
    src_resized = src_img.resize((ew, eh), Image.Resampling.BICUBIC)
    src_arr = np.asarray(src_resized, dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="vis_eval_") as td:
        render_p = save_render_path or (Path(td) / "rendered.png")
        rasterize_svg_to_png(svg_text, render_p, width=ew, height=eh)
        ren_arr = np.asarray(Image.open(render_p).convert("RGB").resize((ew, eh), Image.Resampling.BICUBIC), dtype=np.float32)

    mse = float(np.mean((src_arr - ren_arr) ** 2))
    psnr = 100.0 if mse < 1e-10 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))
    mae = float(np.mean(np.abs(src_arr - ren_arr)) / 255.0)
    ssim = compute_ssim(src_arr, ren_arr)
    tf = compute_text_fidelity(svg_text, expected_labels or [])
    return VisualEvalResult(
        ssim=round(ssim, 4),
        psnr_db=round(psnr, 2),
        pixel_mae=round(mae, 4),
        eval_size=(ew, eh),
        text_fidelity=tf,
    )
