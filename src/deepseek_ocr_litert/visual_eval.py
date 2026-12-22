"""Rendered SVG visual similarity (SSIM, PSNR, pixel MAE) and text fidelity evaluator.

Uses local headless Google Chrome (when available) or macOS `qlmanage` fallback to rasterize
generated SVGs onto a square letterbox-matching canvas, crops out the exact `ImageOps.pad`
letterbox region to align pixel-for-pixel with the source image aspect ratio, and computes
perceptual/pixel metrics plus strict XML `<text>`/`<tspan>` recall against ground-truth labels.
"""

from __future__ import annotations

import base64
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

# Reject XML DTD / Entity declarations before any XML parsing or rasterization to prevent
# XML Entity Expansion ("Billion Laughs") and XXE DoS attacks.
_FORBIDDEN_XML_DECL_RE = re.compile(r"<!\s*(?:doctype|entity)\b", re.IGNORECASE)

_CSP_POLICY = "default-src 'none'; img-src data:; style-src 'unsafe-inline'"


def _check_safe_svg_xml(svg_text: str) -> None:
    """Rejects `<!DOCTYPE` and `<!ENTITY` declarations (case-insensitive) to prevent XML DoS."""
    if _FORBIDDEN_XML_DECL_RE.search(svg_text):
        raise ValueError("Unsafe XML declaration rejected: <!DOCTYPE and <!ENTITY are not allowed.")


def _find_tag_end(text: str, start: int) -> int:
    """Finds the closing `>` of an XML tag starting at `start`, honoring quoted attributes in O(N)."""
    n = len(text)
    i = start
    quote: str | None = None
    while i < n:
        ch = text[i]
        if quote is not None:
            if ch == quote:
                quote = None
        elif ch == '"' or ch == "'":
            quote = ch
        elif ch == ">":
            return i
        i += 1
    return -1


def extract_svg_block(raw_text: str) -> str | None:
    """Safely extracts the outermost balanced `<svg>...</svg>` (or self-closing `<svg .../>`) block.

    Guaranteed O(N) worst-case scan (even on adversarial unclosed comments, CDATA, or quotes).
    Properly handles arbitrarily nested `<svg>` elements, XML comments, CDATA sections, and
    quoted attributes. Rejects `<!DOCTYPE` and `<!ENTITY` declarations before scanning.
    """
    _check_safe_svg_xml(raw_text)
    lower = raw_text.lower()
    n = len(raw_text)
    i = 0
    start_idx: int | None = None
    depth = 0

    while i < n:
        lt = raw_text.find("<", i)
        if lt < 0:
            break

        # Skip XML comments in O(N) even when unclosed
        if raw_text.startswith("<!--", lt):
            end = raw_text.find("-->", lt + 4)
            if end < 0:
                break
            i = end + 3
            continue

        # Skip CDATA sections in O(N) even when unclosed
        if raw_text.startswith("<![CDATA[", lt):
            end = raw_text.find("]]>", lt + 9)
            if end < 0:
                break
            i = end + 3
            continue

        # Check closing </svg>
        if raw_text.startswith("</", lt):
            j = lt + 2
            while j < n and raw_text[j].isspace():
                j += 1
            if lower.startswith("svg", j):
                k = j + 3
                while k < n and raw_text[k].isspace():
                    k += 1
                if k < n and raw_text[k] == ">":
                    if depth > 0:
                        depth -= 1
                        if depth == 0 and start_idx is not None:
                            return raw_text[start_idx : k + 1]
                    i = k + 1
                    continue

        # Check opening <svg ...> or self-closing <svg .../>
        j = lt + 1
        while j < n and raw_text[j].isspace():
            j += 1
        if lower.startswith("svg", j):
            after = j + 3
            if after < n and (raw_text[after].isspace() or raw_text[after] in ">/"):
                gt = _find_tag_end(raw_text, after)
                if gt < 0:
                    break
                is_self_closing = raw_text[lt:gt].rstrip().endswith("/")
                if depth == 0:
                    start_idx = lt
                    if is_self_closing:
                        return raw_text[start_idx : gt + 1]
                    depth = 1
                elif not is_self_closing:
                    depth += 1
                i = gt + 1
                continue

        i = lt + 1

    return None


def _normalize_svg_input(svg_text: str) -> str:
    """Validates XML safety and extracts a balanced outer `<svg>` block when present."""
    _check_safe_svg_xml(svg_text)
    extracted = extract_svg_block(svg_text)
    return extracted if extracted is not None else svg_text


def _ensure_svg_xmlns(svg_text: str) -> str:
    """Ensures root `<svg>` declares the SVG XML namespace required for standalone data-URI rendering."""
    m = re.search(r"<svg\b((?:[^<>\"']|\"[^\"]*\"|'[^']*')*)>", svg_text, flags=re.IGNORECASE | re.DOTALL)
    if m and not re.search(r"\bxmlns\s*=", m.group(1), flags=re.IGNORECASE):
        insert_pos = m.start() + 4
        return svg_text[:insert_pos] + ' xmlns="http://www.w3.org/2000/svg"' + svg_text[insert_pos:]
    return svg_text


def _build_rasterize_html(svg_text: str, width: int, height: int) -> str:
    """Builds a CSP-hardened HTML wrapper rendering the SVG strictly via a base64 `<img>` data URI."""
    clean_svg = _normalize_svg_input(svg_text)
    normalized_svg = _ensure_svg_xmlns(clean_svg)
    b64 = base64.b64encode(normalized_svg.encode("utf-8")).decode("ascii")
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{_CSP_POLICY}">'
        "<style>"
        f"html,body{{margin:0;padding:0;width:{width}px;height:{height}px;"
        "background:#ffffff;overflow:hidden;display:flex;align-items:center;justify-content:center;}"
        "</style></head><body>"
        f'<img src="data:image/svg+xml;base64,{b64}" '
        'style="width:100%;height:100%;display:block;object-fit:contain">'
        "</body></html>"
    )


def _build_chrome_cmd(
    html_uri: str,
    out_png: Path,
    width: int,
    height: int,
    user_data_dir: Path | None = None,
) -> list[str]:
    """Builds sandboxed headless Chrome CLI arguments (never uses `--no-sandbox`)."""
    cmd = [
        str(CHROME_BIN),
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=1",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    if user_data_dir is not None:
        cmd.append(f"--user-data-dir={user_data_dir}")
    cmd.extend(
        [
            f"--window-size={width},{height}",
            f"--screenshot={out_png}",
            html_uri,
        ]
    )
    return cmd


def compute_letterbox_box(
    src_width: int,
    src_height: int,
    canvas_size: int,
    centering: tuple[float, float] = (0.5, 0.5),
) -> tuple[int, int, int, int]:
    """Computes the exact `(left, top, right, bottom)` content box matching `PIL.ImageOps.pad`
    of a `(src_width, src_height)` image onto a `(canvas_size, canvas_size)` square canvas.
    """
    if src_width <= 0 or src_height <= 0 or canvas_size <= 0:
        raise ValueError(f"Invalid dimensions: src=({src_width}, {src_height}), canvas_size={canvas_size}")
    if src_width == src_height:
        return (0, 0, canvas_size, canvas_size)
    if src_width > src_height:
        rw = canvas_size
        rh = max(1, min(canvas_size, round(src_height / src_width * canvas_size)))
        x0 = 0
        y0 = round((canvas_size - rh) * max(0.0, min(centering[1], 1.0)))
    else:
        rh = canvas_size
        rw = max(1, min(canvas_size, round(src_width / src_height * canvas_size)))
        x0 = round((canvas_size - rw) * max(0.0, min(centering[0], 1.0)))
        y0 = 0
    return (x0, y0, x0 + rw, y0 + rh)


def _extract_svg_viewbox_size(svg_text: str) -> tuple[int, int]:
    """Extracts intrinsic aspect ratio `(width, height)` from an SVG root tag."""
    svg = _normalize_svg_input(svg_text)
    try:
        root = ET.fromstring(svg)
        vb = root.attrib.get("viewBox")
        if vb:
            parts = [float(x) for x in re.split(r"[\s,]+", vb.strip()) if x]
            if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
                return max(1, int(round(parts[2]))), max(1, int(round(parts[3])))
        w_s = re.sub(r"[^0-9.]", "", root.attrib.get("width", ""))
        h_s = re.sub(r"[^0-9.]", "", root.attrib.get("height", ""))
        if w_s and h_s and float(w_s) > 0 and float(h_s) > 0:
            return max(1, int(round(float(w_s)))), max(1, int(round(float(h_s))))
    except (ET.ParseError, ValueError):
        pass
    return 512, 512


def rasterize_svg_to_png(svg_text: str, out_png: Path, width: int = 512, height: int = 512) -> Path:
    """Rasterizes an SVG string onto a white canvas at `(width, height)` via sandboxed headless Chrome."""
    clean_svg = _normalize_svg_input(svg_text)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if CHROME_BIN.exists():
        with tempfile.TemporaryDirectory(prefix="svg_render_") as td:
            td_path = Path(td)
            html_path = td_path / "render.html"
            profile_dir = td_path / "chrome_profile"
            html = _build_rasterize_html(clean_svg, width=width, height=height)
            html_path.write_text(html, encoding="utf-8")
            cmd = _build_chrome_cmd(
                html_path.as_uri(),
                out_png,
                width=width,
                height=height,
                user_data_dir=profile_dir,
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if proc.returncode == 0 and out_png.exists() and out_png.stat().st_size > 0:
                resized_img: Image.Image | None = None
                with Image.open(out_png) as rendered:
                    if rendered.size != (width, height):
                        resized_img = rendered.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
                if resized_img is not None:
                    resized_img.save(out_png)
                return out_png

    # Fallback: macOS qlmanage
    if shutil.which("qlmanage"):
        with tempfile.TemporaryDirectory(prefix="svg_ql_") as td:
            svg_p = Path(td) / "input.svg"
            svg_p.write_text(_ensure_svg_xmlns(clean_svg), encoding="utf-8")
            subprocess.run(
                ["qlmanage", "-t", "-s", str(max(width, height)), "-o", td, str(svg_p)],
                capture_output=True,
                timeout=30,
                check=True,
            )
            thumb = Path(td) / "input.svg.png"
            with Image.open(thumb) as raw_img:
                if raw_img.mode in ("RGBA", "LA"):
                    rgba = raw_img.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.getchannel("A"))
                    img = bg
                else:
                    img = raw_img.convert("RGB")
                img = ImageOps.pad(img, (width, height), method=Image.Resampling.BICUBIC, color=(255, 255, 255))
                img.save(out_png)
            return out_png

    raise RuntimeError("No SVG rasterizer available (Google Chrome or qlmanage required).")


def _load_rgb_white_bg(path: Path) -> Image.Image:
    """Loads an image, applies EXIF orientation, composites transparency onto white, and closes handle."""
    with Image.open(path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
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
    """Extracts visible text strings strictly from `<text>` / `<tspan>` elements in an SVG."""
    svg = _normalize_svg_input(svg_text)
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return []
    out: list[str] = []
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1].lower()
        if tag in ("text", "tspan"):
            txt = "".join(el.itertext()).strip()
            if txt:
                out.append(txt)
    return out


def compute_text_fidelity(svg_text: str, expected_labels: list[str]) -> dict[str, Any]:
    """Measures case-insensitive substring recall strictly over extracted SVG `<text>`/`<tspan>` content."""
    extracted = extract_svg_text_tokens(svg_text)
    if not expected_labels:
        return {
            "expected_count": 0,
            "matched_count": 0,
            "recall": None,
            "extracted_texts": extracted,
        }
    joined = re.sub(r"\s+", " ", " ".join(extracted)).lower()
    matched = []
    for lbl in expected_labels:
        norm = re.sub(r"\s+", " ", lbl.strip()).lower()
        if norm and norm in joined:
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
    """Rasterizes `svg_text` onto a square letterbox-matching canvas, crops to the exact
    `ImageOps.pad` content region matching `source_image_path`, and computes SSIM, PSNR,
    MAE, and strict `<text>`/`<tspan>` recall.
    """
    clean_svg = _normalize_svg_input(svg_text)
    src_img = _load_rgb_white_bg(source_image_path)
    sw, sh = src_img.size

    canvas_side = max(64, min(max_side, max(sw, sh)))
    crop_box = compute_letterbox_box(sw, sh, canvas_side)
    ew = crop_box[2] - crop_box[0]
    eh = crop_box[3] - crop_box[1]

    src_resized = src_img.resize((ew, eh), Image.Resampling.BICUBIC)
    src_arr = np.asarray(src_resized, dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="vis_eval_") as td:
        raw_render_p = Path(td) / "rendered_square.png"
        rasterize_svg_to_png(clean_svg, raw_render_p, width=canvas_side, height=canvas_side)
        with Image.open(raw_render_p) as rendered_sq:
            sq_rgb = rendered_sq.convert("RGB")
            if sq_rgb.size != (canvas_side, canvas_side):
                sq_rgb = sq_rgb.resize((canvas_side, canvas_side), Image.Resampling.BICUBIC)
            cropped = sq_rgb.crop(crop_box)
            if cropped.size != (ew, eh):
                cropped = cropped.resize((ew, eh), Image.Resampling.BICUBIC)
            if save_render_path is not None:
                save_render_path.parent.mkdir(parents=True, exist_ok=True)
                cropped.save(save_render_path)
            ren_arr = np.asarray(cropped, dtype=np.float32)

    mse = float(np.mean((src_arr - ren_arr) ** 2))
    psnr = 100.0 if mse < 1e-10 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))
    mae = float(np.mean(np.abs(src_arr - ren_arr)) / 255.0)
    ssim = compute_ssim(src_arr, ren_arr)
    tf = compute_text_fidelity(clean_svg, expected_labels or [])
    return VisualEvalResult(
        ssim=round(ssim, 4),
        psnr_db=round(psnr, 2),
        pixel_mae=round(mae, 4),
        eval_size=(ew, eh),
        text_fidelity=tf,
    )
