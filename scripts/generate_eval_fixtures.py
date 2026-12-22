#!/usr/bin/env python3
"""Generates expanded, permissively licensed evaluation image fixtures under `tests/fixtures/`.

Covers all Milestone 4 evaluation categories in addition to existing `play_icon.png`,
`bar_chart.png`, and `unlimited_svg_logo.png`:
1. `gradient_badge.png` — multi-stop linear & radial gradients, curved shield, star, shadow.
2. `flowchart_diagram.png` — multi-node technical diagram with arrows, diamond decision, small text.
3. `annotated_line_chart.png` — multi-series chart with gridlines, legend, axis ticks, small numbers.
4. `complex_illustration.png` — layered mountain/sunset/lake/sailboat scenic vector illustration.
5. `natural_photo_scene.png` — high-frequency textured realistic sunlit coastal photograph-like scene.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from deepseek_ocr_litert.visual_eval import rasterize_svg_to_png


GRADIENT_BADGE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="50%" stop-color="#1e3a8a"/>
      <stop offset="100%" stop-color="#0e7490"/>
    </linearGradient>
    <linearGradient id="shieldGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#fbbf24"/>
      <stop offset="55%" stop-color="#f97316"/>
      <stop offset="100%" stop-color="#dc2626"/>
    </linearGradient>
    <radialGradient id="glow" cx="50%" cy="35%" r="45%">
      <stop offset="0%" stop-color="#ffffff" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="#ffffff" stop-opacity="0.0"/>
    </radialGradient>
  </defs>
  <rect width="512" height="512" rx="48" fill="url(#bgGrad)"/>
  <circle cx="256" cy="240" r="185" fill="url(#glow)"/>
  <path d="M256 76 L402 132 L382 292 C372 364 316 418 256 444 C196 418 140 364 130 292 L110 132 Z"
        fill="url(#shieldGrad)" stroke="#fef3c7" stroke-width="10" stroke-linejoin="round"/>
  <path d="M256 142 L281 206 L350 210 L297 253 L314 320 L256 282 L198 320 L215 253 L162 210 L231 206 Z"
        fill="#fffbeb"/>
</svg>"""


FLOWCHART_DIAGRAM_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 520" width="800" height="520">
  <rect width="800" height="520" fill="#ffffff"/>
  <text x="400" y="38" font-family="Helvetica, Arial, sans-serif" font-size="22" font-weight="bold" fill="#0f172a" text-anchor="middle">Sparse MoE Inference Pipeline</text>
  <!-- Box 1 -->
  <rect x="40" y="90" width="150" height="64" rx="10" fill="#dbeafe" stroke="#2563eb" stroke-width="2.5"/>
  <text x="115" y="118" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#1e3a8a" text-anchor="middle">Image Input</text>
  <text x="115" y="138" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#334155" text-anchor="middle">2048x2048 RGB</text>
  <!-- Arrow 1->2 -->
  <line x1="190" y1="122" x2="245" y2="122" stroke="#475569" stroke-width="2.5"/>
  <polygon points="245,116 258,122 245,128" fill="#475569"/>
  <!-- Box 2 -->
  <rect x="258" y="90" width="165" height="64" rx="10" fill="#dcfce7" stroke="#16a34a" stroke-width="2.5"/>
  <text x="340" y="118" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#14532d" text-anchor="middle">DeepEncoder</text>
  <text x="340" y="138" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#334155" text-anchor="middle">SAM + CLIP (1057)</text>
  <!-- Arrow 2->Decision -->
  <line x1="423" y1="122" x2="482" y2="122" stroke="#475569" stroke-width="2.5"/>
  <polygon points="482,116 495,122 482,128" fill="#475569"/>
  <!-- Decision Diamond -->
  <polygon points="570,74 645,122 570,170 495,122" fill="#fef9c3" stroke="#ca8a04" stroke-width="2.5"/>
  <text x="570" y="118" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#854d0e" text-anchor="middle">Router</text>
  <text x="570" y="136" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#713f12" text-anchor="middle">Top-6 / 64</text>
  <!-- Branches down -->
  <line x1="570" y1="170" x2="570" y2="235" stroke="#475569" stroke-width="2.5"/>
  <line x1="340" y1="235" x2="680" y2="235" stroke="#475569" stroke-width="2.5"/>
  <line x1="340" y1="235" x2="340" y2="270" stroke="#475569" stroke-width="2.5"/>
  <polygon points="334,270 340,283 346,270" fill="#475569"/>
  <line x1="680" y1="235" x2="680" y2="270" stroke="#475569" stroke-width="2.5"/>
  <polygon points="674,270 680,283 686,270" fill="#475569"/>
  <!-- Routed Experts -->
  <rect x="245" y="283" width="190" height="68" rx="10" fill="#f3e8ff" stroke="#9333ea" stroke-width="2.5"/>
  <text x="340" y="313" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#581c87" text-anchor="middle">Routed Experts</text>
  <text x="340" y="333" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#334155" text-anchor="middle">Sparse SwiGLU (896)</text>
  <!-- Shared Experts -->
  <rect x="585" y="283" width="190" height="68" rx="10" fill="#ffedd5" stroke="#ea580c" stroke-width="2.5"/>
  <text x="680" y="313" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="bold" fill="#7c2d12" text-anchor="middle">Shared Experts</text>
  <text x="680" y="333" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="#334155" text-anchor="middle">Dense SwiGLU (1792)</text>
  <!-- Merge to SVG Output -->
  <line x1="340" y1="351" x2="340" y2="400" stroke="#475569" stroke-width="2.5"/>
  <line x1="680" y1="351" x2="680" y2="400" stroke="#475569" stroke-width="2.5"/>
  <line x1="340" y1="400" x2="680" y2="400" stroke="#475569" stroke-width="2.5"/>
  <line x1="510" y1="400" x2="510" y2="425" stroke="#475569" stroke-width="2.5"/>
  <polygon points="504,425 510,438 516,425" fill="#475569"/>
  <rect x="395" y="438" width="230" height="54" rx="27" fill="#0f172a"/>
  <text x="510" y="470" font-family="Helvetica, Arial, sans-serif" font-size="15" font-weight="bold" fill="#ffffff" text-anchor="middle">Streaming SVG Output</text>
</svg>"""


ANNOTATED_LINE_CHART_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 480" width="760" height="480">
  <rect width="760" height="480" fill="#ffffff"/>
  <text x="380" y="36" font-family="Helvetica, Arial, sans-serif" font-size="20" font-weight="bold" fill="#111827" text-anchor="middle">GPU Decode Throughput (tok/s)</text>
  <!-- Gridlines -->
  <g stroke="#e5e7eb" stroke-width="1">
    <line x1="90" y1="80" x2="690" y2="80"/>
    <line x1="90" y1="145" x2="690" y2="145"/>
    <line x1="90" y1="210" x2="690" y2="210"/>
    <line x1="90" y1="275" x2="690" y2="275"/>
    <line x1="90" y1="340" x2="690" y2="340"/>
  </g>
  <!-- Axes -->
  <line x1="90" y1="70" x2="90" y2="405" stroke="#374151" stroke-width="2"/>
  <line x1="90" y1="405" x2="700" y2="405" stroke="#374151" stroke-width="2"/>
  <!-- Y labels -->
  <g font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#4b5563" text-anchor="end">
    <text x="80" y="84">250</text>
    <text x="80" y="149">200</text>
    <text x="80" y="214">150</text>
    <text x="80" y="279">100</text>
    <text x="80" y="344">50</text>
    <text x="80" y="409">0</text>
  </g>
  <!-- X labels -->
  <g font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#4b5563" text-anchor="middle">
    <text x="150" y="430">M0 CPU</text>
    <text x="300" y="430">M1 Dense</text>
    <text x="450" y="430">M3 BMM</text>
    <text x="600" y="430">M3 SDPA</text>
  </g>
  <!-- Series 1: Sparse INT4 -->
  <polyline fill="none" stroke="#2563eb" stroke-width="3.5" points="150,368 300,350 450,333 600,132"/>
  <circle cx="150" cy="368" r="6" fill="#2563eb"/>
  <circle cx="300" cy="350" r="6" fill="#2563eb"/>
  <circle cx="450" cy="333" r="6" fill="#2563eb"/>
  <circle cx="600" cy="132" r="6" fill="#2563eb"/>
  <!-- Series 2: Sparse INT8 -->
  <polyline fill="none" stroke="#10b981" stroke-width="3.5" stroke-dasharray="8,5" points="150,375 300,354 450,335 600,141"/>
  <rect x="145" y="370" width="10" height="10" fill="#10b981"/>
  <rect x="295" y="349" width="10" height="10" fill="#10b981"/>
  <rect x="445" y="330" width="10" height="10" fill="#10b981"/>
  <rect x="595" y="136" width="10" height="10" fill="#10b981"/>
  <!-- Annotations -->
  <text x="600" y="116" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#2563eb" text-anchor="middle">210 tok/s</text>
  <text x="635" y="156" font-family="Helvetica, Arial, sans-serif" font-size="12" font-weight="bold" fill="#059669" text-anchor="start">203 tok/s</text>
  <!-- Legend -->
  <rect x="120" y="92" width="165" height="58" rx="6" fill="#f9fafb" stroke="#d1d5db"/>
  <line x1="132" y1="111" x2="162" y2="111" stroke="#2563eb" stroke-width="3"/>
  <text x="170" y="115" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#111827">Sparse INT4</text>
  <line x1="132" y1="134" x2="162" y2="134" stroke="#10b981" stroke-width="3" stroke-dasharray="6,4"/>
  <text x="170" y="138" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#111827">Sparse INT8</text>
</svg>"""


COMPLEX_ILLUSTRATION_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 560" width="800" height="560">
  <defs>
    <linearGradient id="sky" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#1d2b64"/>
      <stop offset="48%" stop-color="#f89b29"/>
      <stop offset="100%" stop-color="#fde68a"/>
    </linearGradient>
    <linearGradient id="water" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#0ea5e9"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
  </defs>
  <rect width="800" height="360" fill="url(#sky)"/>
  <!-- Sun -->
  <circle cx="560" cy="210" r="58" fill="#fef08a"/>
  <circle cx="560" cy="210" r="44" fill="#fde047"/>
  <!-- Clouds -->
  <g fill="#ffffff" opacity="0.85">
    <ellipse cx="160" cy="110" rx="54" ry="20"/>
    <ellipse cx="195" cy="100" rx="38" ry="22"/>
    <ellipse cx="225" cy="112" rx="34" ry="15"/>
    <ellipse cx="420" cy="85" rx="46" ry="16"/>
    <ellipse cx="452" cy="78" rx="30" ry="17"/>
  </g>
  <!-- Distant mountains -->
  <polygon points="0,360 150,185 310,360" fill="#475569"/>
  <polygon points="150,185 190,235 162,230 144,244 115,226" fill="#f1f5f9"/>
  <polygon points="210,360 400,150 590,360" fill="#334155"/>
  <polygon points="400,150 450,208 416,200 390,220 356,200" fill="#f8fafc"/>
  <polygon points="500,360 675,205 800,335 800,360" fill="#1e293b"/>
  <!-- Foreground hills -->
  <path d="M0,360 Q140,290 290,360 Z" fill="#14532d"/>
  <path d="M560,360 Q700,295 800,340 L800,360 Z" fill="#166534"/>
  <!-- Pine trees -->
  <g fill="#052e16">
    <polygon points="75,355 95,280 115,355"/>
    <polygon points="118,358 135,295 152,358"/>
    <polygon points="685,355 705,285 725,355"/>
    <polygon points="725,355 748,270 771,355"/>
  </g>
  <!-- Lake -->
  <rect y="360" width="800" height="200" fill="url(#water)"/>
  <!-- Sun reflection -->
  <g fill="#fde047" opacity="0.6">
    <rect x="520" y="378" width="80" height="7" rx="3"/>
    <rect x="530" y="396" width="60" height="6" rx="3"/>
    <rect x="538" y="414" width="44" height="5" rx="2"/>
    <rect x="546" y="432" width="28" height="4" rx="2"/>
  </g>
  <!-- Sailboat -->
  <polygon points="290,440 430,440 408,468 312,468" fill="#7c2d12"/>
  <line x1="360" y1="440" x2="360" y2="338" stroke="#1e293b" stroke-width="4"/>
  <polygon points="364,344 364,432 424,432" fill="#ffffff"/>
  <polygon points="356,356 356,432 308,432" fill="#fef3c7"/>
</svg>"""


def make_natural_photo_scene(out_path: Path, width: int = 640, height: int = 480) -> None:
    """Generates a deterministic, high-frequency textured realistic photograph-like coastal sunset scene."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / width
    v = yy / height

    img = np.zeros((height, width, 3), dtype=np.float32)
    horizon = 0.56

    # Sky atmospheric Rayleigh + Mie sunset gradient
    sky_mask = v < horizon
    sv = np.clip(v / horizon, 0.0, 1.0)
    img[..., 0] = np.where(sky_mask, 32 + 215 * (sv**1.35), 0)
    img[..., 1] = np.where(sky_mask, 55 + 135 * (sv**1.65), 0)
    img[..., 2] = np.where(sky_mask, 118 + 60 * (1.0 - np.abs(sv - 0.5) * 1.4), 0)

    # Sun glow & radial atmospheric scattering
    sun_x, sun_y = 0.68, 0.45
    dist_sun = np.sqrt(((u - sun_x) * (width / height)) ** 2 + (v - sun_y) ** 2)
    glow = np.exp(-dist_sun * 5.0)
    core = np.exp(-((dist_sun / 0.055) ** 2))
    img[..., 0] += sky_mask * (110 * glow + 140 * core)
    img[..., 1] += sky_mask * (85 * glow + 135 * core)
    img[..., 2] += sky_mask * (35 * glow + 105 * core)

    # Multi-octave procedural cloud texture (Perlin-like smoothed noise)
    cloud_noise = np.zeros((height, width), dtype=np.float32)
    for freq, amp in ((6, 0.55), (14, 0.30), (32, 0.15)):
        small = rng.normal(0, 1, size=(max(4, height // freq), max(4, width // freq))).astype(np.float32)
        up = np.asarray(Image.fromarray(small).resize((width, height), Image.Resampling.BICUBIC), dtype=np.float32)
        cloud_noise += amp * up
    cloud_band = np.exp(-(((v - 0.28) / 0.16) ** 2)) * np.clip((cloud_noise + 0.3) * 0.7, 0.0, 1.0)
    img[..., 0] = np.where(sky_mask, img[..., 0] * (1 - 0.35 * cloud_band) + 245 * 0.35 * cloud_band, img[..., 0])
    img[..., 1] = np.where(sky_mask, img[..., 1] * (1 - 0.35 * cloud_band) + 205 * 0.35 * cloud_band, img[..., 1])
    img[..., 2] = np.where(sky_mask, img[..., 2] * (1 - 0.35 * cloud_band) + 185 * 0.35 * cloud_band, img[..., 2])

    # Ocean water with ripples and specular sun path
    sea_mask = ~sky_mask
    wv = np.clip((v - horizon) / (1.0 - horizon), 0.0, 1.0)
    ripple = (
        np.sin(yy * (0.35 + 0.9 * wv) + np.sin(xx * 0.03) * 3.0) * 0.5
        + np.cos(yy * 0.85 - xx * 0.04) * 0.3
        + cloud_noise * 0.25
    )
    sun_path = np.exp(-(((u - sun_x) / (0.04 + 0.18 * wv)) ** 2)) * (0.55 + 0.45 * np.clip(ripple, 0.0, 1.0))
    img[..., 0] = np.where(sea_mask, 18 + 24 * (1 - wv) + 195 * sun_path + 8 * ripple, img[..., 0])
    img[..., 1] = np.where(sea_mask, 48 + 38 * (1 - wv) + 145 * sun_path + 8 * ripple, img[..., 1])
    img[..., 2] = np.where(sea_mask, 78 + 42 * (1 - wv) + 55 * sun_path + 6 * ripple, img[..., 2])

    # Textured rocky headland silhouette on the left
    ridge = horizon - 0.11 * np.exp(-(((u - 0.16) / 0.22) ** 2)) - 0.04 * np.sin(u * 28.0) * (u < 0.42)
    ridge += 0.008 * cloud_noise
    rock_mask = (v > ridge) & (v < horizon + 0.03) & (u < 0.45)
    rock_tex = np.clip(0.5 + 0.25 * cloud_noise, 0.2, 0.9)
    img[..., 0] = np.where(rock_mask, 36 * rock_tex, img[..., 0])
    img[..., 1] = np.where(rock_mask, 32 * rock_tex, img[..., 1])
    img[..., 2] = np.where(rock_mask, 38 * rock_tex, img[..., 2])

    # Subtle sensor film grain + soft optical blur
    grain = rng.normal(0.0, 2.2, size=img.shape).astype(np.float32)
    arr_u8 = np.clip(img + grain, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(arr_u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=0.4))
    pil_img.save(out_path)


def main() -> int:
    out_dir = Path("tests/fixtures")
    out_dir.mkdir(parents=True, exist_ok=True)

    rasterize_svg_to_png(GRADIENT_BADGE_SVG, out_dir / "gradient_badge.png", width=512, height=512)
    rasterize_svg_to_png(FLOWCHART_DIAGRAM_SVG, out_dir / "flowchart_diagram.png", width=800, height=520)
    rasterize_svg_to_png(ANNOTATED_LINE_CHART_SVG, out_dir / "annotated_line_chart.png", width=760, height=480)
    rasterize_svg_to_png(COMPLEX_ILLUSTRATION_SVG, out_dir / "complex_illustration.png", width=800, height=560)
    make_natural_photo_scene(out_dir / "natural_photo_scene.png", width=640, height=480)

    manifest = [
        {"file": "play_icon.png", "category": "icon", "expected_labels": []},
        {"file": "bar_chart.png", "category": "chart_simple", "expected_labels": []},
        {"file": "unlimited_svg_logo.png", "category": "logo_text", "expected_labels": ["Unlimited", "SVG"]},
        {"file": "gradient_badge.png", "category": "gradients", "expected_labels": []},
        {
            "file": "flowchart_diagram.png",
            "category": "diagram_small_text",
            "expected_labels": ["Sparse MoE", "Image Input", "DeepEncoder", "Router", "Routed Experts", "Shared Experts", "Streaming SVG Output"],
        },
        {
            "file": "annotated_line_chart.png",
            "category": "chart_small_text",
            "expected_labels": ["GPU Decode Throughput", "250", "200", "150", "100", "50", "M0 CPU", "M1 Dense", "M3 SDPA", "Sparse INT4", "Sparse INT8"],
        },
        {"file": "complex_illustration.png", "category": "illustration_complex", "expected_labels": []},
        {"file": "natural_photo_scene.png", "category": "photograph_textured", "expected_labels": []},
    ]
    (out_dir / "eval_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Generated 5 new fixtures and eval_manifest.json ({len(manifest)} total fixtures) in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
