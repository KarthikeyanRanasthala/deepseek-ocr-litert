"""Unit and regression tests for aligned SVG visual similarity, security hardening, and text fidelity."""

from __future__ import annotations

import base64
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

from deepseek_ocr_litert import visual_eval as ve


def _make_wide_test_image_and_svg(tmp_path: Path) -> tuple[Path, str]:
    """Creates a synthetic 2:1 non-square PNG (512x256) and its exact letterboxed 1024x1024 SVG."""
    img = Image.new("RGB", (512, 256), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Left blue block, middle green block, right red block spanning full 512x256 content area.
    draw.rectangle([32, 32, 160, 224], fill=(37, 99, 235))
    draw.rectangle([192, 64, 320, 224], fill=(16, 185, 129))
    draw.rectangle([352, 32, 480, 192], fill=(239, 68, 68))
    img_path = tmp_path / "wide_512x256.png"
    img.save(img_path)

    # In 1024x1024 letterbox space (matching ImageOps.pad of 512x256):
    # scale = 2.0, content height = 512, vertical offset y0 = (1024 - 512) // 2 = 256.
    # So pixel (x, y) in 512x256 maps to (2*x, 256 + 2*y) in 1024x1024.
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">'
        '<rect x="0" y="256" width="1024" height="512" fill="#ffffff"/>'
        '<rect x="64" y="320" width="258" height="386" fill="#2563eb"/>'
        '<rect x="384" y="384" width="258" height="322" fill="#10b981"/>'
        '<rect x="704" y="320" width="258" height="322" fill="#ef4444"/>'
        "</svg>"
    )
    return img_path, svg


def _make_tall_test_image_and_svg(tmp_path: Path) -> tuple[Path, str]:
    """Creates a synthetic 1:2 portrait PNG (256x512) and its exact letterboxed 1024x1024 SVG."""
    img = Image.new("RGB", (256, 512), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([32, 48, 224, 224], fill=(245, 158, 11))
    draw.rectangle([48, 288, 208, 464], fill=(99, 102, 241))
    img_path = tmp_path / "tall_256x512.png"
    img.save(img_path)

    # In 1024x1024 letterbox space: scale = 2.0, content width = 512, x0 = 256.
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">'
        '<rect x="256" y="0" width="512" height="1024" fill="#f8fafc"/>'
        '<rect x="320" y="96" width="386" height="354" fill="#f59e0b"/>'
        '<rect x="352" y="576" width="322" height="354" fill="#6366f1"/>'
        "</svg>"
    )
    return img_path, svg


def test_non_square_letterboxed_svg_alignment_wide_and_tall(tmp_path: Path):
    wide_png, wide_svg = _make_wide_test_image_and_svg(tmp_path)
    res_wide = ve.evaluate_svg_visual_similarity(wide_png, wide_svg)
    assert res_wide.eval_size == (512, 256)
    assert res_wide.ssim > 0.98, f"Expected aligned wide SSIM > 0.98, got {res_wide}"
    assert res_wide.psnr_db > 30.0

    tall_png, tall_svg = _make_tall_test_image_and_svg(tmp_path)
    res_tall = ve.evaluate_svg_visual_similarity(tall_png, tall_svg)
    assert res_tall.eval_size == (256, 512)
    assert res_tall.ssim > 0.98, f"Expected aligned tall SSIM > 0.98, got {res_tall}"
    assert res_tall.psnr_db > 30.0


def test_square_image_ssim_unchanged(tmp_path: Path):
    img = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([32, 32, 223, 223], fill=(37, 99, 235))
    img_path = tmp_path / "square_256.png"
    img.save(img_path)

    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">'
        '<rect x="0" y="0" width="1024" height="1024" fill="#ffffff"/>'
        '<rect x="128" y="128" width="768" height="768" fill="#2563eb"/>'
        "</svg>"
    )
    res = ve.evaluate_svg_visual_similarity(img_path, svg)
    assert res.eval_size == (256, 256)
    assert res.ssim > 0.99, f"Expected square SSIM > 0.99, got {res}"
    assert res.psnr_db > 35.0


def test_compute_letterbox_box_matches_pil_imageops_pad():
    for src_w, src_h in [(512, 512), (640, 480), (2049, 376), (1280, 797), (1152, 1536), (666, 999)]:
        canvas = 512
        # Fill source with bright red (255, 0, 0) and pad onto black (0, 0, 0)
        src = Image.new("RGB", (src_w, src_h), (255, 0, 0))
        padded = ImageOps.pad(src, (canvas, canvas), method=Image.Resampling.NEAREST, color=(0, 0, 0))
        arr = np.asarray(padded)
        ys, xs = np.where(arr[..., 0] > 128)
        pil_box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        assert ve.compute_letterbox_box(src_w, src_h, canvas) == pil_box


def test_compute_text_fidelity_strict_text_elements_only():
    # Must NOT match tag names ("svg") or missing labels on empty SVG
    tf_empty = ve.compute_text_fidelity("<svg/>", ["Unlimited", "SVG"])
    assert tf_empty["expected_count"] == 2
    assert tf_empty["matched_count"] == 0
    assert tf_empty["recall"] == 0.0
    assert tf_empty["matched_labels"] == []
    assert tf_empty["extracted_texts"] == []

    # Must NOT match attribute values or element IDs outside <text>/<tspan>
    svg_attrs_only = (
        '<svg xmlns="http://www.w3.org/2000/svg" id="Unlimited">'
        '<g id="SVG-logo"><path data-ocr="Unlimited SVG" d="M0 0H10V10Z"/></g>'
        "</svg>"
    )
    tf_attrs = ve.compute_text_fidelity(svg_attrs_only, ["Unlimited", "SVG"])
    assert tf_attrs["matched_count"] == 0
    assert tf_attrs["recall"] == 0.0

    # Must match genuine <text> and <tspan> elements
    svg_with_text = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">'
        '<text x="10" y="40">Hello</text>'
        '<text x="10" y="80"><tspan>Sparse</tspan> <tspan>MoE</tspan></text>'
        "</svg>"
    )
    tf_genuine = ve.compute_text_fidelity(svg_with_text, ["Hello", "Sparse MoE", "NotPresent"])
    assert tf_genuine["expected_count"] == 3
    assert tf_genuine["matched_count"] == 2
    assert tf_genuine["recall"] == round(2 / 3, 4)
    assert tf_genuine["matched_labels"] == ["Hello", "Sparse MoE"]


@pytest.mark.parametrize(
    "malicious_svg",
    [
        '<!DOCTYPE svg [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]><svg><text>&lol2;</text></svg>',
        '<!doctype svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://example.com/svg.dtd"><svg/>',
        '<!   ENTITY xxe SYSTEM "file:///etc/passwd"><svg><text>&xxe;</text></svg>',
        '<!entity a "b"><svg><rect width="10" height="10"/></svg>',
    ],
)
def test_xml_doctype_and_entity_rejected_cleanly(tmp_path: Path, malicious_svg: str):
    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        ve.extract_svg_block(malicious_svg)

    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        ve.extract_svg_text_tokens(malicious_svg)

    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        ve.compute_text_fidelity(malicious_svg, ["lol"])

    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        ve._extract_svg_viewbox_size(malicious_svg)

    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        ve.rasterize_svg_to_png(malicious_svg, tmp_path / "blocked.png")

    dummy = tmp_path / "dummy.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(dummy)
    with pytest.raises(ValueError, match="DOCTYPE|ENTITY"):
        ve.evaluate_svg_visual_similarity(dummy, malicious_svg)


def test_rasterize_svg_to_png_uses_base64_img_csp_and_no_disable_sandbox(tmp_path: Path, monkeypatch):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<script>alert("xss")</script><rect width="100" height="100" fill="#000"/>'
        "</svg>"
    )
    html = ve._build_rasterize_html(svg, width=256, height=256)
    expected_b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")

    assert '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; style-src \'unsafe-inline\'">' in html
    assert f'<img src="data:image/svg+xml;base64,{expected_b64}" style="width:100%;height:100%;display:block;object-fit:contain">' in html
    assert "<script>" not in html
    assert "<svg" not in html

    captured_cmd: list[str] = []
    captured_html: dict[str, str] = {}

    def fake_run(cmd, capture_output=True, text=True, timeout=30):
        captured_cmd.extend(cmd)
        html_uri = cmd[-1]
        assert html_uri.startswith("file://")
        html_file = Path(html_uri.removeprefix("file://"))
        captured_html["content"] = html_file.read_text(encoding="utf-8")
        shot_arg = next(a for a in cmd if a.startswith("--screenshot="))
        out_p = Path(shot_arg.split("=", 1)[1])
        Image.new("RGB", (256, 256), (255, 255, 255)).save(out_p)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(ve.subprocess, "run", fake_run)
    # Ensure Chrome path check passes even on CI machines without Chrome installed
    fake_chrome = tmp_path / "fake_chrome"
    fake_chrome.write_text("", encoding="utf-8")
    monkeypatch.setattr(ve, "CHROME_BIN", fake_chrome)

    out_png = tmp_path / "out.png"
    ve.rasterize_svg_to_png(svg, out_png, width=256, height=256)

    assert "--no-sandbox" not in captured_cmd
    assert "--headless=new" in captured_cmd
    assert "Content-Security-Policy" in captured_html["content"]
    assert f"data:image/svg+xml;base64,{expected_b64}" in captured_html["content"]
    assert out_png.exists()


def test_nested_svg_extraction():
    raw = (
        "Here is your vector:\n```svg\n"
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        "<!-- </svg> decoy comment -->"
        '<g><svg x="10" y="10" width="20" height="20"><rect width="20" height="20"/></svg></g>'
        '<svg x="50" y="50" width="10" height="10"/>'
        '<circle cx="80" cy="80" r="10"/>'
        "</svg>\n```"
    )
    extracted = ve.extract_svg_block(raw)
    assert extracted is not None
    assert extracted.startswith('<svg xmlns="http://www.w3.org/2000/svg"')
    assert extracted.endswith('<circle cx="80" cy="80" r="10"/></svg>')

    assert ve.extract_svg_block("<svg/>") == "<svg/>"
    assert ve.extract_svg_block("<svg><g><svg></svg></g>") is None
    assert ve.extract_svg_block("plain text without vector") is None

    # Adversarial unclosed comment/CDATA must finish in strict O(N) time (<0.2s on 320 KB)
    import time

    t0 = time.perf_counter()
    assert ve.extract_svg_block("<!--" + ("a" * 320_000)) is None
    assert ve.extract_svg_block("<![CDATA[" + ("b" * 320_000)) is None
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.25, f"extract_svg_block took {elapsed:.3f}s on unclosed comment/CDATA (expected O(N))"


def test_real_fixtures_play_icon_and_bar_chart_alignment():
    play_png = Path("tests/fixtures/play_icon.png")
    play_svg = Path("artifacts/milestone4_svgs/unlimited-svg-m4-8k-int4_b32_play_icon_warm.svg")
    bar_png = Path("tests/fixtures/bar_chart.png")
    bar_svg = Path("artifacts/milestone4_svgs/unlimited-svg-m4-8k-int4_b32_bar_chart_warm.svg")

    if not (play_png.exists() and play_svg.exists() and bar_png.exists() and bar_svg.exists()):
        pytest.skip("Saved milestone4 SVG fixtures not present locally")

    play_res = ve.evaluate_svg_visual_similarity(play_png, play_svg.read_text(encoding="utf-8"))
    assert play_res.eval_size == (512, 512)
    assert play_res.ssim > 0.99

    bar_res = ve.evaluate_svg_visual_similarity(bar_png, bar_svg.read_text(encoding="utf-8"))
    assert bar_res.eval_size == (512, 384)
    assert bar_res.ssim > 0.98, f"Expected aligned bar_chart SSIM > 0.98, got {bar_res}"
    assert bar_res.psnr_db > 30.0
