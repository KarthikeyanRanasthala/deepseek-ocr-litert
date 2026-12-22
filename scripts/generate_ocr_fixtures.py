#!/usr/bin/env python3
"""Generates clean, reproducible, zero-licensing-risk OCR benchmark documents with exact ground-truth text.

Renders crisp HTML documents via local headless Chrome into `artifacts/ocr2_eval_fixtures/` alongside
`ground_truth.json` so CER/WER and LiteRT-vs-PyTorch OCR accuracy are 100% measurable and reproducible.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

FIXTURES: list[dict] = [
    {
        "id": "ocr_invoice",
        "size": (1024, 1280),
        "mode": "markdown",
        "ground_truth_text": (
            "INVOICE #INV-2026-0842\n"
            "Date: December 22, 2026\n"
            "Billed To: Acme Robotics Lab, 420 Innovation Way, Bengaluru 560001\n"
            "Item Description Qty Unit Price Total\n"
            "M4 Pro Workstation 2 $2,499.00 $4,998.00\n"
            "NVMe SSD 4TB Gen5 4 $319.50 $1,278.00\n"
            "USB-C 240W Cable 6 $24.00 $144.00\n"
            "Subtotal: $6,420.00\n"
            "Tax (18%): $1,155.60\n"
            "Grand Total: $7,575.60\n"
            "Payment due within 30 days. Reference: PO-9914-K."
        ),
        "html": """<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;padding:56px;background:#fff;color:#111;font-family:-apple-system,Helvetica,Arial,sans-serif;font-size:22px;line-height:1.5}
h1{font-size:36px;margin:0 0 8px;letter-spacing:0.5px}
.meta{color:#333;margin-bottom:28px}
table{width:100%;border-collapse:collapse;margin:28px 0;font-size:21px}
th,td{border:1px solid #333;padding:12px 14px;text-align:left}
th{background:#f1f3f5;font-weight:700}
td.num,th.num{text-align:right}
.totals{width:380px;margin-left:auto;margin-top:20px;font-size:22px}
.totals div{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #ddd}
.totals .grand{font-weight:700;font-size:25px;border-bottom:2px solid #111}
.foot{margin-top:42px;font-size:19px;color:#444}
</style></head><body>
<h1>INVOICE #INV-2026-0842</h1>
<div class="meta">Date: December 22, 2026<br>Billed To: Acme Robotics Lab, 420 Innovation Way, Bengaluru 560001</div>
<table>
<thead><tr><th>Item Description</th><th class="num">Qty</th><th class="num">Unit Price</th><th class="num">Total</th></tr></thead>
<tbody>
<tr><td>M4 Pro Workstation</td><td class="num">2</td><td class="num">$2,499.00</td><td class="num">$4,998.00</td></tr>
<tr><td>NVMe SSD 4TB Gen5</td><td class="num">4</td><td class="num">$319.50</td><td class="num">$1,278.00</td></tr>
<tr><td>USB-C 240W Cable</td><td class="num">6</td><td class="num">$24.00</td><td class="num">$144.00</td></tr>
</tbody></table>
<div class="totals">
<div><span>Subtotal:</span><span>$6,420.00</span></div>
<div><span>Tax (18%):</span><span>$1,155.60</span></div>
<div class="grand"><span>Grand Total:</span><span>$7,575.60</span></div>
</div>
<div class="foot">Payment due within 30 days. Reference: PO-9914-K.</div>
</body></html>""",
    },
    {
        "id": "ocr_paper_abstract",
        "size": (1024, 1280),
        "mode": "markdown",
        "ground_truth_text": (
            "On-Device Sparse Mixture-of-Experts Execution for Vision-Language Models\n"
            "Abstract\n"
            "Deploying 3B-parameter vision-language models on consumer laptops, browsers, and smartphones requires minimizing both memory bandwidth and peak buffer allocations. "
            "We evaluate a 12-layer sparse Mixture-of-Experts decoder with 64 routed experts (top-6 active per token) and 2 shared experts paired with a 1024x1024 causal-flow vision encoder. "
            "Using INT4 blockwise-32 quantization for routed experts and FP16 weights for the vision backbone reduces disk footprint from 6.78 GB to 2.74 GB while maintaining over 99.6% cosine similarity.\n"
            "1. Key Contributions\n"
            "1. Unified standalone conversion directly from upstream safetensors with zero external runtime forks.\n"
            "2. Strictly bounded static GPU tensor allocations below 128 MiB for mobile OpenCL and WebGPU compatibility.\n"
            "3. Empirical throughput of 205.4 tokens/second on Apple M4 Pro and 12.6 tokens/second on mobile Mali-G615.\n"
            "2. Experimental Setup\n"
            "All evaluations use greedy decoding (temperature = 0.0) with FP32 decoder activations to prevent numerical drift."
        ),
        "html": """<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;padding:64px;background:#fff;color:#111;font-family:Georgia,'Times New Roman',serif;font-size:21px;line-height:1.55}
h1{font-size:30px;text-align:center;margin:0 0 24px;line-height:1.3}
h2{font-size:23px;margin:26px 0 10px}
p{margin:0 0 14px;text-align:justify}
ol{margin:8px 0 18px 24px;padding:0}
li{margin-bottom:8px}
</style></head><body>
<h1>On-Device Sparse Mixture-of-Experts Execution for Vision-Language Models</h1>
<h2>Abstract</h2>
<p>Deploying 3B-parameter vision-language models on consumer laptops, browsers, and smartphones requires minimizing both memory bandwidth and peak buffer allocations. We evaluate a 12-layer sparse Mixture-of-Experts decoder with 64 routed experts (top-6 active per token) and 2 shared experts paired with a 1024x1024 causal-flow vision encoder. Using INT4 blockwise-32 quantization for routed experts and FP16 weights for the vision backbone reduces disk footprint from 6.78 GB to 2.74 GB while maintaining over 99.6% cosine similarity.</p>
<h2>1. Key Contributions</h2>
<ol>
<li>Unified standalone conversion directly from upstream safetensors with zero external runtime forks.</li>
<li>Strictly bounded static GPU tensor allocations below 128 MiB for mobile OpenCL and WebGPU compatibility.</li>
<li>Empirical throughput of 205.4 tokens/second on Apple M4 Pro and 12.6 tokens/second on mobile Mali-G615.</li>
</ol>
<h2>2. Experimental Setup</h2>
<p>All evaluations use greedy decoding (temperature = 0.0) with FP32 decoder activations to prevent numerical drift.</p>
</body></html>""",
    },
    {
        "id": "ocr_benchmark_table",
        "size": (1100, 900),
        "mode": "markdown",
        "ground_truth_text": (
            "Table 1: Quantization Accuracy and Latency Comparison\n"
            "Profile Quantization Size (GB) Decode (tok/s) Peak RAM (GiB) Valid Rate\n"
            "Desktop 8K INT8 channelwise 3.80 202.8 3.71 98.0%\n"
            "Desktop 8K INT4 blockwise-32 2.88 209.6 3.70 94.0%\n"
            "Desktop 16K INT4 blockwise-32 2.89 203.6 5.14 86.0%\n"
            "Mobile 4K INT4 blockwise-32 2.73 224.1 3.24 94.0%\n"
            "Browser 4K INT4 blockwise-128 2.51 181.2 9.05 92.0%\n"
            "Note: Measured on macOS 27.3 with Apple M4 Pro (48 GB unified memory)."
        ),
        "html": """<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;padding:56px;background:#fff;color:#111;font-family:-apple-system,Helvetica,Arial,sans-serif;font-size:21px}
h2{font-size:26px;margin:0 0 22px}
table{width:100%;border-collapse:collapse;font-size:20px}
th,td{border:1px solid #222;padding:12px 14px;text-align:left}
th{background:#e9ecef}
td.r,th.r{text-align:right}
p{margin-top:20px;font-size:18px;color:#444}
</style></head><body>
<h2>Table 1: Quantization Accuracy and Latency Comparison</h2>
<table>
<thead><tr><th>Profile</th><th>Quantization</th><th class="r">Size (GB)</th><th class="r">Decode (tok/s)</th><th class="r">Peak RAM (GiB)</th><th class="r">Valid Rate</th></tr></thead>
<tbody>
<tr><td>Desktop 8K</td><td>INT8 channelwise</td><td class="r">3.80</td><td class="r">202.8</td><td class="r">3.71</td><td class="r">98.0%</td></tr>
<tr><td>Desktop 8K</td><td>INT4 blockwise-32</td><td class="r">2.88</td><td class="r">209.6</td><td class="r">3.70</td><td class="r">94.0%</td></tr>
<tr><td>Desktop 16K</td><td>INT4 blockwise-32</td><td class="r">2.89</td><td class="r">203.6</td><td class="r">5.14</td><td class="r">86.0%</td></tr>
<tr><td>Mobile 4K</td><td>INT4 blockwise-32</td><td class="r">2.73</td><td class="r">224.1</td><td class="r">3.24</td><td class="r">94.0%</td></tr>
<tr><td>Browser 4K</td><td>INT4 blockwise-128</td><td class="r">2.51</td><td class="r">181.2</td><td class="r">9.05</td><td class="r">92.0%</td></tr>
</tbody></table>
<p>Note: Measured on macOS 27.3 with Apple M4 Pro (48 GB unified memory).</p>
</body></html>""",
    },
    {
        "id": "ocr_two_column_news",
        "size": (1100, 1100),
        "mode": "markdown",
        "ground_truth_text": (
            "EDGE AI ENGINEERING DIGEST\n"
            "Issue 42 — December 2026\n"
            "Local Document Parsing Goes Mainstream\n"
            "Compact vision-language models can now parse multi-column PDFs, financial tables, and handwritten receipts without sending sensitive documents to remote cloud servers. "
            "New causal-flow visual encoders reduce visual token counts to just 256 queries per 1024x1024 page while preserving reading order across complex layouts.\n"
            "Hardware Buffer Limits Matter\n"
            "While desktop GPUs easily allocate multi-gigabyte storage buffers, mobile OpenCL drivers and browser WebGPU adapters enforce strict 128 MiB binding ceilings. "
            "Careful attention tiling and INT4 blockwise vocabulary compression allow full 3B-parameter models to fit cleanly within mobile constraints."
        ),
        "html": """<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;padding:56px;background:#fff;color:#111;font-family:Georgia,serif;font-size:21px;line-height:1.55}
header{border-bottom:3px solid #111;padding-bottom:14px;margin-bottom:28px;text-align:center}
h1{font-size:34px;margin:0;letter-spacing:1.5px}
.sub{font-family:-apple-system,sans-serif;font-size:17px;color:#555;margin-top:6px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:40px}
h2{font-size:24px;margin:0 0 12px;line-height:1.25}
p{margin:0 0 14px;text-align:justify}
</style></head><body>
<header><h1>EDGE AI ENGINEERING DIGEST</h1><div class="sub">Issue 42 — December 2026</div></header>
<div class="cols">
<div>
<h2>Local Document Parsing Goes Mainstream</h2>
<p>Compact vision-language models can now parse multi-column PDFs, financial tables, and handwritten receipts without sending sensitive documents to remote cloud servers. New causal-flow visual encoders reduce visual token counts to just 256 queries per 1024x1024 page while preserving reading order across complex layouts.</p>
</div>
<div>
<h2>Hardware Buffer Limits Matter</h2>
<p>While desktop GPUs easily allocate multi-gigabyte storage buffers, mobile OpenCL drivers and browser WebGPU adapters enforce strict 128 MiB binding ceilings. Careful attention tiling and INT4 blockwise vocabulary compression allow full 3B-parameter models to fit cleanly within mobile constraints.</p>
</div>
</div>
</body></html>""",
    },
    {
        "id": "ocr_code_and_formula",
        "size": (1024, 1100),
        "mode": "markdown",
        "ground_truth_text": (
            "Rotary Position Embedding (NeoX Half-Split)\n"
            "Given query vector x = [x1, x2] with head dimension d = 128 and base theta = 10000:\n"
            "RoPE(x, m) = [x1 * cos(m * omega) - x2 * sin(m * omega), x2 * cos(m * omega) + x1 * sin(m * omega)]\n"
            "Python Reference Implementation:\n"
            "def apply_neox_rope(x, cos_h, sin_h):\n"
            "    x1, x2 = torch.split(x, x.shape[-1] // 2, dim=-1)\n"
            "    return torch.cat([x1 * cos_h - x2 * sin_h, x2 * cos_h + x1 * sin_h], dim=-1)\n"
            "Verification tolerance: max_abs_err < 1.0e-5, cosine_similarity >= 0.999999."
        ),
        "html": """<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;padding:56px;background:#fff;color:#111;font-family:-apple-system,Helvetica,Arial,sans-serif;font-size:21px;line-height:1.55}
h1{font-size:28px;margin:0 0 18px}
.eq{background:#f8f9fa;border-left:4px solid #222;padding:16px 20px;margin:18px 0;font-family:Georgia,serif;font-style:italic;font-size:22px}
pre{background:#f4f4f6;border:1px solid #ccc;border-radius:6px;padding:18px;font-family:Menlo,Monaco,monospace;font-size:18px;line-height:1.5;overflow-x:auto}
</style></head><body>
<h1>Rotary Position Embedding (NeoX Half-Split)</h1>
<p>Given query vector x = [x1, x2] with head dimension d = 128 and base theta = 10000:</p>
<div class="eq">RoPE(x, m) = [x1 * cos(m * omega) - x2 * sin(m * omega), x2 * cos(m * omega) + x1 * sin(m * omega)]</div>
<p>Python Reference Implementation:</p>
<pre>def apply_neox_rope(x, cos_h, sin_h):
    x1, x2 = torch.split(x, x.shape[-1] // 2, dim=-1)
    return torch.cat([x1 * cos_h - x2 * sin_h, x2 * cos_h + x1 * sin_h], dim=-1)</pre>
<p>Verification tolerance: max_abs_err &lt; 1.0e-5, cosine_similarity &gt;= 0.999999.</p>
</body></html>""",
    },
]


def main() -> int:
    out_dir = Path("artifacts/ocr2_eval_fixtures")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    with tempfile.TemporaryDirectory(prefix="ocr2_fix_") as td:
        td_p = Path(td)
        for item in FIXTURES:
            html_p = td_p / f"{item['id']}.html"
            html_p.write_text(item["html"], encoding="utf-8")
            png_p = out_dir / f"{item['id']}.png"
            w, h = item["size"]
            subprocess.run(
                [
                    CHROME_BIN,
                    "--headless=new",
                    "--disable-gpu",
                    f"--window-size={w},{h}",
                    "--hide-scrollbars",
                    "--force-device-scale-factor=1",
                    f"--screenshot={png_p.resolve()}",
                    html_p.resolve().as_uri(),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            manifest.append(
                {
                    "id": item["id"],
                    "image": str(png_p),
                    "mode": item["mode"],
                    "ground_truth_text": item["ground_truth_text"],
                }
            )
            print(f"Rendered {png_p} ({png_p.stat().st_size:,} B)")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
