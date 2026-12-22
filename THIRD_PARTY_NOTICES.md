# Third-Party Notices and Attribution

This repository builds standalone, direct-from-checkpoint, Apache-2.0 licensed conversion, testing, and benchmarking tooling targeting the DeepSeek-OCR model family on Google AI Edge LiteRT / LiteRT-LM. When distributing converted `.litertlm` artifacts derived from upstream weights, retain all applicable upstream license notices and attribution.

---

## Upstream Model Architectures, Weights & Evaluation Benchmarks

- **Unlimited-SVG** (`baidu/Unlimited-SVG`)
  - Repository: https://github.com/baidu/Unlimited-SVG
  - Weights: https://huggingface.co/baidu/Unlimited-SVG (verified revision `63a509cb`, `model-00001-of-000001.safetensors` SHA-256 `d37b9687...`)
  - License: MIT License — `Copyright (c) 2026 Baidu` (covers the repository and checkpoint weights)
  - File-level license distinction: `modeling_deepseekv2.py` bundled inside `baidu/Unlimited-SVG` carries an Apache License 2.0 header (`Copyright 2023 DeepSeek-AI and The HuggingFace Inc. team. All rights reserved.`), whereas the checkpoint weights and repository are licensed under the MIT License.

- **Unlimited-SVG-Bench** (`ernie-research/Unlimited-SVG-Bench`)
  - Dataset: https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench (verified revision `7e733a76`, commit `7e733a76600e90c486d8f28321a4b925bcfa9369`; 50-image stratified subset across all 15 categories used for Milestone 6 and Milestone 7 evaluation, recorded in `benchmarks/unlimited_svg_bench_50_manifest.json`)
  - Paper: *Unlimited-SVG* (arXiv:2612.24780)
  - License: MIT License — `Copyright (c) 2026 Baidu` (per `assets/LICENSE` inside the dataset repository; note that the Hugging Face dataset card metadata has no global `license:` tag)

- **DeepSeek-OCR** (`deepseek-ai/DeepSeek-OCR`)
  - Repository: https://github.com/deepseek-ai/DeepSeek-OCR
  - Weights: https://huggingface.co/deepseek-ai/DeepSeek-OCR
  - License: MIT License — `Copyright (c) 2023 DeepSeek`

- **DeepSeek-OCR-2** (`deepseek-ai/DeepSeek-OCR-2`)
  - Repository: https://github.com/deepseek-ai/DeepSeek-OCR-2
  - Weights: https://huggingface.co/deepseek-ai/DeepSeek-OCR-2 (`model-00001-of-000001.safetensors` SHA-256 `d8ff67a424ba6f4dd077885eb9d6a05d2537e76fe5491f0e2a9b712f8c8870fa`)
  - License: Apache License 2.0 (`LICENSE.txt`, `Copyright (c) 2023 DeepSeek`)

- **Unlimited-OCR** (`baidu/Unlimited-OCR`)
  - Weights: https://huggingface.co/baidu/Unlimited-OCR
  - License: MIT License — `Copyright (c) 2026 Baidu`

### MIT License Notice (Upstream Models & Benchmark)

The following standard MIT License text applies to `baidu/Unlimited-SVG`, `ernie-research/Unlimited-SVG-Bench`, `baidu/Unlimited-OCR`, and `deepseek-ai/DeepSeek-OCR`:

```text
MIT License

Copyright (c) 2026 Baidu   (baidu/Unlimited-SVG, ernie-research/Unlimited-SVG-Bench, baidu/Unlimited-OCR)
Copyright (c) 2023 DeepSeek (deepseek-ai/DeepSeek-OCR)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Bundled Test Fixture Attribution

- **`tests/fixtures/unlimited_svg_logo.png`** *(GitHub repository only; not distributed in the Hugging Face model repo)*
  - Origin: Verbatim byte-identical copy of `baidu/Unlimited-SVG/assets/logo.png` (verified revision `63a509cb`, SHA-256 `e1c533934d3d5abaa1666c8ce858d4f2195b14471c7e3b8f3da772972359652d`).
  - License & Trademark Notice: Distributed under the `baidu/Unlimited-SVG` MIT repository (`Copyright (c) 2026 Baidu`) solely as a visual regression test fixture. The image displays **Baidu** and **ERNIE** trademarks/logos; the MIT License does not grant trademark rights, and inclusion of this fixture does not imply endorsement by Baidu.

---

## Adapted Patterns & Code Attribution

- **Daisuke Majima (`john-rocky/hf-to-litertlm`, Apache License 2.0)**
  - Repository: https://github.com/john-rocky/hf-to-litertlm
  - Attribution: Adapted the multi-signature MoE placeholder-grafting pattern from `unlimitedocr2_work/moeop/graft.py` (Apache-2.0) in `src/deepseek_ocr_litert/sparse_decoder.py` and `scripts/build_sparse_decoder.py` (and the optional two-consumer delegate-fusion guard in `src/deepseek_ocr_litert/moe_implementations.py`), updated to use stock `litert-torch==0.11.1`, `litert-quantizer==0.12.0`, and `litert-lm-builder==0.21.0`.

---

## Upstream Toolchains & Runtimes

- **Google AI Edge LiteRT** (`google-ai-edge/LiteRT`, `ai-edge-litert`) — Apache License 2.0
- **Google AI Edge LiteRT-LM** (`google-ai-edge/LiteRT-LM`, `litert-lm`, `litert-lm-api`, `litert-lm-builder`, `CLiteRTLM.xcframework`, `litertlm-android`, `@litert-lm/core`) — Apache License 2.0
- **Google AI Edge LiteRT Torch & Quantizer** (`google-ai-edge/litert-torch`, `litert-quantizer`, `litert-converter`) — Apache License 2.0
- **Google AI Edge LiteRT JS** (`@litertjs/core`) — Apache License 2.0
- **Google AI Edge LiteRT Samples** (`google-ai-edge/litert-samples`) — Apache License 2.0
- **PyTorch / Torchvision / Safetensors / Pillow / NumPy / SciPy / FlatBuffers** — Respective BSD / Apache-2.0 / MIT-CMU licenses

---

## Secondary Community & Head-to-Head Benchmark References

- **mlx-vlm** (`Blaizzy/mlx-vlm`) — MIT License (used unmodified for M4 Pro MLX reference benchmarking)
- **unlimited-svg-mlx** (`Anionex/unlimited-svg-mlx`) — MIT License (used unmodified for M4 Pro MLX Q8/BF16 head-to-head benchmarking)
- **Unlimited-SVG-ONNX** (`linoyts/Unlimited-SVG-ONNX`) — MIT License (evaluated unmodified in Chrome WebGPU alongside `@huggingface/transformers` v4, Apache-2.0, and `onnxruntime-web`, MIT)
- **Unlimited-SVG-LiteRT** (`mlboydaisuke/Unlimited-SVG-LiteRT`) — MIT License (original community CPU artifact audited in Phase 0 and repaired as immutable Milestone 1 dense GPU baseline)
