# Third-Party Notices and Attribution

This repository builds clean-room, Apache-2.0 licensed conversion, testing, and benchmarking tooling targeting the DeepSeek-OCR model family on Google AI Edge LiteRT / LiteRT-LM. When distributing converted `.litertlm` artifacts derived from upstream weights, retain all applicable upstream license notices and attribution.

---

## Upstream Model Architectures, Weights & Evaluation Benchmarks

- **Unlimited-SVG** (`baidu/Unlimited-SVG`)
  - Repository: https://github.com/baidu/Unlimited-SVG
  - Weights: https://huggingface.co/baidu/Unlimited-SVG (verified revision `63a509cb`, SHA-256 `d37b9687...`)
  - License: MIT License — Copyright (c) 2026 Baidu

- **Unlimited-SVG-Bench** (`ernie-research/Unlimited-SVG-Bench`)
  - Dataset: https://huggingface.co/datasets/ernie-research/Unlimited-SVG-Bench (verified revision `7e733a76`, 50 stratified images across 15 categories used for Milestone 6 evaluation)
  - Paper: *Unlimited-SVG* (arXiv:2612.24780)
  - License: MIT License — Copyright (c) 2026 Baidu (`assets/LICENSE`)

- **DeepSeek-OCR** (`deepseek-ai/DeepSeek-OCR`)
  - Repository: https://github.com/deepseek-ai/DeepSeek-OCR
  - Weights: https://huggingface.co/deepseek-ai/DeepSeek-OCR
  - License: MIT License — Copyright (c) DeepSeek

- **Unlimited-OCR** (`baidu/Unlimited-OCR`)
  - Weights: https://huggingface.co/baidu/Unlimited-OCR
  - License: MIT License — Copyright (c) 2026 Baidu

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
- **hf-to-litertlm** (`john-rocky/hf-to-litertlm`) — Apache-2.0 License (referenced during Phase 0 feasibility research)
- **Unlimited-SVG-LiteRT** (`mlboydaisuke/Unlimited-SVG-LiteRT`) — MIT License (original community CPU artifact audited in Phase 0 and repaired as immutable Milestone 1 dense GPU baseline)
