---
license: apache-2.0
base_model: deepseek-ai/DeepSeek-OCR-2
base_model_relation: quantized
library_name: litert-lm
pipeline_tag: image-text-to-text
tags:
  - litert-lm
  - litert
  - deepseek-ocr-2
  - deepencoder-v2
  - ocr
  - document-parsing
  - vision-language
  - moe
  - sparse-moe
  - quantized
  - int4
  - int8
  - webgpu
---

# DeepSeek-OCR-2 for LiteRT-LM (Sparse MoE GPU & WebGPU)

> **Status:** Draft prepared locally — NOT uploaded to Hugging Face (awaiting user approval).

Standalone, direct-from-checkpoint **`.litertlm`** conversions of [**`deepseek-ai/DeepSeek-OCR-2`**](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) (Apache License 2.0) for Google's unmodified official **LiteRT-LM** runtimes (`litert-lm==0.21.0`, `@litert-lm/core@0.22.0-nightly.20261220`).

- **Architecture:** `DeepEncoderV2` (`1024×1024` `SAM ViT-B` + 24-layer `Qwen2-0.5B` visual causal flow + `896→1280` projector + `view_seperator` → `257` vision tokens) + 12-layer / 64-expert / top-6 sparse `CUSTOM "moe"` DeepSeek-V2 decoder (`odml.sdpa_transposed` + `odml.cache_update`, inline FP32 NeoX RoPE, `prefer_activation_type: fp32` on decoder).
- **Verified Numerical Parity:** PyTorch FP32 `cos = 1.00000000` (`max_err <= 7.32e-05`) across all `DeepEncoderV2` stages and real-weight decoder logits (`cos = 1.00000000`, `top1_match = True`); Apple Metal GPU `100%` accelerated (`w_fp16 / a_fp32` `cos = 0.99999987`, `506 ms`; `w_fp16 / a_fp16` with exact power-of-2 `qwen2_var_scale = 0.0625` preventing Qwen2 layer 2–23 RMSNorm FP16 overflow: `cos = 0.998381`, `365 ms`).
- **Source & Conversion Tooling:** [`KarthikeyanRanasthala/deepseek-ocr-litert`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert) (`scripts/build_deepseek_ocr2.py`, Apache-2.0).

---

## Model Artifacts & SHA-256 Checksums

| File | Preset | Size | Max Context | MoE / Vocab Quant | Max Static Active Tensor* | Target Runtime |
| :--- | :--- | ---: | :---: | :--- | :---: | :--- |
| **`deepseek-ocr-2-8k-int4_b32.litertlm`** *(Default Desktop)* | `desktop` | `2.963 GB` | 8,192 | `int4_b32` / `int8_ch` | `157.81 MiB` | macOS `litert-lm==0.21.0` (GPU / CPU) |
| **`deepseek-ocr-2-8k-int8_ch.litertlm`** *(Higher-Precision Desktop)* | `desktop` | `3.880 GB` | 8,192 | `int8_ch` / `int8_ch` | `157.81 MiB` | macOS `litert-lm==0.21.0` (GPU / CPU) |
| **`deepseek-ocr-2-browser-8k-int4_b32.litertlm`** *(Chrome WebGPU)* | `browser` | `2.815 GB` | 8,192 | `int4_b32` / `int4_b32` (all-inline) | **`78.91 MiB`** | Chrome WebGPU `@litert-lm/core@0.22.0-nightly.20261220` |
| **`deepseek-ocr-2-mobile-4k-int4_b32.litertlm`** *(4K Compact / Mobile-Ready)* | `mobile` | `2.813 GB` | 4,096 | `int4_b32` / `int4_b32` (external) | **`78.91 MiB`** | Verified on macOS GPU/CPU; **pending physical iOS/Android test** |

*\*Maximum estimated static active tensor size assuming fused `odml.sdpa_transposed` and FP16 vision activations.*

```text
f0b3bb3159a19abd7cc6d7fbe9c11b2d5719dc673eb729f64a33c635c7431dbc  deepseek-ocr-2-8k-int4_b32.litertlm
a11402be073dc337e374b66964240435d94d55a825b5eb6a07a623a57132a574  deepseek-ocr-2-8k-int8_ch.litertlm
2a3e3a71bb9f54d2ab232b5a257ea69ddb62307d6ed14c98ca3d99ec44e85038  deepseek-ocr-2-mobile-4k-int4_b32.litertlm
86655c00016878c0210b0b20df4e33d79ed8e7b677c032770b0f1c4453a68a55  deepseek-ocr-2-browser-8k-int4_b32.litertlm
```

---

## Quickstart (Official `litert-lm==0.21.0` Python API)

```python
import tempfile
from pathlib import Path
from PIL import Image, ImageOps
import litert_lm as lm

cache_dir = Path("./litert_cache")
cache_dir.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory() as td:
    canvas = Path(td) / "page_1024.png"
    with Image.open("document.png") as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        ImageOps.pad(im, (1024, 1024), method=Image.Resampling.BICUBIC, color=(127, 127, 127)).save(canvas)

    with lm.Engine(
        "deepseek-ocr-2-8k-int4_b32.litertlm",
        backend=lm.Backend.GPU(),
        vision_backend=lm.Backend.GPU(),
        max_num_images=1,
        max_num_tokens=8192,
        cache_dir=str(cache_dir),
    ) as engine:
        msg = lm.Message.user(
            lm.Contents.of(
                lm.Content.ImageFile(str(canvas)),
                "<image_soft_token>\n<|grounding|>Convert the document to markdown. ",
            )
        )
        with engine.create_conversation(max_output_tokens=2048) as chat:
            for chunk in chat.send_message_stream(msg):
                print(chunk, end="", flush=True)
```

---

## Verified Execution & OCR Benchmarks (Apple M4 Pro, macOS 27.3)

*Only directly executed configurations are listed below. Physical iOS and Android runs of `deepseek-ocr-2-mobile-4k-int4_b32.litertlm` have not yet been executed and are intentionally not claimed here.*

Evaluated on 5 ground-truth rendered document types (`ocr_invoice`, `ocr_paper_abstract`, `ocr_benchmark_table`, `ocr_two_column_news`, `ocr_code_and_formula`) with greedy decoding (`temperature = 0.0`):

| Profile & Runtime | Warm Init | Warm TTFT | Prefill | Decode | Peak Memory | 5-Doc Mean CER / Char Sim | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **`8k-int4_b32`** (`litert-lm==0.21.0`, GPU) | `0.10 s` | **`0.54 s`** | `1,803 t/s` | **`230.4 t/s`** | `3.23 GiB` | **`0.0236` / `97.65%`** | `CER = 0.0000` on table & 2-col news; multi-image (`max_num_images=2`) verified (`2.38 s`) |
| **`8k-int8_ch`** (`litert-lm==0.21.0`, GPU) | `0.11 s` | **`0.54 s`** | `1,825 t/s` | `220.3 t/s` | `2.99 GiB` | `0.0373` / `96.28%` | `CER = 0.0000` on paper abstract & table |
| **`mobile-4k-int4_b32`** (`litert-lm==0.21.0`, GPU) | `0.10 s` | **`0.54 s`** | `1,829 t/s` | **`244.0 t/s`** | **`2.61 GiB`** | `0.0374` / `96.27%` | All static tensors `<= 78.91 MiB`; pending physical phone validation |
| **`mobile-4k-int4_b32`** (`litert-lm==0.21.0`, CPU 8t) | `0.13 s` | `1.30 s` | `755 t/s` | `87.5 t/s` | `3.49 GiB` | `0.0406` / `95.95%` | `CER = 0.0000` on table |
| **`browser-8k-int4_b32`** (Chrome WebGPU, `@litert-lm/core@0.22.0-nightly.20261220`) | `7.69 s` cold | **`0.81–0.84 s`** | — | **`147.6–192.9 chunks/s`** | — | `CER = 0.0000` (table) / `0.0344` (invoice) | 2-fixture live Chrome WebGPU smoke (`2.61–2.92 s` wall/page, `0` page errors) |

---

## License & Attribution

- **Model Weights & Architecture (`deepseek-ai/DeepSeek-OCR-2`):** Apache License 2.0, Copyright (c) DeepSeek.
- **Conversion Tooling (`deepseek-ocr-litert`):** Apache License 2.0.
