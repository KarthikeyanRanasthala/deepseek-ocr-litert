---
license: apache-2.0
base_model: deepseek-ai/DeepSeek-OCR-2
base_model_relation: quantized
library_name: litert-lm
pipeline_tag: image-text-to-text
language:
  - multilingual
tags:
  - litert-lm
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

# DeepSeek-OCR-2 for LiteRT-LM (Sparse MoE GPU, WebGPU & Physical Mobile)

Standalone, direct-from-checkpoint **`.litertlm`** conversions of [**`deepseek-ai/DeepSeek-OCR-2`**](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) (Apache License 2.0) for Google's unmodified official **LiteRT-LM** runtimes (`litert-lm==0.21.0`, `CLiteRTLM.xcframework v0.21.0`, `litertlm-android:0.21.0`, `@litert-lm/core@0.22.0-nightly.20261220`).

- **Architecture:** `DeepEncoderV2` (`1024×1024` `SAM ViT-B` + 24-layer `Qwen2-0.5B` visual causal flow with adaptive max-normalized FP16 RMSNorm + `896→1280` projector + `view_seperator` → `257` vision tokens) + 12-layer / 64-expert / top-6 sparse `CUSTOM "moe"` DeepSeek-V2 decoder (`odml.sdpa_transposed` + `odml.cache_update`, inline FP32 NeoX RoPE, `prefer_activation_type: fp32` on decoder).
- **Verified Numerical Parity:** PyTorch FP32 `cos = 1.00000000` (`max_err <= 7.53e-05`) across all `DeepEncoderV2` stages and real-weight decoder logits (`seq_len=4`, PyTorch FP32: `cos = 1.00000000`, `top1_match = True`); Apple Metal GPU `100%` accelerated (`w_fp16 / a_fp32` `cos = 0.99999987`, `520.5 ms`; `w_fp16 / a_fp16` with adaptive max-normalized RMSNorm eliminating both Qwen2 layer 2–23 FP16 overflow [`max_abs = 649.25`, unscaled `cos = 0.0930`] and subnormal `eps` underflow: **`cos = 0.9916–0.9989`** across 9 test inputs [6 document/figure images + 3 solid-color canvases], `0.998338` on `fig1.png` at `367.3 ms` warm).
- **Source & Conversion Tooling:** [`KarthikeyanRanasthala/deepseek-ocr-litert`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert) ([`scripts/build_deepseek_ocr2.py`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert/blob/main/scripts/build_deepseek_ocr2.py), Apache-2.0; deterministic `--source-date-epoch 1797897600`).
- **Release:** `v0.2.1` *(metadata-only Jinja template update for structured image callers such as Google AI Edge Gallery `1.0.25` CPU; bytes `>= 32,768` are bit-for-bit identical to immutable `v0.2.0`)*.
- **In-Browser WebGPU Demo:** [`karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-WebGPU`](https://huggingface.co/spaces/karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-WebGPU).

---

## Model Artifacts & SHA-256 Checksums

| File | Preset | Size | Max Context | MoE / Vocab Quant | Max Static Active Tensor* | Verified Runtimes |
| :--- | :--- | ---: | :---: | :--- | :---: | :--- |
| **`deepseek-ocr-2-8k-int4_b32.litertlm`** *(Default Desktop)* | `desktop` | `2.963 GB` | 8,192 | `int4_b32` / `int8_ch` | `157.81 MiB` | macOS M4 Pro `litert-lm==0.21.0` (GPU) |
| **`deepseek-ocr-2-8k-int8_ch.litertlm`** *(INT8 Channelwise Alternative)* | `desktop` | `3.880 GB` | 8,192 | `int8_ch` / `int8_ch` | `157.81 MiB` | macOS M4 Pro `litert-lm==0.21.0` (GPU) |
| **`deepseek-ocr-2-browser-8k-int4_b32.litertlm`** *(Chrome WebGPU)* | `browser` | `2.815 GB` | 8,192 | `int4_b32` / `int4_b32` (all-inline) | **`78.91 MiB`** | Chrome WebGPU `@litert-lm/core@0.22.0-nightly.20261220` |
| **`deepseek-ocr-2-mobile-4k-int4_b32.litertlm`** *(Physical Mobile & Compact 4K)* | `mobile` | `2.813 GB` | 4,096 | `int4_b32` / `int4_b32` (external) | **`78.91 MiB`** | macOS M4 Pro (GPU/CPU), **Physical iPhone 15** (Metal GPU), **Physical OnePlus Pad Lite** (CPU + Mali-G57 OpenCL GPU) |

*\*Maximum estimated static active tensor size assuming fused `odml.sdpa_transposed` and FP16 vision activations.*

```text
b912d8c3caa91d6437e56673136b5971c40a084d22bbeaf968e0741a6801ab9a  deepseek-ocr-2-8k-int4_b32.litertlm
da06cb86bc9c1bd038e9f1e4f92c24684ebb310d4aa170bda3ab7e9af33bb9f0  deepseek-ocr-2-8k-int8_ch.litertlm
2d611a6bf32b971d759a3da77d7e788748283a3311db02ab0a879dd217f8d10f  deepseek-ocr-2-mobile-4k-int4_b32.litertlm
267d0771b160f1d25a84dee8135162a9ec050fcaeda5a7e3ab0e354dde1ec483  deepseek-ocr-2-browser-8k-int4_b32.litertlm
```

---

## Quickstart

> **Note on the Hugging Face "Use this model" widget:** The Hub's auto-generated LiteRT-LM snippet uses a text-only prompt (`--prompt="Write me a poem"`) without an image attachment. Because DeepSeek-OCR-2 is an image-to-text OCR model, use one of the multimodal OCR commands below instead.

### 1. Download & Run the Standalone CLI Helper *(Recommended)*

Install dependencies (`Python 3.12`) and download the recommended default desktop bundle, checksums, helper script, and a sample document:

```sh
pip install litert-lm==0.21.0 pillow huggingface_hub
hf download karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-LM \
  deepseek-ocr-2-8k-int4_b32.litertlm \
  SHA256SUMS.deepseek-ocr-2.txt \
  run_ocr2.py \
  samples/ocr_invoice.png \
  --local-dir .

shasum -a 256 -c SHA256SUMS.deepseek-ocr-2.txt --ignore-missing
python run_ocr2.py \
  --model deepseek-ocr-2-8k-int4_b32.litertlm \
  --image samples/ocr_invoice.png \
  --mode markdown \
  --stream
```

### 2. Official `litert-lm` CLI (`--from-huggingface-repo`)

Attach a pre-padded `1024×1024` canvas (`samples/ocr_invoice_1024.png` is included in this repository). Passing raw non-square images directly to `litert-lm run` skips `(127, 127, 127)` bicubic letterbox padding and measurably degrades character accuracy (e.g., `INV0ICE` instead of `INVOICE` on `samples/ocr_invoice.png`); for arbitrary documents, prefer `run_ocr2.py` above.

```sh
hf download karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-LM samples/ocr_invoice_1024.png --local-dir .
litert-lm run --from-huggingface-repo karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-LM \
  deepseek-ocr-2-8k-int4_b32.litertlm --backend gpu --vision-backend gpu \
  --attachment samples/ocr_invoice_1024.png \
  --prompt $'<image_soft_token>\n<|grounding|>Convert the document to markdown.'
```

### 3. Official `litert-lm==0.21.0` Python API

```python
import tempfile
from pathlib import Path
from PIL import Image, ImageOps
import litert_lm as lm

cache_dir = Path("./litert_cache")
cache_dir.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory() as td:
    canvas = Path(td) / "page_1024.png"
    with Image.open("samples/ocr_invoice.png") as raw:
        im = ImageOps.exif_transpose(raw)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            im = bg
        else:
            im = im.convert("RGB")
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
                "<image_soft_token>\n<|grounding|>Convert the document to markdown.",
            )
        )
        with engine.create_conversation(max_output_tokens=2048) as chat:
            for chunk in chat.send_message_stream(msg):
                print(chunk, end="", flush=True)
```

### 4. Google AI Edge Gallery (`1.0.25` Android — CPU Only)

Import `deepseek-ocr-2-mobile-4k-int4_b32.litertlm` (`v0.2.1`) into **Google AI Edge Gallery `1.0.25`** (Android Play Store) with these exact settings **at import time** *(Max tokens is read-only after import)*:

- **Backend:** **CPU only** *(Gallery defaults newly imported models to CPU; selecting **GPU** in Gallery `1.0.25` triggers an upstream ML Drift IR abort at `convert_embedding_lookup.cc:233` tracked in [`google-ai-edge/LiteRT#13459`](https://github.com/google-ai-edge/LiteRT/issues/13459#issuecomment-7991069641) — use standalone `litertlm-android:0.21.0` for Android GPU acceleration)*.
- **Support image:** `ON`
- **Default max tokens:** `4096` *(drag the slider to `4096` during import; `Max tokens` is read-only after import)*
- **Default temperature:** `0.00`
- **Prompt (Ask Image):** Attach a document image (pre-padded `1024×1024` for best accuracy) and send `<|grounding|>Convert the document to markdown.` or `Free OCR.` *(no need to type `<image_soft_token>`; the `v0.2.1` Jinja template inserts `<image_soft_token>\n` automatically; verified live on OnePlus Pad Lite CPU at `Temp = 0.00` in `2.8 min` on `samples/ocr_invoice_1024.png` with `0` crashes)*. Note that Gallery's Markdown bubble flattens inline HTML `<table>` markup into run-on text visually — tap **Copy** beneath the response to retrieve the intact raw Markdown + `<table><tr><td>...</td></tr></table>` HTML verbatim.
- **macOS Google AI Edge Gallery `0.3.0` (`2026-09-18`):** Unsupported/unverified for these custom MoE `.litertlm` bundles; use `litert-lm` (`0.20.1`/`0.21.0`) or Chrome WebGPU on macOS.

---

## Verified Execution & OCR Benchmarks

*Only physically executed configurations on owned hardware are listed below. Untested devices (including iQOO Z10R for DeepSeek-OCR-2), simulators, and emulators are intentionally excluded.*

Desktop & browser evaluated on 5 ground-truth rendered document types (`ocr_invoice`, `ocr_paper_abstract`, `ocr_benchmark_table`, `ocr_two_column_news`, `ocr_code_and_formula`) with stripped prompts matching upstream `modeling_deepseekocr2.py:251-252`, greedy decoding (`temperature = 0.0`), and symmetric plain-text CER/WER scoring. Physical mobile evaluated as a 2-fixture smoke test (`ocr_invoice`, `ocr_benchmark_table`):

| Device / Profile & Runtime | Cold / Warm Init | Warm TTFT / Wall | Prefill | Decode | Memory (Footprint / Peak) | OCR Accuracy (Symmetric CER / Char Sim) | Notes |
| :--- | :---: | ---: | ---: | ---: | :--- | :---: | :--- |
| **MacBook Pro M4 Pro** — `8k-int4_b32` (`litert-lm==0.21.0`, GPU) | `1.15 s` / **`0.10 s`** | **`0.55 s`** warm TTFT* | `1,785 t/s` | **`231.2 t/s`** | `3.23 GiB` post-conv / `3.35 GiB` RSS | **`0.0099` / `99.02%`** (5-doc) | **Recommended desktop default** (`CER = 0.0000` on abstract, table, 2-col news; `code`: `0.0179`) |
| **MacBook Pro M4 Pro** — `8k-int8_ch` (`litert-lm==0.21.0`, GPU) | `1.46 s` / `0.12 s` | **`0.56 s`** warm TTFT* | `1,782 t/s` | `219.0 t/s` | `2.98 GiB` post-conv / `4.23 GiB` RSS | `0.0236` / `97.65%` (5-doc) | `CER = 0.0000` on abstract & table; `code`: **`0.0159`**; drops news masthead (`0.0704`) |
| **MacBook Pro M4 Pro** — `mobile-4k-int4_b32` (`litert-lm==0.21.0`, GPU) | `1.05 s` / **`0.09 s`** | **`0.55 s`** warm TTFT* | `1,825 t/s` | **`246.5 t/s`** | **`2.61 GiB`** post-conv / `3.19 GiB` RSS | **`0.0195` / `98.06%`** (5-doc) | All static active tensors `<= 78.91 MiB`; `CER = 0.0000` on 3/5 docs |
| **MacBook Pro M4 Pro** — `mobile-4k-int4_b32` (`litert-lm==0.21.0`, CPU 8t) | **`0.13 s`** / `0.11 s` | `1.32 s` warm TTFT* | `735 t/s` | `85.2 t/s` | `3.46 GiB` post-conv / **`7.85 GiB` RSS** | **`0.0195` / `98.06%`** (5-doc) | Matches M4 Pro mobile-profile GPU CER identically |
| **MacBook Pro M4 Pro (Chrome WebGPU)** — `browser-8k-int4_b32` (`@litert-lm/core@0.22.0-nightly.20261220`) | `13.87 s` cold | **`0.85 s`** 5-doc mean TTFT (`0.84 s` warm, `2.06–2.90 s` wall) | — | **`208.9 chunks/s`** | `10.2–10.7 GB` Chrome total (Space smoke; `>= 16 GB` RAM recommended) | **`0.0195` / `98.06%`** (5-doc) | Full 5-fixture live Chrome WebGPU pass (`0` page errors); matches mobile-profile native accuracy |
| **Physical iPhone 15** (`iPhone15,4`, 5.55 GiB, iOS 27.3) — `mobile-4k-int4_b32` (`CLiteRTLM v0.21.0`, Metal GPU, `--no-residency`) | `23.22 s` cold / **`0.83 s`** warm | `14.24 / 16.69 s` (`invoice`) · `16.37 / 189.46 s` (`table`)† | `77.8 / 236.8 t/s` (`invoice`) · `85.6 / 1.6 t/s` (`table`)† | **`38.18 / 26.78 t/s`** (`invoice`) · `27.41 / 20.73 t/s` (`table`) | **`1,783–1,801 MiB`** `phys` (`2.24–2.26 GiB` proc-avail) | **`0.0000`** (`table`) · `0.0317` (`invoice`) | **2-fixture smoke (4/4 pass, exit `0`, zero cold-launch jetsam)**; byte-identical repeats |
| **Physical OnePlus Pad Lite** (`OPD2481`, MT6789 Helio G100, 7.50 GiB, Android 16) — `mobile-4k-int4_b32` (`litertlm-android:0.21.0`, CPU 6t) | `2.29 s` | `86.42 / 83.61 s` wall (`est. vis 39.87 / 37.54 s`) | `24.4 / 25.2 t/s` | `9.56 / 9.61 t/s` | `VmHWM 4,607 MiB` | `0.0317` (`invoice`, 2/2) | 1-fixture smoke (2/2 pass, `thermal 0->0`); byte-identical repeats |
| **Physical OnePlus Pad Lite** (`OPD2481`, **ARM Mali-G57 MC2**) — `mobile-4k-int4_b32` (`litertlm-android:0.21.0`, OpenCL GPU) | `59.02 s` cold / **`8.43 s`** warm | `71.92 / 75.75 s` (`invoice`) · `74.27 s` (`table`); `~38.2–39.0 s` TTFT (`1.1–1.2×` CPU wall) | **`40.5–41.4 t/s`** (`1.65×` CPU prefill) | **`10.16 / 9.05 t/s`** (`invoice`) · `8.67 t/s` (`table`) | **`VmHWM 1,680–1,706 MiB`** | **`0.0000`** (`table`) · `0.0317` (`invoice`) | **2-fixture smoke (3/3 pass, `thermal 0->0`):** `711/711` prefill, `684/684` decode, **`3,577/3,577` `DeepEncoderV2`** → 1 `LITERT_CL` partition each; auxiliary `vision_adapter` (`1/1`) & embedder lookup run on CPU XNNPACK by design |

*\*Native M4 Pro warm TTFT excludes fixture 1's cold-pipeline compilation (`all-5 mean TTFT`: `0.81 s` GPU, `1.42 s` CPU).*
*†iPhone 15 `wall` times measure `send_message_stream` after `conversation_create` (end-to-end console timestamps from engine-ready to result were `~28.0 s` for cold invoice iter 1 and `~23.7 s` for warm table iter 1). `table` iter 2 ran back-to-back as the 4th consecutive GPU run under `thermal=2->0` / possible screen auto-lock throttling (`189.46 s` wall, **`171.36 s` decoder TTFT**, `1.6 tok/s` prefill, `20.73 tok/s` decode, exit `0`, byte-identical `CER = 0.0000`). Android `est. vis` (`vis_s`) is `wall_ttft - dec_ttft` (estimated vision + preprocessing overhead).*

---

## Known Limitations & Differences from Upstream PyTorch

1. **Single-View Global OCR Only (No Dynamic Multi-Crop):** Released 1024 px `.litertlm` bundles execute the **`1024×1024` global view (`257` vision tokens)** only. Upstream's `crop_mode=True` dynamic tiling (2–6 local `768×768` crops for images > 768 px) and `no_repeat_ngram_size=20` are not included in stock single-view `.litertlm` metadata, so very dense multi-column pages may differ from upstream's cropped pipeline.
2. **Single-Page-Per-Turn Recommended:** While `max_num_images=2` runs without crashing, empirically the model transcribes only one page body per turn; submit one document page per conversation.
3. **Preprocessing Parity:** 1024 px global-view bundles expect `(127, 127, 127)` aspect-preserving bicubic letterbox padding (matching upstream `base_size=1024`). If exporting custom 768 px bundles, note that upstream's non-crop 768 px path uses direct square resize without padding.
4. **Decoder Precision:** Keep the bundled `prefer_activation_type: fp32` metadata on the decoder (`tf_lite_prefill_decode`) — forcing FP16 decoder activations triggered repetition collapse in earlier Unlimited-SVG testing of this shared DeepSeek-V2 MoE decoder architecture.
5. **iOS 6 GB Storage & Metal Residency:** On 6 GB iPhones (iPhone 15), set `litert_lm_engine_settings_set_gpu_enable_metal_residency_set(s, false)`. In our physical iPhone 15 run, free storage dropped from `4.58 GiB` to `2.82 GiB` (`~1.76 GiB` serialized Metal cache on top of the `2.62 GiB` model file).
6. **Table Currency Formatting:** Currency amounts inside HTML tables can occasionally emit LaTeX math delimiters such as `\(2,499.00` and `\)4,998.00` instead of `$2,499.00` and `$4,998.00` (observed identically across desktop, Chrome WebGPU, iPhone 15, and OnePlus Pad Lite).

---

## Rebuilding from Upstream Weights

Clone [`KarthikeyanRanasthala/deepseek-ocr-litert`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert), download `deepseek-ai/DeepSeek-OCR-2` (`model-00001-of-000001.safetensors`, `tokenizer.json`, `config.json`) into `artifacts/deepseek-ocr-2/`, and run:

```sh
uv sync --locked
uv run python scripts/build_deepseek_ocr2.py --preset desktop --moe-quant int4_b32 --out artifacts/deepseek-ocr-2-8k-int4_b32.litertlm
uv run python scripts/build_deepseek_ocr2.py --preset desktop --moe-quant int8_ch --out artifacts/deepseek-ocr-2-8k-int8_ch.litertlm
uv run python scripts/build_deepseek_ocr2.py --preset mobile --out artifacts/deepseek-ocr-2-mobile-4k-int4_b32.litertlm
uv run python scripts/build_deepseek_ocr2.py --preset browser --out artifacts/deepseek-ocr-2-browser-8k-int4_b32.litertlm
```

---

## License, Attribution & Modification Notice

- **Upstream Model Weights & Architecture (`deepseek-ai/DeepSeek-OCR-2`):** [Apache License 2.0](https://huggingface.co/karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-LM/blob/main/LICENSE) (byte-identical to upstream [`deepseek-ai/DeepSeek-OCR-2/LICENSE.txt`](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2/blob/main/LICENSE.txt)), **`Copyright (c) 2023 DeepSeek`**.
- **Modifications Made in This Distribution:** Converted weights to LiteRT-LM `.litertlm` format (FP16 `DeepEncoderV2` weights with adaptive max-normalized FP16 RMSNorm, INT4-b32 or INT8-ch sparse `CUSTOM "moe"` decoder weights, INT8-ch or INT4-b32 vocabulary weights, precomputed FP32 NeoX RoPE table, and `FastVlm 1024×1024` `LlmMetadataProto`).
- **Conversion Tooling & Helper Script (`run_ocr2.py`, `deepseek-ocr-litert`):** [Apache License 2.0](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert/blob/main/LICENSE). See [`THIRD_PARTY_NOTICES.md`](https://huggingface.co/karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-LM/blob/main/THIRD_PARTY_NOTICES.md) for complete third-party attribution.

---

## Citation

If you use these converted DeepSeek-OCR-2 weights, please cite the upstream DeepSeek-OCR papers:

```bibtex
@article{wei2025deepseek,
  title={DeepSeek-OCR: Contexts Optical Compression},
  author={Wei, Haoran and Sun, Yaofeng and Li, Yukun},
  journal={arXiv preprint arXiv:2510.18234},
  year={2025}
}
@article{wei2026deepseek,
  title={DeepSeek-OCR 2: Visual Causal Flow},
  author={Wei, Haoran and Sun, Yaofeng and Li, Yukun},
  journal={arXiv preprint arXiv:2601.20552},
  year={2026}
}
```
