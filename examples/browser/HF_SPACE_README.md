---
title: Unlimited-SVG LiteRT WebGPU
emoji: 🎨
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: In-browser 2048x2048 image-to-SVG with LiteRT-LM on WebGPU
models:
  - karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM
  - baidu/Unlimited-SVG
---

# Unlimited-SVG · LiteRT-LM WebGPU

Convert an image to editable SVG in your browser. This Space runs [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG), a sparse mixture-of-experts vision-language model with a 2048 × 2048 image encoder, on your own GPU through Google's official [`@litert-lm/core`](https://github.com/google-ai-edge/LiteRT-LM) WebGPU runtime.

## Try it

1. Click **Load Model**. The first load downloads 2.5–2.7 GB.
2. Click **Generate SVG**. An example image is already selected, and you can drop, paste, or upload your own.
3. Check the result in **Preview** or **Compare**, then copy or download the SVG.
4. Explore the named layers in the **Layers** panel. Hover to spotlight one, click to isolate it, use the eye to hide it, or press **Play build** to watch the SVG assemble. Copy and Download export only the visible layers.

## Requirements

- Desktop Chrome or Edge with WebGPU. A GPU with `shader-f16` support is recommended.
- 16 GB of RAM or more. Chrome used 9–11 GiB with the model loaded on a MacBook Pro M4 Pro, the only machine this has been tested on.
- About 3 GB of free disk space for each cached model.

Mobile browsers are untested and may run out of memory. For phones, see the native [iOS and Android examples](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert/tree/main/examples).

## Models

| Model | Download | Context | Use it for |
| :--- | ---: | ---: | :--- |
| 8K INT4-b32 (recommended) | 2.74 GB | 8,192 tokens | Detailed images that need long SVG output |
| 4K INT4-b32 | 2.73 GB | 4,096 tokens | Lower memory use |
| 4K INT4-b128 | 2.51 GB | 4,096 tokens | Lowest memory use, with slightly lower accuracy |

You can also load your own browser-preset `.litertlm` build from a URL or a local file.

## Privacy

Everything runs on your device. Images and generated SVGs are never uploaded. The page only makes network requests for its own files and for the model file, which comes from the Hugging Face Hub.

## Caching

In Chrome and Edge, the model is stored in the browser after the first download, so later loads skip it. **Clear cache** deletes it. Private windows and devices low on disk space may not be able to store it. The browser can also keep separate caches for this page inside huggingface.co and for the direct `*.static.hf.space` address, so switching between them may download the model again.

## Safety

Generated SVG is untrusted model output. The app reduces it to an allowlist of static SVG elements and attributes, and displays it only as an isolated image. Inspect downloaded files before embedding them inline in another page.

## Links

- Model files: [`karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM`](https://huggingface.co/karthikeyan-ranasthala/Unlimited-SVG-LiteRT-LM)
- Source code: [`KarthikeyanRanasthala/deepseek-ocr-litert`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert)
- Base model: [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (MIT)
