---
title: DeepSeek-OCR-2 LiteRT WebGPU
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_description: In-browser document OCR with LiteRT-LM on WebGPU
models:
  - karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-LM
  - deepseek-ai/DeepSeek-OCR-2
tags:
  - webgpu
  - litert-lm
  - ocr
  - deepseek-ocr-2
  - sparse-moe
---

# DeepSeek-OCR-2 · LiteRT-LM WebGPU

Turn a document image into Markdown in your browser. This Space runs [`deepseek-ai/DeepSeek-OCR-2`](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2), a sparse mixture-of-experts vision-language model, on your own GPU through Google's official [`@litert-lm/core`](https://github.com/google-ai-edge/LiteRT-LM) WebGPU runtime.

## Try it

1. Click **Load Model**. The first load downloads 2.8 GB.
2. Click **Read Document**. An example is already selected, and you can drop, paste, or upload your own image.
3. Read the result in **Rendered**, see where each block was found in **Layout**, or check the exact model output in **Raw**. You can copy it as Markdown or plain text, or download a `.md` file.

## Tasks

| Task | Returns |
| :--- | :--- |
| Document to Markdown (default) | Headings, paragraphs, and tables, with a box for each block |
| OCR with boxes | Each line of text with its box. Words can run together. |
| Free OCR | Text only |
| Parse a figure | A description of a chart or diagram |
| Layout analysis | Boxes and block types only |

You can also write your own prompt.

## Requirements

- Desktop Chrome or Edge with WebGPU. A GPU with `shader-f16` support is recommended.
- 16 GB of RAM or more. Chrome used 10–11 GB with the model loaded on a MacBook Pro M4 Pro, the only machine this has been tested on.
- About 3 GB of free disk space for the cached model.

Mobile browsers are untested and may run out of memory.

## Limitations

- **One view per page.** The model reads the whole image once at 1024 × 1024 (257 vision tokens). Upstream's `crop_mode=True` dynamic crops are not included, so small print on dense pages can be missed.
- **Dollar amounts in tables** can come back as `\(2,499.00` instead of `$2,499.00`. The app shows the output as the model wrote it.
- **Figure descriptions** can contain wrong details.
- **Repetition.** Upstream's `no_repeat_ngram_size` is not applied, so a difficult page can end in repeated text. Cancel the run, or crop the image to a smaller area.

Check anything important against the original document.

## Privacy

Everything runs on your device. Images and results are never uploaded. The page only makes network requests for its own files and for the model file, which comes from the Hugging Face Hub.

## Caching

In Chrome and Edge, the model is stored in the browser after the first download, so later loads skip it. **Clear cache** deletes it. Private windows and devices low on disk space may not be able to store it. The browser can also keep separate caches for this page inside huggingface.co and for the direct `*.static.hf.space` address, so switching between them may download the model again.

## Safety

Model output is untrusted. The app never inserts it as HTML: it rebuilds headings, text, code, and tables from a fixed list of elements, and drops scripts, styles, links, images, and event handlers. Copied and downloaded Markdown can still contain HTML, so sanitize it before publishing it on a page.

## Links

- Model files: [`karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-LM`](https://huggingface.co/karthikeyan-ranasthala/DeepSeek-OCR-2-LiteRT-LM)
- Source code: [`KarthikeyanRanasthala/deepseek-ocr-litert`](https://github.com/KarthikeyanRanasthala/deepseek-ocr-litert)
- Base model: [`deepseek-ai/DeepSeek-OCR-2`](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) (Apache-2.0)
