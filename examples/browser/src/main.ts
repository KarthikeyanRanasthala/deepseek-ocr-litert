/**
 * Minimal browser demonstration calling Google's official `@litert-lm/core`
 * WebGPU API directly — zero custom inference SDK or wrapper.
 *
 * Requires an all-inline browser preset artifact (`--preset browser`), e.g.:
 *   unlimited-svg-m7-browser-8k-int4_b32.litertlm
 */

import { Backend, Engine, loadLiteRtLm } from '@litert-lm/core';
import {
  preprocessImageForUnlimitedSvg,
  sanitizeSvgForSafePreview,
  UNLIMITED_SVG_PROMPT,
} from './preprocess';

const modelUrlInput = document.getElementById('modelUrl') as HTMLInputElement;
const modelFileInput = document.getElementById('modelFile') as HTMLInputElement;
const maxTokensSelect = document.getElementById('maxTokens') as HTMLSelectElement;
const loadBtn = document.getElementById('loadBtn') as HTMLButtonElement;
const imageInput = document.getElementById('imageFile') as HTMLInputElement;
const runBtn = document.getElementById('runBtn') as HTMLButtonElement;
const cancelBtn = document.getElementById('cancelBtn') as HTMLButtonElement;
const downloadBtn = document.getElementById('downloadBtn') as HTMLButtonElement;
const statusEl = document.getElementById('status') as HTMLDivElement;
const metricsEl = document.getElementById('metrics') as HTMLDivElement;
const inputPreviewImg = document.getElementById('inputPreview') as HTMLImageElement;
const svgPreviewImg = document.getElementById('svgPreview') as HTMLImageElement;
const rawSvgEl = document.getElementById('rawSvg') as HTMLPreElement;

let engine: Engine | null = null;
let activeConversation: Awaited<ReturnType<Engine['createConversation']>> | null = null;
let selectedImageFile: File | null = null;
let currentPreviewUrl: string | null = null;
let finalSanitizedSvg: string | null = null;
let wasmLoaded = false;

function setStatus(msg: string, isError = false): void {
  statusEl.textContent = msg;
  statusEl.className = isError ? 'status error' : 'status';
}

function updateSvgPreview(svgMarkup: string): void {
  if (currentPreviewUrl) URL.revokeObjectURL(currentPreviewUrl);
  // Rendering via <img src="blob:image/svg+xml"> guarantees browsers isolate SVG
  // with zero script execution and zero external subresource loading.
  const blob = new Blob([svgMarkup], { type: 'image/svg+xml;charset=utf-8' });
  currentPreviewUrl = URL.createObjectURL(blob);
  svgPreviewImg.src = currentPreviewUrl;
}

loadBtn.addEventListener('click', async () => {
  loadBtn.disabled = true;
  runBtn.disabled = true;
  try {
    if (!('gpu' in navigator)) {
      throw new Error('WebGPU is not available in this browser.');
    }
    const localModel = modelFileInput.files?.[0];
    const modelSource: string | File = localModel ?? modelUrlInput.value.trim();
    if (!modelSource) {
      throw new Error('Provide a browser-preset .litertlm URL or select a local .litertlm file.');
    }

    if (engine) {
      await engine.close();
      engine = null;
    }

    const t0 = performance.now();
    setStatus('Loading @litert-lm/core WebGPU WASM runtime...');
    if (!wasmLoaded) {
      await loadLiteRtLm('/wasm/');
      wasmLoaded = true;
    }

    const maxNumTokens = Number(maxTokensSelect.value) || 8192;
    setStatus(`Compiling Unlimited-SVG on WebGPU (ctx=${maxNumTokens})...`);
    engine = await Engine.create({
      model: modelSource,
      backend: Backend.GPU,
      visionBackend: Backend.GPU,
      maxNumTokens,
      maxNumImages: 1,
    });
    const initSec = (performance.now() - t0) / 1000;
    setStatus(`Engine ready on WebGPU in ${initSec.toFixed(2)}s (ctx=${maxNumTokens}).`);
    metricsEl.textContent = `Init: ${initSec.toFixed(2)}s`;
    runBtn.disabled = !selectedImageFile;
  } catch (err) {
    setStatus(`Load failed: ${err instanceof Error ? err.message : String(err)}`, true);
  } finally {
    loadBtn.disabled = false;
  }
});

imageInput.addEventListener('change', () => {
  const file = imageInput.files?.[0] ?? null;
  selectedImageFile = file;
  if (file) {
    inputPreviewImg.src = URL.createObjectURL(file);
    runBtn.disabled = !engine;
  } else {
    runBtn.disabled = true;
  }
});

cancelBtn.addEventListener('click', () => {
  if (activeConversation) {
    activeConversation.cancel();
    setStatus('Generation cancelled.');
  }
});

runBtn.addEventListener('click', async () => {
  if (!engine || !selectedImageFile) return;
  runBtn.disabled = true;
  cancelBtn.disabled = false;
  downloadBtn.disabled = true;
  finalSanitizedSvg = null;
  rawSvgEl.textContent = '';

  const maxNumTokens = Number(maxTokensSelect.value) || 8192;
  const maxOutputTokens = Math.max(512, maxNumTokens - 1192);

  try {
    const tPrep0 = performance.now();
    setStatus('Preprocessing image to 2048x2048...');
    const preparedBlob = await preprocessImageForUnlimitedSvg(selectedImageFile);
    const prepMs = performance.now() - tPrep0;

    setStatus('Running 2048x2048 DeepEncoder + sparse MoE streaming generation...');
    const conv = await engine.createConversation({
      sessionConfig: { maxOutputTokens },
    });
    activeConversation = conv;

    const tSend = performance.now();
    let tFirst: number | null = null;
    let rawText = '';
    let chunks = 0;
    let lastPreviewAt = 0;
    let finishReason: string | null = null;

    try {
      const stream = conv.sendMessageStream({
        role: 'user',
        content: [
          { type: 'image', data: preparedBlob },
          { type: 'text', text: UNLIMITED_SVG_PROMPT },
        ],
      });

      const reader = stream.getReader();
      try {
        while (true) {
          const { value: msg, done } = await reader.read();
          if (done || !msg) break;
          if (msg.finish_reason) finishReason = msg.finish_reason;
          let delta = '';
          if (Array.isArray(msg.content)) {
            for (const part of msg.content) {
              if (part.type === 'text' && part.text) delta += part.text;
            }
          } else if (typeof msg.content === 'string') {
            delta = msg.content;
          }
          if (delta) {
            if (tFirst === null) tFirst = performance.now();
            rawText += delta;
            chunks++;
            rawSvgEl.textContent = rawText;

            const now = performance.now();
            if (now - lastPreviewAt > 250) {
              lastPreviewAt = now;
              const preview = sanitizeSvgForSafePreview(rawText, true);
              if (preview.svg) updateSvgPreview(preview.svg);
              const genSec = Math.max((now - tFirst) / 1000, 1e-3);
              metricsEl.textContent =
                `Prep: ${prepMs.toFixed(0)}ms | TTFT: ${((tFirst - tSend) / 1000).toFixed(2)}s | ` +
                `Chunks: ${chunks} | ~${((chunks - 1) / genSec).toFixed(1)} tok/s`;
            }
          }
        }
      } finally {
        reader.releaseLock();
      }
    } finally {
      activeConversation = null;
      await conv.close();
    }

    const tEnd = performance.now();
    const ttftSec = tFirst !== null ? (tFirst - tSend) / 1000 : (tEnd - tSend) / 1000;
    const genSec = tFirst !== null ? Math.max((tEnd - tFirst) / 1000, 1e-3) : 1e-3;
    const tokPerSec = chunks > 1 ? (chunks - 1) / genSec : 0;

    const finalCheck = sanitizeSvgForSafePreview(rawText, false);
    if (finalCheck.svg && finalCheck.xmlValid) {
      finalSanitizedSvg = finalCheck.svg;
      updateSvgPreview(finalCheck.svg);
      downloadBtn.disabled = false;
      setStatus(`Done (${finishReason ?? 'stop'}): valid sanitized SVG (${finalCheck.svg.length} chars).`);
    } else {
      setStatus(`Finished without complete valid SVG: ${finalCheck.error ?? 'incomplete output'}`, true);
    }
    metricsEl.textContent =
      `Prep: ${prepMs.toFixed(0)}ms | Wall TTFT: ${ttftSec.toFixed(2)}s | ` +
      `Chunks: ${chunks} | Decode: ${tokPerSec.toFixed(1)} tok/s | ` +
      `Total: ${((tEnd - tSend) / 1000).toFixed(2)}s | Valid XML: ${finalCheck.xmlValid}`;
  } catch (err) {
    setStatus(`Generation error: ${err instanceof Error ? err.message : String(err)}`, true);
  } finally {
    runBtn.disabled = !engine || !selectedImageFile;
    cancelBtn.disabled = true;
  }
});

downloadBtn.addEventListener('click', () => {
  if (!finalSanitizedSvg) return;
  const blob = new Blob([finalSanitizedSvg], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = (selectedImageFile?.name.replace(/\.[^.]+$/, '') || 'unlimited-svg') + '.svg';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
