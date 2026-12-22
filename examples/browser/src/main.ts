/// <reference types="vite/client" />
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

type AppState = 'idle' | 'loading' | 'running';

interface WebGpuAdapterLike {
  features: ReadonlySet<string>;
}

interface WebGpuNavigator extends Navigator {
  gpu?: {
    requestAdapter(): Promise<WebGpuAdapterLike | null>;
  };
}

// Expose the bundled sanitizer for end-to-end Playwright security smoke assertions.
(globalThis as Record<string, unknown>).__unlimitedSvgSanitize = sanitizeSvgForSafePreview;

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

let appState: AppState = 'idle';
let engine: Engine | null = null;
let loadedMaxTokens = 8192;
let activeConversation: Awaited<ReturnType<Engine['createConversation']>> | null = null;
let selectedImageFile: File | null = null;
let currentInputPreviewUrl: string | null = null;
let currentPreviewUrl: string | null = null;
let finalSanitizedSvg: string | null = null;
let finalDownloadName = 'unlimited-svg.svg';
let wasCancelled = false;
let wasmLoaded = false;

function setStatus(msg: string, isError = false): void {
  statusEl.textContent = msg;
  statusEl.className = isError ? 'status error' : 'status';
}

function syncUiState(): void {
  const busy = appState !== 'idle';
  loadBtn.disabled = busy;
  modelUrlInput.disabled = busy;
  modelFileInput.disabled = busy;
  maxTokensSelect.disabled = busy;
  imageInput.disabled = busy;
  runBtn.disabled = busy || !engine || !selectedImageFile;
  cancelBtn.disabled = appState !== 'running';
  downloadBtn.disabled = busy || !finalSanitizedSvg;
}

function setAppState(next: AppState): void {
  appState = next;
  syncUiState();
}

function clearSvgPreview(): void {
  if (currentPreviewUrl) {
    URL.revokeObjectURL(currentPreviewUrl);
    currentPreviewUrl = null;
  }
  svgPreviewImg.removeAttribute('src');
}

function updateSvgPreview(svgMarkup: string): void {
  if (currentPreviewUrl) URL.revokeObjectURL(currentPreviewUrl);
  // Rendering via <img src="blob:image/svg+xml"> guarantees browsers isolate SVG
  // with zero script execution and zero external subresource loading.
  const blob = new Blob([svgMarkup], { type: 'image/svg+xml;charset=utf-8' });
  currentPreviewUrl = URL.createObjectURL(blob);
  svgPreviewImg.src = currentPreviewUrl;
}

function getWasmBaseUrl(): string {
  const base = import.meta.env.BASE_URL || '/';
  return base.endsWith('/') ? `${base}wasm/` : `${base}/wasm/`;
}

loadBtn.addEventListener('click', async () => {
  if (appState !== 'idle') return;
  setAppState('loading');
  try {
    const gpu = (navigator as WebGpuNavigator).gpu;
    if (!gpu) {
      throw new Error('WebGPU is not available in this browser.');
    }
    const adapter = await gpu.requestAdapter();
    if (!adapter) {
      throw new Error('No WebGPU adapter is available in this browser.');
    }
    const hasShaderF16 = adapter.features.has('shader-f16');
    const f16Warning = hasShaderF16
      ? ''
      : ' (Warning: WebGPU adapter does not advertise shader-f16; FP16 vision shaders may fail or run slowly.)';
    if (!hasShaderF16) {
      console.warn(
        'WebGPU adapter does not advertise shader-f16; FP16 vision shaders may fail or run slowly.',
      );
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
    setStatus(`Loading @litert-lm/core WebGPU WASM runtime...${f16Warning}`);
    if (!wasmLoaded) {
      await loadLiteRtLm(getWasmBaseUrl());
      wasmLoaded = true;
    }

    const maxNumTokens = Number(maxTokensSelect.value) || 8192;
    setStatus(`Compiling Unlimited-SVG on WebGPU (ctx=${maxNumTokens})...${f16Warning}`);
    engine = await Engine.create({
      model: modelSource,
      backend: Backend.GPU,
      visionBackend: Backend.GPU,
      maxNumTokens,
      maxNumImages: 1,
      benchmarkEnabled: true,
    });
    loadedMaxTokens = maxNumTokens;
    const initSec = (performance.now() - t0) / 1000;
    setStatus(
      `Engine ready on WebGPU in ${initSec.toFixed(2)}s (ctx=${loadedMaxTokens}).${f16Warning}`,
    );
    metricsEl.textContent = `Init: ${initSec.toFixed(2)}s | Ctx: ${loadedMaxTokens}`;
  } catch (err) {
    setStatus(`Load failed: ${err instanceof Error ? err.message : String(err)}`, true);
  } finally {
    setAppState('idle');
  }
});

imageInput.addEventListener('change', () => {
  if (appState !== 'idle') return;
  const file = imageInput.files?.[0] ?? null;
  selectedImageFile = file;
  if (currentInputPreviewUrl) {
    URL.revokeObjectURL(currentInputPreviewUrl);
    currentInputPreviewUrl = null;
  }
  if (file) {
    currentInputPreviewUrl = URL.createObjectURL(file);
    inputPreviewImg.src = currentInputPreviewUrl;
  } else {
    inputPreviewImg.removeAttribute('src');
  }
  syncUiState();
});

cancelBtn.addEventListener('click', () => {
  if (appState !== 'running') return;
  wasCancelled = true;
  cancelBtn.disabled = true;
  setStatus('Cancelling generation...');
  if (activeConversation) {
    activeConversation.cancel();
  }
});

runBtn.addEventListener('click', async () => {
  if (appState !== 'idle' || !engine || !selectedImageFile) return;

  // Capture immutable per-run state so UI/model config cannot drift mid-run
  const runEngine = engine;
  const runImageFile = selectedImageFile;
  const runImageName = runImageFile.name;
  const runMaxNumTokens = loadedMaxTokens;
  const maxOutputTokens = Math.max(512, runMaxNumTokens - 1200);

  wasCancelled = false;
  finalSanitizedSvg = null;
  finalDownloadName = (runImageName.replace(/\.[^.]+$/, '') || 'unlimited-svg') + '.svg';
  rawSvgEl.textContent = '';
  clearSvgPreview();
  setAppState('running');

  try {
    const tPrep0 = performance.now();
    setStatus('Preprocessing image to 2048x2048...');
    const preparedBlob = await preprocessImageForUnlimitedSvg(runImageFile);
    const prepMs = performance.now() - tPrep0;

    if (wasCancelled) {
      setStatus('Generation cancelled.');
      return;
    }

    setStatus(
      `Running 2048x2048 DeepEncoder + sparse MoE streaming generation (ctx=${runMaxNumTokens}, maxOut=${maxOutputTokens})...`,
    );
    const conv = await runEngine.createConversation({
      sessionConfig: { maxOutputTokens },
    });

    if (wasCancelled) {
      await conv.close();
      setStatus('Generation cancelled.');
      return;
    }
    activeConversation = conv;

    const tSend = performance.now();
    let tFirst: number | null = null;
    let rawText = '';
    let chunks = 0;
    let lastPreviewAt = 0;
    let finishReason: string | null = null;
    let benchInfo: Awaited<ReturnType<typeof conv.getBenchmarkInfo>> | null = null;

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
                `Chunks: ${chunks} | ~${((chunks - 1) / genSec).toFixed(1)} chunks/s`;
            }
          }
        }
      } finally {
        reader.releaseLock();
      }

      try {
        benchInfo = await conv.getBenchmarkInfo();
      } catch {
        benchInfo = null;
      }
    } finally {
      activeConversation = null;
      await conv.close();
    }

    if (wasCancelled) {
      setStatus('Generation cancelled.');
      return;
    }

    const tEnd = performance.now();
    const ttftSec = tFirst !== null ? (tFirst - tSend) / 1000 : (tEnd - tSend) / 1000;
    const genSec = tFirst !== null ? Math.max((tEnd - tFirst) / 1000, 1e-3) : 1e-3;
    const chunksPerSec = chunks > 1 ? (chunks - 1) / genSec : 0;

    const finalCheck = sanitizeSvgForSafePreview(rawText, false);
    if (finalCheck.svg && finalCheck.xmlValid) {
      finalSanitizedSvg = finalCheck.svg;
      updateSvgPreview(finalCheck.svg);
      setStatus(
        `Done (${finishReason ?? 'stop'}): valid sanitized SVG (${finalCheck.svg.length} chars).`,
      );
    } else {
      setStatus(
        `Finished without complete valid SVG: ${finalCheck.error ?? 'incomplete output'}`,
        true,
      );
    }

    const throughputSummary =
      benchInfo && benchInfo.lastDecodeTokensPerSecond > 0
        ? `Prefill: ${benchInfo.lastPrefillTokenCount} tok (${benchInfo.lastPrefillTokensPerSecond.toFixed(1)} tok/s) | ` +
          `Decode: ${benchInfo.lastDecodeTokenCount} tok (${benchInfo.lastDecodeTokensPerSecond.toFixed(1)} tok/s)`
        : `Chunks: ${chunks} | Rate: ${chunksPerSec.toFixed(1)} chunks/s`;

    metricsEl.textContent =
      `Prep: ${prepMs.toFixed(0)}ms | Wall TTFT: ${ttftSec.toFixed(2)}s | ` +
      `${throughputSummary} | Total: ${((tEnd - tSend) / 1000).toFixed(2)}s | ` +
      `Valid XML: ${finalCheck.xmlValid}`;
  } catch (err) {
    if (wasCancelled) {
      setStatus('Generation cancelled.');
    } else {
      setStatus(`Generation error: ${err instanceof Error ? err.message : String(err)}`, true);
    }
  } finally {
    setAppState('idle');
  }
});

downloadBtn.addEventListener('click', () => {
  if (!finalSanitizedSvg) return;
  const blob = new Blob([finalSanitizedSvg], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = finalDownloadName;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

syncUiState();
