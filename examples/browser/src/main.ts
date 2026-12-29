/// <reference types="vite/client" />
/**
 * Unlimited-SVG browser app calling Google's official `@litert-lm/core` WebGPU
 * API directly — zero custom inference SDK or wrapper.
 *
 * Requires an all-inline browser preset artifact (`--preset browser`); see
 * `config.ts` for the published ones.
 */

import {
  Backend,
  Engine,
  loadLiteRtLm,
  type ModelLoadProgress,
  type ModelSource,
  SamplerType,
  WebGpuDeviceLostError,
} from '@litert-lm/core';
import { getDefaultModelCache } from '@litert-lm/core/model-cache';
import {
  CUSTOM_PRESET_ID,
  EXAMPLE_IMAGES,
  LOCAL_MODEL_FILE,
  MODEL_PRESETS,
} from './config';
import { createLayersPanel } from './layers-panel';
import {
  preprocessImageForUnlimitedSvg,
  sanitizeSvgForSafePreview,
  UNLIMITED_SVG_PROMPT,
} from './preprocess';

type AppState = 'idle' | 'loading' | 'running';
type Tone = 'info' | 'ok' | 'warn' | 'error';
type Conversation = Awaited<ReturnType<Engine['createConversation']>>;

interface WebGpuNavigator extends Navigator {
  gpu?: {
    requestAdapter(): Promise<{ features: ReadonlySet<string> } | null>;
  };
  deviceMemory?: number;
}

interface ModelRequest {
  id: string;
  label: string;
  model: string | ModelSource | File;
  maxNumTokens: number;
}

interface DecodedImage {
  blob: Blob;
  width: number;
  height: number;
}

// Expose the bundled sanitizer for end-to-end Playwright security smoke assertions.
(globalThis as Record<string, unknown>).__unlimitedSvgSanitize = sanitizeSvgForSafePreview;

/** Context reserved for the 1,060-token image prompt, plus headroom. */
const PROMPT_TOKEN_RESERVE = 1200;
const NARROW_LAYOUT = '(max-width: 859px)';

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id}`);
  return el as T;
}

const gpuBadge = byId('gpuBadge');
const deviceBanner = byId('deviceBanner');
const presetsEl = byId('presets');
const clearCacheBtn = byId<HTMLButtonElement>('clearCacheBtn');
const customDrawer = byId<HTMLDetailsElement>('customDrawer');
const modelUrlInput = byId<HTMLInputElement>('modelUrl');
const modelFileInput = byId<HTMLInputElement>('modelFile');
const maxTokensSelect = byId<HTMLSelectElement>('maxTokens');
const loadBtn = byId<HTMLButtonElement>('loadBtn');
const cancelLoadBtn = byId<HTMLButtonElement>('cancelLoadBtn');
const loadNote = byId('loadNote');
const progressEl = byId('loadProgress');
const progressStage = byId('progressStage');
const progressNumbers = byId('progressNumbers');
const progressTrack = byId('progressTrack');
const progressBar = byId('progressBar');
const dropzone = byId('dropzone');
const imageInput = byId<HTMLInputElement>('imageFile');
const inputPreviewImg = byId<HTMLImageElement>('inputPreview');
const inputInfo = byId('inputInfo');
const examplesEl = byId('examples');
const temperatureInput = byId<HTMLInputElement>('temperature');
const temperatureValue = byId('temperatureValue');
const maxOutputInput = byId<HTMLInputElement>('maxOutput');
const maxOutputValue = byId('maxOutputValue');
const runBtn = byId<HTMLButtonElement>('runBtn');
const cancelBtn = byId<HTMLButtonElement>('cancelBtn');
const runNote = byId('runNote');
const copyBtn = byId<HTMLButtonElement>('copyBtn');
const downloadBtn = byId<HTMLButtonElement>('downloadBtn');
const statusEl = byId('status');
const viewsEl = byId('views');
const swatchesEl = byId('swatches');
const svgPreviewImg = byId<HTMLImageElement>('svgPreview');
const svgUnderlayImg = byId<HTMLImageElement>('svgUnderlay');
const compareStage = byId('compareStage');
const compareInputImg = byId<HTMLImageElement>('compareInput');
const compareSvgImg = byId<HTMLImageElement>('compareSvg');
const compareHandle = byId('compareHandle');
const codeInfo = byId('codeInfo');
const rawSvgEl = byId('rawSvg');
const metricsEl = byId('metrics');

const nav = navigator as WebGpuNavigator;
const presetRadios = new Map<string, HTMLInputElement>();
const cachedBadges = new Map<string, HTMLElement>();
const exampleButtons = new Map<string, HTMLButtonElement>();
const examplePromises = new Map<string, Promise<DecodedImage>>();
const readyExamples = new Map<string, DecodedImage>();

let appState: AppState = 'idle';
let engine: Engine | null = null;
let wasmLoaded = false;
let loadedModel: { id: string; label: string; maxNumTokens: number; initSec: number } | null = null;
let loadAbort: AbortController | null = null;
let activeConversation: Conversation | null = null;
let wasCancelled = false;
let selectedPresetId = MODEL_PRESETS[0].id;
let selectedImage: { blob: Blob; name: string } | null = null;
let imageLoading = false;
let imageSelectionId = 0;
let cachedModelCount = 0;
let clearCacheArmed: number | null = null;
let finalSanitizedSvg: string | null = null;
let finalDownloadName = 'unlimited-svg.svg';

const layersPanel = createLayersPanel({
  show: updateSvgPreview,
  onFilterChange: syncExportLabels,
  copyText,
});

// ---------------------------------------------------------------------------
// Formatting and status
// ---------------------------------------------------------------------------

const errorText = (err: unknown): string => (err instanceof Error ? err.message : String(err));
const seconds = (ms: number): string => `${(ms / 1000).toFixed(2)}s`;
const megabytes = (bytes: number): string =>
  Math.round(bytes / 1e6).toLocaleString('en-US');

function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`;
  return `${(bytes / 1e3).toFixed(1)} KB`;
}

function setStatus(msg: string, tone: Tone = 'info'): void {
  statusEl.textContent = msg;
  statusEl.className = tone === 'info' ? 'status' : `status ${tone}`;
}

function setLoadNote(msg: string, tone: Tone = 'info'): void {
  loadNote.textContent = msg;
  loadNote.className = tone === 'info' ? 'note' : `note ${tone}`;
}

function renderMetrics(items: ReadonlyArray<readonly [label: string, value: string]>): void {
  metricsEl.replaceChildren(
    ...items.flatMap(([label, value], i) => {
      const metric = document.createElement('span');
      metric.className = 'metric';
      const strong = document.createElement('b');
      strong.textContent = value;
      metric.append(`${label}: `, strong);
      if (i === 0) return [metric];
      const sep = document.createElement('span');
      sep.className = 'metric-sep';
      sep.textContent = ' | ';
      return [sep, metric];
    }),
  );
}

// ---------------------------------------------------------------------------
// State machine: every load and run starts from `idle` and returns to it
// ---------------------------------------------------------------------------

function maxOutputCap(): number {
  const ctx = loadedModel?.maxNumTokens ?? selectedMaxNumTokens();
  return Math.max(512, ctx - PROMPT_TOKEN_RESERVE);
}

function syncUiState(): void {
  const idle = appState === 'idle';
  const running = appState === 'running';

  for (const radio of presetRadios.values()) radio.disabled = !idle;
  modelUrlInput.disabled = !idle;
  modelFileInput.disabled = !idle;
  maxTokensSelect.disabled = !idle;
  clearCacheBtn.disabled = !idle || cachedModelCount === 0;

  loadBtn.disabled = !idle;
  loadBtn.textContent =
    appState === 'loading'
      ? 'Loading…'
      : !loadedModel
        ? 'Load Model'
        : loadedModel.id === selectedPresetId
          ? 'Reload Model'
          : 'Switch Model';
  cancelLoadBtn.hidden = appState !== 'loading';

  // Choosing the next image while a multi-GB model downloads is fine.
  imageInput.disabled = running;
  for (const button of exampleButtons.values()) button.disabled = running;
  temperatureInput.disabled = running;
  maxOutputInput.disabled = running;

  const cap = maxOutputCap();
  if (Number(maxOutputInput.max) !== cap) {
    const wasAtCap = maxOutputInput.value === maxOutputInput.max;
    maxOutputInput.max = String(cap);
    if (wasAtCap) maxOutputInput.value = String(cap);
  }
  maxOutputValue.textContent = Number(maxOutputInput.value).toLocaleString('en-US');

  runBtn.disabled = !idle || !engine || !selectedImage;
  runBtn.textContent = running
    ? 'Generating…'
    : imageLoading && engine
      ? 'Loading image…'
      : 'Generate SVG';
  cancelBtn.disabled = !running || wasCancelled;
  if (!running) {
    runNote.textContent = !engine
      ? 'Load a model first.'
      : imageLoading
        ? 'Loading selected image…'
        : '';
  }
  copyBtn.disabled = !idle || !finalSanitizedSvg;
  downloadBtn.disabled = !idle || !finalSanitizedSvg;
}

/** Copy and Download export what is visible, and say so while layers are filtered. */
function syncExportLabels(): void {
  const filtered = layersPanel.isFiltered();
  copyBtn.textContent = filtered ? 'Copy visible SVG' : 'Copy SVG';
  downloadBtn.textContent = filtered ? 'Download visible .svg' : 'Download .svg';
}

function setAppState(next: AppState): void {
  appState = next;
  syncUiState();
}

async function disposeEngine(): Promise<void> {
  const old = engine;
  engine = null;
  loadedModel = null;
  try {
    await old?.close();
  } catch (err) {
    // Closing can fail after the GPU device is lost; the engine is dropped either way.
    console.warn('Failed to close the previous engine', err);
  }
}

/** Returns the message to show, dropping the engine first if its GPU device is gone. */
async function describeFailure(prefix: string, err: unknown): Promise<string> {
  if (err instanceof WebGpuDeviceLostError) {
    await disposeEngine();
    return (
      `The WebGPU device was lost (${err.reason}), usually because the GPU ran out of memory. ` +
      'Click Load Model to try again. If it keeps happening, pick a 4K model, close other tabs, or reload the page.'
    );
  }
  return `${prefix}: ${errorText(err)}`;
}

// ---------------------------------------------------------------------------
// Model selection and cache
// ---------------------------------------------------------------------------

function selectedMaxNumTokens(): number {
  const preset = MODEL_PRESETS.find((p) => p.id === selectedPresetId);
  return preset?.maxNumTokens ?? (Number(maxTokensSelect.value) || 8192);
}

function selectPreset(id: string): void {
  selectedPresetId = id;
  const radio = presetRadios.get(id);
  if (radio) radio.checked = true;
  customDrawer.open = id === CUSTOM_PRESET_ID;
  syncUiState();
}

function buildPresetPicker(): void {
  const options = [
    ...MODEL_PRESETS.map((p) => ({
      id: p.id,
      label: p.label,
      size: `${p.tag} · ${formatBytes(p.size)}`,
      detail: p.detail,
    })),
    {
      id: CUSTOM_PRESET_ID,
      label: 'Custom',
      size: 'URL or local file',
      detail: 'Your own browser-preset build',
    },
  ];
  for (const option of options) {
    const card = document.createElement('label');
    card.className = 'preset';

    const radio = document.createElement('input');
    radio.type = 'radio';
    radio.name = 'preset';
    radio.value = option.id;
    radio.addEventListener('change', () => selectPreset(option.id));

    const name = document.createElement('span');
    name.className = 'preset-name';
    const badge = document.createElement('span');
    badge.className = 'preset-badge';
    badge.textContent = 'Cached';
    badge.hidden = true;
    name.append(option.label, badge);

    const size = document.createElement('span');
    size.className = 'preset-size';
    size.textContent = option.size;
    const detail = document.createElement('span');
    detail.className = 'note';
    detail.textContent = option.detail;

    card.append(radio, name, size, detail);
    presetsEl.append(card);
    presetRadios.set(option.id, radio);
    cachedBadges.set(option.id, badge);
  }
}

function resolveModelRequest(): ModelRequest {
  const maxNumTokens = selectedMaxNumTokens();
  const preset = MODEL_PRESETS.find((p) => p.id === selectedPresetId);
  if (preset) {
    const { id, label, url, sha256, size } = preset;
    return { id, label, model: { url, sha256, size }, maxNumTokens };
  }
  const model = modelFileInput.files?.[0] ?? modelUrlInput.value.trim();
  if (!model) {
    throw new Error('Enter a browser-preset .litertlm URL or choose a local .litertlm file.');
  }
  return { id: CUSTOM_PRESET_ID, label: 'custom model', model, maxNumTokens };
}

/** Updates the Cached badges and returns the cache keys, or null if caching is unavailable. */
async function refreshCacheState(): Promise<Set<string> | null> {
  let keys: Set<string> | null = null;
  try {
    const models = await getDefaultModelCache()?.list();
    if (models) keys = new Set(models.map((m) => m.key));
  } catch (err) {
    console.warn('Failed to list cached models', err);
  }
  cachedModelCount = keys?.size ?? 0;
  for (const preset of MODEL_PRESETS) {
    const badge = cachedBadges.get(preset.id);
    if (badge) badge.hidden = !keys?.has(preset.sha256);
  }
  syncUiState();
  return keys;
}

function disarmClearCache(): void {
  if (clearCacheArmed !== null) window.clearTimeout(clearCacheArmed);
  clearCacheArmed = null;
  clearCacheBtn.textContent = 'Clear cache';
}

// Two clicks instead of confirm(): browsers block dialogs in cross-origin iframes
// such as the one huggingface.co/spaces embeds this page in.
clearCacheBtn.addEventListener('click', async () => {
  if (appState !== 'idle') return;
  if (clearCacheArmed === null) {
    clearCacheBtn.textContent = `Delete ${cachedModelCount} cached model${cachedModelCount === 1 ? '' : 's'}?`;
    clearCacheArmed = window.setTimeout(disarmClearCache, 4000);
    return;
  }
  disarmClearCache();
  clearCacheBtn.disabled = true;
  try {
    await getDefaultModelCache()?.clear();
    setLoadNote('Cache cleared. The next load downloads the model again.');
  } catch (err) {
    setLoadNote(`Could not clear the cache: ${errorText(err)}`, 'error');
  }
  await refreshCacheState();
});

customDrawer.addEventListener('toggle', () => {
  if (appState !== 'idle') return;
  if (customDrawer.open && selectedPresetId !== CUSTOM_PRESET_ID) selectPreset(CUSTOM_PRESET_ID);
});
modelUrlInput.addEventListener('input', () => {
  // A picked file wins over the URL, so typing a URL has to drop it.
  modelFileInput.value = '';
});
maxTokensSelect.addEventListener('change', syncUiState);

// ---------------------------------------------------------------------------
// Model loading
// ---------------------------------------------------------------------------

/** Renders load progress on a timer; the runtime reports it every 16 KB. */
function trackLoadProgress(isLocalFile: boolean): {
  update: (p: ModelLoadProgress) => void;
  setStage: (stage: string) => void;
  sawNetwork: () => boolean;
  stop: () => void;
} {
  const canCache = getDefaultModelCache() !== undefined;
  const samples: Array<{ t: number; bytes: number }> = [];
  let latest: ModelLoadProgress | null = null;
  let stage = '';
  let sawNetwork = false;

  // Cached reads skip padding between sections, so they end just short of 100%.
  const isFullyRead = ({ loadedBytes, totalBytes }: ModelLoadProgress): boolean =>
    totalBytes !== undefined && loadedBytes >= totalBytes * 0.999;

  const show = (text: string, numbers = '', fraction: number | null = null): void => {
    progressStage.textContent = text;
    progressNumbers.textContent = numbers;
    progressEl.toggleAttribute('data-indeterminate', fraction === null);
    if (fraction === null) {
      progressBar.style.width = '';
      progressTrack.removeAttribute('aria-valuenow');
    } else {
      const percent = Math.min(100, fraction * 100);
      progressBar.style.width = `${percent}%`;
      progressTrack.setAttribute('aria-valuenow', percent.toFixed(0));
    }
  };

  const render = (): void => {
    if (loadAbort?.signal.aborted) return show('Cancelling…');
    if (!latest) return show(stage);
    const { source, loadedBytes, totalBytes } = latest;
    if (isFullyRead(latest)) return show('Compiling WebGPU shaders…');
    const now = performance.now();
    samples.push({ t: now, bytes: loadedBytes });
    while (samples.length > 2 && now - samples[0].t > 3000) samples.shift();
    const elapsed = (now - samples[0].t) / 1000;
    const speed = elapsed > 0.3 ? (loadedBytes - samples[0].bytes) / 1e6 / elapsed : null;

    const text =
      source === 'cache'
        ? 'Loading from browser cache'
        : canCache
          ? 'Downloading once · cached in browser'
          : 'Downloading · this browser does not cache models';
    const parts = [
      totalBytes
        ? `${megabytes(loadedBytes)} / ${megabytes(totalBytes)} MB · ${((loadedBytes / totalBytes) * 100).toFixed(0)}%`
        : `${megabytes(loadedBytes)} MB`,
    ];
    if (speed !== null) parts.push(`${speed.toFixed(1)} MB/s`);
    show(text, parts.join(' · '), totalBytes ? loadedBytes / totalBytes : null);
  };

  progressEl.hidden = false;
  const timer = window.setInterval(render, 150);
  return {
    update: (p) => {
      const wasFullyRead = latest !== null && isFullyRead(latest);
      latest = p;
      if (p.source === 'network') sawNetwork = true;
      // Compiling can block the main thread right away, before the timer fires again.
      if (!wasFullyRead && isFullyRead(p)) render();
    },
    setStage: (next) => {
      stage = isLocalFile && next === 'model' ? 'Reading the local file and compiling shaders…' : next;
      if (stage === 'model') stage = 'Opening the model…';
      render();
    },
    sawNetwork: () => sawNetwork,
    stop: () => {
      window.clearInterval(timer);
      progressEl.hidden = true;
    },
  };
}

async function loadModel(): Promise<void> {
  if (appState !== 'idle') return;
  let request: ModelRequest;
  try {
    request = resolveModelRequest();
  } catch (err) {
    setLoadNote(errorText(err), 'error');
    setStatus(errorText(err), 'error');
    return;
  }

  const abort = new AbortController();
  loadAbort = abort;
  cancelLoadBtn.disabled = false;
  setLoadNote('');
  layersPanel.stopBuild();
  setAppState('loading');
  const progress = trackLoadProgress(request.model instanceof File);
  let loaded = false;

  try {
    setStatus(`Loading ${request.label}…`);
    progress.setStage('Checking WebGPU…');
    if (!nav.gpu) {
      throw new Error('WebGPU is not available in this browser. Use desktop Chrome or Edge.');
    }
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter is available in this browser.');
    const f16Warning = adapter.features.has('shader-f16')
      ? ''
      : ' This GPU does not support shader-f16, so image encoding may fail or run slowly.';

    // Two loaded engines would not fit in memory, so the old one goes first.
    await disposeEngine();

    const t0 = performance.now();
    if (!wasmLoaded) {
      progress.setStage('Loading the LiteRT-LM runtime…');
      await loadLiteRtLm(new URL(`${import.meta.env.BASE_URL}wasm/`, document.baseURI).href);
      wasmLoaded = true;
    }

    progress.setStage('model');
    // Precision is left to the model metadata on purpose: the decoder must stay
    // FP32, and passing `activationDataType` here would override that.
    engine = await Engine.create({
      model: request.model,
      backend: Backend.GPU,
      visionBackend: Backend.GPU,
      maxNumTokens: request.maxNumTokens,
      maxNumImages: 1,
      benchmarkEnabled: true,
      signal: abort.signal,
      onModelLoadProgress: progress.update,
    });
    loaded = true;
    const initSec = (performance.now() - t0) / 1000;
    loadedModel = {
      id: request.id,
      label: request.label,
      maxNumTokens: request.maxNumTokens,
      initSec,
    };
    setStatus(
      `Engine ready on WebGPU in ${initSec.toFixed(2)}s (ctx=${request.maxNumTokens}).${f16Warning}`,
      f16Warning ? 'warn' : 'ok',
    );
    setLoadNote(`Loaded: ${request.label}`);
    renderMetrics([
      ['Init', `${initSec.toFixed(2)}s`],
      ['Context', request.maxNumTokens.toLocaleString('en-US')],
    ]);
  } catch (err) {
    if (abort.signal.aborted) {
      setStatus('Model load cancelled.');
      setLoadNote('Load cancelled.');
    } else {
      const message = await describeFailure('Load failed', err);
      setStatus(message, 'error');
      setLoadNote(message, 'error');
    }
  } finally {
    progress.stop();
    loadAbort = null;
    setAppState('idle');
  }

  const cachedKeys = await refreshCacheState();
  const { model } = request;
  if (loaded && cachedKeys && progress.sawNetwork() && typeof model === 'object' && 'sha256' in model) {
    if (model.sha256 && !cachedKeys.has(model.sha256)) {
      setLoadNote(
        `Loaded: ${request.label}. The browser could not cache it (private window or low disk quota), so the next visit downloads it again.`,
        'warn',
      );
    }
  }
}

loadBtn.addEventListener('click', () => void loadModel());

cancelLoadBtn.addEventListener('click', () => {
  if (appState !== 'loading' || !loadAbort) return;
  cancelLoadBtn.disabled = true;
  setStatus('Cancelling the model load…');
  loadAbort.abort();
});

// ---------------------------------------------------------------------------
// Input image
// ---------------------------------------------------------------------------

/** Points `img` at `blob`, revoking the object URL it showed before. */
function showBlob(img: HTMLImageElement, blob: Blob | null): void {
  const previous = img.src;
  if (blob) img.src = URL.createObjectURL(blob);
  else img.removeAttribute('src');
  if (previous.startsWith('blob:')) URL.revokeObjectURL(previous);
}

async function decodeImageBlob(blob: Blob): Promise<DecodedImage> {
  const bitmap = await createImageBitmap(blob);
  const { width, height } = bitmap;
  bitmap.close();
  return { blob, width, height };
}

/**
 * Fetches and decodes a bundled example once per session. Static Spaces serve
 * Xet-backed PNGs with `cache-control: no-store`, so without an in-memory cache
 * every example click re-downloads over the network while Generate sits disabled.
 */
function loadExample(file: string): Promise<DecodedImage> {
  const cached = examplePromises.get(file);
  if (cached) return cached;
  const pending = fetch(new URL(`examples/${file}`, document.baseURI))
    .then(async (response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status} for ${file}`);
      return decodeImageBlob(await response.blob());
    })
    .then((decoded) => {
      readyExamples.set(file, decoded);
      return decoded;
    })
    .catch((err) => {
      examplePromises.delete(file);
      throw err;
    });
  examplePromises.set(file, pending);
  return pending;
}

function prefetchExamples(): void {
  for (const example of EXAMPLE_IMAGES) {
    void loadExample(example.file).catch(() => {
      // Background prefetch failures are silent; clicking retries and reports.
    });
  }
}

function setPressedExample(exampleFile: string | null): void {
  for (const [file, button] of exampleButtons) {
    button.setAttribute('aria-pressed', String(file === exampleFile));
  }
}

function applyDecodedImage(
  decoded: DecodedImage,
  name: string,
  exampleFile: string | null,
): void {
  setPressedExample(exampleFile);
  selectedImage = { blob: decoded.blob, name };
  imageLoading = false;
  showBlob(inputPreviewImg, decoded.blob);
  inputInfo.textContent = `${decoded.width} × ${decoded.height} · ${formatBytes(decoded.blob.size)}`;
  syncUiState();
}

async function selectImage(
  source: Blob | Promise<DecodedImage>,
  name: string,
  exampleFile: string | null = null,
): Promise<void> {
  if (appState === 'running') return;
  const selectionId = ++imageSelectionId;
  // Generate stays off until the new image is known to decode.
  selectedImage = null;
  imageLoading = true;
  setPressedExample(exampleFile);
  inputInfo.textContent = 'Loading image…';
  syncUiState();
  try {
    const decoded = source instanceof Blob ? await decodeImageBlob(source) : await source;
    if (selectionId !== imageSelectionId) return;
    applyDecodedImage(decoded, name, exampleFile);
  } catch (err) {
    if (selectionId !== imageSelectionId) return;
    console.warn('Failed to read the selected image', err);
    imageLoading = false;
    showBlob(inputPreviewImg, null);
    inputInfo.textContent = '';
    setStatus(`Could not read ${name} as an image. Use a PNG, JPEG, or WebP file.`, 'error');
    syncUiState();
  }
}

function selectExample(file: string): void {
  if (appState === 'running') return;
  if (
    !imageLoading &&
    selectedImage?.name === file &&
    exampleButtons.get(file)?.getAttribute('aria-pressed') === 'true'
  ) {
    return;
  }
  const ready = readyExamples.get(file);
  if (ready) {
    imageSelectionId++;
    applyDecodedImage(ready, file, file);
    return;
  }
  void selectImage(loadExample(file), file, file);
}

function buildExampleGallery(): void {
  for (const example of EXAMPLE_IMAGES) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'example';
    button.title = example.hint;
    button.setAttribute('aria-pressed', 'false');
    const img = document.createElement('img');
    img.src = new URL(`examples/${example.file}`, document.baseURI).href;
    img.alt = '';
    button.append(img, example.label);
    button.addEventListener('click', () => selectExample(example.file));
    examplesEl.append(button);
    exampleButtons.set(example.file, button);
  }
}

imageInput.addEventListener('change', () => {
  const file = imageInput.files?.[0];
  // Reset so that choosing the same file again still fires `change`.
  imageInput.value = '';
  if (file) void selectImage(file, file.name);
});

// Drops are handled page-wide so that a near miss doesn't navigate to the file.
window.addEventListener('dragover', (event) => {
  event.preventDefault();
  dropzone.classList.add('dragging');
});
window.addEventListener('dragleave', (event) => {
  if (!event.relatedTarget) dropzone.classList.remove('dragging');
});
window.addEventListener('drop', (event) => {
  event.preventDefault();
  dropzone.classList.remove('dragging');
  const file = event.dataTransfer?.files[0];
  if (file) void selectImage(file, file.name);
});
document.addEventListener('paste', (event) => {
  const file = Array.from(event.clipboardData?.files ?? []).find((f) =>
    f.type.startsWith('image/'),
  );
  if (!file) return;
  event.preventDefault();
  void selectImage(file, file.name || 'pasted-image.png');
});

temperatureInput.addEventListener('input', renderTemperature);
maxOutputInput.addEventListener('input', syncUiState);

function renderTemperature(): void {
  const value = Number(temperatureInput.value);
  temperatureValue.textContent = value === 0 ? '0.0 (greedy)' : value.toFixed(1);
}

// ---------------------------------------------------------------------------
// Output rendering
// ---------------------------------------------------------------------------

let previewRequestId = 0;
let previewFade: Animation | null = null;
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

function endPreviewFade(): void {
  previewFade?.cancel();
  previewFade = null;
  showBlob(svgUnderlayImg, null);
}

/**
 * Shows sanitized SVG in the Preview and Compare tabs. Rendering only through
 * `<img src="blob:image/svg+xml">` keeps scripts and external loads disabled.
 * The new image is decoded off-screen first so that streaming doesn't flicker.
 * With `fade`, it eases in over the previous frame, which waits in the underlay.
 */
function updateSvgPreview(svgMarkup: string, fade = false): void {
  const requestId = ++previewRequestId;
  const url = URL.createObjectURL(
    new Blob([svgMarkup], { type: 'image/svg+xml;charset=utf-8' }),
  );
  const probe = new Image();
  probe.onload = () => {
    if (requestId !== previewRequestId) {
      URL.revokeObjectURL(url);
      return;
    }
    endPreviewFade();
    const previous = svgPreviewImg.src;
    if (fade && previous && !reducedMotion.matches) {
      svgUnderlayImg.src = previous;
      previewFade = svgPreviewImg.animate([{ opacity: 0 }, { opacity: 1 }], {
        duration: 320,
        easing: 'ease-out',
      });
      previewFade.onfinish = endPreviewFade;
    } else if (previous.startsWith('blob:')) {
      URL.revokeObjectURL(previous);
    }
    svgPreviewImg.src = url;
    compareSvgImg.src = url;
  };
  probe.onerror = () => URL.revokeObjectURL(url);
  probe.src = url;
}

function clearOutput(): void {
  previewRequestId++;
  endPreviewFade();
  showBlob(svgPreviewImg, null);
  compareSvgImg.removeAttribute('src');
  showBlob(compareInputImg, null);
  rawSvgEl.textContent = '';
  codeInfo.textContent = 'No output yet.';
  finalSanitizedSvg = null;
  layersPanel.begin();
  syncExportLabels();
}

function countElements(svgMarkup: string): number {
  return new DOMParser()
    .parseFromString(svgMarkup, 'image/svg+xml')
    .documentElement.querySelectorAll('*').length;
}

const tabs = Array.from(document.querySelectorAll<HTMLButtonElement>('[role="tab"]'));

function selectTab(tab: HTMLButtonElement): void {
  for (const other of tabs) {
    const selected = other === tab;
    other.setAttribute('aria-selected', String(selected));
    other.tabIndex = selected ? 0 : -1;
    byId(other.getAttribute('aria-controls') ?? '').hidden = !selected;
  }
  swatchesEl.hidden = tab.id === 'tab-code';
  viewsEl.toggleAttribute('data-code', tab.id === 'tab-code');
}

tabs.forEach((tab, i) => {
  tab.addEventListener('click', () => selectTab(tab));
  tab.addEventListener('keydown', (event) => {
    const step = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0;
    if (!step) return;
    event.preventDefault();
    const next = tabs[(i + step + tabs.length) % tabs.length];
    selectTab(next);
    next.focus();
  });
});

const swatches = Array.from(swatchesEl.querySelectorAll<HTMLButtonElement>('button'));
for (const swatch of swatches) {
  swatch.addEventListener('click', () => {
    viewsEl.dataset.bg = swatch.dataset.bg;
    for (const other of swatches) other.setAttribute('aria-pressed', String(other === swatch));
  });
}

let splitPercent = 50;

function setSplit(percent: number): void {
  splitPercent = Math.min(100, Math.max(0, percent));
  compareStage.style.setProperty('--split', `${splitPercent}%`);
  compareHandle.setAttribute('aria-valuenow', splitPercent.toFixed(0));
}

function splitFromPointer(event: PointerEvent): void {
  const rect = compareStage.getBoundingClientRect();
  setSplit(((event.clientX - rect.left) / rect.width) * 100);
}

compareStage.addEventListener('pointerdown', (event) => {
  if (event.button !== 0) return;
  event.preventDefault();
  compareStage.setPointerCapture(event.pointerId);
  compareHandle.focus({ preventScroll: true });
  splitFromPointer(event);
});
compareStage.addEventListener('pointermove', (event) => {
  if (compareStage.hasPointerCapture(event.pointerId)) splitFromPointer(event);
});
compareHandle.addEventListener('keydown', (event) => {
  const next = {
    ArrowLeft: splitPercent - 5,
    ArrowRight: splitPercent + 5,
    Home: 0,
    End: 100,
  }[event.key];
  if (next === undefined) return;
  event.preventDefault();
  setSplit(next);
});

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

async function runGeneration(): Promise<void> {
  if (appState !== 'idle' || !engine || !loadedModel || !selectedImage) return;

  // Capture immutable per-run state so UI/model config cannot drift mid-run
  const runEngine = engine;
  const { initSec } = loadedModel;
  const image = selectedImage;
  const temperature = Number(temperatureInput.value);
  const maxOutputTokens = Math.min(Number(maxOutputInput.value), maxOutputCap());

  wasCancelled = false;
  clearOutput();
  finalDownloadName = (image.name.replace(/\.[^.]+$/, '') || 'unlimited-svg') + '.svg';
  showBlob(compareInputImg, image.blob);
  setAppState('running');

  const tStart = performance.now();
  let tFirst: number | null = null;
  let chunks = 0;
  const showWaiting = (): void => {
    if (wasCancelled || tFirst !== null) return;
    runNote.textContent = `Encoding the image… ${((performance.now() - tStart) / 1000).toFixed(1)}s`;
  };
  const waitingTimer = window.setInterval(showWaiting, 100);

  try {
    setStatus('Preparing the image at 2048 × 2048…');
    const preparedBlob = await preprocessImageForUnlimitedSvg(image.blob);
    const prepMs = performance.now() - tStart;
    if (wasCancelled) return;

    setStatus(
      `Encoding the image, then writing up to ${maxOutputTokens.toLocaleString('en-US')} tokens of SVG…`,
    );
    const conv = await runEngine.createConversation({
      sessionConfig: {
        maxOutputTokens,
        // The model metadata sets a GREEDY sampler, and unset fields inherit from
        // it, so temperature alone changes nothing: the type and k are required.
        ...(temperature > 0 && {
          samplerParams: {
            type: SamplerType.TOP_P,
            k: 64,
            p: 0.95,
            temperature,
            seed: Math.floor(Math.random() * 0x7fffffff),
          },
        }),
      },
    });

    const tSend = performance.now();
    let rawText = '';
    let finishReason: string | null = null;
    let benchInfo: Awaited<ReturnType<Conversation['getBenchmarkInfo']>> | null = null;

    try {
      if (wasCancelled) return;
      activeConversation = conv;
      const reader = conv
        .sendMessageStream({
          role: 'user',
          content: [
            { type: 'image', data: preparedBlob },
            { type: 'text', text: UNLIMITED_SVG_PROMPT },
          ],
        })
        .getReader();
      let nextPreviewAt = 0;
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
          if (!delta) continue;

          const now = performance.now();
          tFirst ??= now;
          rawText += delta;
          chunks++;
          if (now < nextPreviewAt || wasCancelled) continue;

          rawSvgEl.textContent = rawText;
          const preview = sanitizeSvgForSafePreview(rawText, true);
          if (preview.svg) layersPanel.update(preview.svg);
          const genSec = Math.max((now - tFirst) / 1000, 1e-3);
          const rate = `${((chunks - 1) / genSec).toFixed(1)} chunks/s`;
          runNote.textContent = `Writing SVG… ${rate}`;
          codeInfo.textContent = `${rawText.length.toLocaleString('en-US')} characters so far`;
          renderMetrics([
            ['Prep', `${prepMs.toFixed(0)}ms`],
            ['TTFT', seconds(tFirst - tSend)],
            ['Chunks', String(chunks)],
            ['Rate', rate],
            ['Elapsed', seconds(now - tSend)],
          ]);
          // Re-sanitizing costs more as the SVG grows; keep it under ~20% of the time.
          nextPreviewAt = now + Math.max(250, (performance.now() - now) * 5);
        }
      } finally {
        reader.releaseLock();
        rawSvgEl.textContent = rawText;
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
    if (wasCancelled) return;

    const tEnd = performance.now();
    const genSec = tFirst !== null ? Math.max((tEnd - tFirst) / 1000, 1e-3) : 1e-3;
    const outputTokens = benchInfo?.lastDecodeTokenCount || chunks;

    const finalCheck = sanitizeSvgForSafePreview(rawText, false);
    let elements = 0;
    if (finalCheck.svg && finalCheck.xmlValid) {
      finalSanitizedSvg = finalCheck.svg;
      elements = countElements(finalCheck.svg);
      layersPanel.update(finalCheck.svg);
      setStatus(
        `Done (${finishReason ?? 'stop'}): valid sanitized SVG (${finalCheck.svg.length} chars).`,
        'ok',
      );
    } else if (outputTokens >= maxOutputTokens - 1) {
      // The runtime reports `stop` here too, so the token count is the only signal.
      setStatus(
        `Stopped at the ${maxOutputTokens.toLocaleString('en-US')}-token limit before the SVG was complete. ` +
          'Raise Max output tokens, use the 8K model, or try a simpler image.',
        'warn',
      );
    } else {
      setStatus(
        `Finished without complete valid SVG: ${finalCheck.error ?? 'no SVG in the output'}`,
        'error',
      );
    }

    codeInfo.textContent =
      `${rawText.length.toLocaleString('en-US')} characters` +
      (elements ? ` · ${elements.toLocaleString('en-US')} elements` : '');
    renderMetrics([
      ['Init', `${initSec.toFixed(2)}s`],
      ['Prep', `${prepMs.toFixed(0)}ms`],
      ['Wall TTFT', seconds((tFirst ?? tEnd) - tSend)],
      benchInfo && benchInfo.lastDecodeTokensPerSecond > 0
        ? [
            'Decode',
            `${benchInfo.lastDecodeTokenCount} tok (${benchInfo.lastDecodeTokensPerSecond.toFixed(1)} tok/s)`,
          ]
        : ['Rate', `${(chunks > 1 ? (chunks - 1) / genSec : 0).toFixed(1)} chunks/s`],
      ['Total', seconds(tEnd - tSend)],
      ['SVG', `${formatBytes(new Blob([finalCheck.svg ?? rawText]).size)}, ${elements} elements`],
      ['Valid XML', String(finalCheck.xmlValid)],
    ]);
  } catch (err) {
    // cancel() rejects the pending read; that's reported below, not as a failure.
    if (!wasCancelled || err instanceof WebGpuDeviceLostError) {
      wasCancelled = false;
      setStatus(await describeFailure('Generation error', err), 'error');
    }
  } finally {
    window.clearInterval(waitingTimer);
    if (wasCancelled) setStatus('Generation cancelled.');
    layersPanel.finish(finalSanitizedSvg !== null);
    setAppState('idle');
  }
}

runBtn.addEventListener('click', () => void runGeneration());

cancelBtn.addEventListener('click', () => {
  if (appState !== 'running' || wasCancelled) return;
  wasCancelled = true;
  cancelBtn.disabled = true;
  runNote.textContent = 'Cancelling…';
  setStatus('Cancelling generation…');
  activeConversation?.cancel();
});

downloadBtn.addEventListener('click', () => {
  if (!finalSanitizedSvg) return;
  const blob = new Blob([layersPanel.visibleSvg(finalSanitizedSvg)], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = finalDownloadName;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // The async clipboard API can be blocked inside embedding iframes.
    const area = document.createElement('textarea');
    area.value = text;
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.append(area);
    area.select();
    const copied = document.execCommand('copy');
    area.remove();
    return copied;
  }
}

copyBtn.addEventListener('click', async () => {
  if (!finalSanitizedSvg) return;
  copyBtn.textContent = (await copyText(layersPanel.visibleSvg(finalSanitizedSvg)))
    ? 'Copied ✓'
    : 'Copy failed';
  setTimeout(syncExportLabels, 1500);
});

// ---------------------------------------------------------------------------
// Device capability
// ---------------------------------------------------------------------------

async function showGpuCapability(): Promise<void> {
  const show = (state: 'ready' | 'warn' | 'unsupported', text: string): void => {
    gpuBadge.dataset.state = state;
    gpuBadge.textContent = text;
  };
  try {
    const adapter = await nav.gpu?.requestAdapter();
    if (!adapter) show('unsupported', 'WebGPU not supported');
    else if (adapter.features.has('shader-f16')) show('ready', 'WebGPU + FP16 Ready');
    else show('warn', 'WebGPU without FP16');
  } catch {
    show('unsupported', 'WebGPU not supported');
  }
}

function showDeviceBanner(): void {
  const storageKey = 'unlimited-svg-banner-dismissed';
  const memory = nav.deviceMemory;
  const lowMemory = memory !== undefined && memory < 16;
  const isTouch = matchMedia('(pointer: coarse)').matches;
  if (!lowMemory && !isTouch && !matchMedia(NARROW_LAYOUT).matches) return;
  try {
    if (localStorage.getItem(storageKey)) return;
  } catch {
    // Storage can be blocked in third-party iframes; show the banner every time.
  }
  if (lowMemory) {
    byId('deviceBannerReason').textContent =
      memory === 8
        ? 'Your browser reports 8 GB of RAM (older versions never report more than 8).'
        : `Your browser reports ${memory} GB of RAM.`;
  }
  deviceBanner.hidden = false;
  byId('dismissBanner').addEventListener('click', () => {
    deviceBanner.hidden = true;
    try {
      localStorage.setItem(storageKey, '1');
    } catch {
      // Dismissed for this visit only.
    }
  });
}

/** Reads the 8-byte magic, so that an HTML fallback page doesn't count as a model. */
async function isLiteRtLmFile(url: string): Promise<boolean> {
  try {
    const response = await fetch(url, { headers: { Range: 'bytes=0-7' } });
    const reader = response.body?.getReader();
    const chunk = await reader?.read();
    void reader?.cancel();
    return response.ok && new TextDecoder().decode(chunk?.value?.subarray(0, 8)) === 'LITERTLM';
  } catch {
    return false;
  }
}

/** On localhost, prefers a locally built model over downloading 2.7 GB. */
async function preferLocalModel(): Promise<void> {
  if (!['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)) return;
  const url = new URL(LOCAL_MODEL_FILE, document.baseURI).href;
  modelUrlInput.value = url;
  selectPreset(CUSTOM_PRESET_ID);
  if (await isLiteRtLmFile(url)) return;
  const untouched = selectedPresetId === CUSTOM_PRESET_ID && modelUrlInput.value === url;
  if (untouched && appState === 'idle' && !modelFileInput.files?.length) {
    modelUrlInput.value = '';
    selectPreset(MODEL_PRESETS[0].id);
  }
}

buildPresetPicker();
buildExampleGallery();
selectPreset(selectedPresetId);
renderTemperature();
showDeviceBanner();
void showGpuCapability();
void refreshCacheState();
void preferLocalModel();
void selectImage(
  loadExample(EXAMPLE_IMAGES[0].file),
  EXAMPLE_IMAGES[0].file,
  EXAMPLE_IMAGES[0].file,
).finally(prefetchExamples);
