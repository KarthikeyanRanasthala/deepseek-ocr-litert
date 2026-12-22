#!/usr/bin/env node
/**
 * Milestone 6 Phase C: Comprehensive Browser WebGPU feasibility probe suite
 * running inside real Google Chrome WebGPU (Apple M4 Pro) against:
 *   - `@litert-lm/core@0.22.0-nightly.20261220`
 *   - `@litertjs/core@2.6.0`
 *
 * Isolates every blocker cleanly:
 *   A. Standalone `.tflite` operator probes via `@litertjs/core` WebGPU:
 *      1. Tiny `CUSTOM "moe"` FP32, INT8-ch, INT4-b32, INT4-b128 (inline)
 *      2. Tiny `CUSTOM "moe"` INT8-ch, INT4-b32, INT4-b128 (externalized via `loadModelAndWeights`)
 *      3. Real `tf_lite_vision_adapter` (0.17 MB, GPU-native)
 *      4. Real `tf_lite_embedder` (1.55 MB + 165.48 MB external weights via `loadModelAndWeights`)
 *      5. Real `841.25 MB` FP16 `2048x2048` DeepEncoder (`vis_fp16_ch4_t64_sdpa1_dfs1.tflite`, inline)
 *   B. Minimal 2-layer sparse MoE `.litertlm` (< 3 MB) via `@litert-lm/core` WebGPU:
 *      6. `tiny_sparse_int8_ch_inlinemoe.litertlm` (`externalize_moe_weights=False`)
 *      7. `tiny_sparse_int8_ch_extmoe.litertlm` (`externalize_moe_weights=True`)
 *      8. `tiny_sparse_int4_b32_inlinemoe.litertlm` (`externalize_moe_weights=False`)
 *      9. `tiny_sparse_int4_b32_extmoe.litertlm` (`externalize_moe_weights=True`)
 *   C. Full standalone Unlimited-SVG `.litertlm` (`2.657 GB`, `int4_b128`) via `@litert-lm/core` WebGPU:
 *     10. Text-only (`visionBackend: undefined`) — tests 1.30 GB inline `tf_lite_prefill_decode` alone
 *     11. Multimodal (`visionBackend: GPU`) — tests 1.30 GB decoder + 841 MB vision together
 */

import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';

const repoRoot = process.cwd();
const webDir = path.join(repoRoot, 'artifacts', 'bench_litert_web');
const probesDir = path.join(repoRoot, 'artifacts', 'browser_probes');
const visCacheDir = path.join(repoRoot, 'artifacts', 'm4_vision_cache');
const artifactsDir = path.join(repoRoot, 'artifacts');
const outJson = path.join(repoRoot, 'artifacts', 'milestone6_browser_webgpu_probes.json');

const pwMod = await import(path.join(webDir, 'node_modules', 'playwright-core', 'index.mjs'));
const { chromium } = pwMod;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.tflite': 'application/octet-stream',
  '.litertlm': 'application/octet-stream',
  '.bin': 'application/octet-stream',
};

function serveFile(filePath, req, res) {
  if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    res.writeHead(404);
    res.end('Not found: ' + filePath);
    return;
  }
  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath);
  const ct = MIME[ext] || 'application/octet-stream';
  const headers = {
    'Content-Type': ct,
    'Access-Control-Allow-Origin': '*',
    'Accept-Ranges': 'bytes',
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
    'Cross-Origin-Resource-Policy': 'cross-origin',
  };
  if (req.method === 'HEAD') {
    headers['Content-Length'] = stat.size;
    res.writeHead(200, headers);
    res.end();
    return;
  }
  const range = req.headers.range;
  if (range) {
    const m = /bytes=(\d+)-(\d*)/.exec(range);
    const start = parseInt(m[1], 10);
    const end = m[2] ? Math.min(parseInt(m[2], 10), stat.size - 1) : stat.size - 1;
    headers['Content-Range'] = `bytes ${start}-${end}/${stat.size}`;
    headers['Content-Length'] = end - start + 1;
    res.writeHead(206, headers);
    fs.createReadStream(filePath, { start, end }).pipe(res);
  } else {
    headers['Content-Length'] = stat.size;
    res.writeHead(200, headers);
    fs.createReadStream(filePath).pipe(res);
  }
}

const HARNESS_HTML = `<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>LiteRT Browser WebGPU Probes</title>
  <script type="importmap">
  {
    "imports": {
      "@litertjs/core": "/nm/@litertjs/core/dist/index.js",
      "@litertjs/wasm-utils": "/nm/@litertjs/wasm-utils/dist/index.js",
      "@litertjs/utils": "/nm/@litertjs/utils/dist/index.js",
      "@litert-lm/core": "/nm/@litert-lm/core/dist/index.js"
    }
  }
  </script>
</head>
<body>
<script type="module">
import * as litertjs from '@litertjs/core';
import * as litertlm from '@litert-lm/core';

window.__getGpuInfo = async function() {
  const adapter = await navigator.gpu.requestAdapter();
  const limits = {};
  if (adapter?.limits) {
    for (const k of ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup']) {
      limits[k] = adapter.limits[k];
    }
  }
  return {
    vendor: adapter?.info?.vendor || '',
    architecture: adapter?.info?.architecture || '',
    f16: adapter?.features?.has('shader-f16') || false,
    limits,
  };
};

window.__probeLiteRtJs = async function(spec) {
  const t0 = performance.now();
  try {
    const wasmPath = spec.weightsUrl
      ? '/nm/@litertjs/core/wasm/litert_wasm_jspi_internal.js'
      : '/nm/@litertjs/core/wasm/';
    await litertjs.loadLiteRt(wasmPath);
    let model;
    const opts = { accelerator: spec.accelerator || 'webgpu' };
    if (spec.precision) opts.gpuOptions = { precision: spec.precision };
    if (spec.weightsUrl) {
      const mResp = await fetch(spec.modelUrl);
      const mBytes = new Uint8Array(await mResp.arrayBuffer());
      const wResp = await fetch(spec.weightsUrl);
      model = await litertjs.loadModelAndWeights(mBytes, wResp.body, opts);
    } else {
      model = await litertjs.loadAndCompile(spec.modelUrl, opts);
    }
    const compileMs = performance.now() - t0;

    let runMs = null;
    let outStats = null;
    if (spec.runInputShape) {
      const t1 = performance.now();
      const total = spec.runInputShape.reduce((a, b) => a * b, 1);
      const dtype = spec.runInputDtype || 'float32';
      let arr;
      if (dtype === 'int32') {
        arr = new Int32Array(total);
        for (let i = 0; i < total; i++) arr[i] = i % 32;
      } else {
        arr = new Float32Array(total);
        for (let i = 0; i < total; i++) arr[i] = ((i % 17) - 8) * 0.05;
      }
      const inp = new litertjs.Tensor(arr, spec.runInputShape);
      const gpuInp = (opts.accelerator === 'webgpu') ? await inp.moveTo('webgpu') : inp;
      const outs = await model.run([gpuInp]);
      const outList = Array.isArray(outs) ? outs : Object.values(outs);
      const outCpu = await outList[0].moveTo('wasm');
      const data = outCpu.data();
      let maxAbs = 0;
      let nans = 0;
      for (let i = 0; i < Math.min(data.length, 65536); i++) {
        const v = data[i];
        if (Number.isNaN(v)) nans++;
        else if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
      }
      runMs = performance.now() - t1;
      outStats = { len: data.length, maxAbs: Number(maxAbs.toFixed(6)), nans };
      outCpu.delete();
      outList.forEach(o => o.delete());
      if (gpuInp !== inp) gpuInp.delete();
      inp.delete();
    }
    model.delete();
    return { status: 'PASS', compile_ms: Math.round(compileMs), run_ms: runMs !== null ? Math.round(runMs) : null, out_stats: outStats };
  } catch (e) {
    return { status: 'FAIL', elapsed_ms: Math.round(performance.now() - t0), error: String(e?.stack || e?.message || e) };
  }
};

window.__probeLiteRtLm = async function(spec) {
  const t0 = performance.now();
  try {
    await litertlm.loadLiteRtLm('/nm/@litert-lm/core/wasm/');
    const cfg = {
      model: spec.modelUrl,
      backend: spec.backend || litertlm.Backend.GPU,
      maxNumTokens: spec.maxNumTokens || 256,
      modelCache: false,
    };
    if (spec.visionBackend) {
      cfg.visionBackend = spec.visionBackend === 'GPU' ? litertlm.Backend.GPU : litertlm.Backend.CPU;
      cfg.maxNumImages = 1;
    }
    const engine = await litertlm.Engine.create(cfg);
    const initMs = performance.now() - t0;

    let genOut = null;
    let genMs = null;
    if (spec.testPrompt) {
      const t1 = performance.now();
      const chat = await engine.createConversation({ maxOutputTokens: 8 });
      let txt = '';
      let chunks = 0;
      for await (const ch of chat.sendMessageStream(spec.testPrompt)) {
        if (ch.content?.[0]?.text) txt += ch.content[0].text;
        chunks++;
      }
      genMs = performance.now() - t1;
      genOut = { chunks, preview: txt.slice(0, 80) };
      await chat.close();
    }
    await engine.close();
    return { status: 'PASS', init_ms: Math.round(initMs), gen_ms: genMs !== null ? Math.round(genMs) : null, gen_out: genOut };
  } catch (e) {
    return { status: 'FAIL', elapsed_ms: Math.round(performance.now() - t0), error: String(e?.stack || e?.message || e) };
  }
};
</script>
</body>
</html>`;

const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent(req.url.split('?')[0]);
  if (urlPath === '/' || urlPath === '/index.html') {
    res.writeHead(200, {
      'Content-Type': 'text/html; charset=utf-8',
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    });
    res.end(HARNESS_HTML);
    return;
  }
  if (urlPath.startsWith('/nm/')) {
    serveFile(path.join(webDir, 'node_modules', urlPath.slice('/nm/'.length)), req, res);
    return;
  }
  if (urlPath.startsWith('/probes/')) {
    serveFile(path.join(probesDir, urlPath.slice('/probes/'.length)), req, res);
    return;
  }
  if (urlPath.startsWith('/viscache/')) {
    serveFile(path.join(visCacheDir, urlPath.slice('/viscache/'.length)), req, res);
    return;
  }
  if (urlPath.startsWith('/artifacts/')) {
    serveFile(path.join(artifactsDir, urlPath.slice('/artifacts/'.length)), req, res);
    return;
  }
  res.writeHead(404);
  res.end('Not found');
});

await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const port = server.address().port;
const baseUrl = `http://127.0.0.1:${port}`;
console.log(`Serving Phase C Browser WebGPU probes on ${baseUrl}/`);

const browser = await chromium.launch({
  executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
  args: ['--headless=new', '--use-gl=angle', '--use-angle=metal', '--enable-unsafe-webgpu'],
});

async function runIsolatedProbe(name, kind, spec) {
  const page = await browser.newPage();
  const logs = [];
  page.on('console', (m) => logs.push(`[${m.type()}] ${m.text()}`));
  page.on('pageerror', (e) => logs.push(`[pageerror] ${e}`));
  await page.goto(`${baseUrl}/`, { waitUntil: 'networkidle' });
  let res;
  try {
    if (kind === 'litertjs') {
      res = await page.evaluate((s) => window.__probeLiteRtJs(s), spec);
    } else {
      res = await page.evaluate((s) => window.__probeLiteRtLm(s), spec);
    }
  } catch (e) {
    res = { status: 'CRASH', error: String(e) };
  }
  res.name = name;
  res.kind = kind;
  res.spec = spec;
  res.console_tail = logs.slice(-25);
  await page.close();
  const shortErr = res.error ? res.error.split('\n')[0].slice(0, 140) : '';
  console.log(`  [${res.status.padEnd(5)} | ${name.padEnd(36)}] ${res.status === 'PASS' ? JSON.stringify(res.out_stats || res.gen_out || { compile_ms: res.compile_ms, init_ms: res.init_ms }) : shortErr}`);
  return res;
}

const gpuPage = await browser.newPage();
await gpuPage.goto(`${baseUrl}/`, { waitUntil: 'networkidle' });
const gpuInfo = await gpuPage.evaluate(() => window.__getGpuInfo());
await gpuPage.close();
console.log('Chrome WebGPU:', JSON.stringify(gpuInfo));

const probes = [
  // A. Standalone @litertjs/core WebGPU probes
  ['js_moe_fp32_inline', 'litertjs', { modelUrl: `${baseUrl}/probes/tiny_moe_fp32.tflite`, precision: 'fp32', runInputShape: [1, 4, 128] }],
  ['js_moe_int8_ch_inline', 'litertjs', { modelUrl: `${baseUrl}/probes/tiny_moe_int8_ch_inline.tflite`, precision: 'fp32', runInputShape: [1, 4, 128] }],
  ['js_moe_int4_b32_inline', 'litertjs', { modelUrl: `${baseUrl}/probes/tiny_moe_int4_b32_inline.tflite`, precision: 'fp32', runInputShape: [1, 4, 128] }],
  ['js_moe_int4_b128_inline', 'litertjs', { modelUrl: `${baseUrl}/probes/tiny_moe_int4_b128_inline.tflite`, precision: 'fp32', runInputShape: [1, 4, 128] }],
  ['js_moe_int8_ch_externalized', 'litertjs', { modelUrl: `${baseUrl}/probes/tiny_moe_int8_ch_ext/model.tflite`, weightsUrl: `${baseUrl}/probes/tiny_moe_int8_ch_ext/tflite_weights`, precision: 'fp32', runInputShape: [1, 4, 128] }],
  ['js_moe_int4_b32_externalized', 'litertjs', { modelUrl: `${baseUrl}/probes/tiny_moe_int4_b32_ext/model.tflite`, weightsUrl: `${baseUrl}/probes/tiny_moe_int4_b32_ext/tflite_weights`, precision: 'fp32', runInputShape: [1, 4, 128] }],
  ['js_real_vision_adapter_0.17mb', 'litertjs', { modelUrl: `${baseUrl}/viscache/vision_adapter.tflite`, precision: 'fp32', runInputShape: [1, 1024, 1280] }],
  ['js_real_embedder_165mb_ext', 'litertjs', { modelUrl: `${baseUrl}/viscache/embedder/ext/model.tflite`, weightsUrl: `${baseUrl}/viscache/embedder/ext/tflite_weights`, precision: 'fp32', runInputShape: [1, 1], runInputDtype: 'int32' }],
  ['js_real_vision_encoder_841mb_fp16', 'litertjs', { modelUrl: `${baseUrl}/viscache/vis_fp16_ch4_t64_sdpa1_dfs1.tflite`, precision: 'fp16', runInputShape: [1, 2048, 2048, 3] }],

  // B. Minimal 2-layer sparse MoE .litertlm via @litert-lm/core nightly WebGPU
  ['lm_tiny_int8_allinline_gpu', 'litertlm', { modelUrl: `${baseUrl}/probes/tiny_sparse_int8_ch_allinline.litertlm`, maxNumTokens: 256, testPrompt: 'hi' }],
  ['lm_tiny_int4_b32_allinline_gpu', 'litertlm', { modelUrl: `${baseUrl}/probes/tiny_sparse_int4_b32_allinline.litertlm`, maxNumTokens: 256, testPrompt: 'hi' }],
  ['lm_tiny_int8_inlinemoe_gpu', 'litertlm', { modelUrl: `${baseUrl}/probes/tiny_sparse_int8_ch_inlinemoe.litertlm`, maxNumTokens: 256, testPrompt: 'hi' }],
  ['lm_tiny_int8_extmoe_gpu', 'litertlm', { modelUrl: `${baseUrl}/probes/tiny_sparse_int8_ch_extmoe.litertlm`, maxNumTokens: 256, testPrompt: 'hi' }],
  ['lm_tiny_int4_b32_inlinemoe_gpu', 'litertlm', { modelUrl: `${baseUrl}/probes/tiny_sparse_int4_b32_inlinemoe.litertlm`, maxNumTokens: 256, testPrompt: 'hi' }],
  ['lm_tiny_int4_b32_extmoe_gpu', 'litertlm', { modelUrl: `${baseUrl}/probes/tiny_sparse_int4_b32_extmoe.litertlm`, maxNumTokens: 256, testPrompt: 'hi' }],

  // C. Full standalone Unlimited-SVG (2.657 GB int4_b128) via @litert-lm/core nightly WebGPU
  ['lm_full_2.66gb_int4b128_textonly', 'litertlm', { modelUrl: `${baseUrl}/artifacts/unlimited-svg-m4-8k-int4_b128.litertlm`, maxNumTokens: 8192 }],
  ['lm_full_2.66gb_int4b128_multimodal', 'litertlm', { modelUrl: `${baseUrl}/artifacts/unlimited-svg-m4-8k-int4_b128.litertlm`, maxNumTokens: 8192, visionBackend: 'GPU' }],
];

const results = [];
for (const [name, kind, spec] of probes) {
  results.push(await runIsolatedProbe(name, kind, spec));
}

const report = {
  packages: {
    '@litert-lm/core': '0.22.0-nightly.20261220',
    '@litertjs/core': '2.6.0',
  },
  gpuInfo,
  results,
};
fs.writeFileSync(outJson, JSON.stringify(report, null, 2) + '\n');
console.log(`\nSaved Phase C browser WebGPU report to ${outJson}`);

await browser.close();
server.close();
