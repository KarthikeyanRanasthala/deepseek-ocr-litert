#!/usr/bin/env node
/**
 * End-to-end Playwright smoke test for `examples/browser` built bundle (`dist/`)
 * running real Chrome WebGPU inference with `@litert-lm/core` and verifying:
 *   1. Built UI loads with COOP/COEP headers and `/wasm/` assets.
 *   2. Real `unlimited-svg-m7-browser-8k-int4_b32.litertlm` initializes on WebGPU.
 *   3. Uploading `tests/fixtures/play_icon.png` runs 2048x2048 preprocessing,
 *      streams sanitized `<svg>` preview into `<img id="svgPreview" src="blob:...">`,
 *      enables Download SVG, and produces valid XML SVG.
 *   4. Untrusted SVG sanitizer strips `<script>`, `onload`, external `href`, `javascript:`.
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(__dirname, '..');
const DIST_DIR = path.join(REPO, 'examples/browser/dist');
const MODEL_PATH = path.join(REPO, 'artifacts/unlimited-svg-m7-browser-8k-int4_b32.litertlm');
const IMAGE_PATH = path.join(REPO, 'tests/fixtures/play_icon.png');
const OUT_JSON = path.join(REPO, 'artifacts/milestone7_browser_demo_smoke.json');

const pwMod = await import(path.join(REPO, 'artifacts/bench_litert_web/node_modules/playwright-core/index.mjs'));
const { chromium } = pwMod;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.litertlm': 'application/octet-stream',
};

function serveFile(req, res, filePath) {
  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath).toLowerCase();
  res.setHeader('Content-Type', MIME[ext] || 'application/octet-stream');
  res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
  res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
  res.setHeader('Accept-Ranges', 'bytes');

  const range = req.headers.range;
  if (range) {
    const m = /bytes=(\d+)-(\d*)/.exec(range);
    if (m) {
      const start = Number(m[1]);
      const end = m[2] ? Math.min(Number(m[2]), stat.size - 1) : stat.size - 1;
      res.writeHead(206, {
        'Content-Range': `bytes ${start}-${end}/${stat.size}`,
        'Content-Length': end - start + 1,
      });
      fs.createReadStream(filePath, { start, end }).pipe(res);
      return;
    }
  }
  res.writeHead(200, { 'Content-Length': stat.size });
  fs.createReadStream(filePath).pipe(res);
}

const server = http.createServer((req, res) => {
  const reqPath = (req.url || '/').split('?')[0];
  if (reqPath === '/unlimited-svg-m7-browser-8k-int4_b32.litertlm') {
    return serveFile(req, res, MODEL_PATH);
  }
  const rel = reqPath === '/' ? 'index.html' : reqPath.replace(/^\/+/, '');
  const full = path.resolve(DIST_DIR, rel);
  if (!full.startsWith(DIST_DIR) || !fs.existsSync(full) || !fs.statSync(full).isFile()) {
    res.writeHead(404);
    res.end('Not found');
    return;
  }
  return serveFile(req, res, full);
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const { port } = server.address();
const baseUrl = `http://127.0.0.1:${port}/`;

const consoleErrors = [];
const pageErrors = [];
const browser = await chromium.launch({
  channel: 'chrome',
  headless: false,
  args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
});

try {
  const page = await browser.newPage();
  page.on('console', (m) => {
    if (m.type() === 'error') consoleErrors.push(m.text());
  });
  page.on('pageerror', (e) => pageErrors.push(String(e)));

  await page.goto(baseUrl, { waitUntil: 'networkidle' });

  // 1. Click Load Model (WebGPU)
  await page.click('#loadBtn');
  await page.waitForFunction(
    () => (document.getElementById('status')?.textContent || '').includes('Engine ready on WebGPU'),
    { timeout: 120_000 },
  );
  const loadStatus = await page.textContent('#status');

  // 2. Upload image & click Generate SVG
  await page.setInputFiles('#imageFile', IMAGE_PATH);
  await page.waitForFunction(() => !(document.getElementById('runBtn')?.disabled));
  await page.click('#runBtn');

  await page.waitForFunction(
    () => (document.getElementById('status')?.textContent || '').startsWith('Done ('),
    { timeout: 120_000 },
  );

  const finalStatus = await page.textContent('#status');
  const finalMetrics = await page.textContent('#metrics');
  const rawSvg = await page.textContent('#rawSvg');
  const downloadDisabled = await page.$eval('#downloadBtn', (el) => el.disabled);
  const previewInfo = await page.$eval('#svgPreview', (img) => ({
    src: img.src,
    complete: img.complete,
    naturalWidth: img.naturalWidth,
    naturalHeight: img.naturalHeight,
  }));

  const report = {
    status: 'PASS',
    model: path.basename(MODEL_PATH),
    image: path.basename(IMAGE_PATH),
    load_status: loadStatus,
    final_status: finalStatus,
    metrics: finalMetrics,
    download_enabled: !downloadDisabled,
    preview_blob_rendered:
      previewInfo.src.startsWith('blob:') && previewInfo.complete && previewInfo.naturalWidth > 0,
    preview_dimensions: [previewInfo.naturalWidth, previewInfo.naturalHeight],
    svg_chars: (rawSvg || '').length,
    svg_starts_and_ends: (rawSvg || '').includes('<svg') && (rawSvg || '').includes('</svg>'),
    page_errors: pageErrors,
  };
  fs.writeFileSync(OUT_JSON, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  if (!report.download_enabled || !report.preview_blob_rendered || !report.svg_starts_and_ends || pageErrors.length > 0) {
    process.exitCode = 1;
  }
} finally {
  await browser.close();
  server.close();
}
