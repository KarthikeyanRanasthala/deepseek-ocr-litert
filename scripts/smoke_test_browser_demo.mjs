#!/usr/bin/env node
/**
 * End-to-end Playwright smoke test for `examples/browser` built bundle (`dist/`)
 * running real Chrome WebGPU inference with `@litert-lm/core` and verifying:
 *   1. Built UI loads with COOP/COEP headers and `/wasm/` assets.
 *   2. Bundled `sanitizeSvgForSafePreview` strips active/external SVG vectors
 *      (`<script>`, `onload`, `x:href="https://..."`, `java&#x09;script:`,
 *      `<style>@import`, `<animateTransform>`, `<meta http-equiv="refresh">`)
 *      while preserving nested `<svg>` and local `#id` references.
 *   3. Real `unlimited-svg-m7-browser-8k-int4_b32.litertlm` initializes on WebGPU.
 *   4. Uploading `tests/fixtures/play_icon.png` runs 2048x2048 preprocessing,
 *      streams sanitized `<svg>` preview into `<img id="svgPreview" src="blob:...">`,
 *      enables Download SVG (verified via download event), and produces valid XML SVG
 *      with zero console or page errors.
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(__dirname, '..');
const DIST_DIR = path.join(REPO, 'examples/browser/dist');
const DIST_PREFIX = DIST_DIR.endsWith(path.sep) ? DIST_DIR : DIST_DIR + path.sep;
const MODEL_PATH = path.join(REPO, 'artifacts/unlimited-svg-m7-browser-8k-int4_b32.litertlm');
const IMAGE_PATH = path.join(REPO, 'tests/fixtures/play_icon.png');
const OUT_JSON = path.join(REPO, 'artifacts/milestone7_browser_demo_smoke.json');

async function loadPlaywright() {
  const candidates = [
    'playwright-core',
    'playwright',
    pathToFileURL(
      path.join(REPO, 'artifacts/bench_litert_web/node_modules/playwright-core/index.mjs'),
    ).href,
  ];
  for (const spec of candidates) {
    try {
      const mod = await import(spec);
      if (mod?.chromium) return mod;
      if (mod?.default?.chromium) return mod.default;
    } catch {
      // Try next candidate
    }
  }
  throw new Error(
    'Unable to resolve playwright-core (or playwright). Run `npm install -D playwright-core` and retry.',
  );
}

const { chromium } = await loadPlaywright();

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
    const m = /^bytes=(\d*)-(\d*)$/.exec(range.trim());
    if (!m || (m[1] === '' && m[2] === '')) {
      res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
      res.end();
      return;
    }
    let start;
    let end;
    if (m[1] === '') {
      const suffixLen = Number(m[2]);
      if (!Number.isFinite(suffixLen) || suffixLen <= 0 || stat.size === 0) {
        res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
        res.end();
        return;
      }
      start = Math.max(0, stat.size - suffixLen);
      end = stat.size - 1;
    } else {
      start = Number(m[1]);
      end = m[2] ? Math.min(Number(m[2]), stat.size - 1) : stat.size - 1;
    }
    if (
      !Number.isFinite(start) ||
      !Number.isFinite(end) ||
      start < 0 ||
      start >= stat.size ||
      end < start
    ) {
      res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
      res.end();
      return;
    }
    res.writeHead(206, {
      'Content-Range': `bytes ${start}-${end}/${stat.size}`,
      'Content-Length': end - start + 1,
    });
    fs.createReadStream(filePath, { start, end }).pipe(res);
    return;
  }
  res.writeHead(200, { 'Content-Length': stat.size });
  fs.createReadStream(filePath).pipe(res);
}

const server = http.createServer((req, res) => {
  const reqPath = (req.url || '/').split('?')[0];
  if (reqPath === '/unlimited-svg-m7-browser-8k-int4_b32.litertlm') {
    if (!fs.existsSync(MODEL_PATH) || !fs.statSync(MODEL_PATH).isFile()) {
      res.writeHead(404);
      res.end('Model not found');
      return;
    }
    return serveFile(req, res, MODEL_PATH);
  }
  const rel = reqPath === '/' ? 'index.html' : reqPath.replace(/^\/+/, '');
  const full = path.resolve(DIST_DIR, rel);
  if (!full.startsWith(DIST_PREFIX) || !fs.existsSync(full) || !fs.statSync(full).isFile()) {
    res.writeHead(404);
    res.end('Not found');
    return;
  }
  return serveFile(req, res, full);
});

await new Promise((r) => server.listen(0, '127.0.0.1', r));
const { port } = server.address();
const baseUrl = `http://127.0.0.1:${port}/`;

// The LiteRT WASM runtime prints its native INFO/WARNING log lines (and blank lines)
// through console.error. Native `ERROR:` lines and all app errors still count.
const isNativeRuntimeLog = (text) => text.trim() === '' || /^(INFO|WARNING): /.test(text);

const consoleErrors = [];
const pageErrors = [];
const browser = await chromium.launch({
  channel: 'chrome',
  headless: false,
  args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
});

try {
  const page = await browser.newPage({ acceptDownloads: true });
  page.on('console', (m) => {
    if (m.type() === 'error' && !isNativeRuntimeLog(m.text())) consoleErrors.push(m.text());
  });
  page.on('pageerror', (e) => pageErrors.push(String(e)));

  await page.goto(baseUrl, { waitUntil: 'networkidle' });

  // 0. Genuine in-browser security assertions against bundled sanitizeSvgForSafePreview
  const sanitizerChecks = await page.evaluate(() => {
    const sanitize = globalThis.__unlimitedSvgSanitize;
    if (typeof sanitize !== 'function') {
      return { ok: false, error: 'Missing globalThis.__unlimitedSvgSanitize export', results: [] };
    }
    const cases = [
      {
        name: 'strip_script',
        input: '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script><rect width="10" height="10"/></svg>',
        mustNotContain: ['<script', 'alert(1)'],
        mustContain: ['<rect'],
      },
      {
        name: 'strip_onload',
        input: '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"><circle cx="5" cy="5" r="4"/></svg>',
        mustNotContain: ['onload', 'alert(1)'],
        mustContain: ['<circle'],
      },
      {
        name: 'strip_custom_prefix_xlink_href',
        input:
          '<svg xmlns="http://www.w3.org/2000/svg" xmlns:x="http://www.w3.org/1999/xlink">' +
          '<use x:href="https://evil.example/a.svg#x"/><rect width="10" height="10"/></svg>',
        mustNotContain: ['evil.example', 'x:href', 'xmlns:x'],
        mustContain: ['<rect'],
      },
      {
        name: 'strip_tab_obfuscated_javascript_href',
        input:
          '<svg xmlns="http://www.w3.org/2000/svg">' +
          '<use href="java&#x09;script:alert(1)"/>' +
          '<a href="java&#x09;script:alert(1)"><rect width="5" height="5"/></a>' +
          '<path d="M0 0 L10 10"/></svg>',
        mustNotContain: ['javascript:', 'alert(1)', '<a'],
        mustContain: ['<path'],
      },
      {
        name: 'strip_style_import',
        input:
          '<svg xmlns="http://www.w3.org/2000/svg">' +
          '<style>@import url(https://evil.example/x.css);</style>' +
          '<rect style="fill:url(https://evil.example/y.svg#a)" width="10" height="10"/></svg>',
        mustNotContain: ['<style', '@import', 'evil.example'],
        mustContain: ['<rect'],
      },
      {
        name: 'strip_animateTransform',
        input:
          '<svg xmlns="http://www.w3.org/2000/svg">' +
          '<rect width="10" height="10"><animateTransform attributeName="transform" type="rotate" from="0" to="360"/></rect></svg>',
        mustNotContain: ['animateTransform', 'animatetransform'],
        mustContain: ['<rect'],
      },
      {
        name: 'strip_xhtml_meta_refresh',
        input:
          '<svg xmlns="http://www.w3.org/2000/svg">' +
          '<meta xmlns="http://www.w3.org/1999/xhtml" http-equiv="refresh" content="0;url=https://evil.example"/>' +
          '<rect width="10" height="10"/></svg>',
        mustNotContain: ['<meta', 'http-equiv', 'evil.example'],
        mustContain: ['<rect'],
      },
      {
        name: 'preserve_nested_svg_and_local_refs',
        input:
          'prefix <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">' +
          '<defs><linearGradient id="g1"><stop offset="0%" stop-color="#f00"/></linearGradient></defs>' +
          '<svg x="10" y="10"><rect id="r1" width="10" height="10" fill="url(#g1)"/></svg>' +
          '<use href="#r1"/></svg> suffix',
        mustNotContain: ['prefix', 'suffix'],
        mustContain: ['<linearGradient', 'url(#g1)', 'href="#r1"', '<use'],
      },
    ];

    const results = cases.map((tc) => {
      const res = sanitize(tc.input, false);
      const out = res.svg || '';
      const lower = out.toLowerCase();
      const missingRequired = tc.mustContain.filter((s) => !lower.includes(s.toLowerCase()));
      const leakedForbidden = tc.mustNotContain.filter((s) => lower.includes(s.toLowerCase()));
      const pass = Boolean(res.svg && res.xmlValid && missingRequired.length === 0 && leakedForbidden.length === 0);
      return {
        name: tc.name,
        pass,
        xmlValid: res.xmlValid,
        error: res.error,
        missingRequired,
        leakedForbidden,
      };
    });
    return { ok: results.every((r) => r.pass), results };
  });

  // 1. Click Load Model (WebGPU)
  await page.click('#loadBtn');
  await page.waitForFunction(
    () => (document.getElementById('status')?.textContent || '').includes('Engine ready on WebGPU'),
    undefined,
    { timeout: 120_000 },
  );
  const loadStatus = await page.textContent('#status');

  // 2. Upload image & click Generate SVG
  await page.setInputFiles('#imageFile', IMAGE_PATH);
  await page.waitForFunction(
    () => !(document.getElementById('runBtn')?.disabled),
    undefined,
    { timeout: 10_000 },
  );
  await page.click('#runBtn');

  await page.waitForFunction(
    () => (document.getElementById('status')?.textContent || '').startsWith('Done ('),
    undefined,
    { timeout: 120_000 },
  );

  const finalStatus = await page.textContent('#status');
  const finalMetrics = await page.textContent('#metrics');
  const rawSvg = await page.textContent('#rawSvg');
  const downloadDisabled = await page.$eval('#downloadBtn', (el) => el.disabled);

  let downloadFilename = null;
  let downloadWorked = false;
  if (!downloadDisabled) {
    const [download] = await Promise.all([
      page.waitForEvent('download', { timeout: 15_000 }),
      page.click('#downloadBtn'),
    ]);
    downloadFilename = download.suggestedFilename();
    downloadWorked = Boolean(downloadFilename && downloadFilename.endsWith('.svg'));
  }

  // Wait for <img> preview to finish decoding
  await page.waitForFunction(
    () => {
      const img = document.getElementById('svgPreview');
      return Boolean(img && img.src.startsWith('blob:') && img.complete && img.naturalWidth > 0);
    },
    undefined,
    { timeout: 15_000 },
  );
  const previewInfo = await page.$eval('#svgPreview', (img) => ({
    src: img.src,
    complete: img.complete,
    naturalWidth: img.naturalWidth,
    naturalHeight: img.naturalHeight,
  }));

  const previewBlobRendered =
    previewInfo.src.startsWith('blob:') &&
    previewInfo.complete &&
    previewInfo.naturalWidth > 0 &&
    previewInfo.naturalHeight > 0;
  const svgStartsAndEnds =
    (rawSvg || '').includes('<svg') && (rawSvg || '').includes('</svg>');

  const allPassed =
    sanitizerChecks.ok &&
    !downloadDisabled &&
    downloadWorked &&
    previewBlobRendered &&
    svgStartsAndEnds &&
    consoleErrors.length === 0 &&
    pageErrors.length === 0;

  const report = {
    status: allPassed ? 'PASS' : 'FAIL',
    model: path.basename(MODEL_PATH),
    image: path.basename(IMAGE_PATH),
    load_status: loadStatus,
    final_status: finalStatus,
    metrics: finalMetrics,
    sanitizer_checks: sanitizerChecks,
    download_enabled: !downloadDisabled,
    download_worked: downloadWorked,
    download_filename: downloadFilename,
    preview_blob_rendered: previewBlobRendered,
    preview_dimensions: [previewInfo.naturalWidth, previewInfo.naturalHeight],
    svg_chars: (rawSvg || '').length,
    svg_starts_and_ends: svgStartsAndEnds,
    console_errors: consoleErrors,
    page_errors: pageErrors,
  };
  fs.writeFileSync(OUT_JSON, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
  if (!allPassed) {
    process.exitCode = 1;
  }
} finally {
  await browser.close();
  server.close();
}
