#!/usr/bin/env node
/**
 * Milestone 6 Phase C: Live End-to-End Full Multimodal Chrome WebGPU Test
 * Runs temporary all-inline standalone Unlimited-SVG `.litertlm` artifacts
 * (`int4_b128` 2.657 GB and `int4_b32` 2.884 GB) on unmodified
 * `@litert-lm/core@0.22.0-nightly.20261220` in real Google Chrome WebGPU (Apple M4 Pro).
 *
 * Tests:
 *   1. Engine creation with decoder GPU + vision GPU (`maxNumTokens: 8192`)
 *   2. Real 2048x2048 image-to-SVG streaming generation on `play_icon.png`
 *   3. Measures init time, wall TTFT, decode tok/s, multi-process Chrome `phys_footprint`,
 *      and saves generated SVG for XML validity & visual similarity scoring.
 */

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';

const repoRoot = process.cwd();
const webDir = path.join(repoRoot, 'artifacts', 'bench_litert_web');
const outJson = path.join(repoRoot, 'artifacts', 'milestone6_browser_full_allinline_probe.json');

const pwMod = await import(path.join(webDir, 'node_modules', 'playwright-core', 'index.mjs'));
const { chromium } = pwMod;

const modelSpecs = JSON.parse(process.argv[2] || '[]');
const imagePath = process.argv[3];
if (!modelSpecs.length || !imagePath) {
  console.error('Usage: node scripts/probe_browser_full_multimodal.mjs <specs_json> <prepared_2048_png>');
  process.exit(2);
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.litertlm': 'application/octet-stream',
};

function serveFile(filePath, req, res) {
  if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    res.writeHead(404);
    res.end('Not found: ' + filePath);
    return;
  }
  const stat = fs.statSync(filePath);
  const ext = path.extname(filePath);
  const headers = {
    'Content-Type': MIME[ext] || 'application/octet-stream',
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

const fileMap = new Map();
for (const s of modelSpecs) {
  fileMap.set('/models/' + path.basename(s.path), s.path);
}
fileMap.set('/image.png', imagePath);

const HARNESS_HTML = `<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>LiteRT-LM Full Multimodal WebGPU Probe</title>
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
import * as litertlm from '@litert-lm/core';

window.__runFullMultimodal = async function(spec) {
  const t0 = performance.now();
  try {
    await litertlm.loadLiteRtLm('/nm/@litert-lm/core/wasm/');
    const engine = await litertlm.Engine.create({
      model: spec.modelUrl,
      backend: litertlm.Backend.GPU,
      visionBackend: litertlm.Backend.GPU,
      maxNumTokens: spec.maxNumTokens || 8192,
      maxNumImages: 1,
      modelCache: false,
    });
    const initMs = performance.now() - t0;

    const imgResp = await fetch('/image.png');
    const imgBlob = await imgResp.blob();

    const conversation = await engine.createConversation({
      maxOutputTokens: spec.maxOutputTokens || 512,
    });

    const tSend = performance.now();
    let tFirst = null;
    let text = '';
    let chunks = 0;
    let finishReason = null;

    const stream = conversation.sendMessageStream({
      role: 'user',
      content: [
        { type: 'image', data: imgBlob },
        { type: 'text', text: spec.promptText },
      ],
    });
    for await (const msg of stream) {
      if (msg.finish_reason) {
        finishReason = msg.finish_reason;
      }
      if (Array.isArray(msg.content)) {
        for (const part of msg.content) {
          if (part.type === 'text' && part.text) {
            if (tFirst === null) tFirst = performance.now();
            text += part.text;
            chunks++;
          }
        }
      } else if (typeof msg.content === 'string' && msg.content) {
        if (tFirst === null) tFirst = performance.now();
        text += msg.content;
        chunks++;
      }
    }
    const tEnd = performance.now();

    await conversation.close();
    await engine.close();

    const wallTtftS = tFirst !== null ? (tFirst - tSend) / 1000 : -1;
    const genS = tFirst !== null ? Math.max((tEnd - tFirst) / 1000, 1e-6) : -1;
    const wallTotalS = (tEnd - tSend) / 1000;
    return {
      status: 'PASS',
      init_s: Number((initMs / 1000).toFixed(3)),
      wall_ttft_s: Number(wallTtftS.toFixed(3)),
      gen_s: Number(genS.toFixed(3)),
      wall_total_s: Number(wallTotalS.toFixed(3)),
      chunks,
      approx_chunk_tok_s: chunks > 1 && genS > 0 ? Number(((chunks - 1) / genS).toFixed(2)) : null,
      finish_reason: finishReason,
      text,
    };
  } catch (e) {
    return {
      status: 'FAIL',
      elapsed_s: Number(((performance.now() - t0) / 1000).toFixed(3)),
      error: String(e?.stack || e?.message || e),
    };
  }
};
</script>
</body>
</html>`;

function sampleChromeTreeMemory(nodePid) {
  try {
    const py = [
      'import ctypes, json, subprocess, sys',
      'root = int(sys.argv[1])',
      'out = subprocess.check_output(["ps", "-eo", "pid=,ppid=,rss=,comm="], text=True)',
      'children = {}; rss = {}; comm = {}',
      'for line in out.splitlines():',
      '  parts = line.split(None, 3)',
      '  if len(parts) == 4:',
      '    p, pp, r, c = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]',
      '    children.setdefault(pp, []).append(p); rss[p] = r; comm[p] = c',
      'pids, q = [], list(children.get(root, []))',
      'while q:',
      '  cur = q.pop(); pids.append(cur); q.extend(children.get(cur, []))',
      'chrome_pids = [p for p in pids if "chrome" in comm.get(p, "").lower()]',
      'libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")',
      'phys_total = 0; rss_total = 0',
      'for p in chrome_pids:',
      '  rss_total += rss.get(p, 0) * 1024',
      '  buf = (ctypes.c_uint64 * 64)()',
      '  if libc.proc_pid_rusage(p, 4, ctypes.byref(buf)) == 0: phys_total += int(buf[9])',
      'print(json.dumps({"chrome_pids": len(chrome_pids), "chrome_rss_gb": round(rss_total / (1024**3), 3), "chrome_phys_footprint_gb": round(phys_total / (1024**3), 3)}))',
    ].join('\n');
    const txt = execFileSync('/usr/bin/python3', ['-c', py, String(nodePid)], { encoding: 'utf-8' }).trim();
    return JSON.parse(txt);
  } catch (e) {
    return { error: String(e) };
  }
}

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
  if (fileMap.has(urlPath)) {
    serveFile(fileMap.get(urlPath), req, res);
    return;
  }
  res.writeHead(404);
  res.end('Not found');
});

await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const port = server.address().port;
const baseUrl = `http://127.0.0.1:${port}`;
console.log(`Serving full all-inline multimodal probe on ${baseUrl}/`);

const results = {};

for (const s of modelSpecs) {
  // Fresh browser per model for clean memory & GPU accounting
  const browser = await chromium.launch({
    executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    headless: true,
    args: ['--headless=new', '--use-gl=angle', '--use-angle=metal', '--enable-unsafe-webgpu'],
  });
  const page = await browser.newPage();
  const logs = [];
  page.on('console', (m) => logs.push(`[${m.type()}] ${m.text()}`));
  page.on('pageerror', (e) => logs.push(`[pageerror] ${e}`));
  await page.goto(`${baseUrl}/`, { waitUntil: 'networkidle' });

  // Sample peak Chrome memory during inference via background timer
  let peakMem = { chrome_pids: 0, chrome_rss_gb: 0, chrome_phys_footprint_gb: 0 };
  const poller = setInterval(() => {
    const m = sampleChromeTreeMemory(process.pid);
    if ((m.chrome_phys_footprint_gb || 0) > (peakMem.chrome_phys_footprint_gb || 0)) {
      peakMem = m;
    }
  }, 500);

  let res;
  try {
    res = await page.evaluate((arg) => window.__runFullMultimodal(arg), {
      modelUrl: `${baseUrl}/models/${path.basename(s.path)}`,
      maxNumTokens: s.maxNumTokens || 8192,
      maxOutputTokens: s.maxOutputTokens || 512,
      promptText: s.promptText || '<image_soft_token> SVG:',
    });
  } catch (e) {
    res = { status: 'CRASH', error: String(e) };
  } finally {
    clearInterval(poller);
  }
  const finalMem = sampleChromeTreeMemory(process.pid);
  res.model_bytes = fs.statSync(s.path).size;
  res.peak_chrome_memory = peakMem;
  res.end_chrome_memory = finalMem;
  res.console_tail = logs.slice(-40);
  results[s.name] = res;

  console.log(
    `[${res.status.padEnd(4)} | ${s.name}] init=${res.init_s ?? res.elapsed_s}s ` +
    `ttft=${res.wall_ttft_s ?? '-'}s chunks=${res.chunks ?? '-'} ` +
    `approx_tok_s=${res.approx_chunk_tok_s ?? '-'} peak_phys=${peakMem.chrome_phys_footprint_gb}GB ` +
    `${res.status === 'PASS' ? 'preview=' + JSON.stringify((res.text || '').slice(0, 90)) : 'err=' + String(res.error || '').split('\n')[0].slice(0, 120)}`
  );

  await page.close();
  await browser.close();
}

fs.writeFileSync(outJson, JSON.stringify(results, null, 2) + '\n');
console.log(`Saved full all-inline WebGPU report to ${outJson}`);
server.close();
