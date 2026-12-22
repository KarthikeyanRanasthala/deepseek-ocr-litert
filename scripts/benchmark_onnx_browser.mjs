#!/usr/bin/env node
/**
 * Head-to-head browser WebGPU ONNX benchmark for `linoyts/Unlimited-SVG-ONNX`
 * running inside real Google Chrome WebGPU (`@huggingface/transformers` v4 + Metal WebGPU)
 * on Apple M4 Pro.
 *
 * Serves local downloaded weights over localhost HTTP so measurements isolate browser WebGPU
 * model loading, shader compilation, TTFT, and decode throughput without internet variance.
 */

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';

const repoRoot = process.cwd();
const onnxDir = path.join(repoRoot, 'artifacts', 'linoyts-unlimited-svg-onnx');
const tfjsDist = path.join(repoRoot, 'artifacts', 'bench_onnx_web', 'node_modules', '@huggingface', 'transformers', 'dist');
const ortDist = path.join(repoRoot, 'artifacts', 'bench_onnx_web', 'node_modules', 'onnxruntime-web', 'dist');
const fixturesDir = path.join(repoRoot, 'tests', 'fixtures');
const svgOutDir = path.join(repoRoot, 'artifacts', 'bench_onnx_svgs');
const outJson = path.join(repoRoot, 'artifacts', 'bench_onnx_webgpu_results.json');
fs.mkdirSync(svgOutDir, { recursive: true });

const pwMod = await import(path.join(repoRoot, 'artifacts', 'bench_onnx_web', 'node_modules', 'playwright-core', 'index.mjs'));
const { chromium } = pwMod;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.onnx': 'application/octet-stream',
  '.onnx_data': 'application/octet-stream',
};

function serveFile(filePath, req, res) {
  if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    res.writeHead(404);
    res.end('Not found');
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
<head><meta charset="utf-8"><title>ONNX WebGPU Bench</title></head>
<body>
<script type="module">
import {
  AutoProcessor,
  AutoModelForImageTextToText,
  RawImage,
  TextStreamer,
  env,
} from '/tfjs/transformers.min.js';

env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = '/models/';
env.useBrowserCache = false;
env.backends.onnx.wasm.wasmPaths = '/ort/';

window.__runBench = async function(fixtureNames, maxNewTokens) {
  const adapter = await navigator.gpu.requestAdapter();
  const gpuInfo = {
    vendor: adapter?.info?.vendor || '',
    architecture: adapter?.info?.architecture || '',
    f16: adapter?.features?.has('shader-f16') || false,
    maxBufferSize: adapter?.limits?.maxBufferSize || 0,
  };

  const t0 = performance.now();
  const modelId = 'unlimited-svg-onnx';
  const processor = await AutoProcessor.from_pretrained(modelId);
  const model = await AutoModelForImageTextToText.from_pretrained(modelId, {
    dtype: {
      vision_encoder: 'fp16',
      embed_tokens: 'q4f16',
      decoder_model_merged: 'q4f16',
    },
    device: 'webgpu',
  });
  const init_s = (performance.now() - t0) / 1000;

  async function compositeAlphaOnWhite(url) {
    const resp = await fetch(url);
    const blob = await resp.blob();
    const bmp = await createImageBitmap(blob);
    const canvas = document.createElement('canvas');
    canvas.width = bmp.width;
    canvas.height = bmp.height;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    return RawImage.fromCanvas(canvas);
  }

  const results = [];
  // Run first fixture twice: cold (shader JIT warmup) + warm, then remaining fixtures warm
  const plan = [
    { file: fixtureNames[0], cache_state: 'cold' },
    ...fixtureNames.map(f => ({ file: f, cache_state: 'warm' })),
  ];

  for (const step of plan) {
    const tRun0 = performance.now();
    const image = await compositeAlphaOnWhite('/fixtures/' + step.file);
    const tPrep = performance.now();
    const inputs = await processor(image, '<image> SVG:');
    const promptLen = inputs.input_ids.dims[inputs.input_ids.dims.length - 1];
    const tProc = performance.now();

    let tFirst = null;
    let tokChunks = 0;
    const streamer = new TextStreamer(processor.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (txt) => {
        if (tFirst === null && txt.length > 0) {
          tFirst = performance.now();
        }
        tokChunks += 1;
      },
    });

    const tGen0 = performance.now();
    const outputs = await model.generate({
      ...inputs,
      max_new_tokens: maxNewTokens,
      do_sample: false,
      streamer,
    });
    const tEnd = performance.now();

    const totalLen = outputs.dims[outputs.dims.length - 1];
    const outTokens = totalLen - promptLen;
    const genIds = outputs.slice(null, [promptLen, null]);
    const decoded = processor.batch_decode(genIds, { skip_special_tokens: true })[0];
    const wallTtftS = tFirst !== null ? (tFirst - tGen0) / 1000 : (tEnd - tGen0) / 1000;
    const decodeS = tFirst !== null ? Math.max((tEnd - tFirst) / 1000, 1e-6) : 1e-6;
    const decodeTokS = outTokens > 1 ? (outTokens - 1) / decodeS : 0;

    results.push({
      image: step.file,
      cache_state: step.cache_state,
      init_s: step.cache_state === 'cold' ? Number(init_s.toFixed(3)) : 0,
      prep_ms: Number((tPrep - tRun0).toFixed(1)),
      proc_ms: Number((tProc - tPrep).toFixed(1)),
      prompt_tokens: promptLen,
      wall_ttft_s: Number(wallTtftS.toFixed(3)),
      out_tokens: outTokens,
      decode_tok_s: Number(decodeTokS.toFixed(2)),
      wall_total_s: Number(((tEnd - tRun0) / 1000).toFixed(3)),
      text: decoded,
    });
    console.log('DONE', step.cache_state, step.file, 'ttft=' + wallTtftS.toFixed(2) + 's', 'tok=' + outTokens, 'dec=' + decodeTokS.toFixed(1) + 't/s');
  }
  return { gpuInfo, init_s: Number(init_s.toFixed(3)), results };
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
  if (urlPath.startsWith('/tfjs/')) {
    serveFile(path.join(tfjsDist, urlPath.slice('/tfjs/'.length)), req, res);
    return;
  }
  if (urlPath.startsWith('/ort/')) {
    serveFile(path.join(ortDist, urlPath.slice('/ort/'.length)), req, res);
    return;
  }
  if (urlPath.startsWith('/models/unlimited-svg-onnx/')) {
    serveFile(path.join(onnxDir, urlPath.slice('/models/unlimited-svg-onnx/'.length)), req, res);
    return;
  }
  if (urlPath.startsWith('/fixtures/')) {
    serveFile(path.join(fixturesDir, urlPath.slice('/fixtures/'.length)), req, res);
    return;
  }
  res.writeHead(404);
  res.end('Not found');
});

await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const port = server.address().port;
console.log(`Serving ONNX WebGPU benchmark on http://127.0.0.1:${port}/`);

const browser = await chromium.launch({
  executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: true,
  args: ['--headless=new', '--use-gl=angle', '--use-angle=metal', '--enable-unsafe-webgpu'],
});

const page = await browser.newPage();
page.on('console', (msg) => console.log('[chrome]', msg.type(), msg.text()));
page.on('pageerror', (err) => console.error('[chrome pageerror]', err));

await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'networkidle' });

const fixtures = [
  'play_icon.png',
  'bar_chart.png',
  'unlimited_svg_logo.png',
  'gradient_badge.png',
  'flowchart_diagram.png',
];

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

const report = await page.evaluate(
  async ({ fixtures, maxNewTokens }) => window.__runBench(fixtures, maxNewTokens),
  { fixtures, maxNewTokens: 7000 },
);

report.chrome_memory = sampleChromeTreeMemory(process.pid);

for (const row of report.results) {
  const m = /<svg\b[\s\S]*?<\/svg>/.exec(row.text || '');
  const stem = path.basename(row.image, path.extname(row.image));
  if (m) {
    const sp = path.join(svgOutDir, `onnx_${stem}_${row.cache_state}.svg`);
    fs.writeFileSync(sp, m[0], 'utf-8');
    row.svg_path = sp;
    delete row.text;
  } else {
    row.raw_text = row.text || '';
    delete row.text;
  }
  console.log(
    `[ONNX WebGPU | ${row.cache_state.padEnd(4)} | ${row.image.padEnd(22)}] ` +
    `init=${row.init_s}s ttft=${row.wall_ttft_s}s tok=${row.out_tokens} dec=${row.decode_tok_s}t/s wall=${row.wall_total_s}s svg=${Boolean(row.svg_path)}`
  );
}
console.log('[ONNX WebGPU memory]', JSON.stringify(report.chrome_memory));

fs.writeFileSync(outJson, JSON.stringify(report, null, 2) + '\n');
console.log(`Saved ONNX WebGPU report to ${outJson}`);

await browser.close();
server.close();
