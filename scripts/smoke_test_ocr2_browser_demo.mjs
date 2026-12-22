#!/usr/bin/env node
/**
 * End-to-end Playwright smoke test for the built `examples/browser-ocr2/dist/`,
 * running real Chrome WebGPU inference with `@litert-lm/core`. It verifies that:
 *   1. `dist/` holds the page, the WASM runtime, and all 5 examples, and no weights.
 *   2. Hostile model output pushed through the real views runs no script, makes no
 *      network request, and leaves only allowlisted elements and attributes, while
 *      legitimate tables and `#INV-2026-0842` survive.
 *   3. `deepseek-ocr-2-browser-8k-int4_b32.litertlm` loads, including after a
 *      cancelled load, and reads `ocr_invoice.png` and `ocr_benchmark_table.png`.
 *   4. Boxes line up with the printed text on the original, non-square page.
 *   5. The other prompt modes, sampling, cancel, copy, and download work.
 *   6. No sideways overflow and no tap target under 44px at 320, 390, 820, and 1280px.
 *   7. After a WebGPU device loss, the app reports it and can load the model again.
 *   8. There are no page errors and no console errors.
 *
 * Build first (`npm ci && npm run build` in `examples/browser-ocr2`). The model comes
 * from `artifacts/` through the app's own `vite preview` server.
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const APP_DIR = path.join(REPO, 'examples/browser-ocr2');
const DIST_DIR = path.join(APP_DIR, 'dist');
const OUT_DIR = path.join(REPO, 'artifacts/ocr2_browser_demo_smoke');
const MODEL_FILE = 'deepseek-ocr-2-browser-8k-int4_b32.litertlm';
const EXAMPLES = [
  'ocr_invoice.png',
  'ocr_benchmark_table.png',
  'ocr_paper_abstract.png',
  'ocr_two_column_news.png',
  'ocr_code_and_formula.png',
];

async function loadPlaywright() {
  const roots = [REPO];
  try {
    // `artifacts/` is untracked, so a git worktree has to look in the main checkout.
    const gitDir = execFileSync('git', ['rev-parse', '--path-format=absolute', '--git-common-dir'], {
      cwd: REPO,
      encoding: 'utf8',
    });
    roots.push(path.dirname(gitDir.trim()));
  } catch {
    // Not a git checkout.
  }
  const candidates = [
    'playwright-core',
    'playwright',
    ...roots.map(
      (root) =>
        pathToFileURL(
          path.join(root, 'artifacts/bench_litert_web/node_modules/playwright-core/index.mjs'),
        ).href,
    ),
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
  throw new Error('Unable to resolve playwright-core. Run `npm install -D playwright-core` and retry.');
}

const checks = [];
function check(name, pass, detail) {
  checks.push({ name, pass: Boolean(pass), ...(detail !== undefined && { detail }) });
  console.log(`${pass ? 'PASS' : 'FAIL'}  ${name}${pass || detail === undefined ? '' : `  ${JSON.stringify(detail)}`}`);
}

// ---------------------------------------------------------------------------
// 1. Build output
// ---------------------------------------------------------------------------

const distFiles = fs.existsSync(DIST_DIR)
  ? fs.readdirSync(DIST_DIR, { recursive: true }).map((f) => f.split(path.sep).join('/'))
  : [];
if (!distFiles.includes('index.html')) {
  throw new Error('examples/browser-ocr2/dist is missing. Run `npm ci && npm run build` there first.');
}
check('dist has the WASM runtime', distFiles.some((f) => /^wasm\/.+\.wasm$/.test(f)));
check('dist has all 5 examples', EXAMPLES.every((f) => distFiles.includes(`examples/${f}`)));
check('dist has no model weights', !distFiles.some((f) => f.endsWith('.litertlm')));

// ---------------------------------------------------------------------------
// Browser setup
// ---------------------------------------------------------------------------

fs.rmSync(OUT_DIR, { recursive: true, force: true });
fs.mkdirSync(OUT_DIR, { recursive: true });

const { chromium } = await loadPlaywright();
const appRequire = createRequire(path.join(APP_DIR, 'package.json'));
const vitePackage = appRequire.resolve('vite/package.json');
const vite = await import(pathToFileURL(path.join(path.dirname(vitePackage), 'dist/node/index.js')).href);
const server = await vite.preview({
  root: APP_DIR,
  logLevel: 'warn',
  preview: { port: 0, host: '127.0.0.1' },
});
const baseUrl = `http://127.0.0.1:${server.httpServer.address().port}/`;

// The LiteRT WASM runtime prints its native INFO/WARNING log lines (and blank lines)
// through console.error. Native `ERROR:` lines and all app errors still count.
const isNativeRuntimeLog = (text) => text.trim() === '' || /^(INFO|WARNING): /.test(text);
const consoleErrors = [];
const pageErrors = [];
const externalRequests = [];
const runs = {};

const browser = await chromium.launch({
  channel: 'chrome',
  headless: false,
  args: ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist'],
});

try {
  const probe = await fetch(`${baseUrl}local-models/${MODEL_FILE}`, { headers: { Range: 'bytes=0-7' } });
  if (probe.status !== 206 || (await probe.text()) !== 'LITERTLM') {
    throw new Error(`Model not found: artifacts/${MODEL_FILE}`);
  }

  const page = await browser.newPage({
    acceptDownloads: true,
    viewport: { width: 1280, height: 900 },
  });
  let ignoreErrors = false;
  page.on('console', (m) => {
    if (!ignoreErrors && m.type() === 'error' && !isNativeRuntimeLog(m.text())) consoleErrors.push(m.text());
  });
  page.on('pageerror', (e) => pageErrors.push(String(e)));
  page.on('request', (r) => {
    if (!r.url().startsWith(baseUrl) && /^(https?|wss?):/.test(r.url())) externalRequests.push(r.url());
  });
  await page.addInitScript(() => {
    // Keep GPU devices reachable, to lose one on purpose later.
    globalThis.__devices = [];
    const { requestDevice } = GPUAdapter.prototype;
    GPUAdapter.prototype.requestDevice = async function (...args) {
      const device = await requestDevice.apply(this, args);
      globalThis.__devices.push(device);
      return device;
    };
    // Record copies instead of overwriting the clipboard of whoever runs this.
    globalThis.__copied = [];
    navigator.clipboard.writeText = async (text) => void globalThis.__copied.push(text);
  });

  await page.goto(baseUrl, { waitUntil: 'networkidle' });
  check('page is not cross-origin isolated, like a static Space', !(await page.evaluate(() => crossOriginIsolated)));

  const waitForStatus = (pattern, timeout = 120_000) =>
    page.waitForFunction(
      (source) => new RegExp(source).test(document.getElementById('status').textContent),
      pattern.source,
      { timeout },
    );
  const statusText = () => page.textContent('#status');

  // -------------------------------------------------------------------------
  // 2. Hostile output
  // -------------------------------------------------------------------------

  const xss = await page.evaluate(async () => {
    globalThis.__xss = 0;
    const evil = 'https://evil.example';
    const run = 'globalThis.__xss++';
    const payloads = [
      `<script>${run}</script>`,
      `<img src=x onerror="${run}">`,
      `<svg onload="${run}"><script>${run}</script></svg>`,
      `<iframe srcdoc="<script>parent.__xss++</script>"></iframe>`,
      `<iframe src="javascript:parent.__xss++"></iframe>`,
      `<a href="java&#x09;script:${run}">link text</a>`,
      `<style>@import url(${evil}/a.css); body { display: none }</style>`,
      `<meta http-equiv="refresh" content="0;url=${evil}">`,
      `<base href="${evil}/"><link rel="stylesheet" href="${evil}/b.css">`,
      `<object data="${evil}/c"></object><embed src="${evil}/d">`,
      `<video src="${evil}/e" onerror="${run}"></video>`,
      `<math><mtext><table><mglyph><style><!--</style><img title="--&gt;&lt;img src=x onerror=${run}&gt;">`,
      `<form action="${evil}"><button formaction="javascript:${run}">form text</button></form>`,
      `<template><img src=x onerror="${run}"></template><noscript><img src=x onerror="${run}"></noscript>`,
    ];
    const all = payloads.join('\n');
    const det = '<|det|>[[10, 10, 900, 90]]<|/det|>';
    const hostile = [
      '## INVOICE #INV-2026-0842',
      all,
      ...payloads.map((p) => `<table><tr><td onclick="${run}" style="background:url(${evil}/f)" class="x" id="status">cell${p}</td></tr></table>`),
      `<table onmouseover="${run}">${all}<tr><td colspan="2" rowspan="9999999">total</td></tr></table>`,
      `[click](javascript:${run}) ![pic](${evil}/g.png) <${evil}/h> **<img src=x onerror=${run}>**`,
      `\`\`\`html\n${all}\n\`\`\``,
      `<|ref|><img src=x onerror=${run}><|/ref|>${det}`,
      `<|ref|>"><script>${run}</script><|/ref|>${det}\nbody`,
      `<|ref|>table<|/ref|><|det|>[[${run}, 1, 2, 3], [5, 5, 99999, 500]]<|/det|>\n<table><tr><td>ok</td></tr></table>`,
      '<table><thead><tr><th>Item</th><th>Total</th></tr></thead><tbody><tr><td>M4 Pro</td><td colspan="2">$4,998.00</td></tr></tbody></table>',
    ].join('\n\n');

    const allowed = {
      SECTION: ['class'], DIV: ['class', 'tabindex'], P: ['class'], PRE: ['tabindex'], CODE: [], SPAN: ['class'],
      H3: ['class'], H4: ['class'], H5: ['class'], H6: ['class'], STRONG: [], EM: [], B: [], I: [], U: [], SUB: [], SUP: [],
      BR: [], HR: [], UL: [], OL: [], LI: ['value', 'data-depth'], BLOCKQUOTE: [],
      TABLE: [], CAPTION: [], THEAD: [], TBODY: [], TFOOT: [], TR: [], TH: ['colspan', 'rowspan'], TD: ['colspan', 'rowspan'],
    };
    const violations = [];
    const audit = () => {
      for (const el of document.querySelectorAll('#rendered *')) {
        const attrs = allowed[el.tagName];
        if (!attrs) violations.push(el.tagName);
        else for (const { name } of el.attributes) if (!attrs.includes(name)) violations.push(`${el.tagName}[${name}]`);
      }
      for (const el of document.querySelectorAll('#layout *, #panel-raw *')) {
        if (!['DIV', 'IMG', 'SPAN', 'B', 'OL', 'LI', 'BUTTON', 'PRE'].includes(el.tagName)) violations.push(`layout ${el.tagName}`);
        for (const { name } of el.attributes) if (/^on|^href$|^srcdoc$/.test(name)) violations.push(`layout ${el.tagName}[${name}]`);
      }
    };
    const show = globalThis.__deepseekOcr2ShowOutput;
    // Stream it too: cutting the text anywhere must not open a hole.
    for (let end = 1; end < hostile.length; end += 17) {
      show(hostile.slice(0, end), true);
      audit();
    }
    show(hostile);
    audit();
    // The OCR prompt puts page text inside <|ref|>, so it needs the same treatment.
    show(payloads.map((p) => `<|ref|>${p}<|/ref|>${det}`).join('\n'));
    audit();
    const transcribed = show(`<|ref|>table<|/ref|>${det}\n<|ref|>- $5<|/ref|>${det}\n<|ref|>#INV-2026-0842<|/ref|>${det}`);
    show(hostile);
    await new Promise((r) => setTimeout(r, 750));

    const rendered = document.getElementById('rendered');
    const lastTable = [...rendered.querySelectorAll('table')].at(-1);
    return {
      executed: globalThis.__xss,
      violations: [...new Set(violations)],
      transcribed: [transcribed.markdown, transcribed.plainText],
      rawIsExact: document.getElementById('rawOutput').textContent === hostile,
      invoiceNumber: rendered.querySelector('.md-h2')?.textContent,
      tableText: [...lastTable.rows].map((r) => [...r.cells].map((c) => c.textContent)),
      headerCells: lastTable.querySelectorAll('thead th').length,
      colspan: lastTable.querySelector('td[colspan]')?.colSpan,
      clampedRowspan: rendered.querySelector('td[rowspan]')?.getAttribute('rowspan') ?? null,
      keptLinkText: rendered.textContent.includes('link text'),
      scriptTextInTables: [...rendered.querySelectorAll('table')].some((t) => t.textContent.includes('__xss')),
      statusVisible: document.querySelectorAll('#status').length === 1,
      boxesInside: [...document.querySelectorAll('.box')].every(
        (b) => parseFloat(b.style.left) + parseFloat(b.style.width) <= 100.01,
      ),
    };
  });
  check('hostile output runs no script', xss.executed === 0, xss.executed);
  check('hostile output leaves only allowlisted DOM', xss.violations.length === 0, xss.violations);
  check('hostile output makes no external request', externalRequests.length === 0, externalRequests);
  check('script text is dropped from tables, link text is kept', !xss.scriptTextInTables && xss.keptLinkText, xss);
  check('raw view shows the exact output', xss.rawIsExact);
  check(
    'transcribed lines are kept as written',
    xss.transcribed.every((t) => t === 'table\n- $5\n#INV-2026-0842'),
    xss.transcribed,
  );
  check('invoice number heading survives', xss.invoiceNumber === 'INVOICE #INV-2026-0842', xss.invoiceNumber);
  check(
    'legitimate table survives',
    JSON.stringify(xss.tableText) === '[["Item","Total"],["M4 Pro","$4,998.00"]]' && xss.headerCells === 2 && xss.colspan === 2,
    xss,
  );
  check('oversized spans and coordinates are contained', xss.clampedRowspan === null && xss.boxesInside && xss.statusVisible, xss);

  // -------------------------------------------------------------------------
  // 3. Model load
  // -------------------------------------------------------------------------

  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForFunction((file) => document.getElementById('modelUrl').value.endsWith(file), MODEL_FILE);
  await page.click('#loadBtn');
  check('load button locks while loading', await page.isDisabled('#loadBtn'));
  await page.waitForFunction(() => /\d+%/.test(document.getElementById('progressNumbers').textContent), undefined, { timeout: 60_000 });
  await page.click('#cancelLoadBtn');
  await waitForStatus(/^Model load cancelled/, 60_000);
  check('load can be cancelled', !(await page.isDisabled('#loadBtn')) && (await page.isHidden('#loadProgress')));

  await page.click('#loadBtn');
  await waitForStatus(/^(Engine ready|Load failed|The WebGPU)/, 240_000);
  const loadStatus = await statusText();
  check('model loads after a cancelled load', loadStatus.startsWith('Engine ready on WebGPU'), loadStatus);

  // -------------------------------------------------------------------------
  // 4. Reading documents
  // -------------------------------------------------------------------------

  const runExample = async (file, mode = 'markdown', temperature = '0') => {
    await page.click(`.example:nth-child(${EXAMPLES.indexOf(file) + 1})`);
    await page.selectOption('#promptMode', mode);
    await page.fill('#temperature', temperature);
    await page.waitForFunction(() => !document.getElementById('runBtn').disabled, undefined, { timeout: 10_000 });
    await page.click('#runBtn');
    await page.waitForFunction(() => document.getElementById('runBtn').textContent === 'Read Document', undefined, { timeout: 180_000 });
    const result = await page.evaluate(() => ({
      status: document.getElementById('status').textContent,
      metrics: document.getElementById('metrics').textContent,
      raw: document.getElementById('rawOutput').textContent,
      rendered: document.getElementById('rendered').textContent,
      tables: [...document.querySelectorAll('#rendered table')].map((t) => [...t.rows].map((r) => r.cells.length)),
      headings: document.querySelectorAll('#rendered :is(h3, h4, h5, h6)').length,
      regions: document.querySelectorAll('.region').length,
      boxes: document.querySelectorAll('.box').length,
    }));
    runs[`${file} · ${mode}${temperature === '0' ? '' : ` · t=${temperature}`}`] = result;
    return result;
  };

  /** Compares the union of all boxes with the extent of the dark pixels on the page, in percent. */
  const boxAlignment = () =>
    page.evaluate(async () => {
      const img = document.getElementById('pageImage');
      await img.decode();
      const { naturalWidth: w, naturalHeight: h } = img;
      const canvas = new OffscreenCanvas(w, h);
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0);
      const { data } = ctx.getImageData(0, 0, w, h);
      const ink = [w, h, 0, 0];
      for (let i = 0; i < data.length; i += 4) {
        if (data[i] > 140) continue;
        const x = (i / 4) % w;
        const y = Math.floor(i / 4 / w);
        ink[0] = Math.min(ink[0], x);
        ink[1] = Math.min(ink[1], y);
        ink[2] = Math.max(ink[2], x);
        ink[3] = Math.max(ink[3], y);
      }
      const inkPercent = [ink[0] / w, ink[1] / h, ink[2] / w, ink[3] / h].map((v) => v * 100);
      const edges = [...document.querySelectorAll('.box')].map(({ style }) => {
        const [left, top, width, height] = [style.left, style.top, style.width, style.height].map(parseFloat);
        return [left, top, left + width, top + height];
      });
      const union = [0, 1, 2, 3].map((i) => Math[i < 2 ? 'min' : 'max'](...edges.map((e) => e[i])));
      return {
        ink: inkPercent.map((v) => +v.toFixed(1)),
        boxes: union.map((v) => +v.toFixed(1)),
        maxError: Math.max(...union.map((v, i) => Math.abs(v - inkPercent[i]))),
      };
    });

  const invoice = await runExample('ocr_invoice.png');
  check('invoice run finishes', invoice.status.startsWith('Done ('), invoice.status);
  check(
    'invoice text is read',
    ['INVOICE #INV-2026-0842', 'December 22, 2026', 'Acme Robotics Lab', 'NVMe SSD 4TB Gen5', '$7,575.60', 'PO-9914-K'].every((s) =>
      invoice.rendered.includes(s),
    ),
    invoice.rendered,
  );
  check('invoice table renders as 4 × 4', JSON.stringify(invoice.tables) === '[[4,4,4,4]]', invoice.tables);
  check('grounding tags are hidden from the rendered view', !invoice.rendered.includes('<|') && invoice.raw.includes('<|det|>'));
  check('invoice has grounded boxes', invoice.regions >= 6 && invoice.boxes >= invoice.regions, invoice.regions);
  check(
    'metrics are complete',
    ['Init', 'TTFT', 'Wall', 'Chunks/s', 'Grounded regions', 'Context'].every((m) => invoice.metrics.includes(`${m}: `)),
    invoice.metrics,
  );
  const invoiceAlignment = await boxAlignment();
  check('invoice boxes line up with the page (within 2.5%)', invoiceAlignment.maxError < 2.5, invoiceAlignment);

  await page.click('#copyMarkdownBtn');
  await page.click('#copyTextBtn');
  const [markdown, plainText] = await page.evaluate(() => globalThis.__copied);
  check('Copy Markdown drops box tags and keeps the table', markdown.startsWith('## INVOICE') && markdown.includes('<table>') && !markdown.includes('<|'), markdown);
  check('Copy Plain Text has tabbed cells and no markup', plainText.startsWith('INVOICE #INV') && plainText.includes('M4 Pro Workstation\t2\t') && !/<|##/.test(plainText), plainText);
  const [download] = await Promise.all([page.waitForEvent('download', { timeout: 15_000 }), page.click('#downloadBtn')]);
  const downloaded = fs.readFileSync(await download.path(), 'utf8');
  check('Download saves the Markdown', download.suggestedFilename() === 'ocr_invoice.md' && downloaded === `${markdown}\n`);

  await page.screenshot({ path: path.join(OUT_DIR, 'desktop_rendered.png'), fullPage: true });
  await page.click('#tab-layout');
  const tableBox = page.locator('.box[data-kind="table"]').first();
  await tableBox.hover({ position: { x: 5, y: 5 } });
  check('hovering a box highlights its row', (await page.locator('.region.active[data-kind="table"]').count()) === 1);
  await tableBox.click({ position: { x: 5, y: 5 } });
  await page.mouse.move(0, 0);
  check('clicking a box keeps it selected', (await page.locator('.region[aria-pressed="true"][data-kind="table"]').count()) === 1);
  await page.screenshot({ path: path.join(OUT_DIR, 'desktop_layout.png'), fullPage: true });

  // -------------------------------------------------------------------------
  // 5. Responsive layout, with real output in every tab
  // -------------------------------------------------------------------------

  const responsive = {};
  for (const width of [320, 390, 820, 1280]) {
    await page.setViewportSize({ width, height: 844 });
    for (const tab of ['rendered', 'layout', 'raw']) {
      await page.click(`#tab-${tab}`);
      // The drawer holds the widest controls, so measure with it open.
      const result = await page.evaluate(() => {
        document.getElementById('customDrawer').open = true;
        document.getElementById('deviceBanner').hidden = false;
        const { scrollWidth, clientWidth } = document.documentElement;
        const small = [];
        // Links inside sentences are exempt from target size rules.
        for (const el of document.querySelectorAll('button, select, textarea, summary, input, .links a')) {
          const target = el.closest('.preset, .dropzone') ?? el;
          const rect = target.getBoundingClientRect();
          if (!rect.width) continue;
          if (rect.height < 43.9 || rect.width < 43.9) small.push(`${el.id || el.className || el.textContent}: ${rect.width.toFixed(0)}x${rect.height.toFixed(0)}`);
        }
        return { overflow: scrollWidth - clientWidth, small };
      });
      responsive[`${width}px ${tab}`] = result;
      if (tab !== 'raw' || width === 320) {
        await page.screenshot({ path: path.join(OUT_DIR, `${width}_${tab}.png`), fullPage: true });
      }
    }
  }
  check('no sideways overflow at 320, 390, 820, 1280px', Object.values(responsive).every((r) => r.overflow <= 0), responsive);
  check('tap targets are at least 44px', Object.values(responsive).every((r) => r.small.length === 0), responsive);
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.click('#tab-rendered');

  const table = await runExample('ocr_benchmark_table.png');
  check('table run finishes', table.status.startsWith('Done ('), table.status);
  check('table renders as 6 × 6', JSON.stringify(table.tables) === '[[6,6,6,6,6,6]]', table.tables);
  check(
    'table values are read',
    ['Desktop 16K', 'INT4 blockwise-128', '209.6', '5.14', '98.0%', 'Apple M4 Pro'].every((s) => table.rendered.includes(s)),
    table.rendered,
  );
  const tableAlignment = await boxAlignment();
  check('table boxes line up with the page (within 2.5%)', table.regions >= 2 && tableAlignment.maxError < 2.5, tableAlignment);

  // -------------------------------------------------------------------------
  // 6. Other modes, sampling, and cancel
  // -------------------------------------------------------------------------

  const news = await runExample('ocr_two_column_news.png');
  check('two-column page keeps its headings', news.headings >= 3 && news.rendered.includes('Local Document Parsing Goes Mainstream'), news.rendered);
  const code = await runExample('ocr_code_and_formula.png');
  check('code page is read', code.rendered.includes('def apply_neox_rope'), code.rendered);
  const paper = await runExample('ocr_paper_abstract.png');
  check('paper is read', paper.rendered.includes('Mixture-of-Experts') && paper.regions >= 6, paper.rendered);

  const ocr = await runExample('ocr_invoice.png', 'ocr');
  check('OCR mode reads text with boxes', ocr.rendered.includes('INV-2026-0842') && ocr.boxes > 0, ocr);
  await page.click('#tab-layout');
  await page.locator('.region').nth(3).click();
  await page.screenshot({ path: path.join(OUT_DIR, 'desktop_ocr_mode_layout.png'), fullPage: true });
  await page.click('#tab-rendered');
  const free = await runExample('ocr_invoice.png', 'free');
  check('Free OCR mode reads text', free.rendered.includes('INV-2026-0842'), free);
  const layout = await runExample('ocr_invoice.png', 'layout');
  check('Layout mode returns boxes and no text to copy', layout.boxes > 0 && (await page.isDisabled('#copyMarkdownBtn')), layout);
  check('Layout mode points to the Layout tab', (await page.textContent('#renderedEmpty')).includes('Layout tab') && (await page.isVisible('#renderedEmpty')));
  const figure = await runExample('ocr_benchmark_table.png', 'figure');
  check('Figure mode returns output', figure.raw.trim().length > 0, figure);
  const sampled = await runExample('ocr_invoice.png', 'markdown', '0.3');
  check('sampling at 0.3 works', sampled.status.startsWith('Done (') && sampled.rendered.includes('INV-2026-0842'), sampled);

  await page.selectOption('#promptMode', 'custom');
  await page.fill('#customPrompt', '   ');
  check('an empty custom prompt blocks the run', await page.isDisabled('#runBtn'));
  await page.fill('#customPrompt', 'Free OCR.  ');
  await page.fill('#temperature', '0');
  await page.click('#runBtn');
  await page.waitForFunction(() => document.getElementById('runBtn').textContent === 'Read Document', undefined, { timeout: 180_000 });
  check('a custom prompt is trimmed to the exact preset', (await page.textContent('#rawOutput')) === free.raw);

  await page.selectOption('#promptMode', 'markdown');
  await page.click('.example:nth-child(3)');
  await page.waitForFunction(() => !document.getElementById('runBtn').disabled);
  await page.click('#runBtn');
  check('controls lock while running', (await page.isDisabled('#runBtn')) && (await page.isDisabled('#loadBtn')) && (await page.isDisabled('#promptMode')));
  await page.waitForFunction(() => document.getElementById('rawOutput').textContent.length > 80, undefined, { timeout: 60_000 });
  await page.click('#cancelBtn');
  await waitForStatus(/^Cancelled/, 30_000);
  check('generation can be cancelled', !(await page.isDisabled('#runBtn')) && !(await page.isDisabled('#copyTextBtn')));
  const again = await runExample('ocr_invoice.png');
  check('the engine is reusable after a cancel, with identical greedy output', again.raw === invoice.raw);

  // -------------------------------------------------------------------------
  // 7. Device loss
  // -------------------------------------------------------------------------

  ignoreErrors = true;
  await page.evaluate(() => globalThis.__devices.forEach((device) => device.destroy()));
  await page.click('#runBtn');
  await waitForStatus(/device was lost/, 60_000);
  check('device loss is reported and unloads the engine', (await page.textContent('#loadBtn')) === 'Load Model' && (await page.isDisabled('#runBtn')));
  ignoreErrors = false;
  await page.click('#loadBtn');
  await waitForStatus(/^(Engine ready|Load failed|The WebGPU)/, 240_000);
  const recovered = await runExample('ocr_invoice.png');
  check('the model works again after a device loss', recovered.raw === invoice.raw, recovered.status);

  check('no external requests', externalRequests.length === 0, externalRequests);
  check('no console errors', consoleErrors.length === 0, consoleErrors);
  check('no page errors', pageErrors.length === 0, pageErrors);

  const failed = checks.filter((c) => !c.pass);
  const report = {
    status: failed.length ? 'FAIL' : 'PASS',
    passed: checks.length - failed.length,
    failed: failed.length,
    model: MODEL_FILE,
    chrome: browser.version(),
    load_status: loadStatus,
    alignment: { invoice: invoiceAlignment, table: tableAlignment },
    responsive,
    checks,
    runs,
    console_errors: consoleErrors,
    page_errors: pageErrors,
  };
  fs.writeFileSync(path.join(OUT_DIR, 'report.json'), `${JSON.stringify(report, null, 2)}\n`);
  console.log(`\n${loadStatus}`);
  for (const [name, run] of Object.entries(runs)) console.log(`${name}: ${run.metrics}`);
  console.log(`\n${report.status}: ${report.passed} passed, ${report.failed} failed`);
  if (failed.length) process.exitCode = 1;
} finally {
  await browser.close();
  await server.close();
}
