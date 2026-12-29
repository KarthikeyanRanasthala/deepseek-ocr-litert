/**
 * Tests the Layers module and panel in real Chrome, without a model or a GPU.
 *
 * Vite serves the actual app source; only `@litert-lm/core` is replaced, by a stub
 * engine that streams a fixed SVG in small chunks. Run with `npm test`.
 */
import assert from 'node:assert/strict';
import path from 'node:path';
import { after, before, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const NS = 'xmlns="http://www.w3.org/2000/svg"';

const PLAY_ICON = `<svg ${NS} width="1024" height="1024" viewBox="0 0 1024 1024">
  <g id="background">
    <path fill="#fff" d="M0 0H1024V1024H0Z"/>
  </g>
  <g id="play-button">
    <path fill="#2463eb" d="M228 98H798V932H228Z"/>
  </g>
  <g id="circular-inset">
    <path fill="#fff" d="M755 512C755 647 645 755 512 755 379 755 272 647 272 512Z"/>
  </g>
  <g id="play-symbol">
    <path fill="#2463eb" d="M448 368 675 512 448 658Z"/>
  </g>
</svg>`;

const BADGE = `<svg ${NS} viewBox="0 0 100 100">
  <title>Badge</title>
  <defs>
    <linearGradient id="base"><stop offset="0" stop-color="#ffb71c"/><stop offset="1" style="stop-color:#e92b1c"/></linearGradient>
    <linearGradient id="face" href="#base" x1="0" y1="1"/>
    <radialGradient id="glow"><stop offset="0" stop-color="#3c4b80"/></radialGradient>
    <clipPath id="clip"><rect width="50" height="50"/></clipPath>
  </defs>
  <g id="shield" clip-path="url(#clip)">
    <path fill="url(#face)" d="M0 0H9V9Z"/>
    <g><circle r="4" style="fill: url(#glow); stroke: #FFF"/><circle r="2" fill="#ffffff" stroke="none"/></g>
  </g>
  <rect width="5" height="5" fill="teal" opacity="0.5"/>
  <g id="labels" style="display:inline;opacity:1"><text fill="#111">Hi <tspan fill="#222">there</tspan></text><line x2="4" stroke="#333"/></g>
</svg>`;

const STUB_CORE = `
export const Backend = { GPU: 'gpu' };
export const SamplerType = { TOP_P: 1 };
export class WebGpuDeviceLostError extends Error {}
export const loadLiteRtLm = async () => {};
export class Engine {
  static create = async () => new Engine();
  close = async () => {};
  createConversation = async () => {
    let cancelled = false;
    return {
      sendMessageStream: () => new ReadableStream({
        async start(controller) {
          const { svg, delay } = window.__stub;
          for (let i = 0; i < svg.length && !cancelled; i += 4) {
            controller.enqueue({ content: svg.slice(i, i + 4) });
            await new Promise((r) => setTimeout(r, delay));
          }
          controller.enqueue({ content: '', finish_reason: 'stop' });
          controller.close();
        },
      }),
      cancel: () => { cancelled = true; },
      close: async () => {},
      getBenchmarkInfo: async () => null,
    };
  };
}`;

let server;
let browser;
let page;
const pageErrors = [];

before(async () => {
  server = await createServer({
    root: ROOT,
    configFile: path.join(ROOT, 'vite.config.ts'),
    logLevel: 'error',
    server: { host: '127.0.0.1', port: 0 },
  });
  await server.listen();
  browser = await chromium.launch({ channel: 'chrome' });
  const context = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    permissions: ['clipboard-read', 'clipboard-write'],
  });
  page = await context.newPage();
  page.on('pageerror', (err) => pageErrors.push(String(err)));
  await page.route(/@litert-lm\/core/, (route) =>
    route.fulfill({
      contentType: 'application/javascript',
      body: route.request().url().includes('cache')
        ? 'export const getDefaultModelCache = () => undefined;'
        : STUB_CORE,
    }),
  );
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'gpu', {
      value: { requestAdapter: async () => ({ features: new Set(['shader-f16']) }) },
    });
    // Tracks live object URLs, to catch leaks.
    window.__liveUrls = new Set();
    const { createObjectURL, revokeObjectURL } = URL;
    URL.createObjectURL = (blob) => {
      const url = createObjectURL.call(URL, blob);
      window.__liveUrls.add(url);
      return url;
    };
    URL.revokeObjectURL = (url) => {
      window.__liveUrls.delete(url);
      revokeObjectURL.call(URL, url);
    };
  });
  await page.goto(server.resolvedUrls.local[0]);
  await page.click('#loadBtn');
  await page.waitForSelector('#runBtn:enabled');
});

after(async () => {
  await browser?.close();
  await server?.close();
});

/** Runs `fn` in the page with the layers module as its first argument. */
const inLayers = (fn, arg) =>
  page.evaluate(
    `import('/src/layers.ts').then((m) => (${fn})(m, ${JSON.stringify(arg ?? null)}))`,
  );

async function generate(svg, delay = 0) {
  await page.evaluate((stub) => (window.__stub = stub), { svg, delay });
  await page.click('#runBtn');
}

async function generateToEnd(svg) {
  await generate(svg);
  await page.waitForFunction(() => document.querySelector('#status').textContent.startsWith('Done'));
}

/** Polls until the canvas shows exactly these named layers; returns its markup. */
async function expectCanvas(expected, img = '#svgPreview') {
  const want = expected.join();
  let state;
  for (const deadline = Date.now() + 4000; Date.now() < deadline; await page.waitForTimeout(15)) {
    state = await page.evaluate(async (selector) => {
      const { src } = document.querySelector(selector);
      // The URL can be revoked between reading `src` and fetching it.
      const markup = src && (await fetch(src).then((r) => r.text(), () => ''));
      if (!markup) return { markup: '', layers: null };
      const doc = new DOMParser().parseFromString(markup, 'image/svg+xml');
      const layers = [...doc.documentElement.children]
        .filter((el) => el.id && el.localName !== 'defs' && el.getAttribute('display') !== 'none')
        .map((el) => el.id + (el.getAttribute('opacity') === '0.14' ? ':dim' : ''));
      return { markup, layers: layers.join() };
    }, img);
    if (state.layers === want) return state.markup;
  }
  return assert.fail(`${img} shows [${state?.layers}], expected [${want}]`);
}

const row = (i) => page.locator('.layer').nth(i);
const ALL = ['background', 'play-button', 'circular-inset', 'play-symbol'];

test('extractSvgLayers reads names, counts, and colors', async () => {
  const icon = await inLayers((m, svg) => m.extractSvgLayers(svg), PLAY_ICON);
  assert.deepEqual(icon.map((l) => l.id), ALL);
  assert.deepEqual(icon[1], {
    index: 1,
    id: 'play-button',
    label: 'play-button',
    tag: 'g',
    elementCount: 1,
    summary: '1 path',
    swatches: ['#2463eb'],
  });

  const [shield, rect, labels, ...rest] = await inLayers(
    (m, svg) => m.extractSvgLayers(svg),
    BADGE,
  );
  assert.equal(rest.length, 0, '<title> and <defs> are not layers');
  assert.equal(shield.summary, '3 elements');
  assert.deepEqual(shield.swatches, ['#ffb71c', '#e92b1c', '#3c4b80', '#FFF']);
  assert.deepEqual(
    [rect.id, rect.label, rect.tag, rect.elementCount, rect.swatches],
    [null, 'rect #2', 'rect', 1, ['teal']],
  );
  assert.equal(labels.elementCount, 2, '<tspan> is part of its <text>');
  assert.deepEqual(labels.swatches, ['#111', '#222', '#333']);
  assert.deepEqual(await inLayers((m) => m.extractSvgLayers('<svg><g>')), []);
});

test('renderLayerPreviewSvg applies hide, solo, highlight, and build steps', async () => {
  const states = await inLayers((m, svg) => {
    const view = (opts) => {
      const out = m.renderLayerPreviewSvg(svg, opts);
      const doc = new DOMParser().parseFromString(out, 'image/svg+xml');
      const layers = [...doc.documentElement.children].slice(2);
      return {
        verbatim: out === svg,
        defs: new XMLSerializer().serializeToString(doc.querySelector('defs')),
        layers: layers.map((el) => el.getAttribute('display') ?? el.getAttribute('opacity') ?? 'on'),
        styles: layers.map((el) => el.getAttribute('style')),
      };
    };
    return {
      none: view({}),
      hide: view({ hidden: new Set([0]) }),
      hideStyled: view({ hidden: new Set([2]) }),
      solo: view({ hidden: new Set([1]), solo: 1 }),
      highlight: view({ highlight: 0 }),
      highlightHidden: view({ hidden: new Set([0]), highlight: 0 }),
      build: view({ hidden: new Set([0]), solo: 2, buildStep: 1 }),
      buildHighlight: view({ buildStep: 1, highlight: 1 }),
    };
  }, BADGE);

  assert.ok(states.none.verbatim);
  assert.deepEqual(states.hide.layers, ['none', '0.5', 'on']);
  // An inline `display:inline` would beat the attribute, so it has to go.
  assert.deepEqual(states.hideStyled.layers, ['on', '0.5', 'none']);
  assert.equal(states.hideStyled.styles[2], 'opacity:1');
  assert.deepEqual(states.solo.layers, ['none', '0.5', 'none']);
  assert.deepEqual(states.highlight.layers, ['on', '0.07', '0.14']);
  assert.deepEqual(states.highlightHidden.layers, ['none', '0.5', 'on']);
  assert.deepEqual(states.build.layers, ['on', '0.5', 'none']);
  assert.deepEqual(states.buildHighlight.layers, ['0.14', '0.5', 'none']);
  for (const [name, { defs }] of Object.entries(states)) {
    assert.equal(defs, states.none.defs, `<defs> unchanged for ${name}`);
  }
});

test('exportVisibleSvg removes layers but keeps defs and live references', async () => {
  const out = await inLayers((m, svg) => {
    const linked =
      '<svg xmlns="http://www.w3.org/2000/svg"><g id="a"><defs><linearGradient id="g"/></defs></g>' +
      '<g id="b"><path id="p" fill="url(#g)"/></g><use id="c" href="#p"/><g id="d"/></svg>';
    return {
      same: m.exportVisibleSvg(svg, new Set(), null) === svg,
      hidden: m.exportVisibleSvg(svg, new Set([0, 1]), null),
      solo: m.exportVisibleSvg(svg, new Set([0]), 0),
      linked: m.exportVisibleSvg(linked, new Set(), 2),
    };
  }, BADGE);
  assert.ok(out.same);
  assert.ok(out.hidden.includes('id="labels"') && out.hidden.includes('id="clip"'));
  assert.ok(!out.hidden.includes('id="shield"') && !out.hidden.includes('teal'));
  assert.ok(out.solo.includes('id="shield"') && out.solo.includes('viewBox="0 0 100 100"'));
  assert.ok(!out.solo.includes('id="labels"'));
  // `c` draws `b`'s path, which paints with `a`'s gradient; `d` is unused.
  assert.match(out.linked, /<defs><g id="a">.*<defs><g id="b">.*<use id="c"/);
  assert.ok(!out.linked.includes('id="d"'));
});

test('a partial stream renders inside an open layer and stays sanitized', async () => {
  const { rendered, total, hostile } = await page.evaluate((svg) => {
    const sanitize = window.__unlimitedSvgSanitize;
    const from = svg.indexOf('>') + 1;
    const to = svg.lastIndexOf('</svg>');
    let count = 0;
    for (let i = from; i < to; i++) if (sanitize(svg.slice(0, i), true).svg) count++;
    const bad = '<svg onload="x()"><g id="a" onclick="x()"><script>x()</script><path d="M0 0"/><pa';
    return { rendered: count, total: to - from, hostile: sanitize(bad, true).svg };
  }, PLAY_ICON);
  assert.equal(rendered, total);
  assert.match(hostile, /<g id="a"><path d="M0 0"\/><\/g>/);
  assert.doesNotMatch(hostile, /script|onload|onclick|x\(\)/);
});

test('the panel is hidden until a generation starts, then fills as layers stream', async () => {
  assert.equal(await page.locator('#layersPanel').isVisible(), false);
  await generate(PLAY_ICON, 12);
  const counts = new Set();
  while (!(await page.textContent('#status')).startsWith('Done')) {
    counts.add(await page.textContent('#layersCount'));
    assert.ok((await page.locator('#playBuildBtn').isDisabled()) || counts.has('4'));
    await page.waitForTimeout(40);
  }
  assert.ok(counts.has('1') && counts.has('2') && counts.has('3'), [...counts].join());
  await expectCanvas(ALL);
  assert.equal(await page.textContent('#layersCount'), '4');
  assert.equal(await page.locator('#playBuildBtn').isEnabled(), true);
});

test('hover spotlights a layer and leaving restores the canvas', async () => {
  await row(1).hover();
  await expectCanvas(['background:dim', 'play-button', 'circular-inset:dim', 'play-symbol:dim']);
  assert.equal(await page.textContent('#layerTag'), 'play-button');
  await page.mouse.move(5, 5);
  assert.equal(await expectCanvas(ALL), await page.evaluate((s) => window.__unlimitedSvgSanitize(s).svg, PLAY_ICON));
  assert.equal(await page.locator('#layerTag').isVisible(), false);
});

test('solo and visibility filter Preview, Compare, Copy, and Download', async () => {
  await row(3).locator('.layer-main').click();
  await expectCanvas(['play-symbol']);
  await row(3).locator('.layer-solo').click();
  await page.mouse.move(5, 5);
  await expectCanvas(ALL);

  await row(0).locator('.layer-eye').click();
  await page.mouse.move(5, 5);
  await expectCanvas(ALL.slice(1));
  await expectCanvas(ALL.slice(1), '#compareSvg');
  assert.equal(await row(0).locator('.layer-eye').getAttribute('aria-pressed'), 'true');
  assert.equal(await page.textContent('#copyBtn'), 'Copy visible SVG');
  assert.equal(await page.textContent('#downloadBtn'), 'Download visible .svg');

  await page.click('#copyBtn');
  const copied = await page.evaluate(() => navigator.clipboard.readText());
  assert.ok(!copied.includes('id="background"') && copied.includes('id="play-button"'));
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.click('#downloadBtn'),
  ]);
  const chunks = [];
  for await (const chunk of await download.createReadStream()) chunks.push(chunk);
  assert.equal(Buffer.concat(chunks).toString(), copied);

  // An eye click during solo keeps the soloed layer and adds the clicked one.
  await row(1).locator('.layer-main').click();
  await row(3).locator('.layer-eye').click();
  await page.mouse.move(5, 5);
  await expectCanvas(['play-button', 'play-symbol']);

  await page.click('#showAllLayersBtn');
  await expectCanvas(ALL);
  assert.equal(await page.locator('#showAllLayersBtn').isVisible(), false);
  assert.equal(await page.textContent('#copyBtn'), 'Copy SVG');
  assert.equal(await page.textContent('#downloadBtn'), 'Download .svg');
});

test('copying one layer yields a standalone SVG', async () => {
  await row(1).hover();
  await row(1).locator('.layer-copy').click();
  await page.waitForFunction(() => document.querySelector('.is-copied .layer-detail')?.textContent === 'Copied');
  const copied = await page.evaluate(() => navigator.clipboard.readText());
  assert.match(copied, /^<svg [^>]*viewBox="0 0 1024 1024"/);
  assert.deepEqual(copied.match(/id="[^"]+"/g), ['id="play-button"']);
  await page.mouse.move(5, 5);
  await page.waitForFunction(() => !document.querySelector('.is-copied'));
});

test('build playback adds one layer at a time, pauses, scrubs, and ends clean', async () => {
  await page.click('#playBuildBtn');
  for (let n = 1; n <= 4; n++) {
    await expectCanvas(ALL.slice(0, n));
    assert.equal(await page.textContent('#buildStepLabel'), `${n} / 4`);
    assert.equal(await page.textContent('.layer.is-active .layer-name'), ALL[n - 1]);
  }
  await page.waitForFunction(() => !document.querySelector('.layer.is-active'));
  assert.equal((await page.textContent('#playBuildBtn')).trim(), 'Play build');

  await page.click('#playBuildBtn');
  await expectCanvas(ALL.slice(0, 2));
  await page.click('#playBuildBtn');
  await page.waitForTimeout(800);
  await expectCanvas(ALL.slice(0, 2));

  await page.focus('#buildStep');
  await page.keyboard.press('ArrowRight');
  await expectCanvas(ALL.slice(0, 3));
  await page.keyboard.press('Home');
  await expectCanvas(ALL.slice(0, 1));

  // Touching a layer control leaves build mode.
  await page.click('#playBuildBtn');
  await row(0).locator('.layer-eye').click();
  await page.mouse.move(5, 5);
  await expectCanvas(ALL.slice(1));
  await page.waitForTimeout(800);
  await expectCanvas(ALL.slice(1));
  await page.click('#showAllLayersBtn');
});

test('rows are keyboard operable', async () => {
  await row(0).locator('.layer-main').focus();
  await page.keyboard.press('ArrowDown');
  await expectCanvas(['background:dim', 'play-button', 'circular-inset:dim', 'play-symbol:dim']);
  await page.keyboard.press('Enter');
  await expectCanvas(['play-button']);
  assert.equal(await row(1).locator('.layer-main').getAttribute('aria-pressed'), 'true');
  await page.keyboard.press('Enter');
  await page.locator('#tab-preview').focus();
  await expectCanvas(ALL);
});

test('a new generation resets filters and stops playback', async () => {
  await row(0).locator('.layer-eye').click();
  await page.click('#playBuildBtn');
  await generateToEnd(BADGE);
  await expectCanvas(['shield', 'labels']);
  assert.equal(await page.textContent('#layersCount'), '3');
  assert.equal(await page.textContent('#copyBtn'), 'Copy SVG');
  assert.equal(await page.locator('.is-hidden, .is-active').count(), 0);

  await page.click('#playBuildBtn');
  await page.click('#loadBtn');
  await page.waitForSelector('#runBtn:enabled');
  await expectCanvas(['shield', 'labels']);
  assert.equal(await page.locator('.is-active').count(), 0);
});

test('a cancelled generation cannot be played', async () => {
  await generate(PLAY_ICON, 20);
  await page.waitForFunction(() => document.querySelector('#layersCount').textContent === '2');
  await page.click('#cancelBtn');
  await page.waitForFunction(() => document.querySelector('#status').textContent.includes('cancelled'));
  assert.equal(await page.locator('#playBuildBtn').isDisabled(), true);
  assert.notEqual(await page.textContent('#buildStepLabel'), 'Live');
});

test('model output never enters the page DOM, and object URLs are released', async () => {
  const evil = '&lt;img src=x onerror=window.__pwned=1&gt;';
  await generateToEnd(
    `<svg ${NS} viewBox="0 0 9 9"><script>window.__pwned=1</script>` +
      `<g id="${evil}" onclick="window.__pwned=1"><path class="from-model" fill="#f00" d="M0 0H9V9Z"/></g>` +
      `<g id="b"><path class="from-model" fill="red;background:url(https://evil.example)" d="M0 0H5V5Z"/></g></svg>`,
  );
  await row(0).hover();
  await row(1).hover();
  await page.mouse.move(5, 5);
  await page.click('#playBuildBtn');
  await page.waitForFunction(() => document.querySelector('.layer.is-active'));
  await page.waitForFunction(() => !document.querySelector('.layer.is-active'));
  await page.waitForTimeout(500);

  const state = await page.evaluate(() => ({
    pwned: window.__pwned,
    leaked: document.querySelectorAll('.from-model, #layersList img').length,
    label: document.querySelector('.layer-name').textContent,
    live: [...window.__liveUrls].length,
    shown: ['#inputPreview', '#compareInput', '#svgPreview'].map((s) => document.querySelector(s).src),
    underlay: document.querySelector('#svgUnderlay').hasAttribute('src'),
  }));
  assert.equal(state.pwned, undefined);
  assert.equal(state.leaked, 0);
  assert.equal(state.label, '<img src=x onerror=window.__pwned=1>');
  assert.equal(state.underlay, false);
  assert.equal(state.live, new Set(state.shown).size, 'only the images on screen hold object URLs');
  assert.deepEqual(pageErrors, []);
});

test('example switching reuses prefetched blobs and shows loading state on slow fetches', async () => {
  const fresh = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
  const tab = await fresh.newPage();
  const tabErrors = [];
  tab.on('pageerror', (err) => tabErrors.push(String(err)));
  await tab.route(/@litert-lm\/core/, (route) =>
    route.fulfill({
      contentType: 'application/javascript',
      body: route.request().url().includes('cache')
        ? 'export const getDefaultModelCache = () => undefined;'
        : STUB_CORE,
    }),
  );
  await tab.addInitScript(() => {
    Object.defineProperty(navigator, 'gpu', {
      value: { requestAdapter: async () => ({ features: new Set(['shader-f16']) }) },
    });
  });

  // Hold the fetch for `complex_illustration.png` to simulate slow HF Xet redirects.
  let releaseSlowFetch;
  const slowFetchGate = new Promise((resolve) => {
    releaseSlowFetch = resolve;
  });
  const fetchCounts = new Map();
  await tab.route(/\/examples\/[^/]+\.png$/, async (route) => {
    const req = route.request();
    const file = new URL(req.url()).pathname.split('/').pop();
    if (req.resourceType() === 'fetch') {
      fetchCounts.set(file, (fetchCounts.get(file) ?? 0) + 1);
      if (file === 'complex_illustration.png') await slowFetchGate;
    }
    await route.continue();
  });

  await tab.goto(server.resolvedUrls.local[0]);
  await tab.click('#loadBtn');
  await tab.waitForSelector('#runBtn:enabled');

  // Wait until background prefetch has warmed `bar_chart.png` (and started `complex_illustration.png`).
  await tab.waitForFunction(
    () => performance.getEntriesByType('resource').some((e) => e.name.endsWith('bar_chart.png')),
  );
  await tab.waitForTimeout(80);

  // Cached switch: Generate stays enabled synchronously with zero extra fetches.
  const barBefore = fetchCounts.get('bar_chart.png') ?? 0;
  await tab.locator('.example', { hasText: 'Bar Chart' }).click();
  assert.equal(await tab.locator('#runBtn').isEnabled(), true);
  assert.equal((await tab.textContent('#runBtn')).trim(), 'Generate SVG');
  assert.match(await tab.textContent('#inputInfo'), /640 × 480/);
  assert.equal(fetchCounts.get('bar_chart.png') ?? 0, barBefore);

  // In-flight slow example: reuses the single in-flight fetch and shows explicit loading text.
  await tab.locator('.example', { hasText: 'Scenic Vector' }).click();
  assert.equal(await tab.locator('#runBtn').isDisabled(), true);
  assert.equal((await tab.textContent('#runBtn')).trim(), 'Loading image…');
  assert.equal((await tab.textContent('#inputInfo')).trim(), 'Loading image…');
  assert.equal(fetchCounts.get('complex_illustration.png'), 1);

  // Switching back to cached Play Icon cancels the pending selection immediately.
  await tab.locator('.example', { hasText: 'Play Icon' }).click();
  assert.equal(await tab.locator('#runBtn').isEnabled(), true);
  assert.equal((await tab.textContent('#runBtn')).trim(), 'Generate SVG');
  assert.match(await tab.textContent('#inputInfo'), /512 × 512/);

  // Releasing the delayed fetch must NOT clobber Play Icon, and must warm the cache for next click.
  releaseSlowFetch();
  await tab.waitForTimeout(100);
  assert.match(await tab.textContent('#inputInfo'), /512 × 512/);

  // Clicking Scenic Vector now is instant and makes zero additional fetches.
  await tab.locator('.example', { hasText: 'Scenic Vector' }).click();
  assert.equal(await tab.locator('#runBtn').isEnabled(), true);
  assert.match(await tab.textContent('#inputInfo'), /800 × 560/);
  assert.equal(fetchCounts.get('complex_illustration.png'), 1);
  assert.deepEqual(tabErrors, []);
  await fresh.close();
});
