/**
 * Pure helpers for the Layers panel: they read the top-level visual layers of an
 * SVG and derive filtered copies of it.
 *
 * Every function expects markup that `sanitizeSvgForSafePreview` has already
 * cleaned, works on a detached `DOMParser` document, and returns strings. Nothing
 * here touches the page, so callers can keep rendering only through `<img>` blobs.
 */

export interface SvgLayerInfo {
  /** 0-based position among the visual layers, in document (paint) order. */
  index: number;
  id: string | null;
  /** The `id`, or `<tag> #N` (1-based) for unnamed layers. */
  label: string;
  tag: string;
  /** Rendered leaf primitives inside the layer; 1 for a bare shape. */
  elementCount: number;
  /** `elementCount` with a noun, such as `4 paths`. */
  summary: string;
  /** Up to four distinct colors, with gradient references resolved to their stops. */
  swatches: string[];
}

export interface LayerPreviewOptions {
  hidden?: ReadonlySet<number>;
  solo?: number | null;
  highlight?: number | null;
  buildStep?: number | null;
}

const MAX_SWATCHES = 4;
const SPOTLIGHT_DIM = 0.14;

const PRIMITIVE_TAGS = new Set([
  'path',
  'rect',
  'circle',
  'ellipse',
  'line',
  'polyline',
  'polygon',
  'text',
  'use',
  'image',
]);
const LAYER_TAGS = new Set(['g', 'svg', ...PRIMITIVE_TAGS]);

/** Elements whose content is only drawn when something else references it. */
const UNRENDERED_TAGS = new Set([
  'defs',
  'style',
  'title',
  'desc',
  'metadata',
  'lineargradient',
  'radialgradient',
  'clippath',
  'mask',
  'pattern',
  'marker',
  'symbol',
  'filter',
]);

const tagOf = (el: Element): string => el.localName.toLowerCase();

function parseSvg(markup: string): Document | null {
  const doc = new DOMParser().parseFromString(markup, 'image/svg+xml');
  const ok = !doc.querySelector('parsererror') && doc.documentElement?.localName === 'svg';
  return ok ? doc : null;
}

function layerElements(doc: Document): Element[] {
  return Array.from(doc.documentElement.children).filter((el) => LAYER_TAGS.has(tagOf(el)));
}

/** Yields `el` and its descendants, skipping `<defs>` and other undrawn content. */
function* rendered(el: Element): Generator<Element> {
  if (UNRENDERED_TAGS.has(tagOf(el))) return;
  yield el;
  for (const child of Array.from(el.children)) yield* rendered(child);
}

// ---------------------------------------------------------------------------
// Swatches
// ---------------------------------------------------------------------------

/** Reads a presentation property; inline `style` wins over the attribute, as in CSS. */
function presentation(el: Element, prop: string): string {
  for (const decl of (el.getAttribute('style') ?? '').split(';')) {
    const colon = decl.indexOf(':');
    if (colon > 0 && decl.slice(0, colon).trim().toLowerCase() === prop) {
      return decl.slice(colon + 1).replace(/!\s*important/i, '').trim();
    }
  }
  return el.getAttribute(prop)?.trim() ?? '';
}

function isPaintedColor(value: string): boolean {
  return (
    !/^(none|transparent|currentcolor|inherit|initial|unset|revert|revert-layer)$/i.test(value) &&
    CSS.supports('color', value)
  );
}

/** Treats `#FFF`, `#ffffff`, and `white` as the same swatch. */
function colorKey(color: string): string {
  const value = color.toLowerCase().replace(/\s+/g, '');
  if (value === 'white') return '#ffffff';
  if (value === 'black') return '#000000';
  return /^#[\da-f]{3,4}$/.test(value) ? value.replace(/[\da-f]/g, '$&$&') : value;
}

/** Returns the stop colors of a gradient, following `href` templates. */
function gradientColors(doc: Document, id: string, seen = new Set<string>()): string[] {
  const gradient = seen.has(id) ? null : doc.getElementById(id);
  if (!gradient || !/^(linear|radial)gradient$/.test(tagOf(gradient))) return [];
  seen.add(id);
  const stops = Array.from(gradient.children).filter((el) => tagOf(el) === 'stop');
  if (stops.length > 0) return stops.map((stop) => presentation(stop, 'stop-color'));
  const template = /^#(.+)$/.exec(gradient.getAttribute('href') ?? '');
  return template ? gradientColors(doc, template[1], seen) : [];
}

function layerSwatches(doc: Document, layer: Element): string[] {
  const found = new Map<string, string>();
  for (const el of rendered(layer)) {
    for (const prop of ['fill', 'stroke']) {
      const paint = presentation(el, prop);
      const reference = /^url\(\s*["']?#([^"')\s]+)["']?\s*\)/i.exec(paint);
      for (const color of reference ? gradientColors(doc, reference[1]) : [paint]) {
        if (!color || !isPaintedColor(color)) continue;
        const key = colorKey(color);
        if (!found.has(key)) found.set(key, color);
        if (found.size === MAX_SWATCHES) return [...found.values()];
      }
    }
  }
  return [...found.values()];
}

// ---------------------------------------------------------------------------
// Layers
// ---------------------------------------------------------------------------

function summarize(primitives: Element[]): string {
  const tags = new Set(primitives.map(tagOf));
  const noun = tags.size === 1 ? [...tags][0] : 'element';
  return `${primitives.length} ${noun}${primitives.length === 1 ? '' : 's'}`;
}

/** Lists the direct children of `<svg>` that draw something, in document order. */
export function extractSvgLayers(sanitizedSvg: string): SvgLayerInfo[] {
  const doc = parseSvg(sanitizedSvg);
  if (!doc) return [];
  return layerElements(doc).map((el, index) => {
    const tag = tagOf(el);
    const id = el.getAttribute('id') || null;
    const primitives = [...rendered(el)].filter((child) => PRIMITIVE_TAGS.has(tagOf(child)));
    return {
      index,
      id,
      label: id ?? `${tag} #${index + 1}`,
      tag,
      elementCount: primitives.length,
      summary: summarize(primitives),
      swatches: layerSwatches(doc, el),
    };
  });
}

/** Soloing a layer overrides the hidden set. */
export function isLayerVisible(
  index: number,
  hidden: ReadonlySet<number>,
  solo: number | null,
): boolean {
  return solo !== null ? index === solo : !hidden.has(index);
}

/** Sets a presentation attribute, dropping an inline declaration that would override it. */
function overridePresentation(el: Element, prop: string, value: string): void {
  const style = el.getAttribute('style');
  if (style) {
    const kept = style.split(';').filter((decl) => decl.split(':')[0].trim().toLowerCase() !== prop);
    if (kept.some((decl) => decl.trim())) el.setAttribute('style', kept.join(';'));
    else el.removeAttribute('style');
  }
  el.setAttribute(prop, value);
}

/** Dims relative to the layer's own opacity, so a faint layer never gets brighter. */
function dim(el: Element): void {
  const raw = presentation(el, 'opacity');
  const parsed = Number.parseFloat(raw) / (raw.endsWith('%') ? 100 : 1);
  const own = Number.isFinite(parsed) ? Math.min(1, Math.max(0, parsed)) : 1;
  overridePresentation(el, 'opacity', String(Number((own * SPOTLIGHT_DIM).toFixed(4))));
}

/**
 * Returns a copy of the SVG with layers hidden or dimmed for the preview. A build
 * step takes precedence over solo, which takes precedence over the hidden set.
 * `<defs>` stay untouched, so gradients and clip paths keep working.
 */
export function renderLayerPreviewSvg(sanitizedSvg: string, opts: LayerPreviewOptions): string {
  const { hidden = new Set<number>(), solo = null, highlight = null, buildStep = null } = opts;
  if (hidden.size === 0 && solo === null && highlight === null && buildStep === null) {
    return sanitizedSvg;
  }
  const doc = parseSvg(sanitizedSvg);
  if (!doc) return sanitizedSvg;

  const isVisible = (index: number): boolean =>
    buildStep !== null ? index <= buildStep : isLayerVisible(index, hidden, solo);
  const layers = layerElements(doc);
  const spotlight =
    highlight !== null && highlight >= 0 && highlight < layers.length && isVisible(highlight);
  layers.forEach((el, index) => {
    if (!isVisible(index)) overridePresentation(el, 'display', 'none');
    else if (spotlight && index !== highlight) dim(el);
  });
  return new XMLSerializer().serializeToString(doc.documentElement);
}

function collectReferences(root: Element, into: Set<string>): void {
  for (const el of [root, ...Array.from(root.querySelectorAll('*'))]) {
    for (const { localName, value } of Array.from(el.attributes)) {
      if (localName === 'href' && value.startsWith('#')) into.add(value.slice(1));
      for (const match of value.matchAll(/url\(\s*["']?#([^"')\s]+)/gi)) into.add(match[1]);
    }
  }
}

/**
 * Returns the SVG with only its visible layers, for Copy and Download. With no
 * filter active it returns the input verbatim. A removed layer that visible content
 * still references (`<use>`, or a gradient declared inside it) moves into `<defs>`:
 * it is no longer drawn, but the reference keeps resolving.
 */
export function exportVisibleSvg(
  sanitizedSvg: string,
  hidden: ReadonlySet<number>,
  solo: number | null,
): string {
  if (hidden.size === 0 && solo === null) return sanitizedSvg;
  const doc = parseSvg(sanitizedSvg);
  if (!doc) return sanitizedSvg;

  const removed = new Set(layerElements(doc).filter((_, i) => !isLayerVisible(i, hidden, solo)));
  const references = new Set<string>();
  for (const child of Array.from(doc.documentElement.children)) {
    if (!removed.has(child)) collectReferences(child, references);
  }
  const isReferenced = (candidate: Element): boolean =>
    [candidate, ...Array.from(candidate.querySelectorAll('[id]'))].some((el) =>
      references.has(el.getAttribute('id') ?? ''),
    );

  // A layer kept for its references can itself reference another removed layer.
  let layer = [...removed].find(isReferenced);
  while (layer) {
    removed.delete(layer);
    collectReferences(layer, references);
    const defs = doc.createElementNS(doc.documentElement.namespaceURI, 'defs');
    layer.replaceWith(defs);
    defs.append(layer);
    layer = [...removed].find(isReferenced);
  }
  for (const el of removed) {
    const before = el.previousSibling;
    if (before?.nodeType === Node.TEXT_NODE && !before.nodeValue?.trim()) before.remove();
    el.remove();
  }
  return new XMLSerializer().serializeToString(doc.documentElement);
}
