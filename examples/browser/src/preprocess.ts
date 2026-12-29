/**
 * Model-specific preprocessing & safe untrusted SVG rendering utilities for
 * `baidu/Unlimited-SVG` in browsers.
 *
 * Notice: This module contains ONLY image preprocessing and SVG sanitization —
 * zero inference SDK or runtime wrapping. Call `@litert-lm/core` directly.
 */

export const UNLIMITED_SVG_IMAGE_SIZE = 2048;
export const UNLIMITED_SVG_PROMPT = '<image_soft_token> SVG:';

const SVG_NS = 'http://www.w3.org/2000/svg';
const XLINK_NS = 'http://www.w3.org/1999/xlink';
const XML_NS = 'http://www.w3.org/XML/1998/namespace';
const XMLNS_NS = 'http://www.w3.org/2000/xmlns/';

/**
 * Best-effort browser Canvas 2048x2048 letterbox approximation of Baidu's PIL bicubic recipe:
 *   1. EXIF-oriented decode via `createImageBitmap`
 *   2. Composite transparency onto opaque white (#ffffff)
 *   3. Aspect-preserving letterbox pad onto 2048x2048 with neutral gray rgb(127,127,127)
 *   4. Encode PNG Blob for `@litert-lm/core`'s `{ type: 'image', data: blob }` part
 */
export async function preprocessImageForUnlimitedSvg(file: Blob): Promise<Blob> {
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  try {
    const canvas = document.createElement('canvas');
    canvas.width = UNLIMITED_SVG_IMAGE_SIZE;
    canvas.height = UNLIMITED_SVG_IMAGE_SIZE;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Unable to acquire 2D canvas context');

    // Step 1: Neutral gray letterbox background matching ImageOps.pad(..., color=(127,127,127))
    ctx.fillStyle = 'rgb(127, 127, 127)';
    ctx.fillRect(0, 0, UNLIMITED_SVG_IMAGE_SIZE, UNLIMITED_SVG_IMAGE_SIZE);

    // Step 2: Fit aspect-preserving bounding box centered inside 2048x2048
    const scale = Math.min(
      UNLIMITED_SVG_IMAGE_SIZE / bitmap.width,
      UNLIMITED_SVG_IMAGE_SIZE / bitmap.height,
    );
    const drawW = Math.round(bitmap.width * scale);
    const drawH = Math.round(bitmap.height * scale);
    const offsetX = Math.floor((UNLIMITED_SVG_IMAGE_SIZE - drawW) / 2);
    const offsetY = Math.floor((UNLIMITED_SVG_IMAGE_SIZE - drawH) / 2);

    // Composite alpha onto opaque white within the image rectangle
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(offsetX, offsetY, drawW, drawH);

    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, offsetX, offsetY, drawW, drawH);

    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (blob) => (blob ? resolve(blob) : reject(new Error('Canvas PNG encoding failed'))),
        'image/png',
      );
    });
  } finally {
    bitmap.close();
  }
}

/** Strict allowlist of static SVG tags (blocks scripts, style, foreignObject, SMIL, links, images, XHTML). */
const ALLOWED_SVG_TAGS = new Set([
  'svg',
  'g',
  'defs',
  'title',
  'desc',
  'path',
  'rect',
  'circle',
  'ellipse',
  'line',
  'polyline',
  'polygon',
  'text',
  'tspan',
  'lineargradient',
  'radialgradient',
  'stop',
  'clippath',
  'mask',
  'pattern',
  'marker',
  'symbol',
  'use',
  'filter',
  'fegaussianblur',
  'feoffset',
  'feblend',
  'fecolormatrix',
  'fecomponenttransfer',
  'fefunca',
  'fefuncr',
  'fefuncg',
  'fefuncb',
  'fecomposite',
  'feflood',
  'femerge',
  'femergenode',
  'fedropshadow',
]);

/** Only these tags may carry a local `#id` `href` fragment reference. */
const ALLOWED_HREF_TAGS = new Set([
  'use',
  'lineargradient',
  'radialgradient',
  'pattern',
]);

/** Strict allowlist of safe static SVG geometry & presentation attributes. */
const ALLOWED_SVG_ATTRS = new Set([
  'id',
  'class',
  'version',
  'viewbox',
  'width',
  'height',
  'x',
  'y',
  'preserveaspectratio',
  'overflow',
  'display',
  'visibility',
  'opacity',
  'color',
  'd',
  'cx',
  'cy',
  'r',
  'rx',
  'ry',
  'x1',
  'y1',
  'x2',
  'y2',
  'points',
  'pathlength',
  'transform',
  'transform-origin',
  'dx',
  'dy',
  'rotate',
  'fill',
  'fill-opacity',
  'fill-rule',
  'stroke',
  'stroke-width',
  'stroke-opacity',
  'stroke-linecap',
  'stroke-linejoin',
  'stroke-miterlimit',
  'stroke-dasharray',
  'stroke-dashoffset',
  'paint-order',
  'vector-effect',
  'shape-rendering',
  'color-interpolation',
  'color-interpolation-filters',
  'mix-blend-mode',
  'isolation',
  'gradientunits',
  'gradienttransform',
  'spreadmethod',
  'fx',
  'fy',
  'fr',
  'offset',
  'stop-color',
  'stop-opacity',
  'patternunits',
  'patterncontentunits',
  'patterntransform',
  'clip-path',
  'clip-rule',
  'clippathunits',
  'mask',
  'maskunits',
  'maskcontentunits',
  'mask-type',
  'marker-start',
  'marker-mid',
  'marker-end',
  'markerwidth',
  'markerheight',
  'markerunits',
  'refx',
  'refy',
  'orient',
  'filter',
  'filterunits',
  'primitiveunits',
  'stddeviation',
  'in',
  'in2',
  'result',
  'mode',
  'type',
  'values',
  'tablevalues',
  'slope',
  'intercept',
  'amplitude',
  'exponent',
  'operator',
  'k1',
  'k2',
  'k3',
  'k4',
  'flood-color',
  'flood-opacity',
  'edgemode',
  'color-rendering',
  'font-family',
  'font-size',
  'font-weight',
  'font-style',
  'font-stretch',
  'font-variant',
  'text-anchor',
  'dominant-baseline',
  'alignment-baseline',
  'baseline-shift',
  'letter-spacing',
  'word-spacing',
  'text-decoration',
  'textlength',
  'lengthadjust',
  'xml:space',
  'direction',
  'unicode-bidi',
  'writing-mode',
]);

/** Strict allowlist of safe static CSS properties permitted inside inline `style` attributes. */
const ALLOWED_STYLE_PROPS = new Set([
  'fill',
  'fill-opacity',
  'fill-rule',
  'stroke',
  'stroke-width',
  'stroke-opacity',
  'stroke-linecap',
  'stroke-linejoin',
  'stroke-miterlimit',
  'stroke-dasharray',
  'stroke-dashoffset',
  'opacity',
  'stop-color',
  'stop-opacity',
  'display',
  'visibility',
  'color',
  'clip-path',
  'clip-rule',
  'mask',
  'filter',
  'marker-start',
  'marker-mid',
  'marker-end',
  'paint-order',
  'mix-blend-mode',
  'isolation',
  'font-family',
  'font-size',
  'font-weight',
  'font-style',
  'text-anchor',
  'dominant-baseline',
  'letter-spacing',
  'word-spacing',
  'text-decoration',
  'transform',
  'transform-origin',
  'shape-rendering',
  'vector-effect',
  'flood-color',
  'flood-opacity',
]);

const SAFE_LOCAL_FRAGMENT_RE = /^#[-_a-zA-Z0-9:.]+$/;
const SAFE_LOCAL_URL_EXPR_RE = /^url\(#[-_a-zA-Z0-9:.]+\)$/i;

function hasOnlySafeLocalUrls(value: string): boolean {
  if (value.includes('\\')) return false;
  if (/image-set\s*\(|src\s*\(/i.test(value)) return false;
  const urlRe = /url\s*\(/gi;
  let match: RegExpExecArray | null;
  while ((match = urlRe.exec(value)) !== null) {
    const start = match.index;
    const close = value.indexOf(')', start + match[0].length);
    if (close === -1) return false;
    const compactExpr = value.slice(start, close + 1).replace(/[\u0000-\u0020]+/g, '');
    if (!SAFE_LOCAL_URL_EXPR_RE.test(compactExpr)) {
      return false;
    }
    urlRe.lastIndex = close + 1;
  }
  return true;
}

function hasDisallowedSchemeOrDirective(value: string): boolean {
  const compact = value.replace(/[\u0000-\u0020]+/g, '').toLowerCase();
  return (
    compact.includes('javascript:') ||
    compact.includes('vbscript:') ||
    compact.includes('data:') ||
    compact.includes('expression(') ||
    compact.includes('@import') ||
    compact.includes('behavior:') ||
    compact.includes('-moz-binding')
  );
}

function sanitizeInlineStyle(rawStyle: string): string | null {
  const withoutComments = rawStyle.replace(/\/\*[\s\S]*?\*\//g, '');
  if (withoutComments.includes('\\') || hasDisallowedSchemeOrDirective(withoutComments)) {
    return null;
  }
  const kept: string[] = [];
  for (const decl of withoutComments.split(';')) {
    const trimmed = decl.trim();
    if (!trimmed) continue;
    const colon = trimmed.indexOf(':');
    if (colon <= 0) continue;
    const prop = trimmed.slice(0, colon).trim().toLowerCase();
    const val = trimmed.slice(colon + 1).trim();
    if (!ALLOWED_STYLE_PROPS.has(prop) || !val) continue;
    if (hasDisallowedSchemeOrDirective(val) || !hasOnlySafeLocalUrls(val)) continue;
    kept.push(`${prop}:${val}`);
  }
  return kept.length > 0 ? kept.join(';') : null;
}

/**
 * Turns a mid-stream prefix into well-formed XML: drops the trailing incomplete tag
 * and closes every element that is still open, so a preview can show a layer while
 * its `<g>` is being written. The result still goes through full sanitization.
 */
function closePartialSvg(partial: string): string | null {
  const tagRe = /<!--[\s\S]*?-->|<(\/?)([\w:.-]+)(?:"[^"]*"|'[^']*'|[^"'<>])*>/g;
  const open: string[] = [];
  let end = 0;
  for (let match = tagRe.exec(partial); match; match = tagRe.exec(partial)) {
    const [tag, slash, name] = match;
    if (slash) {
      if (open.pop() !== name) return null;
    } else if (name && !tag.endsWith('/>')) {
      open.push(name);
    }
    end = tagRe.lastIndex;
  }
  if (end === 0) return null;
  return partial.slice(0, end) + open.reverse().map((name) => `</${name}>`).join('');
}

/**
 * Extracts `<svg>...</svg>` (supporting nested `<svg>` elements by matching from
 * the first `<svg\b` to the last `</svg>`, or closing an in-progress stream preview)
 * and enforces a strict static SVG allowlist before rendering untrusted model output
 * inside an isolated `<img src="blob:image/svg+xml">`.
 */
export function sanitizeSvgForSafePreview(rawText: string, allowPartialStream = false): {
  svg: string | null;
  xmlValid: boolean;
  error: string | null;
} {
  const startMatch = /<svg\b/i.exec(rawText);
  if (!startMatch) {
    return { svg: null, xmlValid: false, error: null };
  }
  const start = startMatch.index;
  const end = rawText.toLowerCase().lastIndexOf('</svg>');
  const hasClosing = end !== -1 && end > start;

  let candidate: string;
  if (hasClosing) {
    candidate = rawText.slice(start, end + '</svg>'.length);
  } else if (allowPartialStream) {
    const closed = closePartialSvg(rawText.slice(start));
    if (closed === null) return { svg: null, xmlValid: false, error: null };
    candidate = closed;
  } else {
    return { svg: null, xmlValid: false, error: 'Incomplete SVG (missing closing </svg>)' };
  }

  if (/<!\s*(DOCTYPE|ENTITY)\b/i.test(candidate)) {
    return { svg: null, xmlValid: false, error: 'Disallowed DOCTYPE/ENTITY declaration in SVG' };
  }

  const doc = new DOMParser().parseFromString(candidate, 'image/svg+xml');
  const parserErr = doc.querySelector('parsererror');
  const root = doc.documentElement;
  if (
    parserErr ||
    !root ||
    root.localName.toLowerCase() !== 'svg' ||
    (root.namespaceURI !== null && root.namespaceURI !== '' && root.namespaceURI !== SVG_NS)
  ) {
    return {
      svg: null,
      xmlValid: false,
      error: parserErr?.textContent?.trim().slice(0, 140) || 'Invalid SVG XML',
    };
  }

  const sanitizeElement = (el: Element): void => {
    // Strip disallowed child elements, foreign namespaces, comments, and processing instructions
    for (const node of Array.from(el.childNodes)) {
      if (node.nodeType === Node.ELEMENT_NODE) {
        const child = node as Element;
        const tagLower = child.localName.toLowerCase();
        const childNs = child.namespaceURI;
        const isSvgNs = childNs === null || childNs === '' || childNs === SVG_NS;
        if (!isSvgNs || !ALLOWED_SVG_TAGS.has(tagLower)) {
          child.remove();
          continue;
        }
        sanitizeElement(child);
      } else if (
        node.nodeType === Node.PROCESSING_INSTRUCTION_NODE ||
        node.nodeType === Node.COMMENT_NODE
      ) {
        node.parentNode?.removeChild(node);
      }
    }

    const tagLower = el.localName.toLowerCase();
    const isRoot = el === root;
    const normalizedHrefs: string[] = [];

    for (const attr of Array.from(el.attributes)) {
      const localName = attr.localName.toLowerCase();
      const fullName = attr.name.toLowerCase();
      const ns = attr.namespaceURI;

      // Always strip event handler attributes regardless of case or namespace
      if (localName.startsWith('on') || fullName.startsWith('on')) {
        el.removeAttributeNode(attr);
        continue;
      }

      // Restrict namespace declarations to standard SVG / XLink on root <svg>
      if (ns === XMLNS_NS || fullName === 'xmlns' || fullName.startsWith('xmlns:')) {
        const trimmedVal = attr.value.trim();
        if (isRoot && fullName === 'xmlns' && trimmedVal === SVG_NS) {
          continue;
        }
        el.removeAttributeNode(attr);
        continue;
      }

      // Strictly inspect href / src / XLink attributes (blocks custom prefix bypasses like x:href)
      if (localName === 'href' || localName === 'src' || ns === XLINK_NS) {
        const cleaned = attr.value.replace(/[\u0000-\u0020]+/g, '');
        el.removeAttributeNode(attr);
        if (
          localName === 'href' &&
          ALLOWED_HREF_TAGS.has(tagLower) &&
          SAFE_LOCAL_FRAGMENT_RE.test(cleaned)
        ) {
          normalizedHrefs.push(cleaned);
        }
        continue;
      }

      // Reject non-SVG attribute namespaces except xml:space
      if (ns && !(ns === XML_NS && localName === 'space')) {
        el.removeAttributeNode(attr);
        continue;
      }

      // Inline style sanitization
      if (localName === 'style') {
        const sanitizedStyle = sanitizeInlineStyle(attr.value);
        if (sanitizedStyle) {
          el.setAttribute('style', sanitizedStyle);
        } else {
          el.removeAttributeNode(attr);
        }
        continue;
      }

      const attrKey = ns === XML_NS ? `xml:${localName}` : localName;
      if (!ALLOWED_SVG_ATTRS.has(attrKey)) {
        el.removeAttributeNode(attr);
        continue;
      }

      if (hasDisallowedSchemeOrDirective(attr.value) || !hasOnlySafeLocalUrls(attr.value)) {
        el.removeAttributeNode(attr);
        continue;
      }
    }

    if (normalizedHrefs.length > 0) {
      el.setAttribute('href', normalizedHrefs[0]);
    }
  };

  sanitizeElement(root);

  // Ensure XML namespace so `image/svg+xml` Blob URLs render cleanly in <img>
  if (root.getAttribute('xmlns') !== SVG_NS) {
    root.setAttribute('xmlns', SVG_NS);
  }

  const sanitized = new XMLSerializer().serializeToString(root);
  return { svg: sanitized, xmlValid: hasClosing, error: null };
}
