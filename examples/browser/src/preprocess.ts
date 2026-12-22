/**
 * Model-specific preprocessing & safe untrusted SVG rendering utilities for
 * `baidu/Unlimited-SVG` in browsers.
 *
 * Notice: This module contains ONLY image preprocessing and SVG sanitization —
 * zero inference SDK or runtime wrapping. Call `@litert-lm/core` directly.
 */

export const UNLIMITED_SVG_IMAGE_SIZE = 2048;
export const UNLIMITED_SVG_PROMPT = '<image_soft_token> SVG:';

/**
 * Reproduces Baidu Unlimited-SVG's exact 2048x2048 global-view preprocessing:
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

const DISALLOWED_TAGS = new Set([
  'script',
  'foreignobject',
  'iframe',
  'object',
  'embed',
  'audio',
  'video',
  'a',
  'animate',
  'set',
  'handler',
]);

/**
 * Extracts `<svg>...</svg>` (or closes an in-progress stream preview safely) and
 * strips active scripting / external resource vectors before rendering untrusted
 * model output inside an isolated `<img>` blob URL (which browsers additionally
 * forbid from running scripts or loading subresources).
 */
export function sanitizeSvgForSafePreview(rawText: string, allowPartialStream = false): {
  svg: string | null;
  xmlValid: boolean;
  error: string | null;
} {
  const start = rawText.indexOf('<svg');
  if (start === -1) {
    return { svg: null, xmlValid: false, error: null };
  }
  const end = rawText.indexOf('</svg>', start);
  let candidate: string;
  if (end !== -1) {
    candidate = rawText.slice(start, end + '</svg>'.length);
  } else if (allowPartialStream) {
    // Best-effort safe preview during streaming by trimming trailing incomplete tag
    const partial = rawText.slice(start);
    const lastClose = partial.lastIndexOf('>');
    if (lastClose === -1) return { svg: null, xmlValid: false, error: null };
    candidate = partial.slice(0, lastClose + 1) + '</svg>';
  } else {
    return { svg: null, xmlValid: false, error: 'Incomplete SVG (missing closing </svg>)' };
  }

  const doc = new DOMParser().parseFromString(candidate, 'image/svg+xml');
  const parserErr = doc.querySelector('parsererror');
  if (parserErr || !doc.documentElement || doc.documentElement.localName.toLowerCase() !== 'svg') {
    return {
      svg: null,
      xmlValid: false,
      error: parserErr?.textContent?.trim().slice(0, 140) || 'Invalid SVG XML',
    };
  }

  // Ensure XML namespace so `image/svg+xml` Blob URLs render cleanly in <img>
  if (!doc.documentElement.getAttribute('xmlns')) {
    doc.documentElement.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  }

  // Strip dangerous elements & attributes recursively
  const walk = (el: Element): void => {
    for (const child of Array.from(el.children)) {
      if (DISALLOWED_TAGS.has(child.localName.toLowerCase())) {
        child.remove();
        continue;
      }
      walk(child);
    }
    for (const attr of Array.from(el.attributes)) {
      const name = attr.name.toLowerCase();
      const val = attr.value.trim().toLowerCase();
      if (name.startsWith('on')) {
        el.removeAttribute(attr.name);
        continue;
      }
      if (
        (name === 'href' || name === 'xlink:href' || name === 'src') &&
        !val.startsWith('#')
      ) {
        // Allow only local `#id` fragment references (gradients/clips/defs)
        el.removeAttribute(attr.name);
        continue;
      }
      if (val.includes('javascript:') || val.includes('data:text/html')) {
        el.removeAttribute(attr.name);
      }
    }
  };
  walk(doc.documentElement);

  const sanitized = new XMLSerializer().serializeToString(doc.documentElement);
  return { svg: sanitized, xmlValid: end !== -1, error: null };
}
