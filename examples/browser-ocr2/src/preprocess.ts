/**
 * Model-specific image preprocessing for `deepseek-ai/DeepSeek-OCR-2`.
 *
 * Notice: this module contains ONLY image preprocessing and box geometry — zero
 * inference SDK or runtime wrapping. Call `@litert-lm/core` directly.
 */

export const OCR2_IMAGE_SIZE = 1024;

/** Box coordinates run from 0 to 999 on both axes. */
const BOX_COORDINATE_MAX = 999;

/** Where the source image sits on the square model canvas, in pixels. */
export interface LetterboxTransform {
  offsetX: number;
  offsetY: number;
  drawW: number;
  drawH: number;
  srcW: number;
  srcH: number;
}

/** `[x1, y1, x2, y2]` */
export type Box = readonly [number, number, number, number];

/** Rounds halves to even like Python, so that placement matches PIL's `ImageOps.pad`. */
function roundHalfEven(value: number): number {
  const floor = Math.floor(value);
  if (value - floor !== 0.5) return Math.round(value);
  return floor % 2 === 0 ? floor : floor + 1;
}

export function computeLetterbox(srcW: number, srcH: number): LetterboxTransform {
  const size = OCR2_IMAGE_SIZE;
  const drawW = srcW >= srcH ? size : Math.max(1, roundHalfEven((srcW / srcH) * size));
  const drawH = srcH >= srcW ? size : Math.max(1, roundHalfEven((srcH / srcW) * size));
  return {
    offsetX: roundHalfEven((size - drawW) / 2),
    offsetY: roundHalfEven((size - drawH) / 2),
    drawW,
    drawH,
    srcW,
    srcH,
  };
}

/**
 * Browser canvas version of upstream's global-view recipe:
 *   1. EXIF-oriented decode via `createImageBitmap`
 *   2. Composite transparency onto opaque white (#ffffff)
 *   3. Aspect-preserving letterbox onto 1024x1024 with neutral gray rgb(127, 127, 127)
 *   4. Encode a PNG Blob for `@litert-lm/core`'s `{ type: 'image', data: blob }` part
 */
export async function preprocessImageForOcr2(
  file: Blob,
): Promise<{ blob: Blob; transform: LetterboxTransform }> {
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  try {
    const canvas = document.createElement('canvas');
    canvas.width = OCR2_IMAGE_SIZE;
    canvas.height = OCR2_IMAGE_SIZE;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Unable to acquire 2D canvas context');

    const transform = computeLetterbox(bitmap.width, bitmap.height);
    const { offsetX, offsetY, drawW, drawH } = transform;

    ctx.fillStyle = 'rgb(127, 127, 127)';
    ctx.fillRect(0, 0, OCR2_IMAGE_SIZE, OCR2_IMAGE_SIZE);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(offsetX, offsetY, drawW, drawH);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, offsetX, offsetY, drawW, drawH);

    const blob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (png) => (png ? resolve(png) : reject(new Error('Canvas PNG encoding failed'))),
        'image/png',
      );
    });
    return { blob, transform };
  } finally {
    bitmap.close();
  }
}

/**
 * Converts a `<|det|>` box to source image pixels.
 *
 * The model sees a letterboxed canvas, but it was trained to answer in the frame
 * of the original image, without the padding. Upstream's `draw_bounding_boxes`
 * scales by the original width and height too. Undoing the letterbox here would
 * push boxes on non-square pages off the page.
 */
export function boxToSourcePixels(
  box: Box,
  { srcW, srcH }: Pick<LetterboxTransform, 'srcW' | 'srcH'>,
): Box {
  const scale = (value: number, size: number): number =>
    (Math.min(BOX_COORDINATE_MAX, Math.max(0, value)) / BOX_COORDINATE_MAX) * size;
  const [x1, y1, x2, y2] = box;
  return [scale(x1, srcW), scale(y1, srcH), scale(x2, srcW), scale(y2, srcH)];
}
