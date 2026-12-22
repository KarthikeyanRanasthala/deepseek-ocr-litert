/**
 * Parser for DeepSeek-OCR-2 grounded output, a sequence of
 * `<|ref|>type<|/ref|><|det|>[[x1, y1, x2, y2], ...]<|/det|>` tags, each followed
 * by the content of that block. The "OCR this image" prompt instead writes
 * `<|ref|>the text itself<|/ref|>` with nothing after the box. Everything here is untrusted model output:
 * coordinates are read as plain numbers and never evaluated.
 */

import type { Box } from './preprocess';

export type RegionKind = 'title' | 'text' | 'table' | 'figure' | 'caption' | 'formula' | 'other';

export interface Region {
  /** The model's own block type, such as `sub_title`. Display it only as text. */
  type: string;
  /** Safe to use in attributes and selectors. */
  kind: RegionKind;
  /** Normalized to 0..999 on each axis. */
  boxes: Box[];
}

export interface Segment {
  /** Null for output outside any grounded block. */
  region: Region | null;
  content: string;
  /** One line of text from a line-by-line transcription, rather than a whole block. */
  isLine: boolean;
}

const KIND_BY_TYPE: Readonly<Record<string, RegionKind>> = {
  title: 'title',
  sub_title: 'title',
  text: 'text',
  list: 'text',
  reference: 'text',
  code: 'text',
  table: 'table',
  image: 'figure',
  figure: 'figure',
  chart: 'figure',
  image_caption: 'caption',
  figure_title: 'caption',
  figure_caption: 'caption',
  table_caption: 'caption',
  table_title: 'caption',
  table_footnote: 'caption',
  equation: 'formula',
  formula: 'formula',
  header: 'other',
  footer: 'other',
  footnote: 'other',
  page_number: 'other',
  aside_text: 'other',
};

const GROUNDED_TAG = /<\|ref\|>((?:(?!<\|)[\s\S])*)<\|\/ref\|>\s*<\|det\|>((?:(?!<\|)[\s\S])*)<\|\/det\|>/g;
const COORDINATES = /\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]/g;
const STRAY_TAG = /<\|\/?(?:ref|det|grounding)\|>/g;
/** A box list that was cut off by the token limit. */
const UNFINISHED_BOXES = /<\|ref\|>[^<]*<\|\/ref\|>\s*<\|det\|>[^<]*$/;
/** Any tag that is still being streamed. */
const UNFINISHED_TAG = /(?:<\|ref\|>[^<]*(?:<\|\/ref\|>\s*(?:<\|det\|>[^<]*)?)?)?(?:<(?:\|[/a-z]*\|?)?)?$/;

function parseBoxes(text: string): Box[] {
  const boxes: Box[] = [];
  for (const match of text.matchAll(COORDINATES)) {
    const [x1, y1, x2, y2] = match.slice(1, 5).map((n) => Math.min(999, Number(n)));
    const box: Box = [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)];
    if (box[2] > box[0] && box[3] > box[1]) boxes.push(box);
  }
  return boxes;
}

/** Splits raw output into blocks. Set `partial` while streaming to hide a half-written tag. */
export function parseGroundedOutput(raw: string, partial = false): Segment[] {
  const text = raw.replace(partial ? UNFINISHED_TAG : UNFINISHED_BOXES, '');
  const tags = [...text.matchAll(GROUNDED_TAG)];
  const segments: Segment[] = [];

  const leading = text.slice(0, tags[0]?.index ?? text.length).replace(STRAY_TAG, '');
  if (leading.trim()) segments.push({ region: null, content: leading, isLine: false });

  const blocks = tags.map((tag, i) => ({
    label: tag[1].trim(),
    boxes: parseBoxes(tag[2]),
    content: text
      .slice(tag.index + tag[0].length, tags[i + 1]?.index ?? text.length)
      .replace(STRAY_TAG, ''),
  }));
  const isType = (label: string): boolean => Object.hasOwn(KIND_BY_TYPE, label);
  // Decided for the output as a whole: a transcribed line can happen to read "table".
  const isTranscription =
    blocks.every(({ content }) => !content.trim()) && blocks.some(({ label }) => !isType(label));
  for (const { label, boxes, content } of blocks) {
    const region: Region = isTranscription
      ? { type: 'text', kind: 'text', boxes }
      : { type: label || 'text', kind: isType(label) ? KIND_BY_TYPE[label] : 'other', boxes };
    segments.push({
      region,
      content: isTranscription ? label : content,
      isLine: isTranscription,
    });
  }
  return segments;
}

/** Joins the block contents back into Markdown, without the grounding tags. */
export function toMarkdown(segments: readonly Segment[]): string {
  let markdown = '';
  for (const { content, isLine } of segments) {
    const text = content.replace(/^\s*\n/, '').trimEnd();
    if (text.trim()) markdown += `${markdown && (isLine ? '\n' : '\n\n')}${text}`;
  }
  return markdown;
}
