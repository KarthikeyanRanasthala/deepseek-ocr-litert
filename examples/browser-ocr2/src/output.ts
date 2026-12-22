/** The Rendered, Layout, and Raw views of one OCR result. */

import { parseGroundedOutput, type Region, type Segment, toMarkdown } from './grounding';
import { type Box, boxToSourcePixels } from './preprocess';
import { renderSegments, toPlainText } from './render';

export interface OutputSummary {
  segments: Segment[];
  /** Total boxes, which can exceed the number of regions. */
  boxes: number;
  markdown: string;
  plainText: string;
}

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id}`);
  return el as T;
}

const renderedEl = byId('rendered');
const renderedEmpty = byId('renderedEmpty');
const layoutEl = byId('layout');
const layoutEmpty = byId('layoutEmpty');
const pageEl = byId('page');
const pageImage = byId<HTMLImageElement>('pageImage');
const boxesEl = byId('boxes');
const regionsEl = byId('regions');
const rawEl = byId('rawOutput');

const RENDERED_HINT = renderedEmpty.textContent ?? '';
const LAYOUT_HINT = layoutEmpty.textContent ?? '';

let pageSize = { srcW: 1, srcH: 1 };
let pinnedRegion: string | null = null;

// ---------------------------------------------------------------------------
// Layout view
// ---------------------------------------------------------------------------

/** Highlights one region in the page and the list, or none. */
function highlightRegion(id: string | null): void {
  boxesEl.classList.toggle('has-active', id !== null);
  for (const el of layoutEl.querySelectorAll<HTMLElement>('[data-region]')) {
    el.classList.toggle('active', el.dataset.region === id);
    if (el instanceof HTMLButtonElement) {
      el.setAttribute('aria-pressed', String(el.dataset.region === pinnedRegion));
    }
  }
}

const regionIdOf = (event: Event): string | null =>
  (event.target as Element).closest<HTMLElement>('[data-region]')?.dataset.region ?? null;

for (const container of [boxesEl, regionsEl]) {
  container.addEventListener('pointerover', (event) => {
    if (event.pointerType === 'mouse') highlightRegion(regionIdOf(event) ?? pinnedRegion);
  });
  container.addEventListener('pointerleave', () => highlightRegion(pinnedRegion));
  container.addEventListener('click', (event) => {
    const id = regionIdOf(event);
    if (id === null) return;
    pinnedRegion = pinnedRegion === id ? null : id;
    highlightRegion(pinnedRegion);
    if (pinnedRegion !== null && container === boxesEl) {
      // Scrolls only the list, never the page or an embedding frame.
      const row = regionsEl.querySelector<HTMLElement>(`button[data-region="${id}"]`);
      if (row) regionsEl.scrollTop = row.offsetTop - regionsEl.offsetTop;
    }
  });
}

function createBox(region: Region, box: Box, id: string): HTMLElement {
  const [x1, y1, x2, y2] = boxToSourcePixels(box, pageSize);
  const el = document.createElement('div');
  el.className = 'box';
  el.dataset.region = id;
  el.dataset.kind = region.kind;
  el.style.left = `${(x1 / pageSize.srcW) * 100}%`;
  el.style.top = `${(y1 / pageSize.srcH) * 100}%`;
  el.style.width = `${((x2 - x1) / pageSize.srcW) * 100}%`;
  el.style.height = `${((y2 - y1) / pageSize.srcH) * 100}%`;
  const label = document.createElement('span');
  label.className = 'box-label';
  const number = document.createElement('b');
  number.textContent = id;
  const type = document.createElement('span');
  type.className = 'box-type';
  type.textContent = region.type;
  label.append(number, type);
  el.append(label);
  return el;
}

function createRegionRow(region: Region, text: string, id: string): HTMLElement {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'region';
  button.dataset.region = id;
  button.dataset.kind = region.kind;
  button.setAttribute('aria-pressed', 'false');
  const head = document.createElement('span');
  head.className = 'region-head';
  const number = document.createElement('b');
  number.className = 'region-number';
  number.textContent = id;
  const type = document.createElement('span');
  type.className = 'region-type';
  type.textContent = region.type;
  const position = document.createElement('span');
  position.className = 'note num';
  position.textContent = region.boxes
    .map((box) => boxToSourcePixels(box, pageSize).map(Math.round).join(', '))
    .join(' · ');
  position.title = 'Left, top, right, bottom in image pixels';
  head.append(number, type, position);
  button.append(head);
  if (text) {
    const snippet = document.createElement('span');
    snippet.className = 'region-text';
    snippet.textContent = text;
    button.append(snippet);
  }
  const item = document.createElement('li');
  item.append(button);
  return item;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/** Clears every view and sets the page that the next output belongs to. */
export function resetOutput(page: Blob | null): void {
  const previous = pageImage.src;
  if (page) pageImage.src = URL.createObjectURL(page);
  else pageImage.removeAttribute('src');
  if (previous.startsWith('blob:')) URL.revokeObjectURL(previous);
  pinnedRegion = null;
  renderedEl.replaceChildren();
  renderedEmpty.textContent = RENDERED_HINT;
  renderedEmpty.hidden = false;
  boxesEl.replaceChildren();
  regionsEl.replaceChildren();
  rawEl.textContent = '';
  layoutEmpty.textContent = LAYOUT_HINT;
  layoutEmpty.hidden = false;
  layoutEl.hidden = true;
}

/** Sets the original image size, after EXIF rotation, that boxes are drawn against. */
export function setPageSize(size: { srcW: number; srcH: number }): void {
  pageSize = size;
  pageEl.style.setProperty('--ratio', String(size.srcW / size.srcH));
}

/** Shows raw model output in all three views. Set `partial` while it is streaming. */
export function showOutput(raw: string, partial = false): OutputSummary {
  const segments = parseGroundedOutput(raw, partial);
  const sections = renderSegments(segments);
  rawEl.textContent = raw;
  const filled = sections.filter((section) => section.childNodes.length > 0);
  renderedEl.replaceChildren(...filled);
  renderedEmpty.hidden = filled.length > 0;

  const boxes: HTMLElement[] = [];
  const rows: HTMLElement[] = [];
  segments.forEach(({ region }, i) => {
    if (!region?.boxes.length) return;
    const id = String(rows.length + 1);
    boxes.push(...region.boxes.map((box) => createBox(region, box, id)));
    rows.push(createRegionRow(region, toPlainText([sections[i]]), id));
  });
  // Larger boxes go first, so that a box nested in another one stays clickable.
  const area = (el: HTMLElement): number => parseFloat(el.style.width) * parseFloat(el.style.height);
  boxesEl.replaceChildren(...boxes.sort((a, b) => area(b) - area(a)));
  const { scrollTop } = regionsEl;
  regionsEl.replaceChildren(...rows);
  regionsEl.scrollTop = scrollTop;
  highlightRegion(pinnedRegion);

  layoutEl.hidden = rows.length === 0;
  layoutEmpty.hidden = rows.length > 0;
  if (!partial) {
    if (rows.length > 0) {
      renderedEmpty.textContent = 'This output has boxes but no text. Open the Layout tab to see them.';
    }
    layoutEmpty.textContent =
      'This output has no boxes. Use a prompt that returns them, such as Document to Markdown.';
  }
  return {
    segments,
    boxes: boxes.length,
    markdown: toMarkdown(segments),
    plainText: toPlainText(sections),
  };
}

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------

const tabs = Array.from(document.querySelectorAll<HTMLButtonElement>('[role="tab"]'));

function selectTab(tab: HTMLButtonElement): void {
  for (const other of tabs) {
    const selected = other === tab;
    other.setAttribute('aria-selected', String(selected));
    other.tabIndex = selected ? 0 : -1;
    byId(other.getAttribute('aria-controls') ?? '').hidden = !selected;
  }
}

tabs.forEach((tab, i) => {
  tab.addEventListener('click', () => selectTab(tab));
  tab.addEventListener('keydown', (event) => {
    const step = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0;
    if (!step) return;
    event.preventDefault();
    const next = tabs[(i + step + tabs.length) % tabs.length];
    selectTab(next);
    next.focus();
  });
});
