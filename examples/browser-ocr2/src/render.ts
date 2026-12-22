/**
 * Safe renderer for untrusted DeepSeek-OCR-2 output.
 *
 * The output is Markdown with embedded HTML tables. Nothing here assigns model
 * output to `innerHTML`: every element is made with `document.createElement`
 * from a fixed list of tags, all text goes in as text nodes, and the only
 * attributes that survive are integer `colspan` and `rowspan`. HTML tables are
 * parsed into an inert `DOMParser` document, which runs no scripts and loads no
 * resources, and then rebuilt from the allowlist rather than cleaned in place.
 * Links and images are reduced to their text, so output can't trigger requests.
 */

import type { Segment } from './grounding';

/** Tags that may be rebuilt from an HTML table. */
const ALLOWED_TABLE_TAGS = new Set([
  'table', 'caption', 'thead', 'tbody', 'tfoot', 'tr', 'th', 'td',
  'br', 'p', 'b', 'strong', 'i', 'em', 'u', 'sub', 'sup', 'code',
]);

/** Tags removed along with everything inside them. Other unknown tags keep their text. */
const DROPPED_TAGS = new Set([
  'script', 'style', 'iframe', 'object', 'embed', 'applet', 'template', 'noscript', 'noembed',
  'noframes', 'frame', 'frameset', 'svg', 'math', 'meta', 'link', 'base', 'title', 'head',
  'img', 'picture', 'audio', 'video', 'source', 'track', 'canvas', 'textarea', 'select', 'input',
]);

const HTML_NS = 'http://www.w3.org/1999/xhtml';
const MAX_SPAN = 100;

function create<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className = '',
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (className) el.className = className;
  return el;
}

// ---------------------------------------------------------------------------
// Inline Markdown
// ---------------------------------------------------------------------------

/**
 * Alternatives, in order: code span, inline math, bold, italic, image, link,
 * attribute-free formatting tag, line break. `*` needs a word boundary outside
 * and no space inside, so that formulas like `x1 * cos(a) - x2*y` stay as they are.
 */
const INLINE =
  /`([^`\n]+)`|\\\(((?:(?!\\[()])[\s\S])+)\\\)|\*\*(?=\S)((?:(?!\*\*)[\s\S])+)(?<=\S)\*\*|(?<![\w*])\*(?=[^\s*])([^*\n]+)(?<=\S)\*(?![\w*])|!\[([^\]\n]*)\]\([^)\n]*\)|\[([^\]\n]+)\]\((?:[a-z][a-z0-9+.-]*:|\/|#|www\.)[^)\n]*\)|<(b|strong|i|em|u|sub|sup)>([^<]*)<\/\7>|<br\s*\/?>/gi;

function appendInline(parent: Node, text: string): void {
  let last = 0;
  for (const match of text.matchAll(INLINE)) {
    parent.appendChild(document.createTextNode(text.slice(last, match.index)));
    last = match.index + match[0].length;
    const [, code, math, bold, italic, imageAlt, linkText, tag, tagText] = match;
    if (code !== undefined) {
      parent.appendChild(create('code')).textContent = code;
    } else if (math !== undefined) {
      parent.appendChild(create('span', 'math')).textContent = math.trim();
    } else if (bold !== undefined) {
      appendInline(parent.appendChild(create('strong')), bold);
    } else if (italic !== undefined) {
      appendInline(parent.appendChild(create('em')), italic);
    } else if (imageAlt !== undefined) {
      parent.appendChild(document.createTextNode(imageAlt ? `[image: ${imageAlt}]` : '[image]'));
    } else if (linkText !== undefined) {
      parent.appendChild(document.createTextNode(linkText));
    } else if (tag !== undefined) {
      const el = create(tag.toLowerCase() as 'b' | 'strong' | 'i' | 'em' | 'u' | 'sub' | 'sup');
      parent.appendChild(el).textContent = tagText;
    } else {
      parent.appendChild(create('br'));
    }
  }
  parent.appendChild(document.createTextNode(text.slice(last)));
}

// ---------------------------------------------------------------------------
// HTML tables
// ---------------------------------------------------------------------------

function copyAllowedNodes(from: Node, to: Node): void {
  for (const node of Array.from(from.childNodes)) {
    if (node.nodeType === Node.TEXT_NODE) {
      // Whitespace between rows and cells is layout, not content.
      const text = node.nodeValue ?? '';
      if (text.trim() || /^(?:td|th|caption|p)$/i.test(from.nodeName)) appendInline(to, text);
      continue;
    }
    if (node.nodeType !== Node.ELEMENT_NODE) continue;
    const source = node as Element;
    const tag = source.localName;
    if (source.namespaceURI !== HTML_NS || DROPPED_TAGS.has(tag)) continue;
    if (!ALLOWED_TABLE_TAGS.has(tag)) {
      copyAllowedNodes(source, to);
      continue;
    }
    const el = document.createElement(tag);
    if (tag === 'td' || tag === 'th') {
      for (const name of ['colspan', 'rowspan']) {
        const value = source.getAttribute(name)?.trim() ?? '';
        if (!/^\d{1,3}$/.test(value)) continue;
        const span = Math.min(MAX_SPAN, Number(value));
        if (span > 1) el.setAttribute(name, String(span));
      }
    }
    copyAllowedNodes(source, el);
    to.appendChild(el);
  }
}

function renderHtmlTable(html: string): HTMLElement {
  const parsed = new DOMParser().parseFromString(html, 'text/html');
  const wrapper = create('div', 'table-scroll');
  wrapper.tabIndex = 0;
  copyAllowedNodes(parsed.body, wrapper);
  return wrapper;
}

const splitPipeRow = (line: string): string[] =>
  line.trim().replace(/^\||\|$/g, '').split('|').map((cell) => cell.trim());

function renderPipeTable(rows: string[]): HTMLElement {
  const wrapper = create('div', 'table-scroll');
  wrapper.tabIndex = 0;
  const table = wrapper.appendChild(create('table'));
  const head = table.appendChild(create('thead'));
  const body = table.appendChild(create('tbody'));
  rows.forEach((row, i) => {
    const tr = (i === 0 ? head : body).appendChild(create('tr'));
    for (const cell of splitPipeRow(row)) {
      appendInline(tr.appendChild(create(i === 0 ? 'th' : 'td')), cell);
    }
  });
  return wrapper;
}

// ---------------------------------------------------------------------------
// Block Markdown
// ---------------------------------------------------------------------------

const FENCE = /^\s{0,3}(`{3,}|~{3,})\s*([\w+#.-]*)\s*$/;
const HEADING = /^\s{0,3}(#{1,6})\s+(.*?)(?:\s+#+)?\s*$/;
const LIST_ITEM = /^(\s*)(?:[-*+•]|(\d{1,9})[.)])\s+(\S.*)$/;
const RULE = /^\s{0,3}(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})$/;
const PIPE_DELIMITER = /^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?\s*$/;
const TABLE_OPEN = /<table\b/i;
const MATH_OPEN = /^\s*(\\\[|\$\$)/;
/** Lines that end a list item instead of continuing it. */
const BLOCK_START = [LIST_ITEM, FENCE, HEADING, TABLE_OPEN, MATH_OPEN];

/** Returns the end offset of the table starting at `text[0]`, allowing nested tables. */
function findTableEnd(text: string): number {
  let depth = 0;
  for (const match of text.matchAll(/<(\/?)table\b[^>]*>?/gi)) {
    depth += match[1] ? -1 : 1;
    if (depth <= 0) return match.index + match[0].length;
  }
  return text.length;
}

function renderBlocks(parent: HTMLElement, content: string, isHeading: boolean): void {
  const lines = content.replace(/\r\n?/g, '\n').split('\n');
  let paragraph: string[] = [];

  const flush = (): void => {
    const text = paragraph.join('\n').replace(/^\n+|\s+$/g, '');
    paragraph = [];
    if (!text) return;
    const centered = /^\s*<center>([\s\S]*?)(?:<\/center>)?\s*$/i.exec(text);
    const p = create('p', centered ? 'centered' : '');
    appendInline(p, centered ? centered[1] : text);
    parent.append(p);
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line.trim()) {
      flush();
      continue;
    }

    const fence = FENCE.exec(line);
    if (fence) {
      flush();
      const code: string[] = [];
      const isClosing = (l: string): boolean => {
        const close = FENCE.exec(l);
        return close !== null && !close[2] && close[1].startsWith(fence[1]);
      };
      while (++i < lines.length && !isClosing(lines[i])) code.push(lines[i]);
      const pre = create('pre');
      pre.tabIndex = 0;
      pre.appendChild(create('code')).textContent = code.join('\n');
      parent.append(pre);
      continue;
    }

    const tableStart = line.search(TABLE_OPEN);
    if (tableStart !== -1) {
      if (tableStart > 0) paragraph.push(line.slice(0, tableStart));
      flush();
      const rest = [line.slice(tableStart), ...lines.slice(i + 1)].join('\n');
      const end = findTableEnd(rest);
      parent.append(renderHtmlTable(rest.slice(0, end)));
      // Continue with whatever follows </table>, which may be on the same line.
      lines.splice(i + 1, Infinity, ...rest.slice(end).split('\n'));
      continue;
    }

    const math = MATH_OPEN.exec(line);
    if (math) {
      flush();
      const close = math[1] === '$$' ? '$$' : '\\]';
      let body = line.slice(math[0].length);
      while (!body.includes(close) && lines[i + 1]?.trim()) body += `\n${lines[++i]}`;
      const end = body.indexOf(close);
      parent.appendChild(create('div', 'math math-block')).textContent = (
        end === -1 ? body : body.slice(0, end)
      ).trim();
      if (end !== -1 && body.slice(end + close.length).trim()) {
        paragraph.push(body.slice(end + close.length));
      }
      continue;
    }

    const heading = HEADING.exec(line);
    if (heading) {
      flush();
      let text = heading[2];
      // A title that wraps on the page also wraps in the output.
      while (isHeading && lines[i + 1]?.trim()) text += ` ${lines[++i].trim()}`;
      const level = heading[1].length;
      // The page itself uses h1 and h2, so the document starts at h3.
      const el = create(`h${Math.min(6, level + 2)}` as 'h3' | 'h4' | 'h5' | 'h6', `md-h${level}`);
      appendInline(el, text);
      parent.append(el);
      continue;
    }

    if (RULE.test(line)) {
      flush();
      parent.append(create('hr'));
      continue;
    }

    if (line.includes('|') && PIPE_DELIMITER.test(lines[i + 1] ?? '')) {
      flush();
      const rows = [line];
      i++;
      while (lines[i + 1]?.includes('|')) rows.push(lines[++i]);
      parent.append(renderPipeTable(rows));
      continue;
    }

    let item = LIST_ITEM.exec(line);
    if (item) {
      flush();
      const ordered = item[2] !== undefined;
      const list = create(ordered ? 'ol' : 'ul');
      while (item) {
        let text = item[3];
        while (lines[i + 1]?.trim() && !BLOCK_START.some((re) => re.test(lines[i + 1]))) {
          text += `\n${lines[++i].trim()}`;
        }
        const li = create('li');
        if (ordered) li.value = Number(item[2]);
        li.dataset.depth = String(Math.min(3, Math.floor(item[1].length / 2)));
        appendInline(li, text);
        list.append(li);
        item = LIST_ITEM.exec(lines[i + 1] ?? '');
        if (item && (item[2] !== undefined) !== ordered) item = null;
        if (item) i++;
      }
      parent.append(list);
      continue;
    }

    if (/^\s{0,3}>/.test(line)) {
      flush();
      const quoted = [line];
      while (/^\s{0,3}>/.test(lines[i + 1] ?? '')) quoted.push(lines[++i]);
      const quote = parent.appendChild(create('blockquote'));
      appendInline(
        quote.appendChild(create('p')),
        quoted.map((l) => l.replace(/^\s{0,3}>\s?/, '')).join('\n'),
      );
      continue;
    }

    paragraph.push(line);
  }
  flush();
}

/** Renders parsed output. Each segment becomes one `<section>`, in the same order. */
export function renderSegments(segments: readonly Segment[]): HTMLElement[] {
  return segments.map(({ region, content, isLine }) => {
    const section = create('section', isLine ? 'block line' : 'block');
    // A transcribed line is plain text, so a leading "#" or "-" is not markup.
    if (isLine) section.appendChild(create('p')).textContent = content;
    else renderBlocks(section, content, region?.kind === 'title');
    if (region?.kind === 'figure' && !section.childNodes.length) {
      section.appendChild(create('p', 'placeholder')).textContent =
        'Figure (shown in the Layout tab)';
    }
    return section;
  });
}

// ---------------------------------------------------------------------------
// Plain text
// ---------------------------------------------------------------------------

function textOf(node: Node): string {
  if (node.nodeName === 'BR') return '\n';
  if (node.nodeType === Node.TEXT_NODE) return node.nodeValue ?? '';
  return Array.from(node.childNodes, textOf).join('');
}

const cellText = (cell: Node): string => textOf(cell).replace(/\s+/g, ' ').trim();

function tableText(table: HTMLTableElement): string {
  const rows = Array.from(table.rows, (row) => Array.from(row.cells, cellText).join('\t'));
  return [table.caption ? cellText(table.caption) : '', ...rows].filter(Boolean).join('\n');
}

function blockText(el: Element): string {
  if (el.classList.contains('placeholder')) return '';
  if (el.classList.contains('table-scroll')) {
    return Array.from(el.childNodes, (node) =>
      node instanceof HTMLTableElement ? tableText(node) : textOf(node).trim(),
    )
      .filter(Boolean)
      .join('\n');
  }
  if (el instanceof HTMLOListElement || el instanceof HTMLUListElement) {
    return Array.from(el.children, (li) => {
      const marker = el instanceof HTMLOListElement ? `${(li as HTMLLIElement).value}.` : '-';
      return `${marker} ${textOf(li)}`;
    }).join('\n');
  }
  return textOf(el);
}

/** Text of rendered output: tabs between cells, and list numbers kept. */
export function toPlainText(sections: readonly HTMLElement[]): string {
  let plainText = '';
  for (const section of sections) {
    const separator = section.classList.contains('line') ? '\n' : '\n\n';
    for (const text of Array.from(section.children, blockText)) {
      if (text.trim()) plainText += `${plainText && separator}${text}`;
    }
  }
  return plainText;
}
