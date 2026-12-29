/**
 * The interactive Layers panel: lists the named layers of the current SVG and
 * drives spotlight, solo, visibility, and layer-by-layer build playback.
 *
 * Model output reaches this DOM only as text (`textContent`) and as parsed colors
 * (`style.backgroundColor`). The SVG itself is handed back through `hooks.show`,
 * which renders it as an isolated `<img>` blob.
 */

import {
  exportVisibleSvg,
  extractSvgLayers,
  isLayerVisible,
  renderLayerPreviewSvg,
  type SvgLayerInfo,
} from './layers';

export interface LayersPanelHooks {
  /** Shows a filtered copy of the SVG; `fade` eases it in over the previous frame. */
  show(svg: string, fade: boolean): void;
  /** Runs when layers become filtered or unfiltered. */
  onFilterChange(): void;
  copyText(text: string): Promise<boolean>;
}

export interface LayersPanel {
  /** Clears everything and waits for the first layer of a new SVG. */
  begin(): void;
  /** Takes the latest sanitized SVG, partial or final. */
  update(sanitizedSvg: string): void;
  /** Ends streaming. Playback needs a `complete` SVG. */
  finish(complete: boolean): void;
  stopBuild(): void;
  isFiltered(): boolean;
  /** Returns the SVG without its hidden layers. */
  visibleSvg(sanitizedSvg: string): string;
}

interface Row {
  root: HTMLElement;
  main: HTMLButtonElement;
  swatches: HTMLElement;
  name: HTMLElement;
  detail: HTMLElement;
  copy: HTMLButtonElement;
  solo: HTMLButtonElement;
  eye: HTMLButtonElement;
  segment: HTMLElement;
}

const STEP_MS = 550;
const COPY_FEEDBACK_MS = 1200;

function find<T extends HTMLElement>(root: ParentNode, selector: string): T {
  const el = root.querySelector<T>(selector);
  if (!el) throw new Error(`Missing ${selector}`);
  return el;
}

function setText(el: HTMLElement, text: string): void {
  if (el.textContent !== text) el.textContent = text;
}

export function createLayersPanel(hooks: LayersPanelHooks): LayersPanel {
  const panel = find(document, '#layersPanel');
  const countPill = find(panel, '#layersCount');
  const playBtn = find<HTMLButtonElement>(panel, '#playBuildBtn');
  const playLabel = find(playBtn, 'span');
  const showAllBtn = find<HTMLButtonElement>(panel, '#showAllLayersBtn');
  const scrubber = find(panel, '#buildScrubber');
  const segments = find(panel, '#buildSegments');
  const scrubInput = find<HTMLInputElement>(panel, '#buildStep');
  const stepLabel = find(panel, '#buildStepLabel');
  const list = find(panel, '#layersList');
  const template = find<HTMLTemplateElement>(panel, '#layerTemplate');
  const layerTag = find(document, '#layerTag');
  panel.style.setProperty('--step-ms', `${STEP_MS}ms`);

  let svg: string | null = null;
  let layers: SvgLayerInfo[] = [];
  let rows: Row[] = [];
  let phase: 'empty' | 'streaming' | 'partial' | 'complete' = 'empty';
  let solo: number | null = null;
  let highlight: number | null = null;
  let buildStep: number | null = null;
  let playTimer: number | null = null;
  let copied: { index: number; ok: boolean; timer: number } | null = null;
  let shownSvg: string | null = null;
  const hidden = new Set<number>();

  const isFiltered = (): boolean => solo !== null || hidden.size > 0;

  // -------------------------------------------------------------------------
  // Rendering
  // -------------------------------------------------------------------------

  function renderCanvas(fade = false): void {
    // Hovering while a build plays would fight with the animation.
    const spotlight = playTimer === null ? highlight : null;
    const named = spotlight ?? buildStep ?? solo;
    layerTag.hidden = named === null || !layers[named];
    if (named !== null) setText(layerTag, layers[named]?.label ?? '');

    if (!svg) return;
    const next = renderLayerPreviewSvg(svg, { hidden, solo, highlight: spotlight, buildStep });
    if (next === shownSvg) return;
    shownSvg = next;
    hooks.show(next, fade);
  }

  function renderRow(row: Row, layer: SvgLayerInfo): void {
    const { index, label, swatches } = layer;
    const building = buildStep !== null;
    const visible = isLayerVisible(index, hidden, solo);
    const writing = phase === 'streaming' && index === layers.length - 1;

    row.root.classList.toggle('is-hidden', !building && !visible);
    row.root.classList.toggle('is-pending', building && index > (buildStep ?? 0));
    row.root.classList.toggle('is-active', building ? index === buildStep : index === solo);
    row.root.classList.toggle('is-writing', writing);

    setText(row.name, label);
    row.main.title = label;
    row.main.setAttribute('aria-pressed', String(index === solo));
    row.main.setAttribute('aria-label', `Solo ${label}, ${layer.summary}`);
    row.solo.setAttribute('aria-pressed', String(index === solo));
    row.solo.setAttribute('aria-label', `Solo ${label}`);
    row.eye.setAttribute('aria-pressed', String(!visible));
    row.eye.setAttribute('aria-label', `Hide ${label}`);
    row.eye.title = visible ? 'Hide layer' : 'Show layer';

    const feedback = copied?.index === index ? copied : null;
    row.root.classList.toggle('is-copied', feedback?.ok === true);
    row.copy.setAttribute('aria-label', feedback?.ok ? `Copied ${label}` : `Copy ${label} as SVG`);
    const detail = writing && layer.elementCount === 0 ? 'writing…' : layer.summary;
    setText(row.detail, feedback ? (feedback.ok ? 'Copied' : 'Copy failed') : detail);

    const key = swatches.join('|');
    if (row.swatches.dataset.key !== key) {
      row.swatches.dataset.key = key;
      row.swatches.replaceChildren(
        ...(swatches.length ? swatches : ['']).map((color) => {
          const dot = document.createElement('i');
          dot.style.backgroundColor = color;
          return dot;
        }),
      );
    }

    row.segment.classList.toggle('is-done', !building || index <= (buildStep ?? 0));
    row.segment.classList.toggle('is-playing', playTimer !== null && index === buildStep);
  }

  function render(): void {
    const total = layers.length;
    const playing = playTimer !== null;
    const canBuild = phase === 'complete' && total >= 2;
    const filterShown = isFiltered() && buildStep === null;

    panel.hidden = phase === 'empty' || (total === 0 && phase !== 'streaming');
    panel.classList.toggle('is-streaming', phase === 'streaming');
    setText(countPill, String(total));
    countPill.setAttribute('aria-label', `${total} layer${total === 1 ? '' : 's'}`);

    playBtn.disabled = !canBuild;
    playBtn.classList.toggle('is-playing', playing);
    setText(playLabel, playing ? 'Pause' : 'Play build');

    const step = (buildStep ?? total - 1) + 1;
    scrubber.classList.toggle('is-disabled', !canBuild);
    scrubInput.disabled = !canBuild;
    scrubInput.max = String(Math.max(1, total));
    scrubInput.value = String(step);
    scrubInput.setAttribute(
      'aria-valuetext',
      total ? `Layer ${step} of ${total}: ${layers[step - 1].label}` : 'No layers',
    );
    showAllBtn.hidden = !filterShown;
    stepLabel.hidden = filterShown;
    setText(stepLabel, phase === 'streaming' ? 'Live' : `${step} / ${total}`);

    layers.forEach((layer, i) => renderRow(rows[i], layer));
  }

  function refresh(fade = false): void {
    render();
    renderCanvas(fade);
  }

  /** Scrolls only the list, never the page around it. */
  function revealRow(index: number): void {
    const row = rows[index]?.root;
    if (!row) return;
    const rowBox = row.getBoundingClientRect();
    const listBox = list.getBoundingClientRect();
    // Keep a neighboring row in view, so playback shows what comes next.
    const above = listBox.top + rowBox.height - rowBox.top;
    const below = rowBox.bottom + rowBox.height - listBox.bottom;
    if (above > 0) list.scrollTop -= above;
    else if (below > 0) list.scrollTop += below;
  }

  // -------------------------------------------------------------------------
  // Build playback
  // -------------------------------------------------------------------------

  function pauseBuild(): void {
    if (playTimer !== null) window.clearTimeout(playTimer);
    playTimer = null;
  }

  function endBuild(): void {
    pauseBuild();
    buildStep = null;
  }

  function playStep(index: number): void {
    buildStep = index;
    playTimer = window.setTimeout(() => {
      if (index + 1 < layers.length) {
        playStep(index + 1);
      } else {
        endBuild();
        refresh();
      }
    }, STEP_MS);
    refresh(index > 0);
    revealRow(index);
  }

  playBtn.addEventListener('click', () => {
    if (playTimer !== null) {
      pauseBuild();
      refresh();
    } else {
      playStep(buildStep !== null && buildStep + 1 < layers.length ? buildStep + 1 : 0);
    }
  });

  scrubInput.addEventListener('input', () => {
    pauseBuild();
    const step = Number(scrubInput.value);
    // The last step is the finished SVG, so any layer filter applies again.
    buildStep = step >= layers.length ? null : step - 1;
    refresh();
    revealRow(step - 1);
  });

  // -------------------------------------------------------------------------
  // Layer actions
  // -------------------------------------------------------------------------

  /** Applies a filter change; touching a filter always leaves build mode. */
  function changeFilter(change: () => void): void {
    endBuild();
    change();
    refresh();
    hooks.onFilterChange();
  }

  function toggleSolo(index: number): void {
    changeFilter(() => {
      solo = solo === index ? null : index;
    });
  }

  function toggleVisible(index: number): void {
    changeFilter(() => {
      if (solo !== null) {
        // Turn the solo view into the matching hidden set, so the eyes keep telling the truth.
        hidden.clear();
        for (const layer of layers) if (layer.index !== solo) hidden.add(layer.index);
        solo = null;
      }
      if (!hidden.delete(index)) hidden.add(index);
    });
  }

  async function copyLayer(index: number): Promise<void> {
    if (!svg) return;
    const ok = await hooks.copyText(exportVisibleSvg(svg, new Set(), index));
    if (copied) window.clearTimeout(copied.timer);
    const timer = window.setTimeout(() => {
      copied = null;
      render();
    }, COPY_FEEDBACK_MS);
    copied = { index, ok, timer };
    render();
  }

  showAllBtn.addEventListener('click', () => {
    changeFilter(() => {
      hidden.clear();
      solo = null;
    });
    // The button just hid itself; keep keyboard focus in the panel.
    playBtn.focus({ preventScroll: true });
  });

  function addRow(index: number): Row {
    const root = (template.content.cloneNode(true) as DocumentFragment)
      .firstElementChild as HTMLElement;
    root.dataset.index = String(index);
    const segment = document.createElement('i');
    const row: Row = {
      root,
      main: find(root, '.layer-main'),
      swatches: find(root, '.layer-swatches'),
      name: find(root, '.layer-name'),
      detail: find(root, '.layer-detail'),
      copy: find(root, '.layer-copy'),
      solo: find(root, '.layer-solo'),
      eye: find(root, '.layer-eye'),
      segment,
    };
    row.main.addEventListener('click', () => toggleSolo(index));
    row.solo.addEventListener('click', () => toggleSolo(index));
    row.eye.addEventListener('click', () => toggleVisible(index));
    row.copy.addEventListener('click', () => void copyLayer(index));
    list.append(root);
    segments.append(segment);
    return row;
  }

  // -------------------------------------------------------------------------
  // Spotlight (hover or keyboard focus) and row navigation
  // -------------------------------------------------------------------------

  function setHighlight(next: number | null): void {
    if (next === highlight) return;
    highlight = next;
    renderCanvas();
  }

  const rowIndex = (target: EventTarget | null): number | null => {
    const root = target instanceof Element ? target.closest<HTMLElement>('.layer') : null;
    return root ? Number(root.dataset.index) : null;
  };

  list.addEventListener('pointerover', (event) => {
    if (event.pointerType !== 'touch') setHighlight(rowIndex(event.target));
  });
  list.addEventListener('pointerleave', () => setHighlight(null));
  list.addEventListener('focusin', (event) => {
    if ((event.target as Element).matches(':focus-visible')) setHighlight(rowIndex(event.target));
  });
  list.addEventListener('focusout', (event) => {
    if (!list.contains(event.relatedTarget as Node | null)) setHighlight(null);
  });
  list.addEventListener('keydown', (event) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    const index = rowIndex(event.target);
    if (!step || index === null) return;
    event.preventDefault();
    const control = (['main', 'copy', 'solo', 'eye'] as const).find(
      (key) => rows[index][key] === event.target,
    );
    rows[index + step]?.[control ?? 'main'].focus();
  });

  return {
    begin() {
      endBuild();
      if (copied) window.clearTimeout(copied.timer);
      copied = null;
      svg = null;
      shownSvg = null;
      layers = [];
      rows = [];
      hidden.clear();
      solo = null;
      highlight = null;
      list.replaceChildren();
      segments.replaceChildren();
      phase = 'streaming';
      refresh();
    },
    update(sanitizedSvg) {
      svg = sanitizedSvg;
      layers = extractSvgLayers(sanitizedSvg);
      const known = rows.length;
      while (rows.length < layers.length) rows.push(addRow(rows.length));
      for (const row of rows.splice(layers.length)) {
        row.root.remove();
        row.segment.remove();
      }
      refresh();
      // Follow new layers as they arrive, unless the user is busy in the list.
      if (rows.length > known && highlight === null) revealRow(rows.length - 1);
    },
    finish(complete) {
      phase = complete ? 'complete' : 'partial';
      render();
    },
    stopBuild() {
      if (buildStep === null) return;
      endBuild();
      refresh();
    },
    isFiltered,
    visibleSvg: (sanitizedSvg) => exportVisibleSvg(sanitizedSvg, hidden, solo),
  };
}
