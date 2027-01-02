import { READER_FOCUS_RATIO } from './constants.js';
import { el, state } from './state.js';
import { localGet, localSet, safeParse } from './ui.js';
import { captureRailAnchor, readerViewportFocus, remeasureReaderWithAnchor, restoreRailAnchor } from './reader-scroll.js';

const id = name => document.getElementById(name);
const key = 'research-layout-v1';
const defaults = { side: 'right', source: 40 / 72, ai: .28, height: .35, swap: false, hideSource: false, hideAI: false };
let prefs, observer, sheet = false, mobileRail = false, lastSource, lastRail;
let inspecting = false;

const clamp = (v, low, high) => Math.max(low, Math.min(v, high));
export function layoutMode(width, height, side) {
  if (width <= 900 || (height < 488 && (width < 1200 || side === 'bottom'))) return 'sheet';
  return width < 1200 || side === 'bottom' ? 'bottom' : side;
}

function divider(node, enabled, value, min, max, horizontal = false) {
  node.hidden = !enabled;
  node.setAttribute('aria-orientation', horizontal ? 'horizontal' : 'vertical');
  for (const [name, v] of Object.entries({ now: value, min, max })) {
    node.setAttribute('aria-value' + name, Math.round(v));
  }
}

function render() {
  const grid = el.viewerRoot.querySelector('.reader-grid');
  const w = grid.clientWidth, h = grid.clientHeight;
  const mode = layoutMode(w, h, prefs.side);
  const small = mode === 'sheet', bottom = mode === 'bottom';
  const ai = small ? sheet : !prefs.hideAI;
  const rail = small ? mobileRail && !inspecting : !state.viewerRailCollapsed;
  const source = small ? !rail : inspecting || !prefs.hideSource || !rail;
  const both = rail && source;
  const aiWidth = clamp((w - 16) * prefs.ai, 300, w - 736);
  const aiHeight = clamp((h - 8) * prefs.height, 200, h - 288);
  const available = w - (both ? 8 : 0) - (ai && !small && !bottom ? aiWidth + 8 : 0);
  const sourceWidth = clamp(available * prefs.source, 400, available - 320);
  const sizes = { source: both ? sourceWidth + 'px' : '1fr', rail: 'minmax(0,1fr)', split: '8px',
    ai: aiWidth + 'px', gap: '8px' };
  const areas = both ? ['source', 'split', 'rail'] : [source ? 'source' : 'rail'];
  if (prefs.swap) areas.reverse();
  if (ai && !bottom && !small) {
    if (mode === 'left') areas.unshift('ai', 'gap');
    else areas.push('gap', 'ai');
  }
  const row = name => '"' + areas.map(() => name).join(' ') + '"';
  grid.style.gridTemplateColumns = areas.map(a => sizes[a]).join(' ');
  grid.style.gridTemplateRows = bottom && ai ? 'minmax(0,1fr) 8px ' + aiHeight + 'px' : 'minmax(0,1fr)';
  grid.style.gridTemplateAreas = '"' + areas.join(' ') + '"' + (bottom && ai ? ' ' + row('gap') + ' ' + row('ai') : '');
  grid.dataset.mode = mode;
  grid.dataset.size = w + '/' + h;
  grid.style.setProperty('--reading-width', available + 'px');
  id('viewer-source').hidden = !source;
  id('viewer-translation').hidden = !rail;
  el.viewerRoot.classList.toggle('rail-collapsed', !rail);
  id('assistant').hidden = !ai;
  id('toggle-ai').setAttribute('aria-expanded', String(ai));
  el.viewerToggleRail.textContent = small && rail ? '원문 PDF' : state.currentLang === 'ko' ? '번역문' : 'OCR 본문';
  el.viewerToggleRail.setAttribute('aria-expanded', String(rail));
  el.viewerToggleRail.setAttribute('aria-pressed', String(rail));
  divider(id('reading-divider'), both, sourceWidth, 400, available - 320);
  divider(id('ai-divider'), ai && !small, bottom ? aiHeight : aiWidth, bottom ? 200 : 300,
    bottom ? h - 288 : w - 736, bottom);
}

function readingAnchor() {
  state.readerRailIndexDirty = true;
  const anchor = captureRailAnchor();
  const height = state.readerRailEls.get(anchor?.page)?.getBoundingClientRect().height;
  if (!height) return anchor;
  return { ...anchor, fraction: (anchor.offset + el.readerContent.clientHeight * READER_FOCUS_RATIO) / height };
}

function restoreReading(anchor) {
  if (!anchor || state.readerSync || id('viewer-translation').hidden) return;
  const height = state.readerRailEls.get(anchor.page)?.getBoundingClientRect().height;
  const offset = height && Number.isFinite(anchor.fraction)
    ? height * anchor.fraction - el.readerContent.clientHeight * READER_FOCUS_RATIO : anchor.offset;
  state.readerRailAnchor = { page: anchor.page, offset };
  restoreRailAnchor(state.readerRailAnchor);
}

function update(change, save = true) {
  if (!state.viewerOpen || !prefs) return;
  if (!id('viewer-source').hidden || state.readerSync) {
    lastSource = (!save && state.readerLastFocus) || readerViewportFocus() || state.readerLastFocus;
  }
  if ((save || !lastRail) && !id('viewer-translation').hidden) lastRail = readingAnchor();
  change();
  render();
  if (save) localSet(key, JSON.stringify(prefs));
  restoreReading(lastRail);
  if (lastSource) state.readerMeasureAnchor = lastSource;
  remeasureReaderWithAnchor(lastSource, () => restoreReading(lastRail));
}

export function inspectSource() {
  const before = {
    source: id('viewer-source').hidden && !state.readerSync ? lastSource : readerViewportFocus() || state.readerLastFocus,
    rail: id('viewer-translation').hidden ? lastRail : readingAnchor(),
    sheet,
  };
  inspecting = true;
  if (id('assistant').parentElement.dataset.mode === 'sheet') sheet = false;
  render();
  return before;
}

export function returnToReading(before, after) {
  inspecting = false;
  sheet = before.sheet;
  lastRail = before.rail;
  lastSource = before.source;
  render();
  state.readerMeasureAnchor = before.source;
  remeasureReaderWithAnchor(before.source, () => {
    restoreReading(before.rail);
    after();
  });
}

export function showAssistant(open = true) {
  update(() => {
    if (id('assistant').parentElement.dataset.mode === 'sheet') sheet = open;
    else prefs.hideAI = !open;
  });
}

export function toggleReading(forceRail = false) {
  update(() => {
    if (id('assistant').parentElement.dataset.mode === 'sheet') {
      inspecting = false;
      mobileRail = forceRail || !mobileRail;
      sheet = false;
    } else {
      state.viewerRailCollapsed = forceRail ? false : !state.viewerRailCollapsed;
      if (state.viewerRailCollapsed) prefs.hideSource = false;
      localSet('uocr-viewer-rail-collapsed', state.viewerRailCollapsed ? '1' : '0');
    }
  });
}

function bindDivider(node, ai) {
  let start, initial, frame;
  function adjust(delta, base) {
    const grid = node.parentElement;
    const mode = grid.dataset.mode;
    const value = clamp(base + delta * (ai ? mode === 'left' ? 1 : -1 : prefs.swap ? -1 : 1),
      Number(node.getAttribute('aria-valuemin')), Number(node.getAttribute('aria-valuemax')));
    update(() => {
      if (!ai) prefs.source = value / parseFloat(grid.style.getPropertyValue('--reading-width'));
      else if (mode === 'bottom') prefs.height = value / (grid.clientHeight - 8);
      else prefs.ai = value / (grid.clientWidth - 16);
    });
  }
  const coordinate = ev => node.getAttribute('aria-orientation') === 'horizontal' ? ev.clientY : ev.clientX;
  node.addEventListener('pointerdown', ev => {
    start = coordinate(ev);
    initial = Number(node.getAttribute('aria-valuenow'));
    node.setPointerCapture(ev.pointerId);
  });
  node.addEventListener('pointermove', ev => {
    if (!node.hasPointerCapture(ev.pointerId)) return;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => adjust(coordinate(ev) - start, initial));
  });
  node.addEventListener('keydown', ev => {
    if (!ev.key.startsWith('Arrow')) return;
    ev.preventDefault();
    adjust(['ArrowUp', 'ArrowLeft'].includes(ev.key) ? -16 : 16, Number(node.getAttribute('aria-valuenow')));
  });
}

export function bindLayout() {
  prefs = { ...defaults, ...safeParse(localGet(key)) };
  id('reader-layout').addEventListener('change', ev => {
    const action = ev.target.value;
    ev.target.value = '';
    update(() => {
      if (action === 'reset') {
        prefs = { ...defaults };
        state.viewerRailCollapsed = sheet = mobileRail = false;
        localSet('uocr-viewer-rail-collapsed', '0');
      } else if (action === 'swap') prefs.swap = !prefs.swap;
      else if (action === 'source') {
        prefs.hideSource = !prefs.hideSource;
        if (prefs.hideSource) state.viewerRailCollapsed = false;
      } else if (action) {
        prefs.side = action;
        prefs.hideAI = false;
      }
    });
  });
  id('toggle-ai').onclick = () => showAssistant(id('assistant').hidden);
  bindDivider(id('reading-divider'), false);
  bindDivider(id('ai-divider'), true);
  el.readerContent.addEventListener('scroll', () => {
    if (!state.viewerOpen || state.readerSync || !el.readerContent.clientWidth) return;
    const grid = id('assistant').parentElement;
    if (grid.dataset.size === grid.clientWidth + '/' + grid.clientHeight) lastRail = readingAnchor();
  }, { passive: true });
  observer = new ResizeObserver(entries => {
    const grid = entries[0].target;
    if (grid.dataset.size !== grid.clientWidth + '/' + grid.clientHeight) update(() => {}, false);
  });
  window.visualViewport?.addEventListener('resize', () => {
    el.viewerRoot.style.setProperty('--visible-height', window.visualViewport.height + 'px');
  });
}

export function mountLayout(open) {
  if (!prefs) return;
  const grid = id('assistant').parentElement;
  inspecting = false;
  if (open) {
    lastSource = lastRail = null;
    sheet = mobileRail = false;
    render();
    observer.observe(grid);
  } else {
    observer.disconnect();
    grid.removeAttribute('style');
    delete grid.dataset.mode;
    id('viewer-source').hidden = id('viewer-translation').hidden = false;
    id('selection-menu').hidden = true;
  }
}
