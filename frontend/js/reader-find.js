import {
  SEARCH_BREAK, foldSearchMap, foldSearchText, htmlSearchText, pairSearchMatches, searchMatches,
} from './core.js';
import { el, state } from './state.js';
import { readerLangKey } from './reader-document.js';
import { readerScrollBehavior, scrollRailToRange, setReaderPage } from './reader-scroll.js';
import { applyViewerPanelState } from './viewer.js';

/* 본문에서 찾기 — 레일은 현재 페이지 주변만 그리므로 브라우저의 찾기로는 나머지를 못 찾는다.
 * 이미 받은 현재 언어의 본문 전체를 글자로 훑고, 결과가 있는 페이지는 리더의 페이지 이동으로
 * 연다. 결과 표시는 CSS 하이라이트라 본문 DOM(선택·하이라이트·수식·표)을 바꾸지 않는다. */

export const READER_FIND_DELAY_MS = 250;
const HIT = 'reader-find';
const CURRENT = 'reader-find-current';

let timer = 0;
let scope = '';           // 검색어를 입력한 작업·언어
let source = null;        // texts를 만든 state.readerPages[lang]
let texts = new Map();    // 페이지 → 찾을 글자
let needle = '';
let hits = [];            // [{ page, at, ordinal }] — ordinal은 그 페이지에서 몇 번째 결과인가
let current = -1;
let painted = new Map();  // 그린 페이지 → { text, at, ranges, pairs } — pairs[ordinal]은 ranges의 자리
let following = false;    // 옮겨 온 뒤 사용자가 직접 움직이기 전까지, 레이아웃이 바뀌어도 결과를 따라간다
let showing = false;      // 옮겨 온 뒤 사용자가 화면을 만지기 전까지, 결과를 창 안에 둔다
let markedBlock = null;

const currentScope = () => `${state.currentJobId}|${readerLangKey()}`;

export function clearReaderFind() {
  clearTimeout(timer);
  timer = 0;
  if (el.readerFindInput) el.readerFindInput.value = '';
  needle = '';
  hits = [];
  current = -1;
  source = null;
  texts = new Map();
  following = false;
  repaintReaderFind();
  renderStatus();
}

// 레일을 새로 그리거나 비울 때 — 작업·언어가 바뀌었으면 비우고, 본문이 새로 왔으면 다시 센다.
export function syncReaderFind() {
  if (!el.readerFindInput) return;
  if (scope !== currentScope()) {
    scope = currentScope();
    clearReaderFind();
  } else if (needle && source !== state.readerPages[readerLangKey()]) {
    const before = hits[current];
    collect();
    current = before ? hitFrom(before.page, before.at) : -1;
    following = false;
    repaintReaderFind();
    renderStatus();
  }
}

export function onReaderFindInput() {
  clearTimeout(timer);
  timer = setTimeout(search, READER_FIND_DELAY_MS);
  el.readerFindClear.hidden = !el.readerFindInput.value;
}

export function onReaderFindKey(ev) {
  if (ev.isComposing) return; // 한글 조합을 끝내는 Enter
  if (ev.key === 'Enter') {
    ev.preventDefault();
    stepReaderFind(ev.shiftKey ? -1 : 1);
  } else if (ev.key === 'Escape' && el.readerFindInput.value) {
    ev.preventDefault();
    ev.stopPropagation(); // 전체 화면 뷰어의 닫기보다 먼저 검색어를 지운다
    clearReaderFind();
    el.readerFindInput.focus();
  }
}

export function stepReaderFind(delta) {
  if (timer && search()) return; // 아직 찾지 않은 검색어 — 첫 결과로 간다
  if (!hits.length) return;
  if (current >= 0) goTo((current + delta + hits.length) % hits.length);
  else goTo(delta > 0 ? hitFrom(state.readerPage, 0) : (hitFrom(state.readerPage, 0) + hits.length - 1) % hits.length);
}

// 검색어가 그대로면 아무것도 옮기지 않고 false.
function search() {
  clearTimeout(timer);
  timer = 0;
  scope = currentScope();
  const next = foldSearchText(el.readerFindInput.value.replaceAll(SEARCH_BREAK, '')).trim();
  if (next === needle && hits.length) return false;
  // 검색어를 이어 쓰는 동안에는 찾은 자리에서, 처음이면 보고 있는 페이지부터 찾는다.
  const from = hits[current] || { page: state.readerPage, at: 0 };
  needle = next;
  collect();
  current = -1;
  if (hits.length) { goTo(hitFrom(from.page, from.at)); return true; }
  following = false;
  repaintReaderFind();
  renderStatus();
  return true;
}

function collect() {
  const pages = state.readerPages[readerLangKey()];
  if (source !== pages) {
    source = pages;
    texts = new Map((pages || []).map(({ page, html }) => [page, htmlSearchText(html)]));
  }
  hits = [];
  for (const [page, text] of texts) {
    searchMatches(text, needle).forEach((at, ordinal) => hits.push({ page, at, ordinal }));
  }
}

function hitFrom(page, at) {
  const index = hits.findIndex((hit) => hit.page > page || (hit.page === page && hit.at >= at));
  return index < 0 ? Math.min(0, hits.length - 1) : index;
}

function goTo(index) {
  current = index;
  if (state.viewerOpen && state.viewerRailCollapsed) {
    state.viewerRailCollapsed = false;
    applyViewerPanelState();
  }
  // 'auto': 부드러운 이동은 끝날 때 연동이 레일을 페이지 맨 위로 되돌린다.
  if (hits[index].page !== state.readerPage) setReaderPage(hits[index].page, 'auto');
  following = true;
  showing = true;
  repaintReaderFind();
  if (!followReaderFind()) showRail(null);
  renderStatus();
}

export function stopFollowingReaderFind() { following = false; }

// 사용자가 어디든 만지면 — 레일 밖의 작업 화면은 더 옮기지 않는다.
export function releaseReaderFindWindow() { showing = false; }

function liveRange() {
  const range = currentRange();
  if (!range) return null;
  const live = document.createRange();
  live.setStart(range.startContainer, range.startOffset);
  live.setEnd(range.endContainer, range.endOffset);
  return live;
}

// 찾아온 결과를 보고 있었으면 다시 그 자리로 옮기고 true. 좌표 카드·그림이 늦게 와 레일 높이가
// 바뀌면 연동이 다른 문단으로 옮기므로, 그 대신 부른다.
export function followReaderFind() {
  const range = following && liveRange();
  if (!range) return false;
  scrollRailToRange(range, hits[current].page);
  if (showing) showRail(range);
  return true;
}

// 레일이 원문 면 아래에 쌓였거나 화면 밖까지 이어지면 작업 화면을, 좁은 뷰어에서 옆 칸으로 밀려
// 있으면 그 칸을 옮긴다. 작업 화면을 내려도 찾기 줄은 위에 붙어 있다(.reader-bar.is-finding).
function showRail(range) {
  const rail = el.readerContent;
  const behavior = readerScrollBehavior();
  if (state.viewerOpen) {
    const grid = rail.closest('.reader-grid');
    const gap = rail.getBoundingClientRect().left - grid.getBoundingClientRect().left;
    if (grid.scrollWidth > grid.clientWidth && Math.abs(gap) > grid.clientWidth / 2) {
      grid.scrollTo({ left: grid.scrollLeft + gap, behavior });
    }
    return;
  }
  const bar = el.readerFind.parentElement;
  const row = el.readerFind.getBoundingClientRect();
  bar.classList.add('is-finding');
  bar.style.top = `${Math.min(0, Math.round(bar.getBoundingClientRect().top - row.top) + 6)}px`;
  const hit = (range || rail).getBoundingClientRect();
  if (hit.top < row.height + 12 || hit.bottom > window.innerHeight) {
    rail.scrollIntoView({ block: 'nearest', behavior });
  }
}

/* ── 화면 표시 ── */

const SKIP = '.katex, .math-inline, .math-display, .reader-map-card-head, .reader-map-source, '
  + '.reader-rail-retry-note, .reader-rail-pending, button';
const BLOCK = 'p, li, td, th, h1, h2, h3, h4, h5, h6, blockquote, pre, figcaption, dt, dd, div, section';

// 그린 페이지의 글자와 결과 범위. 문단·수식 경계를 htmlSearchText와 같은 규칙으로 끊는다.
function pageRanges(body) {
  const nodes = [];
  let raw = '';
  let block = null;
  let cut = false;
  const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const parent = node.parentElement;
    if (!parent || parent.closest(SKIP)) { cut = true; continue; }
    const own = parent.closest(BLOCK);
    if (cut || own !== block) raw += SEARCH_BREAK;
    cut = false;
    block = own;
    nodes.push({ node, start: raw.length });
    raw += node.data;
  }
  const folded = foldSearchMap(raw);
  const at = searchMatches(folded.text, needle);
  let k = 0;
  const point = (offset, end) => {
    // 끝점은 앞 노드의 끝에, 시작점은 그 글자가 든 노드에 둔다.
    while (nodes[k + 1] && nodes[k + 1].start + (end ? 1 : 0) <= offset) k += 1;
    return [nodes[k].node, offset - nodes[k].start];
  };
  const ranges = at.map((index) => {
    const [startContainer, startOffset] = point(folded.starts[index], false);
    const [endContainer, endOffset] = point(folded.ends[index + needle.length - 1], true);
    return { startContainer, startOffset, endContainer, endOffset };
  });
  return { text: folded.text, at, ranges };
}

function currentRange() {
  const hit = hits[current];
  const page = hit && painted.get(hit.page);
  if (!page) return null;
  if (!page.pairs) {
    const at = hits.filter((other) => other.page === hit.page).map((other) => other.at);
    page.pairs = pairSearchMatches(page.text, page.at, texts.get(hit.page), at, needle.length);
  }
  return page.ranges[page.pairs[hit.ordinal]] || null;
}

function measurePage(page) {
  const section = state.readerRailEls.get(page);
  if (needle && section && section.dataset.mode) painted.set(page, pageRanges(section.lastElementChild));
  else painted.delete(page);
}

// 레일의 한 페이지를 (다시) 그린 뒤.
export function paintReaderFindPage(page) {
  if (!needle) return;
  measurePage(page);
  paint();
  renderStatus(); // 좌표 카드로 바뀌며 지금 결과가 사라졌을 수 있다
}

// 그려 둔 모든 페이지를 다시 칠한다.
export function repaintReaderFind() {
  if (!needle && !painted.size) return;
  painted = new Map();
  if (needle) for (const page of state.readerRailEls.keys()) measurePage(page);
  paint();
}

function paint() {
  const now = currentRange();
  if (typeof Highlight === 'function' && typeof CSS !== 'undefined' && CSS.highlights) {
    const rest = new Highlight();
    for (const { ranges } of painted.values()) {
      for (const range of ranges) if (range !== now) rest.add(new StaticRange(range));
    }
    CSS.highlights.delete(CURRENT);
    CSS.highlights.delete(HIT);
    if (rest.size) CSS.highlights.set(HIT, rest);
    if (now) CSS.highlights.set(CURRENT, new Highlight(new StaticRange(now)));
    return;
  }
  // CSS 하이라이트가 없는 브라우저 — 지금 결과가 든 문단을 표시한다.
  if (markedBlock) markedBlock.classList.remove('is-find-hit');
  markedBlock = now && now.startContainer.parentElement.closest(BLOCK);
  if (markedBlock) markedBlock.classList.add('is-find-hit');
}

function renderStatus() {
  if (!el.readerFindInput) return;
  if (!needle) el.readerFind.parentElement.classList.remove('is-finding');
  el.readerFindClear.hidden = !el.readerFindInput.value;
  el.readerFindPrev.disabled = !hits.length;
  el.readerFindNext.disabled = !hits.length;
  el.readerFindStatus.textContent = !needle ? ''
    : !source ? '본문을 불러오는 중…'
      : hits.length ? `${current + 1} / ${hits.length}${hiddenHit() ? ' · 카드에 없음' : ''}` : '결과 없음';
  el.readerFindStatus.title = hiddenHit()
    ? '좌표 카드에 실리지 않은 글자입니다 — 미리보기 탭에서 볼 수 있습니다.' : '';
}

// 지금 결과의 페이지를 그렸는데 그 글자가 없다 — 좌표 카드는 본문의 일부를 빠뜨릴 수 있다.
function hiddenHit() {
  return current >= 0 && painted.has(hits[current].page) && !currentRange();
}
