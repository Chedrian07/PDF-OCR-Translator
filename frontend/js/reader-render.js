import { READER_HYDRATE_RADIUS, READER_KEEP_RADIUS } from './constants.js';
import {
  clampReaderPage, livePageImageUrl, overlayInKeepWindow, railPagesToRender, readerHydrationWindow,
  readerImageUrl, splitHtmlTables, splitInlineMath,
} from './core.js';
import { el, state } from './state.js';
import { h, renderMath, trustedHtmlFragment, typesetMath } from './ui.js';
import { renderViewerThumbnails } from './viewer.js';
import {
  readerLangKey, readerTotal, readerPageRatio, rememberReaderPageSize, renderReaderOutline,
} from './reader-document.js';
import { loadReaderAlignmentWindow } from './reader-alignment.js';
import {
  resyncRailToSource, measureReaderBands, scheduleReaderMeasure, readerScrollBehavior, quietPane,
  quietRail, scrollReaderToPage, setReaderPage, observeReaderResize, readerViewportFocus,
  remeasureReaderWithAnchor,
} from './reader-scroll.js';
import {
  updateReaderResearchTools, clearReaderSelection, dropReaderSelectionIn, applyStoredHighlights,
} from './reader-notes.js';
import { paintReaderFindPage, syncReaderFind } from './reader-find.js';

export function alignmentTypeLabel(type) {
  const labels = {
    title: '제목',
    text: '본문',
    list: '목록',
    table: '표',
    equation: '수식',
    caption: '캡션',
    footnote: '각주',
    reference: '참고문헌',
  };
  return labels[type] || '텍스트';
}

/* ── 원문 페이지 연속 스택 ────────────────────────────────────────── */

// 전체 페이지의 자리(종횡비만 잡은 빈 섹션)를 한 번에 만든다. 이미지는
// hydrateReaderPages가 현재 창에만 붙인다 — 스크롤바 길이는 처음부터 정확하다.
export function buildReaderPageStack() {
  const total = readerTotal();
  const key = `${state.currentJobId}|${total}`;
  if (key === state.readerStackKey) return false;
  state.readerStackKey = key;
  state.readerPageEls = new Map();
  el.readerPageStage.textContent = '';
  const frag = document.createDocumentFragment();
  for (let page = 1; page <= total; page += 1) {
    const image = h('img', {
      class: 'reader-page-image',
      alt: `${page}/${total}페이지 원문 PDF`,
      loading: 'lazy',
      decoding: 'async',
      draggable: 'false',
    });
    const section = h('section', {
      class: 'reader-page',
      'data-page': String(page),
      'aria-label': `${page}페이지`,
    }, image, h('div', {
      class: 'reader-map-overlay',
      'data-page': String(page),
      role: 'group',
      'aria-label': `${page}페이지 원문 블록 위치`,
    }), h('span', { class: 'reader-page-tag', text: String(page), 'aria-hidden': 'true' }));
    const ratio = readerPageRatio(page);
    section.style.aspectRatio = `${ratio}`;
    state.readerPageEls.set(page, section);
    frag.appendChild(section);
  }
  el.readerPageStage.appendChild(frag);
  return true;
}

// 현재 창의 페이지에만 실제 이미지를 붙이고, 창을 크게 벗어난 페이지는
// src를 떼어 디코딩된 비트맵 메모리를 브라우저에 돌려준다.
export function hydrateReaderPages() {
  const id = state.currentJobId;
  if (!id) return;
  const total = readerTotal();
  const win = readerHydrationWindow(total, state.readerPage, READER_HYDRATE_RADIUS);
  const keep = readerHydrationWindow(total, state.readerPage, READER_KEEP_RADIUS);
  for (const [page, section] of state.readerPageEls) {
    const image = section.firstElementChild;
    if (!image || image.tagName !== 'IMG') continue;
    if (page >= win.start && page <= win.end) {
      // 이 세션에서 source PNG 폴백이 확인된 페이지는 keep 창을 벗어났다 돌아와도
      // 실패한 primary를 1.5초씩 다시 거치지 않는다.
      const url = state.readerSourceImagePages.has(page)
        ? livePageImageUrl(id, page) : readerImageUrl(id, page);
      if (image.dataset.url !== url && !image.dataset.retried) {
        image.dataset.url = url;
        section.classList.remove('is-failed');
        image.setAttribute('src', url);
      }
      // 창 밖으로 나가며 걷어냈던 오버레이를 되살린다 (정렬은 캐시에 남아 있다).
      const overlay = section.querySelector('.reader-map-overlay');
      if (overlay && !overlay.firstChild) renderPageOverlay(page);
    } else if (page < keep.start || page > keep.end) {
      if (image.dataset.url) {
        delete image.dataset.url;
        delete image.dataset.retried;
        image.removeAttribute('src');
        section.classList.remove('is-failed');
      }
      // 오버레이 버튼도 함께 걷는다 — 긴 논문을 끝까지 읽으면 수천 개가 쌓여
      // 포커스 순환(Tab)과 히트 테스트가 무거워진다. 다시 들어오면 재렌더된다.
      const overlay = section.querySelector('.reader-map-overlay');
      if (overlay && overlay.firstChild) overlay.textContent = '';
    }
  }
  // Body HTML is already available. Never block reading on the optional
  // alignment requests. Hydrate the same small window as the page images.
  const key = readerLangKey();
  const pages = state.readerPages[key];
  for (let page = win.start; pages && page <= win.end; page += 1) {
    const section = state.readerRailEls.get(page);
    if (!section || section.dataset.mode || state.readerAlignments[key].has(page)) continue;
    renderRailFlowContent(page, section, section.lastElementChild, pages);
    section.dataset.mode = 'awaiting-alignment';
  }
  loadReaderAlignmentWindow(id, state.currentLang, state.readerPage);
}

/* ── 번역 레일 연속 스택 ──────────────────────────────────────────── */

// 레일도 전 페이지 섹션을 미리 만들어 둔다. 내용은 정렬/폴백이 도착할 때
// 페이지 단위로 채운다 — 스크롤 동기화가 늘 같은 페이지 축을 공유한다.
export function buildReaderRailStack() {
  const total = readerTotal();
  const key = `${state.currentJobId}|${readerLangKey()}|${total}`;
  if (key === state.readerRailKey) return false;
  state.readerRailKey = key;
  state.readerRailEls = new Map();
  state.readerCardEls = new Map();
  state.readerRailTabPage = 0; // 새 섹션으로 교체 — 이전 Tab 대상은 사라졌다
  clearReaderSelection();      // 언어 전환 등으로 레일을 새로 만든다 — 이전 선택은 사라진 DOM에 있다
  el.readerContent.textContent = '';
  const frag = document.createDocumentFragment();
  for (let page = 1; page <= total; page += 1) {
    const body = h('div', { class: 'reader-rail-body' },
      h('p', { class: 'reader-rail-pending muted', text: '이 페이지로 이동하면 본문을 표시합니다.' }));
    const section = h('section', {
      class: 'reader-rail-page',
      'data-page': String(page),
      'aria-label': `${page}페이지 번역문`,
    }, h('div', { class: 'reader-rail-head' },
      h('span', { class: 'reader-rail-page-no', text: `${page}` }),
      h('span', { class: 'reader-rail-page-of', text: `/ ${total}` }),
    ), body);
    state.readerRailEls.set(page, section);
    frag.appendChild(section);
  }
  el.readerContent.appendChild(frag);
  state.readerRailIndexDirty = true;
  return true;
}

// 텍스트에 섞인 `\( … \)` / `\[ … \]`를 KaTeX로 조판한 노드 배열로 바꾼다.
// KaTeX가 없거나 조판 실패면 원문 표기 그대로 남는다(그레이스풀 폴백). 조판은 ui.renderMath가
// 맡는다 — 음수·거대 크기를 묶어 카드 하나가 수만 px로 늘어나지 않게(frontend-4).
export function mathTextNodes(text) {
  const nodes = [];
  for (const part of splitInlineMath(text)) {
    if (part.type === 'text') {
      if (part.value) nodes.push(document.createTextNode(part.value));
      continue;
    }
    const span = document.createElement('span');
    span.className = part.display ? 'math-display' : 'math-inline';
    span.textContent = part.value;
    renderMath(span, part.value, part.display);
    nodes.push(span);
  }
  return nodes;
}

// 표 블록 — OCR가 낸 표 HTML을 구조 태그만 읽어(core.splitHtmlTables) 새 노드로 다시 그린다.
// innerHTML을 쓰지 않으므로 셀 안의 다른 태그는 글자로 남는다. 예전에는 카드가 텍스트 노드로만
// 그려 읽기 탭·논문 뷰어 레일에 '<table><tr><td>…'가 그대로 보였다(fresh-user-2).
function isTableBlock(block, text) {
  return block.type === 'table' || /^\s*<table(?=[\s/>])/i.test(String(text || ''));
}

function readerTableNode(rows) {
  const body = h('tbody', {});
  for (const cells of rows) {
    const tr = h('tr', {});
    for (const cell of cells) {
      const td = h(cell.header ? 'th' : 'td', {
        colspan: cell.colspan > 1 ? String(cell.colspan) : null,
        rowspan: cell.rowspan > 1 ? String(cell.rowspan) : null,
      });
      td.append(...mathTextNodes(cell.text.trim()));
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
  return h('div', { class: 'reader-map-table' }, h('table', {}, body));
}

function blockTextNodes(block, text) {
  if (!isTableBlock(block, text)) return mathTextNodes(text);
  const nodes = [];
  for (const part of splitHtmlTables(text)) {
    if (part.type === 'table') nodes.push(readerTableNode(part.rows));
    else nodes.push(...mathTextNodes(part.value));
  }
  return nodes;
}

export function readerBlockCard(block, displayIndex, page) {
  const number = String(displayIndex + 1).padStart(2, '0');
  const ko = readerLangKey() === 'ko';
  const mainText = ko ? block.target : block.source;
  const status = ko ? (block.translated ? '번역됨' : '원문 유지') : '원문';
  const locate = h('button', {
    class: 'reader-map-locate',
    type: 'button',
    tabindex: page === readerRailFocusPage() ? '0' : '-1',
    'aria-label': `${page}페이지 ${number}번 ${alignmentTypeLabel(block.type)} 블록의 원문 위치 표시`,
    title: '원문 위치 표시',
    text: '원문 보기',
  });
  // 표는 <p> 안에 둘 수 없다(HTML 내용 모델) — 표 카드는 div로 감싼다
  const target = h(isTableBlock(block, mainText) ? 'div' : 'p', { class: 'reader-map-target' });
  target.append(...blockTextNodes(block, mainText));
  const active = block.id === state.readerActiveBlock;
  const card = h('article', {
    class: `reader-map-card type-${block.type.replace(/[^a-z0-9_-]/gi, '')}${active ? ' is-active' : ''}`,
    'data-block-id': block.id,
    'data-page': String(page),
    'aria-current': active ? 'true' : null,
  },
  h('div', { class: 'reader-map-card-head' },
    h('span', { class: 'reader-map-number', text: number }),
    h('span', { class: 'reader-map-type', text: alignmentTypeLabel(block.type) }),
    h('span', {
      class: `reader-map-state${block.translated ? ' is-translated' : ''}`,
      text: status,
    }),
    locate,
  ),
  target);
  if (ko && block.source && block.source !== mainText) {
    const source = h(isTableBlock(block, block.source) ? 'div' : 'p', {});
    source.append(...blockTextNodes(block, block.source));
    card.appendChild(h('div', { class: 'reader-map-source' },
      h('span', { text: 'ORIGINAL' }),
      source,
    ));
  }
  return card;
}

// 레일 본문의 그림은 뒤늦게 로드되며 섹션 높이를 바꾼다. ResizeObserver는
// 스크롤 컨테이너(.reader-content) 자신의 박스만 보므로 이 변화를 못 잡는다 —
// 색인을 무효화하지 않으면 레일→원문 역동기화가 옛 밴드로 엉뚱한 페이지를 가리킨다.
export function watchRailLateLayout(body) {
  for (const img of body.querySelectorAll('img')) {
    // An inert template or an image with deferred src can report complete.
    img.addEventListener('load', onRailLateLayout, { once: true });
    img.addEventListener('error', onRailLateLayout, { once: true });
  }
}

export function markReaderRailIndexDirty() {
  state.readerRailIndexDirty = true;
}

// 늦게 로드된 그림이 레일 높이를 바꾼다 — 색인 무효화만으로는 부족하다.
// 개별(sync off) 모드에는 위치를 되잡아 줄 기준면이 없어 읽던 문단이 그림 높이만큼
// 아래로 밀린다. 마지막 앵커로 복원한다(연동 모드는 원문 면이 되잡는다).
export function onRailLateLayout(event) {
  if (event && !el.readerContent?.contains(event.target)) return;
  markReaderRailIndexDirty();
  resyncRailToSource(state.readerRailAnchor);
}

export function renderRailFlowContent(page, section, body, pages, transient = false) {
  if (transient && section.dataset.transient === '1') return false;
  dropReaderSelectionIn(body, page);
  section.dataset.mode = 'flow';
  if (transient) section.dataset.transient = '1';
  else delete section.dataset.transient;
  body.textContent = '';
  const entry = pages.find((p) => p.page === page) ||
    (pages.length === 1 && page === 1 ? pages[0] : null);
  if (entry) {
    // Trusted server-rendered fragment (/html — 미리보기 탭과 동일한 신뢰 경계).
    // 외부 이미지 src는 붙이기 전에 막는다(frontend-3).
    const fragment = trustedHtmlFragment(entry.html, { lazyImages: true });
    watchRailLateLayout(fragment);
    if (!transient && !state.readerAlignments[readerLangKey()].has(page)) {
      // Text can be displayed immediately. Wait briefly before fetching the
      // fallback figures, which fast alignment responses will replace.
      for (const image of fragment.querySelectorAll('img[src]')) {
        const src = image.getAttribute('src');
        image.removeAttribute('src');
        setTimeout(() => {
          if (image.isConnected) image.setAttribute('src', src);
        }, 350);
      }
    }
    body.appendChild(fragment);
    if (transient) {
      body.prepend(h('p', {
        class: 'reader-rail-retry-note muted',
        role: 'status',
        'aria-live': 'polite',
        'aria-atomic': 'true',
        text: '본문은 표시했습니다. 원문 좌표 연결을 잠시 후 다시 시도합니다.',
      }));
    }
    typesetMath(body);
    applyStoredHighlights(page, body);
  } else if (pages.length === 1 && readerTotal() > 1) {
    // 서버가 페이지 구분 없이 한 장으로 렌더한 문서 — 본문은 1페이지에 전부 있다.
    body.appendChild(h('p', {
      class: 'muted',
      text: '이 문서에는 페이지 구분 정보가 없습니다 — 본문 전체는 1페이지에 표시됩니다.',
    }));
  } else {
    body.appendChild(h('p', { class: 'muted', text: '이 페이지에는 표시할 본문이 없습니다.' }));
  }
  // 언어 전환/일시 실패 뒤 현재 언어 좌표가 없으면 이전 bbox를 남기지 않는다.
  renderPageOverlay(page);
  paintReaderFindPage(page);
  state.readerRailIndexDirty = true;
  return true;
}

// 한 페이지의 레일 내용을 채운다 (정렬 → 카드, 없으면 /html 섹션 폴백).
export function renderRailPage(page) {
  const section = state.readerRailEls.get(page);
  if (!section) return;
  const body = section.lastElementChild;
  const cache = state.readerAlignments[readerLangKey()];
  const pages = state.readerPages[readerLangKey()] || [];
  if (!cache.has(page)) return; // 아직 미도착 — 먼저 받은 본문을 유지
  const alignment = cache.get(page);
  dropReaderSelectionIn(body, page);
  body.textContent = '';
  delete section.dataset.transient;

  if (alignment && alignment.blocks.length) {
    section.dataset.mode = 'aligned';
    for (const [index, block] of alignment.blocks.entries()) {
      const card = readerBlockCard(block, index, page);
      state.readerCardEls.set(block.id, card);
      body.appendChild(card);
    }
    renderPageOverlay(page);
    applyStoredHighlights(page, body);
    paintReaderFindPage(page);
  } else {
    renderRailFlowContent(page, section, body, pages);
  }
  state.readerRailIndexDirty = true;
  // 활성 블록 표시는 새로 만든 카드(readerBlockCard)와 이 페이지 박스(renderPageOverlay)가
  // 스스로 붙인다 — 페이지 하나를 그릴 때마다 레일 전체 카드를 훑지 않는다(O(K²) 방지).
  syncReaderInteractiveTabStops();
  updateReaderRailStatus();
}


// 한 페이지의 bbox 오버레이 버튼을 (다시) 그린다. 창 밖에서 걷어냈다가 돌아올 때도
// 같은 경로를 탄다 — 좌표는 %라 이미지 로드 여부와 무관하다.
export function renderPageOverlay(page) {
  const section = state.readerPageEls.get(page);
  if (!section) return;
  const overlay = section.querySelector('.reader-map-overlay');
  if (!overlay) return;
  overlay.textContent = '';
  // 개별(sync off) 모드의 레일 스크롤은 좌측 페이지를 세운 채 먼 페이지 정렬을
  // 계속 불러온다 — keep 창 밖까지 그리면 hydrate의 걷어내기가 돌지 않아
  // 좌측 스테이지에 오버레이 버튼이 무제한 쌓인다(Tab 순환·히트 테스트 저하).
  if (!overlayInKeepWindow(page, state.readerPage, readerTotal())) return;
  const alignment = state.readerAlignments[readerLangKey()].get(page);
  if (!alignment || !alignment.blocks.length) return;
  for (const [index, block] of alignment.blocks.entries()) {
    const box = h('button', {
      class: 'reader-map-box',
      type: 'button',
      tabindex: page === state.readerPage ? '0' : '-1',
      'data-block-id': block.id,
      'aria-label': `${page}페이지 ${index + 1}번 ${alignmentTypeLabel(block.type)}: ${block.source.slice(0, 90)}`,
      title: `${index + 1} · ${block.source.slice(0, 120)}`,
    });
    box.appendChild(h("span", { class: "source-text", text: block.source, "aria-hidden": "true" }));
    box.style.left = `${block.rect.left}%`;
    box.style.top = `${block.rect.top}%`;
    box.style.width = `${block.rect.width}%`;
    box.style.height = `${block.rect.height}%`;
    if (block.id === state.readerActiveBlock) {
      box.classList.add('is-active');
      box.setAttribute('aria-pressed', 'true');
    }
    overlay.appendChild(box);
  }
}

export function updateReaderRailStatus() {
  const cache = state.readerAlignments[readerLangKey()];
  const alignment = cache.get(state.readerPage);
  if (alignment && alignment.blocks.length) {
    el.readerMapStatus.textContent = readerLangKey() === 'ko'
      ? '한국어 ↔ 원문 좌표'
      : '원문 텍스트 ↔ 원문 좌표';
    el.readerActivity.textContent = `${state.readerPage}쪽 · ${alignment.blocks.length}개 블록`;
    return;
  }
  if (!cache.has(state.readerPage)) {
    el.readerMapStatus.textContent = '원문 좌표 연결 중…';
    el.readerActivity.textContent = '불러오는 중';
    return;
  }
  el.readerMapStatus.textContent = '흐름형 본문';
  el.readerActivity.textContent = '좌표 정보 없음';
}

// 레일 스크롤 → 페이지/블록 역산을 위한 위치 색인. 레이아웃이 바뀔 때만
// getBoundingClientRect를 호출하고, 매 scroll frame에는 페이지 이진 탐색만 한다.
// 카드 좌표는 여기서 미리 재지 않는다 — 장문서에서 수천 개의 카드를 매 재색인마다
// 재면 페이지 하나가 도착할 때마다 O(전체 카드) rect 계산이 든다(readerRailCardEntries).
export function readerRailLayoutIndex() {
  if (!state.readerRailIndexDirty) {
    return { bands: state.readerRailBands, byPage: state.readerRailIndexByPage };
  }
  const rail = el.readerContent;
  const origin = rail.getBoundingClientRect().top - rail.scrollTop;
  const bands = [];
  for (const [page, section] of state.readerRailEls) {
    const rect = section.getBoundingClientRect();
    bands.push({ page, top: rect.top - origin, height: rect.height });
  }
  bands.sort((a, b) => a.top - b.top);
  state.readerRailBands = bands;
  state.readerRailIndexByPage = new Map(); // 페이지별 카드 좌표는 요청 시 채운다
  state.readerRailIndexDirty = false;
  return { bands, byPage: state.readerRailIndexByPage };
}

// 한 페이지의 카드 위치 색인(레일 스크롤 좌표계). 색인이 무효화되면 함께 버려진다.
export function readerRailCardEntries(page) {
  const byPage = state.readerRailIndexByPage;
  const cached = byPage.get(page);
  if (cached) return cached;
  const section = state.readerRailEls.get(page);
  if (!section) return [];
  const rail = el.readerContent;
  const origin = rail.getBoundingClientRect().top - rail.scrollTop;
  const entries = [];
  for (const card of section.querySelectorAll('.reader-map-card[data-block-id]')) {
    entries.push({ id: card.dataset.blockId, top: card.getBoundingClientRect().top - origin });
  }
  entries.sort((a, b) => a.top - b.top);
  byPage.set(page, entries);
  return entries;
}

/* ── 좌표 블록 강조 ───────────────────────────────────────────────── */

export function readerMappingNodes(id) {
  const safeId = typeof CSS !== 'undefined' && CSS.escape ? CSS.escape(id) : id.replace(/["\\]/g, '\\$&');
  return {
    card: el.readerContent.querySelector(`[data-block-id="${safeId}"]`),
    box: el.readerPageStage.querySelector(`.reader-map-box[data-block-id="${safeId}"]`),
  };
}

export function scrollReaderMappingTarget(target, container) {
  if (!target || !container) return;
  // scrollIntoView는 조상 스크롤 컨테이너(.main·문서)까지 함께 움직이므로 해당
  // 패널 좌표만 계산한다.
  const offset = target.getBoundingClientRect().top - container.getBoundingClientRect().top;
  const top = container.scrollTop + offset - container.clientHeight * 0.35;
  if (container === el.readerContent) quietRail(); else quietPane();
  container.scrollTo({ top: Math.max(0, top), behavior: readerScrollBehavior() });
}

export function setReaderActiveBlock(id, scrollTarget) {
  state.readerActiveBlock = id || '';
  for (const node of el.readerContent.querySelectorAll('.reader-map-card[data-block-id]')) {
    const active = node.dataset.blockId === state.readerActiveBlock;
    node.classList.toggle('is-active', active);
    if (active) node.setAttribute('aria-current', 'true');
    else node.removeAttribute('aria-current');
  }
  for (const node of el.readerPageStage.querySelectorAll('.reader-map-box[data-block-id]')) {
    const active = node.dataset.blockId === state.readerActiveBlock;
    node.classList.toggle('is-active', active);
    node.setAttribute('aria-pressed', active ? 'true' : 'false');
  }
  if (!id || !scrollTarget) return;
  const nodes = readerMappingNodes(id);
  const target = scrollTarget === 'card' ? nodes.card : nodes.box;
  if (!target && scrollTarget === 'box' && nodes.card) {
    // 긴 문서에서는 먼 페이지 overlay를 lazy-unmount한다. 레일 카드의 원문 보기
    // 클릭 시 해당 페이지를 먼저 hydrate하고 다음 frame에 새 bbox로 이동한다.
    const page = Number(nodes.card.dataset.page) || state.readerPage;
    setReaderPage(page);
    requestAnimationFrame(() => {
      scrollReaderMappingTarget(readerMappingNodes(id).box, el.readerPagePane);
    });
    return;
  }
  if (!target) return;
  const container = scrollTarget === 'card' ? el.readerContent : el.readerPagePane;
  scrollReaderMappingTarget(target, container);
}

export function previewReaderBlock(id, on) {
  if (!id) return;
  const nodes = readerMappingNodes(id);
  if (nodes.card) nodes.card.classList.toggle('is-hovered', on);
  if (nodes.box) nodes.box.classList.toggle('is-hovered', on);
}

/* ── 문서 렌더 + 페이지 이동 ──────────────────────────────────────── */

// 리더 진입/언어 전환/총 페이지 확정 시의 단일 진입점.
export function renderReaderDocument() {
  const id = state.currentJobId;
  if (!id) return;
  const pages = state.readerPages[readerLangKey()];
  if (!pages) return;
  const total = readerTotal();
  state.readerPage = clampReaderPage(state.readerPage, total);

  const builtStack = buildReaderPageStack();
  const builtRail = buildReaderRailStack();
  syncReaderFind();
  el.readerVisualLabel.textContent = state.currentLang === 'ko'
    ? '원문 PDF · 한국어 대조'
    : '원문 PDF · 좌표 기준면';
  el.readerRailTitle.textContent = state.currentLang === 'ko'
    ? '원문 위치와 연결된 한국어'
    : '원문 위치와 연결된 텍스트';

  // 레일을 새로 만들었으면 캐시된 페이지를 즉시 전부 그린다(언어 전환 등). 탭 재활성화·
  // 뷰어 열기처럼 레일이 그대로면 아직 빈 섹션만 채운다 — 전 페이지 재렌더는 KaTeX
  // 재조판·하이라이트 소실·포커스 소실을 부른다(frontend-5).
  const cache = state.readerAlignments[readerLangKey()];
  const rendered = (page) => {
    const section = state.readerRailEls.get(page);
    return !!(section && section.dataset.mode && section.dataset.mode !== 'awaiting-alignment');
  };
  for (const page of railPagesToRender(cache.keys(), builtRail, rendered)) renderRailPage(page);

  hydrateReaderPages();
  observeReaderResize();
  renderReaderPage();
  const focus = !builtStack && builtRail && state.readerSync ? readerViewportFocus() : null;
  if (focus && focus.page === state.readerPage) {
    remeasureReaderWithAnchor(focus); // 원문 면은 그대로다 — 보던 자리에 새 본문을 맞춘다
  } else if (builtStack || builtRail) {
    requestAnimationFrame(() => {
      measureReaderBands();
      scrollReaderToPage(state.readerPage, 'auto');
    });
  } else {
    scheduleReaderMeasure();
  }
}

// 컨트롤 바/썸네일/목차/진행률을 현재 페이지에 맞춘다 (스크롤은 건드리지 않는다).
export function renderReaderPage() {
  const total = readerTotal();
  const n = clampReaderPage(state.readerPage, total);
  state.readerPage = n;
  el.readerPageInput.value = String(n);
  el.readerPageInput.max = String(total);
  el.readerTotal.textContent = String(total);
  el.readerPrev.disabled = n <= 1;
  el.readerNext.disabled = n >= total;
  syncReaderAnchorIds();
  syncReaderInteractiveTabStops();
  renderReaderOutline();
  renderViewerThumbnails();
  updateReaderProgress();
  updateReaderRailStatus();
  updateReaderResearchTools();
}

// #reader-image / #reader-map-overlay 는 "현재 페이지"를 가리키는 안정 앵커다.
// 연속 스택에서도 같은 뜻을 유지하도록 현재 페이지 노드로 id를 옮긴다
// (외부 도구·e2e·스크린리더가 이 두 앵커로 현재 페이지를 찾는다).
export function syncReaderAnchorIds() {
  const previousImage = document.getElementById('reader-image');
  const previousOverlay = document.getElementById('reader-map-overlay');
  const section = state.readerPageEls.get(state.readerPage);
  const image = section ? section.querySelector('.reader-page-image') : null;
  const overlay = section ? section.querySelector('.reader-map-overlay') : null;
  if (previousImage && previousImage !== image) previousImage.removeAttribute('id');
  if (previousOverlay && previousOverlay !== overlay) previousOverlay.removeAttribute('id');
  if (image) image.id = 'reader-image';
  if (overlay) overlay.id = 'reader-map-overlay';
  el.readerImage = image;
  el.readerMapOverlay = overlay;
}

// 레일에서 Tab 순환에 열어 둘 페이지 — 연동이면 원문 면 기준, 개별이면 레일 기준.
export function readerRailFocusPage() {
  return state.readerSync ? state.readerPage : state.readerRailPage;
}

export function setRailLocateTabIndex(page, value) {
  const section = state.readerRailEls.get(page);
  if (!section) return;
  for (const node of section.querySelectorAll('.reader-map-locate')) node.tabIndex = value;
}

// 연속 스택에서 화면 밖 페이지의 수백 bbox/"원문 보기" 버튼이 Tab 순환에
// 누적되지 않게 현재 페이지의 매핑 컨트롤만 키보드 탐색에 연다. 포인터 클릭과
// 프로그램적 locate는 tabindex=-1에서도 그대로 동작한다.
// 레일 쪽은 전체 카드를 훑지 않고 직전/현재 페이지 섹션만 손댄다 — 장문서에서
// 페이지가 바뀔 때마다 O(전체 카드) 순회가 되지 않게. (새로 그린 카드는
// readerBlockCard가 같은 기준(readerRailFocusPage)으로 tabindex를 붙인다.)
export function syncReaderInteractiveTabStops() {
  for (const node of el.readerPageStage.querySelectorAll('.reader-map-box[data-block-id]')) {
    const page = Number(node.closest('.reader-page')?.dataset.page) || 0;
    node.tabIndex = page === state.readerPage ? 0 : -1;
  }
  const railPage = readerRailFocusPage();
  if (state.readerRailTabPage && state.readerRailTabPage !== railPage) {
    setRailLocateTabIndex(state.readerRailTabPage, -1);
  }
  setRailLocateTabIndex(railPage, 0);
  state.readerRailTabPage = railPage;
}

export function updateReaderProgress() {
  const total = readerTotal();
  const pane = el.readerPagePane;
  let ratio = total > 1 ? (state.readerPage - 1) / (total - 1) : 1;
  if (pane && pane.scrollHeight > pane.clientHeight) {
    ratio = pane.scrollTop / (pane.scrollHeight - pane.clientHeight);
  }
  el.readerProgressFill.style.width = `${Math.min(100, Math.max(0, ratio * 100))}%`;
}

/* ── 이미지 로드/실패 (스택 위임) ─────────────────────────────────── */

// load/error는 버블링하지 않는다 — 스테이지에서 캡처 단계로 받는다.
export function onReaderStackLoad(ev) {
  const image = ev.target;
  if (!image || image.tagName !== 'IMG' || !image.classList.contains('reader-page-image')) return;
  const section = image.parentElement;
  // 원본 PNG fallback 성공 상태는 이 hydration 창 안에서 유지한다. 이를 지우면
  // 다음 hydrate가 실패한 facsimile URL로 되돌려 404→대기→fallback을 반복한다.
  if (image.dataset.retried !== 'source') delete image.dataset.retried;
  if (section) {
    section.classList.remove('is-failed');
    const page = Number(section.dataset.page) || 0;
    if (rememberReaderPageSize(page, image.naturalWidth, image.naturalHeight)) {
      scheduleReaderMeasure();
    }
  }
}

// 페이지별 3단 폴백: (1) 1.5초 뒤 캐시버스트 재시도 → (2) 렌더 단계 원본 PNG
// (/files/pages/…, layout.json에 구멍이 나도 존재한다) → (3) 자리표시자.
// 타이머는 페이지별로 따로 잡는다 — 전역 단일 타이머면 두 장이 동시에 실패할 때
// 서로의 재시도를 지운다.
export function onReaderStackError(ev) {
  const image = ev.target;
  if (!image || image.tagName !== 'IMG' || !image.classList.contains('reader-page-image')) return;
  const url = image.dataset.url;
  if (!url) return; // 창 밖으로 나가며 src를 뗀 경우
  const section = image.parentElement;
  const page = section ? Number(section.dataset.page) || 0 : 0;
  const stage = image.dataset.retried || '';
  if (!stage) {
    image.dataset.retried = 'bust';
    const timer = setTimeout(() => {
      state.readerImgTimers.delete(page);
      if (image.dataset.url !== url) return; // 페이지/잡 전환됨
      image.src = `${url}${url.includes('?') ? '&' : '?'}r=${Date.now()}`;
    }, 1500);
    clearTimeout(state.readerImgTimers.get(page));
    state.readerImgTimers.set(page, timer);
    return;
  }
  if (stage === 'bust' && page && state.currentJobId) {
    image.dataset.retried = 'source';
    state.readerSourceImagePages.add(page);
    const fallback = livePageImageUrl(state.currentJobId, page);
    image.dataset.url = fallback;
    image.src = fallback;
    return;
  }
  if (section) section.classList.add('is-failed');
}
