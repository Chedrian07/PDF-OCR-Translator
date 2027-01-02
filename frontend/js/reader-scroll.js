import {
  READER_FOCUS_RATIO, READER_SYNC_KEY, READER_SYNC_QUIET_MS, READER_ZOOM_KEY, READER_ZOOM_MAX,
  READER_ZOOM_MIN, readerPosKey,
} from './constants.js';
import {
  blockAtFraction, clampReaderPage, railAnchorFrom, railAnchorTarget, readerFocusAt,
  readerRailBandAt,
} from './core.js';
import { el, state } from './state.js';
import { localGet, localSet, nowMs } from './ui.js';
import { syncViewerSearch } from './viewer.js';
import { readerLangKey, readerTotal } from './reader-document.js';
import { loadReaderAlignmentWindow } from './reader-alignment.js';
import {
  hydrateReaderPages, readerRailLayoutIndex, readerRailCardEntries, renderReaderPage,
  syncReaderInteractiveTabStops, updateReaderProgress,
} from './reader-render.js';
import { followReaderFind, stopFollowingReaderFind } from './reader-find.js';

// 레일 레이아웃이 바뀌기 직전의 스크롤 앵커. 개별(sync off) 모드에서만 의미가
// 있다 — 연동 모드는 원문 면 눈높이가 기준이라 앵커가 필요 없다.
export function captureRailAnchor() {
  const rail = el.readerContent;
  if (state.readerSync || !rail) return null;
  const layout = readerRailLayoutIndex();
  const anchor = railAnchorFrom(layout.bands, rail.scrollTop, rail.clientHeight);
  // 마지막 앵커를 남긴다 — 렌더 경로가 아닌 늦은 이미지 로드(watchRailLateLayout)도
  // 이 위치로 되돌려야 개별 모드에서 읽던 문단이 아래로 밀리지 않는다.
  state.readerRailAnchor = anchor;
  return anchor;
}

// 원문 면의 현재 눈높이에 레일을 다시 맞춘다 (레일 레이아웃이 바뀐 뒤 호출).
// 개별 모드에서는 대신 captureRailAnchor()로 잡아 둔 위치를 되돌린다.
export function resyncRailToSource(anchor) {
  if (readerJumpActive() || followReaderFind()) return;
  if (!state.readerSync) { restoreRailAnchor(anchor); return; }
  if (!state.readerBands.length) return;
  const pane = el.readerPagePane;
  syncRailFromSource(readerFocusAt(
    state.readerBands, pane.scrollTop + pane.clientHeight * READER_FOCUS_RATIO,
  ));
}

// 렌더로 늘어난 레일 높이만큼 밀린 스크롤을 앵커 위치로 되돌린다.
export function restoreRailAnchor(anchor) {
  const rail = el.readerContent;
  if (!anchor || !rail) return;
  state.readerRailIndexDirty = true; // 방금 렌더로 밴드가 바뀌었다
  const next = railAnchorTarget(readerRailLayoutIndex().bands, anchor);
  if (next == null || Math.abs(next - rail.scrollTop) < 4) return;
  quietRail();
  rail.scrollTop = next;
}

// 스크롤 좌표계(pane.scrollTop 기준)에서의 페이지 밴드를 실측한다.
export function measureReaderBands() {
  const pane = el.readerPagePane;
  if (!pane || !state.readerPageEls.size) { state.readerBands = []; return false; }
  // 숨겨진 탭/display:none 상태의 0px rect로 정상 밴드를 덮어쓰면 다음 진입 때
  // 현재 페이지와 이어읽기 위치가 1쪽으로 오염된다. 보이는 시점의 observer가 재측정.
  if (!pane.isConnected || pane.getClientRects().length === 0 ||
      pane.clientWidth <= 0 || pane.clientHeight <= 0) return false;
  const paneTop = pane.getBoundingClientRect().top;
  const scrollTop = pane.scrollTop;
  const bands = [];
  for (const [page, section] of state.readerPageEls) {
    const rect = section.getBoundingClientRect();
    bands.push({ page, top: rect.top - paneTop + scrollTop, height: rect.height });
  }
  if (!bands.length || bands.every((band) => band.height <= 0)) return false;
  bands.sort((a, b) => a.page - b.page);
  state.readerBands = bands;
  return true;
}

export function readerViewportFocus() {
  const pane = el.readerPagePane;
  if (!pane || !state.readerBands.length || pane.clientHeight <= 0) return null;
  return readerFocusAt(
    state.readerBands, pane.scrollTop + pane.clientHeight * READER_FOCUS_RATIO,
  );
}

export function restoreReaderMeasureAnchor(anchor) {
  if (!anchor) return;
  const pane = el.readerPagePane;
  const band = state.readerBands.find((candidate) => candidate.page === anchor.page);
  if (!pane || !band) return;
  const next = Math.max(0, Math.round(
    band.top + band.height * anchor.fraction - pane.clientHeight * READER_FOCUS_RATIO,
  ));
  quietPane();
  pane.scrollTop = next;
  state.readerPage = clampReaderPage(anchor.page, readerTotal());
  state.readerLastFocus = { page: state.readerPage, fraction: anchor.fraction };
  renderReaderPage();
  hydrateReaderPages();
  if (!followReaderFind() && state.readerSync) syncRailFromSource(anchor);
}

export function remeasureReaderWithAnchor(anchor, after) {
  // 빠른 줌 연타는 마지막 측정 하나로 합치고, 잡 전환 뒤 이전 잡의 앵커가 새
  // 문서에 주입되지 않도록 job/stack 서명을 함께 고정한다.
  if (state.readerAnchorRaf) cancelAnimationFrame(state.readerAnchorRaf);
  const jobId = state.currentJobId;
  const stackKey = state.readerStackKey;
  state.readerAnchorRaf = requestAnimationFrame(() => {
    state.readerAnchorRaf = 0;
    if (state.currentJobId !== jobId || state.readerStackKey !== stackKey) return;
    if (measureReaderBands()) {
      if (anchor) restoreReaderMeasureAnchor(anchor);
      else scrollReaderToPage(state.readerPage, 'auto');
    } else if (anchor) {
      // 탭이 숨겨진 동안이면 다음 visible ResizeObserver/진입 측정에 넘긴다.
      state.readerMeasureAnchor = anchor;
    }
    if (typeof after === 'function') after();
  });
}

export function scheduleReaderMeasure() {
  // ResizeObserver는 크기가 이미 바뀐 뒤 호출되지만 state.readerBands는 직전
  // 레이아웃 좌표다. 그 좌표에서 의미 위치(page+fraction)를 잡아 새 높이에 remap한다.
  if (!state.readerMeasureAnchor && !state.readerScrollTarget) {
    state.readerMeasureAnchor = readerViewportFocus();
  }
  if (state.readerMeasureRaf) return;
  const needsInitialLanding = state.readerBands.length === 0;
  state.readerMeasureRaf = requestAnimationFrame(() => {
    state.readerMeasureRaf = 0;
    const anchor = state.readerMeasureAnchor;
    state.readerMeasureAnchor = null;
    if (!measureReaderBands()) return;
    if (anchor) restoreReaderMeasureAnchor(anchor);
    else if (needsInitialLanding) scrollReaderToPage(state.readerPage, 'auto');
  });
}

export function readerScrollBehavior() {
  const reduce = typeof window !== 'undefined' && window.matchMedia
    && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  return reduce ? 'auto' : 'smooth';
}

// 우리가 만든 스크롤은 그 면의 핸들러만 잠시 재운다 (핑퐁 방지). 양쪽을 하나의
// 플래그로 묶으면 사용자가 계속 굴리는 동안 따라오는 쪽이 뒤처진다 — 면별로 나눈다.
export function quietPane() { state.readerPaneQuietUntil = nowMs() + READER_SYNC_QUIET_MS; }
export function quietRail() { state.readerRailQuietUntil = nowMs() + READER_SYNC_QUIET_MS; }
export function paneQuiet() { return nowMs() < state.readerPaneQuietUntil; }
export function railQuiet() { return nowMs() < state.readerRailQuietUntil; }

// 페이지 점프. 이동 중에는 좌우 동기화를 통째로 멈춘다 — 동기화가 pane.scrollTop을
// 쓰면 진행 중인 smooth 스크롤이 그 자리에서 취소돼 엉뚱한 페이지에 멈춘다.
// 먼 거리는 즉시 이동(실제 PDF 뷰어와 같은 감각), 인접 페이지만 부드럽게.
export function scrollReaderToPage(page, behavior) {
  if (!state.readerBands.length) measureReaderBands();
  const band = state.readerBands.find((b) => b.page === page);
  if (!band) return;
  const top = Math.max(0, band.top - 2);
  const far = Math.abs(page - readerFocusAt(state.readerBands, el.readerPagePane.scrollTop).page) > 2;
  const mode = behavior === 'auto' || far ? 'auto' : behavior || 'auto';
  const life = mode === 'auto' ? 400 : 1200;
  state.readerScrollTarget = { page, top, until: nowMs() + life };
  // 스크롤 이벤트가 더 오지 않는 경우(즉시 이동·짧은 문서)에도 반드시 풀린다.
  clearTimeout(state.readerJumpTimer);
  state.readerJumpTimer = setTimeout(() => {
    state.readerJumpTimer = 0;
    if (!state.readerScrollTarget) return;
    state.readerScrollTarget = null;
    updateReaderPositionFromScroll();
  }, life + 60);
  quietPane();
  quietRail();
  el.readerPagePane.scrollTo({ top, behavior: mode });
  scrollRailToPage(page, mode);
}

// 사용자가 직접 굴리면 진행 중인 점프를 즉시 포기한다 — 입력이 항상 이긴다.
export function cancelReaderJump(ev) {
  // 프로그램적 점프 직후라도 사용자가 직접 잡은 면은 quiet 기간을 즉시 끝낸다.
  // 그렇지 않으면 짧은 휠/트랙패드 입력이 260ms 안에 끝났을 때 반대편이 영구히
  // 뒤처지고, 다음 스크롤이 있을 때까지 다시 맞춰지지 않는다.
  if (ev && ev.currentTarget === el.readerPagePane) state.readerPaneQuietUntil = 0;
  if (ev && ev.currentTarget === el.readerContent) state.readerRailQuietUntil = 0;
  if (ev) stopFollowingReaderFind();
  if (!state.readerScrollTarget) return;
  state.readerScrollTarget = null;
  clearTimeout(state.readerJumpTimer);
  state.readerJumpTimer = 0;
}



// 점프가 아직 진행 중인가 (도착했거나 기한이 지나면 해제).
export function readerJumpActive() {
  const target = state.readerScrollTarget;
  if (!target) return false;
  const arrived = Math.abs(el.readerPagePane.scrollTop - target.top) < 6;
  if (arrived || nowMs() > target.until) {
    state.readerScrollTarget = null;
    clearTimeout(state.readerJumpTimer);
    state.readerJumpTimer = 0;
    if (arrived) {
      state.readerPage = clampReaderPage(target.page, readerTotal());
      renderReaderPage();
      hydrateReaderPages();
    }
    return false;
  }
  return true;
}

export function scrollRailToPage(page, behavior) {
  const section = state.readerRailEls.get(page);
  if (!section) return;
  const rail = el.readerContent;
  const top = section.getBoundingClientRect().top - rail.getBoundingClientRect().top + rail.scrollTop;
  rail.scrollTo({ top: Math.max(0, top - 2), behavior: behavior || 'auto' });
}

// 레일을 range가 읽는 줄에 오도록 옮기고, 연동이면 원문 면도 같은 자리에 맞춘다. 페이지 이동의
// 스크롤 목표는 버린다 — 남겨 두면 이동이 끝날 때 페이지 맨 위로 되돌아간다.
export function scrollRailToRange(range, page) {
  const rail = el.readerContent;
  const section = state.readerRailEls.get(page);
  const from = range.startContainer.parentElement;
  if (!section || !from) return;
  cancelReaderJump();
  // 폭이 넘치는 표 안의 글자는 그 표부터 옆으로 옮긴다.
  for (let box = from; box && box !== rail; box = box.parentElement) {
    if (box.scrollWidth <= box.clientWidth) continue;
    const rect = range.getBoundingClientRect();
    const view = box.getBoundingClientRect();
    if (rect.left < view.left || rect.right > view.right) box.scrollLeft += rect.left - view.left - 16;
  }
  const rect = range.getBoundingClientRect();
  const top = rail.scrollTop + rect.top - rail.getBoundingClientRect().top
    - rail.clientHeight * READER_FOCUS_RATIO;
  quietRail();
  rail.scrollTo({ top: Math.max(0, Math.round(top)), behavior: 'auto' });
  state.readerRailAnchor = null;
  if (!state.readerSync) return;
  const alignment = state.readerAlignments[readerLangKey()].get(page);
  const card = from.closest('.reader-map-card[data-block-id]');
  const block = card && alignment && alignment.blocks.find((b) => b.id === card.dataset.blockId);
  const area = section.getBoundingClientRect();
  const fraction = block ? block.rect.top / 100
    : area.height > 0 ? (range.getBoundingClientRect().top - area.top) / area.height : 0;
  const band = state.readerBands.find((b) => b.page === page);
  if (!band) return;
  const pane = el.readerPagePane;
  quietPane();
  pane.scrollTo({
    top: Math.max(0, Math.round(band.top + band.height * Math.min(1, Math.max(0, fraction))
      - pane.clientHeight * READER_FOCUS_RATIO)),
    behavior: 'auto',
  });
}

// 페이지 컨트롤(◀▶·번호 입력·썸네일·목차)의 단일 착지점 — 그 페이지로 스크롤.
export function setReaderPage(n, behavior = readerScrollBehavior(), record = true) {
  if (!state.readerPages[readerLangKey()]) return; // 본문 로드 전 — 컨트롤 비활성 상태
  stopFollowingReaderFind();
  // A direct navigation supersedes any pending layout restoration.
  state.readerMeasureAnchor = null;
  if (state.readerAnchorRaf) cancelAnimationFrame(state.readerAnchorRaf);
  state.readerAnchorRaf = 0;
  const next = clampReaderPage(n, readerTotal());
  state.readerPage = next;
  state.readerLastFocus = { page: next, fraction: 0 };
  if (state.viewerOpen) state.viewerIntent.page = next;
  renderReaderPage();
  hydrateReaderPages();
  scrollReaderToPage(next, behavior);
  if (state.viewerOpen) {
    syncViewerSearch();
    if (record && !state.evidenceOrigin) {
      el.readerPagePane.dispatchEvent(new CustomEvent('readingpage', { detail: next }));
    }
  }
  saveReaderPosition();
}

/* ── 스크롤 추적 + 좌우 동기화 ────────────────────────────────────── */

// 원문 면의 스크롤 위치 → 현재 페이지/진행률 반영 (+ 필요한 창 hydrate).
export function updateReaderPositionFromScroll() {
  const pane = el.readerPagePane;
  if (!pane || !state.readerBands.length) return;
  const focus = readerFocusAt(state.readerBands, pane.scrollTop + pane.clientHeight * READER_FOCUS_RATIO);
  state.readerLastFocus = focus;
  const changed = focus.page !== state.readerPage;
  state.readerPage = focus.page;
  if (changed) {
    if (state.viewerOpen) {
      state.viewerIntent.page = focus.page;
      scheduleViewerSearchSync(); // 스크롤 한 번에 replaceState 수십 번을 막는다
    }
    hydrateReaderPages(); // 앵커 id를 옮기기 전에 현재 페이지 이미지를 먼저 붙인다
    renderReaderPage();
    saveReaderPosition();
  } else {
    updateReaderProgress();
  }
  return focus;
}

// 스크롤 중 주소창 갱신은 트레일링 디바운스 — 브라우저의 replaceState 빈도 제한에
// 걸리지 않게 하고, 뒤로가기 히스토리도 오염시키지 않는다.
export function scheduleViewerSearchSync() {
  clearTimeout(state.readerUrlTimer);
  state.readerUrlTimer = setTimeout(() => {
    state.readerUrlTimer = 0;
    if (state.viewerOpen) syncViewerSearch();
  }, 250);
}

export function onReaderPaneScroll() {
  if (state.readerScrollRaf) return;
  state.readerScrollRaf = requestAnimationFrame(() => {
    state.readerScrollRaf = 0;
    if (readerJumpActive()) { updateReaderProgress(); return; }
    const focus = updateReaderPositionFromScroll();
    if (!focus || !state.readerSync || paneQuiet()) return;
    syncRailFromSource(focus);
  });
}

export function onReaderRailScroll() {
  if (state.readerRailRaf) return;
  state.readerRailRaf = requestAnimationFrame(() => {
    state.readerRailRaf = 0;
    updateReaderRailPageFromScroll();
    captureRailAnchor(); // 개별 모드의 최신 위치 — 늦은 이미지 로드가 이 자리로 되돌린다
    if (!state.readerSync || railQuiet() || readerJumpActive()) return;
    syncSourceFromRail();
  });
}

export function updateReaderRailPageFromScroll() {
  const rail = el.readerContent;
  const layout = readerRailLayoutIndex();
  const band = readerRailBandAt(
    layout.bands, rail.scrollTop + rail.clientHeight * READER_FOCUS_RATIO,
  );
  if (!band || band.page === state.readerRailPage) return band;
  state.readerRailPage = band.page;
  syncReaderInteractiveTabStops();
  // 개별 스크롤에서는 좌측 페이지가 멈춰 있다 — 레일이 보고 있는 창을 직접
  // 로드하지 않으면 좌측 ±READER_HYDRATE_RADIUS 밖이 영원히 '불러오는 중…'으로 남는다.
  if (!state.readerSync && state.currentJobId) {
    loadReaderAlignmentWindow(state.currentJobId, state.currentLang, band.page);
  }
  return band;
}

// 원문 → 번역: 지금 보고 있는 좌표 블록의 카드를 같은 눈높이에 놓는다.
export function syncRailFromSource(focus) {
  const rail = el.readerContent;
  if (state.readerRailPage !== focus.page) {
    state.readerRailPage = focus.page;
    syncReaderInteractiveTabStops();
  }
  const cache = state.readerAlignments[readerLangKey()];
  const alignment = cache.get(focus.page);
  let top = null;
  if (alignment && alignment.blocks.length) {
    const blockId = blockAtFraction(alignment.blocks, focus.fraction);
    const card = blockId && state.readerCardEls.get(blockId);
    if (card && card.isConnected) {
      top = card.getBoundingClientRect().top - rail.getBoundingClientRect().top + rail.scrollTop
        - rail.clientHeight * READER_FOCUS_RATIO;
    }
  }
  if (top == null) {
    const section = state.readerRailEls.get(focus.page);
    if (!section) return;
    const base = section.getBoundingClientRect().top - rail.getBoundingClientRect().top + rail.scrollTop;
    top = base + section.offsetHeight * focus.fraction - rail.clientHeight * READER_FOCUS_RATIO;
  }
  const next = Math.max(0, Math.round(top));
  if (Math.abs(next - rail.scrollTop) < 4) return;
  quietRail();
  rail.scrollTop = next;
}

// 번역 → 원문: 눈높이의 카드가 가리키는 bbox를 원문 면의 같은 높이로 올린다.
export function syncSourceFromRail() {
  const rail = el.readerContent;
  const pane = el.readerPagePane;
  const focusY = rail.scrollTop + rail.clientHeight * READER_FOCUS_RATIO;
  const layout = readerRailLayoutIndex();
  const railBand = readerRailBandAt(layout.bands, focusY);
  if (!railBand) return;
  const page = railBand.page;

  // 좌표 카드가 아직 없거나 이 페이지가 흐름형이면 페이지 안 진행률로 맞춘다.
  let fraction = railBand.height > 0
    ? Math.min(1, Math.max(0, (focusY - railBand.top) / railBand.height)) : 0;
  const alignment = state.readerAlignments[readerLangKey()].get(page);
  if (alignment && alignment.blocks.length) {
    const pageEntries = readerRailCardEntries(page);
    let entry = pageEntries[0] || null;
    for (const item of pageEntries) {
      if (item.top <= focusY) entry = item;
      else break;
    }
    const block = entry && alignment.blocks.find((candidate) => candidate.id === entry.id);
    if (block) fraction = Math.min(1, Math.max(0, block.rect.top / 100));
  }
  const band = state.readerBands.find((b) => b.page === page);
  if (!band) return;
  const next = Math.max(0, Math.round(band.top + band.height * fraction - pane.clientHeight * READER_FOCUS_RATIO));
  if (Math.abs(next - pane.scrollTop) >= 4) {
    quietPane();
    pane.scrollTop = next;
  }
  const changed = page !== state.readerPage;
  state.readerPage = page;
  state.readerLastFocus = { page, fraction };
  if (changed) {
    if (state.viewerOpen) {
      state.viewerIntent.page = page;
      scheduleViewerSearchSync();
    }
    renderReaderPage();
    hydrateReaderPages();
    saveReaderPosition();
  }
}

export function setReaderSync(on) {
  state.readerSync = !!on;
  localSet(READER_SYNC_KEY, state.readerSync ? '1' : '0');
  el.readerSync.setAttribute('aria-pressed', state.readerSync ? 'true' : 'false');
  el.readerSync.classList.toggle('is-off', !state.readerSync);
  el.readerSync.textContent = state.readerSync ? '연동' : '개별';
  el.readerSync.title = state.readerSync
    ? '원문과 번역문의 스크롤을 같은 문단에 맞춰 함께 움직입니다'
    : '원문과 번역문을 따로 스크롤합니다';
  if (state.readerSync) {
    state.readerRailAnchor = null; // 연동에서는 원문 면이 기준 — 이전 앵커는 폐기
    const focus = updateReaderPositionFromScroll();
    if (focus) syncRailFromSource(focus);
  } else {
    // 개별로 바꾼 직후의 레일 페이지·정렬 창을 즉시 맞춘다 (첫 스크롤을 기다리지 않게)
    updateReaderRailPageFromScroll();
    captureRailAnchor();
  }
  syncReaderInteractiveTabStops(); // Tab 기준 페이지가 원문 ↔ 레일로 바뀐다
}

// 마지막으로 읽던 페이지를 잡별로 기억한다 — 다음에 열면 그 자리에서 시작.
export function saveReaderPosition() {
  const id = state.currentJobId;
  if (!id || state.evidenceOrigin) return;
  const page = state.readerPage;
  clearTimeout(state.readerPosTimer);
  state.readerPosTimer = setTimeout(() => {
    state.readerPosTimer = 0;
    if (state.currentJobId === id) localSet(readerPosKey(id), String(page));
  }, 400);
}

export function restoreReaderPosition() {
  const id = state.currentJobId;
  if (!id) return 0;
  const saved = Math.floor(Number(localGet(readerPosKey(id))));
  return Number.isFinite(saved) && saved >= 1 ? saved : 0;
}

// 창 크기/줌 변화로 페이지 높이가 바뀌면 밴드를 다시 잰다.
export function observeReaderResize() {
  if (state.readerResizeObserver || typeof ResizeObserver === 'undefined') return;
  state.readerResizeObserver = new ResizeObserver((entries) => {
    state.readerRailIndexDirty = true;
    // 오른쪽 rail 내용만 도착/재조판된 경우 원문 페이지 밴드는 변하지 않는다.
    // 그때 source 측정→anchor 복원→hydrate까지 돌리면 transient alignment 실패가
    // 즉시 같은 요청을 재귀적으로 만들 수 있다. source stage 크기가 바뀐 경우만
    // 밴드를 다시 재고, rail 단독 변화는 현재 문단 정렬만 갱신한다.
    if (entries.some((entry) => entry.target === el.readerPageStage)) scheduleReaderMeasure();
  });
  state.readerResizeObserver.observe(el.readerPageStage);
  state.readerResizeObserver.observe(el.readerContent);
}

/* ── 줌 (좌측 스택 폭 % — localStorage 'uocr-reader-zoom' 유지) ── */
export function applyReaderZoom() {
  el.readerPageStage.style.width = `${state.readerZoom}%`;
  el.readerZoomOut.title = `페이지 축소 (현재 ${state.readerZoom}%)`;
  el.readerZoomIn.title = `페이지 확대 (현재 ${state.readerZoom}%)`;
}

export function readerZoomBy(delta) {
  const anchor = readerViewportFocus();
  state.readerZoom = Math.min(READER_ZOOM_MAX, Math.max(READER_ZOOM_MIN, state.readerZoom + delta));
  localSet(READER_ZOOM_KEY, String(state.readerZoom));
  applyReaderZoom();
  // 폭이 바뀌면 전체 높이가 바뀐다 — 같은 페이지의 같은 읽던 줄로 복원.
  remeasureReaderWithAnchor(anchor);
}
