import { captureView, currentView } from './document.js';
import { requestSignal, POLL_TIMEOUT_MS } from './api.js';
import {
  buildViewerSearch, clampReaderPage, readableTranslation, readerImageUrl, viewerThumbnailWindow,
  withLangUrl,
} from './core.js';
import { el, state } from './state.js';
import { h } from './ui.js';
import { setLang } from './translate.js';
import {
  readerLangKey, readerTotal, readerViewportFocus, remeasureReaderWithAnchor,
  renderReaderDocument, setReaderPage,
} from './reader.js';
import { activateTab } from './tabs.js';
import { mountResearch } from './research-panel.js';

export function syncViewerSearch() {
  try {
    const search = buildViewerSearch(location.search, {
      open: state.viewerOpen,
      page: state.evidenceOrigin?.page ?? state.readerPage,
      lang: state.viewerOpen && state.viewerIntent && state.viewerIntent.lang === 'ko'
        ? 'ko'
        : state.currentLang,
    });
    history.replaceState(null, '', location.pathname + search + location.hash);
  } catch (_) { /* local file / restricted history contexts */ }
}

export function applyViewerPanelState() {
  el.viewerRoot.classList.toggle('nav-collapsed', state.viewerNavCollapsed);
  el.viewerRoot.classList.toggle('rail-collapsed', state.viewerRailCollapsed);
  el.viewerToggleNav.setAttribute('aria-expanded', state.viewerNavCollapsed ? 'false' : 'true');
  el.viewerToggleNav.setAttribute('aria-pressed', state.viewerNavCollapsed ? 'false' : 'true');
  el.viewerToggleRail.setAttribute('aria-expanded', state.viewerRailCollapsed ? 'false' : 'true');
  el.viewerToggleRail.setAttribute('aria-pressed', state.viewerRailCollapsed ? 'false' : 'true');
}

// 썸네일은 창(window)이 바뀔 때만 다시 만든다 — 연속 스크롤에서는 현재 페이지가
// 자주 바뀌므로, 매번 <img>를 새로 붙이면 깜빡임과 불필요한 요청이 생긴다.
export function narrowViewer() {
  return typeof window !== 'undefined' && window.matchMedia?.('(max-width: 900px)').matches;
}

export function navigateViewer(page) {
  if (state.viewerOpen) {
    state.viewerNavCollapsed = true;
    applyViewerPanelState();
    el.readerPagePane.focus({ preventScroll: true });
  }
  setReaderPage(page);
}

export function renderViewerThumbnails() {
  const total = readerTotal();
  const pages = viewerThumbnailWindow(total, state.readerPage, 2);
  const signature = `${state.currentJobId}|${pages.join(',')}`;
  if (signature !== state.readerThumbSignature) {
    state.readerThumbSignature = signature;
    el.viewerThumbnails.textContent = '';
    let previous = 0;
    for (const page of pages) {
      if (previous && page - previous > 1) {
        el.viewerThumbnails.appendChild(h('span', {
          class: 'viewer-thumb-gap',
          text: '•••',
          'aria-hidden': 'true',
        }));
      }
      const image = h('img', {
        src: readerImageUrl(state.currentJobId, page),
        alt: '',
        loading: page === state.readerPage ? 'eager' : 'lazy',
        decoding: 'async',
      });
      image.addEventListener('error', () => image.classList.add('is-failed'), { once: true });
      const button = h('button', {
        class: 'viewer-thumbnail',
        type: 'button',
        'data-viewer-page': String(page),
        'aria-label': `${page}페이지로 이동`,
        title: `${page}페이지`,
      }, image, h('span', { text: String(page) }));
      button.addEventListener('click', () => {
        navigateViewer(page);
        el.readerPagePane.focus({ preventScroll: true });
      });
      el.viewerThumbnails.appendChild(button);
      previous = page;
    }
  }
  // 현재 표시는 항상 갱신 (창이 그대로여도 페이지는 바뀐다)
  for (const button of el.viewerThumbnails.querySelectorAll('[data-viewer-page]')) {
    const current = Number(button.dataset.viewerPage) === state.readerPage;
    button.classList.toggle('is-current', current);
    if (current) button.setAttribute('aria-current', 'page');
    else button.removeAttribute('aria-current');
  }
}

export async function loadViewerManifest() {
  const id = state.currentJobId;
  if (!id) return;
  const ctx = captureView();
  const lang = ctx.lang;
  const base = (state.resultUrls || {}).viewerManifest ||
    `/api/jobs/${id}/viewer-manifest`;
  try {
    const response = await fetch(withLangUrl(base, lang), {
      headers: { Accept: 'application/json' }, signal: requestSignal(POLL_TIMEOUT_MS, ctx.signal),
    });
    if (!response.ok) return; // 구버전 서버는 기존 result/pages 힌트로 폴백
    const manifest = await response.json();
    if (!currentView(ctx) || manifest?.job_id !== id) return;
    state.viewerManifest = manifest;
    const count = Number(manifest && manifest.document && manifest.document.page_count) || 0;
    if (count > state.readerTotalHint) {
      state.readerTotalHint = count;
      if (state.readerPages[readerLangKey()]) renderReaderDocument();
    }
    el.viewerRoot.dataset.quality = String(
      (manifest && manifest.quality && manifest.quality.state) || 'unknown',
    );
    renderViewerThumbnails();
  } catch (_) { /* manifest는 additive 최적화 — legacy reader 경로 유지 */ }
}

export function applyViewerIntent() {
  const intent = state.viewerIntent || { open: false, page: 1, lang: 'orig' };
  if (!intent.open || state.displayedStatus !== 'done') return;
  state.readerPage = clampReaderPage(intent.page, state.readerTotalHint || 0);
  openViewer({ restore: true });
}

// 전체 화면 뷰어(aria-modal) 밖의 모든 것을 inert·aria-hidden으로 둔다 — 뷰어에서 body까지
// 올라가며 각 조상의 형제를 고른다. 예전에는 선택자를 하나씩 나열해, 나중에 생긴 결과 아래
// details(번역 참고 사항·PDF 생성 리포트)가 빠지고 키보드 포커스가 가려진 배경으로 샜다
// (frontend-3). 알림(#toast)은 뷰어 위에서도 읽혀야 하므로 남긴다.
const VIEWER_INERT_SKIP = new Set(['SCRIPT', 'STYLE', 'TEMPLATE', 'LINK', 'META']);

export function setViewerBackgroundInert(on) {
  if (!on) {
    for (const node of document.querySelectorAll('[data-viewer-inert]')) {
      node.inert = false;
      delete node.dataset.viewerInert;
      if (node.dataset.viewerAriaHidden) {
        node.removeAttribute('aria-hidden');
        delete node.dataset.viewerAriaHidden;
      }
    }
    return;
  }
  const root = el.viewerRoot || document.getElementById('production-viewer');
  for (let node = root; node && node.parentElement && node !== document.body; node = node.parentElement) {
    for (const sibling of node.parentElement.children) {
      if (sibling === node || VIEWER_INERT_SKIP.has(sibling.tagName) || sibling.id === 'toast') continue;
      if (sibling.dataset.viewerInert) continue;
      sibling.dataset.viewerInert = '1';
      sibling.inert = true;
      if (!sibling.hasAttribute('aria-hidden')) sibling.dataset.viewerAriaHidden = '1';
      sibling.setAttribute('aria-hidden', 'true');
    }
  }
}

export function openViewer(options = {}) {
  if (state.opening || state.currentWorkflow === 'markdown_zip' || !state.currentJobId || state.displayedStatus !== 'done') return;
  // reader 탭 밖에서 열면 pane은 display:none이라 실측 focus가 없다. 마지막 의미
  // 위치가 현재 페이지와 같을 때 재사용해 페이지 중간에서 맨 위로 튀지 않게 한다.
  const measured = readerViewportFocus();
  const anchor = state.viewerIntent?.researchTarget && !state.viewerIntent.resume
    ? { page: state.readerPage, fraction: 0 }
    : measured || (
      state.readerLastFocus && state.readerLastFocus.page === state.readerPage
        ? state.readerLastFocus : { page: state.readerPage, fraction: 0 }
    );
  state.viewerReturnFocus = options.restore ? null : document.activeElement;
  const intent = state.viewerIntent || { open: false, page: state.readerPage, lang: 'orig' };
  state.viewerNavCollapsed = true;
  state.viewerOpen = true;
  state.viewerIntent = { open: true, page: state.readerPage, lang: intent.lang };
  activateTab('reader');
  document.body.classList.add('viewer-mode');
  el.viewerRoot.classList.add('is-open');
  mountResearch(true, intent.resume ? 'library' : !intent.open, intent.researchTarget);
  setViewerBackgroundInert(true);
  el.viewerRoot.setAttribute('role', 'dialog');
  el.viewerRoot.setAttribute('aria-modal', 'true');
  el.viewerRoot.setAttribute('aria-label', `${el.viewerFilename.textContent || '논문'} 읽기`);
  el.viewerRoot.tabIndex = -1;
  el.viewerOpen.setAttribute('aria-expanded', 'true');
  applyViewerPanelState();
  renderViewerThumbnails();
  loadViewerManifest();
  if (intent.lang === 'ko' && readableTranslation(state) === 'done') setLang('ko');
  syncViewerSearch();
  // 레이아웃이 3열 전체 화면으로 바뀌면 페이지 높이가 달라진다 — 다시 재고
  // 현재 페이지로 정렬한 뒤 스크롤 면에 포커스를 준다(Space/PageDown 즉시 동작).
  remeasureReaderWithAnchor(anchor, () => {
    el.readerPagePane.focus({ preventScroll: true });
  });
}

export function closeViewer(options = {}) {
  const wasOpen = state.viewerOpen;
  const anchor = wasOpen ? state.evidenceOrigin || readerViewportFocus() : null;
  if (anchor) state.readerLastFocus = anchor;
  state.viewerOpen = false;
  state.viewerIntent = { open: false, page: 1, lang: 'orig' };
  if (typeof document !== 'undefined') document.body.classList.remove('viewer-mode');
  if (typeof document !== 'undefined') setViewerBackgroundInert(false);
  if (wasOpen) mountResearch(false);
  if (el.viewerRoot) {
    el.viewerRoot.classList.remove('is-open');
    el.viewerRoot.setAttribute('role', 'tabpanel');
    el.viewerRoot.removeAttribute('aria-modal');
    el.viewerRoot.removeAttribute('aria-label');
    el.viewerRoot.removeAttribute('tabindex');
  }
  if (el.viewerOpen) el.viewerOpen.setAttribute('aria-expanded', 'false');
  if (options.sync !== false && typeof location !== 'undefined') syncViewerSearch();
  if (wasOpen && options.restoreFocus !== false) {
    const target = state.viewerReturnFocus && state.viewerReturnFocus.isConnected
      ? state.viewerReturnFocus
      : el.viewerOpen;
    requestAnimationFrame(() => target && target.focus());
  }
  if (wasOpen) {
    // 임베디드 레이아웃으로 돌아오면 페이지 높이가 다시 바뀐다.
    remeasureReaderWithAnchor(anchor);
  }
  state.viewerReturnFocus = null;
}
