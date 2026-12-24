import { captureView, currentView, resetViewRequests } from './document.js';
import { READER_DEFAULT_RATIO } from './constants.js';
import {
  busyWaitMessage, extractDocPages, langFetchVerdict, withLangUrl,
} from './core.js';
import { el, state } from './state.js';
import { h, localGet } from './ui.js';
import { POLL_TIMEOUT_MS, apiGet, fetchTextWithBusyRetry } from './api.js';
import { loadReaderNotes } from './notes.js';
import { revertToOriginal, setLang } from './translate.js';
import { applyViewerPanelState, loadViewerManifest, navigateViewer, narrowViewer } from './viewer.js';
import { updateReaderResearchTools, clearReaderSelection, renderReaderNotes } from './reader-notes.js';
import { renderReaderDocument, updateReaderProgress } from './reader-render.js';
import { clearReaderFind, syncReaderFind } from './reader-find.js';

/* ============================ 읽기 (리더) 탭 ============================
 * 완료된 잡의 기본 뷰 — 원문 PDF 페이지를 세로로 이어 붙인 하나의 연속 스크롤
 * 면과, 같은 좌표에 묶인 번역 레일을 나란히 놓는다. 두 면은 스크롤을 공유해
 * (bbox 기준으로) 늘 같은 문단을 마주 본다. 논문을 페이지 버튼 없이 죽 읽을 수
 * 있고, 페이지 컨트롤(번호 입력·◀▶·썸네일·목차)은 "그 페이지로 스크롤"로 남는다.
 * 현재 페이지는 스크롤 위치에서 역산한다(readerPageBands + readerFocusAt).
 *
 * 본문 텍스트에는 두 경로가 있다:
 *   1) 좌표 정렬 — /viewer/pages(배치) 또는 /alignment(단건). 블록 카드 + bbox 오버레이.
 *   2) 폴백 — /html을 extractDocPages로 나눈 페이지 섹션(좌표 없는 잡·구버전).
 * 둘 다 (잡, 언어)별로 캐시하고, 이미지·정렬은 현재 페이지 주변 창(window)만
 * 실제로 붙인다. 50페이지 넘는 논문에서도 네트워크/디코딩 메모리가 일정하다.
 * ==================================================================== */


export function readerLangKey() { return state.currentLang === 'ko' ? 'ko' : 'orig'; }

// 리더 탭이 실제로 보이는 상태인지 (키보드 단축키 가드).
export function readerIsActive() {
  return !el.resultSection.hidden &&
    el.tabs.some((t) => t.dataset.tab === 'reader' && t.classList.contains('active'));
}

// 총 페이지: 잡 메타 힌트(result.pages → progress.total_pages) 우선,
// 없으면 추출된 섹션 수, 그마저 없으면 1.
export function readerTotal() {
  const pages = state.readerPages[readerLangKey()];
  return state.readerTotalHint || (pages ? pages.length : 0) || 1;
}

// 페이지 종횡비(가로/세로). 서버가 알려 준 크기 우선 → 이 문서에서 처음 알게 된
// 크기(대부분의 논문은 전 페이지 동일) → 최후에 A4 근사. 자리표시자 높이가
// 실제 이미지와 맞아야 스크롤 위치가 튀지 않는다.
export function readerPageRatio(page) {
  const known = state.readerPageSizes.get(page) || state.readerPageSizeSeed;
  if (known && known.w > 0 && known.h > 0) return known.w / known.h;
  return READER_DEFAULT_RATIO;
}

export function rememberReaderPageSize(page, width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return false;
  const prev = state.readerPageSizes.get(page);
  if (prev && prev.w === w && prev.h === h) return false;
  state.readerPageSizes.set(page, { w, h });
  if (!state.readerPageSizeSeed) state.readerPageSizeSeed = { w, h };
  const section = state.readerPageEls.get(page);
  if (section) section.style.aspectRatio = `${w} / ${h}`;
  return true;
}


export function teardownReader() {
  resetViewRequests();
  for (const timer of state.readerImgTimers.values()) clearTimeout(timer);
  state.readerImgTimers.clear();
  for (const timer of state.readerAlignmentRetryTimers.values()) clearTimeout(timer);
  state.readerAlignmentRetryTimers.clear();
  state.readerAlignmentRetryCounts.clear();
  state.readerAlignmentBackoff.clear();
  clearTimeout(state.readerPosTimer);
  state.readerPosTimer = 0;
  clearTimeout(state.readerUrlTimer);
  state.readerUrlTimer = 0;
  clearTimeout(state.readerJumpTimer);
  state.readerJumpTimer = 0;
  state.readerScrollTarget = null;
  for (const key of ['readerScrollRaf', 'readerRailRaf', 'readerMeasureRaf', 'readerAnchorRaf']) {
    if (state[key]) cancelAnimationFrame(state[key]);
    state[key] = 0;
  }
  state.readerMeasureAnchor = null;
  state.readerPaneQuietUntil = 0;
  state.readerRailQuietUntil = 0;
  if (state.readerResizeObserver) {
    state.readerResizeObserver.disconnect();
    state.readerResizeObserver = null;
  }
}

// 잡 전환 시 리더 상태 초기화 — 페이지 1, 언어별 캐시 폐기, 스택/측정값 정리.
export function resetReaderForJob() {
  teardownReader();
  state.readerPage = 1;
  state.readerTotalHint = 0;
  state.readerPages = { orig: null, ko: null };
  state.readerOutline = { orig: null, ko: null };
  state.readerAlignments = { orig: new Map(), ko: new Map() };
  state.readerAlignmentPending = new Set();
  state.readerActiveBlock = '';
  clearReaderSelection();
  clearReaderFind();
  state.readerSelectionPage = 1;
  state.readerNotes = loadReaderNotes(state.currentJobId); // 잡별로 영속 — 다시 열면 그대로
  state.viewerManifest = null;
  state.viewerNavCollapsed = narrowViewer() || localGet('uocr-viewer-nav-collapsed') === '1';
  state.viewerRailCollapsed = localGet('uocr-viewer-rail-collapsed') === '1';
  state.qaPageTouched = false;
  resetReaderDocumentState();
  el.readerContent.innerHTML = '';
  el.readerPageStage.textContent = '';
  el.readerMapStatus.textContent = '좌표 연결 준비 중';
  el.readerActivity.textContent = '0개 블록';
  el.readerPagePane.classList.remove('failed');
  el.viewerRoot.removeAttribute('aria-busy'); // 이전 잡의 로더가 남긴 상태 정리
  el.readerPageInput.disabled = false;
  el.readerPageInput.value = '1';
  el.readerTotal.textContent = '–';
  el.readerPrev.disabled = true;
  el.readerNext.disabled = true;
  el.readerOutline.textContent = '';
  el.viewerThumbnails.textContent = '';
  updateReaderProgress();
  applyViewerPanelState();
  updateReaderResearchTools();
  renderReaderNotes();
}

// 문서 스택(원문 페이지 + 번역 레일)에 딸린 파생 상태만 비운다.
export function resetReaderDocumentState() {
  state.readerBands = [];
  state.readerLastFocus = null;
  state.readerRailPage = 1;
  state.readerRailAnchor = null;
  state.readerPageEls = new Map();
  state.readerRailEls = new Map();
  state.readerCardEls = new Map();
  state.readerRailBands = [];
  state.readerRailIndexByPage = new Map();
  state.readerRailTabPage = 0;
  state.readerPageSizes = new Map();
  state.readerSourceImagePages = new Set();
  state.readerPageSizeSeed = null;
  state.readerStackKey = '';
  state.readerRailKey = '';
  state.readerThumbSignature = '';
  state.readerOutlineSignature = '';
  state.readerRailIndexDirty = true;
  state.readerMeasureAnchor = null;
}

/* ── 로딩 (본문·목차·좌표) ────────────────────────────────────────── */

// 리더 탭 활성화/언어 전환 진입점 — (잡, 언어)별 최초 1회만 /html을 가져와
// 페이지 섹션으로 분해해 캐시한다. 캐시가 있으면 즉시 문서를 그린다.
// 진행 중인 /html 로드는 (잡, 언어, 잡 열기 세대)별 1건이다 — 탭 재활성화·뷰어
// 열기가 바쁨(503) 재시도 대기 중에 다시 불러도 요청과 스피너를 겹치지 않는다.
const readerHtmlLoads = new Map();

export async function loadReader() {
  const id = state.currentJobId;
  if (!id) return;
  const lang = state.currentLang;
  loadReaderOutline(id, lang);
  if (state.readerPages[readerLangKey()]) {
    // 이전 언어 로더가 남긴 로딩 플래그를 걷는다 — 그 로더는 이미 stale이라
    // 아래 잡/언어 가드에서 조기 return하며 스스로 복구하지 못한다.
    el.viewerRoot.removeAttribute('aria-busy');
    el.readerPageInput.disabled = false;
    renderReaderDocument();
    return;
  }
  const key = `${id}|${lang}|${state.openGen}`;
  const pending = readerHtmlLoads.get(key);
  if (pending) {
    // 다른 언어를 다녀오는 사이 레일이 그 언어로 그려졌을 수 있다 — 대기 표시를 되살린다.
    if (!el.readerContent.querySelector('.reader-loading')) {
      showReaderLoading('논문 본문과 페이지 구조를 불러오는 중…');
    }
    return pending;
  }
  // fetch가 끝나는 즉시(렌더 전) 키를 놓는다 — 그 뒤의 호출은 캐시 적중이나 새 로드로
  // 가야지, 이미 끝난 로더에 합류해 막 그려진 레일 위에 스피너를 덮으면 안 된다.
  let load = null;
  const release = () => { if (readerHtmlLoads.get(key) === load) readerHtmlLoads.delete(key); };
  load = loadReaderHtml(id, lang, state.openGen, release);
  readerHtmlLoads.set(key, load);
  return load;
}

// 레일 DOM을 비울 때는 레일 서명도 함께 무효화한다. 서명이 남아 있으면 같은 (잡, 언어)
// 캐시로 돌아왔을 때 buildReaderRailStack이 "이미 있다"고 판단해, 떼어진 섹션에만
// 그리고 화면의 레일은 빈 채로 남는다(한국어 로드 실패 → 원문 보기 경로).
function clearReaderRail() {
  clearReaderSelection(); // 선택이 걸린 레일 DOM이 사라진다
  el.readerContent.textContent = '';
  state.readerRailKey = '';
  state.readerRailEls = new Map();
  state.readerCardEls = new Map();
  state.readerRailTabPage = 0;
  state.readerRailIndexDirty = true;
  syncReaderFind();
}

function showReaderLoading(text) {
  el.viewerRoot.setAttribute('aria-busy', 'true');
  // 쪽 번호를 적는 중이면 두고 본다 — 스스로 새로 고칠 때 키보드 포커스가 body로 빠지지 않게
  el.readerPageInput.disabled = document.activeElement !== el.readerPageInput;
  clearReaderRail();
  el.readerContent.appendChild(h('div', { class: 'reader-loading', role: 'status' },
    h('span', { class: 'spinner', 'aria-hidden': 'true' }),
    h('p', { text }),
  ));
}

// 일시 실패 — 언어 선택은 유지한다(번역본은 멀쩡할 수 있다). 다시 시도와, 한국어면
// 원문으로 읽기를 함께 준다.
function showReaderLoadError(ko) {
  clearReaderRail();
  const retry = h('button', { class: 'btn btn-small', type: 'button', text: '다시 시도' });
  retry.addEventListener('click', () => loadReader());
  const box = h('div', { class: 'reader-load-error', role: 'alert' },
    h('strong', { text: ko ? '한국어 본문을 불러오지 못했습니다.' : '본문을 불러오지 못했습니다.' }),
    h('p', {
      text: ko
        ? '서버가 잠시 응답하지 못했습니다 — 다시 시도하거나 원문으로 읽으세요.'
        : '네트워크 연결과 작업 상태를 확인한 뒤 다시 시도해 주세요.',
    }),
    retry,
  );
  if (ko) {
    const original = h('button', { class: 'btn btn-small btn-ghost', type: 'button', text: '원문 보기' });
    original.addEventListener('click', () => setLang('orig'));
    box.appendChild(original);
  }
  el.readerContent.appendChild(box);
}

async function loadReaderHtml(id, lang, gen, release) {
  const ko = lang === 'ko';
  const isCurrent = () => state.currentJobId === id && state.currentLang === lang
    && state.openGen === gen;
  showReaderLoading('논문 본문과 페이지 구조를 불러오는 중…');
  let r;
  try {
    r = await fetchTextWithBusyRetry(withLangUrl(`/api/jobs/${id}/html`, lang), {
      accept: 'text/html', signal: state.viewController?.signal,
      isCurrent,
      onWait: (seconds, attempt, max) => {
        if (isCurrent()) showReaderLoading(busyWaitMessage(ko ? '한국어 본문' : '본문', seconds, attempt, max));
      },
    });
  } finally {
    release();
  }
  if (!isCurrent()) return; // 잡/언어 전환 → 최신 로더에 위임
  el.viewerRoot.removeAttribute('aria-busy');
  el.readerPageInput.disabled = false;
  if (r.text == null) {
    // 번역본이 "없다"(404/409)는 확정 답일 때만 원문으로 폴백한다(다른 탭과 같은 규칙).
    // 바쁨 소진·네트워크·5xx는 일시 장애 — 전역 언어를 뒤집지 않는다(frontend-9).
    if (langFetchVerdict(r.status) === 'missing' && ko
        && revertToOriginal('한국어 번역본이 없어 원문을 표시합니다.')) {
      loadReader();
      return;
    }
    showReaderLoadError(ko);
    return;
  }
  state.readerPages[ko ? 'ko' : 'orig'] = extractDocPages(r.text);
  renderReaderDocument();
  loadViewerManifest(); // 총 페이지 확정 — 스택 길이를 뒤늦게라도 맞춘다
}

export async function loadReaderOutline(id, lang) {
  const ctx = captureView();
  const key = lang === 'ko' ? 'ko' : 'orig';
  if (state.readerOutline[key]) { renderReaderOutline(); return; }
  let items = [];
  try {
    const data = await apiGet(withLangUrl(`/api/jobs/${id}/outline`, lang), { timeoutMs: POLL_TIMEOUT_MS, signal: ctx.signal });
    if (data && Array.isArray(data.items)) items = data.items;
  } catch (e) {
    // 레이아웃 없는 잡(404)은 빈 개요로 확정한다. 일시 실패(503·네트워크)는 캐시하지
    // 않는다 — 빈 개요가 세션 내내 굳지 않고 다음 리더 진입에서 다시 묻는다.
    if (!e || !Number.isInteger(e.status) || langFetchVerdict(e.status) !== 'missing') return;
  }
  if (!currentView(ctx)) return;
  state.readerOutline[key] = items;
  renderReaderOutline();
}

export function renderReaderOutline() {
  const items = state.readerOutline[readerLangKey()];
  const signature = `${state.currentJobId}|${readerLangKey()}|${(items || []).length}`;
  if (signature !== state.readerOutlineSignature) {
    state.readerOutlineSignature = signature;
    el.readerOutline.textContent = '';
    if (!Array.isArray(items) || !items.length) {
      el.readerOutline.appendChild(h('span', {
        class: 'reader-outline-empty',
        text: '이 문서에는 좌표 기반 제목 정보가 없습니다.',
      }));
      return;
    }
    for (const item of items) {
      const button = h('button', {
        type: 'button',
        text: String(item.text || ''),
        'data-level': String(item.level || 2),
        'data-outline-page': String(Number(item.page) || 1),
        title: `${item.page || 1}페이지로 이동`,
      });
      button.addEventListener('click', () => navigateViewer(item.page));
      el.readerOutline.appendChild(button);
    }
  }
  updateReaderOutlineActive();
}

export function updateReaderOutlineActive() {
  for (const button of el.readerOutline.querySelectorAll('[data-outline-page]')) {
    const active = Number(button.dataset.outlinePage) === state.readerPage;
    button.classList.toggle('active', active);
    if (active) button.setAttribute('aria-current', 'location');
    else button.removeAttribute('aria-current');
  }
}

// 리더 CTA [한국어로 읽기] — 메인 [한국어 번역] 버튼이 보일 때만(=번역 상태
// none/error/canceled) 함께 보인다. 프로바이더 미설정(translate_available=false)
// 이면 숨김 — 사유 안내는 다운로드 행의 기존 번역 UI가 담당한다.
export function applyReaderTranslateCta() {
  el.readerTranslateBtn.hidden = el.translateBtn.hidden || state.translateAvailable === false;
}
