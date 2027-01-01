import { resetViewRequests } from './document.js';
import { renderPdfReport, syncDownloads } from './downloads.js';
import {
  rateLimitNotice, readableTranslation, ssePromoteDelay, translateErrorText, translateKeptSummary, translateUiStateFor, translateWarnings,
  withLangUrl,
} from './core.js';
import { loadDocument, onError } from './library.js';
import { el, state } from './state.js';
import {
  applyRetryLock, h, lockRetry, parseEventData, retryLockRemaining, safeParse, setDownload,
  showToast,
} from './ui.js';
import { POLL_TIMEOUT_MS, apiGet, requestSignal } from './api.js';
import {
  applyPdfExport, applyReaderTranslateCta, clearReaderAlignmentRetryLanguage, loadReader,
} from './reader.js';
import { loadViewerManifest, renderViewerThumbnails, syncViewerSearch } from './viewer.js';
import { loadDocLayout, loadMarkdown, loadPreview } from './tabs.js';

/* ============================ Translation (한국어 번역) ============================
 * 완료된 잡 결과 화면 전용. 상태 머신:
 *   none/error/canceled → [한국어 번역] 버튼 (error/canceled는 재시도 의미).
 *                         error면 실패 사유 칩을 버튼 옆(결과 툴바·전체 화면 뷰어)에 남긴다
 *   running             → 진행바 + 취소(✕), EventSource 재접속 (뷰어 툴바에도 진행바)
 *   done                → [원문 | 한국어] 세그먼트 토글 + 다시 번역(미번역 문단만 / 전체)
 *   running(재번역)     → 진행바와 함께 이전 번역의 토글·내려받기를 그대로 둔다(lastSuccess)
 * 라이브 변환 뷰(result-section이 hidden)에는 렌더되지 않는다 — done일 때만 init.
 * ================================================================================ */


export function teardownTranslate() {
  clearTimeout(state.translateOpeningTimer);
  state.translateOpeningTimer = 0;
  state.translateGen += 1;
  state.translateRequestPending = false;
  if (state.translateEs) { try { state.translateEs.close(); } catch (_) { /* ignore */ } state.translateEs = null; }
  if (state.translatePollTimer) { clearInterval(state.translatePollTimer); state.translatePollTimer = 0; }
  state.translateSseErrors = 0;
}

// 번역 UI를 원문 기준으로 완전 초기화 (구독 정리 + 세 컨트롤 숨김 + 언어 속성 제거).
export function resetTranslateUI() {
  teardownTranslate();
  state.currentLang = 'orig';
  state.translateState = 'none';
  state.translationRunId = null;
  state.translatePromoteAttempts = 0;
  state.lastSuccess = null;
  el.translateBtn.hidden = true;
  el.translateProgress.hidden = true;
  setViewerProgressHidden(true);
  el.langToggle.hidden = true;
  el.viewerLangToggle.hidden = true;
  hideRetranslateConfirm();
  renderTranslateError(null); // 이전 잡의 실패 사유가 새 잡에 새지 않게
  setLangSegActive('orig');
  setResultLangAttr();
  renderTranslateSummary(null);  // 이전 잡의 원문 유지 요약이 새 잡에 새지 않게
  applyReaderTranslateCta(); // 번역 상태 확인 전에는 리더 CTA도 숨김
  applyPdfExport();          // 번역 없음 → 원문·한국어 대조 PDF 내보내기 숨김
}

// health의 translate_available을 버튼에 반영 — false일 때만 비활성.
// undefined(미수신·구버전 서버)는 활성 유지(fail-open, 서버 503이 최후 방어).
// health 갱신·429 해제가 요청 중 잠금을 풀지 않도록 모든 비활성 사유를 함께 적용한다.
export function applyTranslateAvailability() {
  const btn = el.translateBtn;
  const blocked = state.translateAvailable === false ? '번역 프로바이더가 설정되지 않았습니다 (.env 설정 후 재시작)'
    : state.reread ? '읽지 못한 쪽을 다시 읽는 중입니다. 끝난 뒤에 번역할 수 있습니다.' : '';
  btn.title = blocked || '영어 문장을 한국어로 번역합니다. 코드와 수식은 원문을 유지합니다.';
  if (state.translateAvailable === false) btn.dataset.unavailable = '1';
  else delete btn.dataset.unavailable;
  btn.disabled = !!blocked || state.translateRequestPending
    || state.translateState === 'running' || retryLockRemaining('translateRetryAt') > 0;
  el.readerTranslateBtn.disabled = btn.disabled;
  for (const node of retranslateButtons()) {
    node.disabled = btn.disabled;
    if (node.dataset.idleTitle === undefined) node.dataset.idleTitle = node.title || '';
    node.title = blocked || node.dataset.idleTitle;
  }
  applyReaderTranslateCta(); // health 갱신도 리더 CTA 노출에 반영
}

// 끝난 번역을 다시 돌리는 버튼들 — 시작 버튼과 같은 잠금(요청 중·429·공급자 없음)을 받는다.
function retranslateButtons() {
  return [
    el.translateRetryFailed, el.viewerTranslateRetryFailed, el.translateAgain, el.translateConfirmStart,
  ].filter(Boolean);
}

// 번역이 끝난 문서에서만 보인다. 원문으로 남은 곳이 없으면 [전체 다시 번역]만 남는다.
function applyRetranslateControls() {
  const done = state.translateState === 'done';
  const kept = done && state.translateSummary ? state.translateSummary.kept : 0;
  for (const node of [el.translateRetryFailed, el.viewerTranslateRetryFailed]) {
    if (!node) continue;
    node.hidden = !kept;
    node.textContent = kept ? `미번역 ${kept}곳 다시 번역` : '';
  }
  if (el.translateAgain) el.translateAgain.hidden = !done;
  if (!done) hideRetranslateConfirm();
}

function hideRetranslateConfirm() {
  if (el.translateConfirm) el.translateConfirm.hidden = true;
  if (el.translateAgain) el.translateAgain.setAttribute('aria-expanded', 'false');
}

// [전체 다시 번역] — 유료 API면 비용이 다시 드는 동작이라 무엇을 보내는지 먼저 알린다.
export function openRetranslateConfirm() {
  if (!el.translateConfirm.hidden) { closeRetranslateConfirm(); return; }
  const total = state.translateSummary ? state.translateSummary.total : 0;
  el.translateConfirmText.textContent = `이미 번역된 문단까지 ${total ? `${total}개를 ` : ''}모두 번역 API로 다시 보냅니다. `
    + '유료 API라면 비용이 다시 발생할 수 있습니다. 끝날 때까지 지금 번역을 계속 볼 수 있습니다.';
  el.translateConfirm.hidden = false;
  el.translateAgain.setAttribute('aria-expanded', 'true');
  el.translateConfirmCancel.focus();
}

export function closeRetranslateConfirm() {
  hideRetranslateConfirm();
  el.translateAgain.focus();
}

export function confirmRetranslate() {
  return requestTranslation({ force: true });
}

// [미번역 N곳 다시 번역] — 번역된 문단은 서버 캐시를 그대로 쓰고 원문으로 남은 문단만 보낸다.
export function retryFailedTranslation() {
  return requestTranslation({ force: false, retry_failed: true });
}

// 번역 결과 요약 칩 — 원문 그대로 남은 문단 수와 사유를 결과 툴바·뷰어 양쪽에 노출.
// null이면 숨김(번역 없음·리포트 없는 구버전 잡). 번역 참고 사항(warnings)은 결과 화면의
// 흐린 접이식 목록으로 함께 갱신한다.
export function renderTranslateSummary(data) {
  const summary = translateKeptSummary(data);
  state.translateSummary = summary;
  for (const node of [el.translateSummary, el.viewerTranslateSummary]) {
    if (!node) continue;
    node.hidden = !summary;
    if (!summary) { node.textContent = ''; node.removeAttribute('title'); continue; }
    node.textContent = summary.text;
    node.title = `${summary.detail}\n(클릭하면 자세히)`;
    node.classList.toggle('is-warn', summary.tone === 'warn');
  }
  renderTranslateWarnings(translateWarnings(data));
  applyRetranslateControls();
}

// 번역 참고 사항 목록 — 없으면(필드 부재 포함) 숨긴다. 펼침 상태는 사용자가 정한다.
function renderTranslateWarnings(items) {
  const box = el.translateWarnings;
  if (!box) return;
  el.translateWarningsList.textContent = '';
  box.hidden = items.length === 0;
  if (!items.length) {
    box.open = false;
    return;
  }
  el.translateWarningsSummary.textContent = `번역 참고 사항 ${items.length}건`;
  for (const text of items) el.translateWarningsList.appendChild(h('li', { text }));
}

// 사유별 집계는 report.json에만 있다 — state 조회가 이를 병합해 돌려준다.
export async function refreshTranslateSummary(id) {
  const gen = state.translateGen;
  let st = null;
  try { st = await apiGet(`/api/jobs/${id}/translate/state?lang=ko`, { timeoutMs: POLL_TIMEOUT_MS }); }
  catch (_) { return; } // 부가 정보 — 실패해도 직전 요약을 그대로 둔다
  if (state.currentJobId !== id || state.translateGen !== gen || state.translateState !== 'done') return;
  if (st?.needs_repair) { showTranslateFailure(st); return; }
  renderTranslateSummary(st);
}

// 마지막 시도가 실패·취소됐거나 아직 도는 중이면 state에는 이전 성공본의 집계가 없다.
// 화면에 남아 있는 번역본의 리포트에서 읽는다 — 새로고침 뒤에도 미번역 수가 보이게.
async function refreshPublishedSummary(id) {
  const shown = state.lastSuccess;
  let report;
  try { report = await apiGet(`/api/jobs/${id}/translate/report?lang=ko`, { timeoutMs: POLL_TIMEOUT_MS }); }
  catch (_) { return; } // 부가 정보 — 없으면 요약 없이 둔다
  if (state.currentJobId !== id || !shown || state.lastSuccess !== shown
      || (shown.run_id && report.run_id !== shown.run_id)) return;
  renderTranslateSummary(report);
}

// 직전 번역 실패 사유 칩 — 결과 툴바와 전체 화면 뷰어 양쪽. 종전에는 3.6초 토스트 뒤 버튼만
// 되돌아와, 자리를 비웠거나 다시 연 사용자는 번역이 실패한 줄도 몰랐다("버튼이 그대로").
// null이면 숨긴다(번역 시작·완료·잡 전환). 빈 문자열은 사유 없는 실패로 보인다.
export function renderTranslateError(message) {
  const info = message == null ? null : translateErrorText(message);
  for (const node of [el.translateError, el.viewerTranslateError]) {
    if (!node) continue;
    node.hidden = !info;
    node.textContent = info ? `번역 실패 — ${info.text}` : '';
    if (info && info.detail) node.title = info.detail;
    else node.removeAttribute('title');
  }
}

// 전체 화면 뷰어는 결과 툴바를 덮는다 — 뷰어에서 [한국어로 읽기]를 누르면 CTA만 사라지고
// 진행 표시는 가려진 툴바에 있었다. 뷰어 툴바의 진행 표시를 같은 상태로 함께 움직인다.
function setViewerProgressHidden(hidden) {
  if (el.viewerTranslateProgress) el.viewerTranslateProgress.hidden = hidden;
}

/* ── 컨트롤 3종 교체 노출 ─────────────────────────────────────────────── */
// 진행 표시가 사라질 때 취소 버튼에 있던 키보드 포커스는 대신 나타난 컨트롤로 넘긴다.
function cancelHasFocus() {
  return typeof document !== 'undefined' && !!document.activeElement
    && document.activeElement === el.translateCancel;
}

export function showTranslateButton() {
  const handOver = cancelHasFocus();
  el.translateBtn.hidden = false;
  el.translateProgress.hidden = true;
  setViewerProgressHidden(true);
  el.langToggle.hidden = true;
  el.viewerLangToggle.hidden = true;
  applyRetranslateControls();
  el.translateBtn.disabled = false;
  el.readerTranslateBtn.disabled = false; // 리더 CTA도 같은 시작 경로 — 함께 복원
  applyTranslateAvailability(); // 프로바이더 미설정이면 비활성 + 안내 title (CTA 노출도 갱신)
  // 직전 429 잠금이 아직 유효하면(잡 전환 포함) 다시 비활성 — 표시와 동작 일치
  applyRetryLock(retryLockRemaining('translateRetryAt'), [el.translateBtn, el.readerTranslateBtn]);
  if (handOver) el.translateBtn.focus();
}
export function showTranslateProgress(current, total) {
  el.translateBtn.hidden = true;
  el.translateProgress.hidden = false;
  setViewerProgressHidden(false);
  renderTranslateError(null); // 다시 시도 중 — 직전 실패 사유는 내린다
  const readable = readableTranslation(state) === 'done'; // 다시 번역하는 중 — 이전 번역을 계속 보인다
  el.langToggle.hidden = !readable;
  el.viewerLangToggle.hidden = !readable;
  applyRetranslateControls();
  el.translateCancel.removeAttribute('aria-disabled');
  updateTranslateProgress(current, total);
  applyReaderTranslateCta(); // 번역 중에는 리더 CTA 숨김
}
export function showLangToggle() {
  if (cancelHasFocus()) {
    el.langToggle.hidden = false;
    (state.currentLang === 'ko' ? el.langKo : el.langOrig).focus();
  }
  el.translateBtn.hidden = true;
  el.translateProgress.hidden = true;
  setViewerProgressHidden(true);
  renderTranslateError(null);
  el.langToggle.hidden = false;
  el.viewerLangToggle.hidden = false;
  applyRetranslateControls();
  applyTranslateAvailability(); // 다시 번역 버튼의 잠금·안내 (리더 CTA 숨김 포함)
}

export function updateTranslateProgress(current, total) {
  const cur = Number(current) || 0;
  const tot = Number(total) || 0;
  const label = tot > 0 ? `번역 중 ${cur}/${tot}` : '번역 중…';
  const determinate = tot > 0;
  const width = determinate ? `${Math.min(100, Math.max(0, (cur / tot) * 100))}%` : '';
  for (const [labelNode, track, fill] of [
    [el.translateProgressLabel, el.translateProgressTrack, el.translateProgressFill],
    [el.viewerTranslateProgressLabel, el.viewerTranslateProgressTrack, el.viewerTranslateProgressFill],
  ]) {
    if (!labelNode || !track || !fill) continue;
    labelNode.textContent = label;
    track.classList.toggle('indeterminate', !determinate);
    fill.style.width = width;
  }
}

export function setLangSegActive(lang) {
  const ko = lang === 'ko';
  for (const [button, active] of [
    [el.langOrig, !ko],
    [el.langKo, ko],
    [el.viewerLangOrig, !ko],
    [el.viewerLangKo, ko],
  ]) {
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', active ? 'true' : 'false');
  }
}

// 문서/레이아웃/리더 뷰 컨테이너의 lang="ko" 속성 토글 (CJK 조판 CSS 적용용).
export function setResultLangAttr() {
  const ko = state.currentLang === 'ko';
  for (const node of [el.previewBody, el.doclayoutBody, el.readerContent]) {
    if (!node) continue;
    if (ko) node.setAttribute('lang', 'ko');
    else node.removeAttribute('lang');
  }
}

// 현재 언어에 맞춰 Markdown을 다시 세팅한다. 문서 HTML은 현재
// 보기 토글과 분리해 원문/한국어 버튼을 각각 고정하므로 잘못된 언어 파일을
// 조용히 받지 않는다. 아카이브는 ko 파일이 자동 포함되므로 원본 URL 그대로 둔다.
export function applyDownloadLangs() {
  const u = state.resultUrls || {};
  const base = state.currentBaseName || 'document';
  const suffix = state.currentLang === 'ko' ? '.ko' : '';
  setDownload(el.dlMd, u.markdown ? withLangUrl(u.markdown, state.currentLang) : null, `${base}${suffix}.md`);
  setDownload(el.dlZip, u.archive || null, `${base}.markdown.zip`);
  setDownload(el.dlDoc, u.documentHtml || null, `${base}.html`);
  setDownload(
    el.viewerDlHtml,
    u.documentHtml ? withLangUrl(u.documentHtml, state.currentLang) : null,
    `${base}${suffix}.html`,
  );
  syncDownloads();
}

function showNoTargets(data) {
  state.translateState = 'no-targets';
  el.translateBtn.hidden = true;
  el.translateProgress.hidden = true;
  setViewerProgressHidden(true);
  el.langToggle.hidden = true;
  el.viewerLangToggle.hidden = true;
  renderTranslateSummary(data);
  const reason = data.no_target_reason || '번역할 영어 문장이 없습니다. 원문을 유지합니다.';
  for (const node of [el.translateSummary, el.viewerTranslateSummary]) {
    if (node) node.textContent = `대상 0개 · ${reason}`;
  }
  applyReaderTranslateCta();
  applyPdfExport();
}

// 서버가 아직 내줄 수 있는 이전 성공본. 손상됐거나(needs_repair) 번역 대상이 없던 판이면 null.
function usableSuccess(data) {
  const previous = data?.last_success;
  if (data?.needs_repair || !previous || previous.no_targets
      || !(previous.legacy === true || (typeof previous.run_id === 'string' && previous.run_id))) return null;
  return previous;
}

// 방금 끝난(또는 이미 끝나 있던) 번역본. 실행 번호가 없는 옛 잡은 legacy로 적는다.
function finishedSuccess(data) {
  return usableSuccess(data) || (data?.run_id ? { run_id: data.run_id } : { legacy: true, run_id: null });
}

// 실패·취소한 시도 뒤에 이전 성공본을 다시 보인다. 상태를 조회하지 못했으면(last_success 필드
// 자체가 없음) 지금까지 읽고 있던 번역본을 그대로 믿는다.
function restoreLastSuccess(data, messageFromEvent) {
  const previous = usableSuccess(data)
    || (data?.last_success === undefined && !data?.needs_repair ? state.lastSuccess : null);
  if (!previous) return false;
  state.lastSuccess = previous;
  state.translateState = 'done';
  state.translationRunId = previous.run_id || null;
  showLangToggle();
  applyPdfExport();
  if (data?.status !== 'canceled') {
    const message = data?.error || data?.message || messageFromEvent;
    if (message) renderTranslateError(message);
  }
  if (!state.translateSummary) refreshPublishedSummary(state.currentJobId);
  return true;
}

// 결과 뷰 진입 시 번역 상태를 조회해 알맞은 컨트롤을 노출한다 (done 잡에서만 호출).
export async function initTranslateForJob() {
  const id = state.currentJobId;
  if (!id) return;
  const gen = state.translateGen;
  let st = null;
  try {
    st = await apiGet(`/api/jobs/${id}/translate/state?lang=ko`, { timeoutMs: POLL_TIMEOUT_MS });
  } catch (_) { /* state 엔드포인트 불가 → 버튼 노출로 폴백 */ }
  if (state.currentJobId !== id || state.translateGen !== gen) return;
  const status = st?.status === 'done' && st.needs_repair ? 'error' : st?.status || 'none';
  state.translationRunId = st?.run_id || null;
  state.lastSuccess = status === 'done' && !st.no_targets ? finishedSuccess(st) : usableSuccess(st);
  if (status === 'done' && st.no_targets) { showNoTargets(st); return; }
  if (['error', 'canceled'].includes(status) && restoreLastSuccess(st)) return;
  state.translateState = status;
  const ui = translateUiStateFor(status);
  if (ui === 'progress') {
    showTranslateProgress(st && st.current, st && st.total);
    connectTranslateEvents(id); // 진행 중이던 번역에 재접속
    if (state.lastSuccess) refreshPublishedSummary(id);
  } else if (ui === 'toggle') {
    showLangToggle(); // 이미 번역 완료 → 토글만 노출(원문 기본, 사용자가 선택)
    renderTranslateSummary(st); // state에 병합된 사유별 집계를 그대로 요약
  } else {
    showTranslateButton();
    // 지난 번역이 실패한 잡을 다시 열었다 — state.json의 사유를 그대로 보인다
    if (status === 'error') renderTranslateError((st && st.error) || '');
  }
  applyPdfExport(); // 이미 번역된 잡을 열면 이 시점에 대조 PDF 버튼이 나타난다
  if (state.viewerOpen && state.viewerIntent.lang === 'ko' && readableTranslation(state) === 'done') setLang('ko');
}

// [한국어 번역] / 리더 [한국어로 읽기] 클릭 → 번역 시작 (공용 경로).
export function startTranslate() {
  return requestTranslation({ force: false });
}

// 번역을 시작한 버튼(키보드 포커스). 요청 중 비활성·숨김이 되면 브라우저가 포커스를 body로
// 보내므로, 보내기 전에 기억해 두고 이어받을 곳을 정한다.
function focusedTrigger() {
  const active = typeof document !== 'undefined' ? document.activeElement : null;
  return active && [el.translateBtn, el.translateConfirmCancel, ...retranslateButtons()].includes(active)
    ? active : null;
}

function showStartedProgress(trigger) {
  showTranslateProgress(0, 0);
  if (!trigger) return;
  const target = trigger === el.viewerTranslateRetryFailed ? el.readerPagePane : el.translateCancel;
  if (target) target.focus({ preventScroll: true });
}

async function requestTranslation(mode) {
  const id = state.currentJobId;
  if (state.opening || state.currentWorkflow === 'markdown_zip' || !id || state.displayedStatus !== 'done' || state.translateRequestPending
      || state.translateState === 'running' || state.translateAvailable === false || state.reread) return;
  const gen = state.translateGen;
  const waiting = retryLockRemaining('translateRetryAt');
  if (waiting) { // 직전 429의 대기 시간이 남아 있다 — 요청을 보내지 않는다
    showToast(`요청이 많습니다 — ${waiting}초 후 다시 시도해 주세요.`, 'warn');
    return;
  }
  const trigger = focusedTrigger();
  state.translateRequestPending = true;
  // 지금 읽을 수 있는 번역본만 이어서 보인다 — 손상돼 다시 만드는 판을 되살리지 않는다.
  const previous = state.translateState === 'done' ? state.lastSuccess : null;
  applyTranslateAvailability();
  let res = null;
  let data = null;
  try {
    res = await fetch(`/api/jobs/${id}/translate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify({ lang: 'ko', ...mode }), signal: requestSignal(POLL_TIMEOUT_MS),
    });
    const text = await res.text();
    data = text ? safeParse(text) : null;
  } catch (_) {
    if (state.currentJobId !== id || state.translateGen !== gen) return;
    state.translateRequestPending = false;
    applyTranslateAvailability();
    showToast('번역 요청 접수 여부를 확인하고 있습니다.', 'warn');
    state.lastSuccess = previous;
    state.translateState = 'running';
    showStartedProgress(trigger);
    startTranslatePolling(id);
    return;
  }
  if (state.currentJobId !== id || state.translateGen !== gen) return;
  state.translateRequestPending = false;

  if (!res.ok) {
    applyTranslateAvailability();
    if (trigger && !trigger.disabled) trigger.focus({ preventScroll: true });
    const detail = (data && typeof data.detail === 'string') ? data.detail : null;
    if (res.status === 429) {
      // 레이트리밋/동시 번역 상한 — Retry-After만큼 안내하고 버튼을 잠근다
      const notice = rateLimitNotice(res.headers.get('Retry-After'), detail);
      showToast(notice.message, 'warn');
      lockRetry('translateRetryAt', 'translateRetryTimer', notice.seconds,
        [el.translateBtn, el.readerTranslateBtn, ...retranslateButtons()], applyTranslateAvailability);
    } else if (res.status === 503) showToast(detail || '번역 프로바이더가 설정되지 않았습니다.', 'error');
    else if (res.status === 409) showToast(detail || '아직 완료되지 않은 작업은 번역할 수 없습니다.', 'warn');
    else if (res.status === 400) showToast(detail || '지원하지 않는 번역 언어입니다.', 'error');
    else showToast(detail || `번역 요청에 실패했습니다. (${res.status})`, 'error');
    return;
  }

  // 202/200 — 이미 번역돼 있으면(done) 바로 토글, 아니면 진행 UI + 구독.
  state.lastSuccess = previous;
  state.translateState = 'running';
  if (!data || !['done', 'running'].includes(data.status) || (data.job_id && data.job_id !== id)) {
    // POST may already have been accepted. Recheck status without resubmission.
    showStartedProgress(trigger);
    startTranslatePolling(id);
    return;
  }
  state.translationRunId = data.run_id || null;
  if (data.status === 'done') { onTranslateDone(id, data); return; }
  showStartedProgress(trigger);
  connectTranslateEvents(id);
}

export function connectTranslateEvents(id) {
  teardownTranslate(); // 중복 구독 방지
  if (typeof EventSource === 'undefined') { startTranslatePolling(id); return; }
  let es;
  try {
    es = new EventSource(`/api/jobs/${id}/translate/events?lang=ko`);
  } catch (_) { startTranslatePolling(id); return; }
  state.translateEs = es;
  const gen = state.translateGen;
  const isCurrent = () => state.currentJobId === id && state.translateGen === gen
    && state.translateEs === es;

  state.translateOpeningTimer = setTimeout(() => {
    if (isCurrent()) startTranslatePolling(id);
  }, POLL_TIMEOUT_MS);
  const connected = () => {
    if (!isCurrent()) return;
    clearTimeout(state.translateOpeningTimer);
    state.translateOpeningTimer = 0;
    state.translatePromoteAttempts = 0;
  };
  es.addEventListener('open', connected);
  es.addEventListener('progress', (e) => {
    if (!isCurrent()) return;
    connected();
    state.translateSseErrors = 0;
    const d = parseEventData(e);
    if (d?.run_id && state.translationRunId && d.run_id !== state.translationRunId) { startTranslatePolling(id); return; }
    if (d) { state.translateState = 'running'; showTranslateProgress(d.current, d.total); }
  });
  es.addEventListener('done', (e) => {
    if (!isCurrent()) return;
    const payload = parseEventData(e);
    if (!payload) { startTranslatePolling(id); return; }
    onTranslateDone(id, payload);
  });
  es.addEventListener('error', (e) => {
    if (!isCurrent()) return;
    const d = parseEventData(e);
    if (d) onTranslateError(id, d);        // 서버가 보낸 번역 오류(JSON)
    else handleTranslateConnError(id, es); // 전송 계층 오류(데이터 없음)
  });
}

export function handleTranslateConnError(id, es) {
  if (state.currentJobId !== id || !state.translateEs || (es && es !== state.translateEs)) return;
  state.translateSseErrors += 1;
  // 첫 응답이 비-200이면 EventSource는 CLOSED(2)로 오류를 한 번만 내고 재접속하지 않는다 —
  // 번역에는 목록 폴링 같은 보조 경로가 없어 '번역 중 x/y'가 영구히 남았다(frontend-1).
  const closed = !!es && es.readyState === 2;
  if (closed || state.translateSseErrors >= 2) startTranslatePolling(id);
}

// SSE 불가/불안정 시 state를 폴링해 진행/완료/오류를 반영하는 폴백.
export function startTranslatePolling(id) {
  teardownTranslate();
  const gen = state.translateGen;
  let inFlight = false;
  const promoteAt = Date.now() + ssePromoteDelay(state.translatePromoteAttempts);
  const timer = setInterval(async () => {
    if (state.currentJobId !== id || state.translateGen !== gen || inFlight
        || (typeof document !== 'undefined' && document.hidden)) return;
    let st;
    inFlight = true;
    try { st = await apiGet(`/api/jobs/${id}/translate/state?lang=ko`, { timeoutMs: POLL_TIMEOUT_MS }); }
    catch (error) {
      if (state.currentJobId === id && state.translateGen === gen && error.status === 404) {
        teardownTranslate();
        state.translateState = 'none';
        state.lastSuccess = null;
        showTranslateButton();
      }
      return;
    }
    finally { inFlight = false; }
    if (state.currentJobId !== id || state.translateGen !== gen) return;
    const status = st && st.status;
    if (st?.run_id) state.translationRunId = st.run_id;
    if (status === 'running') {
      state.translateState = 'running';
      showTranslateProgress(st.current, st.total);
      if (typeof EventSource !== 'undefined' && Date.now() >= promoteAt) {
        state.translatePromoteAttempts += 1;
        connectTranslateEvents(id);
      }
      return;
    }
    clearInterval(timer);
    if (state.translatePollTimer === timer) state.translatePollTimer = 0;
    if (status === 'done') onTranslateDone(id, st); // 폴백 경로의 state에도 사유별 집계가 있다
    else if (status === 'error' || status === 'canceled') showTranslateFailure(st);
    else { state.translateState = status || 'none'; showTranslateButton(); }
  }, 1500);
  state.translatePollTimer = timer;
}

export function onTranslateDone(id, payload) {
  if (state.currentJobId !== id) return;
  if (payload?.needs_repair) { showTranslateFailure(payload); return; }
  if (payload?.run_id && state.translationRunId && payload.run_id !== state.translationRunId) {
    startTranslatePolling(id);
    return;
  }
  teardownTranslate();
  if (payload?.no_targets) { showNoTargets(payload); return; }
  const previous = state.lastSuccess; // 다시 번역한 경우에만 있다
  state.translateState = 'done';
  state.lastSuccess = finishedSuccess(payload);
  if (state.researchDocument?.job_id === id) loadDocument(state.researchDocument).catch(onError);
  showLangToggle();
  if (previous) {
    finishRetranslation(id, payload, previous);
    return;
  }
  applyPdfExport(); // 번역이 끝나는 즉시 원문·한국어 대조 PDF 내보내기 노출
  // done 이벤트의 counts(원문 유지 개수)를 즉시 보여 주고, 사유별 집계는 이어서 채운다.
  renderTranslateSummary(payload);
  refreshTranslateSummary(id);
  setLang('ko'); // 완료 직후 자동으로 한국어 뷰로 전환
}

// 다시 번역이 끝났다. 보던 언어는 바꾸지 않고, 새 판이면 브라우저에 남은 옛 한국어만 버린다.
function finishRetranslation(id, payload, previous) {
  applyPdfExport();
  if ((payload?.run_id || null) === (previous.run_id || null)) {
    // 보낼 문단이 없었거나 요청이 접수되지 않았다 — 서버의 번역본은 그대로다.
    refreshTranslateSummary(id);
    showToast('새로 번역한 문단이 없어 기존 번역을 유지합니다.', 'warn');
    return;
  }
  renderPdfReport(null); // 옛 번역으로 만든 PDF의 리포트
  renderTranslateSummary(payload);
  refreshTranslateSummary(id);
  const kept = state.translateSummary ? state.translateSummary.kept : 0;
  showToast(kept ? `다시 번역했습니다. 원문으로 남은 문단이 ${kept}곳 있습니다.` : '다시 번역했습니다.', kept ? 'warn' : '');
  forgetReaderText('ko');
  if (state.currentLang === 'ko') reloadLanguageView();
}

// 리더가 받아 둔 한 언어의 본문·목차·좌표를 버린다 — 다음에 그릴 때 새로 받는다.
export function forgetReaderText(key) {
  clearReaderAlignmentRetryLanguage(state.currentJobId, key);
  state.readerPages[key] = null;
  state.readerOutline[key] = null;
  state.readerAlignments[key] = new Map();
}

export async function onTranslateError(id, d) {
  if (state.currentJobId !== id) return;
  teardownTranslate();
  const gen = state.translateGen;
  // SSE reports the attempt, not whether the prior files are still usable.
  let st;
  try {
    st = await apiGet(`/api/jobs/${id}/translate/state?lang=ko`, { timeoutMs: POLL_TIMEOUT_MS });
  } catch (_) {
    // No verified output. Keep the retry button available.
  }
  if (state.currentJobId !== id || state.translateGen !== gen) return;
  if (st?.run_id) state.translationRunId = st.run_id;
  if (st?.status === 'running') { startTranslatePolling(id); return; }
  if (st?.status === 'done' && !st.needs_repair) { onTranslateDone(id, st); return; }
  const terminal = ['error', 'canceled'].includes(st?.status);
  showTranslateFailure(terminal ? st : { status: d?.canceled ? 'canceled' : 'error' }, d?.message);
}

function showTranslateFailure(st, messageFromEvent) {
  teardownTranslate();
  const canceled = st.status === 'canceled';
  const reason = st.error || messageFromEvent || '';
  if (restoreLastSuccess(st, messageFromEvent)) {
    if (canceled) showToast('번역이 취소되었습니다. 이전 번역을 유지합니다.', 'warn');
    else showToast(`번역에 실패해 이전 번역을 유지합니다 — ${translateErrorText(reason).text}`, 'error');
    return;
  }
  state.lastSuccess = null;
  state.translateState = canceled ? 'canceled' : 'error';
  if (state.currentLang === 'ko') setLang('orig');
  showTranslateButton(); // 버튼 복원(재시도 가능)
  applyPdfExport();
  if (canceled) {
    showToast('번역이 취소되었습니다.', 'warn');
    return;
  }
  renderTranslateError(reason); // 토스트가 사라져도 버튼 옆에 남는다
  showToast(`번역 실패 — ${translateErrorText(reason).text}`, 'error');
}

// 취소(✕) — 요청만 보내고, UI 확정은 error(canceled) 이벤트/폴링에 맡긴다. 기다리는 동안
// disabled로 바꾸지 않는다 — 누른 버튼이 비활성이 되면 키보드 포커스가 body로 빠진다.
export async function cancelTranslate() {
  const id = state.currentJobId;
  if (!id || el.translateCancel.hasAttribute('aria-disabled')) return;
  const gen = state.translateGen;
  el.translateCancel.setAttribute('aria-disabled', 'true');
  let ok = false;
  try {
    const res = await fetch(`/api/jobs/${id}/translate/cancel?lang=ko`, { method: 'POST', signal: requestSignal(POLL_TIMEOUT_MS) });
    ok = res.ok || res.status === 404;
  } catch (_) { /* 네트워크 오류 */ }
  if (state.currentJobId !== id || state.translateGen !== gen) return;
  if (!ok) {
    el.translateCancel.removeAttribute('aria-disabled');
    showToast('번역 취소 요청에 실패했습니다.', 'error');
  }
  // 성공: error(canceled) 이벤트 또는 state 폴링이 버튼을 복원한다.
}

// 언어 토글. 캐시를 무효화하고 현재 탭을 새 언어로 다시 로드한다.
export function setLang(lang) {
  const next = lang === 'ko' ? 'ko' : 'orig';
  setLangSegActive(next);
  if (state.viewerOpen) state.viewerIntent = { open: true, page: state.readerPage, lang: next };
  if (state.currentLang === next) {
    if (state.viewerOpen) syncViewerSearch();
    return;
  }
  clearReaderAlignmentRetryLanguage(state.currentJobId, state.currentLang);
  state.currentLang = next;
  setResultLangAttr();
  reloadLanguageView();
}

// 지금 언어의 결과 화면을 비우고 활성 탭부터 다시 받는다 (언어 전환·새 번역본·다시 읽은 쪽 공개).
export function reloadLanguageView() {
  resetViewRequests();
  state.readerActiveBlock = '';
  state.readerOutlineSignature = '';
  state.previewLoaded = false;
  state.markdownLoaded = false;
  state.docLayoutLoaded = false;
  el.previewBody.innerHTML = '';
  el.doclayoutBody.innerHTML = '';
  el.mdCode.textContent = '';
  applyDownloadLangs();
  reloadActiveResultTab();
  if (state.viewerOpen) {
    renderViewerThumbnails();
    loadViewerManifest();
    syncViewerSearch();
  }
}

// 번역본 fetch가 404/실패일 때 조용히 원문으로 되돌린다 (호출부가 재로드).
export function revertToOriginal(reason) {
  if (state.currentLang !== 'ko') return false;
  clearReaderAlignmentRetryLanguage(state.currentJobId, state.currentLang);
  resetViewRequests();
  state.currentLang = 'orig';
  setLangSegActive('orig');
  setResultLangAttr();
  applyDownloadLangs();
  state.previewLoaded = false;
  state.markdownLoaded = false;
  state.docLayoutLoaded = false;
  el.previewBody.innerHTML = '';
  el.doclayoutBody.innerHTML = '';
  el.mdCode.textContent = '';
  showToast(reason || '번역본을 불러오지 못해 원문을 표시합니다.', 'warn');
  return true;
}

// 현재 활성 결과 탭만 다시 로드 (썸네일·질문 탭은 언어 무관 → 스킵).
// 리더는 언어별 캐시가 있으면 같은 페이지를 새 언어로 즉시 재스왑한다.
export function reloadActiveResultTab() {
  const active = el.tabs.find((t) => t.classList.contains('active'));
  const name = active ? active.dataset.tab : 'preview';
  if (name === 'preview') loadPreview();
  else if (name === 'markdown') loadMarkdown();
  else if (name === 'doclayout') loadDocLayout();
  else if (name === 'reader') loadReader();
}
