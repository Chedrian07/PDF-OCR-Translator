import { ssePromoteDelay, syncedStreamPageNo } from './core.js';
import { el, state } from './state.js';
import { isTerminal, parseEventData } from './ui.js';
import { POLL_TIMEOUT_MS, checkedJob, fetchJob } from './api.js';
import {
  appendSystemLine, applyStreamReset, cancelLiveImage, drainGroundToUI, enqueueToken, flushStream,
  restoreTokenReplay,
} from './live.js';
import {
  applyProgress, closeDeletedJob, hasLiveContent, refreshJobs, renderJob,
  setStopButton, updateHeaderChip,
} from './jobs.js';
import { renderError, renderPartialResult, renderRetry, showKeptResult } from './results.js';
import { teardownTranslate } from './translate.js';
import { clearDocument } from './library.js';
import { teardownQa } from './qa.js';
import { teardownReader } from './reader.js';

/* ============================ SSE + fallback ============================ */


function clearOpeningTimer() {
  clearTimeout(state.sseOpeningTimer);
  state.sseOpeningTimer = 0;
}

export function teardownConnections() {
  clearDocument();
  clearOpeningTimer();
  if (state.es) { try { state.es.close(); } catch (_) { /* ignore */ } state.es = null; }
  if (state.fallbackTimer) { clearInterval(state.fallbackTimer); state.fallbackTimer = 0; }
  clearSsePromote(); // 잡 전환·삭제·터미널 상태에서 재승격 재시도도 함께 정리
  cancelLiveImage();
  if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = 0; }
  clearTimeout(state.previewTimer);
  state.previewTimer = 0;
  state.previewDirty = false;
  state.fallbackActive = false;
  state.sseErrorCount = 0;
  teardownTranslate(); // 잡 전환·삭제·페이지 이탈 시 번역 구독도 함께 정리
  teardownQa();        // 질문 탭도 잡 단위 — 이전 잡의 대화 로그/진행 정리
  teardownReader();    // 리더 이미지 재시도 타이머 정리
}

// 최초 구독(selectJob 경로)과 폴링 강등 후 재승격 시도가 공유하는 진입점.
// 재승격 중에는 fallbackActive를 건드리지 않는다 — open 성공까지 폴링 유지.
export function startStream(id) {
  clearOpeningTimer();
  // 중복 구독 방지 — 이미 열린 연결을 덮어쓰면 그 EventSource는 참조를 잃고도
  // 서버 retry(3초) 주기로 영원히 재접속하며 token/done을 두 번씩 배달한다.
  if (state.es) { try { state.es.close(); } catch (_) { /* ignore */ } state.es = null; }
  state.sseErrorCount = 0;

  if (typeof EventSource === 'undefined') {
    appendSystemLine('이 브라우저는 실시간 스트림을 지원하지 않아 상태 폴링을 사용합니다.', 'warn');
    startFallbackPolling(id);
    return;
  }

  let es;
  try {
    es = new EventSource(`/api/jobs/${id}/events`);
  } catch (_) {
    if (!state.fallbackActive) startFallbackPolling(id);
    scheduleSsePromote(id); // 강등은 임시 — 백오프 후 다시 시도
    return;
  }
  state.es = es;
  const gen = state.openGen;
  const current = () => state.currentJobId === id && state.openGen === gen && state.es === es;

  state.sseOpeningTimer = setTimeout(() => {
    if (!current()) return;
    es.close();
    handleSseConnError(id, es);
  }, POLL_TIMEOUT_MS);
  es.addEventListener('open', () => {
    if (!current()) return;
    clearOpeningTimer();
    state.sseErrorCount = 0;
    clearSsePromote(); // 재승격 성공 — 백오프 단계 리셋
    if (state.fallbackActive) stopFallbackPolling(); // 폴링 해제, 정상 복귀
    if (!state.streamConnected) {
      state.streamConnected = true;
      appendSystemLine('실시간 스트림에 연결되었습니다.');
    } else {
      // 서버의 replay 이벤트가 누적 원문으로 세 패널을 다시 동기화한다.
      // replay가 비어 있는(아직 OCR 토큰 없음) 재연결도 연결 자체는 정상이다.
      flushStream(false);
      drainGroundToUI(false);
      state.streamPageNo = syncedStreamPageNo(state.streamPageNo, state.ground);
      appendSystemLine('스트림 재연결됨 — 누적 출력을 동기화합니다.');
    }
  });

  es.addEventListener('progress', (e) => {
    if (!current()) return;
    const d = parseEventData(e);
    if (d) applyProgress(d);
  });

  es.addEventListener('token', (e) => {
    if (!current()) return;
    const d = parseEventData(e);
    if (d && typeof d.text === 'string') enqueueToken(d.text);
  });

  es.addEventListener('replay', (e) => {
    if (!current()) return;
    restoreTokenReplay(parseEventData(e));
  });

  // 서버가 이미 보낸 출력을 폐기하고 그 페이지부터 다시 처리한다 (재시도·
  // 반복 감지 폴백·텍스트 레이어 복구·실패 플레이스홀더).
  es.addEventListener('reset', (e) => {
    if (!current()) return;
    applyStreamReset(parseEventData(e));
  });

  es.addEventListener('done', (e) => {
    if (!current()) return;
    onJobDone(id, parseEventData(e) || {});
  });

  es.addEventListener('error', (e) => {
    if (!current()) return;
    const d = parseEventData(e);
    if (d) onJobError(id, d);          // server-sent job error (has JSON data)
    else handleSseConnError(id, es);   // transport-level error (no data)
  });
}

// EventSource.CLOSED — 브라우저 밖(테스트)에서는 상수가 없을 수 있다.
const SSE_CLOSED = 2;

export function handleSseConnError(id, es) {
  if (state.currentJobId !== id) return;
  if (es && es !== state.es) return; // 이미 교체·정리된 옛 연결의 늦은 오류
  if (state.fallbackActive) {
    clearOpeningTimer();
    // 폴링 중의 재승격 시도가 실패 — es를 닫고(브라우저 자동 재시도 차단)
    // 다음 백오프 단계로 재시도만 예약한다. 폴링은 그대로 유지된다.
    if (state.es) { try { state.es.close(); } catch (_) { /* ignore */ } state.es = null; }
    scheduleSsePromote(id);
    return;
  }
  state.sseErrorCount += 1;
  // 첫 응답이 비-200(프록시 502·404, 잘못된 Content-Type)이면 EventSource는 CLOSED가 되어
  // error를 딱 한 번 내고 다시 접속하지 않는다(WHATWG "fail the connection"). 2회를
  // 기다리면 폴백도 재승격도 영영 켜지지 않는다(frontend-1) — 닫혔으면 바로 강등한다.
  // 연결 도중 끊김(CONNECTING, 브라우저가 스스로 재접속)에만 2회 규칙을 쓴다.
  const closed = !!es && es.readyState === SSE_CLOSED;
  if (closed || state.sseErrorCount >= 2) {
    clearOpeningTimer();
    if (state.es) { try { state.es.close(); } catch (_) { /* ignore */ } state.es = null; }
    appendSystemLine('라이브 스트림을 사용할 수 없어 상태 폴링으로 전환했습니다 — 주기적으로 재연결을 시도합니다.', 'warn');
    startFallbackPolling(id);
    scheduleSsePromote(id); // 강등은 임시 — 백오프 후 SSE 재승격 시도
  }
}

// 폴링 강등 후 SSE 재승격 시도를 백오프(10s→20s→30s 상한)로 예약한다.
// 타이머는 teardownConnections / 터미널 폴링 / open 성공에서 정리된다.
export function scheduleSsePromote(id) {
  if (state.ssePromoteTimer) clearTimeout(state.ssePromoteTimer);
  const delay = ssePromoteDelay(state.ssePromoteAttempts);
  state.ssePromoteAttempts += 1;
  state.ssePromoteTimer = setTimeout(() => {
    state.ssePromoteTimer = 0;
    // 잡 전환·터미널(폴링 해제)·이미 복귀한 경우에는 시도하지 않는다
    if (state.currentJobId !== id || !state.fallbackActive) return;
    if (typeof document !== 'undefined' && document.hidden) {
      scheduleSsePromote(id);
      return;
    }
    startStream(id);
  }, delay);
}

export function clearSsePromote() {
  if (state.ssePromoteTimer) { clearTimeout(state.ssePromoteTimer); state.ssePromoteTimer = 0; }
  state.ssePromoteAttempts = 0;
}

export function stopFallbackPolling() {
  if (state.fallbackTimer) { clearInterval(state.fallbackTimer); state.fallbackTimer = 0; }
  state.fallbackActive = false;
}

export function startFallbackPolling(id) {
  state.fallbackActive = true;
  if (state.fallbackTimer) clearInterval(state.fallbackTimer);
  // 폴링 요청은 한 번에 하나 — 느린 서버(응답 2–3초)에서 1초 틱이 겹치면 완료 응답이
  // 여러 개 도착해 renderJob·refreshJobs·/html 요청이 중복되고, 순서가 뒤바뀐 진행
  // 스냅샷이 진행바를 뒤로 돌렸다(frontend-12). 이 폴링이 해제·교체된 뒤 도착한 늦은
  // 응답도 버린다(timer 동일성).
  let inFlight = false;
  const timer = setInterval(async () => {
    const current = () => state.currentJobId === id && state.fallbackTimer === timer;
    if (!current()) {
      clearInterval(timer);
      if (state.fallbackTimer === timer) state.fallbackTimer = 0;
      return;
    }
    if (inFlight || (typeof document !== 'undefined' && document.hidden)) return;
    inFlight = true;
    let job;
    try {
      job = await fetchJob(id);
    } catch (e) {
      if (e.status === 404 && current()) {
        clearInterval(timer);
        state.fallbackTimer = 0;
        state.fallbackActive = false;
        clearSsePromote();
        if (state.es) { try { state.es.close(); } catch (_) { /* ignore */ } state.es = null; } // 재승격 시도 중이던 es
        closeDeletedJob(id, { remote: true });
      }
      return;
    } finally {
      inFlight = false;
    }
    // SSE가 이 fetch 사이에 재승격됐다면(stopFallbackPolling) 이 스냅샷은 이미 낡았다.
    // 그대로 적용하면 groundAnnounce가 expectAnnounce를 다시 세워 다음 <PAGE> 마커를
    // 재확인으로 삼켜 버리고, 그 뒤 페이지 번호가 한 칸씩 밀린다. 터미널 상태도 살아난
    // 스트림의 done/error가 직접 전달하므로 여기서 다시 렌더하지 않는다.
    if (!current() || !state.fallbackActive) return;
    if (isTerminal(job.status)) {
      clearInterval(timer);
      state.fallbackTimer = 0;
      state.fallbackActive = false;
      clearSsePromote(); // 터미널 — 재승격 재시도도 정리
      if (state.es) { try { state.es.close(); } catch (_) { /* ignore */ } state.es = null; } // 재승격 시도 중이던 es
      flushStream(true);
      drainGroundToUI(true);
      renderJob(job);
      refreshJobs();
    } else {
      applyProgress(Object.assign({}, job.progress || {}, {
        status: job.status,
        queue_position: job.queue_position, // 상세 폴링도 대기열 위치를 반영
      }));
    }
  }, 1000);
  state.fallbackTimer = timer;
}

export async function onJobDone(id, data) {
  if (state.currentJobId !== id) return;
  flushStream(true);
  drainGroundToUI(true);
  teardownConnections();
  state.displayedStatus = 'done';
  updateHeaderChip('done');
  setStopButton('done');

  let job = null;
  const gen = state.openGen;
  try {
    job = await fetchJob(id);
  } catch (error) {
    if (gen !== state.openGen || state.currentJobId !== id) return;
    if (error.status === 404) { closeDeletedJob(id, { remote: true }); return; }
    // A valid done event carries the same job-specific URLs as the detail.
    // Retain the original ZIP workflow if the final detail is temporarily down.
    try {
      job = checkedJob({
        job_id: id, filename: el.jobFilename.textContent || 'document.pdf',
        workflow: state.currentWorkflow, status: 'done', result: data,
      }, id);
    } catch (_) {
      state.displayedStatus = 'running';
      startFallbackPolling(id);
      return;
    }
  }
  if (state.currentJobId !== id || gen !== state.openGen) return;

  renderJob(job);
  if (!isTerminal(job.status)) startFallbackPolling(id);
  refreshJobs();
}

// 종료 이벤트에는 다시 시도할 수 있는지가 없다 — 상세로 확인해 버튼을 붙인다. 읽지 못한 쪽만
// 다시 읽던 작업은 취소·실패해도 이전 완료 상태로 돌아가므로 그때는 완료 화면을 그린다.
// 실패한 작업에 남은 페이지도 상태를 확인한 뒤에 찾는다 — 완료 화면 앞에 부분 결과가 스치지 않게.
async function syncEndedJob(ended) {
  const id = ended.job_id;
  const gen = state.openGen;
  const shown = state.displayedStatus;
  let job = null;
  try {
    job = await fetchJob(id);
  } catch (_) { /* 확인하지 못했다 — 다음 목록 폴링이 버튼을 붙인다 */ }
  if (state.currentJobId !== id || state.openGen !== gen || state.displayedStatus !== shown) return;
  if (job && job.status === 'done') {
    if (!state.opening) renderJob(job);
    return;
  }
  if (job && job.status !== shown) return;
  if (job) {
    state.rendered = job;
    renderRetry(job);
  }
  if (shown === 'error') showKeptResult(job || ended);
}

export function onJobError(id, d) {
  if (state.currentJobId !== id) return;
  if (d && d.deleted) {
    // DELETE(다른 탭·API 포함)의 종료 이벤트 — 잡과 산출물이 이미 없다. 취소 화면(부분 결과
    // 탭)을 그리면 사라진 파일을 계속 요청하는 빈 화면이 남는다 — 화면과 구독을 닫는다.
    closeDeletedJob(id, { remote: true });
    return;
  }
  flushStream(true);
  drainGroundToUI(true);
  teardownConnections();
  const canceled = !!(d && d.canceled);
  state.displayedStatus = canceled ? 'canceled' : 'error';
  state.keptResult = null;
  state.cancelRequestedFor = null;
  updateHeaderChip(state.displayedStatus);
  el.progressSection.hidden = true;
  el.errorSection.hidden = false;
  el.liveDetails.open = false;
  el.liveDetails.hidden = !hasLiveContent();
  setStopButton(state.displayedStatus);
  renderError(d && d.message, canceled);
  renderRetry(null);
  const ended = { job_id: id, workflow: state.currentWorkflow, filename: el.jobFilename.textContent || '' };
  if (canceled) {
    // partial markdown stays available → offer the Markdown/미리보기 tabs
    el.resultSection.hidden = false;
    renderPartialResult(ended);
  } else {
    el.resultSection.hidden = true;
  }
  syncEndedJob(ended);
  refreshJobs();
}
