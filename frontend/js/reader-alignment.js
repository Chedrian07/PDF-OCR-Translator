import { captureView, currentView } from './document.js';
import { READER_ALIGNMENT_COOLDOWN_MS, READER_HYDRATE_RADIUS } from './constants.js';
import {
  alignmentBatchPlan, alignmentFailureIsPermanent, normalizeAlignmentPayload, withLangUrl,
} from './core.js';
import { state } from './state.js';
import { POLL_TIMEOUT_MS, requestSignal } from './api.js';
import { readerTotal, rememberReaderPageSize } from './reader-document.js';
import { captureRailAnchor, resyncRailToSource, scheduleReaderMeasure } from './reader-scroll.js';
import {
  renderRailFlowContent, renderRailPage, updateReaderRailStatus, syncReaderInteractiveTabStops,
} from './reader-render.js';

// 현재 창(window)에 필요한 정렬을 배치로 가져온다. 서버 배치가 없거나 실패하면
// 페이지 단건 /alignment로 폴백한다(좌표 없는 잡은 폴백 본문으로 정상 동작).
export function clearReaderAlignmentRetry(id, key, page) {
  const retryKey = `${id}:${key}:${page}`;
  const timer = state.readerAlignmentRetryTimers.get(retryKey);
  if (timer) clearTimeout(timer);
  state.readerAlignmentRetryTimers.delete(retryKey);
  state.readerAlignmentRetryCounts.delete(retryKey);
  state.readerAlignmentBackoff.delete(retryKey);
}

export function clearReaderAlignmentRetryLanguage(id, lang) {
  if (!id) return;
  const key = lang === 'ko' ? 'ko' : 'orig';
  const prefix = `${id}:${key}:`;
  for (const [retryKey, timer] of state.readerAlignmentRetryTimers) {
    if (!retryKey.startsWith(prefix)) continue;
    clearTimeout(timer);
    state.readerAlignmentRetryTimers.delete(retryKey);
  }
  for (const retryKey of state.readerAlignmentRetryCounts.keys()) {
    if (retryKey.startsWith(prefix)) state.readerAlignmentRetryCounts.delete(retryKey);
  }
  for (const retryKey of state.readerAlignmentBackoff) {
    if (retryKey.startsWith(prefix)) state.readerAlignmentBackoff.delete(retryKey);
  }
}

export function scheduleReaderAlignmentRetry(id, lang, pages, focusPage) {
  const key = lang === 'ko' ? 'ko' : 'orig';
  const retryPages = [...new Set((Array.isArray(pages) ? pages : [pages])
    .map((n) => Math.floor(Number(n))).filter((n) => n >= 1))];
  if (!retryPages.length) return;
  const page = retryPages.includes(focusPage) ? focusPage : retryPages[0];
  const retryKey = `${id}:${key}:${page}`;
  if (state.readerAlignmentRetryTimers.has(retryKey)) return;
  const attempt = state.readerAlignmentRetryCounts.get(retryKey) || 0;
  const backoffKeys = retryPages.map((n) => `${id}:${key}:${n}`);
  for (const backoffKey of backoffKeys) state.readerAlignmentBackoff.add(backoffKey);
  if (attempt >= 2) {
    // 자동 재시도는 정확히 두 번으로 끝낸다. 이후에는 30초 동안 어떤 resize/
    // hydrate 이벤트도 우회 요청하지 못하게 하고, 쿨다운 뒤 다음 사용자 동작에서
    // 새 예산으로 다시 시도한다(타이머 자체는 HTTP를 시작하지 않는다).
    const cooldown = setTimeout(() => {
      state.readerAlignmentRetryTimers.delete(retryKey);
      state.readerAlignmentRetryCounts.delete(retryKey);
      for (const backoffKey of backoffKeys) state.readerAlignmentBackoff.delete(backoffKey);
    }, READER_ALIGNMENT_COOLDOWN_MS);
    state.readerAlignmentRetryTimers.set(retryKey, cooldown);
    return;
  }
  state.readerAlignmentRetryCounts.set(retryKey, attempt + 1);
  const timer = setTimeout(() => {
    state.readerAlignmentRetryTimers.delete(retryKey);
    for (const backoffKey of backoffKeys) state.readerAlignmentBackoff.delete(backoffKey);
    if (state.currentJobId !== id || state.currentLang !== lang) {
      state.readerAlignmentRetryCounts.delete(retryKey);
      return;
    }
    if (state.readerAlignments[key].has(page)) {
      clearReaderAlignmentRetry(id, key, page);
      return;
    }
    loadReaderAlignmentWindow(id, lang, page);
  }, 800 * (2 ** attempt));
  state.readerAlignmentRetryTimers.set(retryKey, timer);
}

export async function loadReaderAlignmentWindow(id, lang, page) {
  const ctx = captureView();
  const key = lang === 'ko' ? 'ko' : 'orig';
  const cache = state.readerAlignments[key];
  const pending = state.readerAlignmentPending;
  const covered = new Set(cache.keys());
  const total = readerTotal();
  for (let n = 1; n <= total; n += 1) {
    const requestKey = `${id}:${key}:${n}`;
    if (pending.has(requestKey) || state.readerAlignmentBackoff.has(requestKey)) covered.add(n);
  }
  const plan = alignmentBatchPlan(total, page, READER_HYDRATE_RADIUS, covered);
  for (const batch of plan) {
    const requested = Array.from(
      { length: batch.limit }, (_, index) => batch.start + index,
    );
    const requestKeys = requested.map((n) => `${id}:${key}:${n}`);
    if (requestKeys.some((requestKey) => pending.has(requestKey))) continue;
    for (const requestKey of requestKeys) pending.add(requestKey);
    // 실제 cache/DOM이 바뀐 페이지만 다시 그린다. transient 5xx에서 requested
    // 전체를 재렌더하면 ResizeObserver→hydrate가 즉시 같은 요청을 반복한다.
    const changed = new Set();
    const transient = [];
    try {
      let handled = false;
      try {
        const url = withLangUrl(
          `/api/jobs/${id}/viewer/pages?start=${batch.start}&limit=${batch.limit}&include=alignment`,
          lang,
        );
        const res = await fetch(url, {
          headers: { Accept: 'application/json' }, signal: requestSignal(POLL_TIMEOUT_MS, ctx.signal),
        });
        if (res.ok) {
          const body = await res.json();
          if (!currentView(ctx)) return;
          if (!Array.isArray(body?.items)) throw new Error('좌표 응답 형식 오류');
          const received = new Set();
          for (const item of body.items) {
            const itemPage = Math.floor(Number(item && item.page));
            if (!requested.includes(itemPage)) continue;
            received.add(itemPage);
            changed.add(itemPage);
            rememberReaderPageSize(itemPage, item.width, item.height);
            cache.set(itemPage, item.alignment ? normalizeAlignmentPayload(item.alignment) : null);
            clearReaderAlignmentRetry(id, key, itemPage);
          }
          // 성공 배치에서 빠진 번호는 좌표 없는 페이지로 확정한다. 그렇지 않으면
          // 같은 구멍을 스크롤할 때마다 배치 GET을 영원히 반복한다.
          for (const n of requested) {
            if (!received.has(n)) {
              cache.set(n, null);
              changed.add(n);
            }
            clearReaderAlignmentRetry(id, key, n);
          }
          handled = true;
        }
      } catch (_) { /* 아래 단건 폴백 */ }
      if (!currentView(ctx)) return;
      if (!handled) {
        for (const n of requested) {
          if (cache.has(n)) continue;
          let resolved = false;
          try {
            const res = await fetch(withLangUrl(`/api/jobs/${id}/alignment?page=${n}`, lang), {
              headers: { Accept: 'application/json' }, signal: requestSignal(POLL_TIMEOUT_MS, ctx.signal),
            });
            if (res.ok) {
              const alignment = await res.json();
              if (!currentView(ctx)) return;
              if (Number(alignment?.page) !== n) throw new Error('페이지 번호 불일치');
              cache.set(n, normalizeAlignmentPayload(alignment));
              resolved = true;
            } else if (currentView(ctx) && alignmentFailureIsPermanent(res.status)) {
              // 404 부재 / 409 레이아웃 불일치 등 확정 실패만 세션 캐시 — 흐름형 본문으로 폴백
              cache.set(n, null);
              resolved = true;
            }
          } catch (_) { /* 일시 네트워크 오류 — pending 해제 뒤 다음 창에서 재시도 */ }
          if (!currentView(ctx)) return;
          if (resolved) {
            changed.add(n);
            clearReaderAlignmentRetry(id, key, n);
          } else {
            transient.push(n);
          }
        }
      }
    } finally {
      // 잡/언어가 바뀌어 위에서 조기 return해도 같은 페이지가 영구 pending으로
      // 남지 않는다. reset으로 Set이 교체돼도 이 요청이 등록한 원래 Set만 정리.
      for (const requestKey of requestKeys) pending.delete(requestKey);
    }
    if (!currentView(ctx)) return;
    // 한 배치 실패에는 timer도 하나만 둔다. 그 페이지의 hydration window가 같은
    // 이웃 범위를 다시 덮으므로 페이지별 timer는 빠른 5xx에서 burst만 만든다.
    if (transient.length) {
      // 좌표 정렬 API만 일시 실패한 경우에도 /html 본문은 즉시 읽을 수 있게 한다.
      // cache에는 넣지 않아 아래 bounded retry가 성공하면 정렬 카드로 교체된다.
      const pages = state.readerPages[key] || [];
      const anchor = captureRailAnchor(); // 렌더 전 위치 (개별 모드 스크롤 고정)
      let fallbackChanged = false;
      for (const n of transient) {
        const section = state.readerRailEls.get(n);
        const body = section && section.lastElementChild;
        if (section && body) {
          fallbackChanged = renderRailFlowContent(n, section, body, pages, true) || fallbackChanged;
        }
      }
      if (fallbackChanged) {
        syncReaderInteractiveTabStops();
        updateReaderRailStatus();
        resyncRailToSource(anchor);
      }
      scheduleReaderAlignmentRetry(id, lang, transient, page);
    }
    if (changed.size) {
      const anchor = captureRailAnchor(); // 렌더 전 위치 (개별 모드 스크롤 고정)
      for (const n of changed) renderRailPage(n);
      scheduleReaderMeasure();
      // 방금 채운 내용만큼 레일 높이가 커졌다 — 보고 있던 문단에 다시 맞춘다.
      resyncRailToSource(anchor);
    }
  }
}
