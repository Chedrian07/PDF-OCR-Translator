import { BUSY_RETRY_MAX, busyRetryDelay, splitReread } from './core.js';
import { safeParse } from './ui.js';

// 바쁨 재시도의 대기 함수 — 테스트가 실제 시간을 기다리지 않도록 바꿔 끼울 수 있다.
export const busyRetryClock = {
  sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
};

// 파생 산출물 요청 한 번이 첫 응답을 기다리는 시간. 서버는 예열 빌드를 기다리느라 한 요청에
// 수십 초에서 몇 분까지 쓸 수 있으므로 넉넉히 잡되, 멈춘 요청 하나가 같은 탭의 로드(중복
// 방지로 하나만 돈다)를 영영 붙잡지 않게 끊는다 — 초과는 네트워크 오류(status 0)와 같다.
export const ARTIFACT_TIMEOUT_MS = 240000;
// 본문이 오기 시작한 뒤에는 전체 시간이 아니라 조각 사이의 공백만 잰다 — 느린 VPN에서 큰
// 파일을 꾸준히 받는 중에는 끊지 않는다.
export const BODY_IDLE_TIMEOUT_MS = 60000;

// 받은 조각을 이만큼씩 Blob으로 묶는다 — 큰 ZIP을 자바스크립트 메모리에 통째로 쌓지 않는다.
const BLOB_PART_BYTES = 8 * 1024 * 1024;

// '멈춤' 시간 제한이 붙은 fetch. timeoutMs 안에 응답 헤더가 오지 않거나, 본문을 읽는 동안
// idleMs 동안 한 조각도 오지 않으면 TimeoutError로 끝낸다(브라우저가 사유 대신 영어
// AbortError를 던져도 같다). signal이 끊기면 그 사유로 끝낸다.
export async function fetchIdle(url, init, { timeoutMs, idleMs = timeoutMs, signal } = {}) {
  const controller = new AbortController();
  const timeout = new DOMException('Timed out', 'TimeoutError');
  let timer = 0;
  let timedOut = false;
  const arm = (ms) => {
    clearTimeout(timer);
    timer = setTimeout(() => { timedOut = true; controller.abort(timeout); }, ms);
  };
  const onAbort = () => controller.abort(signal.reason);
  if (signal && signal.aborted) onAbort();
  else if (signal) signal.addEventListener('abort', onAbort, { once: true });
  const watched = async (ms, run) => {
    arm(ms);
    try {
      return await run();
    } catch (error) {
      if (signal) signal.removeEventListener('abort', onAbort);
      throw timedOut ? timeout : error;
    } finally {
      clearTimeout(timer);
    }
  };
  const res = await watched(timeoutMs, () => fetch(url, { ...init, signal: controller.signal }));
  const streams = !!(res.body && res.body.getReader);
  const eachChunk = (onChunk) => watched(idleMs, async () => {
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      arm(idleMs);
      onChunk(value);
    }
    if (signal) signal.removeEventListener('abort', onAbort);
  });
  const text = async () => {
    if (!streams) return watched(idleMs, () => res.text());
    const decoder = new TextDecoder();
    let out = '';
    await eachChunk((chunk) => { out += decoder.decode(chunk, { stream: true }); });
    return out + decoder.decode();
  };
  return {
    ok: res.ok,
    status: res.status,
    headers: res.headers,
    text,
    json: async () => (streams ? JSON.parse(await text()) : watched(idleMs, () => res.json())),
    async blob(onProgress, fallbackType = '') {
      if (!streams) return watched(idleMs, () => res.blob());
      const type = res.headers.get('Content-Type') || fallbackType;
      const parts = [];
      let chunks = [];
      let pending = 0;
      let received = 0;
      await eachChunk((chunk) => {
        chunks.push(chunk);
        pending += chunk.length;
        received += chunk.length;
        if (pending >= BLOB_PART_BYTES) {
          parts.push(new Blob(chunks));
          chunks = [];
          pending = 0;
        }
        if (onProgress) onProgress(received);
      });
      return new Blob([...parts, ...chunks], { type });
    },
  };
}

// 파생 산출물(/layout·/html·/markdown 등) 텍스트 GET. 503(빌드·예열 중)이면
// Retry-After를 지켜 BUSY_RETRY_MAX회까지 다시 묻고, 기다릴 때마다
// onWait(초, 시도 번호, 상한)으로 진행을 알린다. isCurrent()가 거짓이 되면(잡·언어
// 전환) 즉시 포기한다. 반환 {status, text}: status 0 = 네트워크 오류, text는 2xx일
// 때만 문자열이다. 실패의 의미 판정은 호출부가 langFetchVerdict로 한다.
export async function fetchTextWithBusyRetry(url, options = {}) {
  const {
    accept = '*/*', onWait, isCurrent, maxAttempts = BUSY_RETRY_MAX,
    timeoutMs = ARTIFACT_TIMEOUT_MS,
  } = options;
  for (let attempt = 0; ; attempt += 1) {
    let res;
    try {
      res = await fetchIdle(url, { headers: { Accept: accept } }, {
        timeoutMs, idleMs: Math.min(timeoutMs, BODY_IDLE_TIMEOUT_MS), signal: options.signal,
      });
    } catch (_) {
      return { status: 0, text: null };
    }
    if (res.ok) {
      try {
        return { status: res.status, text: await res.text() };
      } catch (_) {
        return { status: 0, text: null }; // 본문 전송 중 끊김 — 네트워크 오류와 같다
      }
    }
    const wait = busyRetryDelay(res.status, res.headers.get('Retry-After'), attempt, maxAttempts);
    if (!wait || (isCurrent && !isCurrent())) return { status: res.status, text: null };
    if (onWait) onWait(wait, attempt + 1, maxAttempts);
    await busyRetryClock.sleep(wait * 1000);
    if (isCurrent && !isCurrent()) return { status: res.status, text: null };
  }
}

// 주기 폴링(목록·상세·health·번역 상태)은 한 번에 한 요청만 보낸다 — 그래서 응답이 영영
// 오지 않는 요청 하나가 폴링 전체를 멈추지 않도록 options.timeoutMs로 끊는다(초과 시
// AbortError로 실패 → 호출부의 일시 실패 처리).
export const POLL_TIMEOUT_MS = 20000;

// Keep a deadline on the response body too. AbortSignal.timeout is unavailable
// on some older browsers, so use a controller there and for manual cancellation.
export function requestSignal(timeoutMs, parent) {
  if (!timeoutMs) return parent;
  if (typeof AbortSignal !== 'undefined' && AbortSignal.timeout) {
    const timeout = AbortSignal.timeout(timeoutMs);
    if (!parent) return timeout;
    if (AbortSignal.any) return AbortSignal.any([parent, timeout]);
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(new DOMException('Timed out', 'TimeoutError')), timeoutMs);
  const stop = () => { clearTimeout(timer); controller.abort(); };
  if (parent && parent.aborted) stop();
  else if (parent) parent.addEventListener('abort', stop, { once: true });
  return controller.signal;
}

export function checkedJob(data, id) {
  const job = splitReread(data);
  if (!job || job.job_id !== id || !['queued', 'running', 'done', 'error', 'canceled'].includes(job.status)
      || (job.progress != null && (typeof job.progress !== 'object' || Array.isArray(job.progress)))
      || (job.filename != null && typeof job.filename !== 'string')) {
    throw new Error('문서 정보가 올바르지 않습니다.');
  }
  if (job.status === 'done') {
    const result = job.result;
    const base = `/api/jobs/${id}/`;
    if (!result || result.markdown_url !== base + 'markdown' || result.archive_url !== base + 'archive'
        || (result.original_archive_url && result.original_archive_url !== base + 'archive?scope=original')
        || (result.viewer_manifest_url && result.viewer_manifest_url !== base + 'viewer-manifest')
        || ['layouts', 'pages', 'images'].some((key) => result[key] != null
          && (!Array.isArray(result[key]) || result[key].some((url) =>
            typeof url !== 'string' || !url.startsWith(base + 'files/'))))) {
      throw new Error('문서와 결과물 정보가 일치하지 않습니다.');
    }
  }
  return job;
}

export async function fetchJob(id, signal) {
  const data = await apiGet(`/api/jobs/${id}`, { timeoutMs: POLL_TIMEOUT_MS, signal });
  return checkedJob(data, id);
}

export async function apiGet(path, options = {}) {
  const timeoutMs = Number(options.timeoutMs) || 0;
  const signal = requestSignal(timeoutMs, options.signal);
  const res = await fetch(path, { headers: { Accept: 'application/json' }, signal });
  const text = await res.text();
  const data = text ? safeParse(text) : null;
  if (!res.ok) {
    const msg = (data && typeof data.detail === 'string') ? data.detail : `요청 실패 (${res.status})`;
    const err = new Error(msg);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  if (data === null || data === undefined) throw new Error('서버 응답을 읽을 수 없습니다.');
  return data;
}

// 실패 응답의 {"detail": "문장"} — 저장 공간 부족처럼 사용자가 풀 수 있는 이유가 담긴다.
export async function errorDetail(res) {
  let data = null;
  try { data = safeParse(await res.text()); } catch (_) { /* 본문을 읽지 못함 */ }
  return data && typeof data.detail === 'string' ? data.detail.trim() : '';
}

export async function apiDelete(path) {
  const res = await fetch(path, { method: 'DELETE', signal: requestSignal(POLL_TIMEOUT_MS) });
  if (!res.ok) {
    const err = new Error(`삭제 실패 (${res.status})`);
    err.status = res.status;
    err.detail = await errorDetail(res);
    throw err;
  }
  return true;
}

// 라이브 프리뷰 렌더 요청 상한 — 서버는 본문 상한(96KiB)을 보통 0.1초에 렌더한다. 이보다
// 훨씬 큰 여유를 두되 무한 대기는 막는다: 응답 없이 매달리면 previewInFlight가
// 영원히 참으로 남아 오른쪽 패널이 잡이 끝날 때까지 멈춰 버린다.
const PREVIEW_TIMEOUT_MS = 20000;

// POST 한 번 — 성공 시 {html}, HTTP 실패 시 {status, retryAfter}(Retry-After 헤더 원문,
// 없으면 null — 429 백오프용), 네트워크 오류·시간 초과 시 {status: 0}.
export async function postPreviewRender(id, body) {
  try {
    const res = await fetch(`/api/jobs/${id}/render-preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'text/plain; charset=utf-8' },
      body,
      signal: (typeof AbortSignal !== 'undefined' && AbortSignal.timeout)
        ? AbortSignal.timeout(PREVIEW_TIMEOUT_MS)
        : undefined,
    });
    if (res.ok) return { html: await res.text() };
    return { status: res.status, retryAfter: res.headers.get('Retry-After') };
  } catch (_) {
    return { status: 0 }; // network error → retried on the next schedule
  }
}

// 업로드도 전체 시간이 아니라 멈춤을 잰다 — 100MB 파일을 느린 회선으로 꾸준히 보내는 중에는
// 끊지 않는다. 다 보낸 뒤에는 서버가 파일을 저장·검사하는 동안 진행 이벤트가 없으므로 따로 기다린다.
export const UPLOAD_IDLE_TIMEOUT_MS = 120000;
export const UPLOAD_RESPONSE_TIMEOUT_MS = 300000;

// XHR 업로드 — fetch에는 업로드 진행 이벤트가 없어 진행률 표시용으로만 XHR을
// 쓴다. 응답은 fetch 경로와 같은 의미의 {status, text, retryAfter}로 통일하고, 전송 실패
// (네트워크 오류)만 reject한다. HTTP 오류 상태는 resolve — 호출부가 분기한다.
export function uploadWithProgress(url, form, onProgress, signal) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);
    let timer = 0;
    let timedOut = false;
    const arm = (ms) => {
      clearTimeout(timer);
      timer = setTimeout(() => { timedOut = true; xhr.abort(); }, ms);
    };
    xhr.addEventListener('loadend', () => clearTimeout(timer));
    const abort = () => xhr.abort();
    if (signal && signal.aborted) { reject(new DOMException('Canceled', 'AbortError')); return; }
    if (signal) {
      signal.addEventListener('abort', abort, { once: true });
      xhr.addEventListener('loadend', () => signal.removeEventListener('abort', abort));
    }
    if (xhr.upload) {
      let sent = false;
      xhr.upload.addEventListener('load', () => { sent = true; arm(UPLOAD_RESPONSE_TIMEOUT_MS); });
      xhr.upload.addEventListener('progress', (e) => {
        if (!sent) arm(UPLOAD_IDLE_TIMEOUT_MS);
        onProgress(e.lengthComputable && e.total > 0 ? e.loaded / e.total : null);
      });
    }
    xhr.addEventListener('load', () => resolve({
      status: xhr.status,
      text: xhr.responseText || '',
      retryAfter: xhr.getResponseHeader ? xhr.getResponseHeader('Retry-After') : null,
    }));
    xhr.addEventListener('error', () => reject(new Error('network error')));
    xhr.addEventListener('abort', () => reject(timedOut
      ? new DOMException('Timed out', 'TimeoutError') : new Error('aborted')));
    arm(xhr.upload ? UPLOAD_IDLE_TIMEOUT_MS : UPLOAD_RESPONSE_TIMEOUT_MS);
    xhr.send(form);
  });
}
