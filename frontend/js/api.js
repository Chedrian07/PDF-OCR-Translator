import { BUSY_RETRY_MAX, busyRetryDelay } from './core.js';
import { safeParse } from './ui.js';

// 바쁨 재시도의 대기 함수 — 테스트가 실제 시간을 기다리지 않도록 바꿔 끼울 수 있다.
export const busyRetryClock = {
  sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
};

// 파생 산출물 요청 한 번의 시간 제한. 서버는 예열 빌드를 기다리느라 한 요청에 수십 초에서
// 몇 분까지 쓸 수 있으므로 넉넉히 잡되, 멈춘 요청 하나가 같은 탭의 로드(중복 방지로
// 하나만 돈다)를 영영 붙잡지 않게 끊는다 — 초과는 네트워크 오류(status 0)와 같다.
export const ARTIFACT_TIMEOUT_MS = 240000;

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
      const signal = requestSignal(timeoutMs, options.signal);
      res = await fetch(url, { headers: { Accept: accept }, signal });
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

export function checkedJob(job, id) {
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

// 라이브 프리뷰 렌더 요청 상한 — 서버는 본문 상한(256KiB)을 ~0.3초에 렌더한다. 이보다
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

// XHR 업로드 — fetch에는 업로드 진행 이벤트가 없어 진행률 표시용으로만 XHR을
// 쓴다. 응답은 fetch 경로와 같은 의미의 {status, text}로 통일하고, 전송 실패
// (네트워크 오류)만 reject한다. HTTP 오류 상태는 resolve — 호출부가 분기한다.
export function uploadWithProgress(url, form, onProgress, signal) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);
    xhr.timeout = 300000;
    const abort = () => xhr.abort();
    if (signal && signal.aborted) { reject(new DOMException('Canceled', 'AbortError')); return; }
    if (signal) {
      signal.addEventListener('abort', abort, { once: true });
      xhr.addEventListener('loadend', () => signal.removeEventListener('abort', abort));
    }
    xhr.addEventListener('timeout', () => reject(new DOMException('Timed out', 'TimeoutError')));
    if (xhr.upload) {
      xhr.upload.addEventListener('progress', (e) => {
        onProgress(e.lengthComputable && e.total > 0 ? e.loaded / e.total : null);
      });
    }
    xhr.addEventListener('load', () => resolve({ status: xhr.status, text: xhr.responseText || '' }));
    xhr.addEventListener('error', () => reject(new Error('network error')));
    xhr.addEventListener('abort', () => reject(new Error('aborted')));
    xhr.send(form);
  });
}
