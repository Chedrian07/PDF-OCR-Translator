import { safeParse } from './ui.js';

/* 질문·답변 기록 — 서버는 답변을 저장하지 않는다. 작업별로 이 탭의 세션(sessionStorage) 동안만
 * 남긴다. 렌더된 조각(answer_html)은 메모리에만 두고, 저장소에서 읽은 값은 글자로만 그린다. */

export const QA_LOG_KEY = 'uocr-qa-log';
export const QA_LOG_MAX_JOBS = 20;
export const QA_LOG_MAX_ITEMS = 30;

const TEXT_FIELDS = ['question', 'answer', 'provider', 'model', 'reasoning_effort', 'reasoning_summary'];
let logs = null; // 작업 id → 문답 목록. 마지막에 쓴 작업이 맨 뒤에 온다.

function cleanItem(raw) {
  const item = { page: Math.floor(Number(raw?.page)) || 1 };
  for (const key of TEXT_FIELDS) item[key] = typeof raw?.[key] === 'string' ? raw[key] : '';
  return item;
}

function allLogs() {
  if (logs) return logs;
  logs = new Map();
  let data = null;
  try { data = safeParse(sessionStorage.getItem(QA_LOG_KEY) || ''); } catch (_) { /* 저장소 차단 */ }
  for (const row of Array.isArray(data?.jobs) ? data.jobs : []) {
    if (!Array.isArray(row) || typeof row[0] !== 'string' || !Array.isArray(row[1])) continue;
    const items = row[1].map(cleanItem).filter((item) => item.question && item.answer);
    if (items.length) logs.set(row[0], items);
  }
  return logs;
}

function save() {
  const jobs = [...allLogs()].map(([id, items]) => [id, items.map(cleanItem)]);
  for (;;) {
    try {
      sessionStorage.setItem(QA_LOG_KEY, JSON.stringify({ v: 1, jobs }));
      return;
    } catch (_) {
      if (jobs.length <= 1) return; // 저장이 막혔다 — 새로고침 전까지는 화면에서 기억한다
      jobs.shift();
    }
  }
}

export function loadQaLog(jobId) {
  return allLogs().get(jobId) || [];
}

export function recordQaAnswer(jobId, item) {
  const items = [...loadQaLog(jobId), item].slice(-QA_LOG_MAX_ITEMS);
  allLogs().delete(jobId);
  allLogs().set(jobId, items);
  for (const id of [...allLogs().keys()].slice(0, -QA_LOG_MAX_JOBS)) allLogs().delete(id);
  save();
}

export function forgetQa(jobId) {
  if (allLogs().delete(jobId)) save();
}

export function resetQaLogCache() { logs = null; }
