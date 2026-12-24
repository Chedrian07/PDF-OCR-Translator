// 실패·취소한 작업을 이어서, 끝난 작업은 읽지 못한 쪽만 다시 — 실제 js/jobs.js·js/sse.js를
// 가짜 DOM으로 돌린다.
//
//   node --test frontend/tests/job-retry-runtime.test.mjs
//
// 지키는 계약:
//  · 버튼은 서버가 retryable이라고 할 때만 보인다(필드가 없는 서버 = 다시 올리기 안내).
//  · 202면 방금 접수한 작업처럼 처음부터 보인다 — 진행 화면·새 구독·목록 줄. 이전 화면은 남지 않는다.
//  · 거절(409·429·503·507)은 서버의 문장을 보이고 화면을 그대로 둔다. 두 번 눌러도 한 번만 보낸다.
//  · 종료 이벤트에는 retryable이 없다 — 상세를 받아 버튼을 붙인다.
//  · 읽지 못한 쪽만 다시 읽는 동안(rereading)에는 보던 결과·질문이 그대로 있고 진행 줄만 더해진다.
//    새로 읽은 쪽이 생기면 본문만 다시 받는다. 다른 탭에서 다시 읽은 결과도 따라간다.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  failedPages, failedPagesText, jobRetryLabel, normalizeJobPage, rereadProgress, splitReread, statusLabel,
} from '../js/core.js';
import { openJob, refreshJobs, renderJob, requestCancel, retryJob } from '../js/jobs.js';
import { onJobDone, onJobError, teardownConnections } from '../js/sse.js';
import { EL_IDS, el, state } from '../js/state.js';
import { installFakeDom, installFakeStorage, mount } from './helpers/fake-dom.mjs';

const flush = async () => { for (let i = 0; i < 4; i += 1) await new Promise(setImmediate); };
const reply = (status, body, headers = {}) => new Response(JSON.stringify(body), { status, headers });

function result(id) {
  const base = `/api/jobs/${id}/`;
  return { markdown_url: `${base}markdown`, archive_url: `${base}archive`, has_layout: true, pages: [], layouts: [] };
}

const job = (status, extra = {}) => ({
  job_id: 'job-a', filename: 'paper.pdf', status, workflow: 'reader', created_at: '2026-01-02T03:04:05Z',
  progress: { phase: 'ocr', current_page: 5, total_pages: 10 }, error: status === 'error' ? '엔진 오류' : null,
  result: status === 'done' ? result('job-a') : null, ...extra,
});

function setup(t, current, handlers = {}) {
  const doc = installFakeDom(t);
  installFakeStorage(t);
  const savedState = { ...state };
  const savedEls = { ...el };
  const buttons = new Set(['jobRetry', 'jobRetryPages', 'jobStop', 'jobRereadStop']);
  for (const key of Object.keys(EL_IDS)) el[key] = mount(doc, buttons.has(key) ? 'button' : 'div', EL_IDS[key]);
  Object.assign(el, { tabs: [], panels: [], modeRadios: [], workflowRadios: [], qaSuggestions: [] });
  Object.assign(state, {
    currentJobId: 'job-a', opening: null, displayedStatus: null, jobs: [current], jobListLimit: 50,
    jobsHasMore: false, jobsTotal: 1, es: null, fallbackActive: false, fallbackTimer: 0, toastTimer: 0,
    retryPending: false, viewerOpen: false, rawText: '', reread: null, rendered: null, cancelRequestedFor: null,
  });
  const streams = [];
  const savedES = globalThis.EventSource;
  globalThis.EventSource = class {
    constructor(url) { this.url = url; streams.push(this); }
    addEventListener() {}
    close() { this.closed = true; }
  };
  const posts = [];
  const gets = [];
  t.mock.method(globalThis, 'fetch', async (url, init = {}) => {
    const path = String(url);
    if (init.method === 'POST') {
      posts.push(path);
      return path.endsWith('/cancel') ? handlers.cancel() : handlers.retry();
    }
    gets.push(path);
    if (handlers.get && handlers.get(path)) return handlers.get(path);
    if (/^\/api\/jobs(\?|$)/.test(path)) return reply(200, { jobs: handlers.list ? handlers.list() : state.jobs, has_more: false, total: 1 });
    if (path === '/api/jobs/job-a') return handlers.detail ? handlers.detail() : reply(200, current);
    return reply(404, { detail: '없음' });
  });
  t.mock.timers.enable({ apis: ['setInterval', 'setTimeout'] });
  t.after(() => {
    teardownConnections();
    t.mock.timers.reset();
    globalThis.EventSource = savedES;
    Object.assign(state, savedState);
    Object.assign(el, savedEls);
  });
  return { doc, posts, gets, streams };
}

test('failed_pages는 1 이상의 정수만 순서대로 센다', () => {
  assert.deepEqual(failedPages({ failed_pages: [7, 3, 3, 0, -1, 2.5, '4', null] }), [3, 7]);
  assert.deepEqual(failedPages({}), []);
  assert.equal(jobRetryLabel(job('error', { retryable: true })), '이어서 다시 시도');
  assert.equal(jobRetryLabel(job('canceled', { retryable: true })), '이어서 다시 시도');
  assert.equal(jobRetryLabel(job('done', { retryable: true, failed_pages: [3, 7] })), '실패한 2쪽 다시 읽기');
  for (const none of [
    job('error'), job('error', { retryable: 'yes' }), job('done', { retryable: true }),
    job('done', { failed_pages: [3] }), job('running', { retryable: true, failed_pages: [3] }), null,
  ]) assert.equal(jobRetryLabel(none), '');
  assert.equal(failedPagesText([3, 7]), '읽지 못한 쪽 번호: 3, 7');
  assert.equal(failedPagesText(Array.from({ length: 14 }, (_, i) => i + 1)),
    '읽지 못한 쪽 번호: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 외 4개');
});

test('버튼은 retryable일 때만 보이고, 그때는 다시 올리라고 하지 않는다', async (t) => {
  setup(t, job('error'));
  renderJob(job('error', { retryable: true }));
  assert.equal(el.jobRetry.hidden, false);
  assert.equal(el.jobRetry.textContent, '이어서 다시 시도');
  assert.doesNotMatch(el.errorHint.textContent, /업로드/);
  renderJob(job('error'));
  assert.equal(el.jobRetry.hidden, true);
  assert.match(el.errorHint.textContent, /다시 업로드/);
  renderJob(job('canceled', { retryable: true }));
  assert.equal(el.jobRetry.hidden, false);
  assert.match(el.errorHint.textContent, /부분 결과/);
  renderJob(job('done', { retryable: true, failed_pages: [3, 7] }));
  assert.equal(el.jobFailedPages.hidden, false);
  assert.match(el.jobFailedPagesText.textContent, /3, 7$/);
  assert.equal(el.jobRetryPages.textContent, '실패한 2쪽 다시 읽기');
  renderJob(job('done', { failed_pages: [3, 7] }));
  assert.equal(el.jobFailedPages.hidden, true);
  await flush();
});

for (const [name, before, button] of [
  ['실패한 작업', job('error', { retryable: true }), 'jobRetry'],
  ['끝난 작업의 실패한 쪽', job('done', { retryable: true, failed_pages: [3] }), 'jobRetryPages'],
]) {
  test(`${name}: 202 뒤에는 방금 접수한 작업처럼 보이고 한 번만 보낸다`, async (t) => {
    const queued = job('queued', { queue_position: 2, progress: {}, retryable: false });
    let answer;
    const { doc, posts, streams } = setup(t, before, {
      retry: () => new Promise((resolve) => { answer = () => resolve(reply(202, queued)); }),
      detail: () => reply(200, queued),
      list: () => [queued],
    });
    renderJob(before);
    state.rawText = '이전 출력';
    state.previewLoaded = true;
    const gen = state.openGen;
    el[button].focus();
    const pending = retryJob();
    retryJob();
    await flush();
    assert.deepEqual(posts, ['/api/jobs/job-a/retry']);
    assert.equal(el[button].getAttribute('aria-busy'), 'true');
    answer();
    await pending;
    assert.equal(state.displayedStatus, 'queued');
    assert.equal(el.progressSection.hidden, false);
    assert.equal(el.resultSection.hidden, true);
    assert.equal(el.errorSection.hidden, true);
    assert.match(el.jobChip.textContent, /대기중 · 2번째/);
    assert.equal(state.rawText, '');
    assert.equal(state.previewLoaded, false);
    assert.notEqual(state.openGen, gen, '이전 화면이 보낸 요청의 늦은 응답은 버린다');
    assert.equal(streams.length, 1);
    assert.equal(streams[0].url, '/api/jobs/job-a/events');
    assert.equal(state.jobs[0].status, 'queued');
    assert.equal(el[button].hasAttribute('aria-busy'), false);
    assert.ok(doc.activeElement === el.jobStop, '사라진 버튼의 포커스를 이어받는다');
    await flush();
  });
}

for (const [status, detail, headers, expected] of [
  [409, '번역이 진행 중이라 다시 시도할 수 없습니다', {}, /번역이 진행 중이라 다시 시도할 수 없습니다/],
  [429, '업로드 요청이 너무 많습니다', { 'Retry-After': '20' }, /업로드 요청이 너무 많습니다 — 20초 후/],
  [503, '대기 중인 작업이 많습니다', { 'Retry-After': '15' }, /대기 중인 작업이 많습니다 — 15초 후/],
  [507, '저장 공간이 부족합니다. 오래된 작업을 삭제하세요.', {}, /저장 공간이 부족합니다\. 오래된 작업을 삭제하세요\./],
]) {
  test(`거절(${status})은 서버의 문장을 보이고 이전 결과를 그대로 둔다`, async (t) => {
    const before = job('done', { retryable: true, failed_pages: [3] });
    const { streams } = setup(t, before, { retry: () => reply(status, { detail }, headers) });
    renderJob(before);
    await retryJob();
    await flush();
    assert.match(el.toast.textContent, expected);
    assert.equal(state.displayedStatus, 'done');
    assert.equal(el.resultSection.hidden, false);
    assert.equal(el.jobRetryPages.hidden, false);
    assert.equal(el.jobRetryPages.hasAttribute('aria-busy'), false);
    assert.equal(streams.length, 0);
  });
}

test('응답을 못 받았어도 서버가 접수했으면 진행 화면으로 넘어간다', async (t) => {
  const before = job('error', { retryable: true });
  const { streams } = setup(t, before, {
    retry: () => { throw new TypeError('Failed to fetch'); },
    detail: () => reply(200, job('running')),
  });
  renderJob(before);
  await retryJob();
  await flush();
  assert.equal(state.displayedStatus, 'running');
  assert.equal(streams.length, 1);
});

test('종료 이벤트 뒤 상세를 받아 이어서 다시 시도를 권한다', async (t) => {
  setup(t, job('running'), { detail: () => reply(200, job('error', { retryable: true })) });
  renderJob(job('running'));
  onJobError('job-a', { message: '엔진 오류' });
  assert.equal(el.jobRetry.hidden, true, '아직 모른다');
  assert.equal(el.errorMessage.textContent, '엔진 오류');
  await flush();
  assert.equal(el.jobRetry.hidden, false);
  assert.doesNotMatch(el.errorHint.textContent, /업로드/);
});

test('실패한 쪽만 다시 읽다가 취소·실패해 이전 결과로 돌아가면 완료 화면을 그린다', async (t) => {
  setup(t, job('running'), { detail: () => reply(200, job('done', { retryable: true, failed_pages: [7] })) });
  renderJob(job('running'));
  onJobError('job-a', { canceled: true });
  await flush();
  assert.equal(state.displayedStatus, 'done');
  assert.equal(el.errorSection.hidden, true);
  assert.equal(el.jobRetryPages.textContent, '실패한 1쪽 다시 읽기');
});

test('다른 탭에서 다시 시도한 작업도 목록 폴링으로 진행 화면이 된다', async (t) => {
  const { streams } = setup(t, job('error', { retryable: true }), {
    list: () => [job('running')], detail: () => reply(200, job('running')),
  });
  renderJob(job('error', { retryable: true }));
  await refreshJobs();
  await flush();
  assert.equal(state.displayedStatus, 'running');
  assert.equal(streams.length, 1);
});

test('완료 직전에 떠난 목록 응답이 늦게 와도 끝난 화면을 진행 중으로 되돌리지 않는다', async (t) => {
  const { streams } = setup(t, job('done'), { list: () => [job('running')], detail: () => reply(200, job('done')) });
  renderJob(job('done'));
  await refreshJobs();
  await flush();
  assert.equal(state.displayedStatus, 'done');
  assert.equal(streams.length, 0);
});

test('번역이 끝나 다시 시도할 수 있게 되면 목록 폴링이 버튼을 붙인다', async (t) => {
  const pages = { failed_pages: [3] };
  setup(t, job('done', { retryable: false, ...pages }), { list: () => [job('done', { retryable: true, ...pages })] });
  renderJob(job('done', { retryable: false, ...pages }));
  assert.equal(el.jobFailedPages.hidden, true);
  await refreshJobs();
  assert.equal(el.jobFailedPages.hidden, false);
});

test('쪽 번호가 없는 목록 줄은 상세가 알려 준 실패한 쪽을 지우지 않는다', async (t) => {
  let row = job('done', { retryable: true });
  setup(t, row, { list: () => [row] });
  renderJob(job('done', { retryable: true, failed_pages: [3, 7] }));
  await refreshJobs();
  assert.equal(el.jobFailedPages.hidden, false);
  assert.equal(el.jobRetryPages.textContent, '실패한 2쪽 다시 읽기');
  row = job('done', { retryable: false });
  await refreshJobs();
  assert.equal(el.jobFailedPages.hidden, true, '번역이 시작돼 지금은 다시 읽을 수 없다');
  row = job('done', { retryable: true });
  await refreshJobs();
  assert.equal(el.jobFailedPages.hidden, false);
  row = job('done', { retryable: true, failed_pages: [] });
  await refreshJobs();
  assert.equal(el.jobFailedPages.hidden, true, '모두 읽었다고 알려 오면 내린다');
  await flush();
});

test('실패한 작업의 버튼은 쪽 번호 없이도 목록을 따라간다', async (t) => {
  let row = job('error', { retryable: true });
  setup(t, row, { list: () => [row] });
  renderJob(job('error', { retryable: false }));
  await refreshJobs();
  assert.equal(el.jobRetry.hidden, false);
  row = job('error', { retryable: false });
  await refreshJobs();
  assert.equal(el.jobRetry.hidden, true);
});

/* ── 읽지 못한 쪽만 다시 읽는 동안 이전 결과를 쓴다 ── */

const rereading = (status, extra = {}) => job(status, {
  rereading: true, result: result('job-a'), failed_pages: [3, 7], retryable: false, finished_at: null, ...extra,
});
const finished = (extra = {}) => job('done', {
  failed_pages: [3, 7], retryable: true, finished_at: '2026-01-02T04:00:00Z', ...extra,
});
const KO = { status: 'done', run_id: 'r1', last_success: { run_id: 'r1' } };

test('다시 읽는 작업은 끝난 작업이고 진행은 따로 적는다', () => {
  const row = splitReread(rereading('queued', { queue_position: 2 }));
  assert.equal(row.status, 'done');
  assert.equal(statusLabel(row), '다시 읽기 대기 · 2번째');
  assert.match(rereadProgress(row.reread).text, /기다리는 중 · 2번째$/);
  const running = splitReread(rereading('running', { progress: { phase: 'ocr', chunk: 2, total_chunks: 4 } }));
  assert.equal(statusLabel(running), '다시 읽는 중');
  assert.deepEqual(rereadProgress(running.reread), { text: '읽지 못한 쪽을 다시 읽는 중', count: '2 / 4쪽', percent: 25 });
  assert.equal(rereadProgress({ status: 'running', progress: { note: '모델 로딩 대기 중…' } }).text, '모델 로딩 대기 중…');
  assert.equal(normalizeJobPage({ jobs: [rereading('running')] }).jobs[0].status, 'done');
  for (const plain of [job('running'), rereading('running', { result: null }), rereading('done'),
    job('queued', { rereading: 'yes', result: result('job-a') }), null]) {
    assert.equal(splitReread(plain), plain, '표시나 이전 결과가 없으면 여느 작업이다');
  }
});

function openResult(t, handlers) {
  const env = setup(t, finished(), {
    get: (path) => (path.includes('/translate/state') ? reply(200, KO) : null), ...handlers,
  });
  renderJob(finished());
  return env;
}

test('실패한 쪽 다시 읽기는 보던 결과와 질문을 그대로 두고 진행 줄을 더한다', async (t) => {
  const { doc, posts, streams } = openResult(t, {
    retry: () => reply(202, rereading('queued', { queue_position: 2, progress: {} })),
    list: () => [rereading('queued', { queue_position: 2, progress: {} })],
  });
  await flush();
  const pages = [{ page: 1, html: '본문' }];
  Object.assign(state, { readerPage: 5, currentLang: 'ko' });
  state.readerPages = { orig: null, ko: pages };
  el.qaLog.textContent = '앞선 답변';
  el.jobRetryPages.focus();
  await retryJob();
  await flush();
  assert.deepEqual(posts, ['/api/jobs/job-a/retry']);
  assert.equal(state.displayedStatus, 'done');
  assert.equal(el.resultSection.hidden, false);
  assert.equal(el.progressSection.hidden, true);
  assert.equal(el.jobStop.hidden, true);
  assert.equal(el.viewerOpen.hidden, false);
  assert.equal(el.jobReread.hidden, false);
  assert.match(el.jobRereadPhase.textContent, /2번째/);
  assert.equal(el.jobFailedPages.hidden, true);
  assert.equal(el.jobChip.textContent, '다시 읽기 대기 · 2번째');
  assert.equal(state.readerPages.ko, pages);
  assert.equal(state.readerPage, 5);
  assert.equal(state.currentLang, 'ko');
  assert.equal(el.qaLog.textContent, '앞선 답변');
  assert.equal(el.dlPdf.hidden, false);
  assert.equal(el.translateAgain.disabled, true, '서버가 거절할 번역은 시작하지 못하게 한다');
  assert.match(el.translateAgain.title, /다시 읽는 중/);
  assert.equal(streams.length, 0);
  assert.ok(doc.activeElement === el.jobRereadStop, '사라진 버튼의 포커스를 이어받는다');
});

test('다시 읽는 중인 작업을 열면 이전 결과가 열린다', async (t) => {
  const { streams } = setup(t, job('done'), { detail: () => reply(200, rereading('running')) });
  Object.assign(state, { currentJobId: null, jobs: [] });
  await openJob('job-a');
  await flush();
  assert.equal(state.displayedStatus, 'done');
  assert.equal(el.resultSection.hidden, false);
  assert.equal(el.jobReread.hidden, false);
  assert.equal(el.jobRereadTranslate.hidden, false);
  assert.equal(streams.length, 0);
  renderJob(splitReread(rereading('running', { workflow: 'markdown_zip' })));
  assert.equal(el.jobRereadTranslate.hidden, true, '번역이 없는 작업에는 번역 이야기를 하지 않는다');
});

test('새로 읽은 쪽이 생기면 보던 쪽에서 본문과 번역 상태만 다시 받는다', async (t) => {
  let row = rereading('running', { progress: { phase: 'ocr', chunk: 1, total_chunks: 2 } });
  let translation = KO;
  const { doc, gets } = openResult(t, {
    list: () => [row], detail: () => reply(200, row),
    get: (path) => (path.includes('/translate/state') ? reply(200, translation) : null),
  });
  await flush();
  await refreshJobs();
  assert.equal(el.jobRereadCount.textContent, '1 / 2쪽');
  Object.assign(state, { readerPage: 5, currentLang: 'ko', markdownLoaded: true });
  state.readerPages = { orig: [{ page: 1 }], ko: [{ page: 1 }] };
  state.readerAlignments.orig.set(3, { blocks: [] });
  el.qaLog.textContent = '앞선 답변';
  el.jobRereadStop.focus();
  row = finished({ failed_pages: [7], warnings: ['7페이지: 변환 실패'], finished_at: '2026-01-02T05:00:00Z' });
  translation = { status: 'error', error: '원문의 일부 페이지를 다시 읽었습니다', last_success: null };
  gets.length = 0;
  await refreshJobs();
  await flush();
  assert.equal(gets.filter((path) => path === '/api/jobs/job-a').length, 1);
  assert.equal(el.jobReread.hidden, true);
  assert.equal(el.jobRetryPages.textContent, '실패한 1쪽 다시 읽기');
  assert.equal(el.jobWarningsChip.textContent, '주의 1건');
  assert.deepEqual(state.readerPages, { orig: null, ko: null });
  assert.equal(state.readerAlignments.orig.size, 0);
  assert.equal(state.markdownLoaded, false);
  assert.equal(state.readerPage, 5);
  assert.equal(state.currentLang, 'orig', '원문이 바뀐 번역은 서버가 거뒀다');
  assert.equal(el.dlPdf.hidden, true);
  assert.equal(el.translateBtn.hidden, false);
  assert.equal(el.translateBtn.disabled, false);
  assert.equal(el.qaLog.textContent, '앞선 답변');
  assert.match(el.toast.textContent, /새로 고쳤습니다\. 번역은 다시/);
  assert.ok(doc.activeElement === el.jobRetryPages, '사라진 [정지]의 포커스를 이어받는다');
  gets.length = 0;
  await refreshJobs();
  await flush();
  assert.ok(gets.every((path) => path.startsWith('/api/jobs?') || path === '/api/jobs'), '바뀐 것이 없으면 목록만 받는다');
});

test('[정지]는 한 번만 보내고, 새로 읽은 쪽이 없으면 보던 본문을 그대로 둔다', async (t) => {
  let row = rereading('running');
  const { doc, posts, gets } = openResult(t, { list: () => [row], cancel: () => reply(202, { status: 'canceling' }) });
  await flush();
  await refreshJobs();
  const pages = { orig: [{ page: 1 }], ko: null };
  state.readerPages = pages;
  el.jobRereadStop.focus();
  await requestCancel();
  await requestCancel();
  assert.deepEqual(posts, ['/api/jobs/job-a/cancel']);
  assert.equal(el.jobRereadStop.textContent, '취소 중…');
  assert.ok(doc.activeElement === el.jobRereadStop);
  await flush();
  row = finished({ finished_at: '2026-01-02T05:00:00Z' });
  gets.length = 0;
  await refreshJobs();
  await flush();
  assert.ok(!gets.includes('/api/jobs/job-a'));
  assert.equal(state.readerPages, pages);
  assert.match(el.toast.textContent, /멈췄습니다/);
  row = rereading('queued');
  await refreshJobs();
  assert.equal(el.jobRereadStop.textContent, '정지', '앞선 취소가 다음 다시 읽기에 남지 않는다');
});

test('다른 탭에서 다시 읽어 끝난 결과도 따라가고, 받지 못했으면 다음 폴링이 다시 받는다', async (t) => {
  const row = finished({ failed_pages: [], retryable: false, finished_at: '2026-01-02T05:00:00Z' });
  let online = false;
  const { gets } = openResult(t, {
    list: () => [row],
    detail: () => (online ? reply(200, row) : reply(503, { detail: '바쁨' })),
  });
  await flush();
  const pages = { orig: [{ page: 1 }], ko: null };
  state.readerPages = pages;
  await refreshJobs();
  await flush();
  assert.equal(state.readerPages, pages);
  online = true;
  await refreshJobs();
  await flush();
  assert.equal(state.readerPages.orig, null);
  assert.equal(el.jobFailedPages.hidden, true);
  assert.ok(gets.some((path) => path.endsWith('/html')));
});

test('숨은 탭에서 다시 시도가 끝난 실패 작업은 완료 화면이 된다', async (t) => {
  setup(t, job('error', { retryable: true }), { list: () => [job('done')], detail: () => reply(200, job('done')) });
  renderJob(job('error', { retryable: true, finished_at: '2026-01-02T04:00:00Z' }));
  await refreshJobs();
  await flush();
  assert.equal(state.displayedStatus, 'done');
  assert.equal(el.errorSection.hidden, true);
  assert.equal(el.resultSection.hidden, false);
});

const failed = (hour, error) => job('error', {
  retryable: true, finished_at: `2026-01-02T0${hour}:00:00Z`, error,
});

for (const [name, show] of [
  ['실패한 채 열어 둔', () => renderJob(failed(4, '첫 번째 오류'))],
  ['지켜보던 중 실패한', async () => {
    renderJob(job('running'));
    onJobError('job-a', { message: '첫 번째 오류' });
    await flush();
  }],
]) {
  test(`${name} 작업이 숨은 탭에서 다시 시도되고 또 실패하면 새 오류를 한 번만 받아 보인다`, async (t) => {
    let row = failed(4, '첫 번째 오류');
    const { gets } = setup(t, row, { list: () => [row], detail: () => reply(200, row) });
    const details = () => gets.filter((path) => path === '/api/jobs/job-a').length;
    await show();
    gets.length = 0;
    await refreshJobs();
    await flush();
    assert.equal(details(), 0, '그대로인 실패는 다시 받지 않는다');
    assert.equal(el.errorMessage.textContent, '첫 번째 오류');
    row = failed(5, '두 번째 오류');
    await refreshJobs();
    await flush();
    assert.equal(state.displayedStatus, 'error');
    assert.equal(el.errorMessage.textContent, '두 번째 오류');
    assert.equal(details(), 1);
    await refreshJobs();
    await flush();
    assert.equal(details(), 1, '이미 보인 실패를 되풀이해 받지 않는다');
  });
}

test('본문을 스스로 다시 받는 동안 쪽 번호를 적던 포커스를 빼앗지 않는다', async (t) => {
  let row = finished();
  let html = null;
  const { doc } = openResult(t, {
    list: () => [row], detail: () => reply(200, row),
    get: (path) => (path.endsWith('/html') ? html : path.includes('/translate/state') ? reply(200, KO) : null),
  });
  await flush();
  let answer;
  html = new Promise((resolve) => { answer = () => resolve(reply(404, { detail: '없음' })); });
  const tab = mount(doc, 'button');
  tab.dataset.tab = 'reader';
  tab.classList.add('active');
  el.tabs = [tab];
  state.readerPages = { orig: [{ page: 1 }], ko: null };
  el.readerPageInput.focus();
  row = finished({ failed_pages: [7], finished_at: '2026-01-02T05:00:00Z' });
  await refreshJobs();
  await flush();
  assert.equal(el.viewerRoot.getAttribute('aria-busy'), 'true', '본문을 기다리는 중이다');
  assert.equal(el.readerPageInput.disabled, false);
  assert.ok(doc.activeElement === el.readerPageInput);
  answer();
  await flush();
  assert.equal(el.viewerRoot.hasAttribute('aria-busy'), false);
  assert.ok(doc.activeElement === el.readerPageInput);
});

test('작업이 끝나며 사라지는 [정지]의 키보드 포커스는 작업 제목이 받는다', async (t) => {
  const { doc } = setup(t, job('running'), { detail: () => reply(200, job('done')) });
  renderJob(job('running'));
  el.jobStop.focus();
  await onJobDone('job-a', {});
  assert.ok(doc.activeElement === el.jobFilename);
  await flush();
});
