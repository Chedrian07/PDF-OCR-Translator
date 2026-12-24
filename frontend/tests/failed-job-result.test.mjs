// 실패로 끝난 작업에 남은 페이지 — 실제 js/jobs.js·js/sse.js·js/results.js를 가짜 DOM으로 돌린다.
//
//   node --test frontend/tests/failed-job-result.test.mjs
//
// 지키는 계약:
//  · 디스크 부족·모델 서비스 중단·서버 재시작으로 끝난 작업도 이미 변환한 페이지는 남는다.
//    GET /api/jobs/{id}/markdown이 비어 있지 않을 때만 취소한 작업처럼 부분 결과를 보인다.
//  · 남은 페이지가 없으면 예전 화면 그대로다 — 빈 탭을 그리지 않는다. 실패 표시만 남은
//    본문도 남은 페이지가 없는 것이다(오류 문구가 '변환된 페이지가 없습니다'라고 말한다).
//  · 본문은 열린 작업에 대해 한 번만 받는다. 5초 목록 폴링은 이미 아는 답을 다시 묻지 않는다.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { openJob, refreshJobs, renderJob } from '../js/jobs.js';
import { onJobError, teardownConnections } from '../js/sse.js';
import { EL_IDS, el, state } from '../js/state.js';
import { activateTab } from '../js/tabs.js';
import { installFakeDom, installFakeStorage, mount } from './helpers/fake-dom.mjs';

const flush = async () => { for (let i = 0; i < 6; i += 1) await new Promise(setImmediate); };
const reply = (status, body) => new Response(typeof body === 'string' ? body : JSON.stringify(body), { status });

const FULL_DISK = '저장 공간이 부족해 변환을 중단했습니다. 8페이지까지의 결과는 보존했습니다.';
const job = (status, extra = {}) => ({
  job_id: 'job-a', filename: 'paper.pdf', status, workflow: 'reader', created_at: '2026-01-02T03:04:05Z',
  progress: { phase: 'ocr', current_page: 9, total_pages: 20 }, error: status === 'error' ? FULL_DISK : null,
  result: null, ...extra,
});

function setup(t, { current = job('error'), markdown = () => reply(200, '# 1쪽'), detail, list } = {}) {
  const doc = installFakeDom(t);
  installFakeStorage(t);
  const savedState = { ...state };
  const savedEls = { ...el };
  for (const key of Object.keys(EL_IDS)) el[key] = mount(doc, 'div', EL_IDS[key]);
  const tabs = ['reader', 'preview', 'markdown', 'qa'].map((name) => {
    const tab = mount(doc, 'button');
    tab.dataset.tab = name;
    return tab;
  });
  Object.assign(el, { tabs, panels: [], modeRadios: [], workflowRadios: [], qaSuggestions: [] });
  Object.assign(state, {
    currentJobId: 'job-a', opening: null, displayedStatus: null, jobs: [current], jobListLimit: 50,
    jobsHasMore: false, jobsTotal: 1, es: null, fallbackActive: false, fallbackTimer: 0, toastTimer: 0,
    retryPending: false, viewerOpen: false, rawText: '', markdownLoaded: false, previewLoaded: false,
  });
  el.resultSection.hidden = true;
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url) => {
    const path = String(url);
    calls.push(path);
    if (/^\/api\/jobs(\?|$)/.test(path)) {
      return reply(200, { jobs: list ? list() : state.jobs, has_more: false, total: 1 });
    }
    if (/\/markdown$/.test(path)) return markdown(path);
    if (/^\/api\/jobs\/[\w-]+$/.test(path)) return detail ? detail(path) : reply(200, current);
    return reply(404, { detail: '없음' });
  });
  t.mock.timers.enable({ apis: ['setInterval', 'setTimeout'] });
  t.after(() => {
    teardownConnections();
    t.mock.timers.reset();
    Object.assign(state, savedState);
    Object.assign(el, savedEls);
  });
  return { calls, bodies: () => calls.filter((path) => path.endsWith('/markdown')) };
}

const activeTab = () => el.tabs.find((tab) => tab.classList.contains('active'))?.dataset.tab;

test('실패한 작업을 열면 남은 페이지를 취소한 작업처럼 보인다', async (t) => {
  const { bodies } = setup(t, { markdown: () => reply(200, '# 남은 본문') });
  renderJob(job('error'));
  assert.equal(el.resultSection.hidden, true, '남은 페이지가 있는지 알기 전에는 빈 탭을 그리지 않는다');
  await flush();
  assert.equal(el.resultSection.hidden, false);
  assert.equal(el.errorSection.hidden, false, '실패 사유는 그대로 보인다');
  assert.equal(el.errorTitle.textContent, '오류');
  assert.equal(el.errorMessage.textContent, FULL_DISK);
  assert.equal(activeTab(), 'markdown');
  assert.equal(el.mdCode.textContent, '# 남은 본문');
  assert.equal(el.dlMd.href, '/api/jobs/job-a/markdown');
  assert.equal(el.dlMd.getAttribute('download'), 'paper.partial.md');
  assert.equal(el.dlZip.getAttribute('href'), null);
  assert.equal(el.viewerOpen.hidden, true);
  assert.equal(el.translateBtn.hidden, true);
  assert.doesNotMatch(el.layoutsGrid.textContent + el.pagesGrid.textContent, /취소/);
  assert.equal(bodies().length, 1, '받은 본문을 탭이 다시 받지 않는다');
});

for (const [name, body] of [['빈 본문', ''], ['공백뿐인 본문', '\n\n']]) {
  test(`남은 페이지가 없으면(${name}) 예전 실패 화면 그대로다`, async (t) => {
    const { bodies } = setup(t, { markdown: () => reply(200, body) });
    renderJob(job('error'));
    const hint = el.errorHint.textContent;
    await flush();
    assert.equal(el.resultSection.hidden, true);
    assert.equal(activeTab(), undefined);
    assert.equal(el.errorHint.textContent, hint);
    assert.equal(hint, '다시 시도하려면 왼쪽에서 PDF를 다시 업로드해 주세요.');
    assert.equal(bodies().length, 1);
  });
}

const runner = readFileSync(new URL('../../backend/app/pipeline/runner.py', import.meta.url), 'utf8');
const FAILED = runner.match(/^_FAILED_PAGE_MD = "(.+)"$/m)[1];
const SEP = '\n\n---\n\n';
const saved = (pages, sep = SEP) => `${pages.join(sep)}\n`; // merge.py가 result.md를 쓰는 모양

for (const [name, body] of [
  ['한 쪽', saved([FAILED])],
  ['두 쪽', saved([FAILED, FAILED])],
  ['여러 쪽', saved(Array(5).fill(FAILED))],
  ['다른 페이지 구분자', saved([FAILED, FAILED], '\n\n<!-- page -->\n\n')],
  ['글자 없는 페이지 구분자', saved([FAILED, FAILED, FAILED], '\n\n')],
]) {
  test(`실패 표시만 남은 본문(${name})은 부분 결과로 보이지 않는다`, async (t) => {
    const { bodies } = setup(t, { markdown: () => reply(200, body) });
    renderJob(job('error'));
    const hint = el.errorHint.textContent;
    await flush();
    await refreshJobs();
    await flush();
    assert.equal(el.resultSection.hidden, true);
    assert.equal(activeTab(), undefined);
    assert.equal(el.errorHint.textContent, hint);
    assert.equal(bodies().length, 1);
  });
}

for (const [name, pages] of [
  ['실패한 쪽 사이', [FAILED, '본문', FAILED]],
  ['실패한 쪽 사이마다', [FAILED, '본문', FAILED, '본문', FAILED]],
  ['실패한 쪽 앞', ['본문', FAILED, FAILED]],
  ['실패한 쪽 뒤', [FAILED, FAILED, '본문']],
  ['실패 표시와 같은 글을 담은 쪽', [`${FAILED}\n\n본문`]],
]) {
  test(`실패 표시가 섞여도 변환한 쪽이 있으면(${name}) 부분 결과를 보인다`, async (t) => {
    const body = saved(pages);
    setup(t, { markdown: () => reply(200, body) });
    renderJob(job('error'));
    await flush();
    assert.equal(el.resultSection.hidden, false);
    assert.equal(el.mdCode.textContent, body);
    assert.match(el.errorHint.textContent, /부분 결과/);
  });
}

for (const [kept, retryable, has, hasNot] of [
  [true, false, [/부분 결과를 아래 Markdown 탭/, /다시 업로드/], [/이어서 처리/]],
  [true, true, [/부분 결과를 아래 Markdown 탭/, /이어서 처리/], [/업로드/]],
  [false, true, [/이어서 처리/], [/부분 결과/, /업로드/]],
  [false, false, [/다시 업로드/], [/부분 결과/, /이어서 처리/]],
]) {
  test(`안내 문구: 남은 페이지 ${kept ? '있음' : '없음'}, 다시 시도 ${retryable ? '가능' : '불가'}`, async (t) => {
    const row = job('error', { retryable });
    setup(t, { current: row, markdown: () => reply(200, kept ? '본문' : '') });
    renderJob(row);
    await flush();
    const check = () => {
      for (const re of has) assert.match(el.errorHint.textContent, re);
      for (const re of hasNot) assert.doesNotMatch(el.errorHint.textContent, re);
    };
    check();
    await refreshJobs(); // 목록 폴링이 버튼·문구를 다시 맞춰도 같다
    await flush();
    check();
  });
}

test('변환 중에 실패 이벤트가 오면 남은 페이지와 다시 시도 버튼을 함께 보인다', async (t) => {
  const { bodies } = setup(t, { current: job('error', { retryable: true }) });
  renderJob(job('running'));
  onJobError('job-a', { message: FULL_DISK });
  assert.equal(el.resultSection.hidden, true);
  await flush();
  assert.equal(el.resultSection.hidden, false);
  assert.equal(el.mdCode.textContent, '# 1쪽');
  assert.equal(el.jobRetry.hidden, false);
  assert.match(el.errorHint.textContent, /부분 결과/);
  assert.equal(bodies().length, 1);
});

test('실패 이벤트 뒤 상세를 받지 못해도 남은 페이지는 보인다', async (t) => {
  setup(t, { detail: () => reply(502, { detail: 'bad gateway' }) });
  renderJob(job('running'));
  onJobError('job-a', { message: FULL_DISK });
  await flush();
  assert.equal(el.resultSection.hidden, false);
  assert.equal(el.dlMd.getAttribute('download'), 'paper.partial.md');
});

test('실패한 쪽만 다시 읽던 작업이 완료로 돌아가면 부분 결과를 그리지 않는다', async (t) => {
  const base = '/api/jobs/job-a/';
  const done = job('done', { result: { markdown_url: `${base}markdown`, archive_url: `${base}archive`, pages: [], layouts: [] } });
  setup(t, { detail: () => reply(200, done) });
  renderJob(job('running'));
  onJobError('job-a', { message: FULL_DISK });
  await flush();
  assert.equal(state.displayedStatus, 'done');
  assert.equal(el.errorSection.hidden, true);
  assert.equal(activeTab(), 'reader');
  assert.equal(el.dlMd.getAttribute('download'), 'paper.md');
});

for (const [name, body] of [['남은 페이지가 있어도', '본문'], ['남은 페이지가 없어도', '']]) {
  test(`${name} 목록 폴링은 본문을 다시 묻지 않고 화면을 다시 그리지 않는다`, async (t) => {
    const { bodies } = setup(t, { current: job('error', { retryable: true }), markdown: () => reply(200, body) });
    renderJob(job('error', { retryable: true }));
    await flush();
    const hidden = el.resultSection.hidden;
    activateTab('preview'); // 다른 탭을 읽고 있어도 끌고 가지 않는다
    for (let i = 0; i < 5; i += 1) { await refreshJobs(); await flush(); }
    assert.equal(bodies().length, 1);
    assert.equal(el.resultSection.hidden, hidden);
    assert.equal(activeTab(), 'preview');
  });
}

test('본문을 받지 못하면 목록 폴링 때 몇 번만 더 묻고, 받으면 보인다', async (t) => {
  let up = false;
  const { bodies } = setup(t, { markdown: () => (up ? reply(200, '본문') : reply(502, '')) });
  renderJob(job('error'));
  await flush();
  assert.equal(el.resultSection.hidden, true);
  up = true;
  await refreshJobs();
  await flush();
  assert.equal(el.resultSection.hidden, false);
  assert.equal(bodies().length, 2);
});

test('요청이 많아 잠시 거절돼도(429) 다음 폴링에서 남은 페이지를 보인다', async (t) => {
  let first = true;
  const { bodies } = setup(t, {
    markdown: () => {
      if (!first) return reply(200, '본문');
      first = false;
      return reply(429, '');
    },
  });
  renderJob(job('error'));
  await flush();
  assert.equal(el.resultSection.hidden, true);
  await refreshJobs();
  await flush();
  assert.equal(el.resultSection.hidden, false);
  assert.equal(bodies().length, 2);
});

test('서버에 없는 작업(404)의 본문은 다시 묻지 않는다', async (t) => {
  const { bodies } = setup(t, { markdown: () => reply(404, '') });
  renderJob(job('error'));
  await flush();
  for (let i = 0; i < 3; i += 1) { await refreshJobs(); await flush(); }
  assert.equal(bodies().length, 1);
  assert.equal(el.resultSection.hidden, true);
});

test('본문을 계속 받지 못해도 요청이 폴링마다 쌓이지 않는다', async (t) => {
  const { bodies } = setup(t, { markdown: () => reply(500, '') });
  renderJob(job('error'));
  await flush();
  for (let i = 0; i < 10; i += 1) { await refreshJobs(); await flush(); }
  assert.equal(bodies().length, 3);
  assert.equal(el.resultSection.hidden, true);
});

test('응답이 느려도 본문 요청은 하나뿐이다', async (t) => {
  const { bodies } = setup(t, { markdown: () => new Promise(() => {}) });
  renderJob(job('error'));
  for (let i = 0; i < 5; i += 1) { await refreshJobs(); await flush(); }
  assert.equal(bodies().length, 1);
});

test('열지 않은 실패 작업의 본문은 묻지 않는다', async (t) => {
  const { bodies } = setup(t, { list: () => [job('error', { job_id: 'job-b' })] });
  state.currentJobId = null;
  await refreshJobs();
  await flush();
  assert.equal(bodies().length, 0);
});

test('본문을 기다리는 사이 다른 작업을 열면 늦은 답을 버린다', async (t) => {
  let answer;
  const other = job('error', { job_id: 'job-b', filename: 'other.pdf' });
  setup(t, {
    markdown: (path) => (path.includes('job-a')
      ? new Promise((resolve) => { answer = () => resolve(reply(200, 'A의 본문')); })
      : reply(200, '')),
    detail: () => reply(200, other),
  });
  renderJob(job('error'));
  await flush();
  await openJob('job-b');
  await flush();
  answer();
  await flush();
  assert.equal(state.currentJobId, 'job-b');
  assert.equal(el.resultSection.hidden, true);
  assert.notEqual(el.mdCode.textContent, 'A의 본문');
  assert.doesNotMatch(el.errorHint.textContent, /부분 결과/);
});

test('Markdown 전용 작업도 남은 페이지를 간단한 화면으로 보인다', async (t) => {
  setup(t);
  renderJob(job('error', { workflow: 'markdown_zip' }));
  await flush();
  assert.equal(el.resultSection.hidden, false);
  assert.equal(el.dlDoc.hidden, true);
  assert.equal(el.tabs.find((tab) => tab.dataset.tab === 'reader').hidden, true);
  assert.equal(activeTab(), 'markdown');
});
