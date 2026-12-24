// Enter를 누르고 있을 때 — 실제 app.js를 가짜 DOM에서 시작해 화면의 버튼을 그대로 누른다.
//
//   node --test frontend/tests/held-enter.test.mjs
//
// 지키는 계약:
//  · 브라우저는 누르고 있는 Enter의 반복 keydown마다 그때 포커스가 있는 버튼을 누른다. 화면이
//    포커스를 다음 버튼으로 옮기므로, 막지 않으면 번역이 시작·취소를 되풀이하며 유료 요청을 보낸다.
//  · 한 번 누르면 한 번만 동작한다. 떼었다 다시 누르면 그대로 동작한다.
//  · 입력란의 Enter 반복(줄바꿈)과 탭 줄의 화살표 반복은 건드리지 않는다.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { renderJob } from '../js/jobs.js';
import { teardownConnections } from '../js/sse.js';
import { EL_IDS, el, state } from '../js/state.js';
import { initTranslateForJob } from '../js/translate.js';
import { assertSameNode, installFakeDom, installFakeStorage, mount } from './helpers/fake-dom.mjs';

const flush = async () => { for (let i = 0; i < 8; i += 1) await new Promise((resolve) => setImmediate(resolve)); };
const reply = (status, body) => new Response(JSON.stringify(body), { status });

const INPUTS = {
  jobSearch: 'input', readerFindInput: 'input', readerPageInput: 'input', qaPage: 'input',
  qaInput: 'textarea', fileInput: 'input',
};
const PLAIN = new Set([
  'translateConfirm', 'translateProgress', 'errorSection', 'resultSection', 'jobView', 'emptyState', 'jobList',
  'langToggle', 'viewerRoot', 'dropzone',
]);
const JOB = { job_id: 'job-a', filename: 'paper.pdf', workflow: 'reader', progress: {}, created_at: '2026-01-02T03:04:05Z' };
const BASE = '/api/jobs/job-a/';
const DONE_JOB = {
  ...JOB, status: 'done',
  result: { markdown_url: `${BASE}markdown`, archive_url: `${BASE}archive`, has_layout: true, pages: [], layouts: [] },
};

let appRun = 0;

async function start(t, answers) {
  const doc = installFakeDom(t);
  installFakeStorage(t);
  for (const key of Object.keys(EL_IDS)) mount(doc, INPUTS[key] || (PLAIN.has(key) ? 'div' : 'button'), EL_IDS[key]);
  doc.getElementById(EL_IDS.translateConfirm).hidden = true; // index.html의 초기 상태
  const saved = { state: { ...state }, el: { ...el } };
  const globals = {};
  const fakes = {
    location: { hash: '', search: '', pathname: '/' }, history: { replaceState() {} },
    matchMedia: () => ({ matches: false, addEventListener() {} }), getComputedStyle: () => ({}),
    addEventListener() {}, removeEventListener() {},
    EventSource: class {
      constructor(url) { this.url = url; this.on = new Map(); sources.push(this); }
      addEventListener(name, fn) { this.on.set(name, fn); }
      close() {}
      emit(name, data) { this.on.get(name)({ data: JSON.stringify(data) }); }
    },
  };
  const sources = [];
  for (const [key, value] of Object.entries(fakes)) {
    globals[key] = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { value, configurable: true, writable: true });
  }
  Object.assign(state, {
    jobs: [], currentJobId: 'job-a', displayedStatus: null, opening: null, es: null, translateEs: null,
    translateGen: 0, translateState: 'none', translateRequestPending: false, translateAvailable: true,
    translateRetryAt: 0, translatePollTimer: 0, lastSuccess: null, translationRunId: null, currentLang: 'orig',
    retryPending: false, toastTimer: 0, viewerOpen: false, currentWorkflow: 'reader', jobQuery: '',
  });
  const posts = [];
  t.mock.method(globalThis, 'fetch', async (url, init = {}) => {
    const path = String(url);
    if (init.method === 'POST' || init.method === 'DELETE') {
      posts.push(`${init.method} ${path}`);
      return answers.post(path);
    }
    if (/^\/api\/jobs(\?|$)/.test(path)) return reply(200, { jobs: [], has_more: true, total: 9 });
    if (path.includes('/translate/state')) return reply(200, answers.translation());
    if (path === '/api/health') return reply(200, { model_loaded: true, translate_available: true });
    return reply(404, {});
  });
  t.mock.timers.enable({ apis: ['setInterval', 'setTimeout'] });
  t.after(() => {
    teardownConnections();
    t.mock.timers.reset();
    for (const [key, desc] of Object.entries(globals)) {
      if (desc) Object.defineProperty(globalThis, key, desc); else delete globalThis[key];
    }
    Object.assign(state, saved.state);
    Object.assign(el, saved.el);
  });
  appRun += 1;
  await import(`../app.js?run=${appRun}`); // 진입점이 그때마다 새로 init()을 돈다
  await flush();

  // 브라우저의 keydown 한 번: 문서(캡처) → 대상, 막지 않았으면 포커스가 있는 버튼을 누른다.
  const keydown = async (key, repeat) => {
    const target = doc.activeElement;
    let prevented = false;
    const event = {
      type: 'keydown', key, repeat, target, get defaultPrevented() { return prevented; },
      preventDefault() { prevented = true; }, stopPropagation() {},
    };
    doc.dispatch('keydown', event);
    if (!prevented && key === 'Enter' && target.tagName === 'BUTTON') target.click();
    await flush();
    return prevented;
  };
  const hold = async (times = 6) => {
    await keydown('Enter', false);
    for (let i = 0; i < times; i += 1) await keydown('Enter', true);
  };
  return { doc, posts, sources, keydown, hold };
}

test('첫 번역의 취소 버튼에서 Enter를 누르고 있어도 한 번만 취소한다', async (t) => {
  let running = false;
  const page = await start(t, {
    translation: () => ({ status: running ? 'running' : 'canceled', last_success: null }),
    post: (path) => {
      running = !path.includes('/cancel');
      if (!running) page.sources.at(-1).emit('error', { canceled: true });
      return reply(202, { status: 'running' });
    },
  });
  state.displayedStatus = 'done';
  await initTranslateForJob();
  el.translateBtn.focus();
  await page.hold();
  assert.deepEqual(page.posts, ['POST /api/jobs/job-a/translate'], '시작한 Enter가 이어서 취소하지 않는다');
  assertSameNode(assert, page.doc.activeElement, el.translateCancel);
  page.posts.length = 0;

  await page.hold();
  assert.deepEqual(page.posts, ['POST /api/jobs/job-a/translate/cancel?lang=ko']);
  assertSameNode(assert, page.doc.activeElement, el.translateBtn, '포커스는 번역 버튼으로 돌아온다');

  await page.keydown('Enter', false);
  assert.equal(page.posts.at(-1), 'POST /api/jobs/job-a/translate', '다시 누르면 시작한다');
  assert.equal(page.posts.length, 2);
});

test('바로 거절된 번역 요청을 누르고 있는 Enter가 되풀이하지 않는다', async (t) => {
  const page = await start(t, { translation: () => ({ status: 'none' }), post: () => reply(503, { detail: '없음' }) });
  state.displayedStatus = 'done';
  await initTranslateForJob();
  el.translateBtn.focus();
  await page.hold();
  assert.equal(page.posts.length, 1);
});

test('전체 다시 번역의 확인 상자는 Enter를 누르고 있어도 열린 채 남는다', async (t) => {
  const page = await start(t, {
    translation: () => ({ status: 'done', run_id: 'r1', last_success: { run_id: 'r1' }, total: 3 }),
    post: () => reply(202, { status: 'running', run_id: 'r2', last_success: { run_id: 'r1' } }),
  });
  state.displayedStatus = 'done';
  await initTranslateForJob();
  el.translateAgain.focus();
  await page.hold();
  assert.equal(el.translateConfirm.hidden, false);
  assertSameNode(assert, page.doc.activeElement, el.translateConfirmCancel);
  await page.hold();
  assert.equal(el.translateConfirm.hidden, true);
  assertSameNode(assert, page.doc.activeElement, el.translateAgain);
  await page.keydown('Enter', false);
  el.translateConfirmStart.focus();
  await page.hold();
  assert.deepEqual(page.posts, ['POST /api/jobs/job-a/translate'], '시작한 Enter가 이어서 취소하지 않는다');
});

test('다시 시도한 Enter가 새로 시작한 작업을 이어서 정지하지 않는다', async (t) => {
  const page = await start(t, {
    translation: () => ({ status: 'none' }), post: () => reply(202, { ...JOB, status: 'queued' }),
  });
  renderJob({ ...JOB, status: 'error', error: '엔진 오류', retryable: true });
  el.jobRetry.focus();
  await page.hold();
  assert.deepEqual(page.posts, ['POST /api/jobs/job-a/retry']);
  assertSameNode(assert, page.doc.activeElement, el.jobStop);
});

test('누르고 있는 Enter는 삭제 확인까지 대신하지 않는다', async (t) => {
  const page = await start(t, { translation: () => ({ status: 'none' }), post: () => reply(200, {}) });
  renderJob(DONE_JOB);
  el.jobDelete.focus();
  await page.hold();
  assert.deepEqual(page.posts, []);
  assert.match(el.jobDelete.textContent, /삭제 확인/);
  await page.keydown('Enter', false);
  assert.deepEqual(page.posts, ['DELETE /api/jobs/job-a']);
});

test('입력란의 Enter 반복과 버튼의 다른 키 반복은 그대로 둔다', async (t) => {
  const page = await start(t, { translation: () => ({ status: 'none' }), post: () => reply(200, {}) });
  el.qaInput.focus();
  assert.equal(await page.keydown('Enter', true), false);
  el.jobSearch.focus();
  assert.equal(await page.keydown('Enter', true), false);
  el.jobStop.focus();
  assert.equal(await page.keydown('ArrowRight', true), false);
});
