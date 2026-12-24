// 끝난 번역을 다시 돌리는 두 경로 — 실제 js/translate.js를 가짜 DOM·EventSource로 돌린다.
//
//   node --test frontend/tests/retranslate-runtime.test.mjs
//
// 지키는 계약:
//  · 원문으로 남은 문단이 있으면 [미번역 N곳 다시 번역] → {retry_failed: true}.
//  · [전체 다시 번역]은 확인을 받은 뒤에만 {force: true}로 보낸다(비용이 든다).
//  · 다시 도는 동안에도, 실패·취소한 뒤에도 이전 번역(언어 토글·한국어 내려받기)이 남는다.
//  · 새 번역이 끝나면 브라우저에 남은 옛 한국어 본문을 버리고 다시 받는다.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { EL_IDS, el, state } from '../js/state.js';
import {
  cancelTranslate, closeRetranslateConfirm, confirmRetranslate, initTranslateForJob,
  openRetranslateConfirm, retryFailedTranslation, startTranslate, teardownTranslate,
} from '../js/translate.js';
import { assertSameNode, installFakeDom, mount } from './helpers/fake-dom.mjs';

const OLD = 'a'.repeat(32);
const NEW = 'b'.repeat(32);
const flush = async () => { for (let i = 0; i < 6; i += 1) await new Promise((resolve) => setImmediate(resolve)); };

function reply(status, data, headers = {}) {
  const text = typeof data === 'string' ? data : JSON.stringify(data);
  return new Response(text, { status, headers });
}

const DONE = {
  status: 'done', run_id: OLD, last_success: { run_id: OLD }, total: 12, current: 12,
  kept_reasons: { timeout: 2, 'api-rejected': 1 }, skip_reasons: { references: 4 },
};
const REPORT = {
  run_id: OLD, total: 12, kept_original: ['p1', 'p2', 'p3'],
  kept_reasons: DONE.kept_reasons, skip_reasons: DONE.skip_reasons,
};

function setup(t, { translateState = DONE, post, cancel, report = REPORT } = {}) {
  const doc = installFakeDom(t);
  const savedState = { ...state };
  const savedEls = { ...el };
  for (const key of Object.keys(EL_IDS)) el[key] = mount(doc, 'button', EL_IDS[key]);
  el.translateConfirm.hidden = true;
  el.tabs = [];
  el.panels = [];
  Object.assign(state, {
    currentJobId: 'job-a', displayedStatus: 'done', currentWorkflow: 'reader', opening: null,
    translateGen: 0, translateState: 'none', translateRequestPending: false, translateAvailable: true,
    translateEs: null, translatePollTimer: 0, translateRetryAt: 0, toastTimer: 0, lastSuccess: null,
    translationRunId: null, translateSummary: null, currentLang: 'orig', viewerOpen: false,
    viewerIntent: { open: false, page: 1, lang: 'orig' }, currentBaseName: 'paper',
    resultHasLayout: true, previewLoaded: false,
    resultUrls: { documentHtml: '/api/jobs/job-a/document.html', pdf: '/api/jobs/job-a/pdf?lang=ko&view=dual' },
    readerPages: { orig: null, ko: null }, readerOutline: { orig: null, ko: null },
    readerAlignments: { orig: new Map(), ko: new Map() },
  });
  const server = { state: translateState, post, report, posts: [], gets: [], cancels: 0 };
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    const path = String(url);
    if (path.includes('/translate/cancel')) {
      server.cancels += 1;
      return cancel ? cancel() : reply(200, {});
    }
    if (init && init.method === 'POST') {
      server.posts.push(JSON.parse(init.body));
      return server.post ? server.post() : reply(202, { status: 'running', run_id: NEW, last_success: { run_id: OLD } });
    }
    server.gets.push(path);
    if (path.includes('/translate/state')) return reply(200, server.state);
    if (path.includes('/translate/report')) return server.report ? reply(200, server.report) : reply(404, {});
    if (path.includes('/html')) return reply(200, '<p>한국어</p>');
    return reply(404, {});
  });
  const sources = [];
  const savedES = Object.getOwnPropertyDescriptor(globalThis, 'EventSource');
  globalThis.EventSource = class {
    constructor() { this.listeners = new Map(); sources.push(this); }
    addEventListener(name, fn) { this.listeners.set(name, fn); }
    close() {}
    emit(name, data) { this.listeners.get(name)({ data: JSON.stringify(data) }); }
  };
  t.after(() => {
    teardownTranslate();
    clearTimeout(state.toastTimer);
    clearTimeout(state.translateRetryTimer);
    Object.assign(state, savedState);
    Object.assign(el, savedEls);
    if (savedES) Object.defineProperty(globalThis, 'EventSource', savedES);
    else delete globalThis.EventSource;
  });
  return { doc, server, sources };
}

const shown = (...keys) => keys.map((key) => !el[key].hidden);

test('원문으로 남은 문단이 있으면 그 문단만 다시 번역하는 버튼이 나온다', async (t) => {
  const { server } = setup(t);
  await initTranslateForJob();
  assert.deepEqual(shown('translateRetryFailed', 'viewerTranslateRetryFailed', 'translateAgain'), [true, true, true]);
  assert.equal(el.translateRetryFailed.textContent, '미번역 3곳 다시 번역');
  assert.equal(el.viewerTranslateRetryFailed.textContent, '미번역 3곳 다시 번역');
  await retryFailedTranslation();
  assert.deepEqual(server.posts, [{ lang: 'ko', force: false, retry_failed: true }]);
});

test('모두 번역된 문서에는 미번역 버튼이 없고 전체 다시 번역만 있다', async (t) => {
  setup(t, { translateState: { ...DONE, kept_reasons: {} } });
  await initTranslateForJob();
  assert.deepEqual(shown('translateRetryFailed', 'viewerTranslateRetryFailed', 'translateAgain'), [false, false, true]);
});

test('첫 번역 전에는 다시 번역 버튼이 없고, 첫 번역 요청은 그대로다', async (t) => {
  const { server } = setup(t, { translateState: { status: 'none' } });
  await initTranslateForJob();
  assert.deepEqual(shown('translateRetryFailed', 'translateAgain'), [false, false]);
  await startTranslate();
  assert.deepEqual(server.posts, [{ lang: 'ko', force: false }]);
});

test('전체 다시 번역은 비용 확인을 받은 뒤에만 보낸다', async (t) => {
  const { doc, server } = setup(t);
  await initTranslateForJob();
  el.translateAgain.focus();
  openRetranslateConfirm();
  assert.equal(el.translateConfirm.hidden, false);
  assert.equal(el.translateAgain.getAttribute('aria-expanded'), 'true');
  assert.match(el.translateConfirmText.textContent, /12개.*다시 보냅니다/);
  assert.match(el.translateConfirmText.textContent, /비용/);
  assertSameNode(assert, doc.activeElement, el.translateConfirmCancel, '안전한 쪽에 포커스를 둔다');
  assert.deepEqual(server.posts, []);

  closeRetranslateConfirm();
  assert.equal(el.translateConfirm.hidden, true);
  assertSameNode(assert, doc.activeElement, el.translateAgain, '취소하면 누른 버튼으로 돌아간다');
  assert.deepEqual(server.posts, []);

  openRetranslateConfirm();
  await confirmRetranslate();
  assert.deepEqual(server.posts, [{ lang: 'ko', force: true }]);
  assert.equal(el.translateConfirm.hidden, true);
  assertSameNode(assert, doc.activeElement, el.translateCancel, '포커스가 body로 빠지지 않는다');
});

test('다시 번역하는 동안 이전 번역과 한국어 내려받기가 그대로 남는다', async (t) => {
  const { sources } = setup(t);
  await initTranslateForJob();
  await retryFailedTranslation();
  sources[0].emit('progress', { current: 1, total: 3, run_id: NEW });
  assert.equal(state.translateState, 'running');
  assert.deepEqual(shown('translateProgress', 'langToggle', 'viewerLangToggle', 'dlDocKo', 'dlPdf', 'translateSummary'),
    [true, true, true, true, true, true]);
  assert.deepEqual(shown('translateBtn', 'translateRetryFailed', 'viewerTranslateRetryFailed', 'translateAgain'),
    [false, false, false, false]);
});

test('새 번역이 끝나면 옛 한국어 본문을 버리고 지금 보는 화면을 다시 받는다', async (t) => {
  const { server, sources } = setup(t);
  await initTranslateForJob();
  state.currentLang = 'ko';
  state.previewLoaded = true;
  state.readerPages.ko = [{ page: 1, html: '옛 번역' }];
  state.readerOutline.ko = [{ text: '옛 목차' }];
  state.readerAlignments.ko.set(1, {});
  state.readerPages.orig = [{ page: 1, html: 'source' }];
  await retryFailedTranslation();
  server.state = { ...DONE, run_id: NEW, last_success: { run_id: NEW }, kept_reasons: { timeout: 1 } };
  server.gets.length = 0;
  sources[0].emit('done', { run_id: NEW, counts: { total: 12, translated: 2, cached: 9, skipped: 4, kept_original: 1 } });
  await flush();
  assert.equal(state.readerPages.ko, null);
  assert.equal(state.readerOutline.ko, null);
  assert.equal(state.readerAlignments.ko.size, 0);
  assert.deepEqual(state.readerPages.orig, [{ page: 1, html: 'source' }], '원문 캐시는 그대로');
  assert.ok(server.gets.includes('/api/jobs/job-a/html?lang=ko'), server.gets.join(', '));
  assert.equal(state.currentLang, 'ko');
  assert.equal(el.translateRetryFailed.textContent, '미번역 1곳 다시 번역');
  assert.match(el.toast.textContent, /1곳/);
});

test('원문을 읽던 사용자는 다시 번역이 끝나도 원문에 머문다', async (t) => {
  const { server, sources } = setup(t);
  await initTranslateForJob();
  await retryFailedTranslation();
  server.state = { ...DONE, run_id: NEW, last_success: { run_id: NEW }, kept_reasons: {} };
  state.readerPages.ko = [{ page: 1, html: '옛 번역' }];
  sources[0].emit('done', { run_id: NEW, counts: { total: 12, translated: 12 } });
  await flush();
  assert.equal(state.currentLang, 'orig');
  assert.equal(state.readerPages.ko, null, '다음에 한국어를 누르면 새로 받는다');
  assert.equal(el.translateRetryFailed.hidden, true);
});

for (const canceled of [false, true]) {
  test(`다시 번역이 ${canceled ? '취소' : '실패'}해도 이전 번역이 남고 다시 시도할 수 있다`, async (t) => {
    const { server, sources } = setup(t);
    await initTranslateForJob();
    state.currentLang = 'ko';
    await retryFailedTranslation();
    server.state = {
      status: canceled ? 'canceled' : 'error', run_id: NEW, last_success: { run_id: OLD },
      error: canceled ? null : '번역 API 서버에 연결할 수 없습니다', current: 0, total: 3,
    };
    sources[0].emit('error', { run_id: NEW, canceled, message: canceled ? '번역이 취소되었습니다' : server.state.error });
    await flush();
    assert.equal(state.currentLang, 'ko');
    assert.deepEqual(shown('langToggle', 'dlDocKo', 'dlPdf', 'translateRetryFailed', 'translateAgain'),
      [true, true, true, true, true]);
    assert.equal(el.translateRetryFailed.textContent, '미번역 3곳 다시 번역');
    assert.equal(el.translateError.hidden, canceled, '취소는 실패로 적지 않는다');
    if (!canceled) assert.match(el.translateError.textContent, /연결할 수 없습니다/);
    assert.match(el.toast.textContent, /이전 번역/);
  });
}

test('키보드로 다시 번역을 취소하면 포커스가 언어 토글로 간다', async (t) => {
  const { doc, server, sources } = setup(t);
  await initTranslateForJob();
  el.translateRetryFailed.focus();
  await retryFailedTranslation();
  assertSameNode(assert, doc.activeElement, el.translateCancel);
  const first = cancelTranslate();
  await cancelTranslate();
  await first;
  assert.equal(server.cancels, 1, '기다리는 동안 또 눌러도 한 번만 보낸다');
  assert.equal(el.translateCancel.getAttribute('aria-disabled'), 'true');
  server.state = { status: 'canceled', run_id: NEW, last_success: { run_id: OLD }, current: 0, total: 3 };
  sources[0].emit('error', { run_id: NEW, canceled: true });
  await flush();
  assertSameNode(assert, doc.activeElement, el.langOrig);
  await retryFailedTranslation();
  assert.equal(el.translateCancel.hasAttribute('aria-disabled'), false, '다음 번역은 다시 취소할 수 있다');
});

test('첫 번역을 키보드로 취소하면 포커스가 번역 버튼으로 돌아간다', async (t) => {
  const { doc, server, sources } = setup(t, { translateState: { status: 'none' } });
  await initTranslateForJob();
  el.translateBtn.focus();
  await startTranslate();
  await cancelTranslate();
  server.state = { status: 'canceled', run_id: NEW, last_success: null };
  sources[0].emit('error', { run_id: NEW, canceled: true });
  await flush();
  assert.equal(el.translateBtn.hidden, false);
  assertSameNode(assert, doc.activeElement, el.translateBtn);
});

test('취소 요청이 실패하면 포커스를 둔 채 다시 취소할 수 있다', async (t) => {
  const { doc, server } = setup(t, { cancel: () => reply(500, {}) });
  await initTranslateForJob();
  el.translateRetryFailed.focus();
  await retryFailedTranslation();
  await cancelTranslate();
  assert.match(el.toast.textContent, /취소 요청에 실패/);
  assertSameNode(assert, doc.activeElement, el.translateCancel);
  await cancelTranslate();
  assert.equal(server.cancels, 2);
});

test('상태를 확인하지 못해도 이미 있던 번역을 화면에서 지우지 않는다', async (t) => {
  const { sources } = setup(t);
  await initTranslateForJob();
  await retryFailedTranslation();
  t.mock.method(globalThis, 'fetch', async () => { throw new TypeError('offline'); });
  sources[0].emit('error', { run_id: NEW, message: '번역 서버 오류' });
  await flush();
  assert.equal(el.langToggle.hidden, false);
  assert.match(el.translateError.textContent, /번역 서버 오류/);
});

test('실패한 다시 번역 뒤 새로고침해도 이전 번역의 미번역 수를 알 수 있다', async (t) => {
  setup(t, { translateState: { status: 'error', error: '중단됨', run_id: NEW, last_success: { run_id: OLD }, total: 3 } });
  await initTranslateForJob();
  await flush();
  assert.deepEqual(shown('langToggle', 'translateRetryFailed', 'translateError'), [true, true, true]);
  assert.equal(el.translateRetryFailed.textContent, '미번역 3곳 다시 번역');
});

test('다시 번역하는 도중에 새로고침해도 이전 번역을 읽을 수 있다', async (t) => {
  setup(t, { translateState: { status: 'running', run_id: NEW, last_success: { run_id: OLD }, current: 1, total: 3 } });
  await initTranslateForJob();
  await flush();
  assert.deepEqual(shown('translateProgress', 'langToggle', 'dlDocKo', 'translateRetryFailed'), [true, true, true, false]);
  assert.match(el.translateSummary.textContent, /원문 유지 3/);
});

test('첫 번역이 도는 중이거나 이전 번역이 손상됐으면 한국어를 보이지 않는다', async (t) => {
  const { server } = setup(t, { translateState: { status: 'running', run_id: NEW, last_success: null } });
  await initTranslateForJob();
  assert.deepEqual(shown('langToggle', 'dlDocKo'), [false, false]);
  teardownTranslate();
  server.state = { status: 'running', run_id: NEW, last_success: { run_id: OLD }, needs_repair: true };
  await initTranslateForJob();
  assert.deepEqual(shown('langToggle', 'dlDocKo'), [false, false]);
});

test('서버가 새 번역을 시작하지 않으면 기존 번역을 두고 그렇게 알린다', async (t) => {
  setup(t, { post: () => reply(200, { status: 'done', run_id: OLD, last_success: { run_id: OLD } }) });
  await initTranslateForJob();
  state.readerPages.ko = [{ page: 1, html: '그대로' }];
  await retryFailedTranslation();
  await flush();
  assert.equal(state.translateState, 'done');
  assert.deepEqual(state.readerPages.ko, [{ page: 1, html: '그대로' }]);
  assert.match(el.toast.textContent, /기존 번역을 유지/);
  assert.equal(el.translateRetryFailed.hidden, false);
});

test('429는 다시 번역 버튼도 함께 잠그고 서버의 사유를 보인다', async (t) => {
  const { server } = setup(t, {
    post: () => reply(429, { detail: '번역 요청이 너무 잦습니다 — 잠시 후 다시 시도하세요' }, { 'Retry-After': '20' }),
  });
  await initTranslateForJob();
  await retryFailedTranslation();
  assert.match(el.toast.textContent, /너무 잦습니다 — 20초/);
  assert.equal(el.langToggle.hidden, false);
  assert.deepEqual([el.translateRetryFailed.disabled, el.translateAgain.disabled], [true, true]);
  await retryFailedTranslation();
  assert.equal(server.posts.length, 1);
});

test('번역 공급자가 없으면 다시 번역 버튼은 이유와 함께 비활성이다', async (t) => {
  setup(t);
  state.translateAvailable = false;
  await initTranslateForJob();
  assert.equal(el.translateRetryFailed.disabled, true);
  assert.equal(el.translateAgain.disabled, true);
  assert.match(el.translateRetryFailed.title, /설정되지 않았습니다/);
});
