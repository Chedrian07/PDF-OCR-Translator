// 시간 제한은 '멈춤'을 잰다 — 진행 중인 업로드·내려받기는 아무리 오래 걸려도 끊지 않는다.
//
//   node --test frontend/tests/inactivity-timeout.test.mjs
//
// 지키는 계약 (가짜 타이머 — 실제로 기다리지 않는다):
//  · 업로드 진행 이벤트·받은 조각마다 제한이 다시 시작한다. 멈추면 끊고 한국어로 알린다.
//  · 다 보낸 업로드는 서버가 파일을 검사·저장할 시간을 따로 준다.
//  · 처음 만드는 PDF가 요청 하나의 제한을 넘으면 오류 대신 다시 묻는다(서버 빌드 상한까지, 취소 가능).
//  · 질문은 서버가 LLM을 기다리는 600초를 함께 기다린다.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  ARTIFACT_TIMEOUT_MS, BODY_IDLE_TIMEOUT_MS, UPLOAD_IDLE_TIMEOUT_MS, UPLOAD_RESPONSE_TIMEOUT_MS,
  fetchTextWithBusyRetry, uploadWithProgress,
} from '../js/api.js';
import { downloadArtifact, downloadPdfWithReport } from '../js/downloads.js';
import { submitQaQuestion } from '../js/qa.js';
import { EL_IDS, el, state } from '../js/state.js';
import { installFakeDom, mount } from './helpers/fake-dom.mjs';

const flush = async () => { for (let i = 0; i < 12; i += 1) await Promise.resolve(); await new Promise(setImmediate); };
const bytes = (text) => new TextEncoder().encode(text);

// 테스트가 조각을 하나씩 밀어 넣는 응답 — 신호가 끊기면 브라우저처럼 본문 읽기가 실패한다.
function streamed(signal, { type = 'text/plain', headers = {} } = {}) {
  let push;
  const body = new ReadableStream({
    start(controller) {
      push = (text) => { if (text == null) controller.close(); else controller.enqueue(bytes(text)); };
      signal.addEventListener('abort', () => {
        // 옛 브라우저는 신호의 사유 대신 영어 AbortError로 실패한다
        controller.error(new DOMException('The user aborted a request.', 'AbortError'));
      }, { once: true });
    },
  });
  const res = new Response(body, { headers: { 'Content-Type': type, ...headers } });
  return { res, push };
}

function hang(signal) {
  return new Promise((_, reject) => {
    signal.addEventListener('abort', () => reject(signal.reason), { once: true });
  });
}

function setup(t) {
  const doc = installFakeDom(t);
  const savedState = { ...state };
  const savedEls = { ...el };
  for (const key of Object.keys(EL_IDS)) el[key] = mount(doc, 'button', EL_IDS[key]);
  el.qaSuggestions = [];
  Object.assign(state, { currentJobId: 'job-a', opening: null, openGen: 1, toastTimer: 0 });
  const saved = [];
  const create = doc.createElement;
  doc.createElement = (tag) => {
    const node = create(tag);
    if (tag === 'a') node.click = () => saved.push(node.download);
    return node;
  };
  let blob;
  t.mock.method(URL, 'createObjectURL', (value) => { blob = value; return 'blob:x'; });
  t.mock.method(URL, 'revokeObjectURL', () => {});
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  t.after(() => { Object.assign(state, savedState); Object.assign(el, savedEls); });
  return { saved, blob: () => blob };
}

function link(node, href, name) {
  node.setAttribute('href', href);
  node.setAttribute('download', name);
  return { preventDefault() {}, currentTarget: node };
}

/* ---------------- 내려받기 ---------------- */

test('느리지만 계속 오는 ZIP은 전체 시간이 제한을 넘어도 끝까지 받는다', async (t) => {
  const { saved, blob } = setup(t);
  let stream;
  t.mock.method(globalThis, 'fetch', async (_url, init) => {
    stream = streamed(init.signal, { type: 'application/zip' });
    return stream.res;
  });
  const pending = downloadArtifact(link(el.dlZip, '/api/jobs/job-a/archive', 'paper.zip'));
  await flush();
  for (let i = 0; i < 10; i += 1) {
    stream.push(`part${i};`);
    await flush();
    t.mock.timers.tick(BODY_IDLE_TIMEOUT_MS - 1000);
  }
  assert.ok(10 * (BODY_IDLE_TIMEOUT_MS - 1000) > ARTIFACT_TIMEOUT_MS, '전체 시간은 옛 제한보다 길다');
  stream.push(null);
  await pending;
  assert.deepEqual(saved, ['paper.zip']);
  assert.equal(blob().type, 'application/zip');
  assert.equal(await blob().text(), Array.from({ length: 10 }, (_, i) => `part${i};`).join(''));
});

test('본문이 도중에 멈추면 끊고 한국어 시간 초과 문구를 보인다', async (t) => {
  const { saved } = setup(t);
  let stream;
  t.mock.method(globalThis, 'fetch', async (_url, init) => {
    stream = streamed(init.signal);
    return stream.res;
  });
  const pending = downloadArtifact(link(el.dlMd, '/api/jobs/job-a/markdown', 'paper.md'));
  await flush();
  stream.push('# head');
  await flush();
  t.mock.timers.tick(BODY_IDLE_TIMEOUT_MS);
  await pending;
  assert.deepEqual(saved, []);
  assert.match(el.toast.textContent, /응답 시간이 초과/);
  assert.doesNotMatch(el.toast.textContent, /[A-Za-z]{4,}/);
});

test('사용자가 취소한 내려받기는 시간 초과로 적지 않는다', async (t) => {
  setup(t);
  t.mock.method(globalThis, 'fetch', async (_url, init) => streamed(init.signal).res);
  const event = link(el.dlZip, '/api/jobs/job-a/archive', 'paper.zip');
  const pending = downloadArtifact(event);
  await flush();
  await downloadArtifact(event); // 다시 누르면 취소
  await pending;
  assert.equal(el.toast.textContent, '다운로드를 취소했습니다.');
});

test('탭 본문도 조각이 오는 동안은 기다린다', async (t) => {
  setup(t);
  let stream;
  t.mock.method(globalThis, 'fetch', async (_url, init) => { stream = streamed(init.signal); return stream.res; });
  const pending = fetchTextWithBusyRetry('/html');
  await flush();
  for (const part of ['한', '국', '어']) {
    stream.push(part);
    await flush();
    t.mock.timers.tick(BODY_IDLE_TIMEOUT_MS - 1);
  }
  stream.push(null);
  assert.deepEqual(await pending, { status: 200, text: '한국어' });
});

/* ---------------- 처음 만드는 PDF ---------------- */

const PDF = '/api/jobs/job-a/pdf?lang=ko&view=dual';
const pdfReady = () => new Response('%PDF-1.7', { headers: { 'Content-Type': 'application/pdf' } });
const pdfBusy = () => new Response('{"detail":"PDF 내보내기 대기열이 가득 찼습니다"}', { status: 503, headers: { 'Retry-After': '30' } });

test('요청 하나의 제한보다 오래 걸리는 PDF는 오류 없이 다시 물어 받는다', async (t) => {
  const { saved } = setup(t);
  let calls = 0;
  t.mock.method(globalThis, 'fetch', (url, init) => {
    if (!String(url).startsWith(PDF)) return Promise.resolve(new Response('{}', { status: 404 }));
    calls += 1;
    if (calls === 1) return hang(init.signal);     // 빌드가 요청 안에서 돈다
    if (calls <= 8) return Promise.resolve(pdfBusy()); // 빌드는 서버에서 계속된다
    return Promise.resolve(pdfReady());
  });
  const pending = downloadPdfWithReport(link(el.dlPdf, PDF, 'paper.ko.pdf'));
  await flush();
  t.mock.timers.tick(ARTIFACT_TIMEOUT_MS);
  await flush();
  assert.equal(calls, 2, '시간 초과 뒤 바로 다시 묻는다');
  assert.equal(el.toast.textContent, '');
  assert.match(el.dlPdf.textContent, /PDF.*만드는 중.*4분/);
  for (let i = 0; i < 7; i += 1) { t.mock.timers.tick(30_000); await flush(); }
  await pending;
  assert.equal(calls, 9, '바쁨 재시도 상한(4회)보다 오래 기다린다');
  assert.deepEqual(saved, ['paper.ko.pdf']);
});

test('PDF가 서버의 빌드 상한까지 끝나지 않으면 기다림을 멈춘다', async (t) => {
  const { saved } = setup(t);
  let calls = 0;
  t.mock.method(globalThis, 'fetch', (_url, init) => { calls += 1; return hang(init.signal); });
  const pending = downloadPdfWithReport(link(el.dlPdf, PDF, 'paper.ko.pdf'));
  for (let i = 0; i < 10; i += 1) { await flush(); t.mock.timers.tick(ARTIFACT_TIMEOUT_MS); }
  await pending;
  assert.equal(calls, 4, '4분씩 네 번 — 서버 상한 900초를 덮고 끝난다');
  assert.deepEqual(saved, []);
  assert.match(el.toast.textContent, /응답 시간이 초과/);
});

test('오래 걸리는 PDF를 기다리는 중에도 취소하면 더 묻지 않는다', async (t) => {
  setup(t);
  let calls = 0;
  t.mock.method(globalThis, 'fetch', (_url, init) => { calls += 1; return hang(init.signal); });
  const pending = downloadPdfWithReport(link(el.dlPdf, PDF, 'paper.ko.pdf'));
  await flush();
  t.mock.timers.tick(ARTIFACT_TIMEOUT_MS);
  await flush();
  el.pdfCancel.onclick();
  await pending;
  assert.equal(calls, 2);
  assert.equal(el.toast.textContent, '다운로드를 취소했습니다.');
});

test('바쁨 응답만 이어지면 예전처럼 정해진 횟수 뒤에 서버의 사유로 끝난다', async (t) => {
  setup(t);
  let calls = 0;
  t.mock.method(globalThis, 'fetch', async () => { calls += 1; return pdfBusy(); });
  const pending = downloadPdfWithReport(link(el.dlPdf, PDF, 'paper.ko.pdf'));
  for (let i = 0; i < 6; i += 1) { await flush(); t.mock.timers.tick(30_000); }
  await pending;
  assert.equal(calls, 5);
  assert.match(el.toast.textContent, /대기열이 가득/);
});

/* ---------------- 업로드 ---------------- */

function fakeXhr(t) {
  const saved = globalThis.XMLHttpRequest;
  const sent = [];
  globalThis.XMLHttpRequest = class extends EventTarget {
    constructor() { super(); this.upload = new EventTarget(); this.timeout = 0; }
    open() {}
    send() { sent.push(this); }
    getResponseHeader() { return null; }
    abort() { this.aborted = true; this.dispatchEvent(new Event('abort')); this.dispatchEvent(new Event('loadend')); }
    progress(loaded, total) {
      this.upload.dispatchEvent(Object.assign(new Event('progress'), { lengthComputable: true, loaded, total }));
      if (loaded === total) this.upload.dispatchEvent(new Event('load'));
    }
    finish(status, text) {
      Object.assign(this, { status, responseText: text });
      this.dispatchEvent(new Event('load'));
      this.dispatchEvent(new Event('loadend'));
    }
  };
  t.after(() => { globalThis.XMLHttpRequest = saved; });
  return sent;
}

test('진행 중인 업로드는 5분을 넘겨도 끊지 않고, 다 보낸 뒤에는 서버를 더 기다린다', async (t) => {
  setup(t);
  const sent = fakeXhr(t);
  const pending = uploadWithProgress('/api/jobs', null, () => {});
  const xhr = sent[0];
  assert.equal(xhr.timeout, 0, '전체 시간 제한을 걸지 않는다');
  for (let i = 1; i <= 10; i += 1) {
    t.mock.timers.tick(UPLOAD_IDLE_TIMEOUT_MS - 1000);
    xhr.progress(i, 10);
  }
  assert.ok(10 * (UPLOAD_IDLE_TIMEOUT_MS - 1000) > 300_000);
  t.mock.timers.tick(UPLOAD_RESPONSE_TIMEOUT_MS - 1000);
  assert.equal(xhr.aborted, undefined);
  xhr.finish(202, '{"job_id":"a"}');
  assert.equal((await pending).status, 202);
});

test('업로드가 멈추면 시간 초과로 끝난다', async (t) => {
  setup(t);
  const sent = fakeXhr(t);
  const pending = assert.rejects(uploadWithProgress('/api/jobs', null, () => {}), { name: 'TimeoutError' });
  sent[0].progress(3, 10);
  t.mock.timers.tick(UPLOAD_IDLE_TIMEOUT_MS);
  await pending;
  assert.equal(sent[0].aborted, true);
});

/* ---------------- 질문 ---------------- */

test('질문은 서버가 LLM에 주는 600초보다 먼저 포기하지 않는다', async (t) => {
  setup(t);
  Object.assign(state, {
    qaBusy: false, qaGen: 1, qaTotalPages: 1, qaProvider: 'ollama', qaModel: 'm', qaRetryAt: 0,
    qaEffort: 'default', qaSummary: 'none', qaThinking: true,
    qaCatalog: { default_provider: 'ollama', providers: [{ id: 'ollama', label: 'Ollama', available: true, models: ['m'], default_model: 'm' }] },
  });
  el.qaInput.value = '요약해줘';
  el.qaPage.value = '1';
  const limits = [];
  t.mock.method(AbortSignal, 'timeout', (ms) => { limits.push(ms); return new AbortController().signal; });
  t.mock.method(globalThis, 'fetch', async () => new Response('{"answer":"답"}'));
  await submitQaQuestion();
  assert.equal(limits.length, 1);
  assert.ok(limits[0] >= 600_000 && limits[0] <= 660_000, `제한 ${limits[0]}ms`);
});
