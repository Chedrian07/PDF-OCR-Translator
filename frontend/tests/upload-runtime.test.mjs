import { test } from 'node:test';
import assert from 'node:assert/strict';

import { UPLOAD_RESPONSE_TIMEOUT_MS } from '../js/api.js';
import { EL_IDS, el, state } from '../js/state.js';
import { handleUpload } from '../js/upload.js';
import { installFakeDom, mount } from './helpers/fake-dom.mjs';

function setup(t, filenames) {
  const doc = installFakeDom(t);
  const original = { ...state };
  const elements = { ...el };
  for (const key of Object.keys(EL_IDS)) el[key] = mount(doc, 'div', EL_IDS[key]);
  el.modeRadios = [];
  el.workflowRadios = [];
  const selectedFiles = filenames.map((name) => new File(['%PDF'], name, { type: 'application/pdf' }));
  Object.assign(state, { selectedFiles, uploading: false, currentJobId: null, jobs: [] });
  const requests = [];
  const lists = [];
  const xhr = globalThis.XMLHttpRequest;
  globalThis.XMLHttpRequest = class extends EventTarget {
    open() {}
    send(form) {
      this.filename = form.get('file').name;
      this.externalAllowed = form.get('external_allowed');
      requests.push(this);
    }
    abort() { this.end('abort'); }
    getResponseHeader(name) { return name === 'Retry-After' ? this.retryAfter ?? null : null; }
    end(type, status = 0, body = '', retryAfter = null) {
      this.status = status;
      this.responseText = body;
      this.retryAfter = retryAfter;
      this.dispatchEvent(new Event(type));
      this.dispatchEvent(new Event('loadend'));
    }
  };
  t.mock.method(globalThis, 'fetch', async (url) => {
    lists.push(url);
    return Response.json({ jobs: [], has_more: false, total: 0 });
  });
  t.after(() => {
    clearTimeout(state.toastTimer);
    globalThis.XMLHttpRequest = xhr;
    Object.assign(state, original);
    Object.assign(el, elements);
  });
  return { requests, lists };
}

test('cancel distinguishes the request already sent from untouched files and refreshes the list', async (t) => {
  const { requests, lists } = setup(t, ['started.pdf', 'waiting.pdf']);
  const first = handleUpload();
  assert.equal(requests.length, 1);
  el.uploadCancel.onclick();
  await first;
  assert.match(el.uploadError.textContent, /접수 여부 미확인.*started\.pdf/);
  assert.match(el.uploadError.textContent, /전송 전 취소.*waiting\.pdf/);
  assert.match(el.uploadError.textContent, /목록/);
  assert.equal(lists.length, 1);
  assert.deepEqual(state.selectedFiles.map((file) => file.name), ['waiting.pdf']);
  const retry = handleUpload();
  assert.deepEqual(requests.map((request) => request.filename), ['started.pdf', 'waiting.pdf']);
  requests[1].end('load', 400);
  await retry;
  assert.deepEqual(state.selectedFiles.map((file) => file.name), ['waiting.pdf']);
  await new Promise(setImmediate);
});

for (const [event, status, body] of [
  ['abort'], ['timeout'], ['error'], ['load', 202, '{"job_id":'], ['load', 504],
]) {
  test(`uncertain upload cannot be immediately submitted again (${event} ${status || ''})`, async (t) => {
    const { requests, lists } = setup(t, ['ambiguous.pdf']);
    if (event === 'timeout') t.mock.timers.enable({ apis: ['setTimeout'] });
    const pending = handleUpload();
    if (event === 'abort') el.uploadCancel.onclick();
    else if (event === 'timeout') t.mock.timers.tick(UPLOAD_RESPONSE_TIMEOUT_MS);
    else requests[0].end(event, status, body);
    await pending;
    assert.match(el.uploadError.textContent, /접수 여부 미확인/);
    assert.doesNotMatch(el.uploadError.textContent, /업로드 취소/);
    assert.deepEqual(state.selectedFiles, []);
    assert.equal(el.uploadBtn.disabled, true);
    await handleUpload();
    assert.equal(requests.length, 1);
    assert.equal(lists.length, 1);
    await new Promise(setImmediate);
  });
}

/* ---------------- 서버가 잠시 받지 않을 때 ---------------- */

const flush = () => new Promise(setImmediate);
const detail = (text) => JSON.stringify({ detail: text });
const accepted = (id) => JSON.stringify({ job_id: id, status: 'queued' });
const names = (requests) => requests.map((request) => request.filename);

function waiting(t, filenames) {
  const context = setup(t, filenames);
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 1_800_000_000_000 });
  state.opening = { id: 'other' }; // 첫 성공 잡을 여는 흐름은 이 테스트의 관심사가 아니다
  el.uploadWait.hidden = true;
  return context;
}

for (const allowed of [true, false]) {
  test(`batch uploads and retries retain the original transfer choice (${allowed})`, async (t) => {
    const { requests } = waiting(t, ['first.pdf', 'second.pdf']);
    el.uploadExternalAllowed.checked = allowed;
    const pending = handleUpload();
    assert.equal(el.uploadExternalAllowed.disabled, true);
    requests[0].end('load', 429, detail('Busy'), '1');
    await flush();
    assert.equal(el.uploadExternalAllowed.disabled, true);
    // A script changing the control must not affect a retry or the remaining files.
    el.uploadExternalAllowed.checked = !allowed;
    t.mock.timers.tick(1000);
    await flush();
    requests[1].end('load', 202, accepted('job-a'));
    await flush();
    requests[2].end('load', 202, accepted('job-b'));
    await pending;
    assert.deepEqual(names(requests), ['first.pdf', 'first.pdf', 'second.pdf']);
    assert.deepEqual(requests.map((r) => r.externalAllowed), Array(3).fill(String(allowed)));
    assert.equal(el.uploadExternalAllowed.disabled, false);
  });
}

for (const [status, reason] of [
  [429, '업로드 요청이 너무 많습니다'],
  [503, '대기 중인 작업이 많아 지금은 접수할 수 없습니다'],
]) {
  test(`${status}이면 서버가 말한 시간만큼 기다렸다가 같은 파일부터 이어서 보낸다`, async (t) => {
    const { requests } = waiting(t, ['a.pdf', 'b.pdf', 'c.pdf']);
    const pending = handleUpload();
    requests[0].end('load', 202, accepted('job-a'));
    await flush();
    requests[1].end('load', status, detail(reason), '12');
    await flush();
    assert.equal(el.uploadWait.hidden, false);
    assert.match(el.uploadWait.textContent, new RegExp(`b\\.pdf.*${reason}`));
    assert.match(el.uploadBtn.textContent, /12초 후/);
    const announced = el.uploadWait.textContent;
    t.mock.timers.tick(1000);
    await flush();
    assert.match(el.uploadBtn.textContent, /11초 후/);
    assert.equal(el.uploadWait.textContent, announced, '매초 다시 읽히지 않는다');
    for (let i = 0; i < 10; i += 1) { t.mock.timers.tick(1000); await flush(); }
    assert.equal(requests.length, 2, '시간이 되기 전에는 보내지 않는다');
    t.mock.timers.tick(1000);
    await flush();
    assert.deepEqual(names(requests), ['a.pdf', 'b.pdf', 'b.pdf']);
    assert.equal(el.uploadWait.hidden, true);
    requests[2].end('load', 202, accepted('job-b'));
    await flush();
    requests[3].end('load', 202, accepted('job-c'));
    await pending;
    assert.deepEqual(names(requests), ['a.pdf', 'b.pdf', 'b.pdf', 'c.pdf']);
    assert.equal(el.uploadError.hidden, true);
    assert.deepEqual(state.selectedFiles, []);
    assert.match(el.toast.textContent, /3개 파일이 업로드/);
  });
}

test('기다리는 동안 취소하면 그 파일과 나머지가 선택에 남는다', async (t) => {
  const { requests } = waiting(t, ['a.pdf', 'b.pdf', 'c.pdf']);
  const pending = handleUpload();
  requests[0].end('load', 202, accepted('job-a'));
  await flush();
  requests[1].end('load', 429, detail('업로드 요청이 너무 많습니다'), '60');
  await flush();
  el.uploadCancel.onclick();
  await pending;
  t.mock.timers.tick(60_000);
  await flush();
  assert.equal(requests.length, 2);
  assert.deepEqual(state.selectedFiles.map((file) => file.name), ['b.pdf', 'c.pdf']);
  assert.doesNotMatch(el.uploadError.textContent, /접수 여부 미확인/);
  assert.match(el.uploadError.textContent, /전송 전 취소.*b\.pdf 외 1건/);
  assert.equal(el.uploadWait.hidden, true);
  assert.equal(el.uploadBtn.textContent, '변환 시작');
});

test('Retry-After가 없거나 터무니없어도 적당한 시간만 기다린다', async (t) => {
  const { requests } = waiting(t, ['a.pdf']);
  const pending = handleUpload();
  requests[0].end('load', 429, '');
  await flush();
  assert.match(el.uploadBtn.textContent, /30초 후/);
  assert.match(el.uploadWait.textContent, /a\.pdf — 서버가 지금은 업로드를 받지 않습니다\. 잠시 뒤/);
  t.mock.timers.tick(30_000);
  await flush();
  requests[1].end('load', 429, '', '999999');
  await flush();
  assert.match(el.uploadBtn.textContent, /300초 후/);
  el.uploadCancel.onclick();
  await pending;
});

test('Retry-After 없는 503은 기다려도 낫지 않는 설정 문제라 그 파일만 실패한다', async (t) => {
  const { requests } = waiting(t, ['a.pdf', 'b.pdf']);
  const pending = handleUpload();
  requests[0].end('load', 503, detail('작업을 접수할 수 없습니다'));
  await flush();
  assert.deepEqual(names(requests), ['a.pdf', 'b.pdf']);
  requests[1].end('load', 202, accepted('job-b'));
  await pending;
  assert.match(el.uploadError.textContent, /a\.pdf.*작업을 접수할 수 없습니다/);
  assert.deepEqual(state.selectedFiles.map((file) => file.name), ['a.pdf']);
});

test('저장 공간이 부족하면 나머지를 보내지 않고 서버의 안내를 보인다', async (t) => {
  const { requests } = waiting(t, ['a.pdf', 'b.pdf', 'c.pdf']);
  const pending = handleUpload();
  requests[0].end('load', 507, detail('저장 공간이 부족합니다. 오래된 작업을 삭제하세요.'));
  await pending;
  assert.equal(requests.length, 1);
  assert.match(el.uploadError.textContent, /저장 공간이 부족합니다\. 오래된 작업을 삭제하세요\./);
  assert.match(el.uploadError.textContent, /보내지 않음.*b\.pdf 외 1건/);
  assert.doesNotMatch(el.uploadError.textContent, /취소/);
  assert.deepEqual(state.selectedFiles.map((file) => file.name), ['a.pdf', 'b.pdf', 'c.pdf']);
});
