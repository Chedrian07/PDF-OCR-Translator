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
    send(form) { this.filename = form.get('file').name; requests.push(this); }
    abort() { this.end('abort'); }
    end(type, status = 0, body = '') {
      this.status = status;
      this.responseText = body;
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
