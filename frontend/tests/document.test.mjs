import { test } from 'node:test';
import assert from 'node:assert/strict';

import { apiGet, checkedJob, uploadWithProgress } from '../js/api.js';
import { captureView, currentView, resetViewRequests } from '../js/document.js';
import { state } from '../js/state.js';
import { selectionQuestion } from '../js/qa.js';
import { translateKeptSummary } from '../js/core.js';

const id = 'j_123456789abc';
const job = {
  job_id: id, status: 'done', filename: 'file.pdf',
  result: { markdown_url: `/api/jobs/${id}/markdown`, archive_url: `/api/jobs/${id}/archive` },
};

test('only a complete detail for the requested document may become active', () => {
  assert.equal(checkedJob(job, id), job);
  for (const invalid of [
    null, [], {}, { job_id: id, status: 'done' }, { ...job, job_id: 'other' },
    { ...job, result: { ...job.result, original_archive_url: '/api/jobs/other/archive' } },
    { ...job, result: { ...job.result, pages: ['https://example.test/p.png'] } },
  ]) assert.throws(() => checkedJob(invalid, id));
});

test('a truncated HTTP 200 JSON response rejects', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => new Response('{"status":"done"'));
  await assert.rejects(apiGet('/api/jobs/' + id));
});

test('a deadline covers stalled response bodies', async (t) => {
  const keepAlive = setInterval(() => {}, 1000);
  t.after(() => clearInterval(keepAlive));
  t.mock.method(globalThis, 'fetch', async (_url, { signal }) => ({
    ok: true, text: () => new Promise((_, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason));
    }),
  }));
  await assert.rejects(apiGet('/api/jobs/' + id, { timeoutMs: 20 }), { name: 'TimeoutError' });
});

test('a view generation cannot be reused after a language round trip', () => {
  state.currentJobId = id;
  state.currentLang = 'orig';
  resetViewRequests();
  const a = captureView();
  assert(currentView(a));
  resetViewRequests();
  state.currentLang = 'ko';
  resetViewRequests();
  state.currentLang = 'orig';
  assert(a.signal.aborted);
  assert(!currentView(a));
});

for (const length of [1973, 1974, 2000]) {
  test(`selection explanation includes its prefix inside the 2,000 character limit (${length})`, () => {
    const prompt = selectionQuestion('가'.repeat(length));
    assert(prompt.startsWith('다음 선택 문장'));
    assert(prompt.length <= 2000);
    assert(prompt.endsWith('가'));
    assert(!/[\uD800-\uDBFF]$/.test(selectionQuestion('😀'.repeat(length))));
  });
}

test('zero target summary never claims that everything was translated', () => {
  const summary = translateKeptSummary({ total: 0, no_targets: true, no_target_reason: '이미 한국어입니다.' });
  assert.match(summary.text, /0개/);
  assert.equal(summary.detail, '이미 한국어입니다.');
});

test('XHR upload supports cancellation and a bounded response time', async (t) => {
  const old = globalThis.XMLHttpRequest;
  t.after(() => { globalThis.XMLHttpRequest = old; });
  let active;
  globalThis.XMLHttpRequest = class extends EventTarget {
    open() {}
    send() { active = this; }
    abort() { this.dispatchEvent(new Event('abort')); }
  };
  const controller = new AbortController();
  const first = uploadWithProgress('/api/jobs', {}, () => {}, controller.signal);
  assert(active.timeout > 0);
  controller.abort();
  await assert.rejects(first, /aborted/);
  const second = uploadWithProgress('/api/jobs', {}, () => {});
  active.dispatchEvent(new Event('timeout'));
  await assert.rejects(second, { name: 'TimeoutError' });
});
