import { test } from 'node:test';
import assert from 'node:assert/strict';
import { layoutMode } from '../js/reader-layout.js';
import { parsePages, selectedModel } from '../js/research-panel.js';
import { pageRanges, reviewOptions } from '../js/research-answers.js';
import { api, pathFor, version } from '../js/library.js';

test('Reader modes use available width and height without altering desktop preferences', () => {
  for (const width of [390, 768, 900]) assert.equal(layoutMode(width, 768, 'right'), 'sheet');
  for (const width of [901, 1024, 1051, 1100, 1187, 1199]) assert.equal(layoutMode(width, 768, 'left'), 'bottom');
  for (const width of [1200, 1280, 1366, 1600]) assert.equal(layoutMode(width, 768, 'left'), 'left');
  assert.equal(layoutMode(1100, 487, 'right'), 'sheet');
  assert.equal(layoutMode(1200, 488, 'bottom'), 'bottom');
});

test('Analysis scope accepts only bounded physical pages and deduplicates ranges', () => {
  assert.deepEqual(parsePages('1, 5-7, 6, 7', 18), [1, 5, 6, 7]);
  for (const bad of ['', '0', '4,,5', '9-7', '-1', '1,19', '2.5', '1-9999999999999']) {
    assert.throws(() => parsePages(bad, 18));
  }
});

test('Per-feature choices preserve the entire model ID and never change a different feature', () => {
  const prefs = { verifyModel: 'local-openai/lab/vision', summaryModel: 'openai-chat/model' };
  assert.deepEqual(selectedModel(prefs, 'verify', 'ollama', 'base'), { provider: 'local-openai', model: 'lab/vision' });
  assert.deepEqual(selectedModel(prefs, 'summary', 'ollama', 'base'), { provider: 'openai-chat', model: 'model' });
  assert.deepEqual(selectedModel(prefs, 'chat', 'ollama', 'base'), { provider: 'ollama', model: 'base' });
});

test('Record conflict exposes latest body without retrying a stale edit', async t => {
  const latest = { version: 4, body_md: 'latest' };
  const request = t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/research/v1/documents/doc_a/records/note');
    assert.equal(options.headers['If-Match'], '3');
    assert.equal(options.cache, 'no-store');
    return new Response(JSON.stringify({ detail: latest }), { status: 409 });
  });
  const doc = { document_id: 'doc_a', job_id: 'j_1' };
  await assert.rejects(api(pathFor(doc) + '/records/note', 'PATCH', { body_md: 'draft' }, version({ version: 3 })),
    err => err.status === 409 && err.detail.body_md === 'latest');
  assert.equal(request.mock.calls.length, 1);
});

test('Verification requires a different available model with permission for the same evidence', () => {
  const catalog = { providers: [
    { id: 'ollama', label: 'Local', available: true, remote: false, models: ['same', 'text', 'lab/vision'],
      capabilities: { 'lab/vision': { vision: true } } },
    { id: 'openai-chat', label: 'Remote', available: true, remote: true, models: ['same', 'image'],
      capabilities: { same: { vision: true }, image: { vision: true } } },
    { id: 'local-openai', label: 'Down', available: false, models: ['unavailable'] },
  ] };
  const local = { 'ollama/lab/vision': 'Local · lab/vision' };
  assert.deepEqual(reviewOptions(catalog, 'same', true, false), local);
  assert.deepEqual(reviewOptions(catalog, 'same', false, false), { 'ollama/text': 'Local · text', ...local });
  assert.deepEqual(reviewOptions(catalog, 'same', true, true), { ...local, 'openai-chat/image': 'Remote · image' });
  assert.deepEqual(reviewOptions(undefined, 'same', true, false), {});
});

test('Long document ranges show holes without changing the model input order', () => {
  const pages = Array.from({ length: 100 }, (_, i) => i + 1).filter(n => ![8, 84].includes(n));
  assert.equal(pageRanges(pages.reverse()), '1–7, 9–83, 85–100');
  assert.equal(pages[0], 100);
  assert.equal(pageRanges([]), '');
  assert.equal(pageRanges([1, 1, 8, 84]), '1, 8, 84');
});
