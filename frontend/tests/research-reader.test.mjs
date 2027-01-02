import { test } from 'node:test';
import assert from 'node:assert/strict';
import { layoutMode } from '../js/reader-layout.js';
import { parsePages, selectedModel } from '../js/research-panel.js';
import { ProgressWriter } from '../js/reading-progress.js';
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

test('Reader exit drains the newest pending move after a delayed save', async () => {
  const doc = { document_id: 'doc', revision_id: 'v1', position: { version: 0 } };
  const requests = [];
  let release;
  const writer = new ProgressWriter(doc, assert.fail, async (path, method, data) => {
    assert.equal(path, '/documents/doc/position');
    assert.equal(method, 'PUT');
    requests.push(data);
    if (requests.length === 1) await new Promise(resolve => { release = resolve; });
    return { ...data, version: data.version + 1 };
  });
  writer.move({ page: 2, fraction: .2 });
  const saving = writer.flush();
  writer.move({ page: 5, fraction: .3 });
  writer.move({ page: 7, fraction: .1 });
  await writer.flush();
  assert.equal(requests.length, 1);
  release();
  await saving;
  assert.deepEqual(requests.map(r => [r.page, r.version]), [[2, 0], [7, 1]]);
  assert.equal(doc.position.version, 2);
  writer.move({ page: 7, fraction: .1001 });
  await writer.flush();
  assert.equal(requests.length, 2);
});

test('Reader position cannot overwrite another reader or cross a revision change', async () => {
  const doc = { document_id: 'doc', revision_id: 'v1', position: { version: 1 } };
  const latest = { version: 3, page: 4, fraction: .4, revision_id: 'v1' };
  let writes = 0;
  const writer = new ProgressWriter(doc, assert.fail, async () => {
    writes++;
    throw Object.assign(Error('conflict'), { status: 409, detail: latest });
  });
  writer.move({ page: 8, fraction: .35 });
  await writer.flush();
  assert.deepEqual(doc.position, latest);
  writer.move({ page: 9, fraction: .25 });
  doc.revision_id = 'v2';
  await writer.flush();
  assert.equal(writes, 1);
  assert.equal(doc.position.page, 4);
});

test('Reopen keeps the current line until a newer server position arrives or resume is explicit', async () => {
  const doc = { document_id: 'one', revision_id: 'v1', position: { revision_id: 'v1', page: 3, fraction: .47, version: 1 } };
  const writer = new ProgressWriter(doc, assert.fail, async (_url, _method, position) => ({
    ...position, version: position.version + 1,
  }));
  assert.equal(writer.shouldResume(), true);
  assert.equal(writer.shouldResume(), false);
  writer.move({ page: 4, fraction: .49 });
  await writer.flush();
  assert.equal(writer.shouldResume(), false);
  assert.equal(writer.shouldResume(true), true);
  doc.position = { ...doc.position, version: doc.position.version + 1, page: 5 };
  assert.equal(writer.shouldResume(), true);
  assert.equal(writer.shouldResume(), false);
  doc.revision_id = 'v2';
  assert.equal(writer.shouldResume(true), false);
});
