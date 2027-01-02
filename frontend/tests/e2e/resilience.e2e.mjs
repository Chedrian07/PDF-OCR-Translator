// Real isolated backend, deterministic OCR and Q&A. Delay individual HTTP
// responses in Chromium so these races don't depend on the server's speed.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer as createHttpServer } from 'node:http';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { checkLiveLayout } from './live-layout.mjs';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const scratch = mkdtempSync(path.join(tmpdir(), 'uocr-browser-'));
const server = createServer();
server.listen(0, '127.0.0.1');
await once(server, 'listening');
const port = String(server.address().port);
server.close();
await once(server, 'close');
const base = 'http://127.0.0.1:' + port;
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1187, height: 900 } });
page.setDefaultTimeout(12000);
const errors = [], deleted = [];
page.on('pageerror', (err) => errors.push(err.message));
page.on('request', (req) => {
  if (req.method() === 'DELETE') deleted.push(req.url());
});
let child;
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function start() {
  child = spawn(path.join(root, 'backend/.venv/bin/python'), [
    '-m', 'uvicorn', 'e2e_mock_app:app', '--app-dir', 'backend',
    '--host', '127.0.0.1', '--port', port, '--timeout-graceful-shutdown', '3',
  ], {
    cwd: root, stdio: 'ignore',
    env: {
      ...process.env, DISABLE_DOTENV: '1', OCR_TEST_MODE: '1', OCR_ENGINE: 'fake',
      OCR_DEVICE: 'cpu', PRELOAD_MODEL: '0', FAKE_DELAY: '0.01', DATA_DIR: scratch,
      ALLOWED_HOSTS: 'localhost,127.0.0.1', LLM_PROVIDER: 'openai-responses',
      LLM_OPENAI_API_KEY: '', LLM_LOCAL_OPENAI_BASE_URL: '', LLM_LOCAL_OPENAI_API_KEY: '',
      LLM_OPENROUTER_API_KEY: '', LLM_OPENROUTER_MODEL: '',
      OPENAI_BASE_URL: 'http://127.0.0.1:9', OPENAI_API_KEY: 'mock', OPENAI_MODEL: 'mock',
    },
  });
  for (let n = 0; n < 150; n += 1) {
    assert.equal(child.exitCode, null);
    try { if ((await fetch(base + '/api/health')).ok) return; } catch { /* cold start */ }
    await pause(100);
  }
  throw new Error('Backend did not become ready');
}

async function stop() {
  if (!child || child.exitCode != null || child.signalCode) return;
  child.kill('SIGTERM');
  const timer = setTimeout(() => child.kill('SIGKILL'), 10000);
  try { await once(child, 'exit'); } finally { clearTimeout(timer); }
}

async function upload(name) {
  const response = await page.request.post(base + '/api/jobs', {
    multipart: { file: { name, mimeType: 'application/pdf', buffer: readFileSync(
      path.join(root, 'benchmark_docs/unlimited2/en-mixed.pdf'),
    ) }, dpi: '100' },
  });
  assert.equal(response.status(), 202);
  const id = (await response.json()).job_id;
  for (let n = 0; n < 100; n += 1) {
    const detail = await (await page.request.get(base + '/api/jobs/' + id)).json();
    if (detail.status === 'done') return id;
    await pause(100);
  }
  throw new Error('Test upload did not finish');
}

function gate() {
  let release, mark;
  const wait = new Promise((resolve) => { release = resolve; });
  const ready = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('Expected browser request did not arrive')), 12000);
    mark = () => { clearTimeout(timer); resolve(); };
  });
  return { ready, release, hold: () => { mark(); return wait; } };
}

async function shown(id) {
  await page.waitForFunction((expected) => location.hash === '#' + expected &&
    !document.querySelector('#job-view').hidden &&
    document.getElementById('dl-md').getAttribute('href') === '/api/jobs/' + expected + '/markdown', id);
}

const select = (id) => page.locator('[data-job-id="' + id + '"] .ji-open').click();
const input = page.locator('#qa-input');

try {
  await start();
  const a = await upload('A.pdf'), b = await upload('B.pdf');
  await checkLiveLayout(browser, base, a);
  const first = base + '/api/jobs/' + a;
  const second = base + '/api/jobs/' + b;
  const alignment = gate();
  const figure = gate();
  await page.route(first + '/files/images/p0001_*', async (route) => {
    await figure.hold();
    await route.continue().catch(() => {});
  }, { times: 1 });
  const holdAlignment = async (route) => {
    await alignment.hold();
    await route.continue().catch(() => {});
  };
  // Keep interception enabled until both gated requests have been released.
  await page.route(first + '/viewer/pages*', holdAlignment);
  await page.goto(base + '/#' + a);
  await shown(a);
  await alignment.ready;
  await page.waitForFunction(() => document.querySelector('#reader-content')?.innerText.includes('FakeEngine'));
  // Exercise the 350 ms deferred src path while alignment is still pending.
  // Disable browser anchoring so only the reader can compensate for the image.
  await figure.ready;
  await page.click('#reader-sync');
  const readerOffset = () => page.evaluate(() => {
    const rail = document.getElementById('reader-content');
    const second = rail.querySelector('.reader-rail-page[data-page="2"]');
    return { top: second.getBoundingClientRect().top - rail.getBoundingClientRect().top, scroll: rail.scrollTop };
  });
  await page.evaluate(async () => {
    const { markReaderRailIndexDirty } = await import('/assets/js/reader-render.js');
    const rail = document.getElementById('reader-content');
    Object.assign(rail.style, { flex: '0 0 180px', height: '180px', minHeight: '0', overflowAnchor: 'none' });
    const second = rail.querySelector('.reader-rail-page[data-page="2"]');
    markReaderRailIndexDirty();
    rail.scrollTop += second.getBoundingClientRect().top - rail.getBoundingClientRect().top + 30;
    await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  });
  await page.waitForFunction(async () => (await import('/assets/js/state.js')).state.readerRailAnchor?.page === 2);
  const beforeImage = await readerOffset();
  figure.release();
  await page.waitForFunction(() => document.querySelector('#reader-content img')?.naturalHeight > 0);
  const afterImage = await readerOffset();
  assert(afterImage.scroll > beforeImage.scroll + 8, JSON.stringify({ beforeImage, afterImage }));
  assert(Math.abs(afterImage.top - beforeImage.top) <= 3, JSON.stringify({ beforeImage, afterImage }));
  await page.click('#reader-sync');
  await page.$eval('#reader-content', (rail) => rail.removeAttribute('style'));
  console.log('PASS delayed figure preserves the second page during alignment', { beforeImage, afterImage });
  alignment.release();
  await page.waitForSelector('#reader-content .reader-map-card');
  await page.unroute(first + '/viewer/pages*', holdAlignment);
  console.log('PASS text visible before alignment');

  for (const width of [390, 768, 1024, 1051, 1100, 1187, 1280, 1366, 1600]) {
    await page.setViewportSize({ width, height: 900 });
    const widths = await page.evaluate(() => ['html', '.main', '#production-viewer', '.reader-grid'].map((sel) => {
      const node = document.querySelector(sel);
      return node.scrollWidth - node.clientWidth;
    }));
    assert(widths.every((value) => value <= 1), JSON.stringify({ width, widths }));
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.click('#viewer-open');
  assert.equal(await page.locator('#viewer-navigation').isVisible(), false);
  await page.click('#viewer-toggle-nav');
  await page.click('[data-viewer-page="2"]');
  assert.equal(await page.locator('#viewer-navigation').isVisible(), false);
  await page.click('#viewer-close');
  await page.setViewportSize({ width: 1280, height: 900 });
  console.log('PASS nine viewport widths and mobile navigation');

  const lists = [];
  const trackList = (request) => {
    if (new URL(request.url()).pathname === '/api/jobs') lists.push(request.url());
  };
  page.on('request', trackList);
  await page.evaluate(async () => {
    Object.defineProperty(document, 'hidden', { configurable: true, value: true });
    document.dispatchEvent(new Event('visibilitychange'));
    const { pollJobs } = await import('/assets/js/jobs.js');
    await pollJobs();
    await pollJobs();
  });
  assert.deepEqual(lists, []);
  const resumed = page.waitForResponse((response) => new URL(response.url()).pathname === '/api/jobs');
  await page.evaluate(() => {
    delete document.hidden;
    document.dispatchEvent(new Event('visibilitychange'));
  });
  assert.equal((await resumed).status(), 200);
  page.off('request', trackList);
  console.log('PASS hidden tabs skip list polling and refresh on return');

  // Return real HTTP headers and a partial JSON body. A route held before
  // the headers would not exercise cancellation while reading res.text().
  let sentHeaders = false;
  const stalled = createHttpServer((_request, response) => {
    response.writeHead(200, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': base });
    response.write('{"job_id":');
    sentHeaders = true;
  });
  stalled.listen(0, '127.0.0.1');
  await once(stalled, 'listening');
  try {
    await page.route(second, (route) => route.continue({
      url: 'http://127.0.0.1:' + stalled.address().port + '/partial',
    }), { times: 1 });
    await page.evaluate(() => {
      const original = AbortSignal.timeout;
      window.restoreDeadline = () => { AbortSignal.timeout = original; };
      AbortSignal.timeout = (ms) => original.call(AbortSignal, ms === 20000 ? 800 : ms);
    });
    await select(b);
    await page.waitForSelector('#open-retry:visible');
    assert(sentHeaders);
    await shown(a);
    assert.equal(await page.textContent('#job-filename'), 'A.pdf');
  } finally {
    stalled.close();
    stalled.closeAllConnections();
    await page.evaluate(() => { window.restoreDeadline?.(); delete window.restoreDeadline; });
  }
  await page.click('#open-retry');
  await shown(b);
  await select(a);
  await shown(a);
  console.log('PASS a stalled JSON response body times out and retry opens the requested job');

  const delayed = gate();
  // Keep one interceptor through the canceled request and the three fixtures.
  // Removing the last one-shot route can disable interception just as the next
  // request starts, letting a real 200 response replace the malformed fixture.
  let delayedRequest;
  let detailFixture;
  const secondDetail = async (route) => {
    if (detailFixture) return route.fulfill(detailFixture);
    delayedRequest = route.request();
    await delayed.hold();
    await route.continue().catch(() => {});
  };
  await page.route(second, secondDetail);
  await select(b);
  await delayed.ready;
  assert(await page.locator('#open-status').isVisible());
  assert(await page.locator('#job-delete').isDisabled());
  assert(!(await page.locator('#dl-md').isVisible()));
  await page.evaluate(() => {
    document.getElementById('job-delete').click();
    document.getElementById('job-delete').click();
  });
  await select(a);
  delayed.release();
  await shown(a);
  for (const [status, body] of [[200, '{"job_id":'], [200, JSON.stringify({ job_id: a, status: 'done' })], [404, '{}']]) {
    detailFixture = { status, contentType: 'application/json', body };
    const received = page.waitForResponse((r) => r.url() === second && r.request() !== delayedRequest);
    await select(b);
    const response = await received;
    assert.equal(response.status(), status);
    assert.equal(await response.text(), body);
    if (status === 200) await page.waitForSelector('#open-retry:visible');
    else await page.waitForSelector('#open-status', { state: 'hidden' });
    await shown(a);
    assert.equal(await page.textContent('#job-filename'), 'A.pdf');
  }
  await page.unroute(second, secondDetail);
  assert.deepEqual(deleted, []);
  console.log('PASS delayed switch, A to B to A, malformed 200, mismatched ID and 404');

  await page.reload();
  await shown(a);
  await page.click('[data-tab="qa"]');
  await input.fill('Draft for A');
  await select(b);
  await shown(b);
  await page.click('[data-tab="qa"]');
  assert.equal(await input.inputValue(), '');
  await input.fill('Draft for B');
  await select(a);
  await shown(a);
  await page.click('[data-tab="qa"]');
  assert.equal(await input.inputValue(), 'Draft for A');
  await page.waitForFunction(() => !!document.getElementById('qa-provider').value);
  await page.route(first + '/qa', (route) => route.fulfill({
    status: 422, json: { detail: [{ type: 'string_too_long', loc: ['body', 'question'] }] },
  }), { times: 1 });
  await page.click('#qa-send');
  await page.waitForSelector('.qa-msg.error');
  assert.equal(await input.inputValue(), 'Draft for A');
  assert.match(await page.textContent('#qa-log'), /2,000/);
  const slowQuestion = gate();
  await page.route(first + '/qa', async (route) => {
    await slowQuestion.hold();
    await route.abort().catch(() => {});
  }, { times: 1 });
  await page.click('#qa-send');
  await slowQuestion.ready;
  await page.click('#qa-cancel');
  slowQuestion.release();
  await page.waitForFunction(() => document.getElementById('qa-input').value === 'Draft for A');
  await page.click('[data-tab="reader"]');
  await page.evaluate(async () => {
    const { state } = await import('/assets/js/state.js');
    state.readerSelection = '가'.repeat(2000);
    const button = document.getElementById('reader-explain');
    button.disabled = false;
    button.click();
  });
  assert.equal(await input.inputValue(), 'Draft for A');
  await input.fill('');
  await page.click('[data-tab="reader"]');
  await page.evaluate(() => document.getElementById('reader-explain').click());
  assert.equal((await input.inputValue()).length, 2000);
  const doc = (await (await fetch(first)).json()).document_id;
  const permission = await fetch(base + '/api/research/v1/documents/' + doc + '/policy');
  assert.equal(permission.status, 200);
  assert.equal((await permission.json()).external_allowed, true);
  const qa = page.waitForResponse((r) => r.url() === first + '/qa');
  await page.click('#qa-send');
  assert.equal((await qa).status(), 200);
  await page.waitForSelector('.qa-answer');
  console.log('PASS per-document drafts, error restoration and 2,000-character selection request');

  const slowUpload = gate();
  const accepted = [];
  let uploadStatus;
  await page.route(base + '/api/jobs', async (route) => {
    if (route.request().method() !== 'POST') { await route.continue(); return; }
    const response = await route.fetch();
    uploadStatus = response.status();
    accepted.push((await response.json()).job_id);
    await slowUpload.hold();
    await route.abort().catch(() => {});
  });
  // Chromium omits disk-backed file bytes from an intercepted multipart body.
  await page.setInputFiles('#file-input', {
    name: 'en-mixed.pdf', mimeType: 'application/pdf',
    buffer: readFileSync(path.join(root, 'benchmark_docs/unlimited2/en-mixed.pdf')),
  });
  await page.click('#upload-btn');
  await slowUpload.ready;
  await page.click('#upload-cancel');
  slowUpload.release();
  assert.equal(uploadStatus, 202);
  await page.waitForSelector('#upload-error:visible');
  assert.match(await page.textContent('#upload-error'), /접수 여부 미확인.*en-mixed\.pdf.*목록/);
  assert(await page.locator('#upload-btn').isDisabled());
  await page.waitForSelector('[data-job-id="' + accepted[0] + '"]');
  await page.evaluate(async () => (await import('/assets/js/upload.js')).handleUpload());
  assert.equal(accepted.length, 1);
  await page.unroute(base + '/api/jobs');
  console.log('PASS upload accepted before abort is listed and excluded from resubmission');

  for (const canceled of [false, true]) {
    const last_success = { run_id: 'broken' };
    await page.route(first + '/translate', (route) => route.fulfill({
      status: 202, json: { job_id: a, status: 'running', run_id: 'retry', last_success },
    }), { times: 1 });
    await page.route(first + '/translate/events*', (route) => route.fulfill({
      contentType: 'text/event-stream',
      body: 'event: error\ndata: ' + JSON.stringify({ canceled, run_id: 'retry', message: 'failed' }) + '\n\n',
    }), { times: 1 });
    await page.route(first + '/translate/state*', (route) => route.fulfill({
      json: { status: canceled ? 'canceled' : 'error', lang: 'ko', run_id: 'retry',
        last_success, needs_repair: true, error: 'failed' },
    }), { times: 1 });
    const checked = page.waitForResponse((res) => res.url().startsWith(first + '/translate/state'));
    await page.click('#translate-btn');
    await checked;
    await page.waitForSelector('#translate-btn:enabled:visible');
    for (const link of ['#dl-doc-ko', '#dl-pdf', '#viewer-dl-pdf']) {
      assert(!(await page.locator(link).isVisible()));
      assert.equal(await page.getAttribute(link, 'href'), null);
    }
  }
  console.log('PASS SSE error and cancellation recheck a damaged translation before offering downloads');

  await page.route(first + '/translate/state*', (route) => route.fulfill({
    json: { status: 'done', lang: 'ko', total: 0, no_targets: true, no_target_reason: '이미 한국어인 문서입니다.' },
  }), { times: 1 });
  await page.reload();
  await shown(a);
  await page.waitForFunction(() => document.getElementById('translate-summary').textContent.includes('대상 0개'));
  assert.match(await page.textContent('#translate-summary'), /이미 한국어/);
  assert(!(await page.locator('#lang-toggle').isVisible()));
  assert.equal(await page.getAttribute('#dl-md', 'href'), '/api/jobs/' + a + '/markdown');
  console.log('PASS zero translation targets keep the source view and show a reason');

  await page.route('**/translate/state*', (route) => route.fulfill({ json: { status: 'done', lang: 'ko' } }));
  const slowPdf = gate();
  await page.route(first + '/pdf?*', async (route) => {
    await slowPdf.hold();
    await route.fulfill({ contentType: 'application/pdf', body: '%PDF-1.4\n' }).catch(() => {});
  });
  await page.route(second + '/pdf?*', (route) => route.fulfill({ contentType: 'application/pdf', body: '%PDF-1.4\n' }));
  await page.reload();
  await shown(a);
  await page.click('#dl-pdf');
  await slowPdf.ready;
  await select(b);
  await shown(b);
  await page.waitForSelector('#dl-pdf:visible');
  assert.equal(await page.getAttribute('#dl-pdf', 'aria-busy'), null);
  assert.doesNotMatch(await page.textContent('#dl-pdf'), /준비 중/);
  const downloaded = page.waitForEvent('download');
  await page.click('#dl-pdf');
  assert.equal((await downloaded).suggestedFilename(), 'B.ko.pdf');
  await select(a);
  await page.click('#pdf-cancel');
  slowPdf.release();
  await page.waitForSelector('#pdf-cancel', { state: 'hidden' });
  console.log('PASS independent PDF progress and cancellation');

  await page.click('#job-delete');
  assert.match(await page.textContent('#job-delete'), /A\.pdf/);
  await page.click('#job-delete');
  await page.waitForSelector('#empty-state:visible');
  assert.deepEqual(deleted, [first]);
  await page.goto('about:blank');
  await stop();
  await start();
  assert.equal((await page.request.get(first)).status(), 404);
  assert.equal((await page.request.get(base + '/api/jobs/' + accepted[0])).status(), 200);
  await page.goto(base + '/#' + b);
  await shown(b);
  assert.equal(await page.textContent('#job-filename'), 'B.pdf');
  assert.deepEqual(errors, []);
  console.log('PASS restart restores the surviving documents including the interrupted upload');

  // 긴 파일명은 좁은 화면을 옆으로 넓히지 않고, 주의 목록의 쪽 링크는 그 쪽으로 옮긴다
  await page.setViewportSize({ width: 390, height: 844 });
  const long = await upload('Vaswani et al. - 2017 - Attention Is All You Need (NeurIPS camera-ready).pdf');
  await page.route(base + '/api/jobs/' + long, async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...await response.json(), warnings: ['2페이지: 확인 필요'] } });
  });
  await page.goto(base + '/#' + long);
  await shown(long);
  await page.waitForSelector('[data-job-id="' + long + '"]');
  const width = () => page.evaluate(() => document.documentElement.scrollWidth);
  assert.equal(await width(), 390);
  await page.waitForSelector('.reader-rail-page');
  await page.click('#job-warnings-chip');
  await page.click('.warning-page-link');
  await page.waitForFunction(() => document.getElementById('reader-page').value === '2'
    && document.getElementById('reader-page-pane').scrollTop > 100);
  await page.waitForTimeout(1500); // 부드러운 이동이 끝난 뒤에도 그 쪽이다
  assert.equal(await page.inputValue('#reader-page'), '2');
  assert.equal(await width(), 390);
  assert.deepEqual(errors, []);
  console.log('PASS long file name at 390 px and page link of a warning');

  // A long status message must leave both header controls and the upload choice reachable.
  await page.route(base + '/api/health', async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...await response.json(),
      storage: { low: true, free_bytes: 500 * 1024 * 1024 } } });
  });
  await page.goto(base);
  await page.waitForSelector('#health-badges [data-badge="storage"]');
  for (const viewport of [320, 360, 390]) {
    await page.setViewportSize({ width: viewport, height: 844 });
    assert.equal(await width(), viewport);
    for (const key of ['#theme-toggle', '#library-open', '#upload-external-allowed']) {
      const box = await page.locator(key).boundingBox();
      assert(box && box.x >= 0 && box.x + box.width <= viewport, key);
    }
  }
  const choice = page.locator('#upload-external-allowed');
  assert(await choice.isChecked());
  await choice.press('Space');
  assert(!(await choice.isChecked()));
  assert.deepEqual(errors, []);
  console.log('PASS mobile upload controls remain accessible with a storage warning');
} finally {
  await browser.close();
  await stop();
  rmSync(scratch, { recursive: true, force: true });
}
