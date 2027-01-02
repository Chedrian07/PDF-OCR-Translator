// Isolated synthetic PDF. Remote mode requires both --live and --configured-provider.
import { createHash, randomBytes } from 'node:crypto';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, firefox, webkit } from 'playwright';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const browserName = process.argv.find(arg => arg.startsWith('--browser='))?.slice(10) || 'chromium';
const browsers = { chromium, firefox, webkit };
assert(Object.hasOwn(browsers, browserName), 'Select chromium, firefox or webkit');
const live = process.argv.includes('--live');
const configured = live && process.argv.includes('--configured-provider');
const cuda = process.argv.includes('--cuda-ocr');
assert(!cuda || !configured, 'The configured-provider fixture requires synthetic CPU OCR');
if (cuda) assert(process.env.OCR_SIDECAR_URL, 'Set OCR_SIDECAR_URL to the ready local CUDA service');
const token = randomBytes(32).toString('hex');
const headers = configured ? { 'x-research-fixture': token } : {};
const request = (url, options = {}) => {
  assert.equal(new URL(url).origin, base);
  return fetch(url, { ...options, headers, redirect: 'error' });
};
if (live && !configured) {
  assert(process.env.LLM_LOCAL_OPENAI_MODEL && process.env.LLM_LOCAL_OPENAI_BASE_URL,
    'Set LLM_LOCAL_OPENAI_BASE_URL and LLM_LOCAL_OPENAI_MODEL for local inference');
}
const scratch = mkdtempSync(path.join(tmpdir(), 'research-browser-'));
const listener = createServer();
listener.listen(0, '127.0.0.1');
await once(listener, 'listening');
const port = String(listener.address().port);
listener.close();
await once(listener, 'close');
const base = 'http://127.0.0.1:' + port;
const child = spawn(path.join(root, 'backend/.venv/bin/python'), [
  '-m', 'uvicorn', ...(configured ? ['e2e_research_app:create_research_fixture', '--factory'] :
    [live ? 'app.main:app' : 'e2e_mock_app:app']), '--app-dir', 'backend',
  '--host', '127.0.0.1', '--port', port, '--timeout-graceful-shutdown', '3',
], {
  cwd: root, stdio: 'ignore',
  env: {
    ...process.env, DISABLE_DOTENV: '1', OCR_TEST_MODE: '1', OCR_ENGINE: cuda ? 'unlimited2' : 'fake',
    OCR_DEVICE: cuda ? 'cuda' : 'cpu', PRELOAD_MODEL: '0', FAKE_DELAY: '0', DATA_DIR: scratch,
    OCR_SIDECAR_URL: cuda ? process.env.OCR_SIDECAR_URL : '',
    E2E_RESEARCH_TOKEN: token,
    ALLOWED_HOSTS: 'localhost,127.0.0.1', LLM_PROVIDER: configured ? 'openai-chat' : live ? 'local-openai' : 'openai-responses',
    LLM_LOCAL_OPENAI_BASE_URL: live && !configured ? process.env.LLM_LOCAL_OPENAI_BASE_URL : '',
    LLM_OPENAI_API_KEY: '', LLM_OPENROUTER_API_KEY: '', LLM_OPENROUTER_MODEL: '',
    LLM_LOCAL_OPENAI_API_KEY: live && !configured ? process.env.LLM_LOCAL_OPENAI_API_KEY : '',
    RESEARCH_MODELS: live ? (configured ? '' : process.env.RESEARCH_MODELS) :
      JSON.stringify({ 'openai-responses/mock-responses': { vision: true } }),
    OLLAMA_BASE_URL: 'http://127.0.0.1:9',
    OPENAI_BASE_URL: 'http://127.0.0.1:9', OPENAI_API_KEY: '', OPENAI_MODEL: '',
  },
});
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
let browser;
try {
  for (let n = 0; n < 200; n++) {
    assert.equal(child.exitCode, null);
    try { if ((await request(base + '/api/health')).ok) break; } catch { /* startup */ }
    await wait(100);
  }
  const form = new FormData();
  const sample = readFileSync(path.join(root, 'sample/sample.pdf'));
  assert.equal(createHash('sha256').update(sample).digest('hex'), '54a40a8c42a0b0cd3640a6fd7fac041935a31e990b56881fb77cf6e86bc2624c');
  form.append('file', new Blob([sample], { type: 'application/pdf' }), 'paper.pdf');
  const upload = await request(base + '/api/jobs', { method: 'POST', body: form });
  assert.equal(upload.status, 202);
  const jid = (await upload.json()).job_id;
  async function completed(id) {
    const deadline = Date.now() + (cuda ? 180000 : 30000);
    while (Date.now() < deadline) {
      const response = await request(base + '/api/jobs/' + id);
      assert.equal(response.status, 200);
      const job = await response.json();
      if (job.status === 'done') return job;
      assert(!['error', 'canceled'].includes(job.status), 'OCR must complete successfully');
      await wait(100);
    }
    assert.fail('Timed out waiting for OCR results');
  }
  const job = await completed(jid);
  if (cuda) {
    const health = await (await request(base + '/api/health')).json();
    assert.equal(health.engine, 'unlimited2');
    assert.equal(health.provider, 'sglang');
    assert.equal(health.device, 'cuda');
    assert.equal(health.model_loaded, true);
    console.log('PASS real CUDA OCR through SGLang');
  }
  const doc = base + '/api/research/v1/documents/' + job.document_id;
  const errors = [];
  browser = await browsers[browserName].launch(browserName === 'chromium' ? { args: ['--disable-gpu'] } : {});
  console.log('Browser ' + browserName + ' ' + browser.version());
  async function reader() {
    const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
    page.setDefaultTimeout(live ? 180000 : 12000);
    if (configured) await page.route('**/*', route => {
      const req = route.request();
      if (new URL(req.url()).origin !== base) return route.abort();
      return route.continue({ headers: { ...req.headers(), ...headers } });
    });
    page.on('pageerror', err => errors.push(err.message));
    page.on('response', r => { if (r.status() >= 400) errors.push([r.status(), new URL(r.url()).pathname]); });
    await page.goto(base + '/#' + jid);
    await page.click('#viewer-open');
    await page.waitForSelector('#research-output :is(h3,article)');
    await page.waitForFunction(() => document.querySelector('#qa-model').value);
    return page;
  }
  const page = await reader();
  assert.equal(await page.locator('#qa-form').count(), 1);
  assert.equal(await page.locator('#research-policy').textContent(), '외부 전송 허용');
  assert.deepEqual(await (await request(doc + '/policy')).json(), { external_allowed: true, policy_version: 1 });
  await page.fill('#qa-input', '첫 쪽에서 무엇을 설명하나요?');
  await page.locator('#reader-content .reader-map-target').first().evaluate(node => {
    const range = document.createRange();
    range.selectNodeContents(node);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    node.dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));
    // An alignment or resize pass can fire a late scroll with the same selection in view.
    document.getElementById('reader-content').dispatchEvent(new Event('scroll'));
  });
  assert(await page.isVisible('#selection-menu'), 'A layout scroll must preserve the visible selection');
  await page.click('#selection-menu [data-action="chat"]');
  await page.selectOption('#reader-layout', 'left');
  assert.equal(await page.inputValue('#qa-input'), '첫 쪽에서 무엇을 설명하나요?');
  assert.match(await page.textContent('#research-attachment'), /1쪽/);
  if (!live || configured) {
    page.once('dialog', dialog => dialog.accept());
    await page.click('#research-policy');
    await page.waitForFunction(() => document.querySelector('#research-policy').textContent.includes('차단'));
    await page.click('#qa-send');
    assert.match(await page.textContent('#research-status'), /차단/);
    assert.equal((await (await request(doc + '/results')).json()).items.length, 0);
    page.once('dialog', dialog => dialog.accept());
    await page.click('#research-policy');
    await page.waitForFunction(() => document.querySelector('#research-policy').textContent.includes('허용'));
  }
  await page.selectOption('#analysis-scope', 'pages');
  await page.fill('#analysis-pages', '1');
  await page.click('#qa-send');
  await page.waitForSelector('#research-output article.answer');
  const latest = (await (await request(doc + '/results')).json()).items[0];
  assert.equal(latest.state, 'succeeded');
  if (configured) {
    assert(['openai-chat', 'openrouter'].includes(latest.provider));
    assert.equal(latest.provider, await page.inputValue('#qa-provider'));
    console.log('PASS configured ' + latest.provider + ' single-model selection');
  }
  assert.deepEqual(latest.coverage.used_pages, [1]);
  assert(latest.result.answer);
  if (!live || configured) {
    await page.click('.citations button');
    await page.click('#return-reading');
  }
  await page.getByRole('button', { name: '답변 저장' }).click();
  await page.waitForSelector('#toast:not([hidden])');
  console.log('PASS selection, one shared form, draft, document consent and scoped answer');
  const second = await reader();
  await second.click('[data-section="records"]');
  await second.waitForSelector('#research-output article');
  assert.match(await second.textContent('#research-output'), /첫 쪽에서/);
  assert.equal(await second.locator('.reader-grid').getAttribute('data-mode'), 'right');
  assert.equal(await page.locator('.reader-grid').getAttribute('data-mode'), 'left');
  await second.fill('#research-output textarea', '## Shared memo\n\n$E = mc^2$');
  await second.getByRole('button', { name: '저장', exact: true }).click();
  await second.locator('#research-output [role="status"]').filter({ hasText: '공용 노트에 저장했습니다.' }).waitFor();
  assert((await (await request(doc + '/export?format=md')).text()).includes('Shared memo'));
  console.log('PASS two independent contexts, shared evidence and Markdown export');
  if (!live) {
    const runs = [];
    page.on('request', r => {
      if (r.url() === doc + '/runs' && r.method() === 'POST') runs.push(r.postDataJSON());
    });
    await page.fill('#qa-input', '기존 초안');
    await page.click('.follow-ups summary');
    await page.click('.follow-ups button');
    const draft = '기존 초안\nHow was OCR evaluated?';
    assert.equal(await page.inputValue('#qa-input'), draft);
    await page.click('.verify-options summary');
    const picker = page.getByLabel('검증 모델', { exact: true });
    const submit = page.getByRole('button', { name: '검증 요청' });
    await picker.waitFor();
    assert(await submit.isDisabled());
    assert.deepEqual(await picker.locator('option').evaluateAll(nodes => nodes.map(n => n.value)),
      ['', 'openai-responses/mock-review']);
    await picker.selectOption('openai-responses/mock-review');
    page.once('dialog', dialog => dialog.dismiss());
    await submit.click();
    assert.equal(runs.length, 0);
    page.once('dialog', dialog => dialog.accept());
    await submit.click();
    await page.waitForSelector('.verification-summary [data-verdict="agree"]');
    assert(await page.locator('.verification-summary').evaluate(node => {
      const panel = document.querySelector('#research-output').getBoundingClientRect();
      const title = node.querySelector('summary').getBoundingClientRect();
      return title.top >= panel.top - 1 && title.bottom <= panel.bottom + 1;
    }), 'The top of a new review must be visible');
    assert.equal(runs.length, 1);
    assert.equal(runs[0].result_id, latest.run_id);
    assert.equal(runs[0].selection, null);
    assert.equal(runs[0].model, 'mock-review');
    assert.deepEqual(runs[0].scope, { mode: 'pages', pages: [1] });
    assert.equal(await page.locator('#research-output .answer').count(), 2);
    assert.equal(await page.inputValue('#qa-input'), draft);
    const saved = (await (await request(doc + '/results')).json()).items;
    assert.deepEqual(saved.find(r => r.run_id === latest.run_id).result, latest.result);
    assert.equal(saved[0].result.comparison.run_id, latest.run_id);
    const shots = path.join(root, 'frontend/tests/e2e/shots', browserName === 'chromium' ? '' : browserName);
    mkdirSync(shots, { recursive: true });
    await page.screenshot({ path: path.join(shots, 'research-review.png') });
    console.log('PASS explicit second model, canceled consent, original answer and unsent draft');
    await page.click('[data-section="analysis"]');
    await page.getByRole('button', { name: '용어 사전 생성' }).click();
    const first = page.getByRole('button', { name: '범위 내 첫 등장 · 1쪽' });
    await first.waitFor();
    assert.match(await page.textContent('#research-output'), /무제한 문자 인식/);
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForSelector('.reader-grid[data-mode="sheet"]');
    const position = page.waitForResponse(r => r.url() === doc + '/position' && r.request().method() === 'PUT');
    await page.click('#reader-next');
    assert.equal((await (await position).json()).page, 2);
    if (await page.isHidden('#assistant')) await page.click('#toggle-ai');
    await first.click();
    assert(await page.isHidden('#assistant'));
    assert.equal(await page.inputValue('#reader-page'), '1');
    assert.equal(new URL(page.url()).searchParams.get('page'), '2');
    await page.click('#return-reading');
    await first.waitFor();
    await page.waitForFunction(() =>
      document.activeElement.matches('button') && document.activeElement.textContent === '범위 내 첫 등장 · 1쪽');
    assert.equal(await page.inputValue('#reader-page'), '2');
    assert.equal(await page.inputValue('#qa-input'), draft);
    await page.setViewportSize({ width: 1366, height: 768 });
    await page.waitForSelector('.reader-grid[data-mode="left"]');
    console.log('PASS mobile glossary jump, reading position, assistant focus and URL restoration');
    await page.click('[data-section="records"]');
    for (const tab of [page, second]) {
      const item = tab.locator('#research-output article').filter({ hasText: 'Shared memo' });
      await item.getByRole('button', { name: '편집' }).click();
    }
    await page.fill('#research-output textarea', 'Newer version');
    await second.fill('#research-output textarea', 'Concurrent draft');
    await page.getByRole('button', { name: '저장', exact: true }).click();
    await page.locator('#research-output [role="status"]').filter({ hasText: '공용 노트에 저장했습니다.' }).waitFor();
    const collision = second.waitForResponse(r => r.request().method() === 'PATCH' && r.status() === 409);
    await second.getByRole('button', { name: '저장', exact: true }).click();
    const response = await collision;
    await second.locator('#research-output [role="status"]').filter({ hasText: 'Newer version' }).waitFor();
    assert.equal(await second.inputValue('#research-output textarea'), 'Concurrent draft');
    assert.deepEqual(errors.pop(), [409, new URL(response.url()).pathname]);
    await second.getByRole('button', { name: '새 노트로 저장', exact: true }).click();
    await second.locator('#research-output article').filter({ hasText: 'Concurrent draft' }).waitFor();
    assert((await (await request(doc + '/export?format=csv')).text()).includes('Newer version'));
    console.log('PASS concurrent edit conflict preserves the draft and the latest shared version');
    await page.click('[data-section="quiz"]');
    await page.getByRole('button', { name: '문제 생성' }).click();
    await page.waitForSelector('#research-output article:nth-of-type(5)');
    assert(!(await page.textContent('#research-output')).includes('The heading is the title.'));
    for (let i = 0; i < 5; i++) {
      const question = page.locator('#research-output article').nth(i);
      await question.locator('button').nth(i === 0 ? 0 : 1).click();
      await question.locator('p').waitFor();
    }
    assert.match(await page.textContent('#research-output h3'), /4 \/ 5/);
    console.log('PASS locked explanations and 4/5 grade');
    await second.click('[data-section="quiz"]');
    await second.locator('.quiz-history button').filter({ hasText: '채점 확인' }).click();
    await second.locator('.quiz-body h3').filter({ hasText: '4 / 5' }).waitFor();
    await second.getByRole('button', { name: '오답 복습' }).click();
    assert.equal(await second.locator('.quiz-body article').count(), 1);
    await second.screenshot({ path: path.join(shots, 'research-quiz-review.png') });
    await second.getByRole('button', { name: '다시 풀기' }).click();
    await second.locator('.quiz-body h3').filter({ hasText: '0 / 5' }).waitFor();
    assert.equal(await second.locator('.quiz-body article').count(), 5);
    assert.equal(await second.locator('.quiz-result').count(), 0);
    assert(!(await second.textContent('.quiz-body')).includes('The heading is the title.'));
    await second.locator('.quiz-body article').first().locator('summary').click();
    await second.getByText('Look at page one', { exact: false }).first().waitFor();
    await second.locator('.quiz-body article').first().locator('button').nth(1).click();
    await second.locator('.quiz-body .quiz-result').waitFor();
    await page.click('[data-section="records"]');
    await page.click('[data-section="quiz"]');
    await page.locator('.quiz-history button').filter({ hasText: '이어 풀기' }).click();
    await page.locator('.quiz-body h3').filter({ hasText: '1 / 5' }).waitFor();
    assert.equal(await page.locator('.quiz-body .quiz-result').count(), 1);
    assert.equal(await page.locator('.quiz-history button').count(), 2);
    console.log('PASS shared quiz history, wrong answers, hint and independent retry');
  }
  for (const width of [390, 768, 900, 901, 1024, 1051, 1100, 1187, 1199, 1200, 1280, 1366, 1600]) {
    await second.setViewportSize({ width, height: 844 });
    const mode = width <= 900 ? 'sheet' : width < 1200 ? 'bottom' : 'right';
    await second.waitForSelector('.reader-grid[data-mode="' + mode + '"]');
    assert(await second.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    assert(await second.evaluate(() => {
      const rects = ['reader-prev', 'reader-page', 'reader-next'].map(id =>
        document.getElementById(id).getBoundingClientRect());
      const mids = rects.map(rect => rect.y + rect.height / 2);
      return Math.max(...mids) - Math.min(...mids) <= 1 && rects.every(rect => rect.left >= -1 && rect.right <= innerWidth + 1);
    }), 'Page controls must remain together at ' + width);
  }
  if (!live) {
    await second.click('#viewer-close');
    await second.goto(base);
    await second.waitForSelector('#recent-list .paper-title');
    const shots = path.join(root, 'frontend/tests/e2e/shots', browserName === 'chromium' ? '' : browserName);
    mkdirSync(shots, { recursive: true });
    await second.screenshot({ path: path.join(shots, 'research-home.png') });
    await second.click('#recent-all');
    await second.selectOption('#library-state', 'search');
    await second.fill('#library-query', 'Concurrent draft');
    await second.press('#library-query', 'Enter');
    await second.locator('#library-list article').filter({ hasText: 'Concurrent draft' }).waitFor();
    await second.selectOption('#library-fields', 'orig');
    await second.getByText('해당하는 자료가 없습니다.').waitFor();
    await second.selectOption('#library-fields', 'notes');
    await second.locator('#library-list mark').filter({ hasText: 'Concurrent draft' }).waitFor();
    await second.screenshot({ path: path.join(shots, 'research-note-search.png') });
    await second.click('#library-list .paper-title');
    await second.getByRole('button', { name: '전체 노트 보기' }).waitFor();
    await second.locator('#research-output [data-record]').filter({ hasText: 'Concurrent draft' }).waitFor();
    assert.equal(await second.locator('#research-output [data-record]').count(), 1);
    await second.getByRole('button', { name: '전체 노트 보기' }).click();
    await second.locator('#research-output [data-record]').filter({ hasText: 'Newer version' }).waitFor();
    await second.click('#viewer-close');
    await second.goto(base);
    await second.click('#recent-all');
    await second.selectOption('#library-state', 'search');
    await second.selectOption('#library-fields', 'glossary');
    await second.fill('#library-query', '무제한 문자 인식');
    await second.press('#library-query', 'Enter');
    await second.locator('#library-list .paper-title').click();
    await second.getByRole('button', { name: '대화 전체 보기' }).waitFor();
    await second.getByRole('button', { name: '범위 내 첫 등장 · 1쪽' }).waitFor();
    assert.equal(await second.locator('#research-output .answer').count(), 1);
    await second.click('#viewer-close');
    await second.goto(base);
    await second.click('#recent-all');
    console.log('PASS exact library note and glossary targets and scoped search filters');
    await second.fill('#library-query', '');
    await second.selectOption('#library-state', 'active');
    await second.getByRole('button', { name: '☆ 즐겨찾기' }).click();
    await second.getByRole('button', { name: '★ 즐겨찾기 해제' }).waitFor();
    await second.screenshot({ path: path.join(shots, 'research-library.png') });
    await second.click('#library-close');
    await second.click('#recent-list .paper-title');
    await second.waitForSelector('#assistant .answer');
    await second.waitForFunction(() => document.querySelector('#reader-page').value === '2');
    const restored = second.waitForResponse(r => r.url() === doc + '/position' && r.request().method() === 'PUT');
    await second.click('#reader-prev');
    assert.equal((await (await restored).json()).page, 1);
    console.log('PASS second browser resumes the saved position and updates shared progress');
    await second.click('[data-section="analysis"]');
    await second.getByRole('button', { name: '자동 강조', exact: true }).click();
    await second.waitForSelector('#reader-content mark[data-category]');
    await second.click('[data-section="records"]');
    await second.locator('#research-output article').filter({ hasText: '강조 해제' }).first().waitFor();
    await second.selectOption('select[aria-label="자동 강조 분류"]', 'manual');
    await second.waitForSelector('#reader-content mark[data-category]', { state: 'detached' });
    await second.click('#select-region');
    const image = await second.locator('#reader-image').boundingBox();
    await second.mouse.move(image.x + image.width * .15, image.y + image.height * .2);
    await second.mouse.down();
    await second.mouse.move(image.x + image.width * .8, image.y + image.height * .4);
    await second.mouse.up();
    await second.waitForSelector('#research-attachment canvas');
    await second.fill('#qa-input', '그래프 범례와 값을 읽어 주세요.');
    await second.click('#qa-send');
    const plot = second.locator('.answer').filter({ has: second.locator('.chart-reading') });
    await plot.locator('table').waitFor();
    assert.deepEqual(await plot.locator('tbody td').allTextContents(), ['10', '15', '12']);
    assert.match(await plot.textContent('.chart-reading'), /원문 대조 필요/);
    await plot.locator('.verify-options summary').click();
    await plot.getByText('원답과 다른 이미지 지원 모델이 필요합니다.').waitFor();
    await plot.locator('.citations img').first().waitFor();
    await plot.locator('.citations').filter({ has: second.locator('img') }).first().locator('button').first().click();
    await second.waitForSelector('.reader-page .evidence-region');
    const mark = await second.locator('.reader-page .evidence-region').boundingBox();
    assert(Math.abs(mark.width / image.width - .65) < .01);
    assert(Math.abs(mark.height / image.height - .2) < .01);
    await second.screenshot({ path: path.join(shots, 'research-graph.png') });
    await second.click('#return-reading');
    assert.equal(await second.locator('.evidence-region').count(), 0);
    console.log('PASS crop payload, graph table, exact overlay and unavailable image reviewer');
    await second.click('[data-section="records"]');
    second.once('dialog', dialog => dialog.accept('120, 150, 650, 260'));
    await second.getByRole('button', { name: '영역 수정' }).click();
    await second.getByRole('button', { name: '제거', exact: true }).click();
    await second.fill('#research-output textarea', 'Detached image');
    await second.getByRole('button', { name: '저장', exact: true }).click();
    await second.locator('#research-output [role="status"]').filter({ hasText: '공용 노트에 저장했습니다.' }).waitFor();
    const notes = await (await request(doc + '/records')).json();
    assert.equal(notes.items[0].body_md, 'Detached image');
    assert.deepEqual(notes.items[0].evidence_ids, []);
    console.log('PASS home, integrated search, favorites, highlight filter and image detachment');
    await second.locator('.reader-rail-page[data-page="1"] .reader-map-target').last().evaluate(node =>
      node.scrollIntoView({ block: 'center', behavior: 'instant' }));
    const visibleSelection = await second.evaluate(() => {
      const node = page => document.querySelector('.reader-rail-page[data-page="' + page + '"]');
      const start = [...node(1).querySelectorAll('.reader-map-target')].at(-1).lastChild;
      const end = node(2).querySelector('.reader-map-target').firstChild;
      const range = document.createRange();
      range.setStart(start, Math.max(0, start.length - 12));
      range.setEnd(end, Math.min(5, end.length));
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      const pane = document.getElementById('reader-content');
      pane.dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));
      const area = pane.getBoundingClientRect(), selection = range.getBoundingClientRect();
      return area.top <= selection.top && selection.bottom <= area.bottom;
    });
    assert(visibleSelection, 'The selection across the page break must be in view');
    await second.waitForSelector('#selection-menu [data-action="citation"]');
    const [citation] = await Promise.all([
      second.waitForResponse(r => r.url() === doc + '/records' && r.request().method() === 'POST'),
      second.click('#selection-menu [data-action="citation"]'),
    ]);
    assert.equal(citation.status(), 201);
    assert.deepEqual((await citation.json()).evidence.map(ev => ev.page), [1, 2]);
    console.log('PASS one citation crossing a physical page break binds two excerpts');

    await second.evaluate(jobId => {
      localStorage.setItem('uocr-reader-notes-' + jobId, JSON.stringify({ v: 1, items: [
        { id: 'first', kind: 'citation', page: 1, lang: 'orig', text: 'Unlimited-OCR End-to-End Sample' },
        { id: 'unselected', kind: 'memo', page: 2, lang: 'ko', text: 'Local only fixture' },
      ] }));
      sessionStorage.setItem('uocr-qa-log', JSON.stringify({ v: 1, jobs: [[jobId, [
        { page: 2, question: 'Imported question', answer: 'Imported answer' },
      ]]] }));
    }, jid);
    const copies = [];
    second.on('request', r => {
      if (r.url() === doc + '/imports') copies.push(...r.postDataJSON());
    });
    await second.reload();
    await second.waitForSelector('#research-output article');
    await second.click('[data-section="records"]');
    await second.click('.legacy-notes summary');
    assert.equal(await second.locator('.legacy-notes label').count(), 3);
    assert.equal(copies.length, 0);
    await second.screenshot({ path: path.join(shots, 'research-import.png') });
    for (const expected of ['복사 2건 · 중복 0건 · 실패 0건', '복사 0건 · 중복 2건 · 실패 0건']) {
      const options = second.locator('.legacy-notes input');
      await options.first().check();
      await options.last().check();
      await second.click('.legacy-notes button');
      await second.getByText(expected, { exact: true }).waitFor();
    }
    assert.equal(copies.length, 4);
    assert(!JSON.stringify(copies).includes('Local only fixture'));
    assert(await second.evaluate(id => localStorage.getItem('uocr-reader-notes-' + id).includes('Local only fixture'), jid));
    const imported = (await (await request(doc + '/records')).json()).items.filter(r => r.evidence[0]?.imported);
    assert.equal(imported.length, 2);
    assert.equal(imported.find(r => r.kind === 'citation').evidence[0].location, 'exact');
    assert.equal(imported.find(r => r.kind === 'answer').evidence[0].page, 2);
    await second.selectOption('select[aria-label="노트 종류"]', 'answer');
    await second.getByLabel('노트 검색', { exact: true }).fill('Imported question');
    await second.locator('#research-output [data-record]').filter({ hasText: 'Imported question' }).waitFor();
    for (const format of ['MD', 'CSV']) {
      const href = await second.getByRole('link', { name: format + ' 내보내기' }).getAttribute('href');
      const result = await (await request(base + href)).text();
      assert(result.includes('Imported question') && result.includes('2쪽'));
      assert(!result.includes('Concurrent draft') && !result.includes('Local only fixture'));
    }
    console.log('PASS selective, idempotent import of local notes and session QA plus filtered exports');

    // A separate record for the same PDF must be discoverable with no external traffic.
    const other = await (await request(base + '/api/jobs', { method: 'POST', body: form })).json();
    await completed(other.job_id);
    let posts = 0;
    for (const tab of [page, second]) {
      await tab.route(doc + '/lookups', route => {
        posts++;
        return route.fulfill({ json: { status: 'limited' } });
      });
      await tab.click('[data-section="references"]');
      await tab.locator('.local-papers a').first().waitFor();
      assert.match(await tab.textContent('.local-papers'), /같은 논문 후보/);
      await tab.click('.metadata-editor summary');
    }
    await second.locator('#assistant [data-auto-lookup]').uncheck();
    assert(await page.locator('#assistant [data-auto-lookup]').isChecked());
    await second.getByLabel('DOI', { exact: true }).fill('10.1234/example');
    await second.getByRole('button', { name: '서지 저장' }).click();
    await second.getByText('공용 서지를 저장했습니다.').waitFor();
    await second.waitForFunction(() => document.querySelector('.citation-preview').textContent.includes('10.1234/example'));
    await page.getByLabel('제목', { exact: true }).fill('A local draft');
    const stale = page.waitForResponse(r => r.url() === doc + '/metadata' && r.status() === 409);
    await page.getByRole('button', { name: '서지 저장' }).click();
    const rejected = await stale;
    await page.getByText('최신본 불러오기').waitFor();
    assert.equal(await page.getByLabel('제목', { exact: true }).inputValue(), 'A local draft');
    assert.deepEqual(errors.pop(), [409, new URL(rejected.url()).pathname]);
    await page.getByText('최신본 불러오기').click();
    assert.equal(await page.getByLabel('DOI', { exact: true }).inputValue(), '10.1234/example');
    assert.equal(posts, 0);
    await second.reload();
    await second.waitForSelector('#research-output .answer');
    await second.click('[data-section="references"]');
    await second.locator('#assistant [data-auto-lookup]').waitFor();
    assert(!(await second.locator('#assistant [data-auto-lookup]').isChecked()));
    assert.equal(posts, 0);
    await second.route(doc + '/relations', async route => {
      const original = await (await route.fetch()).json();
      await route.fulfill({ json: { ...original, status: 'limited', retry_at: Date.now()/1000 + 60,
        stale: ['related'], related: [{ title: 'Cached paper', paperId: 'c'.repeat(40) }],
        fetched: Date.now()/1000 - 3600 } });
    });
    await second.getByRole('button', { name: '관련 논문 조회' }).click();
    await second.getByText('Cached paper').waitFor();
    assert.match(await second.textContent('.external-papers'), /호출 제한/);
    assert.match(await second.textContent('.external-papers'), /이전 결과/);
    assert(await second.getByRole('button', { name: '외부 목록 새로고침' }).isDisabled());
    assert.equal(posts, 1);
    await second.locator('#paper-relations').scrollIntoViewIfNeeded();
    await second.screenshot({ path: path.join(shots, 'research-discovery.png') });
    console.log('PASS offline library links, independent lookup preference, metadata conflicts and stale results');
    const beforeClose = await (await request(doc + '/position')).json();
    assert.equal(beforeClose.page, 1);
    const flushed = second.waitForResponse(r => r.url() === doc + '/position' && r.request().method() === 'PUT');
    await second.focus('#reader-page-pane');
    await second.keyboard.press('ArrowRight');
    assert.equal(await second.inputValue('#reader-page'), '2');
    await second.click('#viewer-close');
    const update = await (await flushed).json();
    assert.equal(update.page, 2);
    assert.equal(update.version, beforeClose.version + 1);
    assert.equal((await (await request(doc + '/position')).json()).page, 2);
    console.log('PASS keyboard page jump survives immediate viewer close');

    await second.goto(base);
    await second.setViewportSize({ width: 390, height: 844 });
    const choice = second.locator('#upload-external-allowed');
    assert(await choice.isChecked());
    await choice.uncheck();
    await second.setInputFiles('#file-input', { name: 'private.pdf', mimeType: 'application/pdf', buffer: sample });
    const [created] = await Promise.all([
      second.waitForResponse(r => r.url() === base + '/api/jobs' && r.request().method() === 'POST'),
      second.click('#upload-btn'),
    ]);
    assert.equal(created.status(), 202);
    const optedOut = await completed((await created.json()).job_id);
    const privatePolicy = base + '/api/research/v1/documents/' + optedOut.document_id + '/policy';
    assert.deepEqual(await (await request(privatePolicy)).json(), { external_allowed: false, policy_version: 1 });
    await second.getByRole('button', { name: '외부 전송 차단', exact: true }).waitFor();
    assert.equal(posts, 1);
    console.log('PASS mobile upload defaults to allow and sends an explicit block before processing');
  }
  assert.deepEqual(errors, []);
  console.log('PASS viewport boundaries and no browser exceptions');
} finally {
  await browser?.close();
  if (child.exitCode === null) {
    const stopped = once(child, 'exit');
    child.kill('SIGTERM');
    await stopped;
  }
  rmSync(scratch, { recursive: true, force: true });
}
