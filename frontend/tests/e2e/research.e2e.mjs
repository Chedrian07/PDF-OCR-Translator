// Isolated synthetic PDF. Live mode uses only the explicitly configured local QA model.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const live = process.argv.includes('--live');
if (live) {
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
  '-m', 'uvicorn', live ? 'app.main:app' : 'e2e_mock_app:app', '--app-dir', 'backend',
  '--host', '127.0.0.1', '--port', port, '--timeout-graceful-shutdown', '3',
], {
  cwd: root, stdio: 'ignore',
  env: {
    ...process.env, DISABLE_DOTENV: '1', OCR_TEST_MODE: '1', OCR_ENGINE: 'fake',
    OCR_DEVICE: 'cpu', PRELOAD_MODEL: '0', FAKE_DELAY: '0', DATA_DIR: scratch,
    ALLOWED_HOSTS: 'localhost,127.0.0.1', LLM_PROVIDER: live ? 'local-openai' : 'openai-responses',
    LLM_OPENAI_API_KEY: '', OLLAMA_BASE_URL: 'http://127.0.0.1:9',
    OPENAI_BASE_URL: 'http://127.0.0.1:9', OPENAI_API_KEY: '', OPENAI_MODEL: '',
  },
});
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
let browser;
try {
  for (let n = 0; n < 200; n++) {
    assert.equal(child.exitCode, null);
    try { if ((await fetch(base + '/api/health')).ok) break; } catch { /* startup */ }
    await wait(100);
  }
  const form = new FormData();
  form.append('file', new Blob([readFileSync(path.join(root, 'sample/sample.pdf'))], { type: 'application/pdf' }), 'paper.pdf');
  const upload = await fetch(base + '/api/jobs', { method: 'POST', body: form });
  assert.equal(upload.status, 202);
  const jid = (await upload.json()).job_id;
  let job;
  for (let n = 0; n < 300; n++) {
    job = await (await fetch(base + '/api/jobs/' + jid)).json();
    if (job.status === 'done') break;
    await wait(100);
  }
  assert.equal(job.status, 'done');
  const doc = base + '/api/research/v1/documents/' + job.document_id;
  const errors = [];
  browser = await chromium.launch();
  async function reader() {
    const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
    page.setDefaultTimeout(live ? 180000 : 12000);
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
  assert.equal(await page.locator('#research-policy').textContent(), '외부 전송 차단');
  await page.fill('#qa-input', '첫 쪽에서 무엇을 설명하나요?');
  await page.locator('#reader-content .reader-map-target').first().evaluate(node => {
    const range = document.createRange();
    range.selectNodeContents(node);
    window.getSelection().removeAllRanges();
    window.getSelection().addRange(range);
    node.dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));
  });
  await page.click('#selection-menu [data-action="chat"]');
  await page.selectOption('#reader-layout', 'left');
  assert.equal(await page.inputValue('#qa-input'), '첫 쪽에서 무엇을 설명하나요?');
  assert.match(await page.textContent('#research-attachment'), /1쪽/);
  if (!live) {
    await page.click('#qa-send');
    assert.match(await page.textContent('#research-status'), /차단/);
    assert.equal((await (await fetch(doc + '/results')).json()).items.length, 0);
    page.once('dialog', dialog => dialog.accept());
    await page.click('#research-policy');
    await page.waitForFunction(() => document.querySelector('#research-policy').textContent.includes('허용'));
  }
  await page.selectOption('#analysis-scope', 'pages');
  await page.fill('#analysis-pages', '1');
  await page.click('#qa-send');
  await page.waitForSelector('#research-output article.answer');
  const latest = (await (await fetch(doc + '/results')).json()).items[0];
  assert.equal(latest.state, 'succeeded');
  assert.deepEqual(latest.coverage.used_pages, [1]);
  assert(latest.result.answer);
  if (!live) {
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
  await second.getByText('공용 노트에 저장했습니다.', { exact: true }).waitFor();
  assert((await (await fetch(doc + '/export?format=md')).text()).includes('Shared memo'));
  console.log('PASS two independent contexts, shared evidence and Markdown export');
  if (!live) {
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
  }
  for (const width of [390, 768, 900, 901, 1024, 1051, 1100, 1187, 1199, 1200, 1280, 1366, 1600]) {
    await second.setViewportSize({ width, height: 844 });
    const mode = width <= 900 ? 'sheet' : width < 1200 ? 'bottom' : 'right';
    await second.waitForSelector('.reader-grid[data-mode="' + mode + '"]');
    assert(await second.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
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
