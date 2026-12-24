// 좁은 화면(한 줄로 쌓인 배치)에서 작업을 열면 그 작업이 화면에 보인다 — 실제 js/jobs.js·
// js/upload.js를 가짜 DOM으로 돌린다.
//
//   node --test frontend/tests/mobile-open.test.mjs
//
// 지키는 계약:
//  · 사용자가 연 작업(목록·이미 열린 줄·업로드 완료)은 불러오는 중 안내부터 보이고, 다 열리면
//    제목에 포커스가 간다. [목록으로]는 연 줄로 돌아간다.
//  · 자동 갱신(폴링·상태 전이)과 넓은 화면은 스크롤도 포커스도 건드리지 않는다.
//  · 동작 줄이기 설정이면 부드러운 스크롤을 쓰지 않는다.
//  · 긴 파일 이름은 줄임표로 줄고 화면 폭을 넓히지 않는다.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

import { onJobError } from '../js/sse.js';
import { openJob, refreshJobs, renderJobList, returnToJobList } from '../js/jobs.js';
import { EL_IDS, el, state } from '../js/state.js';
import { handleUpload } from '../js/upload.js';
import { installFakeDom, installFakeStorage, mount } from './helpers/fake-dom.mjs';

const flush = async () => { for (let i = 0; i < 6; i += 1) await new Promise(setImmediate); };
const job = (id, status = 'error', extra = {}) => ({
  job_id: id, filename: `${id}.pdf`, status, workflow: 'reader', created_at: '2026-01-02T03:04:05Z',
  progress: {}, result: null, error: status === 'error' ? '엔진 오류' : null, ...extra,
});

function setup(t, { narrow = true, reduce = false, jobs = [job('a'), job('b')], detail } = {}) {
  const doc = installFakeDom(t);
  installFakeStorage(t);
  const savedState = { ...state };
  const savedEls = { ...el };
  const savedMatch = globalThis.matchMedia;
  const savedES = globalThis.EventSource;
  const savedXhr = globalThis.XMLHttpRequest;
  const scrolls = [];
  for (const key of Object.keys(EL_IDS)) {
    el[key] = mount(doc, key === 'jobSearch' ? 'input' : 'div', EL_IDS[key]);
    el[key].scrollIntoView = (options) => scrolls.push([key, options.behavior]);
  }
  Object.assign(el, { tabs: [], panels: [], modeRadios: [], workflowRadios: [], qaSuggestions: [] });
  Object.assign(state, {
    currentJobId: null, opening: null, displayedStatus: null, jobs, jobListLimit: 50, jobsHasMore: false,
    jobsTotal: jobs.length, jobQuery: '', jobsShownQuery: '', es: null, fallbackActive: false, fallbackTimer: 0,
    toastTimer: 0, viewerOpen: false, uploading: false, selectedFiles: [], rawText: '',
  });
  globalThis.matchMedia = (query) => ({
    matches: query.includes('max-width') ? narrow : query.includes('reduced-motion') ? reduce : false,
  });
  globalThis.EventSource = class { addEventListener() {} close() {} };
  t.mock.method(globalThis, 'fetch', async (url) => {
    if (String(url).endsWith('/markdown')) return new Response(''); // 남은 페이지 없음
    const id = String(url).match(/^\/api\/jobs\/([^/?]+)$/)?.[1];
    if (!id) return Response.json({ jobs: state.jobs, has_more: false, total: state.jobs.length });
    if (detail) return detail(id);
    return Response.json(state.jobs.find((row) => row.job_id === id) || job(id));
  });
  t.after(async () => {
    await flush();
    clearTimeout(state.toastTimer);
    globalThis.matchMedia = savedMatch;
    globalThis.EventSource = savedES;
    globalThis.XMLHttpRequest = savedXhr;
    Object.assign(state, savedState);
    Object.assign(el, savedEls);
  });
  renderJobList();
  const row = (id) => [...el.jobList.children].find((li) => li.dataset.jobId === id);
  const watchRow = (id) => { row(id).scrollIntoView = () => scrolls.push([`row:${id}`]); };
  const tap = (id) => { const open = row(id).querySelector('.ji-open'); open.focus(); open.click(); };
  return { doc, scrolls, row, watchRow, tap };
}

const names = (scrolls) => scrolls.map(([name]) => name);

test('목록에서 누르면 불러오는 중 안내부터 보이고, 열리면 제목에 포커스가 간다', async (t) => {
  let answer;
  const { doc, scrolls, tap } = setup(t, {
    detail: (id) => new Promise((resolve) => { answer = () => resolve(Response.json(job(id))); }),
  });
  tap('b');
  assert.deepEqual(names(scrolls), ['openStatus']);
  assert.equal(el.openStatus.hidden, false);
  await flush();
  answer();
  await flush();
  assert.deepEqual(scrolls, [['openStatus', 'smooth'], ['jobView', 'smooth']]);
  assert.ok(doc.activeElement === el.jobFilename);
});

test('이미 열린 작업의 줄을 다시 눌러도 그 작업이 보인다', async (t) => {
  const { doc, scrolls, tap } = setup(t);
  tap('a');
  await flush();
  scrolls.length = 0;
  tap('a');
  assert.deepEqual(names(scrolls), ['jobView']);
  assert.ok(doc.activeElement === el.jobFilename);
});

test('[목록으로]는 연 줄로 돌아가고, 줄이 목록에 없으면 첫 줄로 간다', async (t) => {
  const { doc, scrolls, row, watchRow, tap } = setup(t);
  tap('b');
  await flush();
  watchRow('a');
  watchRow('b');
  scrolls.length = 0;
  returnToJobList();
  assert.deepEqual(names(scrolls), ['row:b']);
  assert.ok(doc.activeElement === row('b').querySelector('.ji-open'));
  state.jobs = [job('a')]; // 검색으로 빠졌다
  renderJobList();
  returnToJobList();
  assert.ok(doc.activeElement === row('a').querySelector('.ji-open'));
  state.jobs = [];
  renderJobList();
  returnToJobList();
  assert.ok(doc.activeElement === el.jobSearch);
});

test('열기를 취소하거나 실패 안내를 닫으면 누른 줄로 돌아간다', async (t) => {
  const { doc, scrolls, row, watchRow, tap } = setup(t, { detail: () => new Promise(() => {}) });
  watchRow('b');
  tap('b');
  el.openCancel.onclick();
  assert.deepEqual(names(scrolls), ['openStatus', 'row:b']);
  assert.ok(doc.activeElement === row('b').querySelector('.ji-open'));
});

test('불러오지 못하면 안내가 보이는 자리에 남고, 다시 시도하면 연 작업이 보인다', async (t) => {
  let fail = true;
  const { doc, scrolls, tap } = setup(t, {
    detail: (id) => (fail ? new Response('', { status: 500 }) : Response.json(job(id))),
  });
  tap('b');
  await flush();
  assert.equal(el.openRetry.hidden, false);
  assert.deepEqual(names(scrolls), ['openStatus']);
  fail = false;
  el.openRetry.onclick();
  await flush();
  assert.equal(names(scrolls).at(-1), 'jobView');
  assert.ok(doc.activeElement === el.jobFilename);
});

test('사라진 작업을 누르면 목록에 남은 이웃 줄로 돌아간다', async (t) => {
  const { doc, scrolls, row, watchRow, tap } = setup(t, {
    jobs: [job('a'), job('b'), job('c')], detail: () => new Response('{"detail":"없음"}', { status: 404 }),
  });
  watchRow('c');
  tap('b');
  await flush();
  assert.deepEqual(names(scrolls), ['openStatus', 'row:c']);
  assert.equal(row('b'), undefined);
  assert.ok(doc.activeElement === row('c').querySelector('.ji-open'));
});

test('불러오는 동안 검색어를 입력하기 시작했으면 포커스를 빼앗지 않는다', async (t) => {
  let answer;
  const { doc, scrolls, tap } = setup(t, {
    detail: (id) => new Promise((resolve) => { answer = () => resolve(Response.json(job(id))); }),
  });
  tap('b');
  await flush();
  el.jobSearch.focus();
  answer();
  await flush();
  assert.equal(state.currentJobId, 'b');
  assert.ok(doc.activeElement === el.jobSearch);
  assert.deepEqual(names(scrolls), ['openStatus']);
});

test('넓은 화면은 스크롤도 포커스도 옮기지 않는다', async (t) => {
  const { doc, scrolls, row, tap } = setup(t, { narrow: false });
  tap('b');
  await flush();
  assert.equal(state.currentJobId, 'b');
  assert.deepEqual(scrolls, []);
  assert.ok(doc.activeElement === row('b').querySelector('.ji-open'));
});

test('자동 갱신은 화면을 옮기지 않는다', async (t) => {
  const { scrolls, tap } = setup(t, { jobs: [job('a', 'running'), job('b')] });
  tap('a');
  await flush();
  scrolls.length = 0;
  await refreshJobs();
  state.jobs = [job('a', 'error'), job('b')];
  await refreshJobs(); // running → error
  await flush();
  onJobError('a', { message: '엔진 오류' });
  await flush();
  assert.equal(state.displayedStatus, 'error');
  assert.deepEqual(scrolls, []);
});

test('보여 달라고 하지 않은 openJob은 화면을 옮기지 않는다', async (t) => {
  const { scrolls } = setup(t);
  await openJob('b');
  assert.deepEqual(scrolls, []);
});

test('동작 줄이기 설정이면 바로 옮긴다', async (t) => {
  const { scrolls, tap } = setup(t, { reduce: true });
  tap('b');
  await flush();
  assert.deepEqual(scrolls, [['openStatus', 'auto'], ['jobView', 'auto']]);
});

function uploads(names) {
  const requests = [];
  globalThis.XMLHttpRequest = class extends EventTarget {
    open() {}
    send() { requests.push(this); }
    getResponseHeader() { return null; }
    end(status, body) {
      this.status = status;
      this.responseText = JSON.stringify(body);
      this.dispatchEvent(new Event('load'));
      this.dispatchEvent(new Event('loadend'));
    }
  };
  state.selectedFiles = names.map((name) => new File(['%PDF'], name, { type: 'application/pdf' }));
  return requests;
}

test('업로드가 끝나면 새 작업이 보인다', async (t) => {
  const { doc, scrolls } = setup(t, { jobs: [] });
  const requests = uploads(['new.pdf']);
  const pending = handleUpload();
  requests[0].end(202, { job_id: 'new' });
  await pending;
  await flush();
  assert.equal(state.currentJobId, 'new');
  assert.equal(names(scrolls).at(-1), 'jobView');
  assert.ok(doc.activeElement === el.jobFilename);
});

test('여러 파일은 모두 보낸 뒤에 옮긴다 — 그 전에는 진행률과 취소 버튼이 보여야 한다', async (t) => {
  const { scrolls } = setup(t, { jobs: [] });
  const requests = uploads(['one.pdf', 'two.pdf']);
  const pending = handleUpload();
  requests[0].end(202, { job_id: 'one' });
  await flush();
  assert.equal(state.currentJobId, 'one');
  assert.deepEqual(scrolls, []);
  requests[1].end(202, { job_id: 'two' });
  await pending;
  await flush();
  assert.deepEqual(names(scrolls), ['jobView']);
});

test('올리지 못한 파일이 있으면 사유가 보이는 자리에 남는다', async (t) => {
  const { scrolls } = setup(t, { jobs: [] });
  const requests = uploads(['one.pdf', 'two.pdf']);
  const pending = handleUpload();
  requests[0].end(202, { job_id: 'one' });
  await flush();
  requests[1].end(400, { detail: '손상된 PDF입니다.' });
  await pending;
  await flush();
  assert.match(el.uploadError.textContent, /손상된 PDF/);
  assert.deepEqual(scrolls, []);
});

// 실제 폭은 브라우저만 잴 수 있다(tests/e2e/ui.e2e.mjs) — 여기서는 그 규칙이 사라지지 않게 지킨다.
test('목록 칸은 내용보다 좁아질 수 있어 긴 파일 이름이 화면을 넓히지 않는다', () => {
  const css = fs.readFileSync(new URL('../styles.css', import.meta.url), 'utf8');
  const sidebar = /^\.sidebar \{([^}]*)\}/m.exec(css);
  assert.match(sidebar[1], /min-width:\s*0;/);
});
