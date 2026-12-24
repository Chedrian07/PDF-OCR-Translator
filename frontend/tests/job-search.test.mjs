// 변환 기록 검색 — 실제 js/jobs.js를 가짜 DOM·가짜 타이머로 돌린다.
//
//   node --test frontend/tests/job-search.test.mjs
//
// 지키는 계약:
//  · 입력이 멈추면 한 번만 묻는다(GET /api/jobs?q=). 이전 검색의 늦은 응답은 버린다.
//  · '더 보기'·5초 폴링은 같은 검색어를 유지하고, 검색어가 바뀌면 첫 쪽부터 다시 받는다.
//  · 검색에 맞지 않는 새 작업은 목록에 끼어들지 않는다. 목록에 없는 열린 작업은 지워진 것으로
//    보지 않고 상세로 상태를 따라간다.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { JOB_LIST_PAGE, jobListUrl, jobMatchesQuery, jobQueryText } from '../js/core.js';
import {
  JOB_SEARCH_DELAY_MS, clearJobSearch, loadMoreJobs, onJobSearchInput, onJobSearchKey, refreshJobs, upsertJob,
} from '../js/jobs.js';
import { EL_IDS, el, state } from '../js/state.js';
import { installFakeDom, installFakeStorage, mount } from './helpers/fake-dom.mjs';

const flush = async () => { for (let i = 0; i < 4; i += 1) await new Promise(setImmediate); };
const job = (id, status = 'done', extra = {}) => ({
  job_id: id, filename: `${id}.pdf`, status, created_at: '2026-01-02T03:04:05Z', progress: {}, ...extra,
});
const page = (jobs, extra = {}) => ({ jobs, has_more: false, total: jobs.length, ...extra });

function setup(t, respond, extra = {}) {
  const doc = installFakeDom(t);
  installFakeStorage(t);
  const savedState = { ...state };
  const savedEls = { ...el };
  for (const key of Object.keys(EL_IDS)) el[key] = mount(doc, 'div', EL_IDS[key]);
  Object.assign(el, { tabs: [], panels: [], modeRadios: [], workflowRadios: [], qaSuggestions: [] });
  el.jobSearch.value = '';
  Object.assign(state, {
    jobs: [], jobListLimit: JOB_LIST_PAGE, jobsHasMore: false, jobsTotal: null, jobsLoadingMore: false,
    jobQuery: '', jobsShownQuery: '', currentJobId: null, displayedStatus: null, opening: null, toastTimer: 0, ...extra,
  });
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, init = {}) => {
    calls.push(String(url));
    return respond(String(url), init, calls.length);
  });
  t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
  t.after(async () => {
    await flush();
    t.mock.timers.reset();
    Object.assign(state, savedState);
    Object.assign(el, savedEls);
  });
  const type = (text) => { el.jobSearch.value = text; onJobSearchInput(); };
  const settle = async () => { t.mock.timers.tick(JOB_SEARCH_DELAY_MS); await flush(); };
  return { doc, calls, type, settle, search: async (text) => { type(text); await settle(); } };
}

const ids = () => [...el.jobList.children].map((li) => li.dataset.jobId);

test('jobListUrl: 검색어는 q로만 붙고, 없으면 예전 URL 그대로다', () => {
  assert.equal(jobListUrl(), '/api/jobs');
  assert.equal(jobListUrl(JOB_LIST_PAGE, null, ''), '/api/jobs');
  assert.equal(jobListUrl(100, 'c'), '/api/jobs?limit=100&before=c');
  const url = new URL(jobListUrl(JOB_LIST_PAGE, 'c', '논문 & a+b'), 'http://x');
  assert.equal(url.searchParams.get('q'), '논문 & a+b');
  assert.equal(url.searchParams.get('before'), 'c');
  assert.equal(url.searchParams.get('limit'), '50');
});

test('jobQueryText·jobMatchesQuery: 분해형 한글과 대소문자를 구별하지 않는다', () => {
  assert.equal(jobQueryText('  논문'.normalize('NFD')), '논문');
  assert.equal(jobQueryText('   '), '');
  assert.ok(jobMatchesQuery({ filename: '내 논문.PDF'.normalize('NFD') }, '논문.pdf'));
  assert.ok(jobMatchesQuery({ filename: 'Paper.pdf' }, 'PAPER'));
  assert.ok(!jobMatchesQuery({ filename: 'Paper.pdf' }, '논문'));
  assert.ok(jobMatchesQuery({}, ''));
});

test('입력이 멈춘 뒤 한 번만 묻고 결과 수와 지우기 버튼을 보인다', async (t) => {
  const { calls, type, settle } = setup(t, () => Response.json(page([job('attention'), job('attn')], { total: 2 })));
  type('a');
  type('at');
  type('att');
  assert.equal(calls.length, 0);
  assert.equal(el.jobSearchClear.hidden, false);
  await settle();
  assert.deepEqual(calls, ['/api/jobs?limit=50&q=att']);
  assert.deepEqual(ids(), ['attention', 'attn']);
  assert.equal(el.jobSearchStatus.textContent, '2건을 찾았습니다.');
  type('att '); // 앞뒤 공백만 다르면 다시 묻지 않는다
  await settle();
  assert.equal(calls.length, 1);
});

test('결과가 없으면 "결과 없음"을, 지우면 전체 목록을 보인다', async (t) => {
  const { doc, calls, search } = setup(t, (url) => Response.json(url.includes('q=') ? page([]) : page([job('a')])));
  await refreshJobs();
  await search('zzz');
  assert.deepEqual(ids(), []);
  assert.equal(el.jobSearchStatus.textContent, '결과 없음');
  assert.equal(el.jobListEmpty.hidden, true, '기록이 없다는 안내가 아니다');
  assert.equal(el.jobSearchBox.hidden, false);
  clearJobSearch();
  await flush();
  assert.equal(calls.at(-1), '/api/jobs');
  assert.equal(el.jobSearch.value, '');
  assert.deepEqual(ids(), ['a']);
  assert.equal(el.jobSearchStatus.textContent, '');
  assert.equal(el.jobSearchClear.hidden, true);
  assert.ok(doc.activeElement === el.jobSearch);
});

test('이전 검색의 늦은 응답은 새 결과를 덮지 않는다', async (t) => {
  let releaseOld;
  const { calls, search } = setup(t, (url, init) => {
    if (!url.includes('q=old')) return Response.json(page([job('new')]));
    return new Promise((resolve, reject) => {
      releaseOld = () => resolve(Response.json(page([job('old')])));
      init.signal.addEventListener('abort', () => reject(init.signal.reason), { once: true });
    });
  });
  await search('old');
  await search('new');
  assert.deepEqual(calls, ['/api/jobs?limit=50&q=old', '/api/jobs?limit=50&q=new'], '옛 응답을 기다리지 않고 묻는다');
  assert.deepEqual(ids(), ['new']);
  releaseOld();
  await flush();
  assert.deepEqual(ids(), ['new']);
});

test('끊기 직전에 도착한 옛 응답도 새 검색의 결과로 보이지 않는다', async (t) => {
  const release = {};
  const { search } = setup(t, (url) => new Promise((resolve) => { // 끊는 신호보다 먼저 끝난 요청
    const q = new URL(url, 'http://x').searchParams.get('q');
    release[q] = () => resolve(Response.json(page([job(q)])));
  }));
  await search('old');
  await search('new');
  release.old();
  await flush();
  assert.deepEqual(ids(), []);
  assert.equal(el.jobSearchStatus.textContent, '찾는 중…');
  release.new();
  await flush();
  assert.deepEqual(ids(), ['new']);
});

test('검색이 실패하면 옛 목록을 결과로 보이지 않고, 다음 폴링이 다시 묻는다', async (t) => {
  let fail = false;
  const { search } = setup(t, () => (fail ? new Response('', { status: 502 }) : Response.json(page([job('a')]))));
  await refreshJobs();
  fail = true;
  await search('b');
  assert.match(el.jobSearchStatus.textContent, /검색하지 못했습니다/);
  fail = false;
  await refreshJobs();
  assert.equal(el.jobSearchStatus.textContent, '1건을 찾았습니다.');
});

test("'더 보기'와 폴링은 검색어를 유지하고, 검색어를 바꾸면 첫 쪽으로 돌아간다", async (t) => {
  const all = Array.from({ length: 70 }, (_, i) => job(`p${i}`));
  const { calls, search } = setup(t, (url) => {
    const q = new URL(url, 'http://x').searchParams;
    const from = q.get('before') ? all.findIndex((j) => j.job_id === q.get('before')) + 1 : 0;
    const rows = all.slice(from, from + Number(q.get('limit')));
    return Response.json(page(rows, { has_more: from + rows.length < all.length, total: 70 }));
  });
  await search('p');
  assert.match(el.jobListMore.textContent, /50\/70/);
  await loadMoreJobs();
  assert.equal(calls.at(-1), '/api/jobs?limit=50&before=p49&q=p');
  assert.equal(ids().length, 70);
  await refreshJobs();
  assert.equal(calls.at(-1), '/api/jobs?limit=100&q=p');
  await search('p1');
  assert.equal(calls.at(-1), '/api/jobs?limit=50&q=p1');
});

test("'더 보기'를 받는 사이 검색어가 바뀌면 옛 쪽을 이어 붙이지 않는다", async (t) => {
  let releaseMore;
  const first = Array.from({ length: JOB_LIST_PAGE }, (_, i) => job(`p${i}`)); // 두 검색의 마지막 줄이 같다
  const { search } = setup(t, (url) => {
    if (url.includes('before=')) return new Promise((resolve) => { releaseMore = () => resolve(Response.json(page([job('stale')]))); });
    return Response.json(page(first, { has_more: true, total: 90 }));
  });
  await search('a');
  const more = loadMoreJobs();
  await search('b');
  releaseMore();
  await more;
  await flush();
  assert.deepEqual(ids(), first.map((j) => j.job_id));
  assert.equal(state.jobListLimit, JOB_LIST_PAGE);
});

test('검색 중에는 이름이 맞는 새 작업만 목록에 끼운다', async (t) => {
  const { search } = setup(t, () => Response.json(page([job('attention')])));
  await search('att');
  upsertJob(job('other', 'queued'));
  assert.deepEqual(ids(), ['attention']);
  upsertJob(job('ATTN', 'queued'));
  assert.deepEqual(ids(), ['ATTN', 'attention']);
});

test('검색에 맞지 않는 열린 작업은 닫지 않고 대기 순서를 상세로 따라간다', async (t) => {
  const { calls, search } = setup(t, (url) => Response.json(
    url === '/api/jobs/open' ? job('open', 'queued', { queue_position: 3 })
      : page([job('zzz')], { has_more: true, total: 90 }), // 다음 쪽에 있을 수도 있다
  ), { currentJobId: 'open', displayedStatus: 'queued', queuePos: 5 });
  await search('zzz');
  assert.ok(calls.includes('/api/jobs/open'));
  assert.equal(state.currentJobId, 'open');
  assert.match(el.jobChip.textContent, /3번째/);
  assert.match(el.progressPhase.textContent, /3번째/);
});

test('검색 중이라도 열린 작업이 서버에서 지워졌으면 닫는다', async (t) => {
  const { search } = setup(t, (url) => (url === '/api/jobs/open'
    ? new Response('{"detail":"없음"}', { status: 404 }) : Response.json(page([]))),
  { currentJobId: 'open', displayedStatus: 'done' });
  await search('zzz');
  assert.equal(state.currentJobId, null);
});

test('Escape는 검색어를 지우고 Enter는 기다리지 않고 찾는다', async (t) => {
  const { calls, type } = setup(t, () => Response.json(page([job('a')])));
  const key = (name, extra = {}) => {
    const ev = { key: name, prevented: false, preventDefault() { this.prevented = true; }, ...extra };
    onJobSearchKey(ev);
    return ev.prevented;
  };
  type('a');
  key('Enter', { isComposing: true });
  assert.equal(calls.length, 0, '한글 조합을 끝내는 Enter는 넘긴다');
  key('Enter');
  await flush();
  assert.equal(calls.at(-1), '/api/jobs?limit=50&q=a');
  assert.equal(key('Escape'), true);
  await flush();
  assert.equal(calls.at(-1), '/api/jobs');
  assert.equal(key('Escape'), false, '비어 있으면 다른 Escape 동작을 막지 않는다');
  t.mock.timers.tick(JOB_SEARCH_DELAY_MS);
  await flush();
  assert.equal(calls.length, 2, '예약해 둔 검색이 뒤늦게 나가지 않는다');
});
