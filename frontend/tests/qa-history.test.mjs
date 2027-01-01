// 질문·답변 기록 — 실제 js/qa.js를 가짜 DOM으로 돌린다.
//
//   node --test frontend/tests/qa-history.test.mjs
//
// 답변은 서버에 남지 않는다 — 다른 작업을 열기만 해도 사라졌다. 지키는 계약:
//  · 작업별 문답은 이 탭의 세션 동안 남고, 다시 열면(새로고침 포함) 되살아난다.
//  · 기록에는 상한이 있고, 작업을 지우면 함께 지운다. 저장이 막혀도 질문은 된다.
//  · 답변마다 [복사]와 [메모에 저장]이 있다. 메모의 상한은 리더 메모와 같다.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { READER_NOTE_MAX_CHARS } from '../js/constants.js';
import { answerNoteText, normalizeReaderNotes, readerNotesMarkdown } from '../js/core.js';
import { loadReaderNotes } from '../js/notes.js';
import {
  QA_LOG_MAX_ITEMS, QA_LOG_MAX_JOBS, QA_LOG_KEY, loadQaLog, recordQaAnswer, resetQaLogCache,
} from '../js/qa-history.js';
import { closeDeletedJob } from '../js/jobs.js';
import { initQaForJob, initQaTab, submitQaQuestion, teardownQa } from '../js/qa.js';
import { EL_IDS, el, state } from '../js/state.js';
import { createFakeStorage, installFakeDom, installFakeStorage, mount } from './helpers/fake-dom.mjs';

const entry = (n = 1, extra = {}) => ({
  question: `질문 ${n}`, page: 1, answer: `답 ${n}`, provider: 'p', model: 'm', ...extra,
});

function setup(t, { quota } = {}) {
  const doc = installFakeDom(t);
  installFakeStorage(t);
  const storage = createFakeStorage({ quota });
  const savedStorage = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
  Object.defineProperty(globalThis, 'sessionStorage', { value: storage, configurable: true, writable: true });
  const savedState = { ...state };
  const savedEls = { ...el };
  for (const [key, id] of Object.entries(EL_IDS)) el[key] = mount(doc, 'div', id);
  Object.assign(el, { qaSuggestions: [], tabs: [], panels: [] });
  Object.assign(state, {
    currentJobId: 'a', opening: null, qaBusy: false, qaGen: 0, qaProvider: 'p', qaModel: 'm', qaEffort: 'low',
    qaSummary: 'none', qaThinking: false, readerNotes: [], readerRailEls: new Map(), toastTimer: 0,
    qaCatalog: { providers: [{ id: 'p', label: '공급자', available: true, models: ['m'], default_model: 'm' }] },
  });
  resetQaLogCache();
  t.after(() => {
    clearTimeout(state.toastTimer);
    resetQaLogCache();
    Object.assign(state, savedState);
    Object.assign(el, savedEls);
    if (savedStorage) Object.defineProperty(globalThis, 'sessionStorage', savedStorage);
    else delete globalThis.sessionStorage;
  });
  const open = (id) => {
    teardownQa();
    state.currentJobId = id;
    initQaForJob({ job_id: id, result: { pages: [1, 2, 3, 4, 5] } });
  };
  const ask = async (question, page, answer, extra = {}) => {
    t.mock.method(globalThis, 'fetch', async () => Response.json({ answer, provider: 'p', model: 'm', ...extra }));
    el.qaInput.value = question;
    el.qaPage.value = String(page);
    await submitQaQuestion();
  };
  initQaForJob({ job_id: 'a', result: { pages: [1, 2, 3, 4, 5] } });
  return { doc, storage, open, ask };
}

const bubbles = () => [...el.qaLog.children].map((node) => node.textContent);
const action = (index, label) => [...el.qaLog.children[index].querySelectorAll('button')]
  .find((button) => button.textContent === label);

test('다른 작업에 다녀와도 문답이 그대로 있다', async (t) => {
  const { open, ask } = setup(t);
  await ask('핵심은?', 3, '**핵심**입니다', { answer_html: '<p><strong>핵심</strong>입니다</p>' });
  open('b');
  assert.deepEqual(bubbles(), []);
  await ask('다른 문서', 1, '다른 답');
  open('a');
  assert.equal(el.qaLog.children.length, 2);
  assert.equal(el.qaLog.children[0].textContent, '핵심은?');
  assert.equal(el.qaLog.children[1].querySelector('.qa-answer').innerHTML, '<p><strong>핵심</strong>입니다</p>');
  assert.match(el.qaLog.children[1].querySelector('.qa-meta').textContent, /공급자 · m · 3페이지/);
});

test('새로고침 뒤에도 남는다 — 저장한 값은 글자로만 그린다', async (t) => {
  const { storage, open, ask } = setup(t);
  await ask('q', 2, '<img src=x onerror=alert(1)>', { answer_html: '<p>안전</p>' });
  assert.doesNotMatch(storage.getItem(QA_LOG_KEY), /안전/, '렌더된 HTML은 저장하지 않는다');
  resetQaLogCache(); // 새로고침
  state.qaCatalog = null;
  open('a');
  assert.match(el.qaLog.children[1].querySelector('.qa-meta').textContent, /^공급자 · /);
  assert.equal(el.qaLog.children.length, 2);
  assert.ok(el.qaLog.children[1].textContent.startsWith('<img src=x onerror=alert(1)>'));
  assert.equal(el.qaLog.children[1].querySelector('.qa-answer'), null);
});

test('실패한 질문은 기록하지 않고, 같은 작업을 다시 그려도 진행 중인 말풍선을 지우지 않는다', async (t) => {
  const { open } = setup(t);
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '안 됨' }, { status: 503 }));
  el.qaInput.value = 'q';
  await submitQaQuestion();
  assert.equal(el.qaLog.children.length, 2);
  initQaForJob({ job_id: 'a', result: { pages: [1] } });
  assert.equal(el.qaLog.children.length, 2);
  assert.deepEqual(loadQaLog('a'), []);
  open('b');
  open('a');
  assert.deepEqual(bubbles(), []);
});

test('기록은 작업당·작업 수 상한을 지키고 오래된 것부터 버린다', (t) => {
  setup(t);
  for (let i = 1; i <= QA_LOG_MAX_ITEMS + 2; i += 1) recordQaAnswer('a', entry(i));
  assert.equal(loadQaLog('a').length, QA_LOG_MAX_ITEMS);
  assert.equal(loadQaLog('a')[0].question, '질문 3');
  for (let i = 1; i < QA_LOG_MAX_JOBS; i += 1) recordQaAnswer(`j${i}`, entry());
  recordQaAnswer('a', entry(99)); // 방금 쓴 작업은 오래된 것이 아니다
  recordQaAnswer('new', entry());
  assert.equal(loadQaLog('a').length, QA_LOG_MAX_ITEMS);
  assert.deepEqual(loadQaLog('j1'), []);
  assert.equal(loadQaLog('new').length, 1);
});

test('세션 저장 공간이 모자라면 오래된 작업부터 빼고, 막혀 있으면 화면에서만 기억한다', (t) => {
  const { storage } = setup(t, { quota: 700 });
  recordQaAnswer('old', entry(1, { answer: 'x'.repeat(400) }));
  recordQaAnswer('new', entry(2, { answer: 'y'.repeat(400) }));
  assert.equal(loadQaLog('old').length, 1, '이 화면에서는 아직 볼 수 있다');
  resetQaLogCache();
  assert.deepEqual(loadQaLog('old'), []);
  assert.equal(loadQaLog('new')[0].answer.length, 400);
  storage.setItem = () => { throw new Error('SecurityError'); };
  recordQaAnswer('blocked', entry(3));
  assert.equal(loadQaLog('blocked').length, 1);
});

test('손상된 저장값은 버린다', (t) => {
  const { storage } = setup(t);
  for (const raw of ['{', 'null', '[]', '{"jobs":5}', '{"jobs":[null,["a"],["a",[null,{"question":1}]]]}']) {
    storage.setItem(QA_LOG_KEY, raw);
    resetQaLogCache();
    assert.deepEqual(loadQaLog('a'), [], raw);
  }
});

test('휴지통 이동 뒤 브라우저 문답을 보존한다', (t) => {
  setup(t);
  recordQaAnswer('a', entry());
  recordQaAnswer('b', entry());
  closeDeletedJob('a');
  resetQaLogCache();
  assert.equal(loadQaLog('a').length, 1);
  assert.equal(loadQaLog('b').length, 1);
});

test('되살린 문답은 질문 탭을 처음 열 때 마지막 답변이 보이게 내린다', (t) => {
  const { open } = setup(t);
  recordQaAnswer('b', entry());
  open('b');
  el.qaLog.scrollTop = 0; // 숨은 탭에서는 스크롤되지 않는다
  el.qaLog.scrollHeight = 500;
  initQaTab();
  assert.equal(el.qaLog.scrollTop, 500);
  el.qaLog.scrollTop = 20; // 사용자가 위로 올려 읽는 중
  initQaTab();
  assert.equal(el.qaLog.scrollTop, 20);
});

test('[복사]는 답변의 Markdown을 복사한다', async (t) => {
  const { ask } = setup(t);
  const copied = [];
  const saved = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    value: { clipboard: { writeText: async (text) => { copied.push(text); } } }, configurable: true,
  });
  t.after(() => { if (saved) Object.defineProperty(globalThis, 'navigator', saved); else delete globalThis.navigator; });
  await ask('q', 1, '**답**', { answer_html: '<p>답</p>' });
  action(1, '복사').click();
  await new Promise(setImmediate);
  assert.deepEqual(copied, ['**답**']);
  assert.match(el.toast.textContent, /복사했습니다/);
});

test('[메모에 저장]은 질문과 답변을 그 페이지의 메모로 남긴다', async (t) => {
  const { ask } = setup(t);
  await ask('핵심은?', 4, '첫 줄\n\n- 둘째 줄');
  action(1, '메모에 저장').click();
  const [note] = loadReaderNotes('a');
  assert.equal(note.kind, 'answer');
  assert.equal(note.page, 4);
  assert.equal(note.text, 'Q. 핵심은?\nA. 첫 줄\n\n- 둘째 줄');
  assert.match(el.toast.textContent, /메모에 저장했습니다/);
  assert.equal(el.readerNotesList.children.length, 1);
  assert.match(el.readerNotesList.children[0].textContent, /질문 답변/);
  action(1, '메모에 저장').click();
  assert.equal(loadReaderNotes('a').length, 1);
  assert.match(el.toast.textContent, /이미 저장한/);
});

test('긴 답변은 메모 상한까지만 저장하고 잘랐다고 알린다', async (t) => {
  const { ask } = setup(t);
  await ask('q'.repeat(1900), 1, '가'.repeat(5000));
  action(1, '메모에 저장').click();
  const [note] = loadReaderNotes('a');
  assert.equal(note.text.length, READER_NOTE_MAX_CHARS);
  assert.ok(note.text.split('\nA. ')[1].length > 1500, '긴 질문이 답변 자리를 다 차지하지 않는다');
  assert.match(el.toast.textContent, /2,000자까지만/);
});

test('answerNoteText: 이모지를 반으로 자르지 않는다', () => {
  for (const pad of [0, 1]) {
    const { text, cut } = answerNoteText('q', 'a'.repeat(pad) + '😀'.repeat(1500));
    assert.equal(cut, true);
    assert.ok(text.isWellFormed ? text.isWellFormed() : !/[\uD800-\uDBFF]$/.test(text));
    assert.equal(normalizeReaderNotes([{ id: 'n', kind: 'answer', page: 1, text }])[0].text, text);
  }
});

test('readerNotesMarkdown: 답변 메모는 여러 줄 인용으로 내보낸다', () => {
  const md = readerNotesMarkdown('p', [{ id: 'n', kind: 'answer', page: 2, text: 'Q. a\nA. b\n\n- c', at: 1 }]);
  assert.match(md, /## 질문 답변 \(1\)\n\n> Q\. a\n> A\. b\n>\n> - c\n\n— 2페이지\n/);
});

test('질문을 키보드로 보내면 [질문 취소]를 거쳐 보낸 자리로 포커스가 돌아온다', async (t) => {
  const { doc } = setup(t);
  for (const key of ['qaInput', 'qaSend', 'qaCancel']) el[key] = mount(doc, key === 'qaInput' ? 'textarea' : 'button');
  const cases = [
    ['qaInput', () => Response.json({ answer: '답', provider: 'p', model: 'm' }), 'qaInput'],
    ['qaSend', () => Response.json({ detail: '안 됨' }, { status: 503 }), 'qaSend'],
    ['qaInput', () => { throw new TypeError('offline'); }, 'qaInput'],
    ['qaSend', () => Response.json({ detail: '많음' }, { status: 429, headers: { 'Retry-After': '1' } }), 'qaInput'],
  ];
  for (const [from, respond, back] of cases) {
    let during = null;
    t.mock.method(globalThis, 'fetch', async () => { during = doc.activeElement; return respond(); });
    el.qaInput.value = 'q';
    el.qaPage.value = '1';
    el[from].focus();
    await submitQaQuestion();
    assert.ok(during === el.qaCancel, from);
    assert.ok(doc.activeElement === el[back], from);
  }
  clearInterval(state.qaRetryTimer);
  clearTimeout(state.qaRetryTimer);
  Object.assign(state, { qaRetryAt: 0, qaRetryTimer: 0 });
  // 기다리는 동안 다른 곳으로 옮겨 간 포커스는 끌어오지 않는다
  const away = mount(doc, 'button');
  t.mock.method(globalThis, 'fetch', async () => { away.focus(); return Response.json({ answer: '답' }); });
  el.qaInput.value = 'q';
  el.qaInput.focus();
  await submitQaQuestion();
  assert.ok(doc.activeElement === away);
});
