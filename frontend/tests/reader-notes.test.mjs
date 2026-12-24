// 리더 인용·하이라이트 영속 — 순수 규칙 + 저장소 + 실제 reader.js 런타임(가짜 DOM).
//
//   node --test frontend/tests/reader-notes.test.mjs
//
// 예전에는 '인용 저장'·'하이라이트'가 쓰기 전용이었다 — 토스트는 "저장했다"고 했지만
// 볼 수도 내보낼 수도 없고 잡을 바꾸면 사라졌다(frontend-6). 하이라이트는 카드·페이지
// 경계에서 extractContents로 DOM을 복제했다(frontend-10). 여기서 지키는 계약:
//  · 잡별 localStorage에 남고(상한), 다시 열면 목록이 그대로 보인다.
//  · 목록에서 페이지 이동·삭제, Markdown 복사·내보내기를 할 수 있다.
//  · 레일을 다시 그려도 저장된 하이라이트를 텍스트 노드 조각 단위로 되살린다(중복 없이).
//  · 잡을 삭제하면 저장값도 지운다.
//  · 같은 잡을 연 다른 탭과 저장소를 공유한다 — 저장·삭제는 최신 저장값 위에 적용하고(덮어쓰기
//    없음), 다른 탭의 변경은 storage 이벤트로 목록·하이라이트에 맞춘다(frontend-1).
//  · 목록은 메모 id 기반 증분 렌더다 — 지운 줄의 키보드 포커스는 이웃 줄로 옮긴다(frontend-6).
//  · 저장 공간이 차면 가장 오래 손대지 않은 다른 잡의 메모부터 지우고 다시 저장하며, 그 사실을
//    저장 안내에 알린다 — 예전에는 한 번 차면 모든 저장이 계속 실패했다(frontend-8).
//  · 메모를 남긴 문서 수에는 상한이 없고, 지워진 메모(문서당 상한·작업 삭제)는 몇 개인지 알린다.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  READER_NOTE_MAX_CHARS, READER_NOTES_MAX, readerNotesKey,
} from '../js/constants.js';
import {
  addReaderNote, normalizeReaderNotes, readerNotesMarkdown, removeReaderNote,
} from '../js/core.js';
import { forgetReaderNotes, loadReaderNotes, saveReaderNotes, storeReaderNotes } from '../js/notes.js';
import { EL_IDS, el, state } from '../js/state.js';
import {
  copyReaderNotes, deleteReaderNote, onReaderNotesStorage, renderReaderDocument, renderReaderNotes,
  resetReaderForJob, saveReaderCitation,
} from '../js/reader.js';
import { closeDeletedJob, deleteJob } from '../js/jobs.js';
import { assertSameNode, createFakeStorage, installFakeStorage, mount } from './helpers/fake-dom.mjs';
import { alignment, setupReader } from './helpers/reader-setup.mjs';

const note = (over = {}) => ({
  id: 'n1', kind: 'citation', page: 3, lang: 'ko', text: '핵심 주장', at: 1, ...over,
});

/* ---------------- 순수 규칙 ---------------- */

test('normalizeReaderNotes: 잘못된 항목을 버리고 공백·길이를 정리한다', () => {
  const items = normalizeReaderNotes({
    items: [
      note({ text: '  여러   줄\n문장 ' }),
      note({ id: 'n2', kind: 'bookmark' }),          // 모르는 종류
      note({ id: 'n3', page: 0 }),                   // 페이지 없음
      note({ id: 'n4', text: '   ' }),               // 빈 문장
      note({ id: 'bad"id' }),                        // 선택자를 깨뜨릴 id
      note({ id: 'n1', text: '중복 id' }),           // 같은 id
      note({ id: 'n5', lang: 'fr', text: 'x'.repeat(READER_NOTE_MAX_CHARS + 10) }),
      null, 'text',
    ],
  });
  assert.deepEqual(items.map((n) => n.id), ['n1', 'n5']);
  assert.equal(items[0].text, '여러 줄 문장');
  assert.equal(items[1].lang, 'orig');
  assert.equal(items[1].text.length, READER_NOTE_MAX_CHARS);
  assert.deepEqual(normalizeReaderNotes('garbage'), []);
  assert.deepEqual(normalizeReaderNotes(null), []);
});

test('addReaderNote: 같은 종류·페이지·언어·문장은 다시 쌓지 않고, 상한을 넘으면 오래된 것부터 버린다', () => {
  const first = addReaderNote([], note());
  assert.equal(first.added, true);
  const dup = addReaderNote(first.items, note({ id: 'n9', text: '핵심   주장' }));
  assert.equal(dup.added, false);
  assert.equal(dup.note.id, 'n1');
  assert.equal(dup.items.length, 1);
  let items = [];
  for (let i = 0; i < 5; i += 1) items = addReaderNote(items, note({ id: `m${i}`, text: `t${i}` }), 3).items;
  assert.deepEqual(items.map((n) => n.id), ['m2', 'm3', 'm4']);
  assert.equal(addReaderNote(items, { kind: 'citation' }).note, null);
});

test('removeReaderNote: id로 지운다', () => {
  assert.deepEqual(removeReaderNote([note(), note({ id: 'n2' })], 'n1').map((n) => n.id), ['n2']);
});

test('readerNotesMarkdown: 인용·하이라이트를 페이지 순으로 묶고 줄머리 마크다운을 무력화한다', () => {
  const md = readerNotesMarkdown('paper.pdf', [
    note({ id: 'b', kind: 'highlight', page: 5, lang: 'orig', text: 'Late', at: 2 }),
    note({ id: 'a', page: 2, text: '# 제목처럼 보이는 문장', at: 3 }),
    note({ id: 'c', kind: 'highlight', page: 1, lang: 'orig', text: '- 목록처럼', at: 1 }),
  ]);
  assert.equal(md, [
    '# paper.pdf — 인용·하이라이트',
    '',
    '## 인용 (1)',
    '',
    '> \\# 제목처럼 보이는 문장',
    '',
    '— 2페이지 · 한국어',
    '',
    '## 하이라이트 (2)',
    '',
    '> \\- 목록처럼',
    '',
    '— 1페이지 · 원문',
    '',
    '> Late',
    '',
    '— 5페이지 · 원문',
    '',
  ].join('\n'));
  assert.match(readerNotesMarkdown('', []), /저장한 인용·하이라이트가 없습니다/);
});

/* ---------------- 저장소 ---------------- */

test('saveReaderNotes/loadReaderNotes: 잡별로 왕복하고 손댄 값은 정리해서 읽는다', (t) => {
  const storage = installFakeStorage(t);
  assert.equal(saveReaderNotes('job-a', [note()]), true);
  assert.deepEqual(loadReaderNotes('job-a').map((n) => n.id), ['n1']);
  assert.deepEqual(loadReaderNotes('job-b'), []);
  storage.setItem(readerNotesKey('job-c'), '{not json');
  assert.deepEqual(loadReaderNotes('job-c'), []);
  assert.equal(saveReaderNotes('job-a', []), true);
  assert.equal(storage.getItem(readerNotesKey('job-a')), null, '빈 목록이면 키를 지운다');
  saveReaderNotes('job-a', [note()]);
  forgetReaderNotes('job-a');
  assert.equal(storage.getItem(readerNotesKey('job-a')), null);
});

test('saveReaderNotes: 저장 공간이 모자라면 false — 호출부가 "저장했다"고 말하지 않게', (t) => {
  installFakeStorage(t, { quota: 40 });
  assert.equal(saveReaderNotes('job-a', [note({ text: '아주 긴 문장 '.repeat(20) })]), false);
});

test('자리가 있으면 문서가 아무리 많아도 다른 문서의 메모를 지우지 않는다', (t) => {
  setupNotes(t);
  for (let i = 0; i < 120; i += 1) saveReaderNotes(`old-${i}`, [note()]);
  state.readerSelection = '백스물한 번째 문서의 인용';
  state.readerSelectionPage = 1;
  saveReaderCitation();
  assert.equal(loadReaderNotes('job-a').length, 1);
  for (let i = 0; i < 120; i += 1) assert.equal(loadReaderNotes(`old-${i}`).length, 1, `old-${i}`);
  assert.doesNotMatch(el.toast.textContent, /지웠습니다/);
});

test('저장 상한: 잡 하나에 READER_NOTES_MAX개까지만 남긴다', (t) => {
  installFakeStorage(t);
  const many = Array.from({ length: READER_NOTES_MAX + 5 }, (_, i) => note({ id: `x${i}`, text: `t${i}` }));
  saveReaderNotes('job-a', many);
  assert.equal(loadReaderNotes('job-a').length, READER_NOTES_MAX);
});

/* ---------------- 런타임: 리더 ---------------- */

function setupNotes(t) {
  const doc = setupReader(t);
  const storage = installFakeStorage(t);
  el.readerNotesList = mount(doc, 'ol');
  el.readerNotesEmpty = mount(doc, 'p');
  el.readerNotesBadge = mount(doc, 'span');
  el.readerNotesCopy = mount(doc, 'button');
  el.readerNotesExport = mount(doc, 'button');
  el.viewerToggleNav = mount(doc, 'button');
  el.viewerToggleRail = mount(doc, 'button');
  el.viewerFilename = mount(doc, 'strong');
  el.viewerFilename.textContent = 'paper.pdf';
  state.readerNotes = [];
  state.toastTimer = 0;
  t.after(() => { clearTimeout(state.toastTimer); });
  return { doc, storage };
}

test('인용 저장: 잡별로 남고 목록·배지·내보내기 버튼이 살아난다', (t) => {
  const { storage } = setupNotes(t);
  state.readerSelection = '저장할 인용 문장';
  state.readerSelectionPage = 2;
  saveReaderCitation();
  const stored = JSON.parse(storage.getItem(readerNotesKey('job-a')));
  assert.deepEqual(stored.items.map((n) => [n.kind, n.page, n.text]), [['citation', 2, '저장할 인용 문장']]);
  assert.equal(el.readerNotesList.querySelectorAll('li').length, 1);
  assert.match(el.readerNotesList.textContent, /저장할 인용 문장/);
  assert.equal(el.readerNotesBadge.hidden, false);
  assert.equal(el.readerNotesBadge.textContent, '저장 1');
  assert.equal(el.readerNotesCopy.disabled, false);
  assert.equal(el.readerNotesExport.disabled, false);
  assert.equal(el.readerNotesEmpty.hidden, true);
  assert.match(el.toast.textContent, /2페이지 인용을 저장했습니다/);

  // 잡을 다시 열어도(리더 상태 초기화) 목록이 그대로다 — 예전에는 여기서 사라졌다.
  state.readerNotes = [];
  resetReaderForJob();
  assert.equal(state.readerNotes.length, 1);
  assert.equal(el.readerNotesList.querySelectorAll('li').length, 1);
});

test('목록의 페이지 링크는 그 페이지로, 삭제는 저장소와 목록에서 지운다', (t) => {
  const { storage } = setupNotes(t);
  state.readerSelection = '두 번째 쪽 문장';
  state.readerSelectionPage = 2;
  saveReaderCitation();
  el.readerNotesList.querySelector('.reader-note-page').click();
  assert.equal(state.readerPage, 2);
  el.readerNotesList.querySelector('.reader-note-del').click();
  assert.equal(storage.getItem(readerNotesKey('job-a')), null);
  assert.equal(el.readerNotesList.querySelectorAll('li').length, 0);
  assert.equal(el.readerNotesBadge.hidden, true);
  assert.equal(el.readerNotesCopy.disabled, true);
});

test('저장된 하이라이트는 레일을 다시 그릴 때 텍스트 조각 단위로 되살아난다(중복 없이)', (t) => {
  setupNotes(t);
  state.readerNotes = normalizeReaderNotes([
    note({ id: 'h1', kind: 'highlight', page: 1, lang: 'orig', text: 'Block p1-b1' }),
    note({ id: 'h2', kind: 'highlight', page: 1, lang: 'ko', text: 'Block p1-b2' }), // 다른 언어
  ]);
  state.readerAlignments.orig.set(1, alignment(1, ['p1-b1', 'p1-b2']));
  renderReaderDocument();
  const card = el.readerContent.querySelector('[data-block-id="p1-b1"]');
  const marks = card.querySelectorAll('mark.reader-highlight');
  assert.equal(marks.length, 1);
  assert.equal(marks[0].dataset.noteId, 'h1');
  assert.equal(marks[0].textContent, 'Block p1-b1');
  assert.equal(el.readerContent.querySelectorAll('mark.reader-highlight').length, 1, '다른 언어 하이라이트는 칠하지 않는다');
  assert.equal(el.readerContent.querySelectorAll('[data-block-id="p1-b1"]').length, 1, '카드가 복제되지 않는다');

  state.readerRailKey = ''; // 언어 전환처럼 레일을 새로 만든다
  renderReaderDocument();
  assert.equal(el.readerContent.querySelectorAll('mark.reader-highlight').length, 1);

  deleteReaderNote('h1');
  assert.equal(el.readerContent.querySelectorAll('mark.reader-highlight').length, 0);
  assert.equal(el.readerContent.querySelector('[data-block-id="p1-b1"] .reader-map-target').textContent,
    'Block p1-b1', '하이라이트를 지워도 본문은 그대로');
});

test('카드 경계를 넘는 하이라이트도 조각마다 감싸고 머리말은 건너뛴다', (t) => {
  setupNotes(t);
  state.readerNotes = normalizeReaderNotes([
    note({ id: 'h1', kind: 'highlight', page: 1, lang: 'orig', text: 'p1-b1 Block p1' }),
  ]);
  state.readerAlignments.orig.set(1, alignment(1, ['p1-b1', 'p1-b2']));
  renderReaderDocument();
  const marks = el.readerContent.querySelectorAll('mark.reader-highlight');
  assert.deepEqual(marks.map((m) => m.textContent), ['p1-b1', 'Block p1']);
  assert.ok(marks.every((m) => !m.closest('.reader-map-card-head')), '카드 머리말(번호·종류)은 칠하지 않는다');
  assert.equal(el.readerContent.querySelectorAll('.reader-map-card').length, 2);
});

test('Markdown 복사: 클립보드에 내보내기 문서를 넣는다', async (t) => {
  setupNotes(t);
  state.readerSelection = '복사할 문장';
  state.readerSelectionPage = 1;
  saveReaderCitation();
  const copied = [];
  const saved = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', {
    value: { clipboard: { writeText: async (text) => { copied.push(text); } } }, configurable: true,
  });
  t.after(() => {
    if (saved) Object.defineProperty(globalThis, 'navigator', saved);
    else delete globalThis.navigator;
  });
  await copyReaderNotes();
  assert.equal(copied.length, 1);
  assert.match(copied[0], /^# paper\.pdf — 인용·하이라이트/);
  assert.match(copied[0], /> 복사할 문장/);
  assert.match(el.toast.textContent, /Markdown으로 복사했습니다/);
});

test('잡을 삭제하면 그 잡의 인용·하이라이트 저장값도 지운다', async (t) => {
  const { doc, storage } = setupNotes(t);
  saveReaderNotes('job-z', [note()]);
  el.jobList = mount(doc, 'ul');
  el.jobListEmpty = mount(doc, 'p');
  state.jobs = [{ job_id: 'job-z', filename: 'z.pdf', status: 'done' }];
  t.mock.method(globalThis, 'fetch', async (url, init) => ({
    ok: true, status: init && init.method === 'DELETE' ? 204 : 200,
    headers: { get: () => null }, text: async () => '{"jobs":[]}',
  }));
  await deleteJob('job-z');
  assert.equal(storage.getItem(readerNotesKey('job-z')), null);
});

/* ---------------- 런타임: 같은 잡을 연 다른 탭 (frontend-1) ---------------- */
// 다른 탭은 같은 localStorage에 쓴다 — 여기서는 그 탭의 저장을 saveReaderNotes로 흉내 낸다.

const storedNotes = (storage, jobId = 'job-a') => {
  const raw = storage.getItem(readerNotesKey(jobId));
  return raw ? JSON.parse(raw).items : [];
};

test('다른 탭이 그사이 저장한 메모를 덮어쓰지 않는다', (t) => {
  const { storage } = setupNotes(t);
  resetReaderForJob(); // 이 탭이 잡을 열 때는 메모가 없었다
  saveReaderNotes('job-a', [note({ id: 'b1', page: 1, text: '다른 탭의 인용' })]);
  state.readerSelection = '이 탭의 인용';
  state.readerSelectionPage = 2;
  saveReaderCitation();
  assert.deepEqual(storedNotes(storage).map((n) => n.text).sort(), ['다른 탭의 인용', '이 탭의 인용'].sort(),
    '예전에는 이 탭의 사본으로 목록 전체를 덮어써 다른 탭의 인용이 사라졌다');
  assert.equal(el.readerNotesList.querySelectorAll('li').length, 2, '이 탭 목록에도 다른 탭의 메모가 보인다');
  assert.match(el.toast.textContent, /2페이지 인용을 저장했습니다/);
});

test('다른 탭이 지운 메모를 다음 저장이 되살리지 않는다', (t) => {
  const { storage } = setupNotes(t);
  saveReaderNotes('job-a', [note({ id: 'x1', text: '지운 메모' }), note({ id: 'x2', text: '남은 메모' })]);
  resetReaderForJob();
  assert.equal(state.readerNotes.length, 2);
  saveReaderNotes('job-a', [note({ id: 'x2', text: '남은 메모' })]); // 다른 탭이 x1을 지웠다
  state.readerSelection = '새 인용';
  state.readerSelectionPage = 1;
  saveReaderCitation();
  const texts = storedNotes(storage).map((n) => n.text);
  assert.ok(!texts.includes('지운 메모'), texts.join(' | '));
  assert.deepEqual(texts.sort(), ['남은 메모', '새 인용'].sort());
  assert.ok(!el.readerNotesList.querySelector('[data-note-id="x1"]'), '목록에서도 사라진다');
});

test('삭제도 최신 저장값에서 뺀다 — 다른 탭이 새로 저장한 메모는 남는다', (t) => {
  const { storage } = setupNotes(t);
  saveReaderNotes('job-a', [note({ id: 'd1', text: '지울 메모' })]);
  resetReaderForJob();
  saveReaderNotes('job-a', [note({ id: 'd1', text: '지울 메모' }), note({ id: 'd2', text: '다른 탭의 새 메모' })]);
  deleteReaderNote('d1');
  assert.deepEqual(storedNotes(storage).map((n) => n.id), ['d2'],
    '예전에는 이 탭의 사본([d1])에서 지운 빈 목록으로 키를 지워 d2까지 사라졌다');
  assert.deepEqual(state.readerNotes.map((n) => n.id), ['d2']);
  // 다른 탭이 이미 지운 메모를 지우면 저장 없이 화면만 맞춘다
  saveReaderNotes('job-a', []);
  deleteReaderNote('d2');
  assert.deepEqual(state.readerNotes, []);
  assert.equal(el.readerNotesList.querySelectorAll('li').length, 0);
});

test('storage 이벤트: 다른 탭의 저장·삭제를 목록과 하이라이트에 맞춘다', (t) => {
  const { storage } = setupNotes(t);
  saveReaderNotes('job-a', [note({ id: 'h1', kind: 'highlight', page: 1, lang: 'orig', text: 'Block p1-b1' })]);
  state.readerNotes = loadReaderNotes('job-a'); // 잡을 열 때 읽은 목록
  state.readerAlignments.orig.set(1, alignment(1, ['p1-b1', 'p1-b2']));
  renderReaderDocument();
  const marks = () => el.readerContent.querySelectorAll('mark.reader-highlight')
    .map((m) => [m.dataset.noteId, m.textContent]);
  assert.deepEqual(marks(), [['h1', 'Block p1-b1']]);

  // 다른 탭: h1을 지우고 h2를 칠했다
  saveReaderNotes('job-a', [note({ id: 'h2', kind: 'highlight', page: 1, lang: 'orig', text: 'Block p1-b2' })]);
  onReaderNotesStorage({ key: readerNotesKey('job-a') });
  assert.deepEqual(state.readerNotes.map((n) => n.id), ['h2']);
  assert.deepEqual(marks(), [['h2', 'Block p1-b2']], '사라진 하이라이트는 걷고 새 하이라이트를 칠한다');
  assert.equal(el.readerContent.querySelector('[data-block-id="p1-b1"] .reader-map-target').textContent,
    'Block p1-b1', '걷어도 본문은 그대로');
  assert.deepEqual(el.readerNotesList.querySelectorAll('li').map((li) => li.dataset.noteId), ['h2']);

  // 다른 잡의 키는 무시하고, 저장소 전체 비우기(key=null)는 다시 읽는다
  storage.setItem(readerNotesKey('job-b'), JSON.stringify({ v: 1, updated: 1, items: [note({ id: 'zz' })] }));
  onReaderNotesStorage({ key: readerNotesKey('job-b') });
  assert.deepEqual(state.readerNotes.map((n) => n.id), ['h2']);
  storage.clear();
  onReaderNotesStorage({ key: null });
  assert.deepEqual(state.readerNotes, []);
  assert.deepEqual(marks(), []);
  assert.equal(el.readerNotesBadge.hidden, true);
});

/* ---------------- 런타임: 삭제 뒤 키보드 포커스 (frontend-6) ---------------- */

// [선택 문장 도구] details 안에 목록을 둔다(실제 index.html과 같은 자리).
function notesInTools(doc) {
  const tools = mount(doc, 'details');
  const summary = doc.createElement('summary');
  tools.append(summary, el.readerNotesList);
  return summary;
}

test('목록에서 지우면 포커스가 같은 자리의 다음 삭제 버튼으로, 다 지우면 도구 제목으로 간다', (t) => {
  const { doc } = setupNotes(t);
  const summary = notesInTools(doc);
  saveReaderNotes('job-a', [
    note({ id: 'n1', page: 1, text: '첫째' }), note({ id: 'n2', page: 2, text: '둘째' }),
    note({ id: 'n3', page: 3, text: '셋째' }),
  ]);
  resetReaderForJob();
  const row = (id) => el.readerNotesList.querySelector(`[data-note-id="${id}"]`);
  const del = (id) => row(id).querySelector('.reader-note-del');
  const third = row('n3');

  del('n2').focus();
  del('n2').click();
  assertSameNode(assert, row('n3'), third, '남은 줄은 다시 만들지 않는다');
  assertSameNode(assert, document.activeElement, del('n3'),
    '가운데 줄을 지우면 같은 자리(다음 줄)의 삭제 버튼으로 — 예전에는 body로 날아갔다');

  del('n3').click(); // 마지막 줄 — 바로 앞 줄로
  assertSameNode(assert, document.activeElement, del('n1'));

  del('n1').click(); // 목록이 비면 도구 제목으로
  assert.equal(el.readerNotesList.querySelectorAll('li').length, 0);
  assertSameNode(assert, document.activeElement, summary);
});

test('다른 탭의 변경으로 목록을 다시 맞춰도 남은 줄의 포커스는 그대로다', (t) => {
  const { doc } = setupNotes(t);
  notesInTools(doc);
  saveReaderNotes('job-a', [note({ id: 'k1', page: 1, text: '하나' }), note({ id: 'k2', page: 2, text: '둘' })]);
  resetReaderForJob();
  const page = el.readerNotesList.querySelector('[data-note-id="k2"] .reader-note-page');
  page.focus();
  saveReaderNotes('job-a', [
    note({ id: 'k0', page: 1, text: '다른 탭의 새 메모', at: 0 }),
    note({ id: 'k2', page: 2, text: '둘' }),
  ]);
  onReaderNotesStorage({ key: readerNotesKey('job-a') });
  assert.deepEqual(el.readerNotesList.querySelectorAll('li').map((li) => li.dataset.noteId), ['k0', 'k2']);
  assertSameNode(assert, document.activeElement, page, '포커스가 있던 줄은 옮기지도 다시 만들지도 않는다');
  renderReaderNotes(); // 바뀐 것이 없으면 아무것도 건드리지 않는다
  assertSameNode(assert, document.activeElement, page);
});

/* ---------------- 저장 공간이 찼을 때 (frontend-8) ---------------- */

// 메모 하나가 약 1.4천 자인 잡 저장값과 그 크기(키+값 — 가짜 저장소의 쿼터 단위).
const bulky = (id, updated) => JSON.stringify({ v: 1, updated, items: [note({ id, text: '가'.repeat(1400) })] });
const entrySize = (jobId, updated) => readerNotesKey(jobId).length + bulky('x1', updated).length;

// 다른 잡 셋(old-a가 가장 오래됨)으로 거의 찬 저장소 — 새 잡 하나는 하나를 지워야 들어간다.
function fullStorage(t) {
  const quota = entrySize('old-a', 1000) * 3 + entrySize('job-new', Date.now()) / 2 + 40;
  const storage = installFakeStorage(t, { quota });
  storage.setItem(readerNotesKey('old-b'), bulky('b1', 2000));
  storage.setItem(readerNotesKey('old-a'), bulky('a1', 1000));
  storage.setItem(readerNotesKey('old-c'), bulky('c1', 3000));
  storage.setItem('uocr-theme', 'dark');
  return storage;
}

test('storeReaderNotes: 저장 공간이 차면 가장 오래 손대지 않은 다른 잡의 메모부터 지우고 다시 저장한다', (t) => {
  const storage = fullStorage(t);
  const result = storeReaderNotes('job-new', [note({ id: 'n1', text: '나'.repeat(1400) })]);
  assert.deepEqual(result, { ok: true, evicted: 1 }, '예전에는 정리 없이 false — 이후 모든 저장이 실패했다');
  const keys = storage.keys();
  assert.ok(!keys.includes(readerNotesKey('old-a')), '가장 오래 손대지 않은 잡의 메모를 지운다');
  for (const key of [readerNotesKey('old-b'), readerNotesKey('old-c'), readerNotesKey('job-new'), 'uocr-theme']) {
    assert.ok(keys.includes(key), key);
  }
  assert.equal(loadReaderNotes('job-new').length, 1);
  // 자리가 있으면 아무것도 지우지 않는다
  assert.deepEqual(storeReaderNotes('job-new', [note({ id: 'n1', text: '짧은 메모' })]), { ok: true, evicted: 0 });
});

test('storeReaderNotes: 쿼터가 아닌 실패(저장소 차단)는 다른 잡의 메모를 지우지 않는다', (t) => {
  const storage = createFakeStorage();
  storage.setItem(readerNotesKey('old-a'), bulky('a1', 1000));
  const setItem = storage.setItem;
  storage.setItem = (key, value) => {
    if (key === readerNotesKey('job-new')) {
      const err = new Error('SecurityError');
      err.name = 'SecurityError';
      throw err;
    }
    return setItem(key, value);
  };
  const saved = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  Object.defineProperty(globalThis, 'localStorage', { value: storage, configurable: true, writable: true });
  t.after(() => {
    if (saved) Object.defineProperty(globalThis, 'localStorage', saved);
    else delete globalThis.localStorage;
  });
  assert.deepEqual(storeReaderNotes('job-new', [note()]), { ok: false, evicted: 0 });
  assert.ok(storage.keys().includes(readerNotesKey('old-a')));
  assert.equal(saveReaderNotes('job-new', [note()]), false);
});

test('인용 저장: 자리를 만들려고 다른 문서의 메모를 지웠으면 저장 안내에 알린다', (t) => {
  setupNotes(t);
  const storage = fullStorage(t);
  state.readerSelection = '나'.repeat(1400);
  state.readerSelectionPage = 1;
  saveReaderCitation();
  assert.ok(!storage.keys().includes(readerNotesKey('old-a')));
  assert.equal(JSON.parse(storage.getItem(readerNotesKey('job-a'))).items.length, 1);
  assert.match(el.toast.textContent, /인용을 저장했습니다.*문서 1개의 메모를 지웠습니다/);
});

test('문서 하나의 상한을 넘겨 오래된 메모를 지웠으면 저장 안내에 몇 개인지 알린다', (t) => {
  setupNotes(t);
  saveReaderNotes('job-a', Array.from({ length: READER_NOTES_MAX }, (_, i) => note({ id: `x${i}`, text: `t${i}` })));
  state.readerSelection = '하나 더';
  state.readerSelectionPage = 1;
  saveReaderCitation();
  const ids = loadReaderNotes('job-a').map((n) => n.id);
  assert.equal(ids.length, READER_NOTES_MAX);
  assert.ok(!ids.includes('x0'));
  assert.match(el.toast.textContent, /인용을 저장했습니다.*200개.*가장 오래된 메모 1개를 지웠습니다/);
  assert.ok(el.toast.classList.contains('warn'));
});

test('자리를 다 비워도 저장하지 못하면 다른 문서의 메모를 되돌려 놓는다', (t) => {
  setupNotes(t);
  const storage = fullStorage(t);
  const before = ['old-a', 'old-b', 'old-c'].map((id) => storage.getItem(readerNotesKey(id)));
  assert.deepEqual(storeReaderNotes('job-new', Array.from({ length: 5 },
    (_, i) => note({ id: `n${i}`, text: `${i}${'나'.repeat(1900)}` }))), { ok: false, evicted: 0 });
  assert.deepEqual(['old-a', 'old-b', 'old-c'].map((id) => storage.getItem(readerNotesKey(id))), before);
  assert.equal(storage.getItem(readerNotesKey('job-new')), null);
});

for (const [name, remote] of [['이 탭에서 지운', false], ['다른 곳에서 지운', true]]) {
  test(`${name} 작업의 메모도 몇 개를 지웠는지 알린다`, (t) => {
    const { doc } = setupNotes(t);
    for (const key of Object.keys(EL_IDS)) if (!el[key]) el[key] = mount(doc, 'div');
    el.qaSuggestions = [];
    saveReaderNotes('job-a', [note(), note({ id: 'n2', text: '둘' })]);
    closeDeletedJob('job-a', { remote });
    assert.deepEqual(loadReaderNotes('job-a'), []);
    assert.match(el.toast.textContent, /메모 2개를 .*지웠습니다/);
    if (remote) assert.match(el.toast.textContent, /삭제되었습니다/);
    el.toast.textContent = '';
    closeDeletedJob('job-b', { remote });
    assert.equal(el.toast.textContent, '', '메모가 없으면 알리지 않는다');
  });
}
