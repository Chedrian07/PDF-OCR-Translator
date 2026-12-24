// 본문에서 찾기 — 순수 규칙 + 실제 js/reader-find.js 런타임(가짜 DOM·가짜 타이머).
//
//   node --test frontend/tests/reader-find.test.mjs
//
// 본문 레일은 현재 페이지 주변만 그려 브라우저의 찾기가 나머지를 놓친다. 지키는 계약:
//  · 이미 받은 현재 언어의 본문 전체에서 찾는다. 자모가 풀린 한글과 대소문자를 구별하지 않는다.
//  · Enter/Shift+Enter로 돌고, 다른 페이지면 리더의 페이지 이동으로 간다.
//  · 결과 표시는 본문 DOM을 바꾸지 않는다 — 선택·하이라이트·수식이 그대로다.
//  · 언어나 작업이 바뀌면 비우고, 같은 언어의 본문이 새로 오면 다시 센다.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  SEARCH_BREAK, foldSearchText, htmlSearchText, pairSearchMatches, searchMatches,
} from '../js/core.js';
import { el, state } from '../js/state.js';
import {
  READER_FIND_DELAY_MS, clearReaderFind, onReaderFindInput, onReaderFindKey, releaseReaderFindWindow,
  stepReaderFind,
} from '../js/reader-find.js';
import {
  highlightReaderSelection, onRailLateLayout, renderRailPage, renderReaderDocument, resetReaderForJob,
  restoreReaderMeasureAnchor,
} from '../js/reader.js';
import { installFakeStorage, mount } from './helpers/fake-dom.mjs';
import { alignment, setupReader } from './helpers/reader-setup.mjs';

/* ---------------- 순수 규칙 ---------------- */

test('foldSearchText: 자모가 풀린 한글·대소문자·줄바꿈을 구별하지 않는다', () => {
  assert.equal(foldSearchText('논문  Attention\n모델'.normalize('NFD')), '논문 attention 모델');
  assert.equal(foldSearchText('ΟΔΟΣ'), foldSearchText('οδος'));
});

test('htmlSearchText: 글자만 남기고 문단 경계는 잇지 않으며 수식은 뺀다', () => {
  const text = htmlSearchText('<section class="doc-page" data-page="1"><h1>Long\nTitle</h1>'
    + '<p>a &lt;b&gt; <em>R&amp;D</em> <span class="math-inline">\\left( x</span> end&#x27;s</p>'
    + '<div class="math-display">\\sum</div><table><tr><td>one</td><td>two</td></tr></table></section>');
  assert.equal(searchMatches(text, 'long title').length, 1);
  assert.equal(searchMatches(text, 'a <b> r&d').length, 1);
  assert.equal(searchMatches(text, "end's").length, 1);
  assert.equal(searchMatches(text, 'title a').length, 0, '문단을 건너 맞지 않는다');
  assert.equal(searchMatches(text, 'onetwo').length, 0);
  assert.equal(searchMatches(text, 'left').length, 0, '수식의 TeX 명령은 본문이 아니다');
  assert.equal(searchMatches(text, 'sum').length, 0);
});

test('searchMatches: 겹치지 않게 센다', () => {
  assert.deepEqual(searchMatches('aaaa', 'aa'), [0, 2]);
  assert.deepEqual(searchMatches('abc', ''), []);
});

test('pairSearchMatches: 앞뒤 글자가 같은 자리끼리, 구별할 수 없으면 순서대로 잇는다', () => {
  const pair = (source, shown, needle) => pairSearchMatches(
    shown, searchMatches(shown, needle), source, searchMatches(source, needle), needle.length,
  );
  const source = 'the model is big. a model is small.';
  assert.deepEqual(pair(source, 'extra model. a model is small. the model is big.', 'model'), [2, 1]);
  assert.deepEqual(pair('x x x', 'x x x', 'x'), [0, 1, 2]);
  assert.deepEqual(pair(source, '', 'model'), [-1, -1]);
});

test('pairSearchMatches: 화면의 한 자리는 한 결과에만 잇고, 짝이 없으면 -1이다', () => {
  const pair = (source, shown, needle) => pairSearchMatches(
    shown, searchMatches(shown, needle), source, searchMatches(source, needle), needle.length,
  );
  assert.deepEqual(pair('first model here. second model there.', 'second model there.', 'model'), [-1, 0]);
  assert.deepEqual(pair('first model here. second model there.', 'first model here.', 'model'), [0, -1]);
  // 앞의 것이 빠지고 똑같은 글이 되풀이돼도 앞에서 뒤로 간다
  const line = 'the very same model sentence is written here once more. ';
  // 한 낱말뿐인 제목은 그 제목과, 경계를 적는 방식이 달라도 잇는다
  const gap = `${SEARCH_BREAK} ${SEARCH_BREAK}`;
  assert.deepEqual(pair(`a model.${gap}Model${gap}`, `${SEARCH_BREAK}Model`, 'odel'), [-1, 0]);
  assert.deepEqual(pair(`intro model. ${line}${line}`, `${line}${line}`, 'model'), [-1, 0, 1]);
});

/* ---------------- 런타임 ---------------- */

function setup(t, texts, { ko = null, noHighlightApi = false } = {}) {
  const doc = setupReader(t, { total: texts.length });
  installFakeStorage(t);
  for (const key of ['readerFind', 'readerFindStatus', 'readerNotesList', 'viewerFilename']) el[key] = mount(doc, 'div');
  for (const key of ['readerFindPrev', 'readerFindNext', 'readerFindClear', 'viewerToggleNav', 'viewerToggleRail']) {
    el[key] = mount(doc, 'button');
  }
  el.readerFindInput = mount(doc, 'input');
  el.readerFindInput.value = '';
  const pages = (list) => list.map((text, i) => ({
    page: i + 1, html: `<section class="doc-page" data-page="${i + 1}"><p>${text}</p></section>`,
  }));
  state.readerPages = { orig: pages(texts), ko: ko && pages(ko) };
  // 레일에는 정렬 카드로 그린다 — 가짜 DOM은 HTML을 파싱하지 않는다.
  const cards = (list) => new Map(list.map((text, i) => {
    const data = alignment(i + 1, [`p${i + 1}`]);
    data.blocks[0].source = text;
    data.blocks[0].target = text;
    return [i + 1, data];
  }));
  state.readerAlignments = { orig: cards(texts), ko: ko ? cards(ko) : new Map() };
  const saved = {};
  for (const key of ['CSS', 'Highlight', 'StaticRange']) saved[key] = Object.getOwnPropertyDescriptor(globalThis, key);
  const painted = new Map();
  if (!noHighlightApi) {
    globalThis.CSS = { escape: String, highlights: painted };
    globalThis.StaticRange = class { constructor(init) { Object.assign(this, init); } };
    globalThis.Highlight = class {
      constructor(...ranges) { this.ranges = ranges; }
      add(range) { this.ranges.push(range); }
      get size() { return this.ranges.length; }
    };
  }
  doc.createRange = () => ({
    setStart(node, offset) { this.startContainer = node; this.startOffset = offset; },
    setEnd() {},
    getBoundingClientRect: () => ({ top: 0, bottom: 0, left: 0, right: 0, height: 0 }),
  });
  t.mock.timers.enable({ apis: ['setTimeout'] });
  t.after(() => {
    clearReaderFind();
    t.mock.timers.reset();
    for (const [key, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, key, desc); else delete globalThis[key];
    }
  });
  resetReaderFindScope();
  renderReaderDocument();
  const type = (text) => {
    el.readerFindInput.value = text;
    onReaderFindInput();
    t.mock.timers.tick(READER_FIND_DELAY_MS);
  };
  const key = (name, extra = {}) => {
    const ev = {
      key: name, prevented: false, stopped: false,
      preventDefault() { this.prevented = true; }, stopPropagation() { this.stopped = true; }, ...extra,
    };
    onReaderFindKey(ev);
    return ev;
  };
  const marked = (name) => (painted.get(name)?.ranges || [])
    .map((r) => [r.startContainer.data.slice(r.startOffset, r.endOffset),
      Number(r.startContainer.parentElement.closest('.reader-rail-page').dataset.page)]);
  return { doc, type, key, painted, marked };
}

// 앞 테스트의 검색 범위(작업·언어)가 이번 테스트로 이어지지 않게 한다.
function resetReaderFindScope() {
  const id = state.currentJobId;
  state.currentJobId = 'other-job';
  const { readerPages, readerAlignments } = state;
  renderReaderDocument();
  state.currentJobId = id;
  Object.assign(state, { readerPages, readerAlignments, readerRailKey: '', readerStackKey: '' });
}

const status = () => el.readerFindStatus.textContent;

test('입력이 멈추면 문서 전체에서 세고, 아직 그리지 않은 페이지로도 간다', (t) => {
  const texts = Array.from({ length: 12 }, (_, i) => `page ${i + 1}`);
  texts[9] = 'the Transformer model';
  texts[11] = 'transformer again, TRANSFORMER';
  const { type, key } = setup(t, texts);
  type('transformer');
  assert.equal(status(), '1 / 3');
  assert.equal(state.readerPage, 10);
  key('Enter');
  assert.equal(status(), '2 / 3');
  assert.equal(state.readerPage, 12);
  key('Enter');
  assert.equal(status(), '3 / 3');
  key('Enter');
  assert.equal(status(), '1 / 3', '끝에서 처음으로 돈다');
  assert.equal(state.readerPage, 10);
  key('Enter', { shiftKey: true });
  assert.equal(status(), '3 / 3');
  stepReaderFind(-1);
  assert.equal(status(), '2 / 3');
});

test('보고 있는 페이지부터 찾고, 검색어를 이어 써도 그 자리에 머문다', (t) => {
  const { type } = setup(t, ['attend', 'x', 'attention', 'attentive', 'x']);
  state.readerPage = 3;
  type('att');
  assert.equal(status(), '2 / 3');
  type('attent');
  assert.equal(status(), '1 / 2');
  assert.equal(state.readerPage, 3);
  type('attentiv');
  assert.equal(state.readerPage, 4);
});

test('자모가 풀린 본문에서도 찾고 그 글자를 정확히 칠한다', (t) => {
  const { type, marked } = setup(t, ['첫 논문의 결론과 논문'.normalize('NFD')]);
  type('논문');
  assert.equal(status(), '1 / 2');
  assert.deepEqual(marked('reader-find').map(([text, page]) => [text.normalize('NFC'), page]), [['논문', 1]]);
  assert.deepEqual(marked('reader-find-current').map(([text]) => text.normalize('NFC')), ['논문']);
});

test('표시는 본문 DOM을 바꾸지 않고, 하이라이트로 글자가 나뉘어도 다시 찾아 칠한다', (t) => {
  const { doc, type, marked } = setup(t, ['Alpha model beta model']);
  const target = el.readerContent.querySelector('.reader-map-target');
  const node = target.firstChild;
  type('model');
  assert.equal(target.childNodes.length, 1);
  assert.ok(target.firstChild === node);
  assert.equal(marked('reader-find').length + marked('reader-find-current').length, 2);
  // 첫 결과의 한가운데까지 하이라이트한다
  const range = {
    startContainer: node, startOffset: 0, endContainer: node, endOffset: 8, commonAncestorContainer: node,
    intersectsNode: (n) => n === node,
  };
  globalThis.getSelection = () => ({
    isCollapsed: false, rangeCount: 1, getRangeAt: () => range, toString: () => 'Alpha mo', removeAllRanges() {},
  });
  t.after(() => { delete globalThis.getSelection; });
  state.readerSelection = 'Alpha mo';
  state.readerSelectionPage = 1;
  highlightReaderSelection();
  assert.equal(target.querySelectorAll('mark.reader-highlight').length, 1);
  assert.equal(target.textContent, 'Alpha model beta model');
  assert.equal(status(), '1 / 2');
  assert.equal(marked('reader-find-current').length, 1);
  assert.deepEqual(marked('reader-find'), [['model', 1]], '나뉜 뒤의 글자 노드를 가리킨다');
});

test('페이지를 다시 그리면 결과 표시도 다시 칠한다', (t) => {
  const { type, painted } = setup(t, ['one model']);
  type('model');
  const before = painted.get('reader-find-current').ranges[0].startContainer;
  renderRailPage(1);
  const after = painted.get('reader-find-current').ranges[0].startContainer;
  assert.ok(before !== after && after.isConnected);
});

test('없으면 "결과 없음", 지우면 표시와 결과 수를 비운다', (t) => {
  const { doc, type, painted, key } = setup(t, ['one model']);
  type('zzz');
  assert.equal(status(), '결과 없음');
  assert.equal(el.readerFindNext.disabled, true);
  assert.equal(key('Enter').prevented, true);
  type('model');
  assert.equal(el.readerFindNext.disabled, false);
  assert.equal(el.readerFindClear.hidden, false);
  const esc = key('Escape');
  assert.ok(esc.prevented && esc.stopped, '검색어를 지우는 Escape가 뷰어를 닫지 않는다');
  assert.equal(el.readerFindInput.value, '');
  assert.equal(status(), '');
  assert.equal(painted.size, 0);
  assert.equal(el.readerFindClear.hidden, true);
  assert.ok(doc.activeElement === el.readerFindInput);
  const again = key('Escape');
  assert.ok(!again.prevented && !again.stopped, '비어 있으면 뷰어의 Escape를 막지 않는다');
});

test('Enter는 기다리던 검색을 바로 하고, 한글 조합 중의 Enter는 넘긴다', (t) => {
  const { key } = setup(t, ['논문 논문']);
  el.readerFindInput.value = '논문';
  onReaderFindInput();
  key('Enter', { isComposing: true });
  assert.equal(status(), '');
  key('Enter');
  assert.equal(status(), '1 / 2', '첫 Enter가 첫 결과를 건너뛰지 않는다');
  t.mock.timers.tick(READER_FIND_DELAY_MS);
  assert.equal(status(), '1 / 2');
});

test('찾은 말을 지웠다 다시 쓰고 바로 Enter를 눌러도 다음 결과로 간다', (t) => {
  const { type, key } = setup(t, ['논문 논문']);
  type('논문');
  el.readerFindInput.value = '논';
  onReaderFindInput();
  el.readerFindInput.value = '논문';
  onReaderFindInput();
  key('Enter');
  assert.equal(status(), '2 / 2');
});

test('언어를 바꾸면 비우고, 작업을 바꿔도 비운다', (t) => {
  const { type, painted } = setup(t, ['one model'], { ko: ['한 모델'] });
  type('model');
  state.currentLang = 'ko';
  renderReaderDocument();
  assert.equal(el.readerFindInput.value, '');
  assert.equal(status(), '');
  assert.equal(painted.size, 0);
  type('모델');
  assert.equal(status(), '1 / 1');
  state.currentJobId = 'job-b';
  resetReaderForJob();
  assert.equal(el.readerFindInput.value, '');
  assert.equal(status(), '');
});

test('본문을 받기 전에 입력한 검색은 본문이 오면 센다. 새 번역본이 와도 다시 센다', (t) => {
  const { type } = setup(t, ['one model']);
  const { orig } = state.readerPages;
  state.readerPages.orig = null;
  type('model');
  assert.match(status(), /불러오는 중/);
  state.readerPages.orig = orig;
  renderReaderDocument();
  assert.equal(status(), '0 / 1', '저절로 온 본문으로 화면을 옮기지 않는다');
  stepReaderFind(1);
  assert.equal(status(), '1 / 1');
  state.readerPages.orig = [{
    page: 1, html: '<section class="doc-page" data-page="1"><p>one model model</p></section>',
  }];
  renderReaderDocument();
  assert.match(status(), /\/ 2$/);
});

test('CSS 하이라이트를 모르는 브라우저는 찾은 문단을 표시한다', (t) => {
  const { type } = setup(t, ['one model'], { noHighlightApi: true });
  type('model');
  const card = el.readerContent.querySelector('.is-find-hit');
  assert.equal(card?.textContent, 'one model');
  type('zzz');
  assert.equal(el.readerContent.querySelector('.is-find-hit'), null);
});

test('아직 그리지 않은 페이지는 불러오는 중이라고 하지 않는다', (t) => {
  setup(t, Array.from({ length: 12 }, (_, i) => `page ${i + 1}`));
  state.readerAlignments.orig = new Map();
  state.readerRailKey = '';
  renderReaderDocument();
  const pending = el.readerContent.querySelector('[data-page="9"] .reader-rail-pending');
  assert.doesNotMatch(pending.textContent, /불러오는 중/);
  assert.match(pending.textContent, /이동하면/);
});

test('본문에는 있으나 좌표 카드에 없는 결과는 그렇다고 알린다', (t) => {
  const { type, painted } = setup(t, ['one model']);
  state.readerAlignments.orig.get(1).blocks[0].source = 'one';
  state.readerAlignments.orig.get(1).blocks[0].target = 'one';
  type('model');
  assert.equal(status(), '1 / 1');
  renderRailPage(1);
  assert.equal(status(), '1 / 1 · 카드에 없음');
  assert.equal(painted.size, 0);
});

test('카드가 같은 말의 일부만 실으면, 실리지 않은 결과는 다른 자리를 가리키지 않고 그렇다고 알린다', (t) => {
  const { type, key, marked } = setup(t, ['first model here. second model there.']);
  const [block] = state.readerAlignments.orig.get(1).blocks;
  block.source = 'second model there.';
  renderRailPage(1);
  type('model');
  assert.equal(status(), '1 / 2 · 카드에 없음');
  assert.deepEqual(marked('reader-find-current'), []);
  assert.deepEqual(marked('reader-find'), [['model', 1]]);
  key('Enter');
  assert.equal(status(), '2 / 2');
  assert.deepEqual(marked('reader-find-current'), [['model', 1]]);
});

// 결과로 옮긴 뒤 좌표 카드·그림이 늦게 와 결과가 창 아래로 밀린 상황.
function pushedBelow(t) {
  const { doc, type } = setup(t, ['one model']);
  const saved = Object.getOwnPropertyDescriptor(globalThis, 'innerHeight');
  globalThis.innerHeight = 700;
  t.after(() => {
    if (saved) Object.defineProperty(globalThis, 'innerHeight', saved); else delete globalThis.innerHeight;
  });
  let top = 300;
  doc.createRange = () => ({
    setStart(node, offset) { this.startContainer = node; this.startOffset = offset; },
    setEnd() {},
    getBoundingClientRect: () => ({ top, bottom: top + 18, left: 0, right: 0, height: 18 }),
  });
  const shown = [];
  el.readerContent.scrollIntoView = () => shown.push(top);
  type('model');
  assert.deepEqual(shown, [], '이미 보이는 결과는 작업 화면을 옮기지 않는다');
  el.readerContent.scrollTop = 0;
  top = 720;
  return shown;
}

test('카드나 그림이 늦게 와 결과가 창 아래로 밀리면 레일과 작업 화면이 함께 따라간다', (t) => {
  const shown = pushedBelow(t);
  onRailLateLayout();
  assert.equal(el.readerContent.scrollTop, 720);
  assert.deepEqual(shown, [720]);
});

test('원문 면을 다시 잰 뒤에도 결과를 창 안에 둔다', (t) => {
  const shown = pushedBelow(t);
  state.readerBands = [{ page: 1, top: 0, height: 500 }];
  restoreReaderMeasureAnchor({ page: 1, fraction: 0 });
  assert.equal(el.readerContent.scrollTop, 720);
  assert.deepEqual(shown, [720]);
});

test('옮겨 온 뒤 사용자가 화면을 움직였으면 작업 화면은 되돌리지 않는다', (t) => {
  const shown = pushedBelow(t);
  releaseReaderFindWindow();
  onRailLateLayout();
  assert.equal(el.readerContent.scrollTop, 720, '레일 안에서는 계속 따라간다');
  assert.deepEqual(shown, []);
});
