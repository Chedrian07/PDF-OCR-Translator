import { ICON, READER_NOTE_MAX_CHARS, READER_NOTES_MAX, readerNotesKey } from './constants.js';
import {
  addReaderNote, answerNoteText, readerNoteKindLabel, readerNoteLabel, readerNotesMarkdown, removeReaderNote,
} from './core.js';
import { el, state } from './state.js';
import { copyTextToClipboard, downloadTextFile, h, showToast } from './ui.js';
import { loadReaderNotes, saveReaderNotes, storeReaderNotes } from './notes.js';
import { prefillQaPageFromReader } from './qa.js';
import { questionPanel, selectedText } from './research-panel.js';
import { activateTab } from './tabs.js';
import { readerLangKey } from './reader-document.js';
import { setReaderPage } from './reader-scroll.js';
import { repaintReaderFind } from './reader-find.js';

export function updateReaderResearchTools() {
  const selected = (state.readerSelection || '').trim();
  const hasSelection = !!selected;
  el.readerExplain.disabled = !hasSelection;
  el.readerHighlight.disabled = !hasSelection;
  el.readerCite.disabled = !hasSelection;
  el.readerSelection.classList.toggle('has-selection', hasSelection);
  el.readerSelection.textContent = hasSelection
    ? `“${selected.slice(0, 180)}${selected.length > 180 ? '…' : ''}”`
    : '오른쪽 텍스트에서 문장을 선택하세요.';
}

// 마지막으로 잡은 레일 선택 범위. [선택 문장 도구]를 펼치려고 summary를 누르면 브라우저가
// 문서 선택을 지운다 — 그 뒤 [하이라이트]를 눌러도 칠할 범위가 남아 있도록 복제해 둔다.
let readerRange = null;

// 선택 문장 도구를 '선택 없음'으로 되돌린다. 선택이 걸린 레일 DOM을 다시 그리면(언어 전환·
// 레일 재구성·그 페이지 재렌더) 브라우저 선택은 사라지는데 도구에는 옛 문장이 남아, [인용
// 저장]이 다른 언어 레일에서 고른 문장을 지금 언어로 저장했다(frontend-7).
export function clearReaderSelection() {
  readerRange = null;
  state.readerSelectionParts = null;
  if (!state.readerSelection) return;
  state.readerSelection = '';
  state.readerSelectionPage = state.readerPage;
  updateReaderResearchTools();
}

// 레일 조각(root)을 다시 그리기 직전 — 선택이 그 안에 걸려 있으면 함께 버린다.
export function dropReaderSelectionIn(root, page) {
  if (!state.readerSelection) return;
  const range = readerRange;
  const inside = range && range.startContainer
    ? root.contains(range.startContainer) || root.contains(range.endContainer)
    : state.readerSelectionPage === page;
  if (inside) clearReaderSelection();
}

// 브라우저의 선택이 모두 본문 안에 있으면 그 범위, 아니면 null.
function selectedReaderRange() {
  const selection = window.getSelection && window.getSelection();
  if (!selection || selection.isCollapsed || !selection.rangeCount) return null;
  const range = selection.getRangeAt(0);
  return el.readerContent.contains(range.commonAncestorContainer) ? range : null;
}

function liveReaderRange() {
  const selection = window.getSelection && window.getSelection();
  const range = selectedReaderRange();
  if (range) return { range, selection };
  // 저장해 둔 범위는 그 DOM이 바뀌면 접힌다(live range) — 접힌 범위로는 칠할 것이 없다.
  const saved = readerRange;
  if (saved && !saved.collapsed && saved.startContainer.isConnected && saved.endContainer.isConnected
      && el.readerContent.contains(saved.commonAncestorContainer)) {
    return { range: saved, selection };
  }
  return null;
}

export function captureReaderSelection() {
  const range = selectedReaderRange();
  let text = '';
  let page = state.readerPage;
  readerRange = null;
  if (range) {
    readerRange = typeof range.cloneRange === 'function' ? range.cloneRange() : range;
    // selection.toString()은 카드 머리말('02 본문 원문 보기')과 KaTeX 내부 글자(MathML+HTML
    // 두 벌)까지 섞는다 — 설명·인용에 쓸 문장은 본문만, 수식은 원래 TeX로 만든다.
    text = (rangeReadableText(range) || window.getSelection().toString()).replace(/\s+/g, ' ').trim()
      .slice(0, 2000);
    const start = range.startContainer.nodeType === 1
      ? range.startContainer
      : range.startContainer.parentElement;
    const section = start && start.closest && start.closest('.reader-rail-page[data-page]');
    if (section) page = Number(section.dataset.page) || page;
  }
  state.readerSelectionParts = null;
  if (text && state.viewerOpen) {
    // Keep a separate physical page and verbatim excerpt for each part of the range.
    const sections = [...el.readerContent.querySelectorAll('.reader-rail-page[data-page]')]
      .filter(node => range.intersectsNode(node));
    if (sections.length > 1) {
      const parts = sections.map(node => ({
        page: Number(node.dataset.page),
        quote: rangeReadableText(range, node).replace(/\s+/g, ' ').trim(),
      })).filter(part => part.quote);
      if (parts.length) {
        page = parts[0].page;
        text = parts.map(part => part.quote).join('\n\n');
        state.readerSelectionParts = parts;
      }
    }
    selectedText(text, page, readerLangKey(), state.readerSelectionParts);
  }
  state.readerSelection = text;
  state.readerSelectionPage = page;
  state.readerSelectionLang = readerLangKey(); // 선택한 레일의 언어 — 저장 시점의 언어가 아니다
  updateReaderResearchTools();
}

// 터치 핸들로 잡은 선택과 본문 밖에서 마우스를 놓은 선택은 본문에 mouseup·keyup이 오지 않는다.
// 선택이 이만큼 멈춰 있으면 잡는다.
export const SELECTION_SETTLE_MS = 150;
let selectionTimer = 0;
let mouseHeld = false;

export function onSelectionChange() {
  clearTimeout(selectionTimer);
  if (!mouseHeld) selectionTimer = setTimeout(captureSettledSelection, SELECTION_SETTLE_MS);
}

// 마우스를 누르고 있는 동안에는 잡지 않는다 — 도구에 문장이 채워지면 끌고 있는 본문의 높이가 바뀐다.
export function onSelectionMouse(ev) {
  if (ev.button) return; // 주 버튼만 — 오른쪽 버튼의 mouseup은 메뉴가 가져갈 수 있다
  mouseHeld = ev.type === 'mousedown';
  onSelectionChange();
}

// 접힌 선택은 무시한다 — 도구를 누르면 브라우저가 선택을 지우지만 잡아 둔 문장은 쓸 수 있어야 한다.
function captureSettledSelection() {
  const range = selectedReaderRange();
  if (!range) return;
  const seen = readerRange;
  if (seen && ['startContainer', 'startOffset', 'endContainer', 'endOffset']
    .every((key) => seen[key] === range[key])) return;
  captureReaderSelection();
}

export function openReaderQa(prompt, page = state.readerPage) {
  if (state.viewerOpen) {
    const lang = state.readerSelectionLang;
    const quote = state.readerSelection;
    questionPanel(quote && page === state.readerSelectionPage ? {
      page, lang, quote, translation_run_id: lang === 'ko' ? state.researchDocument?.translation_run_id : null,
      parts: state.readerSelectionParts,
    } : null);
  } else activateTab('qa');
  // "선택 설명"은 일반 탭 자동 프리필과 달리 명시적 사용자 동작이다. 과거에
  // QA 페이지를 수정했어도 실제 선택이 속한 페이지를 강제로 사용한다.
  prefillQaPageFromReader(page, true);
  if (!el.qaInput.value.trim()) el.qaInput.value = prompt;
  el.qaInput.focus();
}

/* ── 인용·하이라이트 (잡별 영속 + 목록·내보내기) ─────────────────────────── */
// 예전에는 세션 배열에 쌓기만 하고 아무도 읽지 않아, "저장했습니다" 토스트를 본 인용이
// 잡을 바꾸면 사라졌다(frontend-6). 이제 잡별 localStorage에 남기고, 선택 문장 도구 안
// 목록에서 페이지로 이동·삭제·Markdown 복사/내보내기를 할 수 있다.

const newReaderNoteId = () =>
  `n${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;

// 저장소가 정본이다 — 같은 잡을 연 다른 탭도 같은 키에 쓴다. 저장·삭제는 매번 저장소의
// 최신 목록을 다시 읽어 그 위에 적용하고(read-modify-write), 다른 탭의 변경은 'storage'
// 이벤트(onReaderNotesStorage)로 받아 맞춘다. 예전에는 잡을 열 때 한 번 읽은 사본에 더해
// 목록 전체를 덮어써, 다른 탭에서 저장한 메모가 '저장했습니다' 토스트 뒤에 조용히
// 사라지고 지운 메모가 되살아났다(frontend-1).
function persistReaderNote(kind, page, text, lang, id = newReaderNoteId()) {
  const jobId = state.currentJobId;
  const latest = loadReaderNotes(jobId);
  const result = addReaderNote(latest, {
    id, kind, page, lang, text, at: Date.now(),
  });
  if (!result.note) return null;
  const stored = result.added ? storeReaderNotes(jobId, result.items) : { ok: true, evicted: 0 };
  if (!stored.ok) {
    syncReaderNotes(latest); // 이 메모는 못 남겼어도 다른 탭의 변경은 화면에 맞춘다
    showToast('이 브라우저 저장 공간에 남기지 못했습니다 — 저장 공간을 확인해 주세요.'
      + removalNotice(stored), 'error');
    return null;
  }
  // 방금 저장한(또는 이미 있던 같은) 메모는 호출부가 칠하므로 여기서 다시 칠하지 않는다.
  syncReaderNotes(result.items, result.note.id);
  return { ...result, evicted: stored.evicted };
}

// 자리를 만들려고 지운 메모를 저장 안내에 덧붙인다 — 조용히 지우지 않는다.
function removalNotice({ dropped, evicted }) {
  return (dropped
    ? ` 문서 하나에 ${READER_NOTES_MAX}개까지 남길 수 있어 가장 오래된 메모 ${dropped}개를 지웠습니다.` : '')
    + (evicted ? ` 저장 공간이 모자라 가장 오래 열지 않은 문서 ${evicted}개의 메모를 지웠습니다.` : '');
}

// 새 메모를 저장했다고 알린다 — 지운 메모가 있으면 경고로.
function showNoteSaved(message, saved) {
  const removed = removalNotice(saved);
  showToast(message + removed, removed ? 'warn' : '');
}

// 저장소에서 읽은 목록으로 화면을 맞춘다 — 사라진 메모의 하이라이트는 걷고, 새로 생긴
// 하이라이트는 이미 그려진 레일 페이지에 칠하고, 목록을 다시 그린다. skipId는 호출부가
// 직접 칠하는 메모다(같은 문장을 두 번 칠하지 않게).
function syncReaderNotes(items, skipId = '') {
  const prev = state.readerNotes || [];
  const nextIds = new Set(items.map((n) => n.id));
  const prevIds = new Set(prev.map((n) => n.id));
  const removed = new Set(prev.filter((n) => !nextIds.has(n.id)).map((n) => n.id));
  state.readerNotes = items;
  if (removed.size && el.readerContent) {
    for (const mark of el.readerContent.querySelectorAll('mark.reader-highlight')) {
      if (removed.has(mark.dataset.noteId)) unwrapMark(mark);
    }
  }
  const lang = readerLangKey();
  const pages = new Set(items
    .filter((n) => n.kind === 'highlight' && n.lang === lang && n.id !== skipId && !prevIds.has(n.id))
    .map((n) => n.page));
  for (const page of pages) {
    const section = state.readerRailEls.get(page);
    // 아직 안 그린 섹션은 그릴 때(renderRailPage) 저장된 하이라이트를 되살린다.
    if (section && section.dataset.mode) applyStoredHighlights(page, section.lastElementChild);
  }
  repaintReaderFind(); // 하이라이트를 걷거나 칠하면 글자 노드가 바뀐다
  renderReaderNotes();
}

// 같은 잡을 연 다른 탭이 메모를 바꾸면(저장·삭제·잡 삭제·보관 정리) 이 탭의 목록과
// 하이라이트를 저장소에 맞춘다. storage 이벤트는 값을 바꾼 탭이 아닌 다른 탭에만 온다.
// key가 null이면 저장소 전체가 비워진 것(localStorage.clear())이다.
export function onReaderNotesStorage(ev) {
  const jobId = state.currentJobId;
  if (!jobId || !ev) return;
  if (ev.key != null && ev.key !== readerNotesKey(jobId)) return;
  syncReaderNotes(loadReaderNotes(jobId));
}

// 하이라이트를 칠할 수 있는 텍스트 노드. KaTeX 내부(쪼개면 수식이 깨진다)·카드 머리말·
// 페이지 번호·버튼·이미 칠한 곳은 건너뛴다.
function highlightableTextNodes(root, accept) {
  const out = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      const parent = node.parentElement;
      if (!parent || !node.data.trim()) return NodeFilter.FILTER_REJECT;
      if (parent.closest('.katex, .reader-map-card-head, .reader-rail-head, .reader-rail-retry-note, '
        + 'button, mark.reader-highlight')) return NodeFilter.FILTER_REJECT;
      return accept(node) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT;
    },
  });
  while (walker.nextNode()) out.push(walker.currentNode);
  return out;
}

// 텍스트 노드의 [start, end) 조각 하나만 <mark>로 감싼다 — 주변 구조는 그대로다.
function wrapTextSegment(node, start, end, noteId) {
  let target = node;
  if (start > 0) target = target.splitText(start);
  if (end - start < target.data.length) target.splitText(end - start);
  const mark = document.createElement('mark');
  mark.className = 'reader-highlight';
  if (noteId) mark.dataset.noteId = noteId;
  target.parentNode.insertBefore(mark, target);
  mark.appendChild(target);
  return mark;
}

// 선택 범위를 텍스트 노드 조각마다 따로 감싼다. 예전 extractContents 폴백은 카드·페이지
// 경계를 넘는 선택에서 data-block-id·레일 섹션을 복제하고 KaTeX를 반으로 쪼갰다(frontend-10).
function markRange(range, noteId) {
  const common = range.commonAncestorContainer;
  const root = common.nodeType === 1 ? common : common.parentNode;
  const marks = [];
  for (const node of highlightableTextNodes(root, (n) => range.intersectsNode(n))) {
    const start = node === range.startContainer ? range.startOffset : 0;
    const end = node === range.endContainer ? range.endOffset : node.data.length;
    if (start >= end) continue;
    marks.push(wrapTextSegment(node, start, end, noteId));
  }
  return marks;
}

// 본문 블록 경계 — 같은 블록 안의 텍스트 조각은 붙여 쓰고, 블록이 바뀌면 띄어 쓴다
// (하이라이트로 한 단어가 여러 텍스트 노드로 쪼개져도 단어 가운데 공백이 생기지 않게).
const READABLE_BLOCK = 'p, li, td, th, h1, h2, h3, h4, h5, h6, blockquote, pre, figcaption, '
  + '.reader-map-target, .reader-map-source, .reader-map-card, .doc-page';
const READABLE_SKIP = '.reader-map-card-head, .reader-rail-head, .reader-rail-retry-note, button';

function joinReadable(parts) {
  let out = '';
  let lastBlock = null;
  for (const { block, text } of parts) {
    if (!text) continue;
    out += (out && block !== lastBlock ? ' ' : '') + text;
    lastBlock = block;
  }
  return out.replace(/\s+/g, ' ').trim();
}

// 선택 범위를 사람이 읽을 문장으로 — 카드 머리말·버튼은 빼고, KaTeX 수식은 렌더된 글자
// 두 벌 대신 원래 TeX(\( … \) / \[ … \])로 한 번만 넣는다.
export function rangeReadableText(range, section = null) {
  const common = section || range.commonAncestorContainer;
  const root = common.nodeType === 1 ? common : common.parentNode;
  if (!root) return '';
  const parts = [];
  const seenMath = new Set();
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (!range.intersectsNode(node)) continue;
    const parent = node.parentElement;
    if (!parent || parent.closest(READABLE_SKIP)) continue;
    const block = parent.closest(READABLE_BLOCK);
    const math = parent.closest('.katex');
    if (math) {
      if (seenMath.has(math)) continue;
      seenMath.add(math);
      const annotation = math.querySelector('annotation');
      const tex = annotation ? annotation.textContent.trim() : '';
      if (tex) parts.push({ block, text: math.closest('.katex-display') ? `\\[${tex}\\]` : `\\(${tex}\\)` });
      continue;
    }
    const start = node === range.startContainer ? range.startOffset : 0;
    const end = node === range.endContainer ? range.endOffset : node.data.length;
    if (start < end) parts.push({ block, text: node.data.slice(start, end) });
  }
  return joinReadable(parts);
}

// 실제로 칠한 조각들의 글자 — 하이라이트 메모의 문장이다. 재렌더 뒤 같은 조각을 다시
// 찾는 데 쓰므로 칠할 수 있는 본문(머리말·수식 제외)과 정확히 같은 글자만 담는다.
function marksText(marks) {
  return joinReadable(marks.map((mark) => ({
    block: mark.parentElement && mark.parentElement.closest(READABLE_BLOCK),
    text: mark.textContent,
  })));
}

// 저장된 하이라이트 문장을 다시 그린 섹션에서 찾아 칠한다. 공백은 무시하고 비교한다 —
// 블록 경계·줄바꿈이 선택 문자열과 DOM에서 다르게 나타나기 때문이다. 못 찾으면(수식을
// 가로지른 선택 등) 목록에만 남는다.
function markStoredText(root, text, noteId) {
  const needle = String(text || '').replace(/\s+/g, '');
  if (!needle) return false;
  const nodes = highlightableTextNodes(root, () => true);
  let flat = '';
  const map = [];
  for (const node of nodes) {
    const data = node.data;
    for (let i = 0; i < data.length; i += 1) {
      if (/\s/.test(data[i])) continue;
      flat += data[i];
      map.push({ node, offset: i });
    }
  }
  const at = flat.indexOf(needle);
  if (at < 0) return false;
  const first = map[at];
  const last = map[at + needle.length - 1];
  const from = nodes.indexOf(first.node);
  const to = nodes.indexOf(last.node);
  for (let k = from; k <= to; k += 1) {
    const node = nodes[k];
    const start = node === first.node ? first.offset : 0;
    const end = node === last.node ? last.offset + 1 : node.data.length;
    if (start < end) wrapTextSegment(node, start, end, noteId);
  }
  return true;
}

// 레일 페이지를 (다시) 그린 직후 그 페이지·언어의 저장된 하이라이트를 되살린다.
export function applyStoredHighlights(page, body) {
  const shared = state.sharedMarks?.job === state.currentJobId ? state.sharedMarks.notes : [];
  const notes = [...(state.readerNotes || []), ...shared];
  if (!body || !notes.length) return;
  const lang = readerLangKey();
  for (const note of notes) {
    if (note.kind !== 'highlight' || note.page !== page || note.lang !== lang) continue;
    const already = [...body.querySelectorAll('mark.reader-highlight')]
      .some((mark) => mark.dataset.noteId === note.id);
    if (!already && markStoredText(body, note.text, note.id) && note.category) {
      for (const mark of body.querySelectorAll('mark.reader-highlight')) {
        if (mark.dataset.noteId === note.id) {
          mark.dataset.category = note.category;
          mark.title = note.category;
        }
      }
    }
  }
}

export function setSharedHighlights(doc, records) {
  if (state.currentJobId !== doc.job_id || !el.readerContent) return;
  const notes = [];
  for (const item of records) {
    for (const ev of item.evidence) {
      if (ev.location !== 'exact' || !ev.quote) continue;
      notes.push({ id: 'shared-' + item.record_id, kind: 'highlight', page: ev.page,
        text: ev.quote, lang: ev.lang, category: item.category });
    }
  }
  state.sharedMarks = { job: doc.job_id, notes };
  for (const mark of el.readerContent.querySelectorAll('mark[data-note-id^="shared-"]')) unwrapMark(mark);
  for (const [page, section] of state.readerRailEls) {
    if (section.dataset.mode) applyStoredHighlights(page, section.lastElementChild);
  }
  repaintReaderFind();
}

function unwrapMark(mark) {
  const parent = mark.parentNode;
  if (!parent) return;
  while (mark.firstChild) parent.insertBefore(mark.firstChild, mark);
  mark.remove();
  if (typeof parent.normalize === 'function') parent.normalize();
}

export function highlightReaderSelection() {
  if (!state.readerSelection) return;
  const live = liveReaderRange();
  if (!live) {
    // 칠할 범위가 화면에서 사라졌다 — 칠하지도 못할 하이라이트를 저장하지 않고 도구를 비운다.
    clearReaderSelection();
    return;
  }
  const { range, selection } = live;
  const page = state.readerSelectionPage;
  const noteId = newReaderNoteId();
  const marks = markRange(range, noteId);
  // 메모 문장은 실제로 칠한 본문 — 그래야 다시 그린 레일에서 같은 조각을 찾는다. 언어는 칠한
  // 레일(= 지금 보이는 레일)의 언어다.
  const saved = persistReaderNote('highlight', page, marksText(marks) || state.readerSelection,
    readerLangKey(), noteId);
  for (const mark of marks) {
    if (!saved) delete mark.dataset.noteId;           // 저장 실패 — 이번 화면에만 표시
    else mark.dataset.noteId = saved.note.id;         // 이미 있던 같은 메모면 그 id에 묶는다
  }
  repaintReaderFind(); // 글자 노드가 나뉘었다
  if (selection && typeof selection.removeAllRanges === 'function') selection.removeAllRanges();
  readerRange = null;
  state.readerSelection = '';
  state.readerSelectionPage = state.readerPage;
  updateReaderResearchTools();
  if (saved) {
    showNoteSaved(saved.added
      ? `${page}페이지 하이라이트를 저장했습니다.` : '이미 저장한 하이라이트입니다.', saved);
  }
}

export function saveReaderCitation() {
  if (!state.readerSelection) return;
  const page = state.readerSelectionPage;
  // state.readerSelection은 이미 본문·TeX로 정리된 문장이다(captureReaderSelection). 언어는
  // 그 문장을 고른 레일의 언어다(frontend-7).
  const saved = persistReaderNote('citation', page, state.readerSelection, state.readerSelectionLang);
  updateReaderResearchTools();
  if (saved) {
    showNoteSaved(saved.added
      ? `${page}페이지 인용을 저장했습니다 — [선택 문장 도구]에서 보고 Markdown으로 내보낼 수 있습니다.`
      : '이미 저장한 인용입니다.', saved);
  }
}

// 질문 탭의 문답을 그 페이지의 메모로 남긴다.
export function saveAnswerNote({ question, answer, page }) {
  const { text, cut } = answerNoteText(question, answer);
  const saved = persistReaderNote('answer', page, text, 'orig');
  if (!saved) return;
  showNoteSaved(saved.added
    ? `답변을 메모에 저장했습니다 — 읽기 탭의 [선택 문장 도구]에서 볼 수 있습니다.${
      cut ? ` 길어서 ${READER_NOTE_MAX_CHARS.toLocaleString('ko-KR')}자까지만 담았습니다.` : ''}`
    : '이미 저장한 답변입니다.', saved);
}

// 삭제도 저장소의 최신 목록에서 뺀다 — 이 탭이 들고 있던 사본으로 덮어쓰면 그사이 다른
// 탭이 저장한 메모까지 지운다(frontend-1). 다른 탭이 이미 지웠으면 화면만 맞춘다.
export function deleteReaderNote(id) {
  const jobId = state.currentJobId;
  const latest = loadReaderNotes(jobId);
  const next = removeReaderNote(latest, id);
  if (next.length !== latest.length && !saveReaderNotes(jobId, next)) {
    syncReaderNotes(latest);
    showToast('이 브라우저 저장 공간에 반영하지 못했습니다.', 'error');
    return;
  }
  syncReaderNotes(next); // 지운 메모의 하이라이트는 여기서 걷힌다
}

function readerNotesTitle() {
  return (el.viewerFilename && el.viewerFilename.textContent) || state.currentBaseName || '문서';
}

export async function copyReaderNotes() {
  if (!state.readerNotes.length) return;
  const ok = await copyTextToClipboard(readerNotesMarkdown(readerNotesTitle(), state.readerNotes));
  showToast(ok
    ? `메모 ${state.readerNotes.length}개를 Markdown으로 복사했습니다.`
    : '클립보드 복사에 실패했습니다. (HTTPS가 아닌 접속에서는 브라우저가 복사를 제한할 수 있습니다)',
  ok ? '' : 'error');
}

export function exportReaderNotes() {
  if (!state.readerNotes.length) return;
  downloadTextFile(`${state.currentBaseName || 'document'}.notes.md`,
    readerNotesMarkdown(readerNotesTitle(), state.readerNotes));
}

// 저장 목록의 줄 하나. 메모 내용은 id마다 바뀌지 않으므로 id가 곧 줄의 키다.
function readerNoteItem(note) {
  const go = h('button', {
    class: 'reader-note-page', type: 'button', text: `${note.page}페이지`,
    title: `${note.page}페이지로 이동`,
  });
  go.addEventListener('click', () => setReaderPage(note.page));
  const del = h('button', {
    class: 'reader-note-del icon-btn-sm', type: 'button',
    'aria-label': `${readerNoteLabel(note)} 삭제`, title: '삭제', html: ICON.x,
  });
  del.addEventListener('click', () => deleteReaderNote(note.id));
  return h('li', { class: `reader-note kind-${note.kind}`, 'data-note-id': note.id },
    h('span', { class: 'reader-note-meta' },
      h('span', { class: 'reader-note-kind', text: readerNoteKindLabel(note.kind) }),
      go,
      note.kind === 'answer' ? null
        : h('span', { class: 'reader-note-lang muted', text: note.lang === 'ko' ? '한국어' : '원문' })),
    h('q', { class: 'reader-note-text', text: note.text }),
    del);
}

// 목록 안 포커스를 (메모, 버튼 종류, 위치)로 기억한다 — 줄이 지워지거나 옮겨지면 브라우저가
// 포커스를 body로 보내므로, 렌더 뒤 돌려준다.
function captureNoteFocus(list, items) {
  const active = typeof document !== 'undefined' ? document.activeElement : null;
  if (!active || active === list || !list.contains(active)) return null;
  const item = active.closest('li[data-note-id]');
  if (!item) return null;
  const role = active.classList.contains('reader-note-del') ? 'reader-note-del' : 'reader-note-page';
  return { node: active, id: item.dataset.noteId, role, index: items.indexOf(item) };
}

function restoreNoteFocus(list, focus) {
  if (!focus) return;
  if (focus.node.isConnected && document.activeElement === focus.node) return;
  const items = [...list.children];
  // 같은 메모가 남았으면 그 줄로, 지워졌으면 같은 자리(마지막이었으면 바로 앞) 줄의 같은 버튼으로.
  const item = items.find((li) => li.dataset.noteId === focus.id)
    || items[Math.min(Math.max(0, focus.index), items.length - 1)];
  const tools = list.closest('details');
  const target = item ? item.querySelector(`.${focus.role}`) : tools && tools.querySelector('summary');
  if (target) target.focus({ preventScroll: true });
}

// 선택 문장 도구 안의 저장 목록 — 페이지 순, 페이지 링크·삭제 버튼, 요약 배지.
// 메모 id로 키를 둔 증분 렌더다. 예전에는 목록을 통째로 다시 만들어, 삭제 버튼으로 메모를
// 지우면 키보드 포커스가 body로 날아가 다음 메모를 이어서 지울 수 없었다(frontend-6).
// 남는 줄은 그대로 두고(다른 탭의 변경을 맞출 때도 포커스가 그대로다), 지운 줄에 있던
// 포커스는 이웃 줄의 같은 버튼으로, 목록이 비면 [선택 문장 도구] 제목으로 옮긴다.
export function renderReaderNotes() {
  const list = el.readerNotesList;
  if (!list) return;
  const notes = [...(state.readerNotes || [])].sort((a, b) => a.page - b.page || a.at - b.at);
  const items = [...list.children];
  const focus = captureNoteFocus(list, items);
  const byId = new Map(items.map((li) => [li.dataset.noteId, li]));
  const wanted = new Set(notes.map((n) => n.id));
  // 곧 지워질 줄은 기준점에서 건너뛴다 — 남는 줄을 불필요하게 옮기지 않게.
  const skipStale = (node) => {
    let cur = node;
    while (cur && !wanted.has(cur.dataset.noteId)) cur = cur.nextElementSibling;
    return cur;
  };
  let cursor = skipStale(list.firstElementChild);
  for (const note of notes) {
    let item = byId.get(note.id);
    if (item) byId.delete(note.id);
    else item = readerNoteItem(note);
    if (item === cursor) cursor = skipStale(cursor.nextElementSibling);
    else list.insertBefore(item, cursor);
  }
  for (const stale of byId.values()) stale.remove();
  restoreNoteFocus(list, focus);
  const count = notes.length;
  if (el.readerNotesEmpty) el.readerNotesEmpty.hidden = count > 0;
  if (el.readerNotesCopy) el.readerNotesCopy.disabled = !count;
  if (el.readerNotesExport) el.readerNotesExport.disabled = !count;
  if (el.readerNotesBadge) {
    el.readerNotesBadge.hidden = !count;
    el.readerNotesBadge.textContent = count ? `저장 ${count}` : '';
  }
}
