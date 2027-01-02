import { el, state } from './state.js';
import { h, localGet, localSet, safeParse, showToast } from './ui.js';
import { initQaTab, prefillQaPageFromReader } from './qa.js';
import { api, root, pathFor, button, byId, onError, loadDocument } from './library.js';
import { ProgressWriter, bindProgress } from './reading-progress.js';
import { quizPanel } from './research-quiz.js';
import { refreshMarks, notesPanel, referencePanel, select } from './research-records.js';
import { renderClaims, renderCoverage, reviewControls } from './research-answers.js';
import { cancelReaderJump, readerViewportFocus, remeasureReaderWithAnchor, setReaderPage } from './reader-scroll.js';
import { setReaderActiveBlock } from './reader-render.js';
import { bindLayout, inspectSource, mountLayout, returnToReading, showAssistant, toggleReading } from './reader-layout.js';

let current, section, attached, returning, activeRun, generation = 0, earlyMove;
const progress = new WeakMap();
const flushProgress = () => progress.get(current)?.flush();
const threads = new Map();
const settingsKey = 'research-settings-v1';
const settings = () => safeParse(localGet(settingsKey)) || {};
const labels = { chat: '질문', summary: '요약', glossary: '한영 용어 사전', highlight: '자동 강조',
  verify: '심층 검증', explain: '설명', selection_translation: '선택 번역', quiz: '퀴즈' };
const id = () => Array.from(crypto.getRandomValues(new Uint32Array(4))).join('-');
const status = text => { byId('research-status').textContent = text; };

export function selectedModel(pref, kind, provider, model) {
  const choice = pref[kind + 'Model'];
  if (!choice) return { provider, model };
  const boundary = choice.indexOf('/');
  return { provider: choice.slice(0, boundary), model: choice.slice(boundary + 1) };
}

function modelFor(kind) {
  return selectedModel(settings(), kind, el.qaProvider.value, el.qaModel.value);
}

export function selectionFields(attachment) {
  if (!attachment) return { selection: null };
  const { parts, ...single } = attachment;
  if (!parts?.length) return { selection: single };
  return { selections: parts.map(({ page, quote }) => ({ ...single, page, quote })) };
}

export function parsePages(value, total) {
  const pages = new Set();
  for (const segment of value.split(',')) {
    const pair = segment.trim().match(/^(\d+)(?:\s*-\s*(\d+))?$/);
    const a = Number(pair?.[1]), b = Number(pair?.[2] || a);
    if (!pair || a < 1 || b < a || b > total) throw Error('쪽 범위를 확인하세요. 예시 1, 5-7');
    for (let n = a; n <= b; n++) pages.add(n);
  }
  return [...pages];
}

function visit(ev, card) {
  if (!current || !card.isConnected) return;
  flushProgress();
  const before = inspectSource();
  if (!returning) {
    const source = before.source || state.readerLastFocus || { page: state.readerPage, fraction: 0 };
    returning = { ...before, source, card };
    state.evidenceOrigin = source;
  }
  byId('return-reading').hidden = false;
  el.readerPageStage.querySelector('.evidence-region')?.remove();
  const stale = ev.location === 'previous_revision';
  if (stale) showToast('이전 버전의 근거입니다. 원문을 다시 확인하세요.', 'warn');
  setReaderPage(ev.page, 'auto');
  el.readerPagePane.focus({ preventScroll: true });
  if (stale || ev.location === 'page_only') return;
  const page = state.readerPageEls.get(ev.page);
  if (!page) return;
  const block = ev.block_id ||
    state.readerAlignments.orig.get(ev.page)?.blocks.find(b => ev.quote && b.source.includes(ev.quote))?.id;
  if (block) setReaderActiveBlock(block, ev.bbox ? null : 'box');
  if (ev.bbox) {
    const [x, y, right, bottom] = ev.bbox;
    const mark = h('div', { class: 'evidence-region', 'aria-hidden': 'true' });
    Object.assign(mark.style, { left: x / 10 + '%', top: y / 10 + '%',
      width: (right - x) / 10 + '%', height: (bottom - y) / 10 + '%' });
    page.append(mark);
    cancelReaderJump();
    const anchor = { page: ev.page, fraction: Math.min(1, (y + bottom) / 2000) };
    state.readerMeasureAnchor = anchor;
    remeasureReaderWithAnchor(anchor);
  }
}

function suggestion(text) {
  return button(text, () => {
    const draft = el.qaInput.value.trimEnd();
    const next = draft ? draft + '\n' + text : text;
    if (next.length > el.qaInput.maxLength) throw Error('초안이 길어 추천 질문을 추가할 수 없습니다.');
    el.qaInput.value = next;
    el.qaInput.focus({ preventScroll: true });
  });
}

function renderRun(doc, run) {
  const card = h('article', { class: 'answer' });
  const result = run.result;
  card.append(h('small', { text: labels[run.kind] + ' · ' + run.model + ' · ' + run.revision_id.slice(0, 12) }));
  if (run.question) card.append(h('strong', { text: run.question }));
  if (run.resume_input) {
    card.append(button('분석 재개', async () => {
      const pref = settings();
      const body = { ...run.resume_input,
        preferences: [pref.level, pref.interests, pref.style, pref[run.kind]].filter(Boolean).join('\n') };
      if (!confirm(body.provider + ' / ' + body.model + '에 미완료 구간을 다시 보내면 과금될 수 있습니다. 재개할까요?')) return;
      return analyze(run.kind, {}, { run_id: run.run_id, version: run.version, body });
    }));
  }
  if (!result) {
    card.append(h('p', { text: run.error || run.state }));
    if (['queued', 'running', 'verifying'].includes(run.state)) {
      card.append(button('진행 상황 보기', async () => {
        const seq = generation;
        await monitor('/runs/' + run.run_id, seq);
        if (seq === generation && card.isConnected) showSection('chat');
      }), button('취소', async () => {
        await api('/runs/' + run.run_id + '/cancel', 'POST', {});
        if (card.isConnected) showSection('chat');
      }));
    }
    return card;
  }
  renderCoverage(result, card, (ev, button) => visit(run.revision_id === doc.revision_id
    ? ev : { ...ev, location: 'previous_revision' }, button));
  renderClaims(doc, run, card, visit);
  if (result.suggestions?.length) {
    card.append(h('details', { class: 'follow-ups' }, h('summary', { text: '이어서 물어보기' }),
      ...result.suggestions.map(suggestion)));
  }
  if (result.answer) card.append(button('답변 저장', async () => {
    await api(pathFor(doc) + '/records', 'POST', { kind: 'answer', body_md: [run.question, result.answer].join('\n\n'),
      evidence_ids: result.evidence_ids });
    showToast('공용 노트에 저장했습니다.');
  }));
  if (result.answer && run.kind !== 'verify') {
    card.append(reviewControls(doc, run, () => state.qaCatalog, modelFor('verify'), analyze));
  }
  return card;
}

async function chat(doc, box, runId) {
  const path = pathFor(doc);
  if (runId) {
    const row = await api(path + '/results/' + encodeURIComponent(runId));
    if (!box.isConnected || row.kind === 'quiz') return;
    threads.set(path, row.thread_id);
    box.append(button('대화 전체 보기', () => showSection('chat')), renderRun(doc, row));
    return;
  }
  const thread = threads.get(path) || 'main';
  const [data, rows] = await Promise.all([api(path + '/threads'), api(path + '/results?thread_id=' + encodeURIComponent(thread))]);
  const chooser = select('대화 기록', Object.fromEntries(data.items.map(t => [t.thread_id, t.title])), thread);
  chooser.onchange = () => { threads.set(path, chooser.value); showSection('chat'); };
  box.append(h('div', { class: 'research-row' }, chooser, button('새 대화', async () => {
    const title = prompt('공용 대화 제목')?.trim();
    if (!title) return;
    const created = await api(path + '/threads', 'POST', { title });
    threads.set(path, created.thread_id);
    if (box.isConnected) showSection('chat');
  })));
  const history = rows.items.filter(r => r.kind !== 'quiz');
  if (!history.length) {
    box.append(h('h3', { text: '논문에 질문하기' }),
      h('p', { text: '문장이나 그림을 선택해 물어보세요. 답변과 근거는 모든 접속자가 함께 봅니다.' }));
    for (const text of ['연구의 핵심 기여는 무엇인가요?', '비교 실험과 한계를 설명해 주세요.']) {
      box.append(suggestion(text));
    }
  }
  function append(data) {
    for (const row of data.items) if (row.kind !== 'quiz') box.append(renderRun(doc, row));
    if (data.next_cursor != null) box.append(button('이전 기록', async node => {
      const prior = await api(path + '/results?thread_id=' + encodeURIComponent(thread) + '&cursor=' + data.next_cursor);
      node.remove();
      append(prior);
    }));
  }
  append(rows);
}

function settingsPanel(box) {
  const pref = settings();
  const trigger = select('사전 분석', { manual: '요청할 때만', local: '로컬 사전 분석', nearby: '주변 쪽 우선', background: '전체 사전 분석' }, pref.trigger);
  const font = select('본문 크기', { 15: '15px', 17: '17px', 20: '20px', 24: '24px' }, pref.font || 17);
  box.append(h('h3', { text: '이 브라우저의 읽기 환경' }), font, trigger);
  const fields = {};
  for (const [name, label] of Object.entries({ level: '전문성', interests: '관심 분야', style: '응답 스타일' })) {
    fields[name] = h('input', { value: pref[name] || '', maxlength: 200 });
    box.append(h('label', {}, label, fields[name]));
  }
  const models = { '': '현재 모델' };
  for (const p of state.qaCatalog?.providers || []) {
    for (const model of p.models) models[p.id + '/' + model] = p.label + ' · ' + model;
  }
  for (const [kind, label] of Object.entries(labels)) {
    fields[kind] = h('textarea', { rows: 2, maxlength: 800, placeholder: '추가 요청', 'aria-label': label + ' 추가 요청' });
    fields[kind].value = pref[kind] || '';
    fields[kind + 'Model'] = select(label + ' 모델', models, pref[kind + 'Model']);
    box.append(h('details', {}, h('summary', { text: label }), fields[kind], fields[kind + 'Model']));
  }
  box.append(button('환경 저장', () => {
    const values = Object.fromEntries(Object.entries(fields).map(([k, node]) => [k, node.value]));
    localSet(settingsKey, JSON.stringify({ ...values, font: font.value, trigger: trigger.value }));
    el.viewerRoot.style.setProperty('--reading-font', font.value + 'px');
    status('저장했습니다. 사전 분석은 다음에 문서를 열 때 적용됩니다.');
  }));
}

async function analysisPanel(doc, box) {
  const style = select('요약 종류', { brief: '세 줄 요약', detailed: '상세 요약', sections: '절별 요약',
    contributions: '주요 기여', limitations: '한계' });
  box.append(h('h3', { text: '선택한 범위 분석' }), style,
    button('요약 생성', () => analyze('summary', { style: style.value })),
    button('용어 사전 생성', () => analyze('glossary')), button('자동 강조', () => analyze('highlight')),
    h('h3', { text: state.readerPage + '쪽의 그림 · 표 · 수식' }));
  const data = await api(pathFor(doc) + '/pages/' + state.readerPage + '/regions?revision_id=' + doc.revision_id);
  const regions = data.items.filter(b => /image|figure|chart|diagram|table|formula|equation|math/.test(b.type));
  for (const block of regions) box.append(button(block.type + ' · ' + block.block_id, () => {
    attach({ page: data.page, bbox: block.bbox, lang: 'orig' });
    questionPanel();
  }));
  if (!regions.length) box.append(h('p', { text: '감지된 영역이 없습니다. 원문에서 직접 영역을 선택할 수 있습니다.' }));
}

export function showSection(name, target = null) {
  section = name;
  const doc = current;
  const box = h('div', { class: 'research-section' });
  const output = byId('research-output');
  output.replaceChildren(box);
  // Firefox can retain the previous card's scroll offset across async rendering.
  output.scrollTop = 0;
  for (const tab of byId('research-tabs').children) tab.setAttribute('aria-pressed', String(tab.dataset.section === name));
  if (!doc) return;
  const display = {
    chat: () => chat(doc, box, target?.runId),
    records: () => notesPanel(doc, box, visit, () => selectionFields(attached), target?.recordId),
    settings: () => settingsPanel(box), analysis: () => analysisPanel(doc, box),
    references: () => referencePanel(doc, box, visit), quiz: () => quizPanel(doc, box, analyze, visit),
  };
  Promise.resolve(display[name]()).catch(error => { if (box.isConnected) onError(error); });
}

function monitor(url, seq) {
  return new Promise((resolve, reject) => {
    const source = new EventSource(root + url + '/events');
    let timer, finished = false;
    function finish(value, error) {
      if (finished) return;
      finished = true;
      source.close();
      clearInterval(timer);
      if (error) reject(error);
      else resolve(value);
    }
    function report(value) {
      if (seq !== generation) return finish();
      const { completed, total, merge } = value.progress || {};
      if (value.state === 'verifying') status('근거 확인 중…');
      else if (merge) status('구간 통합 중 · ' + merge + '단계');
      else if (total) status('분석 중 · ' + completed + ' / ' + total + ' 구간');
    }
    async function poll() {
      if (seq !== generation) return finish();
      try {
        const value = await api(url);
        if (['queued', 'running', 'verifying'].includes(value.state)) report(value);
        else finish(value);
      } catch (error) { if (error.status) finish(null, error); }
    }
    source.addEventListener('progress', ev => report(JSON.parse(ev.data)));
    source.addEventListener('result', poll);
    timer = setInterval(poll, 3500);
  });
}

async function analyze(kind, options = {}, resume = null) {
  const background = options.trigger && options.trigger !== 'manual';
  if (!current || (!background && activeRun)) throw Error('문서 준비 또는 진행 중인 분석이 끝날 때까지 기다려 주세요.');
  const doc = current, seq = generation, startSection = section;
  const pref = settings(), mode = byId('analysis-scope').value;
  const { provider, model } = modelFor(kind);
  const scope = resume?.body.scope || options.scope || (mode === 'pages'
    ? { mode, pages: parsePages(byId('analysis-pages').value, doc.page_count) }
    : { mode, anchor_page: attached?.page || state.readerPage });
  const body = resume?.body || { revision_id: doc.revision_id, policy_version: doc.policy_version, kind,
    provider, model, scope, thread_id: threads.get(pathFor(doc)) || 'main',
    ...selectionFields(options.selection === undefined ? attached : options.selection),
    question: kind === 'chat' ? el.qaInput.value.trim() : '',
    preferences: [pref.level, pref.interests, pref.style, pref[kind]].filter(Boolean).join('\n'), ...options };
  if (!body.model || !body.provider) throw Error('사용 가능한 모델을 먼저 선택하세요.');
  if (kind === 'chat' && !body.question) throw Error('질문을 입력하세요.');
  const destination = state.qaCatalog?.providers.find(item => item.id === body.provider);
  const local = destination?.remote === false && ['ollama', 'local-openai'].includes(body.provider);
  if (body.trigger === 'local' && !local) throw Error('로컬 사전 분석에는 로컬 요약 모델이 필요합니다.');
  if (!local && !doc.external_allowed) throw Error('이 논문의 외부 전송이 차단되었습니다.');
  if (!destination?.available || !destination.models?.includes(body.model)) {
    throw Error('선택한 모델을 사용할 수 없습니다. 공급자와 모델 설정을 확인하세요.');
  }
  const url = resume ? '/runs/' + resume.run_id + '/resume' : pathFor(doc) + '/runs';
  if (!background) {
    status('분석 요청 중…');
    activeRun = 'pending';
  }
  try {
    const headers = { 'Idempotency-Key': id() };
    if (resume?.version) headers['If-Match'] = String(resume.version);
    const start = await api(url, 'POST', body, headers);
    if (seq !== generation) return;
    if (background) {
      if (section === 'chat') showSection('chat');
      return start;
    }
    activeRun = '/runs/' + start.run_id;
    byId('stop-analysis').hidden = false;
    const value = start.result ? start : await monitor(activeRun, seq);
    if (!value || seq !== generation) return;
    status(value.error || ({ succeeded: '분석 완료', partial: '일부 완료 · 누락 근거를 확인하세요.', canceled: '취소했습니다.' }[value.state] || '분석이 중단되었습니다.'));
    if (value.state !== 'succeeded') byId('research-status').append(button('재개', () => {
      if (confirm('미완료 구간을 다시 호출하면 과금될 수 있습니다. 재개할까요?')) return analyze(kind, options, { run_id: value.run_id, body });
    }));
    if (value.result && kind === 'chat' && el.qaInput.value.trim() === body.question) el.qaInput.value = '';
    if (value.result && kind === 'highlight') refreshMarks(doc).catch(onError);
    if (value.result && kind !== 'quiz' && section === startSection) showSection('chat');
    return value;
  } finally {
    if (!background && seq === generation) { activeRun = null; byId('stop-analysis').hidden = true; }
  }
}

function attach(selection) {
  attached = selection;
  const node = byId('research-attachment');
  node.hidden = !selection;
  node.replaceChildren();
  if (selection) {
    const pages = selection.parts?.map(part => part.page).join(', ') || selection.page;
    node.append(h('span', { text: pages + '쪽 · ' + (selection.quote || '선택 이미지') }),
      button('제거', () => attach(null)));
    prefillQaPageFromReader(selection.page, true);
    if (selection.bbox) {
      const image = state.readerPageEls.get(selection.page)?.querySelector('img');
      if (!image?.naturalWidth) return;
      const [x,y,r,b] = selection.bbox;
      const ratio = ((r - x) * image.naturalWidth) / ((b - y) * image.naturalHeight);
      const width = Math.max(1, Math.round(Math.min(144, 72 * ratio)));
      const height = Math.max(1, Math.round(Math.min(72, 144 / ratio)));
      const canvas = h('canvas', { width, height });
      canvas.getContext('2d').drawImage(image, x * image.naturalWidth / 1000, y * image.naturalHeight / 1000,
        (r - x) * image.naturalWidth / 1000, (b - y) * image.naturalHeight / 1000, 0, 0, width, height);
      node.prepend(canvas);
      node.append(button('영역 수정', () => {
        const input = prompt('왼쪽, 위, 오른쪽, 아래 좌표를 0~1000으로 입력하세요.', selection.bbox.join(', '));
        if (input === null) return;
        const bbox = input.split(',').map(n => Number(n.trim()));
        if (bbox.length !== 4 || bbox.some(n => !Number.isFinite(n) || n < 0 || n > 1000) ||
            bbox[0] >= bbox[2] || bbox[1] >= bbox[3]) throw Error('영역 좌표를 확인하세요.');
        attach({ ...selection, bbox });
      }));
    }
  }
}

export function questionPanel(selection) {
  if (!byId('assistant')) return;
  if (selection) attach(selection);
  showAssistant(true);
  showSection('chat');
  el.qaInput.focus({ preventScroll: true });
}

let menuAnchor;

function positionSelectionMenu() {
  const menu = byId('selection-menu');
  if (!menuAnchor || menu.hidden) return;
  const { range, pane, revision } = menuAnchor;
  const rect = range.getBoundingClientRect();
  const viewport = pane.getBoundingClientRect();
  if (!pane.contains(range.commonAncestorContainer) || revision !== current?.revision_id ||
      rect.bottom <= viewport.top || rect.top >= viewport.bottom || rect.right <= viewport.left || rect.left >= viewport.right) {
    menu.hidden = true;
    menuAnchor = null;
    return;
  }
  const x = Math.min(innerWidth - menu.offsetWidth - 4, Math.max(viewport.left, rect.left));
  const below = Math.min(viewport.bottom, rect.bottom) + 4;
  const y = below + menu.offsetHeight <= innerHeight - 4 ? below : rect.top - menu.offsetHeight - 4;
  menu.style.left = Math.max(4, x) + 'px';
  menu.style.top = Math.max(4, Math.min(innerHeight - menu.offsetHeight - 4, y)) + 'px';
}

export function selectedText(text, page, lang, parts = null) {
  if (!state.viewerOpen || !current || !text) return;
  const menu = byId('selection-menu');
  const selection = { page, lang, parts, quote: text, translation_run_id: lang === 'ko' ? current.translation_run_id : null };
  const range = window.getSelection()?.rangeCount && window.getSelection().getRangeAt(0);
  if (!range?.getBoundingClientRect) return;
  const pane = el.readerContent.contains(range.startContainer) ? el.readerContent : el.readerPagePane;
  const doc = current, revision = doc.revision_id;
  menuAnchor = { range: range.cloneRange(), pane, revision };
  menu.hidden = false;
  positionSelectionMenu();
  menu.onclick = async ev => {
    const kind = ev.target.dataset.action;
    if (!kind || doc !== current || menu.hidden) return;
    menu.hidden = true;
    menuAnchor = null;
    if (revision !== doc.revision_id || (lang === 'ko' && selection.translation_run_id !== doc.translation_run_id)) {
      status('게시본이 바뀌었습니다. 발췌를 다시 선택하세요.');
      return;
    }
    attach(selection);
    try {
      if (['highlight', 'citation'].includes(kind)) {
        await api(pathFor(doc) + '/records', 'POST', { kind, ...selectionFields(selection), revision_id: doc.revision_id, body_md: text });
        if (kind === 'highlight') await refreshMarks(doc);
        showToast('공용 노트에 저장했습니다.');
      } else if (kind === 'annotation') {
        showAssistant();
        showSection('records');
      } else {
        questionPanel();
        if (kind !== 'chat') await analyze(kind);
      }
    } catch (error) { onError(error); }
  };
}

function bindRegion() {
  const stage = el.readerPageStage;
  const toggle = byId('select-region');
  let start, outline, page, rect;
  function reset() {
    stage.classList.remove('drawing');
    toggle.setAttribute('aria-pressed', 'false');
    start = null;
    outline?.remove();
  }
  toggle.onclick = () => {
    if (stage.classList.contains('drawing')) return reset();
    stage.classList.add('drawing');
    toggle.setAttribute('aria-pressed', 'true');
    if (byId('assistant').parentElement.dataset.mode === 'sheet') showAssistant(false);
  };
  const point = ev => [ev.clientX - rect.left, ev.clientY - rect.top].map((n, i) =>
    Math.round(1000 * Math.min(1, Math.max(0, n / (i ? rect.height : rect.width)))));
  function draw(ev) {
    const [x,y] = point(ev);
    const box = [Math.min(x,start[0]), Math.min(y,start[1]), Math.max(x,start[0]), Math.max(y,start[1])];
    const region = outline.parentElement.getBoundingClientRect();
    Object.assign(outline.style, { left: rect.left - region.left + box[0] * rect.width / 1000 + 'px',
      top: rect.top - region.top + box[1] * rect.height / 1000 + 'px',
      width: (box[2] - box[0]) * rect.width / 1000 + 'px', height: (box[3] - box[1]) * rect.height / 1000 + 'px' });
    return box;
  }
  stage.addEventListener('pointerdown', ev => {
    const node = ev.target.closest('.reader-page');
    if (!stage.classList.contains('drawing') || !node) return;
    ev.preventDefault();
    page = Number(node.dataset.page);
    const image = node.querySelector('img');
    if (!image.naturalWidth) return;
    const area = image.getBoundingClientRect();
    const scale = Math.min(area.width / image.naturalWidth, area.height / image.naturalHeight);
    const width = image.naturalWidth * scale, height = image.naturalHeight * scale;
    rect = { left: area.left + (area.width - width) / 2, top: area.top + (area.height - height) / 2, width, height };
    start = point(ev);
    stage.setPointerCapture(ev.pointerId);
    outline = h('div', { class: 'crop' });
    node.append(outline);
  });
  stage.addEventListener('pointermove', ev => { if (start) draw(ev); });
  stage.addEventListener('pointercancel', reset);
  stage.addEventListener('pointerup', ev => {
    if (!start) return;
    const bbox = draw(ev);
    reset();
    if (bbox[2] > bbox[0] && bbox[3] > bbox[1]) questionPanel({ page, bbox, lang: 'orig' });
  });
}

export function mountResearch(open, resume = false, target = null) {
  if (!byId('assistant')) return;
  flushProgress();
  earlyMove = menuAnchor = null;
  byId('selection-menu').hidden = true;
  const seq = ++generation;
  mountLayout(open);
  activeRun = current = returning = null;
  state.evidenceOrigin = null;
  el.readerPageStage.querySelector('.evidence-region')?.remove();
  byId('return-reading').hidden = byId('stop-analysis').hidden = true;
  attach(null);
  status('');
  const formHost = open ? byId('assistant') : document.querySelector('[data-panel="qa"]');
  formHost.append(el.qaBodyWrap);
  el.qaInput.placeholder = open ? '논문에 질문하기…' : '현재 페이지에 대해 질문하기…';
  if (!open) {
    el.readerPageStage.classList.remove('drawing');
    byId('select-region').setAttribute('aria-pressed', 'false');
    return;
  }
  initQaTab();
  showSection('chat');
  const jid = state.currentJobId;
  (async () => {
    const job = await fetch('/api/jobs/' + jid).then(r => r.json());
    if (!job.document_id || seq !== generation) return;
    const doc = await loadDocument(job);
    if (seq !== generation || !doc || doc.job_id !== state.currentJobId) return;
    current = doc;
    if (!progress.has(doc)) progress.set(doc, new ProgressWriter(doc, error => {
      if (current === doc) onError(error);
    }));
    refreshMarks(doc).catch(onError);
    const writer = progress.get(doc);
    const restore = writer.shouldResume(resume === 'library');
    if (earlyMove) writer.move(earlyMove);
    else if (resume && restore) {
      setReaderPage(current.position.page, 'auto', false);
      remeasureReaderWithAnchor(current.position);
    }
    if (target?.documentId === doc.document_id && section === 'chat') {
      if (target.recordId || target.runId || target.field === 'metadata') {
        if (byId('assistant').hidden) showAssistant();
        showSection(target.recordId ? 'records' : target.runId ? 'chat' : 'references', target);
      } else {
        if (target.field === 'ko' && byId('viewer-translation').hidden) toggleReading(true);
        showSection(section);
      }
    } else showSection(section);
    const pref = settings();
    if (pref.trigger && pref.trigger !== 'manual') {
      if (!modelFor('summary').model) {
        status('모델을 확인한 뒤 분석 탭에서 요약을 시작하세요.');
        return;
      }
      const pages = [state.readerPage - 1, state.readerPage, state.readerPage + 1].filter(p => p > 0 && p <= current.page_count);
      await analyze('summary', { scope: pref.trigger === 'nearby' ? { mode: 'pages', pages } : { mode: 'full' },
        trigger: pref.trigger, selection: null });
    }
  })().catch(error => { if (seq === generation) onError(error); });
}

export function submitResearch() {
  analyze('chat').catch(onError);
}

export function bindResearch() {
  bindLayout();
  bindRegion();
  document.addEventListener('publicationchange', ev => {
    const { active, sourceChanged, translationChanged } = ev.detail;
    if (active !== current) return;
    if (attached && (sourceChanged || (translationChanged && attached.lang === 'ko'))) {
      attach(null);
      status('게시본이 바뀌었습니다. 발췌를 다시 선택하세요.');
    }
    refreshMarks(active).catch(onError);
    if (section === 'chat' || section === 'analysis') showSection(section);
  });
  el.viewerRoot.style.setProperty('--reading-font', (settings().font || 17) + 'px');
  byId('analysis-scope').onchange = ev => { byId('analysis-pages').hidden = ev.target.value !== 'pages'; };
  byId('research-tabs').onclick = ev => { if (ev.target.dataset.section) showSection(ev.target.dataset.section); };
  byId('stop-analysis').onclick = () => api(activeRun + '/cancel', 'POST', {}).catch(onError);
  byId('return-reading').onclick = () => {
    const previous = returning;
    if (!previous) return;
    returning = null;
    state.evidenceOrigin = null;
    cancelReaderJump();
    el.readerPageStage.querySelector('.evidence-region')?.remove();
    byId('return-reading').hidden = true;
    setReaderActiveBlock(null);
    state.viewerIntent.page = state.readerPage = previous.source.page;
    state.readerLastFocus = previous.source;
    returnToReading(previous, () => {
      const target = previous.card.isConnected ? previous.card : el.readerPagePane;
      target.focus({ preventScroll: true });
    });
  };
  document.addEventListener('pointerdown', ev => {
    const menu = byId('selection-menu');
    if (!menu.contains(ev.target)) {
      menu.hidden = true;
      menuAnchor = null;
    }
  });
  el.readerFindInput.addEventListener('input', () => {
    if (state.viewerOpen && byId('viewer-translation').hidden) toggleReading(true);
  });
  for (const pane of [el.readerContent, el.readerPagePane]) {
    pane.addEventListener('scroll', positionSelectionMenu, { passive: true });
  }
  window.addEventListener('resize', positionSelectionMenu);
  el.readerPageStage.addEventListener('mouseup', () => {
    const sel = window.getSelection();
    const block = sel.anchorNode?.parentElement?.closest('.reader-map-box');
    if (block && !sel.isCollapsed) selectedText(sel.toString(), Number(block.closest('.reader-page').dataset.page), 'orig');
  });
  bindProgress(anchor => {
    if (returning) return;
    if (current) progress.get(current).move(anchor);
    else earlyMove = anchor;
  }, flushProgress);
}
