import { h, setTrustedHtml, typesetMath, copyTextToClipboard } from './ui.js';
import { setSharedHighlights } from './reader-notes.js';
import { loadReaderNotes } from './notes.js';
import { loadQaLog } from './qa-history.js';
import { api, root, button, version, pathFor, onError } from './library.js';

const drafts = new Map();
export function select(label, values, selected) {
  const node = h('select', { 'aria-label': label });
  for (const [value, text] of Object.entries(values)) node.add(new Option(text, value));
  if (selected != null) node.value = selected;
  return node;
}

export function evidenceButtons(doc, items, visit) {
  const box = h('div', { class: 'citations' });
  for (const ev of items) {
    const label = ev.location === 'exact' ? '위치 일치' :
      ev.location === 'previous_revision' ? '이전 버전 · 재확인' : '쪽만 확인';
    box.append(button(ev.page + '쪽 · ' + label, node => visit(ev, node), { title: ev.quote }));
    if (ev.quote) {
      const details = h('details', {}, h('summary', { text: '발췌 보기' }), h('p', { text: ev.quote }));
      if (ev.source_quote) details.append(h('p', { text: '원문 · ' + ev.source_quote }));
      box.append(details);
    }
    if (ev.has_image) box.append(h('img', { alt: '저장된 원문 영역',
      src: root + pathFor(doc) + '/evidence/' + ev.evidence_id + '?image=true' }));
  }
  return box;
}

let marksGeneration = 0;
export async function refreshMarks(doc, filter = '') {
  const seq = ++marksGeneration;
  const records = [];
  for (const kind of ['highlight', 'automatic']) {
    if (kind === 'automatic' && filter === 'manual') continue;
    let cursor = 0;
    do {
      const params = new URLSearchParams({ kind, cursor, limit: 100 });
      if (kind === 'automatic' && filter) params.set('category', filter);
      const page = await api(pathFor(doc) + '/records?' + params);
      if (seq !== marksGeneration) return;
      records.push(...page.items);
      cursor = page.next_cursor;
    } while (cursor != null);
  }
  setSharedHighlights(doc, records);
}

export function notesPanel(doc, box, visit, getSelection) {
  const base = pathFor(doc);
  const path = base + '/records';
  const editor = h('textarea', { rows: 4, placeholder: 'Markdown, 수식 또는 코드로 메모하기', 'aria-label': '연구 노트' });
  const preview = h('div', { class: 'markdown-body' });
  const status = h('p', { role: 'status' });
  const search = h('input', { type: 'search', placeholder: '노트 검색', 'aria-label': '노트 검색' });
  const category = select('자동 강조 분류', { '': '전체', 목적: '목적', 방법: '방법', 결과: '결과', 한계: '한계', manual: '직접 저장' });
  const list = h('div');
  let editing = null, seq = 0;
  function edit(item) {
    editing = item;
    editor.value = item?.body_md || '';
    editor.focus();
    editor.oninput();
  }
  editor.oninput = () => drafts.set(base, { text: editor.value, editing });
  const draft = drafts.get(base);
  if (draft) { editor.value = draft.text; editing = draft.editing; }

  async function save(copy) {
    const body_md = editor.value;
    if (!body_md.trim()) return;
    status.textContent = '저장 중…';
    try {
      if (editing && !copy) await api(path + '/' + editing.record_id, 'PATCH', { body_md }, version(editing));
      else await api(path, 'POST', { body_md, selection: editing ? null : getSelection(), revision_id: doc.revision_id,
        evidence_ids: editing?.evidence_ids || [] });
      if (body_md === editor.value) {
        edit(null);
        preview.replaceChildren();
      }
      status.textContent = '공용 노트에 저장했습니다.';
      await refresh();
    } catch (error) {
      status.textContent = error.detail?.body_md ?
        '저장 충돌 · 최신본\n' + error.detail.body_md + '\n초안을 새 노트로 보관할 수 있습니다.' : error.message;
    }
  }
  async function refresh(cursor = 0) {
    const generation = ++seq;
    const params = new URLSearchParams({ cursor, q: search.value, category: category.value === 'manual' ? '' : category.value });
    const result = await api(path + '?' + params);
    if (generation !== seq) return;
    if (!cursor) list.replaceChildren();
    list.querySelector('.more')?.remove();
    for (const item of result.items) {
      if (category.value === 'manual' && item.kind === 'automatic') continue;
      list.append(h('article', {}, h('small', { text: item.category || '직접 저장' }),
        h('p', { text: item.body_md }), evidenceButtons(doc, item.evidence, visit),
        button('편집', () => edit(item)), button(item.kind === 'automatic' ? '강조 해제' : '삭제', async () => {
          if (!confirm('모든 접속자의 공용 기록에서 삭제할까요?')) return;
          await api(path + '/' + item.record_id, 'DELETE', undefined, version(item));
          if (['automatic', 'highlight'].includes(item.kind)) await refreshMarks(doc, category.value);
          await refresh();
        })));
    }
    if (result.next_cursor != null) list.append(button('더 보기', () => refresh(result.next_cursor), { class: 'more' }));
  }
  const legacy = h('details', {}, h('summary', { text: '이 브라우저의 기존 메모 · 문답 가져오기' }));
  const options = [...loadReaderNotes(doc.job_id).map(item => ({ local_id: item.id, kind: 'note', body_md: item.text })),
    ...loadQaLog(doc.job_id).map((item, n) => ({ local_id: 'qa-' + n, kind: 'answer', body_md: item.question + '\n\n' + item.answer }))];
  for (const [i, option] of options.entries()) {
    legacy.append(h('label', {}, h('input', { type: 'checkbox', value: i }), option.body_md));
  }
  legacy.append(button('선택 항목을 공용 노트로 복사', async () => {
    let count = 0;
    for (const input of legacy.querySelectorAll(':checked')) {
      const result = await api(base + '/imports', 'POST', [options[input.value]]);
      if (!result.items[0].duplicate) count++;
    }
    status.textContent = count + '건을 추가했습니다. 기존 항목은 그대로 남습니다.';
    await refresh();
  }));
  box.append(editor, h('div', { class: 'research-row' }, button('저장', () => save(false)),
    button('새 노트로 저장', () => save(true)), button('미리보기', async () => {
      const response = await fetch('/api/jobs/' + doc.job_id + '/render-preview', { method: 'POST', body: editor.value });
      if (!response.ok) throw Error('미리보기 실패');
      setTrustedHtml(preview, await response.text());
      typesetMath(preview);
    })), status, preview, h('div', { class: 'research-row' }, category, search),
    h('div', { class: 'research-row' }, ...['md', 'csv'].map(format =>
      h('a', { href: root + base + '/export?format=' + format, download: '', text: format.toUpperCase() + ' 내보내기' }))),
    legacy, list);
  search.oninput = () => refresh().catch(onError);
  category.onchange = () => Promise.all([refreshMarks(doc, category.value), refresh()]).catch(onError);
  return refresh();
}

export async function quizPanel(doc, box, run, visit) {
  const base = pathFor(doc);
  const count = h('input', { type: 'number', min: 1, max: 20, value: 5, 'aria-label': '문항 수' });
  const difficulty = select('난이도', { easy: '기초', medium: '중급', hard: '심화' }, 'medium');
  const body = h('div');
  function render(attempt, wrong = false) {
    const url = base + '/attempts/' + attempt.attempt_id;
    body.replaceChildren(h('h3', { text: '점수 ' + attempt.score + ' / ' + attempt.total + ' · ' + attempt.answered + '문항 제출' }),
      button(wrong ? '전체 보기' : '오답 복습', () => render(attempt, !wrong)),
      button('다시 풀기', () => start(attempt.run_id)));
    for (const item of attempt.items) {
      if (wrong && item.correct !== false) continue;
      const article = h('article', {}, h('strong', { text: item.prompt }));
      for (const [i, option] of item.options.entries()) {
        article.append(button((item.answer === i ? '✓ ' : '') + option, async () => {
          render(await api(url + '/answers', 'POST', { item_id: item.id, choice: i }));
        }, { disabled: item.choice != null, 'aria-pressed': String(item.choice === i) }));
      }
      if (item.choice == null) article.append(h('details', {}, h('summary', { text: '힌트' }), item.hint));
      else article.append(h('p', { text: (item.correct ? '정답 · ' : '오답 · ') + item.explanation }),
        button(item.page + '쪽 근거', node => visit(item, node), { title: item.quote }));
      body.append(article);
    }
  }
  async function start(rid) {
    const attempt = await api(base + '/quizzes/' + rid + '/attempts', 'POST', {});
    try { sessionStorage.setItem(base + '/quiz', attempt.attempt_id); } catch { /* Storage disabled. */ }
    render(attempt);
  }
  box.append(h('div', { class: 'research-row' }, count, difficulty, button('문제 생성', async () => {
    const result = await run('quiz', { count: Number(count.value), difficulty: difficulty.value });
    if (result?.result) await start(result.run_id);
  })), body);
  let prior;
  try { prior = sessionStorage.getItem(base + '/quiz'); } catch { /* Storage disabled. */ }
  if (prior) render(await api(base + '/attempts/' + prior));
  const history = await api(base + '/results?kind=quiz');
  for (const row of history.items.filter(i => i.result)) {
    box.append(button(row.result.quiz_count + '문항 · ' + new Date(row.created * 1000).toLocaleDateString(), () => start(row.run_id)));
  }
}

export async function referencePanel(doc, box, visit) {
  const base = pathFor(doc);
  let meta = await api(base + '/metadata');
  const fields = {};
  const citation = h('p');
  const format = select('인용 형식', { bibtex: 'BibTeX', apa: 'APA', ieee: 'IEEE' });
  const refs = h('div'), related = h('div');
  async function preview() {
    const data = await api(base + '/citations?format=' + format.value);
    citation.textContent = data.citation;
    refs.replaceChildren(h('h3', { text: '참고문헌' }));
    if (data.missing.length) refs.prepend(h('small', { text: '미확인 · ' + data.missing.join(', ') }));
    for (const ref of data.references) {
      refs.append(h('article', {}, button('[' + ref.number + '] ' + ref.text, b => visit(ref, b)),
        ...ref.mentions.map(page => button(page + '쪽 인용', b => visit({ page }, b)))));
    }
  }
  async function relations() {
    const data = await api(base + '/relations');
    const statuses = { unqueried: '미조회', success: '조회 완료', partial: '일부 실패', limited: '호출 제한', failed: '조회 실패' };
    related.replaceChildren(h('p', { text: (data.blocked ? '외부 전송 차단 · ' : '') + statuses[data.status] +
      (data.fetched ? ' · Semantic Scholar · ' + new Date(data.fetched * 1000).toLocaleString() : '') }));
    for (const [name, label] of Object.entries({ internal: '보관 논문', candidates: '제목 후보', related: '관련 논문', citations: '피인용 논문' })) {
      if (!data[name]) continue;
      related.append(h('h4', { text: label + ' · ' + data[name].length }));
      for (const paper of data[name]) {
        if (name === 'candidates') related.append(button(paper.title, async () => {
          await api(base + '/lookups', 'POST', { candidate: paper.paperId });
          await relations();
        }));
        else related.append(h('a', { text: paper.title, href: name === 'internal' ? '/#' + paper.job_id :
          'https://www.semanticscholar.org/paper/' + paper.paperId, target: '_blank', rel: 'noopener noreferrer' }));
      }
    }
  }
  for (const [field, label] of Object.entries({ title: '제목', authors: '저자', venue: '학술지', year: '연도', doi: 'DOI', arxiv: 'arXiv' })) {
    fields[field] = h('input', { value: meta[field] });
    box.append(h('label', {}, label, fields[field]));
  }
  format.onchange = () => preview().catch(onError);
  box.append(button('서지 저장', async () => {
    const body = Object.fromEntries(Object.entries(fields).map(([k, node]) => [k, node.value]));
    meta = await api(base + '/metadata', 'PATCH', body, version(meta));
    await preview();
    await relations();
  }), format, button('복사', () => copyTextToClipboard(citation.textContent)), citation, button('관련 논문 조회', async () => {
    if (!meta.doi && !meta.arxiv && !confirm('이 제목을 Semantic Scholar로 보낼까요?\n' + meta.title)) return;
    await api(base + '/lookups', 'POST', { confirmed_title: meta.title, force: true });
    await relations();
  }), related, refs);
  await Promise.all([preview(), relations()]);
}
