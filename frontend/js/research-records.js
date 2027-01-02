import { h, setTrustedHtml, typesetMath, copyTextToClipboard } from './ui.js';
import { setSharedHighlights } from './reader-notes.js';
import { loadReaderNotes } from './notes.js';
import { loadQaLog } from './qa-history.js';
import { api, root, button, version, pathFor, onError, lookupIdentifiers, lookupPreferenceControl } from './library.js';
import { buildViewerSearch } from './core.js';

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

export function notesPanel(doc, box, visit, getSelection, recordId = '') {
  const base = pathFor(doc);
  const path = base + '/records';
  const editor = h('textarea', { rows: 4, placeholder: 'Markdown, 수식 또는 코드로 메모하기', 'aria-label': '연구 노트' });
  const preview = h('div', { class: 'markdown-body' });
  const status = h('p', { role: 'status' });
  const search = h('input', { type: 'search', maxlength: 2000, placeholder: '노트 검색', 'aria-label': '노트 검색' });
  const kind = select('노트 종류', { '': '모든 종류', note: '메모', annotation: '주석',
    answer: '답변', citation: '인용', highlight: '직접 강조', automatic: '자동 강조' });
  const category = select('자동 강조 분류', { '': '전체', 목적: '목적', 방법: '방법', 결과: '결과', 한계: '한계', manual: '직접 저장' });
  const list = h('div');
  const exportLinks = ['md', 'csv'].map(format =>
    h('a', { download: '', text: format.toUpperCase() + ' 내보내기' }));
  const all = button('전체 노트 보기', () => {
    recordId = '';
    return refresh();
  });
  all.hidden = !recordId;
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
      else await api(path, 'POST', { body_md, ...(editing ? {} : getSelection()), revision_id: doc.revision_id,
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
    const manual = category.value === 'manual';
    const params = new URLSearchParams({ q: search.value, category: manual ? '' : category.value,
      kind: manual ? 'manual' : kind.value });
    if (recordId) params.set('record_id', recordId);
    all.hidden = !recordId;
    for (const [i, link] of exportLinks.entries()) {
      link.href = root + base + '/export?format=' + (i ? 'csv' : 'md') + '&' + params;
    }
    params.set('cursor', cursor);
    const result = await api(path + '?' + params);
    if (generation !== seq) return;
    if (!cursor) list.replaceChildren();
    if (recordId && !result.items.length) list.append(h('p', { text: '해당 기록이 삭제되었거나 변경되었습니다.' }));
    list.querySelector('.more')?.remove();
    for (const item of result.items) {
      list.append(h('article', { 'data-record': item.record_id }, h('small', { text: item.category || '직접 저장' }),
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
  const importRevision = doc.revision_id;
  const options = [...loadReaderNotes(doc.job_id).map(item => ({
    local_id: item.id, kind: item.kind === 'memo' ? 'note' : item.kind,
    page: item.page, lang: item.lang, body_md: item.text,
  })), ...loadQaLog(doc.job_id).map((item, n) => ({
    local_id: 'qa-' + n, kind: 'answer', history: true, page: item.page, lang: 'orig',
    body_md: item.question + '\n\n' + item.answer,
  }))];
  const legacy = h('details', { class: 'legacy-notes' },
    h('summary', { text: '이 브라우저의 기존 메모 · 문답 가져오기 (' + options.length + ')' }),
    h('p', { text: '선택한 항목만 이 논문의 공용 노트에 복사합니다. 모든 접속자가 볼 수 있으며 원본은 브라우저에 남습니다.' }));
  const labels = { note: '메모', citation: '인용', answer: '문답', highlight: '강조' };
  for (const [i, option] of options.entries()) {
    legacy.append(h('label', {}, h('input', { type: 'checkbox', value: i }),
      h('span', {}, h('strong', { text: labels[option.kind] + ' · ' + option.page + '쪽 · ' +
        (option.lang === 'ko' ? '번역' : '원문') }), option.body_md)));
  }
  if (options.length) legacy.append(button('선택 항목을 공용 노트로 복사', async node => {
    const checked = [...legacy.querySelectorAll(':checked')];
    if (!checked.length) throw Error('복사할 항목을 선택하세요.');
    node.disabled = true;
    let added = 0, duplicate = 0, failed = 0;
    try {
      for (const input of checked) {
        const option = options[input.value];
        input.parentElement.querySelector('small')?.remove();
        try {
          const result = await api(base + '/imports', 'POST', [{ ...option, revision_id: importRevision }]);
          if (result.items[0].error) throw Error(result.items[0].error);
          if (result.items[0].duplicate) duplicate++;
          else added++;
          input.checked = false;
        } catch (error) {
          failed++;
          input.parentElement.append(h('small', { text: error.message }));
        }
      }
      status.textContent = '복사 ' + added + '건 · 중복 ' + duplicate + '건 · 실패 ' + failed + '건';
      await Promise.all([refresh(), refreshMarks(doc, category.value)]);
    } finally { node.disabled = false; }
  }));
  box.append(editor, h('div', { class: 'research-row' }, button('저장', () => save(false)),
    button('새 노트로 저장', () => save(true)), button('미리보기', async () => {
      const response = await fetch('/api/jobs/' + doc.job_id + '/render-preview', { method: 'POST', body: editor.value });
      if (!response.ok) throw Error('미리보기 실패');
      setTrustedHtml(preview, await response.text());
      typesetMath(preview);
    })), status, preview, h('div', { class: 'research-row' }, kind, category, search),
    h('div', { class: 'research-row' }, ...exportLinks),
    legacy, all, list);
  search.oninput = () => { recordId = ''; refresh().catch(onError); };
  kind.onchange = () => {
    recordId = '';
    category.value = '';
    Promise.all([refreshMarks(doc), refresh()]).catch(onError);
  };
  category.onchange = () => {
    recordId = '';
    kind.value = category.value && category.value !== 'manual' ? 'automatic' : '';
    Promise.all([refreshMarks(doc, category.value), refresh()]).catch(onError);
  };
  return refresh();
}

const citationFields = {
  title: '제목', authors: '저자', venue: '학술지', year: '연도', volume: '권', issue: '호', pages: '쪽 범위',
  doi: 'DOI', arxiv: 'arXiv',
};
const localGroups = {
  internal_references: '이 논문이 인용한 자료',
  internal_citations: '이 논문을 인용한 자료',
  internal_related: '공통 용어가 있는 자료',
  internal: '같은 논문 후보',
};
const externalGroups = { candidates: '제목 후보', related: '관련 논문', citations: '피인용 논문' };
const lookupStates = {
  unqueried: '미조회', success: '조회 완료', partial: '일부만 조회됨',
  limited: '호출 제한', failed: '조회 실패', not_found: '식별자에 해당하는 논문 없음',
};

export function lookupStatus(data, now = Date.now()) {
  const retry = Number(data.retry_at) * 1000;
  if (data.blocked) return '외부 전송 차단 · 보관 자료만 표시합니다.';
  if (retry > now) return '호출 제한 · ' + new Date(retry).toLocaleString() + ' 이후 다시 조회할 수 있습니다.';
  if (data.status === 'limited') return '호출 제한 대기 종료 · 다시 조회할 수 있습니다.';
  return lookupStates[data.status] || '조회 상태를 확인하세요.';
}

function localCards(data, visit) {
  const area = h('section', { class: 'local-papers' }, h('h3', { text: '라이브러리에서 찾기' }));
  let count = 0;
  for (const [group, title] of Object.entries(localGroups)) {
    const items = data[group] || [];
    if (!items.length) continue;
    count += items.length;
    area.append(h('h4', { text: title + ' · ' + items.length }));
    for (const item of items) {
      const source = group === 'internal_citations' ? item.page : 1;
      const href = buildViewerSearch('', { open: true, page: source }) + '#' + encodeURIComponent(item.job_id);
      const match = { title: '제목 일치', arxiv: 'arXiv 일치', doi: 'DOI 일치' }[item.match];
      const card = h('article', {}, h('a', {
        text: item.title, href, target: '_blank', rel: 'noopener noreferrer',
        'aria-label': item.title + ' · 새 탭에서 읽기',
      }), h('small', { text: [item.year, match, item.terms?.join(' · ')].filter(Boolean).join(' · ') }));
      if (group === 'internal_references') {
        card.append(button(item.page + '쪽 출처', b => visit({ page: item.page }, b)));
      }
      area.append(card);
    }
  }
  if (!count) area.append(h('p', { text: '보관한 문서에서 연결된 논문을 찾지 못했습니다.' }));
  return area;
}

async function paperRelations(doc, panel, getMeta, visit) {
  const base = pathFor(doc);
  let sequence = 0;
  let release;
  async function load() {
    const seq = ++sequence;
    const data = await api(base + '/relations');
    if (sequence !== seq || !panel.isConnected) return;
    clearTimeout(release);
    const area = h('section', { class: 'external-papers' },
      h('h3', { text: 'Semantic Scholar' }), lookupPreferenceControl());
    const note = h('p', { role: 'status', text: lookupStatus(data) });
    const actions = [];
    let busy = false;
    const action = (text, payload) => {
      const node = button(text, async () => {
        if (busy || data.blocked || data.retry_at * 1000 > Date.now()) return;
        const params = payload();
        if (!params) return;
        busy = true;
        for (const control of actions) control.disabled = true;
        note.textContent = '조회 중…';
        try {
          await api(base + '/lookups', 'POST', params);
          await load();
        } catch (err) {
          note.textContent = err.message;
          busy = false;
          for (const control of actions) control.disabled = false;
        }
      });
      node.disabled = data.blocked || data.retry_at * 1000 > Date.now();
      actions.push(node);
      return node;
    };
    const fetchButton = action(data.fetched ? '외부 목록 새로고침' : '관련 논문 조회', () => {
      const meta = getMeta();
      if (!meta) throw Error('수정한 서지를 먼저 저장하세요.');
      if (meta.doi || meta.arxiv) return { force: true };
      if (!confirm('다음 제목만 Semantic Scholar로 보낼까요?\n' + meta.title)) return null;
      return { confirmed_title: meta.title, force: true };
    });
    area.append(note, fetchButton);
    if (data.paper) area.append(h('p', { text: '조회한 논문 · ' + data.paper.title }));
    for (const [name, label] of Object.entries(externalGroups)) {
      const papers = data[name];
      if (!papers) continue;
      const saved = data.stale?.includes(name) ? '이전 결과 · ' : '';
      const suffix = name === 'citations' && data.next_cursor ? '건 표시' : '건';
      area.append(h('h4', { text: label + ' · ' + papers.length + suffix }));
      const time = data.collection_times?.[name] || data.fetched;
      if (time) area.append(h('small', { text: saved + new Date(time * 1000).toLocaleString() }));
      for (const paper of papers) {
        const title = [paper.title, paper.year].filter(Boolean).join(' · ');
        if (name === 'candidates') area.append(action(title, () => ({ candidate: paper.paperId })));
        else area.append(h('a', { text: title, href: 'https://www.semanticscholar.org/paper/' + paper.paperId,
          target: '_blank', rel: 'noopener noreferrer' }));
      }
      if (name === 'citations' && data.next_cursor) {
        area.append(action('피인용 논문 더 보기', () => ({ cursor: data.next_cursor })));
      }
    }
    if (!data.blocked && data.retry_at * 1000 > Date.now()) {
      release = setTimeout(() => {
        if (!panel.isConnected || seq !== sequence) return;
        note.textContent = lookupStatus(data);
        for (const control of actions) control.disabled = false;
      }, Math.min(2147483647, data.retry_at * 1000 - Date.now() + 100));
    }
    panel.replaceChildren(localCards(data, visit), area);
  }
  panel.addEventListener('refresh', () => load().catch(onError));
  return load();
}

const metadataDrafts = new Map();

export async function referencePanel(doc, box, visit) {
  const base = pathFor(doc);
  let meta = await api(base + '/metadata');
  const fields = {};
  const citation = h('p', { class: 'citation-preview' });
  const format = select('인용 형식', { bibtex: 'BibTeX', apa: 'APA', ieee: 'IEEE' });
  const refs = h('div'), related = h('div', { id: 'paper-relations', class: 'paper-relations' });
  const notice = h('small', { role: 'status' });
  const origin = h('small');
  const missing = h('small');
  const editor = h('details', { class: 'metadata-editor' }, h('summary', { text: '서지 확인 및 편집' }));
  const values = () => Object.fromEntries(Object.entries(fields).map(([k, node]) => [k, node.value.trim()]));
  const draft = metadataDrafts.get(base);
  const dirty = () => Object.entries(values()).some(([k, v]) => meta[k] !== v);
  function remember() {
    if (dirty()) metadataDrafts.set(base, { version: metadataDrafts.get(base)?.version || meta.version, fields: values() });
    else metadataDrafts.delete(base);
  }
  let previewId = 0;
  async function preview() {
    const seq = ++previewId;
    const data = await api(base + '/citations?format=' + format.value);
    if (seq !== previewId) return;
    citation.textContent = data.citation;
    origin.textContent = data.source === 'candidate' ? '자동 추출한 서지를 확인하세요.' : '직접 저장한 서지';
    missing.textContent = data.missing.length ? '미확인 · ' + data.missing.map(k => citationFields[k]).join(', ') : '';
    refs.replaceChildren(h('h3', { text: '참고문헌 · ' + data.references.length }));
    for (const ref of data.references) {
      refs.append(h('article', {}, button('[' + ref.number + '] ' + ref.text, b => visit(ref, b)),
        ref.ambiguous ? h('small', { text: '같은 표기가 여러 번 나타납니다. 원문을 확인하세요.' }) : null,
        ...ref.mentions.map(page => button(page + '쪽 인용', b => visit({ page }, b)))));
    }
  }
  for (const [field, label] of Object.entries(citationFields)) {
    const placeholder = { authors: 'Kim, Jiho; 이수현', pages: '21–34', year: '2026' }[field];
    fields[field] = h('input', { value: draft?.fields[field] ?? meta[field], placeholder });
    fields[field].oninput = remember;
    editor.append(h('label', {}, label, fields[field]));
  }
  editor.open = !!draft;
  const conflict = h('div');
  const showConflict = () => {
    notice.textContent = '서지가 변경되었습니다. 아래 최신본과 입력한 초안을 비교하세요.';
    conflict.replaceChildren(h('p', { text: Object.entries(citationFields)
      .map(([k, label]) => label + ' · ' + (meta[k] || '미확인')).join('\n') }),
      button('최신본 불러오기', () => {
        for (const [key, node] of Object.entries(fields)) node.value = meta[key];
        remember();
        conflict.replaceChildren();
        notice.textContent = '최신본을 불러왔습니다.';
      }), button('초안으로 계속 편집', () => {
        metadataDrafts.set(base, { version: meta.version, fields: values() });
        conflict.replaceChildren();
        notice.textContent = '변경 사항을 확인한 뒤 저장하세요.';
      }));
  };
  if (draft && draft.version !== meta.version) showConflict();
  const save = button('서지 저장', async node => {
    if (conflict.childElementCount) return;
    const body = values();
    node.disabled = true;
    try {
      meta = await api(base + '/metadata', 'PATCH', body, version(meta));
      doc.version = meta.version;
      metadataDrafts.delete(base);
      remember();
      notice.textContent = '공용 서지를 저장했습니다.';
      await preview();
      related.dispatchEvent(new Event('refresh'));
      lookupIdentifiers(doc, meta).catch(onError);
    } catch (err) {
      if (err.status !== 409) throw err;
      meta = await api(base + '/metadata');
      showConflict();
    } finally {
      node.disabled = false;
    }
  });
  editor.append(save, notice, conflict);
  format.onchange = () => preview().catch(onError);
  box.append(h('h3', { text: '이 논문 인용' }), origin, editor,
    h('div', { class: 'research-row' }, format, button('인용 복사', () => copyTextToClipboard(citation.textContent))),
    missing, citation, related, refs);
  await Promise.all([preview(), paperRelations(doc, related, () => dirty() ? null : meta, visit)]);
}
