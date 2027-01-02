import { state } from './state.js';
import { h, localGet, localSet, showToast } from './ui.js';
import { openJob, refreshJobs, closeDeletedJob } from './jobs.js';

export const root = '/api/research/v1';
export const byId = id => document.getElementById(id);
export const pathFor = doc => '/documents/' + doc.document_id;
export const version = item => ({ 'If-Match': String(item.version) });

export async function api(path, method = 'GET', body, headers = {}) {
  const response = await fetch(root + path, {
    method, headers: { 'Content-Type': 'application/json', ...headers },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: 'no-store', signal: AbortSignal.timeout(30000),
    keepalive: method === 'PUT' && path.endsWith('/position'),
  });
  const result = await response.json();
  if (!response.ok) {
    const message = typeof result.detail === 'string' ? result.detail :
      response.status === 409 ? '다른 화면에서 변경되었습니다. 최신본을 확인하세요.' : '입력과 문서 상태를 확인하세요.';
    throw Object.assign(new Error(message), { status: response.status, detail: result.detail });
  }
  return result;
}

export function onError(error) {
  const message = error.status === 404 ? '문서를 사용할 수 없습니다. 초안을 복사한 뒤 휴지통을 확인하세요.' : error.message;
  if (byId('library').open) byId('library-list').prepend(h('p', { role: 'alert', text: message }));
  else if (state.viewerOpen) byId('research-status').textContent = message;
  else showToast(message, 'error');
}

export function button(text, fn, attrs = {}) {
  const node = h('button', { type: 'button', text, ...attrs });
  node.onclick = async () => {
    try { await fn(node); } catch (error) { onError(error); }
  };
  return node;
}

const lookupKey = 'research-auto-lookup';
let lookupPreference;

export function autoLookupEnabled() {
  return lookupPreference ?? (localGet(lookupKey) !== 'off');
}

export function lookupPreferenceControl() {
  const input = h('input', { type: 'checkbox', 'data-auto-lookup': true });
  input.checked = autoLookupEnabled();
  input.onchange = () => {
    lookupPreference = input.checked;
    localSet(lookupKey, input.checked ? 'on' : 'off');
    for (const other of document.querySelectorAll('[data-auto-lookup]')) other.checked = input.checked;
  };
  return h('label', { class: 'lookup-preference' }, input,
    h('span', { text: '허용된 논문의 DOI·arXiv ID 자동 조회 · 이 브라우저' }));
}

function relationsChanged(doc) {
  if (state.currentJobId === doc.job_id) byId('paper-relations')?.dispatchEvent(new Event('refresh'));
}

export async function changePolicy(doc, fromReader = false) {
  const valid = () => !fromReader || (state.currentJobId === doc.job_id && state.researchDocument === doc && !state.opening);
  if (!valid()) return;
  const path = pathFor(doc) + '/policy';
  const current = await api(path);
  if (!valid()) return;
  const allow = !current.external_allowed;
  const action = allow ? '논문 내용과 이미지를 외부 AI에 전송할 수 있습니다. ' +
    (autoLookupEnabled() ? '공개 식별자가 있으면 Semantic Scholar에서 자동 조회합니다.' :
      '이 브라우저의 자동 학술 조회는 꺼져 있습니다. 다른 브라우저는 조회할 수 있습니다.') :
    '새 외부 요청을 차단합니다. 이미 전송한 내용은 회수되지 않습니다.';
  if (!confirm(doc.title + '\n' + action + '\n모든 접속자에게 적용됩니다. 변경하시겠습니까?')) return;
  const policy = await api(path, 'PUT', { ...current, external_allowed: allow });
  Object.assign(doc, policy);
  if (doc.job_id === state.currentJobId && state.researchDocument?.document_id === doc.document_id) {
    Object.assign(state.researchDocument, policy);
    displayPolicy(state.researchDocument);
  }
  relationsChanged(doc);
  if (allow) lookupIdentifiers(doc).catch(onError);
}

let loadSequence = 0;
export function clearDocument() {
  loadSequence++;
  state.researchDocument = null;
  state.sharedMarks = null;
  if (typeof document === 'undefined') return;
  for (const id of ['document-policy', 'research-policy']) {
    const node = byId(id);
    if (!node) continue;
    node.hidden = true;
    node.onclick = null;
  }
}

function displayPolicy(doc) {
  for (const id of ['document-policy', 'research-policy']) {
    const node = byId(id);
    node.hidden = false;
    node.textContent = '외부 전송 ' + (doc.external_allowed ? '허용' : '차단');
    node.onclick = () => changePolicy(doc, true).catch(onError);
  }
}

export async function lookupIdentifiers(doc, metadata = null) {
  if (!autoLookupEnabled() || !doc.external_allowed || !doc.revision_id) return;
  const policyVersion = doc.policy_version;
  const meta = metadata || await api(pathFor(doc) + '/metadata');
  if ((meta.doi || meta.arxiv) && doc.external_allowed && policyVersion === doc.policy_version && autoLookupEnabled()) {
    await api(pathFor(doc) + '/lookups', 'POST', {});
    relationsChanged(doc);
  }
}

export async function loadDocument(job) {
  if (!job.document_id || !byId('document-policy')) return;
  const seq = ++loadSequence;
  const doc = await api(pathFor(job));
  if (state.currentJobId !== doc.job_id || seq !== loadSequence) return;
  const prior = state.researchDocument;
  const same = prior?.document_id === doc.document_id;
  const sourceChanged = same && prior.revision_id !== doc.revision_id;
  const translationChanged = same && prior.translation_run_id !== doc.translation_run_id;
  const active = same ? Object.assign(prior, doc) : doc;
  state.researchDocument = active;
  displayPolicy(active);
  if (sourceChanged || translationChanged) {
    document.dispatchEvent(new CustomEvent('publicationchange', { detail: { active, sourceChanged, translationChanged } }));
  }
  if (!same || sourceChanged) lookupIdentifiers(active).catch(error => {
    if (state.researchDocument === active) onError(error);
  });
  return active;
}

let labels = [], generation = 0;
async function editLabels(doc, kind) {
  const field = kind === 'tags' ? 'tag_ids' : 'folder_ids';
  const names = doc.labels.filter(l => l.kind === kind).map(l => l.name);
  const input = prompt((kind === 'tags' ? '태그' : '폴더') + ' 이름을 쉼표로 구분해 입력하세요.', names.join(', '));
  if (input === null) return;
  const ids = [];
  for (const name of new Set(input.split(',').map(s => s.trim()).filter(Boolean))) {
    const existing = labels.find(label => label.kind === kind && label.name === name);
    ids.push((existing || await api('/' + kind, 'POST', { name })).id);
  }
  await api(pathFor(doc), 'PATCH', { [field]: ids }, version(doc));
  await openLibrary();
}

const fieldNames = { title: '제목', metadata: '서지', orig: '원문', ko: '번역', summary: '요약',
  glossary: '용어 사전', notes: '노트·강조', folders: '폴더', tags: '태그' };

function snippet(item) {
  const title = [item.page && item.page + '쪽', fieldNames[item.field] || item.field,
    item.previous_revision && '이전 버전'].filter(Boolean).join(' · ');
  const text = h('p');
  const at = item.match ? item.snippet.indexOf(item.match) : -1;
  if (at >= 0) text.append(item.snippet.slice(0, at), h('mark', { text: item.match }),
    item.snippet.slice(at + item.match.length));
  else text.textContent = item.snippet;
  return h('div', { class: 'search-snippet' }, h('small', { text: title }), text);
}

function row(item) {
  const path = pathFor(item);
  const card = h('article');
  const title = h('strong', { text: item.title });
  if (item.state === 'trashed') {
    card.append(title, h('p', { text: new Date(item.purge_after * 1000).toLocaleString() + '까지 복원 가능' }),
      button('복원', async () => {
        await api(path + '/restore', 'POST', {}, version(item));
        refreshJobs();
        await list();
      }));
    return card;
  }
  const page = item.page || item.position?.page;
  const read = async () => {
    const doc = await api(path);
    byId('library').close();
    const hit = item.page && item.revision_id === doc.revision_id ? item.page : null;
    const viewer = doc.revision_id && doc.workflow === 'reader' ? {
      open: true, resume: !hit,
      page: hit || (doc.position.revision_id === doc.revision_id && doc.position.page) || 1,
      lang: item.field === 'ko' ? 'ko' : 'orig',
      researchTarget: item.field ? { documentId: item.document_id, field: item.field,
        recordId: item.record_id, runId: item.run_id } : null,
    } : null;
    await openJob(doc.job_id, { reveal: true, viewer });
  };
  card.append(button(item.title, read, { class: 'paper-title' }));
  if (item.snippet) {
    card.append(snippet(item));
    return card;
  }
  card.append(h('p', { text: [page ? page + ' / ' + item.page_count + '쪽' : '읽기 전',
    ...item.labels.map(l => (l.kind === 'tags' ? '#' : '') + l.name)].join(' · ') }));
  card.append(h('div', { class: 'research-row' },
    button(item.favorite ? '★ 즐겨찾기 해제' : '☆ 즐겨찾기', async () => {
      await api(path, 'PATCH', { favorite: !item.favorite }, version(item));
      await list();
    }),
    button('폴더', () => editLabels(item, 'folders')), button('태그', () => editLabels(item, 'tags')),
    button('제목', async () => {
      const title = prompt('공용 제목', item.title)?.trim();
      if (!title) return;
      await api(path, 'PATCH', { title }, version(item));
      await list();
    }),
    button(item.external_allowed ? '외부 전송 허용' : '외부 전송 차단', async () => { await changePolicy(item); await list(); }),
    button('휴지통', async () => {
      if (!confirm(item.title + '\n모든 접속자의 문서와 연구 기록이 휴지통으로 이동합니다. 30일 동안 복원할 수 있습니다.')) return;
      await api(path + '/trash', 'POST', {}, version(item));
      closeDeletedJob(item.job_id);
      refreshJobs();
      await list();
    })));
  return card;
}

async function list(cursor = 0) {
  const seq = ++generation;
  const target = byId('library-list');
  const mode = byId('library-state').value;
  const q = byId('library-query').value.trim();
  const params = new URLSearchParams({ q, cursor });
  const fields = byId('library-fields');
  fields.hidden = mode !== 'search';
  if (!fields.hidden && fields.value) params.set('fields', fields.value);
  if (mode === 'search' && !q) {
    target.replaceChildren(h('p', { text: '검색어를 입력해 원문, 번역과 공용 기록을 찾으세요.' }));
    return;
  }
  const label = labels.find(l => l.id === byId('library-label').value);
  if (mode === 'trashed') params.set('state', mode);
  if (mode === 'favorite') params.set('favorite', 'true');
  if (label) params.set(label.kind === 'tags' ? 'tag' : 'folder', label.id);
  if (!cursor) target.replaceChildren();
  const data = await api((mode === 'search' && q ? '/search?' : '/documents?') + params);
  if (seq !== generation) return;
  target.querySelector('.more')?.remove();
  target.append(...data.items.map(row));
  if (data.next_cursor != null) target.append(button('더 보기', () => list(data.next_cursor), { class: 'more' }));
  if (!target.childElementCount) target.append(h('p', { text: '해당하는 자료가 없습니다.' }));
}

async function openLibrary() {
  const dialog = byId('library');
  if (!dialog.open) dialog.showModal();
  const select = byId('library-label');
  const prior = select.value;
  if (!byId('manage-label')) {
    select.after(button('분류 관리', async () => {
      const label = labels.find(l => l.id === select.value);
      if (!label) throw Error('먼저 변경할 폴더나 태그를 선택하세요.');
      const name = prompt('공용 분류의 새 이름을 입력하세요. 비우면 분류를 삭제합니다.', label.name);
      if (name == null) return;
      const path = '/' + label.kind + '/' + label.id;
      if (name.trim()) {
        let parent = label.parent;
        if (label.kind === 'folders') {
          const folder = prompt('상위 폴더 이름을 입력하세요. 비우면 최상위로 이동합니다.',
            labels.find(l => l.id === parent)?.name || '');
          if (folder == null) return;
          parent = labels.find(l => l.kind === 'folders' && l.name === folder.trim())?.id || null;
          if (folder.trim() && !parent) throw Error('등록된 폴더 이름을 입력하세요.');
        }
        await api(path, 'PATCH', { name, parent }, version(label));
      } else if (confirm('공용 분류 연결을 모두 해제할까요? 문서는 유지됩니다.')) {
        await api(path, 'DELETE', undefined, version(label));
      }
      await openLibrary();
    }, { id: 'manage-label' }));
  }
  labels = (await Promise.all([api('/folders'), api('/tags')])).flatMap(data => data.items);
  select.replaceChildren(new Option('전체 분류', ''), ...labels.map(l => new Option((l.kind === 'tags' ? '#' : '') + l.name, l.id)));
  select.value = prior;
  await list();
}

async function showRecent() {
  const container = byId('recent-papers');
  if (!container || byId('empty-state').hidden || document.hidden) return;
  const data = await api('/documents?limit=5');
  const papers = data.items.map(item => {
    const paper = row(item);
    const progress = item.position?.page && item.page_count
      ? h('progress', { max: item.page_count, value: item.position.page, 'aria-label': '읽기 진도' })
      : h('small', { text: item.workflow === 'reader' ? 'PDF' : 'ZIP' });
    return h('div', { class: 'recent-item' },
      h('span', { text: item.favorite ? '★' : '↗', 'aria-hidden': 'true' }),
      paper.querySelector('.paper-title'), progress, paper.querySelector('p'));
  });
  byId('recent-list').replaceChildren(...papers);
  container.hidden = !papers.length;
}

export function bindLibrary() {
  byId('library-filter').before(lookupPreferenceControl());
  window.addEventListener('storage', event => {
    if (event.key !== lookupKey && event.key !== null) return;
    lookupPreference = undefined;
    for (const node of document.querySelectorAll('[data-auto-lookup]')) node.checked = autoLookupEnabled();
  });
  const refresh = () => showRecent().catch(onError);
  byId('recent-all').onclick = () => {
    byId('library-state').value = 'active';
    byId('library-query').value = byId('library-label').value = '';
    openLibrary().catch(onError);
  };
  new MutationObserver(refresh).observe(byId('empty-state'), { attributes: true, attributeFilter: ['hidden'] });
  byId('library').addEventListener('close', refresh);
  document.addEventListener('visibilitychange', refresh);
  refresh();
  byId('library-open').onclick = () => openLibrary().catch(onError);
  byId('library-search').onclick = () => {
    byId('library-state').value = 'search';
    openLibrary().then(() => byId('library-query').focus()).catch(onError);
  };
  byId('library-close').onclick = () => byId('library').close();
  byId('library-filter').onsubmit = ev => { ev.preventDefault(); list().catch(onError); };
  for (const name of ['library-state', 'library-label', 'library-fields']) byId(name).onchange = () => list().catch(onError);
}
