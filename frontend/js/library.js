import { state } from './state.js';
import { h, showToast } from './ui.js';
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

export async function changePolicy(doc) {
  const path = pathFor(doc) + '/policy';
  const current = await api(path);
  const allow = !current.external_allowed;
  const action = allow ? '논문 내용과 이미지를 외부 AI에 전송하고 공개 식별자로 학술 정보를 자동 조회할 수 있습니다.' :
    '새 외부 요청을 차단합니다. 이미 전송한 내용은 회수되지 않습니다.';
  if (!confirm(doc.title + '\n' + action + '\n모든 접속자에게 적용됩니다. 변경하시겠습니까?')) return;
  const policy = await api(path, 'PUT', { ...current, external_allowed: allow });
  Object.assign(doc, policy);
  if (doc.job_id === state.currentJobId) displayPolicy(doc);
}

function displayPolicy(doc) {
  for (const id of ['document-policy', 'research-policy']) {
    const node = byId(id);
    node.hidden = false;
    node.textContent = '외부 전송 ' + (doc.external_allowed ? '허용' : '차단');
    node.onclick = () => changePolicy(doc).catch(onError);
  }
}

export async function loadDocument(job) {
  if (!job.document_id || !byId('document-policy')) return;
  const doc = await api(pathFor(job));
  if (state.currentJobId !== doc.job_id) return;
  state.researchDocument = doc;
  displayPolicy(doc);
  if (doc.external_allowed && doc.revision_id) {
    const meta = await api(pathFor(doc) + '/metadata');
    if (meta.doi || meta.arxiv) await api(pathFor(doc) + '/lookups', 'POST', {});
  }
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
    const viewer = doc.revision_id && doc.workflow === 'reader' ? {
      open: true, page: item.page || doc.position.page || 1, lang: item.field === 'ko' ? 'ko' : 'orig',
    } : null;
    await openJob(doc.job_id, { reveal: true, viewer });
  };
  card.append(button(item.title, read, { class: 'paper-title' }));
  if (item.snippet) {
    card.append(h('p', { text: (page ? page + '쪽 · ' : '') + item.field + ' · ' + item.snippet }));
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
  labels = (await Promise.all([api('/folders'), api('/tags')])).flatMap(data => data.items);
  select.replaceChildren(new Option('전체 분류', ''), ...labels.map(l => new Option((l.kind === 'tags' ? '#' : '') + l.name, l.id)));
  select.value = prior;
  await list();
}

export function bindLibrary() {
  byId('library-open').onclick = () => openLibrary().catch(onError);
  byId('library-search').onclick = () => {
    byId('library-state').value = 'search';
    openLibrary().then(() => byId('library-query').focus()).catch(onError);
  };
  byId('library-close').onclick = () => byId('library').close();
  byId('library-filter').onsubmit = ev => { ev.preventDefault(); list().catch(onError); };
  for (const name of ['library-state', 'library-label']) byId(name).onchange = () => list().catch(onError);
}
