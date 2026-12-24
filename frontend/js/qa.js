import {
  QA_EFFORTS, QA_LS_EFFORT, QA_LS_PROVIDER, QA_LS_SUMMARY, QA_LS_THINKING, QA_SUMMARIES,
  qaModelKey,
} from './constants.js';
import {
  buildQaBody, clampQaPage, pickQaModels, pickQaProvider, qaProviderHint, qaThinkingDefault,
  rateLimitNotice,
} from './core.js';
import { el, state } from './state.js';
import {
  applyRetryLock, copyTextToClipboard, h, localGet, localSet, lockRetry, retryLockRemaining, safeParse,
  setTrustedHtml, showToast, typesetMath,
} from './ui.js';
import { POLL_TIMEOUT_MS, apiGet, requestSignal } from './api.js';
import { forgetQa, loadQaLog, recordQaAnswer } from './qa-history.js';
import { saveAnswerNote } from './reader-notes.js';

/* ============================ 질문 (Q&A) ============================
 * 완료된 잡의 페이지 텍스트에 대해 선택한 LLM(OpenAI Responses/Chat·Ollama)에게
 * 질문하는 결과 탭. 공급자/모델/effort/thinking/summary 선택은 localStorage에
 * 기억하고, 카탈로그(/api/providers)는 탭 최초 활성화 시 1회만 불러온다.
 * 미완료(취소 포함) 잡에는 플레이스홀더만 노출 — 폼 자체가 숨겨진다.
 * ================================================================== */


const drafts = new Map();
let sending = null;

// 지운 작업의 쓰다 만 질문과 문답.
export function forgetQaForJob(id) {
  drafts.delete(id);
  forgetQa(id);
}

export function selectionQuestion(text) {
  const prefix = '다음 선택 문장을 문맥에 맞게 쉽게 설명해줘:\n\n';
  // Match the textarea's UTF-16 maxlength without leaving a split surrogate.
  return (prefix + text).slice(0, 2000).replace(/[\uD800-\uDBFF]$/, '');
}

function questionError(detail) {
  if (typeof detail === 'string') return detail;
  if (!Array.isArray(detail)) return '';
  if (detail.some((e) => e.type === 'string_too_long')) return '질문은 2,000자 이내로 입력하세요.';
  if (detail.some((e) => e.loc?.includes('page'))) return '문서의 페이지 범위를 확인하세요.';
  return '질문 내용을 확인한 뒤 다시 시도하세요.';
}

// 잡 전환·삭제 공통 정리 훅 (teardownConnections에서 호출) — 이전 잡의 대화
// 로그를 비우고 진행 중 요청의 응답을 무효화한다. 컨트롤/카탈로그는 잡과
// 무관한 사용자 설정이므로 유지한다.
export function teardownQa() {
  const id = state.currentJobId;
  const text = el.qaInput?.value || sending?.question || '';
  if (id && text) drafts.set(id, { text, page: el.qaPage?.value || '1' });
  else if (id) drafts.delete(id);
  if (el.qaInput) el.qaInput.value = '';
  if (sending) sending.controller.abort();
  sending = null;
  state.qaGen += 1; // 진행 중이던 질문 응답은 도착해도 무시된다
  state.qaBusy = false;
  state.qaTotalPages = 0;
  if (!el.qaLog) return; // grabEls 이전(이론상) 방어
  el.qaLog.textContent = '';
  setQaBusyUI(false);
  showQaPlaceholder(); // 다음 done 잡의 initQaForJob이 폼을 다시 연다
}

export function showQaPlaceholder() {
  el.qaPlaceholder.hidden = false;
  el.qaBodyWrap.hidden = true;
}

// 완료(done) 잡의 결과 렌더에서 호출 — 폼 노출 + 페이지 입력 기본/상한 설정.
// 총 페이지 수는 결과의 원본 페이지 목록(pages) 우선, 없으면 진행 스냅샷.
export function initQaForJob(job) {
  const r = (job && job.result) || {};
  const total = (Array.isArray(r.pages) && r.pages.length) ||
    Number(((job || {}).progress || {}).total_pages) || 0;
  state.qaTotalPages = total;
  el.qaPlaceholder.hidden = true;
  el.qaBodyWrap.hidden = false;
  const draft = drafts.get(job.job_id);
  el.qaInput.value = draft?.text || '';
  el.qaPage.value = String(clampQaPage(draft?.page || 1, total));
  state.qaPageTouched = !!draft;
  if (total >= 1) el.qaPage.max = String(total);
  else el.qaPage.removeAttribute('max');
  if (!el.qaLog.firstChild) restoreQaLog(job.job_id);
}

// 되살린 뒤 질문 탭을 처음 열 때 한 번 맨 아래로 내린다 — 숨은 동안에는 스크롤되지 않는다.
let scrollRestored = false;

function restoreQaLog(id) {
  const items = loadQaLog(id);
  for (const item of items) {
    appendQaMessage('user', item.question);
    renderQaAnswer(appendQaMessage('assistant', ''), item);
  }
  scrollRestored = items.length > 0;
}

// 질문 탭 활성화 진입점 — 카탈로그 미로드 시에만 fetch (실패 시 다음 활성화에 재시도).
export function initQaTab() {
  if (scrollRestored) el.qaLog.scrollTop = el.qaLog.scrollHeight;
  scrollRestored = false;
  if (state.qaCatalog || state.qaCatalogLoading) return;
  loadQaCatalog();
}

export function setQaCatalogNote(text) {
  el.qaProvider.textContent = '';
  el.qaProvider.appendChild(h('option', { value: '', text }));
  el.qaModel.textContent = '';
  el.qaModel.appendChild(h('option', { value: '', text: '—' }));
}

export async function loadQaCatalog() {
  state.qaCatalogLoading = true;
  setQaCatalogNote('공급자 확인 중…');
  let catalog = null;
  try {
    catalog = await apiGet('/api/providers', { timeoutMs: POLL_TIMEOUT_MS });
  } catch (_) { /* 아래 공통 실패 처리 */ }
  state.qaCatalogLoading = false;
  if (!catalog || !Array.isArray(catalog.providers) || !catalog.providers.length) {
    setQaCatalogNote('공급자 정보를 불러오지 못했습니다');
    showToast('LLM 공급자 정보를 불러오지 못했습니다. 탭을 다시 열면 재시도합니다.', 'error');
    return;
  }
  state.qaCatalog = catalog;

  // 저장된 선택 복원 — 쓸 수 있는 공급자 우선(저장값 → 서버 기본 → 첫 가용 공급자, 로컬 의도는
  // 로컬로만). 고른 값은 저장하지 않는다 — 저장은 사용자가 공급자를 바꿀 때(app.js)만 한다.
  // 예전에는 로컬 서버가 잠깐 바쁜 사이 고른 원격 공급자를 사용자 선택으로 덮어써 굳혔다
  // (delta-api-frontend-infra-2).
  state.qaProvider = pickQaProvider(catalog, localGet(QA_LS_PROVIDER));

  const savedEffort = localGet(QA_LS_EFFORT);
  state.qaEffort = QA_EFFORTS.includes(savedEffort) ? savedEffort
    : (QA_EFFORTS.includes(catalog.default_reasoning_effort) ? catalog.default_reasoning_effort : 'default');
  // 고른 적이 없으면 공급자에 따라(원격만 켜짐) — updateQaProviderControls가 공급자를 바꿀 때도 다시 정한다
  state.qaThinking = qaThinkingDefault(catalog, state.qaProvider, localGet(QA_LS_THINKING));
  const savedSummary = localGet(QA_LS_SUMMARY);
  state.qaSummary = QA_SUMMARIES.includes(savedSummary) ? savedSummary : 'none';
  el.qaEffort.value = state.qaEffort;

  el.qaProvider.textContent = '';
  for (const p of catalog.providers) {
    if (!p || !p.id) continue;
    el.qaProvider.appendChild(h('option', {
      value: p.id,
      text: p.available ? String(p.label || p.id) : `${p.label || p.id} (설정 필요)`,
    }));
  }
  el.qaProvider.value = state.qaProvider;
  updateQaProviderControls();
}

// 공급자 선택에 맞춰 모델 목록/summary 가용성/thinking 표시를 갱신.
// (Localight updateProviderControls 이식 — 공급자별 저장 모델 복원 포함)
export function updateQaProviderControls() {
  const picked = pickQaModels(state.qaCatalog, state.qaProvider);
  // Thinking을 직접 고른 적이 없으면 공급자의 기본(원격만 켜짐)을 따른다
  state.qaThinking = qaThinkingDefault(
    state.qaCatalog, state.qaProvider, localGet(QA_LS_THINKING),
  );

  el.qaModel.textContent = '';
  const names = picked.models.length ? picked.models : [''];
  for (const name of names) {
    el.qaModel.appendChild(h('option', { value: name, text: name || '모델 없음' }));
  }
  const savedModel = localGet(qaModelKey(state.qaProvider)) || '';
  state.qaModel = picked.models.includes(savedModel) ? savedModel : picked.defaultModel;
  el.qaModel.value = state.qaModel;
  if (el.qaModel.value !== state.qaModel) { // default_model이 목록에 없는 방어
    state.qaModel = names[0] || '';
    el.qaModel.value = state.qaModel;
  }
  if (state.qaModel) localSet(qaModelKey(state.qaProvider), state.qaModel);

  // summary는 OpenAI Responses(supports_reasoning_summary) + Thinking 켜짐에서만 의미 있음
  const summaryOn = picked.supportsSummary && state.qaThinking;
  el.qaSummary.disabled = !summaryOn;
  el.qaSummaryField.classList.toggle('unsupported', !summaryOn);
  el.qaSummary.value = summaryOn ? state.qaSummary : 'none';

  el.qaThinking.classList.toggle('active', state.qaThinking);
  el.qaThinking.setAttribute('aria-pressed', state.qaThinking ? 'true' : 'false');
  el.qaThinking.innerHTML = '<i></i>Thinking ' + (state.qaThinking ? 'ON' : 'OFF');
}

export function qaProviderLabel(providerId) {
  const providers = (state.qaCatalog && state.qaCatalog.providers) || [];
  const p = providers.find((x) => x && x.id === providerId);
  return (p && p.label) || providerId || '모델';
}

// 대화 로그에 말풍선 추가. kind: 'user' | 'assistant' (+ ' loading'/' error')
export function appendQaMessage(kind, text) {
  const node = h('div', { class: `qa-msg ${kind}`, text });
  el.qaLog.appendChild(node);
  el.qaLog.scrollTop = el.qaLog.scrollHeight;
  return node;
}

export function setQaMessageError(node, message) {
  node.classList.remove('loading');
  node.classList.add('error');
  node.textContent = message;
  el.qaLog.scrollTop = el.qaLog.scrollHeight;
}

// 응답 도착 — 로딩 말풍선을 답변 + 메타 한 줄(공급자 · 모델 · effort)로 교체,
// reasoning summary가 있으면 접힌 <details>로 덧붙인다.
// 답변은 마크다운·TeX로 온다 — 서버가 /html과 같은 안전 렌더러로 만든 조각(answer_html: 텍스트
// 이스케이프, 이미지는 잡 파일만)을 붙이고 수식은 KaTeX로 조판한다. 예전에는 '**TURBOQUANT**'·
// '$$D…$$'가 글자 그대로 보였다. 조각이 없으면(구 서버) 원문 글자 그대로.
export function renderQaAnswer(node, d) {
  node.classList.remove('loading');
  const html = typeof d.answer_html === 'string' ? d.answer_html : '';
  if (html) {
    node.textContent = '';
    const body = h('div', { class: 'qa-answer markdown-body' });
    setTrustedHtml(body, html);
    typesetMath(body);
    node.appendChild(body);
  } else {
    node.textContent = String(d.answer || '');
  }
  const meta = [qaProviderLabel(d.provider || state.qaProvider), d.model, d.reasoning_effort,
    d.page && `${d.page}페이지`]
    .filter((x) => typeof x === 'string' && x)
    .join(' · ');
  if (meta) node.appendChild(h('div', { class: 'qa-meta', text: meta }));
  if (d.reasoning_summary) {
    node.appendChild(h('details', { class: 'qa-summary' },
      h('summary', { text: 'Reasoning summary' }),
      h('p', { text: String(d.reasoning_summary) })));
  }
  if (d.question) node.appendChild(answerActions(d));
  el.qaLog.scrollTop = el.qaLog.scrollHeight;
}

function answerActions(item) {
  const copy = h('button', { class: 'btn btn-small', type: 'button', text: '복사' });
  copy.addEventListener('click', async () => {
    const ok = await copyTextToClipboard(item.answer);
    showToast(ok ? '답변을 Markdown으로 복사했습니다.' : '클립보드 복사에 실패했습니다.', ok ? '' : 'error');
  });
  const keep = h('button', { class: 'btn btn-small', type: 'button', text: '메모에 저장' });
  keep.addEventListener('click', () => saveAnswerNote(item));
  return h('div', { class: 'qa-actions' }, copy, keep);
}

let sentFrom = null; // 질문을 보낼 때 포커스가 있던 입력창·버튼

export function setQaBusyUI(on) {
  // 비활성·숨김이 되는 자리에 있던 키보드 포커스는 [질문 취소]가 맡았다가 끝나면 돌려준다
  const focused = globalThis.document?.activeElement;
  if (on && [el.qaInput, el.qaSend].includes(focused)) sentFrom = focused;
  const back = !on && focused === el.qaCancel ? sentFrom : null;
  el.qaInput.disabled = on;
  el.qaSend.disabled = on;
  if (el.qaCancel) {
    el.qaSend.hidden = on;
    el.qaCancel.hidden = !on;
    el.qaCancel.onclick = () => sending?.controller.abort();
  }
  for (const b of el.qaSuggestions) b.disabled = on;
  // 전송 종료로 폼을 되살릴 때도 직전 429 잠금이 남아 있으면 비활성을 유지한다.
  if (!on) applyRetryLock(retryLockRemaining('qaRetryAt'), [el.qaSend, ...el.qaSuggestions]);
  if (on && focused && focused === sentFrom) el.qaCancel?.focus({ preventScroll: true });
  if (back) (back.disabled ? el.qaInput : back).focus({ preventScroll: true });
}

// 서버가 LLM에 주는 600초에 여유를 더한다 — 추론 모델은 몇 분씩 걸리고, 먼저 끊으면 서버도 그
// 호출을 버린다. 시간이 다 되면 서버의 사유가 도착한다. 그 전에는 [질문 취소]로 멈춘다.
const QA_TIMEOUT_MS = 615000;

export async function submitQaQuestion() {
  const id = state.currentJobId;
  if (!id || state.opening || state.qaBusy) return;
  const waiting = retryLockRemaining('qaRetryAt');
  if (waiting) { // 직전 429의 대기 시간이 남아 있다 — Enter 전송도 여기서 막힌다
    showToast(`요청이 많습니다 — ${waiting}초 후 다시 시도해 주세요.`, 'warn');
    return;
  }
  const question = (el.qaInput.value || '').trim();
  if (!question) return;
  if (question.length > 2000) {
    showToast('질문은 2,000자 이내로 입력하세요.', 'warn');
    return;
  }

  if (!state.qaCatalog) {
    // 카탈로그 없이는 공급자 가드도 요청 구성도 못 한다 — 재시도 유도
    showToast('LLM 공급자 정보를 아직 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.', 'warn');
    initQaTab();
    return;
  }
  const picked = pickQaModels(state.qaCatalog, state.qaProvider);
  if (!picked.available) {
    // Localight식 클라이언트 가드 — 서버 503 대신 설정 방법을 바로 안내
    const hint = qaProviderHint(state.qaProvider);
    showToast(hint, 'warn');
    appendQaMessage('assistant error', hint);
    return;
  }

  const page = clampQaPage(el.qaPage.value, state.qaTotalPages);
  el.qaPage.value = String(page);
  const body = buildQaBody({
    question,
    page,
    provider: state.qaProvider,
    model: state.qaModel,
    effort: state.qaEffort,
    summary: state.qaSummary,
    thinking: state.qaThinking,
  });

  const gen = state.qaGen;
  const controller = new AbortController();
  sending = { controller, question: el.qaInput.value };
  state.qaBusy = true;
  setQaBusyUI(true);
  appendQaMessage('user', question);
  const loading = appendQaMessage('assistant loading',
    `${qaProviderLabel(state.qaProvider)} — ${page}페이지를 읽고 답변을 생성하는 중…`);
  el.qaInput.value = '';

  let res, data, failure;
  try {
    res = await fetch(`/api/jobs/${id}/qa`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(body), signal: requestSignal(QA_TIMEOUT_MS, controller.signal),
    });
    data = safeParse(await res.text());
    if (res.ok && (typeof data?.answer !== 'string' || !data.answer.trim())) {
      failure = '답변을 읽지 못했습니다. 다시 시도해 주세요.';
    }
  } catch (error) {
    failure = controller.signal.aborted ? '질문을 취소했습니다.'
      : ['TimeoutError', 'AbortError'].includes(error.name) ? '답변 시간이 초과되었습니다. 다시 시도해 주세요.'
      : '네트워크 오류로 질문을 보내지 못했습니다. 다시 시도해 주세요.';
  }
  if (state.currentJobId !== id || state.qaGen !== gen || sending?.controller !== controller) return;
  if (failure || !res.ok) el.qaInput.value = sending.question;
  sending = null;
  state.qaBusy = false;
  setQaBusyUI(false);
  if (failure) { setQaMessageError(loading, failure); return; }
  if (!res.ok) {
    const detail = questionError(data?.detail);
    if (res.status === 429) {
      // 질문 레이트리밋/동시 실행 상한 — 남은 대기 시간을 알리고 전송을 잠근다
      const notice = rateLimitNotice(res.headers.get('Retry-After'), detail);
      setQaMessageError(loading, notice.message);
      showToast(notice.message, 'warn');
      if (document.activeElement === el.qaSend) el.qaInput.focus({ preventScroll: true }); // 곧 잠긴다
      lockRetry('qaRetryAt', 'qaRetryTimer', notice.seconds,
        [el.qaSend, ...el.qaSuggestions], () => setQaBusyUI(state.qaBusy));
      return;
    }
    let msg = detail;
    if (!msg) {
      if (res.status === 503) msg = 'LLM 공급자를 사용할 수 없습니다. 서버 설정을 확인해 주세요.';
      else if (res.status === 422) msg = '해당 페이지에서 질문에 사용할 텍스트를 찾지 못했습니다.';
      else if (res.status === 409) msg = '변환이 완료된 작업에서만 질문할 수 있습니다.';
      else msg = `질문 요청에 실패했습니다. (${res.status})`;
    }
    setQaMessageError(loading, msg);
    return;
  }

  drafts.delete(id);
  // 되살릴 때는 공급자 목록이 아직 없을 수 있다 — 이름을 함께 남긴다.
  const item = { ...data, question, page, provider: qaProviderLabel(data.provider || body.provider) };
  recordQaAnswer(id, item);
  renderQaAnswer(loading, item);
}

// 질문 탭 활성화 시 리더의 현재 페이지를 페이지 입력에 프리필 — 사용자가 이 잡에서
// 직접 값을 바꾼 적이 없을 때만 (qaPageTouched는 잡 전환 시 리셋).
export function prefillQaPageFromReader(page = state.readerPage, force = false) {
  if (state.qaPageTouched && !force) return;
  el.qaPage.value = String(clampQaPage(page, state.qaTotalPages));
}
