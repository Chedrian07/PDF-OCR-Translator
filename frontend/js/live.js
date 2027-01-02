import {
  BOX_COLORS, BOX_FALLBACK_COLOR, PREVIEW_RENDER_CONCURRENCY, STREAM_PANE_MAX_NODES,
  STREAM_PANE_TRIM_SLACK,
} from './constants.js';
import {
  PAGE_MARKER, createGroundState, groundDrain, groundPush, livePageImageUrl, normalizeLabel,
  parseRetryAfter, planPreviewRender, renderPagesInOrder, replayExtendsRaw, streamPaneTrimCount,
  syncedStreamPageNo, truncateRawToPage,
} from './core.js';
import { el, state } from './state.js';
import { h, sanitizeImageSources, typesetMath } from './ui.js';
import { postPreviewRender } from './api.js';

/* ============================ Live state ============================ */

export function resetLiveState() {
  state.liveGen += 1;
  if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = 0; }
  clearTimeout(state.previewTimer);
  state.previewTimer = 0;
  state.previewDirty = false;
  state.previewFails = 0;
  state.previewRetryAt = 0;
  state.previewStopped = false;
  state.previewPageCache = [];
  state.previewPageNodes = [];
  state.previewTailNodes = [];
  state.previewTailMd = '';
  state.previewTailSep = false;
  state.previewAutoScroll = true;
  state.streamPending = '';
  state.streamPageNo = 0;
  state.streamAutoScroll = true;
  state.streamConnected = false;
  state.rawText = '';
  state.ground = createGroundState();
  state.viewPage = 1;
  state.followLive = true;
  state.pageBoxes = new Map();
  cancelLiveImage();
  state.overlayBoxes = null;
  state.cancelRequestedFor = null;

  el.streamPane.textContent = '';
  state.streamTrimNote = null;
  el.livePreview.innerHTML = '';
  el.boxOverlay.textContent = '';
  el.pageImg.hidden = true;
  el.pageImg.removeAttribute('src');
  delete el.pageImg.dataset.url;
  delete el.pageImg.dataset.page;
  el.pageNote.hidden = false;
  el.pageNote.textContent = '페이지 이미지 대기 중…';
  el.pagerLabel.textContent = '– / –';
  el.pagerPrev.disabled = true;
  el.pagerNext.disabled = true;
  el.followChip.hidden = true;
}

/* ============================ Raw stream (middle pane) ============================ */


// 상한을 넘으면 앞쪽 노드를 잘라낸다. 사용자가 위로 올려 읽는 중(autoScroll off)
// 이면 없어진 높이만큼 scrollTop을 보정해 화면이 튀지 않게 한다.
export function trimStreamPane() {
  const pane = el.streamPane;
  const drop = streamPaneTrimCount(
    pane.childNodes.length, STREAM_PANE_MAX_NODES, STREAM_PANE_TRIM_SLACK);
  if (!drop) return;
  if (!state.streamTrimNote || !state.streamTrimNote.isConnected) {
    state.streamTrimNote = h('div', {
      class: 'stream-sys warn',
      text: '앞부분 원시 출력은 화면에서 정리했습니다 — 전체 원문은 완료 후 결과 탭에서 확인하세요.',
    });
    pane.insertBefore(state.streamTrimNote, pane.firstChild);
  }
  const before = pane.scrollHeight;
  for (let k = 0; k < drop; k += 1) {
    const node = state.streamTrimNote.nextSibling;
    if (!node) break;
    pane.removeChild(node);
  }
  if (!state.streamAutoScroll) {
    pane.scrollTop = Math.max(0, pane.scrollTop - (before - pane.scrollHeight));
  }
}

export function enqueueToken(text) {
  if (!text) return;
  state.streamPending += text;
  state.rawText += text;
  groundPush(state.ground, text);
  scheduleFlush();
}

// 서버가 EventSource 최초 연결/재연결 전에 누적한 전체 token 스트림을 원자적으로
// 보내는 replay 이벤트. 기존 부분 스트림을 append하면 중복되므로 RAW/grounding/
// preview 세 축을 같은 원문으로 함께 재구축한다. 진행 스냅샷보다 새 청크 선언이
// 앞선 경우(current_page > replay의 마지막 마커)는 다음 마커를 confirmation으로 둔다.
export function restoreTokenReplay(d) {
  if (!d || typeof d.text !== 'string' || !d.text) return;
  if (d.truncated) {
    appendSystemLine('누적 출력이 복구 상한을 넘어 전체 리플레이를 적용하지 못했습니다 — 완료 결과는 보존됩니다.', 'warn');
    return;
  }

  const oldFollow = state.followLive;
  const oldView = state.viewPage;
  // replay가 지금까지 받은 원문을 그대로 이어받은 정상 재연결이면 확정 페이지의
  // 렌더 캐시/DOM을 그대로 둔다 — 매 재연결마다 전 페이지를 다시 POST하지 않는다.
  const keepPreview = replayExtendsRaw(state.rawText, d.text);
  state.liveGen += 1; // 진행 중 preview 응답 무효화
  if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = 0; }
  clearTimeout(state.previewTimer);
  state.previewTimer = 0;
  state.previewDirty = false;
  state.previewFails = 0;
  state.previewStopped = false;
  if (!keepPreview) { state.previewPageCache = []; state.previewPageNodes = []; }
  // 꼬리는 어느 경우든 다시 렌더한다 — 소유 노드만 걷어내고 확정 노드는 남긴다.
  for (const n of state.previewTailNodes) n.remove();
  state.previewTailNodes = [];
  state.previewTailMd = '';
  state.previewTailSep = false;
  state.streamPending = d.text;
  state.streamPageNo = 0;
  state.rawText = d.text;
  state.ground = createGroundState();
  state.pageBoxes = new Map();

  el.streamPane.textContent = '';
  state.streamTrimNote = null;
  if (keepPreview) {
    // 중단 안내(lp-note)는 재개하는 렌더와 함께 걷어낸다 — 확정 본문만 남긴다.
    for (const note of el.livePreview.querySelectorAll('.lp-note')) note.remove();
  } else {
    el.livePreview.innerHTML = '';
  }

  groundPush(state.ground, d.text);
  flushStream(false);
  collectGround(false);

  const total = Number(d.total_pages) || 0;
  if (total > state.ground.totalPages) state.ground.totalPages = total;
  state.ground.ocrSeen = true;
  const current = Number(d.current_page) || 0;
  if (current > state.ground.page) {
    state.ground.page = total ? Math.min(current, total) : current;
    state.ground.expectAnnounce = true;
  }
  state.streamPageNo = syncedStreamPageNo(state.streamPageNo, state.ground);
  state.followLive = oldFollow;
  state.viewPage = oldFollow
    ? state.ground.page
    : Math.min(Math.max(1, oldView), Math.max(total, state.ground.page, 1));
  updateLeftPane();
  schedulePreviewRender();
  appendSystemLine('누적 OCR 출력을 복구해 실시간 뷰를 동기화했습니다.');
}

// 서버가 이미 흘려보낸 출력을 폐기하고 그 페이지부터 다시 처리한다고 알리는
// reset 이벤트(backend/app/pipeline/runner.py BrokerSink.rewind_to). 클라이언트의
// 원문은 append-only라 이 신호 없이는 폐기된 출력이 영원히 남는다:
//   · 같은 페이지 박스가 두 번 쌓이고, 마커 없는 재처리 출력이 한 페이지에 몰린다
//   · 출력 상한에서 잘린 <table>이 미리보기의 뒤 내용을 통째로 삼킨 채 굳는다
//   · RAW 패널에 같은 페이지가 두 번 흐른다
// 세 패널을 잘라낸 원문 하나로 함께 되돌린다 — replay와 같은 재구축 경로다.
export function applyStreamReset(d) {
  const from = Math.floor(Number(d && d.from_page) || 0);
  if (from < 1) return;
  flushStream(false);            // 대기 중 토큰까지 원문에 반영한 뒤 자른다
  const truncated = truncateRawToPage(state.rawText, from);
  if (truncated.length === state.rawText.length) {
    // 그 페이지의 마커를 받은 적이 없다(늦게 접속·앞부분 유실) — 자를 지점을
    // 모르면 그대로 두고 사용자에게만 알린다.
    appendSystemLine(`${from}페이지부터 재처리합니다 — 이후 출력이 중복될 수 있습니다.`, 'warn');
    return;
  }

  state.liveGen += 1;            // 진행 중 preview 응답 무효화
  if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = 0; }
  clearTimeout(state.previewTimer);
  state.previewTimer = 0;
  state.previewDirty = false;
  state.previewFails = 0;
  state.previewStopped = false;
  state.streamPending = '';
  state.rawText = truncated;
  state.streamAutoScroll = true;

  // ① RAW 패널: 페이지 from의 디바이더부터 뒤를 전부 걷어낸다. 디바이더가 없으면
  //    (앞부분 정리로 잘려 나갔거나 아직 그려지지 않음) 자를 지점을 모르므로
  //    남은 원문으로 통째로 다시 그린다 — 폐기분이 화면에 남는 것보다 낫다.
  const divider = el.streamPane.querySelector(`.stream-page-break[data-page="${from}"]`);
  if (divider) {
    while (divider.nextSibling) divider.nextSibling.remove();
    divider.remove();
    state.streamPageNo = from - 1;
  } else {
    el.streamPane.textContent = '';
    state.streamTrimNote = null;
    state.streamPageNo = 0;
    state.streamPending = truncated;
    flushStream(false);
  }

  // ② 미리보기: 확정 페이지 캐시/노드를 잘라낸 원문에 맞춘다.
  //    잘라낸 원문에는 마커가 from-1개 남으므로 splitPreviewPages의 확정 페이지도
  //    from-1개다(인덱스 0 = 첫 마커 앞의 빈 서두, 1..from-2 = 페이지 1..from-2).
  //    페이지 from-1은 다시 "미확정 꼬리"가 되므로 캐시에서 빼야 중복 렌더되지 않는다.
  const keep = Math.max(0, from - 1);
  for (let i = keep; i < state.previewPageNodes.length; i += 1) {
    for (const n of state.previewPageNodes[i]) n.remove();
  }
  state.previewPageCache.length = Math.min(state.previewPageCache.length, keep);
  state.previewPageNodes.length = Math.min(state.previewPageNodes.length, keep);
  for (const n of state.previewTailNodes) n.remove();
  state.previewTailNodes = [];
  state.previewTailMd = '';
  state.previewTailSep = false;
  for (const note of el.livePreview.querySelectorAll('.lp-note')) note.remove();

  // ③ 레이아웃 박스: 잘라낸 원문으로 페이지 상태머신과 박스를 다시 만든다
  const total = state.ground.totalPages;
  state.ground = createGroundState();
  state.ground.totalPages = total;
  state.ground.ocrSeen = true;
  state.pageBoxes = new Map();
  groundPush(state.ground, truncated);
  collectGround(false);
  renderOverlay();
  if (state.followLive) state.viewPage = state.ground.page;
  updateLeftPane();

  schedulePreviewRender();
  const why = (d && typeof d.reason === 'string' && d.reason) ? ` (${d.reason})` : '';
  appendSystemLine(`${from}페이지부터 다시 처리합니다 — 앞선 출력은 폐기했습니다${why}.`, 'warn');
}

export function scheduleFlush() {
  if (state.rafId) return;
  state.rafId = requestAnimationFrame(() => {
    state.rafId = 0;
    flushStream(false);
    drainGroundToUI(false);
    // pane이 방금 pending 마커를 전부 소화한 시점 — 재연결 갭 등으로 마커가
    // 유실됐다면 ground 페이지 기준으로 다음 디바이더 번호를 재동기화한다.
    state.streamPageNo = syncedStreamPageNo(state.streamPageNo, state.ground);
    schedulePreviewRender();
  });
}

// Append pending stream text, converting <PAGE> markers into page-break
// dividers. Divider k reads "페이지 k" — marker k announces page k (each
// page's stream segment BEGINS with its marker). A partial marker at the
// tail is held back (unless final) so it is never split.
export function flushStream(final) {
  const buf = state.streamPending;
  state.streamPending = '';
  if (!buf) return;

  const frag = document.createDocumentFragment();
  let i = 0;
  while (true) {
    const idx = buf.indexOf(PAGE_MARKER, i);
    if (idx === -1) break;
    if (idx > i) frag.appendChild(document.createTextNode(buf.slice(i, idx)));
    state.streamPageNo += 1;
    frag.appendChild(makePageDivider(state.streamPageNo));
    i = idx + PAGE_MARKER.length;
  }

  let rest = buf.slice(i);
  if (!final && rest) {
    // hold back the longest suffix that could be the start of "<PAGE>"
    const maxCheck = Math.min(rest.length, PAGE_MARKER.length - 1);
    for (let k = maxCheck; k > 0; k -= 1) {
      if (PAGE_MARKER.startsWith(rest.slice(rest.length - k))) {
        state.streamPending = rest.slice(rest.length - k) + state.streamPending;
        rest = rest.slice(0, rest.length - k);
        break;
      }
    }
  }
  if (rest) frag.appendChild(document.createTextNode(rest));

  if (frag.childNodes.length) {
    el.streamPane.appendChild(frag);
    trimStreamPane();
    if (state.streamAutoScroll) el.streamPane.scrollTop = el.streamPane.scrollHeight;
  }
}

export function makePageDivider(n) {
  const div = h('div', { class: 'stream-page-break' }, h('span', { class: 'spb-label', text: `페이지 ${n}` }));
  div.dataset.page = String(n); // applyStreamReset가 이 지점부터 잘라낸다
  return div;
}

export function appendSystemLine(text, kind) {
  const line = h('div', { class: 'stream-sys' + (kind ? ' ' + kind : ''), text });
  el.streamPane.appendChild(line);
  if (state.streamAutoScroll) el.streamPane.scrollTop = el.streamPane.scrollHeight;
}

export function onStreamScroll() {
  const pane = el.streamPane;
  state.streamAutoScroll = (pane.scrollHeight - pane.scrollTop - pane.clientHeight) < 24;
}

/* ============================ Grounding → left pane ============================ */

// Replays and rewinds can span many pages. Collect first, then paint only
// the final selection once its image is ready.
function collectGround(final) {
  const events = groundDrain(state.ground, final);
  let moved = false;
  for (const event of events) {
    if (event.type === 'page') { moved = true; continue; }
    let boxes = state.pageBoxes.get(event.page);
    if (!boxes) { boxes = []; state.pageBoxes.set(event.page, boxes); }
    for (const box of event.boxes) boxes.push({ ...box, label: event.label });
  }
  return { moved, changed: events.length > 0 };
}

export function drainGroundToUI(final) {
  const { moved, changed } = collectGround(final);
  if (moved) {
    if (state.followLive) state.viewPage = state.ground.page;
    updateLeftPane();
  } else if (changed) {
    renderOverlay(true);
  }
}

export function labelColor(label) {
  return BOX_COLORS[normalizeLabel(label)] || BOX_FALLBACK_COLOR;
}

export function makeBoxEl(b, animate) {
  const div = h('div', { class: 'gbox' + (animate ? ' gbox-in' : '') });
  div.style.left = `${(b.x1 / 999) * 100}%`;
  div.style.top = `${(b.y1 / 999) * 100}%`;
  div.style.width = `${((b.x2 - b.x1) / 999) * 100}%`;
  div.style.height = `${((b.y2 - b.y1) / 999) * 100}%`;
  div.style.setProperty('--gbox-c', labelColor(b.label));
  div.appendChild(h('span', { class: 'gbox-label', text: b.label }));
  return div;
}

export function pageImageUrl(id, n) {
  // 라이브 패널은 렌더 단계 산출물을 직접 본다 (진행 중 페이지도 즉시 제공).
  // readerImageUrl(/page/{n})은 병합 완료 페이지 전용이라 여기서 쓰면 영구 404.
  return livePageImageUrl(id, n);
}

// The displayed image owns its overlay. Keep just one detached image for
// the requested page or, when following live, the next page.
export function cancelLiveImage() {
  const pending = state.livePageRequest;
  if (!pending) return;
  state.livePageRequest = null;
  clearTimeout(pending.timer);
  pending.image.onload = pending.image.onerror = null;
  pending.image.removeAttribute('src');
}

const IMAGE_RETRY_MS = [300, 1000];

function requestPage(page, ahead = false, attempt = 0) {
  cancelLiveImage();
  const id = state.currentJobId;
  const url = pageImageUrl(id, page);
  const image = document.createElement('img');
  const pending = { page, url, image, ahead, attempt, ready: false, failedAt: null, timer: 0 };
  state.livePageRequest = pending;
  const current = () => state.livePageRequest === pending && state.currentJobId === id;
  image.decoding = 'async';
  image.fetchPriority = ahead ? 'low' : 'high';
  image.onerror = () => {
    if (!current()) return;
    pending.failedAt = Date.now();
    // A speculative failure must not hide the current page or start retries.
    if (state.viewPage !== page) return;
    if (attempt < IMAGE_RETRY_MS.length) {
      pending.timer = setTimeout(() => {
        if (current() && state.viewPage === page) requestPage(page, false, attempt + 1);
      }, IMAGE_RETRY_MS[attempt]);
    } else {
      el.pageNote.hidden = false;
      el.pageNote.textContent = `${page}페이지 이미지를 불러오지 못했습니다.`;
    }
  };
  image.onload = async () => {
    if (!current()) return;
    try {
      if (image.decode) await image.decode();
    } catch {
      if (current()) image.onerror();
      return;
    }
    if (!current()) return;
    image.onload = image.onerror = null;
    pending.ready = true;
    if (state.viewPage === page) updateLeftPane();
  };
  image.src = attempt ? `${url}?r=${Date.now()}` : url;
}

function showPage(pending) {
  const { image, page, url } = pending;
  state.livePageRequest = null;
  image.id = el.pageImg.id;
  image.alt = el.pageImg.alt;
  image.dataset.url = url;
  image.dataset.page = String(page);
  // Move the decoded element itself. Assigning src on the visible image can
  // keep the previous pixels on screen while the new boxes are already drawn.
  el.pageImg.replaceWith(image);
  el.pageImg = image;
  el.pageNote.hidden = true;
}

export function updateLeftPane() {
  const id = state.currentJobId;
  if (!id || el.liveDetails.hidden || el.liveDetails.open === false || document.hidden) {
    cancelLiveImage();
    return;
  }
  const g = state.ground;
  const total = Math.max(g.totalPages || 0, g.page, 1);
  if (state.viewPage > total) state.viewPage = total;
  const page = state.viewPage;
  el.pagerPrev.disabled = page <= 1;
  el.pagerNext.disabled = page >= total;
  el.followChip.hidden = state.followLive;

  // The render phase announces the page count before writing the PNGs.
  if (!g.ocrSeen) {
    el.pagerLabel.textContent = `${page} / ${total}`;
    el.pageNote.hidden = false;
    el.pageNote.textContent = '페이지 이미지 준비 중…';
    return;
  }

  const pending = state.livePageRequest;
  if (el.pageImg.dataset.url !== pageImageUrl(id, page)) {
    if (pending?.page === page && pending.ready) {
      showPage(pending);
    } else {
      const from = el.pageImg.dataset.page;
      el.pagerLabel.textContent = from ? `${from} → ${page} / ${total}` : `${page} / ${total}`;
      if (pending?.page !== page || (pending.ahead && pending.failedAt !== null)) {
        el.pageNote.hidden = !!from;
        el.pageNote.textContent = `${page}페이지 이미지 준비 중…`;
        requestPage(page, false, pending?.page === page ? 1 : 0);
      } else if (pending.ahead) {
        pending.ahead = false;
        pending.image.fetchPriority = 'high';
      }
      return;
    }
  }
  el.pagerLabel.textContent = `${page} / ${total}`;
  el.pageNote.hidden = true;
  renderOverlay();
  const ahead = state.followLive && state.displayedStatus === 'running' && page < total
    && !globalThis.navigator?.connection?.saveData;
  if (!ahead) cancelLiveImage();
  else if (state.livePageRequest?.page !== page + 1) requestPage(page + 1, true);
}

export function renderOverlay(animate = false) {
  if (el.pageImg.hidden) return;
  const page = Number(el.pageImg.dataset.page);
  const boxes = state.pageBoxes.get(page) || null;
  if (state.overlayBoxes !== boxes) {
    el.boxOverlay.textContent = '';
    state.overlayBoxes = boxes;
  }
  const painted = el.boxOverlay.childNodes.length;
  if (!boxes || boxes.length <= painted) return;
  const frag = document.createDocumentFragment();
  for (let i = painted; i < boxes.length; i++) frag.appendChild(makeBoxEl(boxes[i], animate));
  el.boxOverlay.appendChild(frag);
}

export function pageNav(dir) {
  const g = state.ground;
  const total = Math.max(g.totalPages || 0, g.page, 1);
  const next = Math.min(total, Math.max(1, state.viewPage + dir));
  if (next === state.viewPage) return;
  state.viewPage = next;
  state.followLive = next === g.page; // paging away disables follow; reaching the live page re-enables
  updateLeftPane();
}

// If both automatic retries failed, allow a later progress event to recover.
export function retryPageImageIfNeeded() {
  const pending = state.livePageRequest;
  if (!pending || pending.page !== state.viewPage || pending.failedAt === null || pending.timer) return;
  if (Date.now() - pending.failedAt >= 5000) requestPage(pending.page, false, pending.attempt + 1);
}

/* ============================ Live rendered preview (right pane) ============================ */

// 다음 렌더까지의 지연 — 서버가 429로 "잠시 뒤"라고 한 시각(previewRetryAt)보다 앞당기지 않는다.
function previewDelay(base) {
  return Math.max(base, (state.previewRetryAt || 0) - Date.now());
}

export function schedulePreviewRender() {
  if (state.previewStopped) return;
  state.previewDirty = true;
  if (state.previewTimer || state.previewInFlight) return;
  state.previewTimer = setTimeout(runPreviewRender, previewDelay(600));
}

export function maybeReschedulePreview() {
  if (state.previewDirty && state.currentJobId && !state.previewStopped &&
      !state.previewTimer && !state.previewInFlight) {
    state.previewTimer = setTimeout(runPreviewRender,
      previewDelay(state.previewFails >= 4 ? 3000 : 600));
  }
}


// Trusted server-rendered fragment(/html과 동일 렌더러)를 pane 끝에 붙이고
// 붙인 노드 목록을 돌려준다. withSep이면 페이지 경계 hr을 그룹 선두에 포함.
// 타이포셋은 새로 붙인 노드로만 제한 — 기존 확정 노드는 재타이포셋하지 않는다.
export function appendPreviewFragment(html, withSep) {
  const nodes = [];
  if (withSep) nodes.push(h('hr'));
  const tpl = document.createElement('template');
  tpl.innerHTML = html;
  // <template> 안은 inert라 아직 아무것도 요청하지 않았다 — 붙이기 전에 외부 이미지를
  // 막는다. 업로드 직후 라이브 미리보기가 숨은 추적 이미지를 여는 경로다(frontend-3).
  sanitizeImageSources(tpl.content);
  nodes.push(...tpl.content.childNodes);
  for (const n of nodes) {
    el.livePreview.appendChild(n);
    if (n.nodeType === 1) typesetMath(n);
  }
  return nodes;
}

// 413(서버 본문 상한 96KiB) 또는 연속 실패 시 라이브 프리뷰를 중단하고 원인에 맞는
// 한 줄 안내를 남긴다(일시 장애 중단에 '문서가 커서'라고 표시하지 않도록).
// 429(레이트리밋·동시 렌더 상한)는 실패가 아니다 — Retry-After만큼 쉬고 이어 간다.
// 잡 완료 후 결과 탭(/html) 렌더는 이와 무관하게 기존 경로로 동작한다.
export function stopLivePreview(message) {
  state.previewStopped = true;
  state.previewDirty = false;
  clearTimeout(state.previewTimer);
  state.previewTimer = 0;
  el.livePreview.appendChild(h('div', {
    class: 'lp-note',
    text: message || '라이브 미리보기를 중단했습니다 — 완료 후 결과 탭에서 확인하세요',
  }));
}

// Throttled, latest-wins (queue of 1): at most one cycle in flight; tokens
// arriving mid-flight mark it dirty and exactly one follow-up is scheduled.
// 증분 렌더: 확정 페이지는 최초 1회만 POST해 HTML을 캐시하고, 이후에는
// 미확정 꼬리만 재전송한다 — 누적 전체 재전송(O(n²)·96KiB 413 루프)을 피한다.
// 백로그(중간에 연 잡의 확정 페이지들)는 몇 장씩 겹쳐 보내고 받은 순서대로 바로
// 반영한다 — 실패하면 그 앞까지는 남기고 다음 사이클이 실패한 페이지부터 잇는다.
export async function runPreviewRender() {
  state.previewTimer = 0;
  if (state.previewInFlight || !state.previewDirty || state.previewStopped) return;
  const id = state.currentJobId;
  if (!id) { state.previewDirty = false; return; }
  // 429 대기 중에 다른 경로(replay·reset 재예약)가 앞당긴 실행 — 남은 시간만큼 미룬다.
  const wait = previewDelay(0);
  if (wait > 0) {
    state.previewTimer = setTimeout(runPreviewRender, wait);
    return;
  }
  const gen = state.liveGen;
  state.previewDirty = false;

  const plan = planPreviewRender(
    state.rawText, state.previewPageCache, state.previewTailMd, state.previewTailSep);
  if (!plan.newPages.length && !plan.tailChanged) { maybeReschedulePreview(); return; }

  state.previewInFlight = true;
  const isCurrent = () => state.currentJobId === id && state.liveGen === gen;
  // 새 확정 페이지가 하나라도 붙으면 지금 꼬리(옛 미확정 본문)는 그 페이지와 겹친다 —
  // 첫 반영 때 걷어낸다. 꼬리 내용이 그대로였다면 성공 뒤 같은 노드를 다시 붙인다.
  const oldTail = state.previewTailNodes;
  const oldTailMd = state.previewTailMd;
  const oldTailSep = state.previewTailSep;
  let tailDropped = false;
  const dropTail = () => {
    if (tailDropped) return;
    tailDropped = true;
    for (const n of oldTail) n.remove();
    state.previewTailNodes = [];
    state.previewTailMd = '';
    state.previewTailSep = false;
  };
  // 429의 Retry-After(초) — 같은 사이클에 여러 장이 막히면 가장 긴 대기를 따른다.
  let throttleS = 0;
  const post = async (md) => {
    const r = await postPreviewRender(id, md);
    if (r && r.status === 429) throttleS = Math.max(throttleS, parseRetryAfter(r.retryAfter));
    return r;
  };
  const outcome = await renderPagesInOrder(
    plan.newPages,
    (p) => post(p.md),
    (p, html) => {
      dropTail();
      state.previewPageCache.push(html); // p.idx === 캐시 길이 (순서 보장)
      // 노드 목록도 같은 인덱스로 남긴다 — reset(재처리)이 그 페이지들만 걷어낸다
      state.previewPageNodes.push(html ? appendPreviewFragment(html, p.sep) : []);
    },
    { concurrency: PREVIEW_RENDER_CONCURRENCY, isCurrent },
  );
  if (outcome.stale) { // 잡 전환·replay/reset 가드
    state.previewInFlight = false;
    maybeReschedulePreview();
    return;
  }
  let failStatus = outcome.failStatus; // -1 = 실패 없음
  let tailHtml = '';
  if (failStatus < 0 && plan.tailChanged && plan.tailMd) {
    const r = await post(plan.tailMd);
    if (!isCurrent()) { // 잡 전환 가드
      state.previewInFlight = false;
      maybeReschedulePreview();
      return;
    }
    if (r.html == null) failStatus = r.status;
    else tailHtml = r.html;
  }
  state.previewInFlight = false;

  // 서버 남용 방어(크기 가중 레이트리밋·동시 렌더 4개 상한)가 한 장이라도 막았으면 다음
  // 요청은 Retry-After 뒤에만 보낸다(앞 페이지가 다른 이유로 실패한 사이클이어도).
  if (throttleS > 0) state.previewRetryAt = Date.now() + throttleS * 1000;
  if (failStatus === 429) {
    // 장애가 아니라 "천천히"다 — 연속 실패(5회 중단)에 세지 않고, 받은 페이지는 둔 채
    // 대기가 끝나면 막힌 페이지부터 잇는다.
    state.previewDirty = true;
    maybeReschedulePreview();
    return;
  }
  if (failStatus >= 0) {
    state.previewFails += 1;
    state.previewDirty = true; // 전송하지 못한 조각은 다음 사이클에 재시도(받은 페이지는 유지)
    if (failStatus === 413) {
      stopLivePreview('문서가 커서 라이브 미리보기를 중단했습니다 — 완료 후 결과 탭에서 확인하세요');
    } else if (state.previewFails >= 5) {
      stopLivePreview('라이브 미리보기 렌더가 계속 실패해 중단했습니다 — 완료 후 결과 탭에서 확인하세요');
    } else {
      maybeReschedulePreview();
    }
    return;
  }
  state.previewFails = 0;

  if (plan.tailChanged) {
    dropTail();
    state.previewTailMd = plan.tailMd;
    state.previewTailSep = plan.tailSep;
    if (tailHtml) state.previewTailNodes = appendPreviewFragment(tailHtml, plan.tailSep);
  } else if (tailDropped) {
    // 꼬리 내용은 그대로인데 앞에 확정 페이지가 생긴 경우 — 같은 노드를 끝에 재부착
    for (const n of oldTail) el.livePreview.appendChild(n);
    state.previewTailNodes = oldTail;
    state.previewTailMd = oldTailMd;
    state.previewTailSep = oldTailSep;
  }
  if (state.previewAutoScroll) el.livePreview.scrollTop = el.livePreview.scrollHeight;
  maybeReschedulePreview();
}

export function onPreviewScroll() {
  const pane = el.livePreview;
  state.previewAutoScroll = (pane.scrollHeight - pane.scrollTop - pane.clientHeight) < 24;
}
