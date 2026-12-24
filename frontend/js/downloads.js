import {
  PDF_REPORT_MAX_WARNINGS, PDF_RETRY_MAX, pdfExportState, pdfProgressLabel, pdfReportDetails,
  pdfReportMessage, pdfReportUrl, pdfRetryDelay, readableTranslation, translatedHtmlExportState, withLangUrl,
} from './core.js';
import { el, state } from './state.js';
import { h, setDownload, showToast } from './ui.js';
import { ARTIFACT_TIMEOUT_MS, BODY_IDLE_TIMEOUT_MS, POLL_TIMEOUT_MS, apiGet, fetchIdle } from './api.js';

/* ── 한국어 HTML / 원문·한국어 대조 PDF 내보내기 (다운로드 행) ── */
// HTML은 번역 완료만, PDF는 번역 완료 ∧ 레이아웃 있음일 때 노출한다.
export function applyPdfExport() {
  const ko = readableTranslation(state);
  const hs = translatedHtmlExportState(state.displayedStatus, ko);
  el.dlDocKo.hidden = !hs.visible;
  if (hs.visible) {
    const u = state.resultUrls || {};
    setDownload(
      el.dlDocKo,
      u.documentHtml ? withLangUrl(u.documentHtml, 'ko') : null,
      `${state.currentBaseName || 'document'}.ko.html`,
    );
  } else setDownload(el.dlDocKo, null);

  const ps = pdfExportState(state.displayedStatus, ko, state.resultHasLayout);
  el.dlPdf.hidden = !ps.visible;
  el.viewerDlPdf.hidden = !ps.visible;
  if (ps.visible) {
    const u = state.resultUrls || {};
    setDownload(el.dlPdf, u.pdf || null, `${state.currentBaseName || 'document'}.ko.pdf`);
    setDownload(el.viewerDlPdf, u.pdf || null, `${state.currentBaseName || 'document'}.ko.pdf`);
  } else {
    setDownload(el.dlPdf, null);
    setDownload(el.viewerDlPdf, null);
    renderPdfReport(null); // 잡 전환·번역 초기화 — 다른 빌드의 리포트를 남기지 않는다
  }
  syncDownloads();
}

// PDF 생성 리포트 목록(결과 화면 아래 흐린 접이식). 원문 보존 사유·스캔 픽셀 지움 같은
// 정보 줄과 주의 문장을 보인다. details가 없거나 알릴 것이 없으면 숨긴다.
export function renderPdfReport(details) {
  const box = el.pdfReport;
  if (!box) return;
  el.pdfReportList.textContent = '';
  const lines = details ? details.lines : [];
  const warnings = details ? details.warnings : [];
  const more = details ? details.moreWarnings : 0;
  box.hidden = !lines.length && !warnings.length;
  if (box.hidden) {
    box.open = false;
    return;
  }
  const count = warnings.length + more;
  el.pdfReportSummary.textContent = count ? `PDF 생성 리포트 · 주의 ${count}건` : 'PDF 생성 리포트';
  for (const text of lines) el.pdfReportList.appendChild(h('li', { text }));
  for (const text of warnings) el.pdfReportList.appendChild(h('li', { class: 'is-warn', text }));
  if (more) {
    el.pdfReportList.appendChild(h('li', {
      text: `주의 ${more}건 더 — 리포트에는 앞 ${PDF_REPORT_MAX_WARNINGS}건만 남습니다`,
    }));
  }
}

// 다운로드 응답 헤더에는 숫자만 실린다 — 원문 보존 사유·스캔 픽셀 지움·주의 문장은 같은
// 빌드의 JSON 리포트로 채운다. 없는 서버(404)·실패면 헤더 요약 토스트 그대로 둔다.
// 그사이 잡이 바뀌었거나 PDF 내보내기가 숨겨졌으면(번역 초기화) 그리지 않는다.
async function loadPdfReport(pdfUrl, runId) {
  const gen = state.openGen;
  const reportUrl = pdfReportUrl(pdfUrl);
  const jobId = state.currentJobId;
  if (!reportUrl || !jobId || !reportUrl.startsWith(`/api/jobs/${jobId}/pdf/`)) return;
  let report;
  try {
    report = await apiGet(reportUrl, { timeoutMs: POLL_TIMEOUT_MS });
  } catch (_) {
    return;
  }
  if (state.currentJobId !== jobId || state.openGen !== gen || el.dlPdf.hidden
      || (runId && report.run_id && report.run_id !== runId)) return;
  const details = pdfReportDetails(report);
  showToast(details.message, details.tone); // 헤더 요약을 같은 빌드의 전체 요약으로 바꾼다
  renderPdfReport(details);
}

const transfers = new Map();

function currentUrl(anchor) {
  return anchor?.getAttribute?.('href') || '';
}

export function syncDownloads() {
  const pdf = el.dlPdf?.hidden ? null : transfers.get(currentUrl(el.dlPdf));
  for (const a of [el.dlPdf, el.viewerDlPdf]) {
    if (!a) continue;
    if (pdf) a.setAttribute('aria-busy', 'true');
    else a.removeAttribute('aria-busy');
    if (pdf && a === pdf.anchor) {
      if (a.dataset.idleLabel === undefined) a.dataset.idleLabel = a.textContent;
      a.textContent = pdf.label || 'PDF 준비 중…';
    } else if (a.dataset.idleLabel !== undefined) {
      a.textContent = a.dataset.idleLabel;
      delete a.dataset.idleLabel;
    }
  }
  for (const cancel of [el.pdfCancel, el.viewerPdfCancel]) {
    if (!cancel) continue;
    cancel.hidden = !pdf;
    cancel.onclick = () => pdf?.controller.abort();
  }
  for (const a of [el.dlDoc, el.dlDocKo, el.viewerDlHtml, el.dlMd, el.dlZip]) {
    const task = transfers.get(currentUrl(a));
    if (a?.dataset) {
      if (task) {
        if (a.dataset.idleLabel === undefined) a.dataset.idleLabel = a.textContent;
        a.textContent = '다운로드 취소';
      } else if (a.dataset.idleLabel !== undefined) {
        a.textContent = a.dataset.idleLabel;
        delete a.dataset.idleLabel;
      }
    }
  }
}

export function cancelJobDownloads(id) {
  for (const [url, transfer] of transfers) {
    if (url.startsWith(`/api/jobs/${id}/`)) transfer.controller.abort();
  }
}

function saveBlob(blob, filename) {
  const objectUrl = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = objectUrl;
  a.download = filename;
  a.hidden = true;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(objectUrl), 2000);
}

function delay(seconds, signal) {
  return new Promise((resolve, reject) => {
    if (signal.aborted) { reject(signal.reason); return; }
    const timer = setTimeout(resolve, seconds * 1000);
    signal.addEventListener('abort', () => { clearTimeout(timer); reject(signal.reason); }, { once: true });
  });
}

// 처음 만드는 PDF는 서버 상한(900초)까지 걸릴 수 있고, 그동안 요청은 헤더도 받지 못한다. 요청
// 하나의 제한을 넘겨도 빌드는 서버에서 계속되므로 오류로 끝내지 않고 이 시간까지 다시 묻는다.
const PDF_BUILD_WAIT_MS = 900000;

async function beginTransfer(url, task, accept, buildWaitMs = 0) {
  const startedAt = Date.now();
  const elapsed = () => Date.now() - startedAt;
  let slowBuild = false; // 요청 하나의 제한을 넘긴 빌드가 서버에서 돌고 있다
  for (let attempt = 0; ; attempt += 1) {
    let res;
    try {
      res = await fetchIdle(url, { headers: { Accept: accept } }, {
        timeoutMs: ARTIFACT_TIMEOUT_MS, idleMs: BODY_IDLE_TIMEOUT_MS, signal: task.controller.signal,
      });
    } catch (error) {
      if (error?.name !== 'TimeoutError' || task.controller.signal.aborted
          || elapsed() >= buildWaitMs) throw error;
      slowBuild = true;
      task.label = `PDF 만드는 중… ${Math.floor(elapsed() / 60000)}분째`;
      syncDownloads();
      continue;
    }
    const waiting = slowBuild && elapsed() < buildWaitMs;
    const wait = pdfRetryDelay(res.status, res.headers.get('Retry-After'), waiting ? 0 : attempt);
    if (!wait) {
      if (res.ok) return res;
      let detail = '';
      try { detail = (await res.json()).detail || ''; } catch (_) { /* plain HTTP error */ }
      throw new Error(detail || `다운로드 실패 (${res.status})`);
    }
    if (!waiting) task.label = `대기 중… ${wait}초 후 재시도 (${attempt + 1}/${PDF_RETRY_MAX})`;
    syncDownloads();
    await delay(wait, task.controller.signal);
    task.label = waiting ? `PDF 만드는 중… ${Math.floor(elapsed() / 60000)}분째` : '';
    syncDownloads();
  }
}

function showTransferError(error, task) {
  const canceled = task.controller.signal.aborted;
  const message = canceled ? '다운로드를 취소했습니다.'
    : ['TimeoutError', 'AbortError'].includes(error?.name) ? '다운로드 응답 시간이 초과되었습니다. 다시 시도하세요.'
    : error instanceof TypeError ? '연결이 끊겨 다운로드하지 못했습니다. 다시 시도하세요.' // fetch의 영어 네트워크 오류
    : error?.message || '다운로드에 실패했습니다. 다시 시도하세요.';
  showToast(message, canceled ? 'warn' : 'error');
}

export async function downloadArtifact(ev) {
  const anchor = ev.currentTarget;
  if (ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
  ev.preventDefault();
  const url = currentUrl(anchor);
  if (!url || state.opening || anchor.classList.contains('disabled')) return;
  if (transfers.has(url)) { transfers.get(url).controller.abort(); return; }
  const filename = anchor.getAttribute('download') || 'document';
  const task = { anchor, controller: new AbortController() };
  transfers.set(url, task);
  syncDownloads();
  try {
    const res = await beginTransfer(url, task, '*/*');
    const blob = await res.blob();
    if (!blob.size) throw new Error('파일이 비어 있습니다.');
    if (!task.controller.signal.aborted) saveBlob(blob, filename);
  } catch (error) {
    if (url === currentUrl(anchor)) showTransferError(error, task);
  } finally {
    transfers.delete(url);
    syncDownloads();
  }
}

export async function downloadPdfWithReport(ev) {
  ev.preventDefault();
  // 뷰어의 버튼도 같은 핸들러를 쓴다 — 눌린 쪽에 진행 표시를 달아야 한다.
  const anchor = (ev.currentTarget && ev.currentTarget.getAttribute) ? ev.currentTarget : el.dlPdf;
  if (state.opening || anchor.classList.contains('disabled')) return;
  const url = currentUrl(anchor) || currentUrl(el.dlPdf);
  if (!url || transfers.has(url)) return;
  const filename = anchor.getAttribute('download') || el.dlPdf.getAttribute('download') || 'document.ko.pdf';
  const task = { anchor, controller: new AbortController(), label: '' };
  transfers.set(url, task);
  syncDownloads();
  try {
    const res = await beginTransfer(url, task, 'application/pdf', PDF_BUILD_WAIT_MS);
    // Content-Length가 있으면 퍼센트를, 없으면 받은 MB를 보여 준다. 진행 표시가
    // 없으면 사용자는 "버튼이 고장났다"고 느낀다 — 빌드가 도는 동안에는 첫 바이트
    // 자체가 늦으므로, 바이트가 오기 전에도 '준비 중' 문구가 떠 있어야 한다.
    const total = Number(res.headers.get('Content-Length')) || 0;
    const blob = await res.blob((received) => {
      task.label = pdfProgressLabel(received, total);
      if (currentUrl(anchor) === url) syncDownloads();
    }, 'application/pdf');
    if (!blob.size || !String(blob.type || '').includes('pdf')) {
      throw new Error('서버가 올바른 PDF를 반환하지 않았습니다.');
    }
    if (task.controller.signal.aborted) return;
    saveBlob(blob, filename);
    if (currentUrl(anchor) !== url || state.opening) return;
    const report = {
      replaced: res.headers.get('X-UOCR-PDF-Replaced'),
      kept: res.headers.get('X-UOCR-PDF-Preserved'),
      relocated: res.headers.get('X-UOCR-PDF-Relocated'),
      tableCells: res.headers.get('X-UOCR-PDF-Table-Cells'),
      warnings: res.headers.get('X-UOCR-PDF-Warnings'),
      specialistKept: res.headers.get('X-UOCR-PDF-Specialist-Preserved'),
    };
    showToast(pdfReportMessage(report), Number(report.kept) || Number(report.warnings) ? 'warn' : '');
    loadPdfReport(url, res.headers.get('X-UOCR-Run-ID')); // 기다리지 않는다 — 버튼은 바로 풀리고 상세는 도착하는 대로
  } catch (error) {
    if (url === currentUrl(anchor)) showTransferError(error, task);
  } finally {
    transfers.delete(url);
    syncDownloads();
  }
}
