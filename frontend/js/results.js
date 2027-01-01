import {
  clampReaderPage, docLayoutIsFigureOnly, failedPages, failedPagesText, hasConvertedPage,
  jobRetryLabel, langFetchVerdict, rereadProgress,
} from './core.js';
import { captureView, currentView } from './document.js';
import { el, state } from './state.js';
import { h, setDownload } from './ui.js';
import { POLL_TIMEOUT_MS, fetchTextWithBusyRetry } from './api.js';
import {
  applyDownloadLangs, applyTranslateAvailability, forgetReaderText, initTranslateForJob,
  reloadLanguageView, resetTranslateUI,
} from './translate.js';
import { initQaForJob, showQaPlaceholder } from './qa.js';
import { applyPdfExport, restoreReaderPosition } from './reader.js';
import { applyViewerIntent } from './viewer.js';
import { activateTab } from './tabs.js';
import { loadDocument, onError } from './library.js';

/* ============================ Result rendering ============================ */

export function baseName(filename) {
  return String(filename || 'document').replace(/\.pdf$/i, '') || 'document';
}

export function applyWorkflowResult(job) {
  const compact = job.workflow === 'markdown_zip';
  state.currentWorkflow = compact ? 'markdown_zip' : 'reader';
  if (el.markdownZipHelp) el.markdownZipHelp.hidden = !compact;
  el.tabs.forEach((tab) => { tab.hidden = compact && !['preview', 'markdown'].includes(tab.dataset.tab); });
  el.dlDoc.hidden = compact;
  el.dlMd.textContent = compact ? '원문 Markdown' : 'Markdown';
  el.dlZip.textContent = compact ? 'Markdown + 이미지 ZIP' : '전체 ZIP';
  el.dlZip.classList.toggle('btn-primary', compact);
  el.dlZip.classList.toggle('btn-secondary', !compact);
  return compact;
}

// 작업 정보에서 바로 나오는 것 — 번역 UI 초기화, 내려받기 주소, 이미지 목록.
function applyResult(job) {
  const r = job.result || {};
  const base = baseName(job.filename);
  if (job.document_id) loadDocument(job).catch(onError);

  // 결과를 새로 렌더할 때마다 번역 UI를 원문 상태로 리셋한다
  // (이전 잡의 ko 선택/EventSource 구독 정리 + 언어 속성 제거).
  resetTranslateUI();
  const compact = applyWorkflowResult(job);

  state.currentBaseName = base;
  // 리더 총 페이지 힌트 — 결과의 원본 페이지 목록 우선, 없으면 진행 스냅샷 (0 = 미상)
  state.readerTotalHint = (Array.isArray(r.pages) && r.pages.length) ||
    Number((job.progress || {}).total_pages) || 0;
  const figOnlyLayout = docLayoutIsFigureOnly(
    state.layoutCapability, state.currentJobEngine, state.healthEngine,
  );
  const noLayoutData = r.has_layout === false;
  // 원문·한국어 대조 PDF 내보내기 가드 — figure_only 엔진은 서버도 409(no-layout)라 함께 숨긴다.
  // has_layout 미제공(구버전 응답)은 undefined 유지 = fail-open.
  state.resultHasLayout = (noLayoutData || (r.has_layout == null && figOnlyLayout)) ? false : r.has_layout;
  state.resultUrls = {
    markdown: r.markdown_url,
    archive: compact ? (r.original_archive_url || `/api/jobs/${job.job_id}/archive?scope=original`) : r.archive_url,
    documentHtml: `/api/jobs/${job.job_id}/document.html`,
    pdf: `/api/jobs/${job.job_id}/pdf?lang=ko&view=dual`,
    viewerManifest: r.viewer_manifest_url || `/api/jobs/${job.job_id}/viewer-manifest`,
  };
  applyDownloadLangs(); // currentLang='orig' → 원문 URL로 세팅
  applyPdfExport();     // 번역 상태가 확인되기 전까지는 숨김 (initTranslateForJob이 갱신)

  renderThumbGrid(el.layoutsGrid, r.layouts, '레이아웃 이미지가 없습니다.');
  renderThumbGrid(el.pagesGrid, r.pages, '원본 페이지 이미지가 없습니다.');
  return compact;
}

// 열어 둔 결과의 일부 쪽을 새로 읽었다 — 보던 탭·쪽·전체 화면과 질문은 그대로 두고 본문을 다시
// 받는다. 서버는 원문이 바뀐 번역을 거두므로 번역 상태도 새로 묻는다.
export function refreshResult(job) {
  const compact = applyResult(job);
  forgetReaderText('orig');
  forgetReaderText('ko');
  reloadLanguageView();
  if (!compact) initTranslateForJob();
}

export function renderResult(job) {
  const compact = applyResult(job);

  // reset lazy caches for the newly opened result
  state.previewLoaded = false;
  state.markdownLoaded = false;
  state.docLayoutLoaded = false;
  el.previewBody.innerHTML = '';
  el.doclayoutBody.innerHTML = '';
  el.mdCode.textContent = '';

  if (compact) {
    el.viewerOpen.hidden = true;
    activateTab('preview');
    return;
  }

  // 이어 읽기 — 이 잡에서 마지막으로 보던 페이지에서 시작한다 (주소창 ?page= 가 있으면
  // applyViewerIntent가 그 값으로 덮어쓴다). 논문은 한 번에 다 읽지 않는다.
  const resumePage = restoreReaderPosition();
  if (resumePage > 1) state.readerPage = clampReaderPage(resumePage, state.readerTotalHint || 0);

  // 완료된 잡은 읽기(리더) 뷰가 기본 — 취소·부분 결과는 기존 동작 유지.
  activateTab(job.status === 'done' ? 'reader' : 'preview');
  el.viewerOpen.hidden = job.status !== 'done';

  // 번역 컨트롤·질문 폼은 완료(done) 잡에만 붙는다 (취소본은 플레이스홀더 유지).
  if (job.status === 'done') {
    initTranslateForJob();
    initQaForJob(job);
    applyViewerIntent();
  } else {
    showQaPlaceholder();
  }
}

// 실패로 끝난 작업에 남은 페이지가 있으면 취소한 작업처럼 부분 결과를 보인다. 작업 정보에는
// 남은 페이지가 있는지가 없어 본문을 받아 보고 정한다 — 실패 화면에 들어올 때 한 번만 부른다.
export function showKeptResult(job) {
  state.keptResult = { status: 'loading', tries: 0 };
  return loadKeptResult(job);
}

const KEPT_RESULT_TRIES = 3;

// 목록 폴링마다 불린다 — 본문을 받지 못했을 때만 다시 묻는다.
export function retryKeptResult(job) {
  const kept = state.keptResult;
  if (kept && kept.status === 'failed' && kept.tries < KEPT_RESULT_TRIES) loadKeptResult(job);
}

async function loadKeptResult(job) {
  const kept = state.keptResult;
  const view = captureView();
  kept.status = 'loading';
  kept.tries += 1;
  const isCurrent = () => currentView(view) && state.keptResult === kept
    && state.displayedStatus === 'error';
  const { status, text } = await fetchTextWithBusyRetry(`/api/jobs/${job.job_id}/markdown`, {
    accept: 'text/markdown', timeoutMs: POLL_TIMEOUT_MS, isCurrent, signal: view.signal,
  });
  if (!isCurrent()) return;
  if (text == null) {
    kept.status = langFetchVerdict(status) === 'missing' ? 'none' : 'failed';
    return;
  }
  if (!hasConvertedPage(text)) {
    kept.status = 'none';
    return;
  }
  kept.status = 'shown';
  renderPartialResult({ ...job, status: 'error' }, text);
  el.resultSection.hidden = false;
  renderErrorHint(false, !el.jobRetry.hidden);
}

// 취소·실패한 작업: result 객체는 없지만 부분 결과 엔드포인트는 그대로 쓸 수 있다.
// markdown을 주면(이미 받은 본문) Markdown 탭이 다시 받지 않는다.
export function renderPartialResult(job, markdown = null) {
  const id = job.job_id;
  const base = baseName(job.filename);
  applyWorkflowResult(job);
  resetTranslateUI(); // 취소본은 번역 대상이 아니다 (컨트롤 숨김 + PDF 내보내기 숨김)
  el.viewerOpen.hidden = true;
  showQaPlaceholder(); // 질문도 완료(done) 잡 전용 — 플레이스홀더 안내
  // 리더 탭을 열어 보는 경우를 위한 총 페이지 힌트 (부분 결과에는 pages 목록이 없다)
  state.readerTotalHint = Number((job.progress || {}).total_pages) || 0;
  setDownload(el.dlMd, `/api/jobs/${id}/markdown`, `${base}.partial.md`);
  setDownload(el.dlZip, null); // archive returns 409 for unfinished jobs
  setDownload(el.dlDoc, `/api/jobs/${id}/document.html`, `${base}.partial.html`); // 부분 문서도 유효

  const which = job.status === 'error' ? '실패한' : '취소된';
  renderThumbGrid(el.layoutsGrid, [], `${which} 작업에는 레이아웃 이미지가 제공되지 않습니다.`);
  renderThumbGrid(el.pagesGrid, [], `${which} 작업에는 원본 페이지 목록이 제공되지 않습니다.`);

  state.previewLoaded = false;
  state.markdownLoaded = markdown != null;
  state.docLayoutLoaded = false;
  el.previewBody.innerHTML = '';
  el.doclayoutBody.innerHTML = '';
  el.mdCode.textContent = markdown ?? '';

  activateTab('markdown');
}

export function renderThumbGrid(grid, arr, emptyMsg) {
  grid.textContent = '';
  if (!Array.isArray(arr) || !arr.length) {
    grid.appendChild(h('p', { class: 'grid-empty muted', text: emptyMsg }));
    return;
  }
  arr.forEach((url, i) => {
    const img = h('img', { class: 'thumb-img', loading: 'lazy', decoding: 'async', alt: `${i + 1}번 이미지`, src: url });
    img.addEventListener('error', () => { img.replaceWith(h('span', { class: 'grid-empty muted', text: '로드 실패' })); });
    const a = h('a', { class: 'thumb', href: url, target: '_blank', rel: 'noopener', title: `${i + 1} — 새 탭에서 원본 열기` },
      img, h('span', { class: 'thumb-no', text: String(i + 1) }));
    grid.appendChild(a);
  });
}

/* ============================ Error rendering ============================ */

// 목록 줄에는 쪽 번호가 없을 수 있다 — 그때는 같은 작업의 상세가 알려 준 번호를 이어 쓴다.
let knownFailedPages = { id: null, pages: [] };

// 다시 시도 버튼 — 실패·취소는 오류 상자에, 읽지 못한 쪽이 남은 완료 작업은 결과 위에.
export function renderRetry(job) {
  if (job && job.status === 'done' && !Array.isArray(job.failed_pages)
      && knownFailedPages.id === job.job_id) {
    job = { ...job, failed_pages: knownFailedPages.pages };
  }
  knownFailedPages = { id: job ? job.job_id : null, pages: failedPages(job) };
  const label = jobRetryLabel(job);
  const done = !!job && job.status === 'done';
  el.jobRetry.hidden = !label || done;
  el.jobFailedPages.hidden = !label || !done;
  if (done && label) {
    el.jobRetryPages.textContent = label;
    el.jobFailedPagesText.textContent = failedPagesText(failedPages(job));
  } else if (job && !done) {
    if (label) el.jobRetry.textContent = label;
    renderErrorHint(job.status === 'canceled', !!label);
  }
}

// 읽지 못한 쪽을 다시 읽는 동안의 진행 줄. 없으면(null) 숨기고, 번역 버튼의 잠금도 함께 맞춘다.
export function renderReread(reread) {
  if (!reread && !state.reread) { el.jobReread.hidden = true; return; }
  if (!state.reread) state.cancelRequestedFor = null; // 앞선 변환을 멈추려던 요청이 남아 있을 수 있다
  state.reread = reread || null;
  if (reread) {
    const { text, count, percent } = rereadProgress(reread);
    if (el.jobRereadPhase.textContent !== text) el.jobRereadPhase.textContent = text; // role=status
    el.jobRereadCount.textContent = count;
    el.jobRereadTrack.classList.toggle('indeterminate', percent == null);
    el.jobRereadFill.style.width = percent == null ? '' : `${percent}%`;
    el.jobRereadTranslate.hidden = state.currentWorkflow === 'markdown_zip'; // 번역이 없는 작업
    const canceling = state.cancelRequestedFor === state.currentJobId;
    el.jobRereadStop.textContent = canceling ? '취소 중…' : '정지';
    if (canceling) el.jobRereadStop.setAttribute('aria-busy', 'true');
    else el.jobRereadStop.removeAttribute('aria-busy');
  } else {
    state.cancelRequestedFor = null;
    // 사라지는 [정지]에 있던 키보드 포커스를 넘긴다
    if (document.activeElement === el.jobRereadStop) {
      (el.jobFailedPages.hidden ? el.jobFilename : el.jobRetryPages).focus({ preventScroll: true });
    }
  }
  el.jobReread.hidden = !reread;
  applyTranslateAvailability();
}

// 목록 폴링마다 불린다 — 오류 상자는 role=alert라 같은 글을 다시 넣으면 또 읽힌다.
function renderErrorHint(canceled, retryable) {
  const kept = !canceled && state.keptResult?.status === 'shown';
  const text = [
    canceled && '중단 시점까지의 부분 결과를 아래 Markdown 탭에서 확인할 수 있습니다.',
    kept && '실패하기 전까지 변환한 부분 결과를 아래 Markdown 탭에서 확인할 수 있습니다.',
    retryable && '이미 읽은 페이지가 남아 있으면 그다음부터 이어서 처리합니다.',
    !canceled && !retryable && '다시 시도하려면 왼쪽에서 PDF를 다시 업로드해 주세요.',
  ].filter(Boolean).join(' ');
  if (el.errorHint.textContent !== text) el.errorHint.textContent = text;
}

export function renderError(message, canceled) {
  el.errorSection.classList.toggle('canceled', !!canceled);
  el.errorTitle.textContent = canceled ? '취소됨' : '오류';
  el.errorMessage.textContent = message || (canceled ? '작업이 취소되었습니다.' : '변환 중 오류가 발생했습니다.');
  renderErrorHint(canceled, false);
}
