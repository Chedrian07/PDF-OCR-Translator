// Cancellation belongs to the visible document and language. The job itself
// continues to run on the server when the reader changes its view.
import { state } from './state.js';

export function resetViewRequests() {
  if (state.viewController) state.viewController.abort();
  state.viewController = new AbortController();
  state.readerAlignmentPending = new Set();
  state.openGen += 1;
}

export function captureView() {
  return {
    id: state.currentJobId, lang: state.currentLang, gen: state.openGen,
    signal: state.viewController?.signal,
  };
}

export function currentView(view) {
  return state.currentJobId === view.id && state.currentLang === view.lang
    && state.openGen === view.gen && !view.signal?.aborted;
}
