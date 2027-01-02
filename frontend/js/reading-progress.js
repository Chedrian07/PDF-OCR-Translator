import { api, pathFor } from './library.js';
import { el, state } from './state.js';
import { readerViewportFocus } from './reader-scroll.js';

// At most one versioned PUT per document in flight. A stale browser must not
// silently retry over the more recent position of a different reader.
export class ProgressWriter {
  constructor(doc, report, request = api) {
    this.doc = doc;
    this.report = report;
    this.request = request;
  }

  shouldResume(force = false) {
    const { position, revision_id } = this.doc;
    const changed = this.seenVersion !== position.version || this.seenRevision !== revision_id;
    this.seenVersion = position.version;
    this.seenRevision = revision_id;
    return position.revision_id === revision_id && (force || changed);
  }

  move(anchor) {
    this.pending = { ...anchor, revision_id: this.doc.revision_id };
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.flush(), 650);
  }

  async flush() {
    clearTimeout(this.timer);
    this.timer = null;
    if (this.saving || !this.pending) return;
    const { doc, pending } = this;
    this.pending = null;
    const previous = doc.position;
    if (!pending.revision_id || doc.revision_id !== pending.revision_id) return;
    if (previous.revision_id === pending.revision_id && previous.page === pending.page &&
        Math.abs(previous.fraction - pending.fraction) < .001) return;
    this.saving = true;
    try {
      const latest = await this.request(pathFor(doc) + '/position', 'PUT', { ...pending, version: previous.version });
      if (doc.revision_id === pending.revision_id && latest.version >= doc.position.version) {
        doc.position = latest;
        this.seenVersion = latest.version;
        this.seenRevision = latest.revision_id;
      }
    } catch (error) {
      if (error.status === 409 && Number.isInteger(error.detail?.version)) {
        this.pending = null;
        if (error.detail.version >= doc.position.version) doc.position = error.detail;
      } else {
        this.report(error);
      }
    } finally {
      this.saving = false;
      if (this.pending && !this.timer) await this.flush();
    }
  }
}

export function bindProgress(onMove, flush) {
  let armedUntil = 0;
  let dragging = false;
  const enabled = () => state.viewerOpen && !state.evidenceOrigin;
  function arm(event) {
    if (!enabled() || (event.currentTarget === el.readerContent && !state.readerSync)) return;
    if (event.type === 'keydown' &&
        !['PageUp', 'PageDown', 'Home', 'End', ' ', 'ArrowUp', 'ArrowDown'].includes(event.key)) return;
    armedUntil = performance.now() + 800;
    if (event.type === 'pointerdown') dragging = true;
  }
  for (const pane of [el.readerPagePane, el.readerContent]) {
    for (const event of ['wheel', 'touchmove', 'keydown', 'pointerdown']) {
      pane.addEventListener(event, arm, { passive: true });
    }
  }
  for (const event of ['pointerup', 'pointercancel', 'blur']) {
    window.addEventListener(event, () => { dragging = false; }, { passive: true });
  }
  el.readerPagePane.addEventListener('scroll', () => {
    if (!enabled() || state.readerScrollTarget || (!dragging && performance.now() > armedUntil)) return;
    const anchor = readerViewportFocus();
    if (anchor) onMove(anchor);
  }, { passive: true });
  el.readerPagePane.addEventListener('readingpage', event => {
    // Save a page immediately on exit, then refine it as the requested jump settles.
    armedUntil = performance.now() + 800;
    if (enabled()) onMove({ page: event.detail, fraction: 0 });
  });
  window.addEventListener('pagehide', flush);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) flush();
  });
}
