// Deterministic image load and decode ordering for the streaming source pane.
import { test } from 'node:test';
import assert from 'node:assert/strict';

import { groundPush } from '../js/core.js';
import { EL_IDS, el, state } from '../js/state.js';
import {
  cancelLiveImage, drainGroundToUI, pageNav, resetLiveState, retryPageImageIfNeeded, updateLeftPane,
} from '../js/live.js';
import { installFakeDom, mount } from './helpers/fake-dom.mjs';

function setup(t, total = 3) {
  const doc = installFakeDom(t);
  const previous = { ...state }, elements = { ...el };
  for (const name of Object.keys(EL_IDS)) el[name] = mount(doc, name === 'pageImg' ? 'img' : 'div', EL_IDS[name]);
  resetLiveState();
  el.liveDetails.open = true;
  state.currentJobId = 'job-a';
  state.displayedStatus = 'running';
  state.ground.totalPages = total;
  state.ground.ocrSeen = true;
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 10_000 });
  const create = doc.createElement;
  const images = [];
  doc.createElement = (tag) => {
    const node = create(tag);
    if (tag === 'img') images.push(node);
    return node;
  };
  t.after(() => {
    cancelLiveImage();
    Object.assign(state, previous);
    Object.assign(el, elements);
  });
  updateLeftPane();
  return images;
}

function push(text) {
  groundPush(state.ground, text);
  drainGroundToUI(false);
}

const title = '<PAGE><|det|>title [1,2,30,40]<|/det|>';
const body = '<|det|>text [4,6,99,120]<|/det|>';

test('boxes arrive before decode, append in order, and keep their DOM nodes across progress', async (t) => {
  const images = setup(t);
  push(title);
  assert.equal(el.boxOverlay.childElementCount, 0);
  await images[0].onload();
  const first = el.boxOverlay.firstChild;
  assert.equal(first.textContent, 'title');
  assert.equal(images.length, 2);
  assert.equal(images[1].fetchPriority, 'low');
  push(body + body);
  updateLeftPane();
  assert(el.boxOverlay.firstChild === first);
  assert.equal(el.boxOverlay.childElementCount, 3);
  await images[1].onload();
  assert.equal(images.length, 2, 'loading a future image never recursively fetches the whole PDF');
  push('<PAGE>' + body);
  assert(el.pageImg === images[1]);
  assert.equal(el.boxOverlay.textContent, 'text');
  assert.equal(images.length, 3);
});

test('a superseded decode cannot paint over a later page or a new job', async (t) => {
  const images = setup(t);
  push(title);
  await images[0].onload();
  let finish;
  images[1].decode = () => new Promise(resolve => { finish = resolve; });
  const decoding = images[1].onload();
  push('<PAGE>' + body);
  assert.equal(images[1].fetchPriority, 'high');
  assert(el.pageImg === images[0]);
  assert.equal(el.boxOverlay.textContent, 'title');
  push('<PAGE>' + body + body);
  await images[2].onload();
  finish();
  await decoding;
  assert(el.pageImg === images[2]);
  assert.equal(el.boxOverlay.textContent, 'texttext');
  pageNav(-1);
  const lateLoad = images[3].onload;
  resetLiveState();
  state.currentJobId = 'job-b';
  await lateLoad();
  assert(el.pageImg.hidden);
  assert.equal(el.boxOverlay.childElementCount, 0);
});

test('a failed prefetch leaves the visible page alone and retries only when needed', async (t) => {
  const images = setup(t, 2);
  push(title);
  await images[0].onload();
  images[1].onerror();
  t.mock.timers.tick(10000);
  assert.equal(images.length, 2);
  assert(el.pageNote.hidden);
  push('<PAGE>' + body);
  assert.equal(images.length, 3);
  assert(el.pageImg === images[0]);
  assert.equal(el.boxOverlay.textContent, 'title');
  await images[2].onload();
  assert.equal(el.boxOverlay.textContent, 'text');
  assert(el.pageImg === images[2]);
});

test('selected images recover without progress and repeated failures have bounded retries', async (t) => {
  const images = setup(t, 1);
  images[0].onerror();
  t.mock.timers.tick(300);
  assert.equal(images.length, 2);
  images[1].onerror();
  t.mock.timers.tick(1000);
  assert.equal(images.length, 3);
  images[2].onerror();
  retryPageImageIfNeeded();
  t.mock.timers.tick(10000);
  assert.equal(images.length, 3);
  assert(!el.pageNote.hidden);
  retryPageImageIfNeeded();
  await images[3].onload();
  assert(!el.pageImg.hidden && el.pageNote.hidden);
});

test('a collapsed pane and a hidden tab stop pending requests and resume on the latest page', async (t) => {
  const images = setup(t);
  images[0].onerror();
  el.liveDetails.open = false;
  updateLeftPane();
  push(title + '<PAGE>' + body);
  t.mock.timers.tick(6000);
  assert.equal(images.length, 1);
  el.liveDetails.open = true;
  updateLeftPane();
  assert.match(images[1].src, /page_0002\.png$/);
  await images[1].onload();
  document.hidden = true;
  updateLeftPane();
  assert.equal(state.livePageRequest, null);
  push('<PAGE>' + body + body);
  assert.equal(images.length, 3);
  document.hidden = false;
  updateLeftPane();
  await images[3].onload();
  assert.equal(el.boxOverlay.textContent, 'texttext');
});
