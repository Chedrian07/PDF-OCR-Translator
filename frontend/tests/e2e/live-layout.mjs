// Use real page PNGs from the isolated backend. Control the event order and
// withhold one response so a wrong-page overlay cannot hide in a fast LAN.
import assert from 'node:assert/strict';

export async function checkLiveLayout(browser, base, jobId) {
  const page = await browser.newPage({ viewport: { width: 1366, height: 850 } });
  const job = base + '/api/jobs/' + jobId;
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.setDefaultTimeout(8000);
  const progress = (n, phase = 'ocr') => ({
    phase, current_page: n, total_pages: 2, status: 'running',
  });
  const event = (type, data) => page.evaluate(([name, payload]) => {
    window.fixtureEvents.dispatchEvent(new MessageEvent(name, { data: JSON.stringify(payload) }));
  }, [type, data]);
  const token = (text) => event('token', { text });
  const boxes = () => page.locator('#box-overlay .gbox-label').allTextContents();
  const image = (n) => page.waitForFunction((number) => {
    const img = document.querySelector('#page-img');
    return !img.hidden && img.complete && img.naturalWidth > 0 &&
      img.currentSrc.includes('page_000' + number + '.png');
  }, n);
  const first = '<PAGE><|ref|>title<|/ref|><|det|>[40,10,800,120]<|/det|>Title\n';
  const second = '<PAGE><|det|>image [20,30,700,600]<|/det|>Second\n';
  let release, requested = 0;
  const hold = new Promise(resolve => { release = resolve; });
  try {
    await page.addInitScript(() => {
      window.EventSource = class extends EventTarget {
        constructor() {
          super();
          window.fixtureEvents = this;
          queueMicrotask(() => this.dispatchEvent(new Event('open')));
        }
        close() {}
      };
    });
    const running = { job_id: jobId, filename: 'live.pdf', status: 'running', progress: progress(1, 'render') };
    await page.route(base + '/api/jobs*', route => route.fulfill({ json: { jobs: [running], total: 1 } }));
    await page.route(job, route => route.fulfill({ json: running }));
    await page.route(job + '/files/pages/page_0002.png*', async route => {
      requested++;
      await hold;
      await route.continue().catch(() => {});
    });
    await page.goto(base + '/#' + jobId);
    await page.waitForFunction(() => !!window.fixtureEvents);
    assert.equal(await page.locator('#page-img').getAttribute('src'), null);
    assert.equal(requested, 0);
    const prefetch = page.waitForRequest(job + '/files/pages/page_0002.png');
    await event('progress', progress(1));
    await token(first);
    await image(1);
    await page.waitForSelector('#box-overlay .gbox');
    assert.deepEqual(await boxes(), ['title']);
    await prefetch;
    await event('progress', progress(2));
    await token(second);
    await page.waitForFunction(() => document.querySelector('#stream-pane').textContent.includes('Second'));
    assert.deepEqual(await boxes(), ['title'], 'Page one must keep its own boxes during a slow image change');
    assert(await page.locator('#page-img').isVisible());
    await image(1);
    release();
    await image(2);
    assert.deepEqual(await boxes(), ['image']);
    assert.equal(requested, 1);
    assert.equal(await page.textContent('#pager-label'), '2 / 2');

    await page.click('#pager-prev');
    await image(1);
    await token('<|det|>text [10,620,800,990]<|/det|>Tail');
    await page.waitForFunction(() => document.querySelector('#stream-pane').textContent.includes('Tail'));
    assert.deepEqual(await boxes(), ['title']);
    await page.click('#follow-chip');
    await image(2);
    assert.deepEqual(await boxes(), ['image', 'text']);
    await event('replay', { text: first + second, current_page: 2, total_pages: 2 });
    assert.deepEqual(await boxes(), ['image']);
    await event('reset', { from_page: 2 });
    await image(1);
    assert.deepEqual(await boxes(), ['title']);
    assert.deepEqual(errors, []);
    console.log('PASS live images and boxes switch together on slow requests, navigation, replay and rewind');
  } finally {
    release();
    await page.close();
  }
}
