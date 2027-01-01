// 실브라우저 E2E — 실행 중인 백엔드가 필요하다 (단위 테스트 러너에 포함되지 않음).
//
//   E2E_BASE_URL=http://127.0.0.1:8002 npm run test:e2e   (기본 8000)
//
// 검증 플로우 (엔진 불문 — health capability로 분기):
//   1) 업로드 → 변환 완료 → 프로덕션 뷰어 열기/닫기·3열·페이지 탐색
//   2) 미리보기에 텍스트·표·이미지·KaTeX 수식 렌더
//   3) HTML 다운로드(document.html) — 자립형(base64 이미지·서버 참조 없음)
//   4) 레이아웃 탭 — figure_only 엔진이면 안내 카드, full이면 캔버스
//   5) Markdown 탭 본문 존재, 다크 테마 렌더
// 실패 시 exit 1. 스크린샷은 shots/(git 무시)에 남는다.
import { chromium } from 'playwright';
import { spawnSync } from 'node:child_process';
import { mkdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BASE = process.env.E2E_BASE_URL || 'http://127.0.0.1:8000';
// 썸네일/키보드 페이지 이동은 최소 2페이지가 필요하다. 저장소의 경량 제품
// 샘플은 표·그림·수식 검증도 그대로 만족한다.
const PDF = process.env.E2E_PDF || path.resolve(HERE, '../../../sample/sample.pdf');
const OUT = path.join(HERE, 'shots');
const TIMEOUT_S = Number(process.env.E2E_TIMEOUT_S || 300); // 콜드 모델 로딩 감안
const VERIFY_MOCK_LLM = process.env.E2E_VERIFY_MOCK_LLM === '1';
// mock-full-flow의 mock 번역기가 샘플 1쪽 본문에 돌려주는 문장. "한글이 있다"는 검사는 원문이
// 한국어여도 통과하므로, 번역이 화면·파일에 닿았는지는 이 문장으로 판정한다.
const SAMPLE_SOURCE = 'This document validates PDF to Markdown conversion';
const MOCK_TRANSLATION = '이 문서는 그림 추출과 표 구조를 포함한 PDF의 마크다운 변환을 검증합니다.';
mkdirSync(OUT, { recursive: true });

const failures = [];
function check(name, ok, detail = '') {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures.push(name);
}

// PDF 한 쪽의 텍스트. 줄바꿈 위치는 글꼴·조판 폭에 따라 달라 공백을 뺀다.
function pdfPageText(file, number) {
  const python = path.resolve(HERE, '../../../backend/.venv/bin/python');
  const result = spawnSync(python, ['-c',
    'import sys, pymupdf\nsys.stdout.buffer.write(pymupdf.open(sys.argv[1], filetype="pdf")[int(sys.argv[2]) - 1].get_text().encode())',
    file, String(number)], { encoding: 'utf8' });
  if (result.status !== 0) throw new Error(result.stderr || result.error?.message);
  return withoutSpaces(result.stdout);
}
const withoutSpaces = (text) => text.replace(/\s+/g, '');

async function readerSemanticFocus() {
  return page.evaluate(() => {
    const pane = document.getElementById('reader-page-pane');
    const current = Number(document.getElementById('reader-page')?.value) || 1;
    const section = document.querySelector(`.reader-page[data-page="${current}"]`);
    if (!pane || !section || !section.offsetHeight) return { page: current, fraction: 0 };
    const paneRect = pane.getBoundingClientRect();
    const rect = section.getBoundingClientRect();
    const top = rect.top - paneRect.top + pane.scrollTop;
    const focusY = pane.scrollTop + pane.clientHeight * 0.28;
    return {
      page: current,
      fraction: Math.min(1, Math.max(0, (focusY - top) / rect.height)),
    };
  });
}

// ── 0) 백엔드 프리플라이트 ──────────────────────────────────────────────
let health;
try {
  health = await (await fetch(`${BASE}/api/health`)).json();
} catch {
  console.error(`백엔드에 연결할 수 없습니다: ${BASE} — 서버를 먼저 띄우세요 (docker compose up …)`);
  process.exit(1);
}
const layoutCap = health.capabilities && health.capabilities.layout;
console.log(`engine=${health.engine || 'unlimited'} layout=${layoutCap || 'full'} model_loaded=${health.model_loaded}`);

const browser = await chromium.launch();
const errors = [];
const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 } });
const page = await ctx.newPage();
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
page.on('response', (r) => { if (r.status() >= 400) errors.push(`HTTP ${r.status()} ${r.url()}`); });
// 미처리 예외·거부된 Promise는 console 이벤트로 오지 않는다 — pageerror를 따로 듣는다(frontend-9).
page.on('pageerror', (err) => errors.push(`pageerror: ${err.message}`));

// 시나리오 컨텍스트(주 페이지 밖)의 오류 — 미처리 예외(weberror)·콘솔 error·HTTP ≥400을 모은다.
// 각 시나리오가 일부러 일으킨 실패(주입한 502/503/429·CSP probe)만 그 컨텍스트의 allow 정규식으로
// 거르고, 미처리 예외는 거르지 않는다. 예전에는 이 컨텍스트들이 오류를 아예 모으지 않아, 노트·
// 경고·health 시나리오의 예외나 CSP 위반이 게이트를 통과했다(frontend-9).
const contextErrors = [];
const freshContext = async (options = {}, label = 'scenario', allow = []) => {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, ...options });
  const report = (text, allowable = true) => {
    if (allowable && allow.some((re) => re.test(text))) return;
    contextErrors.push(`[${label}] ${text}`);
  };
  context.on('weberror', (err) => report(`pageerror: ${err.error().message}`, false));
  context.on('console', (m) => {
    if (m.type() === 'error') report(`console: ${m.text()}${m.location().url ? ` @ ${m.location().url}` : ''}`);
  });
  context.on('response', (r) => { if (r.status() >= 400) report(`HTTP ${r.status()} ${r.url()}`); });
  return context;
};
// 주입한 일시 장애 — 그 시나리오가 막은 주소의 응답과 그 리소스 실패 콘솔('Failed to load
// resource … status of N @ 주소')만 허용한다.
const injectedFailure = (status, path) => [
  new RegExp(`^HTTP ${status} .*${path}`),
  new RegExp(`^console: Failed to load resource: .*status of ${status}\\b.* @ .*${path}`),
];

// ── 1) 업로드 → 완료 대기 ───────────────────────────────────────────────
await page.goto(BASE, { waitUntil: 'networkidle' });
await page.setInputFiles('#file-input', PDF);
await page.waitForTimeout(300);
check('업로드 버튼 활성화', await page.evaluate(() => !document.getElementById('upload-btn').disabled));
await page.click('#upload-btn');

let done = false;
const t0 = Date.now();
while ((Date.now() - t0) / 1000 < TIMEOUT_S) {
  await page.waitForTimeout(2000);
  const s = await page.evaluate(() => ({
    result: !document.getElementById('result-section').hidden,
    error: !document.getElementById('error-section').hidden
      && document.getElementById('progress-section').hidden,
  }));
  if (s.result) { done = true; break; }
  if (s.error) break;
}
check('변환 완료', done, `${Math.round((Date.now() - t0) / 1000)}s`);
if (!done) { await page.screenshot({ path: path.join(OUT, 'fail-not-done.png') }); }

// ── 1.5) 프로덕션 뷰어 — 명시적 진입 + 3열 제품 구조 ────────────────────
await page.waitForSelector('#viewer-open:not([hidden])');
check('프로덕션 뷰어: 완료 직후 닫힌 상태', await page.evaluate(() => {
  const viewer = document.getElementById('production-viewer');
  return !!viewer && !viewer.classList.contains('is-open')
    && !document.body.classList.contains('viewer-mode');
}));
await page.click('#viewer-open');
await page.waitForSelector('#production-viewer.is-open');
await page.waitForFunction(() =>
  document.querySelectorAll('#production-viewer [data-viewer-page]').length >= 2
  && Number(document.getElementById('reader-total')?.textContent || 0) >= 2);
const viewerStructure = await page.evaluate(() => {
  const root = document.getElementById('production-viewer');
  const visible = (selector) => {
    const node = root?.querySelector(selector);
    return !!node && !node.hidden && getComputedStyle(node).visibility !== 'hidden' && node.getBoundingClientRect().width > 0;
  };
  return {
    open: !!root?.classList.contains('is-open'),
    bodyMode: document.body.classList.contains('viewer-mode'),
    nav: visible('.viewer-column-nav'), assistant: visible('#assistant'),
    source: visible('.viewer-column-source'),
    translation: visible('.viewer-column-translation'),
    thumbnails: root?.querySelectorAll('[data-viewer-page]').length || 0,
    backgroundInert: document.querySelector('.sidebar')?.inert === true
      && document.querySelector('.sidebar')?.getAttribute('aria-hidden') === 'true',
  };
});
check('프로덕션 뷰어: 명시적 열기 + body 모드', viewerStructure.open && viewerStructure.bodyMode,
  JSON.stringify(viewerStructure));
check('프로덕션 뷰어: 배경 앱 포커스·접근성 격리', viewerStructure.backgroundInert,
  JSON.stringify(viewerStructure));
check('프로덕션 뷰어: source/translation/assistant 3열',
  !viewerStructure.nav && viewerStructure.assistant && viewerStructure.source && viewerStructure.translation,
  JSON.stringify(viewerStructure));
check('프로덕션 뷰어: 다중 페이지 썸네일', viewerStructure.thumbnails >= 2,
  JSON.stringify(viewerStructure));

// 열린 뷰어 안에서만 원문/본문/좌표 매핑을 로드한다.
await page.waitForTimeout(1200);
// 연속 스크롤 리더 — 카드/박스 대조는 "현재 페이지" 범위로 본다 (전 페이지가
// 한 DOM에 쌓여 있으므로 전역 비교는 다페이지 문서에서 성립하지 않는다).
const reader = await page.evaluate(() => {
  const n = document.getElementById('reader-page')?.value || '1';
  return {
    textLen: (document.getElementById('reader-content')?.innerText || '').length,
    img: !!document.getElementById('reader-image')?.getAttribute('src'),
    total: document.getElementById('reader-total')?.textContent || '',
    stackPages: document.querySelectorAll('#reader-page-stage .reader-page').length,
    railPages: document.querySelectorAll('#reader-content .reader-rail-page').length,
    hydrated: [...document.querySelectorAll('.reader-page-image')]
      .filter((i) => i.getAttribute('src')).length,
    cards: document.querySelectorAll(`.reader-rail-page[data-page="${n}"] .reader-map-card`).length,
    boxes: document.querySelectorAll(`.reader-page[data-page="${n}"] .reader-map-box`).length,
  };
});
check('프로덕션 뷰어: 연속 본문 rail 렌더', reader.textLen > 20);
check('프로덕션 뷰어: 원문 페이지 이미지 로드', reader.img);
check('프로덕션 뷰어: 다중 페이지 결과', Number(reader.total) >= 2, JSON.stringify(reader));
check('연속 스크롤: 전체 페이지가 한 스크롤 면에 쌓임',
  reader.stackPages === Number(reader.total) && reader.railPages === Number(reader.total),
  JSON.stringify(reader));
check('연속 스크롤: 이미지는 현재 창만 붙는다(지연 로드)',
  reader.hydrated > 0 && reader.hydrated <= Math.min(Number(reader.total), 7),
  `hydrated=${reader.hydrated}/${reader.total}`);
check('연속 스크롤: bbox 버튼 컨테이너가 접근성 트리에서 숨겨지지 않음',
  await page.evaluate(() => {
    const overlay = document.getElementById('reader-map-overlay');
    return overlay?.getAttribute('role') === 'group' && !overlay.hasAttribute('aria-hidden');
  }));
if (layoutCap !== 'figure_only') {
  check('프로덕션 뷰어: 원문 bbox와 텍스트 블록 1:1 (현재 페이지)',
    reader.cards > 0 && reader.cards === reader.boxes, JSON.stringify(reader));
  await page.locator('#reader-content .reader-map-card').first().click();
  check('프로덕션 뷰어: 번역/본문 클릭 → 원문 bbox 활성', await page.evaluate(() => {
    const card = document.querySelector('#reader-content .reader-map-card.is-active');
    const box = document.querySelector('#reader-page-stage .reader-map-box.is-active');
    return !!card && !!box && card.dataset.blockId === box.dataset.blockId;
  }));
}

await page.click('#viewer-toggle-nav');
await page.click('#production-viewer [data-viewer-page="2"]');
await page.waitForFunction(() =>
  document.getElementById('reader-page')?.value === '2'
  && /\/page\/2(?:[?#]|$)/.test(document.getElementById('reader-image')?.src || ''));
check('프로덕션 뷰어: 썸네일 클릭으로 페이지 2 이동', await page.evaluate(() =>
  document.getElementById('reader-page')?.value === '2'));

await page.keyboard.press('ArrowLeft');
await page.waitForFunction(() => document.getElementById('reader-page')?.value === '1');
check('프로덕션 뷰어: ArrowLeft 이전 페이지', true);
await page.keyboard.press('ArrowRight');
await page.waitForFunction(() => document.getElementById('reader-page')?.value === '2');
check('프로덕션 뷰어: ArrowRight 다음 페이지', true);

/* ── 연속 스크롤: 스크롤만으로 페이지가 넘어가고 번역 레일이 따라온다 ── */
let readerRailStyle = '';
{
  const total = Number(await page.$eval('#reader-total', (e) => e.textContent)) || 1;
  // 2페이지짜리 경량 fixture는 번역문 전체가 레일 높이 안에 들어갈 수 있다.
  // 이 블록에서만 레일을 작게 만들어 양방향 "스크롤" 계약을 실제로 운동시킨다.
  readerRailStyle = await page.$eval('#reader-content', (rail) => rail.getAttribute('style') || '');
  await page.$eval('#reader-content', (rail) => {
    rail.style.flex = '0 0 180px';
    rail.style.height = '180px';
    rail.style.minHeight = '0';
  });
  check('연속 스크롤: 양방향 연동 테스트 레일이 스크롤 가능', await page.evaluate(() => {
    const rail = document.getElementById('reader-content');
    return rail.scrollHeight > rail.clientHeight;
  }));
  await page.$eval('#reader-page-pane', (pane) => { pane.scrollTop = 0; });
  await page.waitForFunction(() => document.getElementById('reader-page')?.value === '1');
  await page.waitForTimeout(350); // 직전 키보드 페이지 점프의 quiet 기간 해제

  // 원문 면을 끝까지 스크롤 → 페이지 번호가 따라 올라간다 (버튼 조작 없음)
  await page.$eval('#reader-page-pane', (pane) => { pane.scrollTop = pane.scrollHeight; });
  await page.waitForFunction((n) =>
    Number(document.getElementById('reader-page')?.value) === n, total, { timeout: 15000 });
  check('연속 스크롤: 스크롤만으로 마지막 페이지 도달', true, `total=${total}`);
  check('연속 스크롤: 마지막에서 다음 버튼 비활성',
    await page.evaluate(() => document.getElementById('reader-next')?.disabled === true));

  // 번역 레일도 함께 내려와 있어야 한다 (좌우 동기화)
  check('연속 스크롤: 번역 레일이 원문을 따라옴',
    await page.evaluate(() => document.getElementById('reader-content').scrollTop > 0));

  // 위로 되돌리기
  await page.$eval('#reader-page-pane', (pane) => { pane.scrollTop = 0; });
  await page.waitForFunction(() => document.getElementById('reader-page')?.value === '1');
  check('연속 스크롤: 맨 위로 되돌리면 1페이지', true);

  // 페이지 번호 입력 → 실제로 그 페이지가 뷰포트 안으로 들어온다
  await page.fill('#reader-page', String(total));
  await page.press('#reader-page', 'Enter');
  await page.waitForFunction((n) => {
    const pane = document.getElementById('reader-page-pane').getBoundingClientRect();
    const section = document.querySelector(`.reader-page[data-page="${n}"]`);
    if (!section) return false;
    const rect = section.getBoundingClientRect();
    return rect.bottom > pane.top && rect.top < pane.bottom;
  }, total, { timeout: 15000 });
  check('연속 스크롤: 페이지 번호 입력 → 해당 페이지로 스크롤', true);

  // 연동 끄기 → 원문을 움직여도 레일은 제자리
  await page.click('#reader-sync');
  await page.$eval('#reader-page-pane', (pane) => { pane.scrollTop = 0; });
  await page.waitForTimeout(500);
  const railBefore = await page.evaluate(() => document.getElementById('reader-content').scrollTop);
  await page.$eval('#reader-page-pane', (pane) => { pane.scrollTop = pane.scrollHeight; });
  await page.waitForTimeout(500);
  const railAfter = await page.evaluate(() => document.getElementById('reader-content').scrollTop);
  check('연속 스크롤: 연동 해제 시 레일 고정', railAfter === railBefore, `${railBefore} → ${railAfter}`);
  if (layoutCap !== 'figure_only') {
    check('연속 스크롤: 개별 모드의 보이는 rail 만 키보드 탐색', await page.evaluate(() => {
      const rail = document.getElementById('reader-content');
      const y = rail.getBoundingClientRect().top + rail.clientHeight * 0.28;
      const sections = [...rail.querySelectorAll('.reader-rail-page')];
      const visible = sections.find((section) => {
        const rect = section.getBoundingClientRect();
        return y >= rect.top && y < rect.bottom;
      }) || sections.filter((section) => section.getBoundingClientRect().top <= y).at(-1) || sections[0];
      const visiblePage = Number(visible?.dataset.page) || 0;
      const openPages = [...rail.querySelectorAll('.reader-map-locate[tabindex="0"]')]
        .map((node) => Number(node.closest('.reader-map-card')?.dataset.page) || 0);
      return visiblePage > 0 && openPages.length > 0
        && openPages.every((n) => n === visiblePage);
    }));
  }

  /* 개별 모드에서 "레일을 직접 굴리는" 경로 — 좌측 면이 멈춰 있는 동안 레일이
     스스로 정렬 창을 로드한다. 이 경로에는 자동 검증이 없었다.
     좌측 면은 문서 끝에 세워 둔 채 레일만 문서 중앙으로 보낸다 — 좌측 하이드레이션
     창(±2)이 절대 덮지 않는 페이지라, 레일이 스스로 로드하지 않으면 영원히
     '불러오는 중…'으로 남는다. 동시에 좌측 오버레이 누적도 여기서만 드러난다. */
  await page.$eval('#reader-page-pane', (pane) => { pane.scrollTop = 0; }); // 좌측은 문서 앞
  await page.waitForTimeout(500); // 하이드레이션 창(1쪽 기준)이 자리 잡을 때까지
  const paneBeforeRail = await page.evaluate(
    () => document.getElementById('reader-page-pane').scrollTop);
  await page.$eval('#reader-content', (rail) => { rail.scrollTop = Math.round(rail.scrollHeight / 2); });
  await page.waitForTimeout(900); // rAF + 정렬 배치 GET
  const railOnly = await page.evaluate(() => {
    const rail = document.getElementById('reader-content');
    const y = rail.getBoundingClientRect().top + rail.clientHeight * 0.28;
    const sections = [...rail.querySelectorAll('.reader-rail-page')];
    // Match readerFocusAt: a gap belongs to the preceding page.
    const visible = sections.find((section) => {
      const rect = section.getBoundingClientRect();
      return y >= rect.top && y < rect.bottom;
    }) || sections.filter((section) => section.getBoundingClientRect().top <= y).at(-1) || sections[0];
    const current = Number(document.getElementById('reader-page')?.value) || 1;
    const stage = [...document.querySelectorAll('#reader-page-stage .reader-page[data-page]')];
    return {
      pane: document.getElementById('reader-page-pane').scrollTop,
      railScroll: rail.scrollTop,
      visiblePage: Number(visible?.dataset.page) || 0,
      // 레일이 보고 있는 페이지가 여전히 자리표시자면 정렬 로드가 안 걸린 것
      visiblePending: !!visible?.querySelector('.reader-rail-pending'),
      visibleTextLen: (visible?.innerText || '').trim().length,
      tabPages: [...rail.querySelectorAll('.reader-map-locate[tabindex="0"]')]
        .map((node) => Number(node.closest('.reader-map-card')?.dataset.page) || 0),
      current,
      // 좌측 스테이지의 bbox 오버레이는 좌측 현재 페이지의 keep 창(±6) 안에만 남아야
      // 한다 — 레일 스크롤이 먼 페이지 정렬을 계속 불러오는 동안 걷어내는 경로가
      // 돌지 않으면 여기서 무제한으로 쌓인다.
      boxes: document.querySelectorAll('#reader-page-stage .reader-map-box').length,
      boxPages: stage
        .filter((section) => section.querySelector('.reader-map-box'))
        .map((section) => Number(section.dataset.page)),
      boxPagesOutsideKeep: stage
        .filter((section) => section.querySelector('.reader-map-box'))
        .map((section) => Number(section.dataset.page))
        .filter((n) => Math.abs(n - current) > 6),
    };
  });
  check('개별 모드 레일 스크롤: 좌측 원문 면은 움직이지 않는다',
    railOnly.pane === paneBeforeRail && railOnly.railScroll > 0,
    `pane ${paneBeforeRail} → ${railOnly.pane}, rail=${railOnly.railScroll}`);
  check('개별 모드 레일 스크롤: 보고 있는 레일 페이지의 본문이 채워진다',
    railOnly.visiblePage > 0 && !railOnly.visiblePending && railOnly.visibleTextLen > 0,
    JSON.stringify(railOnly));
  check('개별 모드 레일 스크롤: 좌측 bbox 오버레이가 keep 창 밖에 쌓이지 않는다',
    railOnly.boxPagesOutsideKeep.length === 0,
    `current=${railOnly.current}, rail=${railOnly.visiblePage}, boxes=${railOnly.boxes}, `
    + `pages=[${railOnly.boxPages}], outside=[${railOnly.boxPagesOutsideKeep}]`);
  if (layoutCap !== 'figure_only') {
    check('개별 모드 레일 스크롤: Tab 순환이 레일이 보는 페이지로 옮겨간다',
      railOnly.tabPages.length > 0 && railOnly.tabPages.every((n) => n === railOnly.visiblePage),
      JSON.stringify({ visiblePage: railOnly.visiblePage, tabPages: railOnly.tabPages }));
  }

  await page.click('#reader-sync'); // 기본(연동) 상태로 복원
  await page.$eval('#reader-page-pane', (pane) => { pane.scrollTop = 0; });
  await page.waitForFunction(() => document.getElementById('reader-page')?.value === '1');

  // 번역 레일을 직접 굴려도 원문이 같은 페이지로 따라온다(역방향 동기화).
  await page.waitForTimeout(350); // 연동 재활성화의 programmatic-scroll quiet 해제
  await page.$eval('#reader-content', (rail) => { rail.scrollTop = rail.scrollHeight; });
  await page.waitForFunction((n) =>
    Number(document.getElementById('reader-page')?.value) === n, total, { timeout: 15000 });
  check('연속 스크롤: 번역 레일 → 원문 역방향 연동', true, `total=${total}`);
  await page.waitForTimeout(700); // URL 250ms + 이어읽기 400ms debounce
  const persisted = await page.evaluate((n) => {
    const params = new URLSearchParams(location.search);
    const id = location.hash.replace(/^#/, '');
    return {
      urlPage: Number(params.get('page')),
      viewer: params.get('viewer'),
      saved: Number(localStorage.getItem(`uocr-reader-pos-${id}`)),
      expected: n,
    };
  }, total);
  check('연속 스크롤: 역방향 이동을 URL·이어읽기에 저장',
    persisted.viewer === '1' && persisted.urlPage === total && persisted.saved === total,
    JSON.stringify(persisted));
}

// 줌·패널 접기로 source 폭/높이가 바뀌어도 페이지 번호뿐 아니라
// 실제로 읽던 줄(페이지 내 fraction)을 보존한다.
const resizeAnchorPage = 1;
await page.fill('#reader-page', String(resizeAnchorPage));
await page.press('#reader-page', 'Enter');
await page.waitForFunction((n) =>
  Number(document.getElementById('reader-page')?.value) === n, resizeAnchorPage);
await page.waitForTimeout(400);
await page.$eval('#reader-page-pane', (pane, target) => {
  const section = document.querySelector(`.reader-page[data-page="${target.page}"]`);
  const paneRect = pane.getBoundingClientRect();
  const rect = section.getBoundingClientRect();
  const top = rect.top - paneRect.top + pane.scrollTop;
  pane.scrollTop = Math.max(0, top + rect.height * target.fraction - pane.clientHeight * 0.28);
}, { page: resizeAnchorPage, fraction: 0.48 });
await page.waitForTimeout(350);
const semanticAnchor = await readerSemanticFocus();

await page.click('#reader-zoom-in');
await page.waitForTimeout(450);
const afterZoom = await readerSemanticFocus();
check('프로덕션 뷰어: 줌 변경 뒤 읽던 줄 보존',
  afterZoom.page === semanticAnchor.page
    && Math.abs(afterZoom.fraction - semanticAnchor.fraction) < 0.02,
  `${JSON.stringify(semanticAnchor)} → ${JSON.stringify(afterZoom)}`);

await page.click('#reader-fit-width');
await page.waitForTimeout(450);
const afterFit = await readerSemanticFocus();
check('프로덕션 뷰어: 너비 맞춤 뒤 읽던 줄 보존',
  afterFit.page === semanticAnchor.page
    && Math.abs(afterFit.fraction - semanticAnchor.fraction) < 0.02,
  `${JSON.stringify(semanticAnchor)} → ${JSON.stringify(afterFit)}`);

await page.click('#viewer-toggle-nav');
check('Open the outline drawer', await page.isVisible('#viewer-navigation'));
await page.click('#viewer-toggle-nav');
await page.waitForTimeout(450);
check('프로덕션 뷰어: navigator 접힘 상태', await page.evaluate(() => {
  const root = document.getElementById('production-viewer');
  const toggle = document.getElementById('viewer-toggle-nav');
  return root?.classList.contains('nav-collapsed')
    && toggle?.getAttribute('aria-pressed') === 'false';
}));
check('프로덕션 뷰어: navigator 접기 뒤 읽던 페이지 보존',
  Number(await page.inputValue('#reader-page')) === resizeAnchorPage);
const afterNav = await readerSemanticFocus();
check('프로덕션 뷰어: navigator 접기 뒤 읽던 줄 보존',
  afterNav.page === semanticAnchor.page
    && Math.abs(afterNav.fraction - semanticAnchor.fraction) < 0.02,
  `${JSON.stringify(semanticAnchor)} → ${JSON.stringify(afterNav)}`);
await page.click('#viewer-toggle-rail');
await page.waitForTimeout(450);
check('프로덕션 뷰어: translation rail 접힘 상태', await page.evaluate(() => {
  const root = document.getElementById('production-viewer');
  const toggle = document.getElementById('viewer-toggle-rail');
  return root?.classList.contains('rail-collapsed')
    && toggle?.getAttribute('aria-pressed') === 'false';
}));
check('프로덕션 뷰어: translation rail 접기 뒤 읽던 페이지 보존',
  Number(await page.inputValue('#reader-page')) === resizeAnchorPage);
const afterRail = await readerSemanticFocus();
check('프로덕션 뷰어: translation rail 접기 뒤 읽던 줄 보존',
  afterRail.page === semanticAnchor.page
    && Math.abs(afterRail.fraction - semanticAnchor.fraction) < 0.02,
  `${JSON.stringify(semanticAnchor)} → ${JSON.stringify(afterRail)}`);
// 후속 검증과 스크린샷은 전체 3열 상태로 남긴다.
await page.click('#viewer-toggle-rail');
await page.waitForTimeout(350);
await page.$eval('#reader-content', (rail, style) => {
  if (style) rail.setAttribute('style', style);
  else rail.removeAttribute('style');
}, readerRailStyle);
await page.screenshot({ path: path.join(OUT, 'reader.png') });

// Keep a single focused question form within the modal.
const beforeQaJump = await readerSemanticFocus();
await page.click('.reader-tools-wrap > summary');
await page.click('#reader-summary');
await page.waitForSelector('#production-viewer #qa-input:focus');
const qaJump = await page.evaluate(() => {
  const qa = document.querySelector('.tab-panel[data-panel="qa"]');
  return {
    viewerOpen: document.getElementById('production-viewer')?.classList.contains('is-open'),
    bodyMode: document.body.classList.contains('viewer-mode'),
    inert: document.querySelector('.sidebar').inert && !qa.contains(document.activeElement),
    forms: document.querySelectorAll('#qa-form').length,
    page: Number(document.getElementById('qa-page')?.value),
    prompt: document.getElementById('qa-input')?.value || '',
    focused: document.activeElement === document.getElementById('qa-input'),
  };
});
check('프로덕션 뷰어: 페이지 요약 → Q&A 모달과 배경 격리 유지',
  qaJump.viewerOpen && qaJump.bodyMode && qaJump.inert && qaJump.focused && qaJump.forms === 1,
  JSON.stringify(qaJump));
check('프로덕션 뷰어: 페이지 요약 Q&A에 현재 페이지·프롬프트 전달',
  qaJump.page === beforeQaJump.page && qaJump.prompt.includes('핵심 주장'),
  JSON.stringify(qaJump));

await page.click('#viewer-close');
await page.click('button[data-tab="qa"]');
check('Preserve the shared draft', await page.inputValue('#qa-input') === qaJump.prompt);
await page.click('#viewer-open');
await page.waitForSelector('#production-viewer.is-open');
await page.waitForTimeout(450);
const afterHiddenOpen = await readerSemanticFocus();
check('프로덕션 뷰어: 다른 탭에서 재진입해도 읽던 줄 복원',
  afterHiddenOpen.page === beforeQaJump.page
    && Math.abs(afterHiddenOpen.fraction - beforeQaJump.fraction) < 0.02,
  `${JSON.stringify(beforeQaJump)} → ${JSON.stringify(afterHiddenOpen)}`);

await page.keyboard.press('Escape');
await page.waitForFunction(() => !document.getElementById('production-viewer')?.classList.contains('is-open'));
check('프로덕션 뷰어: Escape 닫기 + body 모드 해제', await page.evaluate(() =>
  !document.body.classList.contains('viewer-mode')
  && document.querySelector('.sidebar')?.inert === false
  && !document.querySelector('.sidebar')?.hasAttribute('aria-hidden')));

await page.click('#viewer-open');
await page.waitForSelector('#production-viewer.is-open');
await page.click('#viewer-close');
await page.waitForFunction(() => !document.getElementById('production-viewer')?.classList.contains('is-open'));
check('프로덕션 뷰어: 닫기 버튼', await page.evaluate(() =>
  !document.body.classList.contains('viewer-mode')));

// ── 2) 미리보기 렌더 ────────────────────────────────────────────────────
await page.click('button[data-tab="preview"]'); // 읽기 탭이 기본이므로 명시 전환
await page.waitForTimeout(1200); // KaTeX typeset 여유
const preview = await page.evaluate(() => {
  const b = document.getElementById('preview-body');
  return {
    p: b.querySelectorAll('p').length,
    table: b.querySelectorAll('table').length,
    img: b.querySelectorAll('img').length,
    katex: b.querySelectorAll('.katex').length,
    textLen: b.innerText.length,
  };
});
check('미리보기: 문단 렌더', preview.p >= 3 && preview.textLen > 100, JSON.stringify(preview));
check('미리보기: 표 렌더', preview.table >= 1);
check('미리보기: 이미지 렌더', preview.img >= 1);
check('미리보기: KaTeX 수식 조판', preview.katex >= 1);
await page.screenshot({ path: path.join(OUT, 'preview.png') });

// ── 3) HTML 다운로드 (document.html) — 자립형 검증 ──────────────────────
const dlDoc = await page.evaluate(() => {
  const a = document.getElementById('dl-doc');
  return { href: a.getAttribute('href'), disabled: a.classList.contains('disabled'), hidden: a.hidden };
});
check('HTML 다운로드 버튼 활성', !!dlDoc.href && !dlDoc.disabled && !dlDoc.hidden, JSON.stringify(dlDoc));
if (dlDoc.href) {
  const doc = await (await fetch(new URL(dlDoc.href, BASE))).text();
check('document.html: doctype', doc.startsWith('<!doctype html>'));
check('document.html: PDF 페이지 구조 포함', doc.length > 1000 && doc.includes('layout-page-image'));
check('document.html: 페이지 PNG base64 인라인', doc.includes('data:image/png;base64,'));
check('document.html: 서버 참조 없음(자립형)', !doc.includes('/api/jobs/'));
check('document.html: 검색용 텍스트 레이어', doc.includes('facsimile-text-block'));
}

// ── 4) 레이아웃 탭 — capability에 따라 카드 or 캔버스 ────────────────────
await page.click('button[data-tab="doclayout"]');
await page.waitForTimeout(800);
const layout = await page.evaluate(() => ({
  card: !!document.querySelector('#doclayout-body .doclayout-figonly'),
  canvas: !!document.querySelector('#doclayout-body .layout-canvas'),
}));
if (layoutCap === 'figure_only') {
  check('레이아웃 탭: figure_only 안내 카드(캔버스 없음)', layout.card && !layout.canvas, JSON.stringify(layout));
} else {
  check('레이아웃 탭: 좌표 캔버스', layout.canvas && !layout.card, JSON.stringify(layout));
  // 긴 문서에서 전 페이지 PNG를 한꺼번에 받지 않는다(frontend-7).
  const lazyPages = await page.evaluate(() => {
    const imgs = [...document.querySelectorAll('#doclayout-body img')];
    return { count: imgs.length, lazy: imgs.filter((i) => i.getAttribute('loading') === 'lazy').length };
  });
  check('레이아웃 탭: 페이지 이미지는 loading=lazy', lazyPages.count > 0 && lazyPages.lazy === lazyPages.count,
    JSON.stringify(lazyPages));
}
check('중복 레이아웃 HTML 버튼 제거', await page.evaluate(() => !document.getElementById('dl-layout')));
await page.screenshot({ path: path.join(OUT, 'layout-tab.png') });

// ── 5) Markdown 탭 + 다크 테마 ──────────────────────────────────────────
await page.click('button[data-tab="markdown"]');
await page.waitForTimeout(500);
check('Markdown 탭 본문', await page.evaluate(() => document.getElementById('md-code').innerText.length > 100));

const jobHash = await page.evaluate(() => location.hash);
const dctx = await freshContext({ colorScheme: 'dark' }, 'dark');
const dpage = await dctx.newPage();
await dpage.goto(`${BASE}/${jobHash}`, { waitUntil: 'networkidle' });
await dpage.waitForTimeout(800);
await dpage.click('button[data-tab="preview"]'); // 기본은 읽기 탭 — 미리보기로 전환
await dpage.waitForTimeout(1200);
const dark = await dpage.evaluate(() => {
  const b = document.getElementById('preview-body');
  const p = b.querySelector('p');
  return { p: b.querySelectorAll('p').length, color: p ? getComputedStyle(p).color : null };
});
check('다크 테마: 미리보기 렌더', dark.p >= 3 && !!dark.color, JSON.stringify(dark));
// 테마 부트스트랩은 CSP(script-src 'self') 아래에서 외부 파일(theme-init.js)로 돈다.
check('다크 테마: CSP 아래 테마 부트스트랩이 첫 페인트 전에 적용',
  await dpage.evaluate(() => document.documentElement.getAttribute('data-theme') === 'dark'
    && !!document.querySelector('meta[http-equiv="Content-Security-Policy"]')));
await dpage.screenshot({ path: path.join(OUT, 'dark-preview.png') });
await dctx.close();

// ── 5.5) 안전·접근성·연구 도구 회귀 (frontend lane) ──────────────────────
// 각 시나리오는 별도 컨텍스트에서 돈다 — 주 페이지의 오류 수집과 섞이지 않게, 컨텍스트마다
// 자기 허용 목록으로 따로 모은다(freshContext).
const jobId = jobHash.replace(/^#/, '');

// (a) 문서 속 외부 이미지(열람 추적 비컨·LAN 주소)는 요청되지 않고 자리표시로 바뀐다(frontend-3).
{
  const imgCtx = await freshContext({}, 'external-image',
    [/^console: .*'https:\/\/tracker\.example\/csp-probe\.png' violates .*img-src/]); // 아래 CSP probe
  const beaconHits = [];
  imgCtx.on('request', (r) => {
    if (/tracker\.example|192\.168\.0\.1/.test(r.url())) beaconHits.push(r.url());
  });
  await imgCtx.route((url) => url.pathname === `/api/jobs/${jobId}/html`, async (route) => {
    const res = await route.fetch();
    const body = await res.text();
    await route.fulfill({
      response: res,
      body: body.replace('</section>',
        '<p><img src="https://tracker.example/p.png?doc=42" alt="beacon">'
        + '<img src="http://192.168.0.1/cgi-bin/ping.gif"></p></section>'),
    });
  });
  const imgPage = await imgCtx.newPage();
  await imgPage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
  await imgPage.waitForSelector('#result-section:not([hidden])', { timeout: 20_000 });
  await imgPage.click('button[data-tab="preview"]');
  await imgPage.waitForSelector('#preview-body .blocked-image', { timeout: 15_000 }).catch(() => {});
  const blocked = await imgPage.evaluate(() => ({
    placeholders: document.querySelectorAll('#preview-body .blocked-image').length,
    externalImgs: [...document.querySelectorAll('img')]
      .filter((i) => /tracker\.example|192\.168/.test(i.getAttribute('src') || '')).length,
    label: document.querySelector('#preview-body .blocked-image')?.textContent || '',
  }));
  // CSP 자체도 막는가 — 스크립트가 직접 만든 외부 이미지는 img-src 위반으로 거절된다.
  const violated = await imgPage.evaluate(() => new Promise((resolve) => {
    document.addEventListener('securitypolicyviolation', (e) => resolve(e.violatedDirective), { once: true });
    const probe = new Image();
    probe.src = 'https://tracker.example/csp-probe.png';
    setTimeout(() => resolve(''), 3000);
  }));
  check('외부 이미지: 미리보기에 붙기 전에 자리표시로 바뀌고 요청이 없다',
    blocked.placeholders >= 2 && blocked.externalImgs === 0
      && beaconHits.filter((u) => !u.includes('csp-probe')).length === 0,
    JSON.stringify({ blocked, beaconHits }));
  check('CSP: 스크립트가 만든 외부 이미지도 img-src로 거절된다', /img-src/.test(violated), violated);
  await imgCtx.close();
}

// (a2) 수식 TeX의 음수 크기(\raisebox{-4000em}·\rule[-3000em])는 KaTeX maxSize가 묶지 않는다 —
//      조판 전에 묶고, 매크로로 만든 거대 박스는 원문 TeX로 되돌려 미리보기 문단이 수만 px로
//      늘어나지 않는다(frontend-4). 텍스트 레이어·OCR 수식은 서버가 .math-inline으로 그대로 준다.
{
  const mathCtx = await freshContext({}, 'katex-size');
  await mathCtx.route((url) => url.pathname === `/api/jobs/${jobId}/html`, async (route) => {
    const res = await route.fetch();
    const body = await res.text();
    await route.fulfill({
      response: res,
      body: body.replace('</section>',
        '<p id="e2e-neg-raise">앞 <span class="math-inline">\\raisebox{-4000em}{x}</span> 뒤</p>'
        + '<p id="e2e-neg-rule">앞 <span class="math-inline">\\rule[-3000em]{1em}{1em}</span> 뒤</p>'
        + '<div class="math-display" id="e2e-neg-macro">\\def\\x{-4000em}\\raisebox{\\x}{y}</div></section>'),
    });
  });
  const mathPage = await mathCtx.newPage();
  await mathPage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
  await mathPage.waitForSelector('#result-section:not([hidden])', { timeout: 20_000 });
  await mathPage.click('button[data-tab="preview"]');
  await mathPage.waitForFunction(() => document.querySelector('#e2e-neg-raise .katex'), null, { timeout: 15_000 })
    .catch(() => {});
  const mathSizes = await mathPage.evaluate(() => {
    const height = (id) => Math.round(document.getElementById(id)?.getBoundingClientRect().height || 0);
    return {
      raise: height('e2e-neg-raise'), rule: height('e2e-neg-rule'), macro: height('e2e-neg-macro'),
      rendered: !!document.querySelector('#e2e-neg-raise .katex') && !!document.querySelector('#e2e-neg-rule .katex'),
      fallback: document.getElementById('e2e-neg-macro')?.dataset.mathFallback || '',
      previewHeight: document.getElementById('preview-body')?.scrollHeight || 0,
    };
  });
  check('수식 음수 크기: 미리보기 문단이 수만 px로 늘어나지 않고, 매크로로 만든 거대 박스는 원문 TeX로',
    mathSizes.rendered && mathSizes.raise > 0 && mathSizes.raise < 600 && mathSizes.rule < 600
      && mathSizes.macro < 600 && mathSizes.fallback === 'oversized', JSON.stringify(mathSizes));
  await mathCtx.close();
}

// (b) 5초 목록 폴링이 목록을 다시 그려도 키보드 포커스·2단계 삭제 무장이 유지된다(frontend-4).
{
  const kept = await page.evaluate(async () => {
    const { state } = await import('/assets/js/state.js');
    const { refreshJobs, renderJobList } = await import('/assets/js/jobs.js');
    const del = document.querySelector('#job-list .job-item.active .ji-del')
      || document.querySelector('#job-list .ji-del');
    del.focus();
    del.click(); // 1단계 — 무장
    // 다른 잡이 맨 위에 생겼다가(업로드) 사라지는(삭제) 두 번의 증분 렌더 + 실제 목록 갱신
    state.jobs = [{ job_id: 'e2e-ghost', filename: 'ghost.pdf', status: 'queued',
      created_at: new Date().toISOString() }, ...state.jobs];
    renderJobList();
    await refreshJobs();
    return {
      sameFocus: document.activeElement === del,
      connected: del.isConnected,
      armed: del.classList.contains('armed'),
      ghost: !!document.querySelector('#job-list [data-job-id="e2e-ghost"]'),
    };
  });
  check('작업 목록: 증분 렌더 뒤에도 포커스·삭제 무장 유지',
    kept.sameFocus && kept.connected && kept.armed && !kept.ghost, JSON.stringify(kept));
  await page.waitForTimeout(2800); // 무장 만료 — 실수로 지우지 않게
  check('작업 목록: 2단계 삭제 무장은 시간이 지나면 풀린다',
    await page.evaluate(() => !document.querySelector('#job-list .ji-del.armed')));
}

// (b2) '더 보기': 최신 50건 뒤의 기록을 before 커서로 이어 받는다 — 서버가 has_more를 알려야
//      버튼이 보인다(api-jobs-7). 이 하네스의 잡은 몇 개뿐이라 목록 API를 51건짜리 가짜 목록으로
//      대신한다(api.list_jobs와 같은 limit·before·has_more·total 규칙).
{
  const moreCtx = await freshContext({}, 'job-list-more');
  const fakeJobs = Array.from({ length: 51 }, (_, i) => ({
    job_id: `e2e-list-${String(i).padStart(2, '0')}`, filename: `list-${i}.pdf`, status: 'done',
    created_at: new Date(Date.UTC(2026, 0, 1) - i * 60_000).toISOString(),
  }));
  const listCalls = [];
  await moreCtx.route((url) => url.pathname === '/api/jobs', async (route) => {
    if (route.request().method() !== 'GET') { await route.continue(); return; }
    const url = new URL(route.request().url());
    listCalls.push(url.search);
    const limit = Number(url.searchParams.get('limit') || 50);
    const before = url.searchParams.get('before');
    const rest = before ? fakeJobs.slice(fakeJobs.findIndex((j) => j.job_id === before) + 1) : fakeJobs;
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({
      jobs: rest.slice(0, limit), has_more: rest.length > limit, total: fakeJobs.length,
    }) });
  });
  const morePage = await moreCtx.newPage();
  await morePage.goto(BASE, { waitUntil: 'networkidle' });
  await morePage.waitForSelector('#job-list-more:not([hidden])', { timeout: 10_000 }).catch(() => {});
  const beforeMore = await morePage.evaluate(() => ({
    label: document.getElementById('job-list-more')?.textContent || '',
    rows: document.querySelectorAll('#job-list .job-item').length,
  }));
  await morePage.click('#job-list-more', { timeout: 10_000 }).catch(() => {});
  await morePage.waitForSelector('#job-list [data-job-id="e2e-list-50"]', { timeout: 10_000 }).catch(() => {});
  const afterMore = await morePage.evaluate(() => ({
    rows: document.querySelectorAll('#job-list .job-item').length,
    last: document.querySelector('#job-list .job-item:last-child')?.dataset.jobId || '',
    hidden: document.getElementById('job-list-more')?.hidden,
  }));
  check("작업 목록 '더 보기': before 커서로 다음 쪽을 이어 붙이고 끝이면 버튼을 숨긴다",
    beforeMore.label === '더 보기 (50/51)' && beforeMore.rows === 50
      && afterMore.rows === 51 && afterMore.last === 'e2e-list-50' && afterMore.hidden === true
      && listCalls.includes('?limit=50&before=e2e-list-49'),
    JSON.stringify({ beforeMore, afterMore, listCalls }));
  await moreCtx.close();
}

// (c) 잡 품질 경고: '주의 N건' 칩 → 펼침 목록, 'N페이지'는 리더 이동 링크, 목록 줄 표시(frontend-2).
{
  const warnCtx = await freshContext({}, 'job-warnings');
  const injected = [
    '2페이지: single OCR 실패 후 PDF 내장 텍스트 레이어로 복구 (이미지·정밀 레이아웃 제외; RuntimeError: e2e)',
  ];
  await warnCtx.route((url) => url.pathname === '/api/jobs' || url.pathname === `/api/jobs/${jobId}`,
    async (route) => {
      if (route.request().method() !== 'GET') { await route.continue(); return; }
      const res = await route.fetch();
      const data = await res.json();
      if (Array.isArray(data.jobs)) {
        for (const j of data.jobs) if (j.job_id === jobId) j.warnings = injected;
      } else {
        data.warnings = injected;
        data.notices = ['e2e 참고: 페이지 단위로 처리했습니다'];
      }
      await route.fulfill({ response: res, json: data });
    });
  const warnPage = await warnCtx.newPage();
  await warnPage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
  await warnPage.waitForSelector('#job-warnings-chip:not([hidden])', { timeout: 20_000 });
  const chip = await warnPage.evaluate(() => ({
    text: document.getElementById('job-warnings-chip').textContent,
    expanded: document.getElementById('job-warnings-chip').getAttribute('aria-expanded'),
    panelHidden: document.getElementById('job-warnings').hidden,
    listBadge: document.querySelector(`#job-list .job-item.active .ji-warn`)?.textContent || '',
  }));
  check('품질 경고: 헤더 "주의 N건" 칩(접힌 상태)과 목록 줄 표시',
    chip.text === '주의 1건' && chip.expanded === 'false' && chip.panelHidden && chip.listBadge === '주의 1',
    JSON.stringify(chip));
  await warnPage.click('#job-warnings-chip');
  const panel = await warnPage.evaluate(() => ({
    hidden: document.getElementById('job-warnings').hidden,
    items: document.querySelectorAll('#job-warnings-list li').length,
    notices: document.querySelectorAll('#job-notices-list li').length,
    noticesHidden: document.getElementById('job-notices').hidden,
    link: document.querySelector('#job-warnings-list .warning-page-link')?.textContent || '',
  }));
  check('품질 경고: 펼친 목록에 경고·참고를 따로 보인다',
    !panel.hidden && panel.items === 1 && panel.notices === 1 && !panel.noticesHidden && panel.link === '2페이지',
    JSON.stringify(panel));
  await warnPage.screenshot({ path: path.join(OUT, 'job-warnings.png') });
  await warnPage.waitForSelector('#reader-content .reader-rail-page', { timeout: 15_000 });
  await warnPage.click('#job-warnings-list .warning-page-link');
  await warnPage.waitForFunction(() => document.getElementById('reader-page')?.value === '2', null, { timeout: 10_000 })
    .catch(() => {});
  check('품질 경고: "2페이지" 링크가 리더 2페이지로 이동',
    await warnPage.evaluate(() => document.getElementById('reader-page')?.value === '2'));
  await warnCtx.close();
}

// (d) 인용·하이라이트: 카드 경계를 넘는 하이라이트가 DOM을 복제하지 않고, 탭 전환·새로고침
//     뒤에도 남으며, 목록·Markdown 내보내기·삭제가 동작한다(frontend-5/6/10).
if (layoutCap !== 'figure_only') {
  const noteCtx = await freshContext({ acceptDownloads: true }, 'reader-notes');
  const notePage = await noteCtx.newPage();
  await notePage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
  await notePage.waitForSelector('#reader-content .reader-rail-page[data-page="1"] .reader-map-card .reader-map-target',
    { timeout: 20_000 });
  const railShape = () => notePage.evaluate(() => {
    const ids = [...document.querySelectorAll('#reader-content [data-block-id]')].map((n) => n.dataset.blockId);
    return {
      sections: document.querySelectorAll('#reader-content .reader-rail-page').length,
      cards: ids.length,
      duplicates: ids.length - new Set(ids).size,
      marks: document.querySelectorAll('#reader-content mark.reader-highlight').length,
    };
  });
  const before = await railShape();
  const selectAcross = (crossCards) => notePage.evaluate((cross) => {
    const textNode = (root) => {
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
        acceptNode: (n) => (n.data.trim() && !n.parentElement.closest('.katex')
          ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP),
      });
      return walker.nextNode();
    };
    const targets = [...document.querySelectorAll(
      '#reader-content .reader-rail-page[data-page="1"] .reader-map-card .reader-map-target')];
    const range = document.createRange();
    if (cross) {
      const a = textNode(targets[0]);
      const b = textNode(targets[targets.length > 1 ? 1 : 0]);
      range.setStart(a, Math.min(2, Math.max(0, a.length - 1)));
      range.setEnd(b, b !== a ? Math.min(6, b.length) : a.length);
    } else {
      range.selectNodeContents(targets[0]); // 카드 하나 전체 — 인용
    }
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    document.getElementById('reader-content').dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));
    return { cards: targets.length, text: document.getElementById('reader-selection').textContent };
  }, crossCards);
  const picked = await selectAcross(true);
  await notePage.click('.reader-tools-wrap > summary');
  await notePage.click('#reader-highlight');
  const afterHighlight = await railShape();
  const stored = () => notePage.evaluate((id) => {
    const raw = localStorage.getItem(`uocr-reader-notes-${id}`);
    return raw ? JSON.parse(raw).items : [];
  }, jobId);
  const storedAfterHighlight = await stored();
  check('하이라이트: 카드 경계를 넘어도 섹션·카드·data-block-id를 복제하지 않는다',
    afterHighlight.sections === before.sections && afterHighlight.cards === before.cards
      && afterHighlight.duplicates === 0 && afterHighlight.marks >= (picked.cards > 1 ? 2 : 1),
    JSON.stringify({ before, afterHighlight, picked }));
  check('하이라이트: 잡별 저장소와 목록에 남는다',
    storedAfterHighlight.length === 1 && storedAfterHighlight[0].kind === 'highlight'
      && await notePage.evaluate(() => document.querySelectorAll('#reader-notes-list li').length === 1),
    JSON.stringify(storedAfterHighlight));
  await notePage.click('button[data-tab="qa"]');
  await notePage.click('button[data-tab="reader"]');
  await notePage.waitForTimeout(300);
  const afterTabs = await railShape();
  check('하이라이트: 질문 탭을 다녀와도 레일을 다시 그리지 않아 남는다',
    afterTabs.marks === afterHighlight.marks, JSON.stringify(afterTabs));

  await selectAcross(false);
  await notePage.click('#reader-cite');
  await notePage.waitForFunction(() => document.querySelectorAll('#reader-notes-list li').length === 2,
    null, { timeout: 5_000 }).catch(() => {});
  const citeToast = await notePage.evaluate(() => document.getElementById('toast')?.textContent || '');
  check('인용 저장: 목록에 쌓이고 정직한 안내(내보낼 수 있음)를 보인다',
    (await stored()).length === 2 && /인용을 저장했습니다/.test(citeToast), citeToast);
  await notePage.screenshot({ path: path.join(OUT, 'reader-notes.png') });

  const download = notePage.waitForEvent('download');
  await notePage.click('#reader-notes-export');
  const file = await download;
  const md = readFileSync(await file.path(), 'utf8');
  check('인용·하이라이트: Markdown 파일로 내보낸다',
    file.suggestedFilename().endsWith('.notes.md') && md.startsWith('# ')
      && md.includes('## 인용 (1)') && md.includes('## 하이라이트 (1)'), md.slice(0, 200));

  await notePage.reload({ waitUntil: 'domcontentloaded' });
  await notePage.waitForSelector('#reader-content .reader-map-card', { timeout: 20_000 });
  await notePage.waitForFunction(() => document.querySelectorAll('#reader-content mark.reader-highlight').length > 0,
    null, { timeout: 10_000 }).catch(() => {});
  const reloaded = await notePage.evaluate(() => ({
    notes: document.querySelectorAll('#reader-notes-list li').length,
    badge: document.getElementById('reader-notes-badge')?.textContent || '',
    marks: document.querySelectorAll('#reader-content mark.reader-highlight').length,
  }));
  check('새로고침 뒤에도 목록과 하이라이트가 그대로', reloaded.notes === 2 && reloaded.badge === '저장 2'
    && reloaded.marks >= 1, JSON.stringify(reloaded));

  await notePage.click('.reader-tools-wrap > summary');
  const deleteButtons = notePage.locator('#reader-notes-list li .reader-note-del');
  // 키보드로 지우면 포커스가 남은 메모의 삭제 버튼으로 옮겨 간다 — 예전에는 목록을 통째로 다시
  // 만들어 body로 날아갔다(frontend-6).
  await deleteButtons.first().focus();
  await notePage.keyboard.press('Enter');
  const focusAfterDelete = await notePage.evaluate(() => ({
    active: document.activeElement?.className || document.activeElement?.tagName || '',
    rows: document.querySelectorAll('#reader-notes-list li').length,
  }));
  check('삭제(키보드): 포커스가 남은 메모의 삭제 버튼으로 옮겨 간다',
    focusAfterDelete.rows === 1 && /reader-note-del/.test(focusAfterDelete.active),
    JSON.stringify(focusAfterDelete));
  for (let i = 0; i < 5 && await deleteButtons.count(); i += 1) await deleteButtons.first().click();
  const cleared = await notePage.evaluate((id) => ({
    storage: localStorage.getItem(`uocr-reader-notes-${id}`),
    marks: document.querySelectorAll('#reader-content mark.reader-highlight').length,
    empty: !document.getElementById('reader-notes-empty').hidden,
    active: document.activeElement?.closest('.reader-tools-wrap > summary') ? 'tools-summary'
      : (document.activeElement?.tagName || ''),
  }), jobId);
  check('삭제: 저장값·하이라이트·목록이 함께 지워진다',
    cleared.storage === null && cleared.marks === 0 && cleared.empty, JSON.stringify(cleared));
  check('삭제: 마지막 메모를 지우면 포커스가 [선택 문장 도구] 제목으로 간다',
    cleared.active === 'tools-summary', JSON.stringify(cleared));

  // (d2) 같은 잡을 두 탭(같은 컨텍스트 = 같은 localStorage)에서 열고 번갈아 저장·삭제해도 서로의
  //      메모를 덮어쓰지 않고, 다른 탭의 변경은 storage 이벤트로 목록에 바로 보인다(frontend-1).
  //      예전에는 뒤에 저장한 탭이 잡을 열 때 읽은 사본으로 목록 전체를 덮어썼다.
  const tabB = await noteCtx.newPage();
  await tabB.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
  await tabB.waitForSelector('#reader-content .reader-rail-page[data-page="1"] .reader-map-card .reader-map-target',
    { timeout: 20_000 });
  const citeCard = (tab, index) => tab.evaluate((i) => {
    const targets = [...document.querySelectorAll(
      '#reader-content .reader-rail-page[data-page="1"] .reader-map-card .reader-map-target')];
    const target = targets[Math.min(i, targets.length - 1)];
    const range = document.createRange();
    range.selectNodeContents(target);
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    document.getElementById('reader-content').dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));
    const tools = document.querySelector('.reader-tools-wrap');
    if (tools && !tools.open) tools.open = true;
    document.getElementById('reader-cite').click();
    return document.getElementById('toast')?.textContent || '';
  }, index);
  const listCount = (tab) => tab.evaluate(() => document.querySelectorAll('#reader-notes-list li').length);
  const toastA = await citeCard(notePage, 0);
  const toastB = await citeCard(tabB, 1);
  await notePage.waitForFunction(() => document.querySelectorAll('#reader-notes-list li').length === 2,
    null, { timeout: 5_000 }).catch(() => {});
  const shared = { stored: (await stored()).length, listA: await listCount(notePage), listB: await listCount(tabB) };
  check('두 탭 저장: 뒤에 저장한 탭이 앞 탭의 메모를 덮어쓰지 않고 양쪽 목록에 함께 보인다',
    shared.stored === 2 && shared.listA === 2 && shared.listB === 2
      && /인용을 저장했습니다/.test(toastA) && /인용을 저장했습니다/.test(toastB),
    JSON.stringify({ shared, toastA, toastB }));
  await notePage.locator('#reader-notes-list li .reader-note-del').first().click();
  await tabB.waitForFunction(() => document.querySelectorAll('#reader-notes-list li').length === 1,
    null, { timeout: 5_000 }).catch(() => {});
  const afterDelete = { stored: (await stored()).length, listA: await listCount(notePage), listB: await listCount(tabB) };
  check('두 탭 삭제: 한 탭에서 지우면 다른 탭 목록에서도 사라지고 남은 메모는 그대로',
    afterDelete.stored === 1 && afterDelete.listA === 1 && afterDelete.listB === 1,
    JSON.stringify(afterDelete));
  await noteCtx.close();
}

// (e) health: 프리로드 실패·워커 중지를 '로딩 중'과 구분해 보인다(frontend-8).
{
  const healthCtx = await freshContext({}, 'health');
  await healthCtx.route((url) => url.pathname === '/api/health', (route) => route.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({
      ...health, model_loaded: false, worker_alive: false,
      model_load_error: 'E2E: 모델 가중치를 찾을 수 없습니다',
    }),
  }));
  const healthPage = await healthCtx.newPage();
  await healthPage.goto(BASE, { waitUntil: 'domcontentloaded' });
  await healthPage.waitForSelector('#health-badges .badge', { timeout: 10_000 });
  const shown = await healthPage.evaluate(() => ({
    badges: [...document.querySelectorAll('#health-badges .badge')].map((b) => b.textContent),
    notice: !document.getElementById('upload-model-notice').hidden,
    noticeError: document.getElementById('upload-model-notice').classList.contains('is-error'),
    noticeText: document.getElementById('upload-model-notice-text').textContent,
  }));
  await healthPage.screenshot({ path: path.join(OUT, 'health-failure.png') });
  check('health: 로드 실패·작업 처리기 중지 배지와 사유가 담긴 업로드 안내',
    shown.badges.includes('모델 로드 실패') && shown.badges.includes('작업 처리기 중지됨')
      && !shown.badges.some((b) => b.includes('로딩 중')) && shown.notice && shown.noticeError
      && shown.noticeText.includes('모델 가중치를 찾을 수 없습니다'), JSON.stringify(shown));
  // 상시 폴링이 같은 응답을 다시 받으면 aria-live 배지 영역과 role=alert 안내를 건드리지 않는다 —
  // 예전에는 매번 비우고 다시 붙여 스크린리더가 같은 배지·경고를 되풀이해 읽었다(frontend-2).
  const repolled = await healthPage.evaluate(async () => {
    const records = [];
    const note = (list) => {
      for (const r of list) records.push(`${r.type}:${r.target.id || r.target.className || r.target.nodeName}`);
    };
    const observer = new MutationObserver(note);
    for (const id of ['health-badges', 'upload-model-notice']) {
      observer.observe(document.getElementById(id),
        { subtree: true, childList: true, characterData: true, attributes: true });
    }
    const { loadHealth } = await import('/assets/js/health.js');
    await loadHealth();
    await loadHealth();
    await new Promise((resolve) => setTimeout(resolve, 50));
    note(observer.takeRecords());
    observer.disconnect();
    return { records: records.slice(0, 8), count: records.length,
      badges: document.querySelectorAll('#health-badges .badge').length };
  });
  check('health: 같은 응답을 다시 받으면 배지·경고 안내를 다시 쓰지 않는다(반복 낭독 없음)',
    repolled.count === 0 && repolled.badges === shown.badges.length, JSON.stringify(repolled));
  await healthCtx.close();
}

// (e2) health: SGLang sidecar의 첫 기동(starting)은 '로딩 중', 준비된 뒤 끊김(unavailable)은
// '엔진 서버 연결 안 됨'이다 — 예전에는 기동 중을 '로드 실패'로, 끊김을 '로딩 중'으로 보였다.
{
  const sidecarCtx = await freshContext({}, 'health-sidecar');
  let providerStatus = 'starting';
  await sidecarCtx.route((url) => url.pathname === '/api/health', (route) => route.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({
      ...health, engine: 'unlimited2', provider: 'sglang', model_loaded: false,
      model_load_error: null, worker_alive: true,
      provider_health: { status: providerStatus, error: 'Unlimited-OCR-2 SGLang is not ready' },
    }),
  }));
  const sidecarPage = await sidecarCtx.newPage();
  const view = () => sidecarPage.evaluate(() => ({
    badges: [...document.querySelectorAll('#health-badges .badge')].map((b) => b.textContent),
    notice: !document.getElementById('upload-model-notice').hidden,
    noticeError: document.getElementById('upload-model-notice').classList.contains('is-error'),
    noticeText: document.getElementById('upload-model-notice-text').textContent,
  }));
  await sidecarPage.goto(BASE, { waitUntil: 'domcontentloaded' });
  await sidecarPage.waitForSelector('#health-badges .badge', { timeout: 10_000 });
  const starting = await view();
  check('health: SGLang 첫 기동은 로드 실패·연결 안 됨이 아니라 로딩 중 안내',
    starting.badges.some((b) => b.includes('로딩 중'))
      && !starting.badges.some((b) => b.includes('로드 실패') || b.includes('연결 안 됨'))
      && starting.notice && !starting.noticeError
      && starting.noticeText.includes('모델을 불러오는 중'), JSON.stringify(starting));
  providerStatus = 'unavailable';
  await sidecarPage.evaluate(async () => { const { loadHealth } = await import('/assets/js/health.js'); await loadHealth(); });
  const lost = await view();
  await sidecarPage.screenshot({ path: path.join(OUT, 'health-sidecar-lost.png') });
  check('health: 준비된 뒤 끊긴 SGLang은 연결 안 됨 배지와 사유가 담긴 업로드 안내(로딩 중 아님)',
    lost.badges.includes('엔진 서버 연결 안 됨') && !lost.badges.some((b) => b.includes('로딩 중'))
      && lost.notice && lost.noticeError
      && lost.noticeText.includes('엔진 서버에 연결할 수 없습니다 (Unlimited-OCR-2 SGLang is not ready)'),
    JSON.stringify(lost));
  await sidecarCtx.close();
}

// (f) SSE 첫 연결이 비-200(프록시 502)이면 기다리지 않고 바로 상태 폴링으로 강등한다(frontend-1).
//     새 PDF를 하나 더 변환하므로 즉시 끝나는 FakeEngine 하네스에서만 돈다(실 모델은 수 분).
if (health.engine === 'fake') {
  const sseCtx = await freshContext({}, 'sse-502', injectedFailure(502, '/events\\b'));
  let uploadedId = '';
  let fakedRunning = false;
  await sseCtx.route((url) => /\/api\/jobs\/[^/]+\/events$/.test(url.pathname), (route) => route.fulfill({
    status: 502, contentType: 'text/plain', body: 'bad gateway (e2e)',
  }));
  await sseCtx.route((url) => /^\/api\/jobs\/[^/]+$/.test(url.pathname), async (route) => {
    const res = await route.fetch();
    const data = await res.json().catch(() => null);
    // 새로 올린 잡의 첫 상세 조회만 '실행 중'으로 보여 실시간 스트림 경로를 강제한다
    // (FakeEngine은 즉시 끝난다). 업로드 응답 id를 기다리면 경합이 생겨 기존 잡이 아닌지로 고른다.
    if (data && route.request().method() === 'GET' && !fakedRunning
        && data.job_id && data.job_id !== jobId) {
      fakedRunning = true;
      uploadedId = data.job_id;
      // 단계는 OCR 전(render)으로 꾸민다. 'ocr'로 꾸미면 라이브 패널이 렌더 완료 신호로 받아
      // pages/page_0001.png를 요청하는데, 실제 서버는 그때 아직 PNG를 쓰는 중일 수 있어
      // 404가 시나리오 오류 게이트에 걸렸다(CI 간헐 실패). 스트림은 단계와 무관하게
      // status만 보고 열린다(jobs.js) — 강등 경로 검증은 그대로다.
      await route.fulfill({ response: res, json: {
        ...data, status: 'running', result: null,
        progress: { phase: 'render', current_page: 0, total_pages: 2 },
      } });
      return;
    }
    await route.fulfill({ response: res });
  });
  const ssePage = await sseCtx.newPage();
  await ssePage.goto(BASE, { waitUntil: 'networkidle' });
  await ssePage.setInputFiles('#file-input', PDF);
  await ssePage.waitForTimeout(300);
  await ssePage.click('#upload-btn');
  const degraded = await ssePage.waitForFunction(
    () => /상태 폴링으로 전환/.test(document.getElementById('stream-pane')?.textContent || ''),
    null, { timeout: 4_000 }).then(() => true).catch(() => false);
  await ssePage.waitForSelector('#result-section:not([hidden])', { timeout: 30_000 }).catch(() => {});
  const finished = await ssePage.evaluate(() => !document.getElementById('result-section').hidden);
  check('SSE 첫 연결 502: 바로 폴링으로 강등해 결과까지 이어진다', degraded && finished && fakedRunning,
    JSON.stringify({ degraded, finished, fakedRunning, uploadedId }));
  await sseCtx.close();
}

// ── 6) 선택 확장: mock-provider 번역 → PDF 다운로드 + 페이지 Q&A ─────────
// mock-full-flow.e2e.mjs가 로컬 번역/OpenAI Responses mock과 FakeEngine을 띄운
// 경우에만 실행한다. 실 API·과금·외부 전송 없이 브라우저의 마지막 제품 경로를 고정.
if (VERIFY_MOCK_LLM) {
  await page.waitForSelector('#translate-btn:not([hidden])');
  await page.click('button[data-tab="reader"]');
  await page.waitForSelector('#reader-translate-btn:not([hidden])');
  let translatePosts = 0;
  let markTranslateStarted;
  let releaseTranslate;
  const translateStarted = new Promise((resolve) => { markTranslateStarted = resolve; });
  const translateGate = new Promise((resolve) => { releaseTranslate = resolve; });
  const translateRoute = async (route) => {
    if (route.request().method() !== 'POST') { await route.continue(); return; }
    translatePosts += 1;
    if (translatePosts === 1) {
      markTranslateStarted();
      await translateGate;
    }
    await route.continue();
  };
  await page.route('**/api/jobs/*/translate', translateRoute);
  // 번역 참고 사항: translate/state가 report.json의 warnings를 함께 준다(p2-w1). 실서버 응답에
  // 문장 하나를 덧붙여 결과 화면의 흐린 접이식 목록을 확인한다(번역이 끝난 state에만).
  const E2E_TRANSLATE_NOTE = 'E2E 참고: 기존 캐시 0건 적중 — 유닛 전량을 새로 번역했습니다';
  const stateRoute = async (route) => {
    const res = await route.fetch();
    const data = await res.json().catch(() => null);
    if (!data || data.status !== 'done') { await route.fulfill({ response: res }); return; }
    const warnings = Array.isArray(data.warnings) ? data.warnings : [];
    await route.fulfill({ response: res, json: { ...data, warnings: [...warnings, E2E_TRANSLATE_NOTE] } });
  };
  await page.route('**/api/jobs/*/translate/state*', stateRoute);
  let available = false;
  const healthRoute = (route) => route.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({ ...health, translate_available: available }),
  });
  await page.route('**/api/health', healthRoute);
  try {
    await page.click('#translate-btn');
    await translateStarted;
    // 실제 health 로더로 프로바이더 false→true 전이를 재현한다. POST를 기다리는
    // 중에도 가용성 갱신이 메인/리더 버튼 잠금을 풀면 중복 번역이 시작될 수 있다.
    await page.evaluate(async () => { const { loadHealth } = await import('/assets/js/health.js'); await loadHealth(); });
    available = true;
    await page.evaluate(async () => { const { loadHealth } = await import('/assets/js/health.js'); await loadHealth(); });
    const pendingControls = await page.evaluate(() => ({
      main: document.getElementById('translate-btn').disabled,
      reader: document.getElementById('reader-translate-btn').disabled,
    }));
    // 강제 pointer 클릭은 Playwright의 disabled 대기만 건너뛴다. 브라우저는 여전히
    // disabled 버튼의 click을 억제해야 한다 — 실제 사용자 입력 경로를 그대로 탄다.
    await page.click('#reader-translate-btn', { force: true });
    await page.click('#translate-btn', { force: true });
    check('mock 번역: health 갱신 중 메인·리더 버튼 잠금 + 중복 POST 차단',
      pendingControls.main && pendingControls.reader && translatePosts === 1,
      `${JSON.stringify(pendingControls)}, posts=${translatePosts}`);
  } finally {
    releaseTranslate();
    await page.unroute('**/api/health', healthRoute);
  }
  await page.waitForFunction(() => {
    const pdf = document.getElementById('dl-pdf');
    const html = document.getElementById('dl-doc-ko');
    const ko = document.getElementById('lang-ko');
    return pdf && !pdf.hidden && html && !html.hidden && ko && !ko.parentElement.hidden;
  }, null, { timeout: 60_000 });
  await page.unroute('**/api/jobs/*/translate', translateRoute);
  check('mock 번역: 번역 완료까지 시작 요청은 한 번', translatePosts === 1, `posts=${translatePosts}`);
  check('mock 번역: 완료 후 한국어 토글', await page.evaluate(() => !document.getElementById('lang-toggle').hidden));
  // 원문 그대로 남은 문단의 개수·사유를 사용자가 볼 수 있어야 한다(서버 report.json →
  // translate/state 병합). 사유별 집계가 도착하면 title에 근거가 들어온다.
  await page.waitForFunction(() => {
    const chip = document.getElementById('translate-summary');
    return chip && !chip.hidden && (chip.title || '').includes('문단');
  }, null, { timeout: 15_000 }).catch(() => {});
  const keptSummary = await page.evaluate(() => {
    const chip = document.getElementById('translate-summary');
    return { hidden: chip.hidden, text: (chip.textContent || '').trim(), title: chip.title || '' };
  });
  check('mock 번역: 원문 유지/건너뜀 요약을 사용자에게 노출',
    !keptSummary.hidden && keptSummary.text.length > 0 && keptSummary.title.includes('문단'),
    JSON.stringify(keptSummary));
  await page.waitForFunction(() => !document.getElementById('translate-warnings')?.hidden,
    null, { timeout: 15_000 }).catch(() => {});
  const translateNotes = await page.evaluate(() => {
    const box = document.getElementById('translate-warnings');
    const visibleBefore = !!box && !box.hidden && box.getBoundingClientRect().height > 0;
    const openBefore = !!box && box.open;
    document.getElementById('translate-warnings-summary')?.click(); // 펼친다
    const items = [...document.querySelectorAll('#translate-warnings-list li')].map((li) => li.textContent);
    return {
      visibleBefore, openBefore, open: !!box && box.open, items,
      summary: document.getElementById('translate-warnings-summary')?.textContent || '',
      color: items.length ? getComputedStyle(document.querySelector('#translate-warnings-list li')).color : '',
      title: document.getElementById('translate-summary')?.title || '',
    };
  });
  check('번역 참고 사항: translate/state warnings가 번역 요약 아래 흐린 접이식 목록으로 보인다',
    translateNotes.visibleBefore && !translateNotes.openBefore && translateNotes.open
      && translateNotes.items.includes(E2E_TRANSLATE_NOTE) && /번역 참고 사항 \d+건/.test(translateNotes.summary)
      && translateNotes.title.includes('번역 참고 사항'),
    JSON.stringify(translateNotes));
  await page.unroute('**/api/jobs/*/translate/state*', stateRoute);
  check('mock 번역: 한국어 HTML 버튼 노출', await page.evaluate(() => {
    const link = document.getElementById('dl-doc-ko');
    return !link.hidden && link.getAttribute('href')?.includes('lang=ko')
      && link.getAttribute('download')?.endsWith('.ko.html');
  }));
  check('mock 번역: 대조 PDF 버튼 노출', await page.evaluate(() => {
    const link = document.getElementById('dl-pdf');
    return !link.hidden && link.textContent.includes('원문·한국어')
      && link.getAttribute('href')?.includes('view=dual');
  }));
  /* 한국어 보기의 일시 503(예열 빌드·내보내기 대기열)은 "번역본 없음"이 아니다 — 진행을
     보이며 Retry-After만큼 기다렸다 다시 묻고, 전역 언어를 원문으로 되돌리지 않는다
     (frontend-9 · gap1-metal-real-e2e-7). 리더(/html)와 레이아웃 탭(/layout) 둘 다 본다. */
  {
    const busyCtx = await freshContext({}, 'ko-503', injectedFailure(503, '/(html|layout)\\?'));
    const busyHits = { html: 0, layout: 0 };
    const busyOnce = (kind) => async (route) => {
      busyHits[kind] += 1;
      if (busyHits[kind] === 1) {
        await route.fulfill({
          status: 503, contentType: 'application/json', headers: { 'Retry-After': '1' },
          body: JSON.stringify({ detail: 'PDF 내보내기 대기열이 가득 찼습니다 — 잠시 후 다시 시도하세요' }),
        });
        return;
      }
      await route.continue();
    };
    await busyCtx.route((url) => url.pathname === `/api/jobs/${jobId}/html`
      && url.searchParams.get('lang') === 'ko', busyOnce('html'));
    await busyCtx.route((url) => url.pathname === `/api/jobs/${jobId}/layout`
      && url.searchParams.get('lang') === 'ko', busyOnce('layout'));
    const busyPage = await busyCtx.newPage();
    await busyPage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
    await busyPage.waitForSelector('#lang-toggle:not([hidden])', { timeout: 20_000 });
    await busyPage.click('#lang-ko');
    const readerWaited = await busyPage.waitForFunction(
      () => /한국어 본문 준비 중… 1초 뒤 다시 시도합니다 \(1\/4\)/
        .test(document.getElementById('reader-content')?.textContent || ''),
      null, { timeout: 10_000 }).then(() => true).catch(() => false);
    await busyPage.waitForSelector('#reader-content .reader-rail-page', { timeout: 20_000 });
    await busyPage.click('button[data-tab="doclayout"]');
    const layoutWaited = await busyPage.waitForFunction(
      () => /한국어 레이아웃 준비 중/.test(document.getElementById('doclayout-body')?.textContent || ''),
      null, { timeout: 10_000 }).then(() => true).catch(() => false);
    await busyPage.waitForSelector('#doclayout-body .layout-canvas', { timeout: 30_000 }).catch(() => {});
    const busyState = await busyPage.evaluate(() => ({
      ko: document.getElementById('lang-ko').getAttribute('aria-pressed'),
      canvas: !!document.querySelector('#doclayout-body .layout-canvas'),
      toast: document.getElementById('toast')?.textContent || '',
    }));
    check('한국어 보기 503: 진행을 보이며 재시도하고 한국어를 유지한다',
      readerWaited && layoutWaited && busyState.ko === 'true' && busyState.canvas
        && !/원문을 표시합니다/.test(busyState.toast) && busyHits.html >= 2 && busyHits.layout >= 2,
      JSON.stringify({ readerWaited, layoutWaited, busyState, busyHits }));
    await busyCtx.close();
  }

  /* 한국어 레일에서 고른 문장은 원문 보기로 바꾸면(레일을 다시 그리면) 선택 문장 도구에서
     사라진다 — 예전에는 옛 선택이 남아 [인용 저장]이 한국어 문장을 '원문' 인용으로 저장했다
     (frontend-7). */
  {
    const langCtx = await freshContext({}, 'lang-switch');
    const langPage = await langCtx.newPage();
    const firstTarget = '#reader-content .reader-rail-page[data-page="1"] .reader-map-card .reader-map-target';
    await langPage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
    await langPage.waitForSelector('#lang-toggle:not([hidden])', { timeout: 20_000 });
    await langPage.click('#lang-ko');
    await langPage.waitForFunction((sel) => /[가-힣]/.test(document.querySelector(sel)?.textContent || ''),
      firstTarget, { timeout: 20_000 });
    const picked = await langPage.evaluate((sel) => {
      const range = document.createRange();
      range.selectNodeContents(document.querySelector(sel));
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      document.getElementById('reader-content').dispatchEvent(new MouseEvent('mouseup', { bubbles: true }));
      return { cite: !document.getElementById('reader-cite').disabled,
        text: document.getElementById('reader-selection').textContent };
    }, firstTarget);
    await langPage.click('#lang-orig');
    await langPage.waitForFunction((sel) => {
      const target = document.querySelector(sel);
      return !!target && !/[가-힣]/.test(target.textContent);
    }, firstTarget, { timeout: 20_000 });
    const afterSwitch = await langPage.evaluate((id) => {
      const tools = document.querySelector('.reader-tools-wrap');
      if (tools) tools.open = true;
      document.getElementById('reader-cite').click(); // 비활성 버튼이면 아무 일도 없다
      return { cite: !document.getElementById('reader-cite').disabled,
        text: document.getElementById('reader-selection').textContent,
        stored: localStorage.getItem(`uocr-reader-notes-${id}`) };
    }, jobId);
    check('언어 전환: 한국어 레일의 선택이 원문 보기 도구에 남지 않고 원문 인용으로 저장되지 않는다',
      picked.cite && /[가-힣]/.test(picked.text) && !afterSwitch.cite
        && /문장을 선택하세요/.test(afterSwitch.text) && afterSwitch.stored === null,
      JSON.stringify({ picked, afterSwitch }));
    await langCtx.close();
  }

  await page.click('#viewer-open');
  await page.waitForSelector('#production-viewer.is-open');
  await page.waitForFunction(() =>
    document.querySelectorAll('#reader-content .reader-map-card').length > 0);
  // 결과 아래 details(번역 참고 사항)가 보이는 잡에서 뷰어(aria-modal)를 열어도 뷰어 밖에 Tab으로
  // 갈 수 있는 요소가 없어야 한다 — 예전에는 그 summary가 inert에서 빠져 포커스가 가려진
  // 배경으로 샜다(frontend-3).
  const outsideTabbables = await page.evaluate(() => {
    const viewer = document.getElementById('production-viewer');
    const notes = document.getElementById('translate-warnings');
    const items = [...document.querySelectorAll('a[href],button,input,select,textarea,summary,[tabindex]')]
      .filter((node) => !viewer.contains(node) && node.tabIndex >= 0 && !node.disabled
        && !node.closest('[inert]') && node.getClientRects().length > 0)
      .map((node) => `${node.tagName}#${node.id}`);
    return { notesVisible: !!notes && !notes.hidden, items };
  });
  check('mock 번역 뷰어: 결과 아래 details가 보여도 뷰어 밖에 Tab 이동 가능한 요소가 없다',
    outsideTabbables.notesVisible && outsideTabbables.items.length === 0, JSON.stringify(outsideTabbables));
  const rail = await page.evaluate(() => {
    // 카드에는 [원문 보기]용 원문도 들어 있다 — 본문 자리(.reader-map-target)만 본다.
    const text = (n) => [...document.querySelectorAll(
      `#reader-content .reader-rail-page[data-page="${n}"] .reader-map-target`)].map((node) => node.innerText).join('\n');
    return { first: text(1), second: text(2),
      image: document.getElementById('reader-image')?.getAttribute('src') || '' };
  });
  check('mock 번역 뷰어: 오른쪽 rail에 번역문 + 왼쪽 원문 고정',
    rail.first.includes(MOCK_TRANSLATION) && !rail.first.includes(SAMPLE_SOURCE) && !rail.image.includes('lang=ko'),
    JSON.stringify(rail));
  // FakeEngine의 2쪽은 이미 한국어라 번역할 문장이 없다 — 원문 그대로 남아야 한다.
  if (health.engine === 'fake') {
    check('mock 번역 뷰어: 이미 한국어인 페이지는 원문 그대로',
      rail.second.includes('본문 텍스트 예시입니다') && !rail.second.includes('모의 번역'), rail.second);
  }
  check('mock 번역 뷰어: source/translation 블록 ID 1:1 (현재 페이지)', await page.evaluate(() => {
    const n = document.getElementById('reader-page')?.value || '1';
    const ids = (selector) => [...document.querySelectorAll(selector)]
      .map((node) => node.dataset.blockId).filter(Boolean).sort();
    const source = ids(`.reader-page[data-page="${n}"] .reader-map-box`);
    const translated = ids(`.reader-rail-page[data-page="${n}"] .reader-map-card`);
    return source.length > 0 && source.length === new Set(source).size
      && translated.length === new Set(translated).size
      && JSON.stringify(source) === JSON.stringify(translated);
  }));
  // 영어 문단을 만나는 곳은 뷰어다 — 요약은 뷰어 툴바에서도 보여야 한다.
  check('mock 번역 뷰어: 원문 유지/건너뜀 요약을 뷰어에서도 노출', await page.evaluate(() => {
    const chip = document.getElementById('viewer-translate-summary');
    return !!chip && !chip.hidden && getComputedStyle(chip).display !== 'none'
      && (chip.textContent || '').trim().length > 0;
  }));
  await page.click('#viewer-close');
  await page.waitForFunction(() => !document.getElementById('production-viewer')?.classList.contains('is-open'));

  const htmlDownloadPromise = page.waitForEvent('download');
  await page.click('#dl-doc-ko');
  const htmlDownload = await htmlDownloadPromise;
  const htmlPath = await htmlDownload.path();
  const htmlText = htmlPath ? readFileSync(htmlPath, 'utf8') : '';
  check('mock 한국어 HTML: 브라우저 다운로드 완료',
    htmlDownload.suggestedFilename().endsWith('.ko.html'));
  check('mock 한국어 HTML: lang·번역문 포함, 번역된 원문은 없음',
    htmlText.includes('<html lang="ko">') && htmlText.includes(MOCK_TRANSLATION)
      && !htmlText.includes(SAMPLE_SOURCE));
  // 내려받은 standalone HTML은 서버 CSP 헤더 없이 디스크에서 열린다 — 파일 안의 meta CSP가
  // 바깥 출처를 막고도 수식(KaTeX·data: 폰트)과 페이지 이미지(data:)는 그대로 그려야 한다.
  if (htmlPath) {
    // download.path()는 확장자 없는 임시 파일이라 file://로 열면 평문으로 보인다 — .html로 남긴다.
    const standalonePath = path.join(OUT, 'standalone.ko.html');
    await htmlDownload.saveAs(standalonePath);
    const fileCtx = await freshContext({}, 'standalone-html',
      [/^console: .*'http:\/\/127\.0\.0\.1:9\/e2e-standalone-beacon\.png' violates .*img-src/]); // 아래 beacon
    const filePage = await fileCtx.newPage();
    const fileHits = [];
    filePage.on('requestfinished', (r) => { if (!/^(file|data):/.test(r.url())) fileHits.push(r.url()); });
    await filePage.addInitScript(() => {
      window.__cspViolations = [];
      document.addEventListener('securitypolicyviolation', (e) => {
        window.__cspViolations.push(`${e.violatedDirective} ${e.blockedURI}`);
      });
    });
    await filePage.goto(pathToFileURL(standalonePath).href, { waitUntil: 'load' });
    const standalone = await filePage.evaluate(async () => {
      const imgs = [...document.images];
      await Promise.all(imgs.map((img) => img.decode().catch(() => {})));
      const before = window.__cspViolations.slice();
      const beacon = new Image();
      beacon.src = 'http://127.0.0.1:9/e2e-standalone-beacon.png';
      document.body.appendChild(beacon);
      await new Promise((resolve) => setTimeout(resolve, 300));
      return {
        csp: document.querySelector('meta[http-equiv="Content-Security-Policy"]')?.content || '',
        referrer: document.querySelector('meta[name="referrer"]')?.content || '',
        katex: document.querySelectorAll('.katex').length,
        math: document.querySelectorAll('.math-inline,.math-display').length,
        imgs: imgs.length,
        loaded: imgs.filter((img) => img.complete && img.naturalWidth > 0).length,
        before,
        after: window.__cspViolations.slice(before.length),
      };
    });
    check('standalone HTML: meta CSP 아래에서도 수식·페이지 이미지를 그대로 그린다',
      /default-src 'none'/.test(standalone.csp) && standalone.referrer === 'no-referrer'
        && standalone.math > 0 && standalone.katex >= standalone.math
        && standalone.imgs > 0 && standalone.loaded === standalone.imgs && standalone.before.length === 0,
      JSON.stringify(standalone));
    check('standalone HTML: 본문에 끼어든 바깥 이미지는 CSP가 막고 요청도 나가지 않는다',
      standalone.after.some((v) => v.startsWith('img-src') && v.includes('e2e-standalone-beacon'))
        && fileHits.length === 0,
      JSON.stringify({ after: standalone.after, fileHits }));
    await fileCtx.close();
  }

  // PDF 생성 리포트: 헤더에는 숫자만 실린다 — 원문 보존 사유·스캔 원문 지움·주의 문장은 같은
  // 빌드의 JSON 리포트(GET /pdf/report, p2-w1)에서 온다. report.py report() 모양 그대로 돌려준다.
  const pdfReportRoute = (route) => route.fulfill({
    status: 200, contentType: 'application/json',
    body: JSON.stringify({
      job_id: jobId, lang: 'ko', format_version: 10, replaced: 9, kept: 4, relocated: 0,
      table_cells_replaced: 0, listing_lines_replaced: 2, raster_blocks_erased: 3,
      specialist_kept: {}, kept_reasons: { listing_line_unaligned: 3, unchanged: 1 }, warning_count: 2,
      warnings: [
        'p1: 블록 2의 원문이 이미지 픽셀이라 지우지 못함 — 번역이 이미지 속 글자와 겹쳐 보일 수 있음',
        'p2: 블록 1의 3줄 교체 생략(원문 줄 위치 정렬 실패) — 그 줄만 원문 보존',
      ],
    }),
  });
  await page.route('**/api/jobs/*/pdf/report*', pdfReportRoute);
  const downloadPromise = page.waitForEvent('download');
  await page.click('#dl-pdf');
  const download = await downloadPromise;
  const downloadedPath = await download.path();
  const first = downloadedPath ? readFileSync(downloadedPath).subarray(0, 5).toString('ascii') : '';
  check('mock PDF: 브라우저 다운로드 완료', download.suggestedFilename().endsWith('.ko.pdf'));
  check('mock PDF: 실제 PDF 바이트', first === '%PDF-');
  // 화면의 리포트는 위에서 고정값으로 바꿨다 — 실제 빌드의 리포트는 서버에 직접 묻는다.
  // 대조 PDF는 한 쪽에 원문과 번역을 나란히 싣는다.
  const pdfText = downloadedPath ? pdfPageText(downloadedPath, 1) : '';
  const realReport = await (await fetch(`${BASE}/api/jobs/${jobId}/pdf/report?lang=ko`)).json();
  check('mock PDF: 번역문이 PDF 본문에 들어간다',
    pdfText.includes(withoutSpaces(MOCK_TRANSLATION)) && pdfText.includes(withoutSpaces(SAMPLE_SOURCE))
      && realReport.replaced > 0,
    `replaced=${realReport.replaced}, kept=${realReport.kept}, text=${pdfText.slice(0, 200)}`);
  check('mock PDF: 생성 리포트 토스트', await page.evaluate(() =>
    (document.getElementById('toast')?.textContent || '').includes('PDF 생성 완료')));
  await page.waitForFunction(() => !document.getElementById('pdf-report')?.hidden,
    null, { timeout: 10_000 }).catch(() => {});
  const pdfReport = await page.evaluate(() => {
    document.getElementById('pdf-report-summary')?.click();
    return {
      hidden: document.getElementById('pdf-report')?.hidden,
      summary: document.getElementById('pdf-report-summary')?.textContent || '',
      items: [...document.querySelectorAll('#pdf-report-list li')].map((li) => li.textContent),
      warn: document.querySelectorAll('#pdf-report-list li.is-warn').length,
      toast: document.getElementById('toast')?.textContent || '',
    };
  });
  check('PDF 생성 리포트: 스캔 원문 지움·줄 정렬 실패 보존·새 주의 문장을 보인다',
    pdfReport.hidden === false && pdfReport.summary.includes('주의 2건') && pdfReport.warn === 2
      && pdfReport.items.some((t) => t.includes('스캔(이미지) 원문 3개 블록'))
      && pdfReport.items.some((t) => t.includes('원문 줄 위치 정렬 실패(그 줄만 원문) 3'))
      && pdfReport.items.some((t) => t.startsWith('1페이지:') && t.includes('이미지 픽셀이라 지우지 못함'))
      && pdfReport.toast.includes('스캔 원문 3개 블록 지움'),
    JSON.stringify(pdfReport));
  // 문서용 — 결과 툴바 아래 번역 참고 사항·PDF 생성 리포트(둘 다 펼친 상태)
  await page.locator('#translate-warnings').scrollIntoViewIfNeeded().catch(() => {});
  await page.screenshot({ path: path.join(OUT, 'result-notes.png') });
  await page.unroute('**/api/jobs/*/pdf/report*', pdfReportRoute);

  await page.click('button[data-tab="qa"]');
  const doc = (await (await fetch(BASE + '/api/jobs/' + jobId)).json()).document_id;
  const policy = BASE + '/api/research/v1/documents/' + doc + '/policy';
  const consent = await fetch(policy, { method: 'PUT', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...(await (await fetch(policy)).json()), external_allowed: true }) });
  check('Grant consent for the mock remote QA provider', consent.ok);
  await page.waitForFunction(() => document.getElementById('qa-provider')?.value === 'openai-responses');
  await page.fill('#qa-input', '이 페이지의 핵심을 알려줘');
  await page.click('#qa-send');
  await page.waitForFunction(() => {
    const replies = [...document.querySelectorAll('#qa-log .qa-msg.assistant:not(.loading):not(.error)')];
    return replies.some((node) => node.textContent.includes('모의 Q&A 응답'));
  }, null, { timeout: 30_000 });
  check('mock Q&A: OpenAI Responses 공급자 선택',
    await page.inputValue('#qa-provider') === 'openai-responses');
  check('mock Q&A: 브라우저 답변 렌더', await page.evaluate(() =>
    document.getElementById('qa-log').innerText.includes('모의 Q&A 응답')));
  await page.screenshot({ path: path.join(OUT, 'mock-translation-qa.png') });
  await page.reload({ waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#job-view:not([hidden]) #qa-log .qa-actions', { state: 'attached', timeout: 20_000 });
  check('mock Q&A: 새로고침해도 문답이 남는다', await page.evaluate(() =>
    document.getElementById('qa-log').textContent.includes('모의 Q&A 응답')));

  // 정렬 API만 일시 장애여도 본문 자체는 /html 폴백으로 읽을 수 있어야 하며,
  // 재시도는 0.8/1.6초 두 번으로 제한되어 빠른 5xx 요청 루프가 생기면 안 된다.
  const failureCtx = await freshContext({}, 'alignment-503', injectedFailure(503, '/(alignment|viewer/pages)\\b'));
  let failedBatchCalls = 0;
  let failedSingleCalls = 0;
  let failureHtmlCalls = 0;
  const failedRequestDetails = [];
  const failedCalls = []; // {at, batch, limit} — 간격/밀도 단정용 (상한 형태)
  const failureStartedAt = Date.now();
  await failureCtx.route('**/*', async (route) => {
    const url = new URL(route.request().url());
    const batchAlignment = url.pathname.endsWith('/viewer/pages')
      && (url.searchParams.get('include') || '').split(',').includes('alignment');
    const singleAlignment = url.pathname.endsWith('/alignment');
    if (url.pathname.endsWith('/html')) failureHtmlCalls += 1;
    if (batchAlignment || singleAlignment) {
      failedRequestDetails.push(`${Date.now() - failureStartedAt}ms ${batchAlignment ? 'batch' : 'single'} ${url.search}`);
      failedCalls.push({
        at: Date.now() - failureStartedAt,
        batch: batchAlignment,
        limit: Number(url.searchParams.get('limit')) || 0,
      });
      if (batchAlignment) failedBatchCalls += 1;
      else failedSingleCalls += 1;
      await route.fulfill({
        status: 503,
        contentType: 'application/json',
        body: JSON.stringify({ detail: 'e2e temporary alignment failure' }),
      });
      return;
    }
    await route.continue();
  });
  const failurePage = await failureCtx.newPage();
  await failurePage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
  await failurePage.waitForSelector('.reader-rail-retry-note', { timeout: 15_000 });
  const fallbackRail = await failurePage.evaluate(() => ({
    note: document.querySelector('.reader-rail-retry-note')?.textContent || '',
    noteRole: document.querySelector('.reader-rail-retry-note')?.getAttribute('role') || '',
    noteLive: document.querySelector('.reader-rail-retry-note')?.getAttribute('aria-live') || '',
    textLen: (document.getElementById('reader-content')?.innerText || '').length,
    pending: document.querySelectorAll('.reader-rail-pending').length,
  }));
  check('정렬 API 일시 장애: 좌표 없이도 본문 rail 즉시 표시',
    fallbackRail.note.includes('본문은 표시했습니다') && fallbackRail.textLen > 100
      && fallbackRail.noteRole === 'status' && fallbackRail.noteLive === 'polite',
    JSON.stringify(fallbackRail));
  await failurePage.waitForTimeout(3_800);
  // 상한 형태로 단정한다 — 이 검사의 목적은 "재시도가 유한하다"(무한 5xx 루프가
  // 없다)이지 정확한 횟수가 아니다. 하이드레이션 트리거가 러너 지터로 2회 겹치면
  // 창(3회 시도)도 2벌이 되므로 상한을 6/12로 둔다. 회귀(스크롤마다 무한 재요청)는
  // 3.8초 안에 수십~수백 회가 되어 이 상한을 확실히 넘는다. 소진 뒤 정지는
  // 아래 quiet window가 본다. 하한 1은 재시도 경로 자체가 사라지는 회귀를 막는다.
  check('정렬 API 일시 장애: bounded backoff — 재시도 횟수가 상한 안',
    failedBatchCalls >= 1 && failedBatchCalls <= 6
      && failedSingleCalls >= 1 && failedSingleCalls <= 12,
    `batch=${failedBatchCalls}, single=${failedSingleCalls}, html=${failureHtmlCalls} | ${failedRequestDetails.join(' | ')}`);
  // 횟수 상한만으로는 "지연 없이 즉시 두 번 재시도"(backoff가 0으로 붕괴)를 잡지 못한다.
  // 간격 자체를 상한/하한 형태로 본다 — 정확 일치는 러너 지터로 깨지므로 쓰지 않는다.
  //  · span(첫 호출 → 마지막 호출)이 0.7초 이상  ⇒ 재시도가 실제로 지연됐다(0.8s 타이머).
  //  · span이 3.5초 이하                         ⇒ 재시도가 유한 시간에 끝났다.
  //  · 가장 붐비는 400ms 창의 호출 수가 상한 이하 ⇒ busy-loop가 아니다. 한 창은 배치 1 +
  //    단건 limit개이고, 하이드레이션 트리거가 겹치면 두 벌이 올 수 있어 3배까지 허용한다.
  const stamps = failedCalls.map((c) => c.at);
  const span = stamps.length > 1 ? stamps[stamps.length - 1] - stamps[0] : 0;
  const batchLimit = Math.max(1, ...failedCalls.map((c) => (c.batch ? c.limit : 0)));
  const burstCap = 3 * (1 + batchLimit);
  const densest = stamps.reduce(
    (max, t) => Math.max(max, stamps.filter((x) => x >= t && x < t + 400).length), 0);
  check('정렬 API 일시 장애: bounded backoff — 재시도 간격이 실제로 벌어진다',
    span >= 700 && span <= 3500 && densest <= burstCap,
    `span=${span}ms, densest(400ms)=${densest}/${burstCap}, calls=${stamps.length}`);
  const callsAtExhaustion = failedBatchCalls + failedSingleCalls;
  await failurePage.waitForTimeout(800);
  check('정렬 API 일시 장애: 재시도 소진 뒤 quiet window 유지',
    failedBatchCalls + failedSingleCalls === callsAtExhaustion,
    `calls=${failedBatchCalls + failedSingleCalls}`);
  await failureCtx.close();

  // transient가 풀리면 flow 안내를 걷고 원문 bbox ↔ 카드 정렬 모드로 복귀한다.
  const recoveryCtx = await freshContext({}, 'alignment-recovery', injectedFailure(503, '/(alignment|viewer/pages)\\b'));
  let recoveryBatchCalls = 0;
  let recoverySingleCalls = 0;
  const recoveryBatchAt = [];
  await recoveryCtx.route('**/*', async (route) => {
    const url = new URL(route.request().url());
    const batchAlignment = url.pathname.endsWith('/viewer/pages')
      && (url.searchParams.get('include') || '').split(',').includes('alignment');
    const singleAlignment = url.pathname.endsWith('/alignment');
    if (batchAlignment) {
      recoveryBatchCalls += 1;
      recoveryBatchAt.push(Date.now());
      if (recoveryBatchCalls === 1) {
        await route.fulfill({ status: 503, contentType: 'application/json', body: '{}' });
        return;
      }
    } else if (singleAlignment && recoveryBatchCalls === 1) {
      recoverySingleCalls += 1;
      await route.fulfill({ status: 503, contentType: 'application/json', body: '{}' });
      return;
    }
    await route.continue();
  });
  // 안내는 중복 최초 배치가 곧바로 성공하면 수십 ms만 산다(아래 gap 주석) — 그 사이에
  // waitForSelector가 폴링하지 못하면 15초 타임아웃으로 떨어졌다(CI 간헐 실패). 지금
  // 보이는지 대신 "한 번이라도 붙었는지"를 페이지 스크립트보다 먼저 심은 관찰자로 기록한다.
  await recoveryCtx.addInitScript(() => {
    window.__retryNoteSeen = false;
    new MutationObserver((records) => {
      if (window.__retryNoteSeen) return;
      for (const record of records) {
        for (const node of record.addedNodes) {
          if (node.nodeType === 1 && (node.matches('.reader-rail-retry-note')
            || node.querySelector('.reader-rail-retry-note'))) {
            window.__retryNoteSeen = true;
            return;
          }
        }
      }
    }).observe(document, { childList: true, subtree: true });
  });
  const recoveryPage = await recoveryCtx.newPage();
  await recoveryPage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
  await recoveryPage.waitForFunction(() => window.__retryNoteSeen === true, null, { timeout: 15_000 });
  await recoveryPage.waitForSelector('.reader-map-card', { timeout: 15_000 });
  const recovered = await recoveryPage.evaluate(() => ({
    noteSeen: window.__retryNoteSeen === true,
    note: !!document.querySelector('.reader-rail-retry-note'),
    cards: document.querySelectorAll('.reader-rail-page[data-page="1"] .reader-map-card').length,
    boxes: document.querySelectorAll('.reader-page[data-page="1"] .reader-map-box').length,
  }));
  // 여기서 보는 계약은 "503 한 번 뒤 재시도가 성공하면 안내를 걷고 정렬 모드로
  // 돌아온다"이다. 재시도 간격 단정은 넣지 않는다 — 하이드레이션 트리거가 겹치면
  // 2번째 배치가 backoff가 아니라 중복 최초 요청일 수 있어 간격이 20ms로도 잡힌다
  // (실측). 무한 루프 방지는 위 bounded backoff·quiet window가 담당하고,
  // 여기서는 호출 수 상한만 함께 본다. 간격은 진단용으로 detail에만 남긴다.
  const recoveryGap = recoveryBatchAt.length > 1 ? recoveryBatchAt[1] - recoveryBatchAt[0] : -1;
  check('정렬 API 일시 장애: 재시도에서 정렬 카드·bbox로 회복',
    recovered.noteSeen && !recovered.note && recovered.cards > 0 && recovered.cards === recovered.boxes
      && recoveryBatchCalls >= 2 && recoveryBatchCalls <= 4 && recoverySingleCalls >= 1,
    `${JSON.stringify(recovered)}, batch=${recoveryBatchCalls}, single=${recoverySingleCalls}, gap=${recoveryGap}ms`);
  await recoveryCtx.close();

  /* 429(상한 초과) 잠금은 잡이 아니라 클라이언트 단위다 — 잡을 바꿔도 서버는 계속
     429를 준다. 그런데 잡 전환은 번역 버튼을 되살렸다: 눌리기만 하고 요청은 나가지
     않는 버튼. 표시 상태가 잠금과 일치하는지 본다. (mock 하네스에서만 — 새 잡을
     하나 더 변환해야 잡 전환 경로를 탈 수 있다.) */
  const lockCtx = await freshContext({}, 'translate-429', injectedFailure(429, '/translate\\b'));
  let lockTranslatePosts = 0;
  await lockCtx.route('**/*', async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (request.method() === 'POST' && url.pathname.endsWith('/translate')) {
      lockTranslatePosts += 1;
      await route.fulfill({
        status: 429,
        contentType: 'application/json',
        headers: { 'Retry-After': '30' },
        body: JSON.stringify({ detail: '요청이 너무 잦습니다 — 잠시 후 다시 시도하세요' }),
      });
      return;
    }
    await route.continue();
  });
  const lockPage = await lockCtx.newPage();
  await lockPage.goto(BASE, { waitUntil: 'networkidle' });
  await lockPage.setInputFiles('#file-input', PDF);
  await lockPage.waitForTimeout(300);
  await lockPage.click('#upload-btn');
  await lockPage.waitForSelector('#translate-btn:not([hidden])', { timeout: 120_000 });
  const lockedHash = await lockPage.evaluate(() => location.hash);
  await lockPage.click('#translate-btn');
  await lockPage.waitForFunction(
    () => (document.getElementById('toast')?.textContent || '').includes('30초 후'),
    null, { timeout: 15_000 });
  const lockedAfter429 = await lockPage.evaluate(
    () => document.getElementById('translate-btn').disabled);
  // 다른 잡(이미 번역된 잡)으로 갔다가 돌아온다 — 해시 전환 = openJob 경로(새로고침 아님)
  await lockPage.evaluate((h) => { location.hash = h; }, jobHash);
  await lockPage.waitForSelector('#lang-toggle:not([hidden])', { timeout: 20_000 });
  await lockPage.evaluate((h) => { location.hash = h; }, lockedHash);
  await lockPage.waitForSelector('#translate-btn:not([hidden])', { timeout: 20_000 });
  await lockPage.waitForTimeout(500);
  const lockedAfterSwitch = await lockPage.evaluate(() => ({
    disabled: document.getElementById('translate-btn').disabled,
    readerCta: document.getElementById('reader-translate-btn').disabled,
  }));
  check('429 잠금: 잡을 바꿨다 돌아와도 번역 버튼이 잠금과 같은 상태로 남는다',
    lockedAfter429 === true && lockedAfterSwitch.disabled === true
      && lockedAfterSwitch.readerCta === true && lockTranslatePosts === 1,
    `after429=${lockedAfter429}, ${JSON.stringify(lockedAfterSwitch)}, posts=${lockTranslatePosts}`);
  await lockCtx.close();
}

/* 개별(sync off) 모드에서 레일만 굴릴 때 좌측 스테이지의 bbox 오버레이가 무제한
   쌓이지 않는가. 정렬 캐시가 비어 있는 새 세션에서만 드러나므로 별도 컨텍스트로 본다.
   좌측 면은 1쪽에 세워 두고 레일만 문서 끝까지 보낸다 — 뒤늦게 도착하는 먼 페이지
   정렬이 좌측 keep 창(±6) 밖까지 버튼을 붙이면, 좌측이 움직이지 않는 동안에는
   걷어내는 경로(hydrateReaderPages)가 돌지 않아 그대로 누적된다(Tab 순환·히트 테스트 저하). */
if (layoutCap !== 'figure_only') {
  const railCtx = await freshContext({}, 'rail-sync-off');
  const railPage = await railCtx.newPage();
  await railPage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
  await railPage.waitForSelector('#reader-content .reader-map-card', { timeout: 20_000 });
  await railPage.$eval('#reader-content', (rail) => {
    rail.style.flex = '0 0 180px';
    rail.style.height = '180px';
    rail.style.minHeight = '0';
  });
  await railPage.click('#reader-sync'); // 개별 모드 — 좌측 면은 이제 따라오지 않는다
  await railPage.waitForTimeout(200);
  for (let step = 1; step <= 4; step += 1) {
    // 문서 끝까지 나눠 굴린다 — 스크롤마다 새 정렬 창이 도착한다.
    await railPage.$eval('#reader-content', (rail, ratio) => {
      rail.scrollTop = Math.round((rail.scrollHeight - rail.clientHeight) * ratio);
    }, step / 4);
    await railPage.waitForTimeout(700);
  }
  const railGrowth = await railPage.evaluate(() => {
    const current = Number(document.getElementById('reader-page')?.value) || 1;
    const stage = [...document.querySelectorAll('#reader-page-stage .reader-page[data-page]')];
    const railSections = [...document.querySelectorAll('#reader-content .reader-rail-page[data-page]')];
    const boxPages = stage
      .filter((section) => section.querySelector('.reader-map-box'))
      .map((section) => Number(section.dataset.page));
    return {
      current,
      total: stage.length,
      pending: railSections
        .filter((section) => section.querySelector('.reader-rail-pending'))
        .map((section) => Number(section.dataset.page)),
      filled: railSections
        .filter((section) => !section.querySelector('.reader-rail-pending'))
        .map((section) => Number(section.dataset.page)),
      boxes: document.querySelectorAll('#reader-page-stage .reader-map-box').length,
      boxPages,
      outside: boxPages.filter((n) => Math.abs(n - current) > 6),
    };
  });
  // 좌측 면은 1쪽에 멈춰 있으므로 좌측 하이드레이션 창은 문서 앞부분만 덮는다.
  // 레일이 스스로 창을 로드하지 않으면 뒷부분은 영원히 '불러오는 중…'으로 남는다.
  check('개별 모드 레일 스크롤: 좌측이 멈춰 있어도 레일이 스스로 문서 끝까지 로드한다',
    railGrowth.current === 1 && railGrowth.pending.length === 0
      && railGrowth.filled.includes(railGrowth.total),
    JSON.stringify({ current: railGrowth.current, total: railGrowth.total, pending: railGrowth.pending }));
  check('개별 모드 레일 스크롤: 좌측 면이 멈춰 있어도 bbox 오버레이가 keep 창 안에만 남는다',
    railGrowth.current === 1 && railGrowth.outside.length === 0,
    `total=${railGrowth.total}, boxes=${railGrowth.boxes}, pages=[${railGrowth.boxPages}]`);
  await railCtx.close();
}

/* 본문에서 찾기 — 휴대전화 폭에서는 본문이 원문 면 아래에 쌓이고, 넓은 화면에서는 본문 칸이 창
   아래까지 이어진다. 아직 그리지 않은 마지막 쪽의 결과로 옮긴 뒤, 본문보다 짧은 좌표 카드가 늦게 와
   결과가 칸의 아래쪽으로 밀려도 결과와 찾기 줄이 화면에 남는가. */
{
  const html = await (await fetch(`${BASE}/api/jobs/${jobHash.replace(/^#/, '')}/html`)).text();
  const lastPage = html.split('<section class="doc-page"').at(-1);
  const query = (lastPage.match(/<h\d[^>]*>([^<&]+)</)?.[1] || '').trim();
  for (const [where, options] of query ? [
    ['휴대전화', { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true }],
    ['넓은', { viewport: { width: 1366, height: 768 } }],
  ] : []) {
    const findCtx = await freshContext(options, `reader-find-${options.viewport.width}`);
    const findPage = await findCtx.newPage();
    await findPage.route(/\/alignment|\/viewer\/pages/, async (route) => {
      await new Promise((resolve) => setTimeout(resolve, 600));
      await route.fallback();
    });
    await findPage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
    await findPage.waitForSelector('#reader-content .reader-rail-page', { timeout: 20_000 });
    await findPage.fill('#reader-find-input', query.toUpperCase());
    await findPage.press('#reader-find-input', 'Shift+Enter');
    if ((await findPage.textContent('#reader-find-status')).startsWith('1 / ')) {
      await findPage.press('#reader-find-input', 'Shift+Enter'); // 처음에서 거꾸로 돌면 마지막 결과
    }
    await findPage.waitForTimeout(2_500);
    const found = await findPage.evaluate(() => {
      const [hit] = CSS.highlights.get('reader-find-current') || [];
      if (!hit) return { status: document.getElementById('reader-find-status').textContent };
      const range = document.createRange();
      range.setStart(hit.startContainer, hit.startOffset);
      range.setEnd(hit.endContainer, hit.endOffset);
      const inside = (rect) => rect.top >= 0 && rect.bottom <= innerHeight;
      return {
        status: document.getElementById('reader-find-status').textContent,
        text: range.toString(),
        page: Number(hit.startContainer.parentElement.closest('.reader-rail-page').dataset.page),
        total: document.querySelectorAll('.reader-rail-page').length,
        hitVisible: inside(range.getBoundingClientRect()),
        fieldVisible: inside(document.getElementById('reader-find-input').getBoundingClientRect()),
      };
    });
    check(`본문에서 찾기: 마지막 쪽의 결과와 찾기 줄이 ${where} 화면에 함께 보인다`,
      found.text?.toUpperCase() === query.toUpperCase() && found.page === found.total
        && found.hitVisible && found.fieldVisible, JSON.stringify(found));
    if (options.isMobile) {
      // 카드가 오기 전에 사용자가 위로 올라갔으면, 카드가 와도 화면을 되돌리지 않는다
      const latePage = await findCtx.newPage();
      let release;
      const cards = new Promise((resolve) => { release = resolve; });
      await latePage.route(/\/alignment|\/viewer\/pages/, async (route) => { await cards; await route.fallback(); });
      await latePage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
      await latePage.waitForSelector('#reader-content .reader-rail-page[data-mode]', { timeout: 20_000 });
      await latePage.fill('#reader-find-input', query);
      await latePage.waitForTimeout(1_500);
      const jumped = await latePage.evaluate(() => scrollY);
      const field = await latePage.locator('#reader-find-input').boundingBox();
      await latePage.mouse.move(field.x + 20, field.y + 10);
      await latePage.mouse.wheel(0, -500);
      await latePage.waitForTimeout(500);
      const left = await latePage.evaluate(() => scrollY);
      release();
      await latePage.waitForSelector('#reader-content .reader-map-card', { timeout: 20_000 });
      await latePage.waitForTimeout(1_000);
      const after = await latePage.evaluate(() => scrollY);
      check('본문에서 찾기: 사용자가 옮긴 화면을 늦게 온 카드가 되돌리지 않는다',
        jumped - left > 300 && Math.abs(after - left) < 100, [jumped, left, after].map(Math.round).join(' → '));
    }
    await findCtx.close();
  }
}

/* 레일 흐름형 본문(정렬 좌표 없이 /html로 그린 본문)의 그림은 뒤늦게 로드되며
   섹션 높이를 바꾼다. 연동 모드는 원문 면 눈높이가 되잡아 주지만 개별 모드에는
   기준이 없어 읽던 문단이 그림 높이만큼 아래로 밀린다 — 마지막 레일 앵커로 되돌린다.
   정렬 API를 계속 503으로 막아 흐름형 본문을 강제하고, 본문 그림만 늦게 준다. */
{
  const jobId = jobHash.replace(/^#/, '');
  let pagePng = null;
  try {
    const res = await fetch(`${BASE}/api/jobs/${jobId}/page/1`);
    if (res.ok) pagePng = Buffer.from(await res.arrayBuffer()); // 실제 페이지 PNG = 충분히 큰 그림
  } catch { /* 아래에서 건너뛴다 */ }
  const lateCtx = await freshContext({}, 'late-images', injectedFailure(503, '/(alignment|viewer/pages)\\b'));
  await lateCtx.route('**/*', async (route) => {
    const url = new URL(route.request().url());
    const alignment = url.pathname.endsWith('/alignment')
      || (url.pathname.endsWith('/viewer/pages')
        && (url.searchParams.get('include') || '').split(',').includes('alignment'));
    if (alignment) {
      await route.fulfill({ status: 503, contentType: 'application/json', body: '{}' });
      return;
    }
    if (pagePng && url.pathname.includes('/files/images/')) {
      await new Promise((resolve) => setTimeout(resolve, 2_500)); // 본문 렌더보다 늦게 도착
      await route.fulfill({ status: 200, contentType: 'image/png', body: pagePng });
      return;
    }
    await route.continue();
  });
  const latePage = await lateCtx.newPage();
  const railFocus = () => latePage.evaluate(() => {
    const rail = document.getElementById('reader-content');
    const y = rail.scrollTop + rail.clientHeight * 0.28;
    const origin = rail.getBoundingClientRect().top - rail.scrollTop;
    let found = null;
    for (const section of rail.querySelectorAll('.reader-rail-page')) {
      const top = section.getBoundingClientRect().top - origin;
      if (top <= y) found = { page: Number(section.dataset.page), top: Math.round(top), offset: Math.round(y - top) };
    }
    return { ...found, scrollTop: rail.scrollTop, height: rail.scrollHeight };
  });
  await latePage.goto(`${BASE}/${jobHash}`, { waitUntil: 'domcontentloaded' });
  await latePage.waitForSelector('.reader-rail-retry-note', { timeout: 20_000 });
  await latePage.$eval('#reader-content', (rail) => {
    rail.style.flex = '0 0 180px';
    rail.style.height = '180px';
    rail.style.minHeight = '0';
  });
  await latePage.click('#reader-sync'); // 개별 모드
  await latePage.$eval('#reader-content', (rail) => {
    rail.scrollTop = Math.round((rail.scrollHeight - rail.clientHeight) * 0.8);
  });
  await latePage.waitForTimeout(400);
  const beforeLate = await railFocus();
  const loaded = await latePage.waitForFunction(() =>
    [...document.querySelectorAll('#reader-content img')].some((i) => i.complete && i.naturalHeight > 0),
  null, { timeout: 20_000 }).then(() => true).catch(() => false);
  await latePage.waitForTimeout(500);
  const afterLate = await railFocus();
  // 그림이 위쪽에서 자라난 경우에만(밴드 top이 내려간 경우) 밀림을 볼 수 있다.
  const grewAbove = loaded && afterLate.top > beforeLate.top + 8;
  check('개별 모드: 레일 본문 그림이 늦게 로드돼도 읽던 자리가 밀리지 않는다',
    !grewAbove || (afterLate.page === beforeLate.page
      && Math.abs(afterLate.offset - beforeLate.offset) <= 24),
    `loaded=${loaded}, grewAbove=${grewAbove}, ${JSON.stringify(beforeLate)} → ${JSON.stringify(afterLate)}`);
  await lateCtx.close();
}

check('프로덕션 뷰어 포함 콘솔 에러/미처리 예외/HTTP 4xx·5xx 없음',
  errors.length === 0, errors.slice(0, 5).join(' | '));
check('시나리오 컨텍스트: 미처리 예외·콘솔 에러·의도하지 않은 HTTP 오류 없음',
  contextErrors.length === 0, contextErrors.slice(0, 5).join(' | '));
await browser.close();

console.log(failures.length ? `\n${failures.length}개 실패` : '\n전부 통과');
process.exit(failures.length ? 1 : 0);
