import { ICON, KATEX_MAX_TEX_CHARS, THEME_KEY, katexOptions } from './constants.js';
import {
  RETRY_AFTER_FALLBACK_S, RETRY_AFTER_MAX_S, clampTexSizes, imageSrcAllowed, katexStyleOversized,
} from './core.js';
import { el, state } from './state.js';

/* ============================ Utilities ============================ */

export function h(tag, attrs, ...children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const key of Object.keys(attrs)) {
      const val = attrs[key];
      if (val == null || val === false) continue;
      if (key === 'class') node.className = val;
      else if (key === 'text') node.textContent = val;
      else if (key === 'html') node.innerHTML = val; // only used with trusted literal SVG strings
      else node.setAttribute(key, val === true ? '' : val);
    }
  }
  for (const child of children) {
    if (child == null || child === false) continue;
    node.appendChild(typeof child === 'string' ? document.createTextNode(child) : child);
  }
  return node;
}

export function safeParse(text) {
  try { return JSON.parse(text); } catch (_) { return null; }
}

export function localGet(key) {
  try { return localStorage.getItem(key); } catch (_) { return null; }
}
export function localSet(key, val) {
  try { localStorage.setItem(key, val); } catch (_) { /* ignore */ }
}
export function localRemove(key) {
  try { localStorage.removeItem(key); } catch (_) { /* ignore */ }
}

export function isTerminal(status) {
  return status === 'done' || status === 'error' || status === 'canceled';
}

export function showToast(message, kind) {
  el.toast.textContent = message;
  el.toast.className = 'toast' + (kind ? ' ' + kind : '');
  el.toast.hidden = false;
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => { el.toast.hidden = true; }, 3600);
}

// 429 뒤 재시도 가능 시각까지 버튼을 잠근다 — 사용자가 연타로 상한을 더 악화시키지
// 않게. atKey에 만료 시각을 남겨, 다른 경로(폼 submit·재렌더로 복구된 버튼)에서도
// 요청 자체를 막을 수 있게 한다.
export function lockRetry(atKey, timerKey, seconds, buttons, onRelease) {
  const wait = Math.max(1, Math.min(Number(seconds) || RETRY_AFTER_FALLBACK_S, RETRY_AFTER_MAX_S));
  const targets = buttons.filter(Boolean);
  state[atKey] = Date.now() + wait * 1000;
  clearTimeout(state[timerKey]);
  for (const b of targets) b.disabled = true;
  state[timerKey] = setTimeout(() => {
    state[timerKey] = 0;
    state[atKey] = 0;
    for (const b of targets) b.disabled = false;
    // 해제 시점의 다른 비활성 사유(프로바이더 미설정·질문 전송 중)를 다시 입힌다.
    if (typeof onRelease === 'function') onRelease();
  }, wait * 1000);
}

// 잠금이 아직 유효하면 남은 초, 아니면 0.
export function retryLockRemaining(atKey) {
  const until = Number(state[atKey]) || 0;
  const left = until - Date.now();
  return left > 0 ? Math.ceil(left / 1000) : 0;
}

// 잠금이 살아 있는 동안 버튼을 다시 비활성으로 되돌린다 (순수 — tests/에서 검증).
// 잠금은 잡이 아니라 클라이언트(IP) 단위라 잡을 바꿔도 유효한데, 잡 전환·재렌더는
// 버튼을 되살린다 — 그대로 두면 눌리기만 하고 요청은 나가지 않는 버튼이 된다.
export function applyRetryLock(remainingSeconds, buttons) {
  if (!(Number(remainingSeconds) > 0)) return false;
  for (const b of buttons || []) { if (b) b.disabled = true; }
  return true;
}

/* ============================ Theme ============================ */

export function resolvedTheme() {
  return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
}

export function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  const label = theme === 'dark' ? '라이트 모드로 전환' : '다크 모드로 전환';
  el.themeToggle.innerHTML = theme === 'dark' ? ICON.sun : ICON.moon;
  el.themeToggle.setAttribute('aria-label', label);
  el.themeToggle.title = label;
}

export function setupTheme() {
  applyTheme(resolvedTheme()); // sync icon with the value set by the inline bootstrap
  el.themeToggle.addEventListener('click', () => {
    const next = resolvedTheme() === 'dark' ? 'light' : 'dark';
    applyTheme(next);
    localSet(THEME_KEY, next);
  });
  try {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    mq.addEventListener('change', (e) => {
      const stored = localGet(THEME_KEY);
      if (stored !== 'light' && stored !== 'dark') applyTheme(e.matches ? 'dark' : 'light');
    });
  } catch (_) { /* ignore */ }
}

// 누르고 있는 Enter는 버튼을 한 번만 누른다. 브라우저는 반복 keydown마다 그때 포커스가 있는 버튼을
// 누르는데, 화면은 누른 뒤 포커스를 다음 버튼으로 옮긴다 — 번역 시작과 취소가 서로를 되풀이해
// 유료 요청을 보내고, 두 번 눌러야 하는 삭제 확인도 그대로 지나갔다. 앱의 키 처리보다 먼저
// 보도록 캡처 단계에서 막는다. 입력란의 반복 입력은 그대로 둔다.
export function setupHeldEnterGuard() {
  document.addEventListener('keydown', (ev) => {
    if (ev.key !== 'Enter' || !ev.repeat) return;
    if (!ev.target.closest || !ev.target.closest('button,a[href],summary,[role="button"]')) return;
    ev.preventDefault();
    ev.stopPropagation();
  }, true);
}

/* ── KaTeX 타이포셋 (로컬 벤더 — vendor/katex) ────────────────────────── */
// 수식 하나를 조판한다 — 앱의 모든 KaTeX 조판(typesetMath·reader.mathTextNodes)이 이 함수를
// 거친다. TeX는 업로드 PDF에서 온 신뢰할 수 없는 입력이다: KaTeX maxSize는 양수 크기만 묶어
// \raisebox{-4000em}{x} 하나로 미리보기·리더가 수만 px로 늘어났다(frontend-4). 크기 인자를
// 먼저 묶고(clampTexSizes), 매크로로 만든 크기처럼 그래도 거대한 결과는 원문 TeX 글자로 둔다.
// 반환: true = 끝(조판했거나 원문으로 되돌림), false = KaTeX 없음·예외(원문 유지, 다시 시도 가능).
// KATEX_MAX_TEX_CHARS보다 긴 TeX는 조판하지 않는다 — KaTeX 조판이 긴 입력에 초선형이라
// 적대적 PDF의 거대 수식 스팬 하나가 화면을 수 초 멈췄다(delta-api-frontend-infra-1).
export function renderMath(target, tex, display) {
  if (!window.katex || !target) return false;
  if (String(tex == null ? '' : tex).length > KATEX_MAX_TEX_CHARS) {
    target.textContent = tex;
    target.dataset.mathFallback = 'too-long';
    target.setAttribute('title', '수식이 너무 길어 원문 TeX로 보여 줍니다');
    return true;
  }
  try {
    window.katex.render(clampTexSizes(tex), target, katexOptions(display));
  } catch (_) {
    target.textContent = tex; // 렌더 불가 tex는 원문 유지
    return false;
  }
  if (mathOversized(target)) {
    target.textContent = tex;
    target.dataset.mathFallback = 'oversized';
    target.setAttribute('title', '수식이 표시 크기 한도를 넘어 원문 TeX로 보여 줍니다');
  }
  return true;
}

function mathOversized(root) {
  for (const node of root.querySelectorAll('[style]')) {
    if (katexStyleOversized(node.getAttribute('style'))) return true;
  }
  return false;
}

// 서버 렌더러(render.py)가 tex를 이스케이프해 .math-inline/.math-display로
// 내보낸다. KaTeX 미로드(자산 누락 등) 시에는 raw LaTeX 텍스트가 그대로
// 보이는 그레이스풀 폴백.
export function typesetMath(root) {
  if (!window.katex || !root) return;
  // root 자신이 수식 블록일 수 있다 (증분 프리뷰는 최상위 노드 단위로 붙인다)
  const targets = root.matches && root.matches('.math-inline, .math-display')
    ? [root, ...root.querySelectorAll('.math-inline, .math-display')]
    : root.querySelectorAll('.math-inline, .math-display');
  targets.forEach((elm) => {
    if (elm.dataset.mathDone) return;
    if (renderMath(elm, elm.textContent, elm.classList.contains('math-display'))) {
      elm.dataset.mathDone = '1';
    }
  });
}

/* ── 서버 렌더 HTML 주입 (외부 이미지 차단 + 지연 로딩) ─────────────────── */
// 서버 조각(/html·/render-preview·/layout)은 텍스트를 이스케이프해 오지만 마크다운 이미지의
// src는 그대로다 — 문서에 숨은 ![](https://tracker…)가 여는 순간 제3자·LAN 요청이 된다
// (frontend-3). <template>로 먼저 파싱하면(inert — 아무것도 요청하지 않는다) 붙이기 전에
// 고칠 수 있다. index.html의 CSP(img-src 'self' data: blob:)가 최후 방어다.
function blockedImageLabel(img, origin) {
  let host = '';
  try { host = new URL(img.getAttribute('src'), `${origin}/`).host; } catch (_) { /* 깨진 주소 */ }
  const alt = (img.getAttribute('alt') || '').trim();
  return h('span', {
    class: 'blocked-image',
    title: host ? `외부 이미지를 불러오지 않았습니다: ${host}` : '외부 이미지를 불러오지 않았습니다',
    text: alt ? `[외부 이미지 차단됨: ${alt}]` : '[외부 이미지 차단됨]',
  });
}

function srcsetAllowed(value, origin) {
  return String(value || '').split(',')
    .map((part) => part.trim().split(/\s+/)[0])
    .every((url) => imageSrcAllowed(url, origin));
}

// options.lazyImages: 긴 문서의 페이지 PNG를 한꺼번에 받지 않게 loading=lazy를 붙인다.
export function sanitizeImageSources(root, options = {}) {
  const origin = typeof location !== 'undefined' ? location.origin : '';
  for (const img of root.querySelectorAll('img')) {
    if (!imageSrcAllowed(img.getAttribute('src'), origin)) {
      img.replaceWith(blockedImageLabel(img, origin));
      continue;
    }
    if (img.hasAttribute('srcset') && !srcsetAllowed(img.getAttribute('srcset'), origin)) {
      img.removeAttribute('srcset');
    }
    if (options.lazyImages) {
      img.setAttribute('loading', 'lazy');
      img.setAttribute('decoding', 'async');
    }
  }
  // 다른 미디어 요소의 주소 속성 — 마크다운 렌더러는 만들지 않지만 방어적으로 같은 규칙.
  for (const node of root.querySelectorAll('source, video, audio, image, input')) {
    for (const name of ['src', 'poster', 'href', 'xlink:href']) {
      if (node.hasAttribute(name) && !imageSrcAllowed(node.getAttribute(name), origin)) {
        node.removeAttribute(name);
      }
    }
    if (node.hasAttribute('srcset') && !srcsetAllowed(node.getAttribute('srcset'), origin)) {
      node.removeAttribute('srcset');
    }
  }
}

export function trustedHtmlFragment(html, options) {
  const tpl = document.createElement('template');
  tpl.innerHTML = html;
  sanitizeImageSources(tpl.content, options);
  return tpl.content;
}

// Trusted server-rendered fragment를 컨테이너에 넣는다 — 외부 이미지는 붙이기 전에 막는다.
export function setTrustedHtml(container, html, options) {
  container.textContent = '';
  container.appendChild(trustedHtmlFragment(html, options));
}

export function parseEventData(e) {
  if (!e || e.data == null) return null; // connection errors have no data
  return safeParse(e.data);
}

export function setDownload(anchor, url, downloadName) {
  if (url) {
    anchor.href = url;
    anchor.setAttribute('download', downloadName);
    anchor.classList.remove('disabled');
    anchor.removeAttribute('aria-disabled');
  } else {
    anchor.removeAttribute('href');
    anchor.classList.add('disabled');
    anchor.setAttribute('aria-disabled', 'true');
  }
}

// 클립보드 복사 — navigator.clipboard는 secure context(HTTPS·localhost) 전용이라
// http://IP 접속(VPN 배포 기본)에서는 사용자 제스처 하의 execCommand 경로로 폴백한다.
// 성공 여부를 돌려준다(호출부가 실패를 사용자에게 알린다).
export async function copyTextToClipboard(text) {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch (_) { /* 권한 거부 등 — 아래 폴백 */ }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return !!ok;
  } catch (_) {
    return false;
  }
}

// 텍스트를 파일로 내려받는다 (Blob URL — 서버 왕복 없음).
export function downloadTextFile(filename, text, type = 'text/markdown;charset=utf-8') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.hidden = true;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export function nowMs() {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}
