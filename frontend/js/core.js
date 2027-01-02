import {
  KATEX_MAX_BOX_EM, KATEX_MAX_SIZE_EM, PHASE_LABELS, STATUS_LABELS, READER_FOCUS_RATIO,
  READER_KEEP_RADIUS, READER_NOTE_MAX_CHARS, READER_NOTES_MAX,
} from './constants.js';

/* ============================================================================
 * Pure live-stream core — exported for frontend/tests/, no DOM access.
 * ========================================================================== */

export const PAGE_MARKER = '<PAGE>';
// literals whose partial prefix at a chunk boundary must be held back
export const MARKER_LITERALS = ['<PAGE>', '<|ref|>', '<|/ref|>', '<|det|>', '<|/det|>', '<|grounding|>'];
const MARKER_PREFIX_MAX = Math.max(...MARKER_LITERALS.map((mk) => mk.length)) - 1;
// 모델이 구조를 표시하는 제어 태그. 다른 <|…|>(<|im_start|> 등)는 LLM 논문·매뉴얼이 설명하는
// 본문이라 결과에 남는다 — 저장되는 결과의 규칙(backend/app/pipeline/layout.py CONTROL_TAG)과 같다.
const CONTROL_TAG = /<\|(?:\/?ref|\/?det|grounding)\|>/g;
export const IMAGE_BLOCK = '> 🖼 그림 감지됨';
// noise labels dropped from the reading-view preview
export const DROP_LABELS = new Set(['page_number', 'header', 'footer', 'footnote']);
// 제목 블록이라도 한 줄 제목으로 만들지 않는 내용 — 이미 `#`이 붙었거나 디스플레이 수식·표·코드.
// 저장되는 결과의 규칙(backend/app/engine/postprocess.py _heading)과 같다.
const HEADING_MARK = /^#{1,6}(?:\s|$)/;
const NOT_HEADING = /\$\$|\\\[|<table\b|^(?:```|~~~)/im;

export function normalizeLabel(label) {
  return String(label || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
}

export function scanQuads(payload) {
  const nums = String(payload).match(/\d+/g);
  if (!nums) return [];
  const quads = [];
  for (let i = 0; i + 3 < nums.length; i += 4) {
    quads.push([Number(nums[i]), Number(nums[i + 1]), Number(nums[i + 2]), Number(nums[i + 3])]);
  }
  return quads;
}

export const clampCoord = (v) => Math.max(0, Math.min(999, Number(v) || 0));

// Index from which `s` may contain an incomplete grounding structure / marker.
// Returns s.length when the whole string is safe to consume. `cap` guards
// against holding back forever on a malformed block that never closes.
export function incompleteTailIndex(s, cap) {
  const n = s.length;
  let cut = n;

  // an opened ref block that has not seen its closing <|/det|> yet
  const lastRef = s.lastIndexOf('<|ref|>');
  if (lastRef !== -1 && s.indexOf('<|/det|>', lastRef) === -1) cut = Math.min(cut, lastRef);

  // an opened det that has not closed yet
  const lastDet = s.lastIndexOf('<|det|>');
  if (lastDet !== -1 && s.indexOf('<|/det|>', lastDet + 7) === -1) cut = Math.min(cut, lastDet);

  // a partial literal prefix at the very tail (e.g. "<PA", "<|de", "<|/re")
  for (let k = Math.min(MARKER_PREFIX_MAX, n); k > 0; k -= 1) {
    const tail = s.slice(n - k);
    let isPrefix = false;
    for (const mk of MARKER_LITERALS) {
      if (mk.length > k && mk.startsWith(tail)) { isPrefix = true; break; }
    }
    if (isPrefix) { cut = Math.min(cut, n - k); break; }
  }

  if (cap && n - cut > cap) return n; // stale/malformed opener: stop holding back
  return cut;
}

// Marker/page state machine + grounding buffer. `page` is the page currently
// being parsed — every box attaches to it.
export function createGroundState() {
  return {
    buf: '',
    page: 1,
    // Job start: page 1 counts as pre-announced, so the very first <PAGE>
    // marker of the stream is consumed as its confirmation (no advance).
    expectAnnounce: true,
    ocrSeen: false,
    markerCount: 0,
    totalPages: 0,
  };
}

// Apply one progress event to the state machine.
// Only phase==="ocr" may drive page tracking: the render phase emits
// current_page=1..N in quick succession while rasterizing (before any token
// exists) and merge walks the pages again — adopting either would pin the
// page at N and pile every box onto the last page.
export function groundAnnounce(g, phase, currentPage, totalPages) {
  const out = { firstOcr: false, pageChanged: false, totalChanged: false };
  const total = Number(totalPages) || 0;
  if (total > g.totalPages) { g.totalPages = total; out.totalChanged = true; }
  if (phase !== 'ocr') return out;

  if (!g.ocrSeen) {
    g.ocrSeen = true;
    out.firstOcr = true;
    if (g.page !== 1) { g.page = 1; out.pageChanged = true; } // stale pre-OCR advancement guard
  }
  // The next <PAGE> marker is the start-of-page confirmation of this
  // announcement — it must not advance the page again.
  g.expectAnnounce = true;
  const cur = Number(currentPage) || 0;
  const target = g.totalPages ? Math.min(cur, g.totalPages) : cur;
  if (target > g.page) { g.page = target; out.pageChanged = true; } // never backwards
  return out;
}

export function groundPush(g, text) {
  if (text) g.buf += text;
}

// Drain the grounding buffer: emit COMPLETE det/ref matches and apply <PAGE>
// markers in positional order, then consume up to the last complete match.
// The remainder is kept only from the first potentially-incomplete structure
// onward (see incompleteTailIndex), so matches split across SSE chunk
// boundaries are parsed exactly once, after they fully assemble.
// Returns events: {type:'page', page} | {type:'boxes', page, label, boxes:[{x1,y1,x2,y2}]}
export function groundDrain(g, final) {
  const out = [];
  const buf = g.buf;
  if (!buf) return out;

  const events = [];
  let m;
  // inline dets: <|det|>label [x1,y1,x2,y2]<|/det|>
  const reDet = /<\|det\|>\s*([A-Za-z_][\w-]*)\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*<\|\/det\|>/g;
  while ((m = reDet.exec(buf)) !== null) {
    events.push({
      start: m.index,
      end: reDet.lastIndex,
      label: m[1],
      quads: [[Number(m[2]), Number(m[3]), Number(m[4]), Number(m[5])]],
    });
  }
  // ref blocks: <|ref|>label<|/ref|><|det|>[[x1,y1,x2,y2],...]<|/det|>
  const reRef = /<\|ref\|>([^<]{1,40})<\|\/ref\|><\|det\|>(\[\[?[\d,\s\[\]]*\]\]?)<\|\/det\|>/g;
  while ((m = reRef.exec(buf)) !== null) {
    events.push({ start: m.index, end: reRef.lastIndex, label: m[1].trim(), quads: scanQuads(m[2]) });
  }
  // page markers
  let idx = -1;
  while ((idx = buf.indexOf(PAGE_MARKER, idx + 1)) !== -1) {
    events.push({ start: idx, end: idx + PAGE_MARKER.length, page: true });
  }

  events.sort((a, b) => a.start - b.start);
  let pos = 0;
  for (const ev of events) {
    if (ev.start < pos) continue;
    if (ev.page) {
      g.markerCount += 1;
      if (g.expectAnnounce) {
        g.expectAnnounce = false; // start-of-page confirmation of the announced page
      } else {
        const next = g.totalPages ? Math.min(g.page + 1, g.totalPages) : g.page + 1;
        if (next > g.page) {
          g.page = next;
          out.push({ type: 'page', page: g.page });
        }
      }
    } else {
      const boxes = [];
      for (const q of ev.quads) {
        const x1 = clampCoord(q[0]), y1 = clampCoord(q[1]), x2 = clampCoord(q[2]), y2 = clampCoord(q[3]);
        if (x2 <= x1 || y2 <= y1) continue; // degenerate box
        boxes.push({ x1, y1, x2, y2 });
      }
      if (boxes.length) out.push({ type: 'boxes', page: g.page, label: ev.label, boxes });
    }
    pos = ev.end;
  }

  if (final) { g.buf = ''; return out; }
  const rest = buf.slice(pos);
  g.buf = rest.slice(incompleteTailIndex(rest, 1200));
  return out;
}

// Build STRUCTURED markdown from the raw stream for the live preview pane.
// The model carries structure only in det labels — a flat cleanup collapses
// everything into run-on paragraphs. Instead each det block becomes its own
// markdown block: title → "## ", image → placeholder blockquote, page
// furniture → dropped, everything else (text / raw <table> html / LaTeX) →
// its own paragraph. <PAGE> → "---" separator. Blank lines between blocks.
export function structurePreview(raw, final) {
  let s = raw;
  if (!final) s = s.slice(0, incompleteTailIndex(s, 2000));
  if (!s) return '';

  // structural tokens, position-ordered
  const toks = [];
  let m;
  const reDet = /<\|det\|>\s*([A-Za-z_][\w-]*)\s*\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]\s*<\|\/det\|>/g;
  while ((m = reDet.exec(s)) !== null) toks.push({ start: m.index, end: reDet.lastIndex, label: m[1] });
  const reRef = /<\|ref\|>([^<]{1,40})<\|\/ref\|><\|det\|>\[\[?[\d,\s\[\]]*\]\]?<\|\/det\|>/g;
  while ((m = reRef.exec(s)) !== null) toks.push({ start: m.index, end: reRef.lastIndex, label: m[1].trim(), ref: true });
  let idx = -1;
  while ((idx = s.indexOf(PAGE_MARKER, idx + 1)) !== -1) {
    toks.push({ start: idx, end: idx + PAGE_MARKER.length, page: true });
  }
  toks.sort((a, b) => a.start - b.start);

  const parts = [];
  const pushSep = () => {
    if (parts.length && parts[parts.length - 1] !== '---') parts.push('---'); // no leading/duplicate hr
  };
  const pushBlock = (label, text) => {
    const key = normalizeLabel(label);
    if (DROP_LABELS.has(key)) return;
    if (key === 'image') { parts.push(IMAGE_BLOCK); return; }
    const body = String(text).replace(CONTROL_TAG, '').trim(); // strip stray control tags
    if (!body) return;
    if (key === 'title' && !HEADING_MARK.test(body) && !NOT_HEADING.test(body)) {
      const [title, ...rest] = body.split(/\n[ \t]*\n/); // 빈 줄 뒤는 제목에 딸려 온 본문이다
      parts.push('## ' + title.replace(/\s*\n+\s*/g, ' '));
      if (rest.length) parts.push(rest.join('\n\n').trim());
    } else parts.push(body); // text / table(raw html) / equation(LaTeX literal) / unknown
  };

  let pos = 0;
  let currentLabel = null; // det label owning the text that follows it
  for (const t of toks) {
    if (t.start < pos) continue; // overlap safety
    pushBlock(currentLabel, s.slice(pos, t.start));
    if (t.page) {
      pushSep();
      currentLabel = null;
    } else if (normalizeLabel(t.label) === 'image') {
      pushBlock('image', '');
      currentLabel = null;
    } else if (t.ref) {
      // 실제 엔진의 블록 — 제목만 제목으로 보이고 나머지는 결과처럼 글자 그대로 둔다
      currentLabel = normalizeLabel(t.label) === 'title' ? 'title' : null;
    } else {
      currentLabel = t.label;
    }
    pos = t.end;
  }
  pushBlock(currentLabel, s.slice(pos));

  if (final && parts.length && parts[parts.length - 1] === '---') parts.pop();
  return parts.join('\n\n');
}

// 서버가 "page 이후 출력을 폐기했다"(reset 이벤트)고 알려올 때 누적 원문을 그
// 지점까지 되돌린다. 스트림 불변식은 "k번째 <PAGE> 마커가 페이지 k를 시작한다"
// (서버가 보장 — backend/app/pipeline/runner.py BrokerSink)이므로, 페이지
// fromPage의 마커 위치에서 자르면 1..fromPage-1 페이지가 정확히 남는다.
// 그 마커를 받은 적이 없으면(늦게 접속·앞부분 유실) 원문을 그대로 둔다 —
// 잘못 자르는 것보다 중복이 낫다.
export function truncateRawToPage(raw, fromPage) {
  const n = Math.max(1, Math.floor(Number(fromPage) || 1));
  const text = String(raw || '');
  let pos = -1;
  for (let k = 0; k < n; k += 1) {
    pos = text.indexOf(PAGE_MARKER, pos + 1);
    if (pos === -1) return text;
  }
  return text.slice(0, pos);
}

// ── 라이브 프리뷰 증분 분할 (순수 — frontend/tests/에서 직접 검증) ──────────
// raw를 <PAGE> 마커 기준으로 "확정 페이지(뒤에 새 페이지가 시작된 세그먼트)"와
// "미확정 꼬리"로 나눈다. 마커가 조각나 도착하면(<PA + GE>) 완성되기 전까지
// 꼬리에 남는다. raw는 잡 안에서 append-only라 확정 세그먼트는 불변 → 캐시 가능.
export function splitPreviewPages(raw) {
  const pages = [];
  let pos = 0;
  let idx;
  while ((idx = raw.indexOf(PAGE_MARKER, pos)) !== -1) {
    pages.push(raw.slice(pos, idx));
    pos = idx + PAGE_MARKER.length;
  }
  return { pages, tail: raw.slice(pos) };
}

// 이번 사이클에 렌더해야 할 조각 계산: 캐시에 없는 확정 페이지들의 markdown과
// 꼬리 markdown. sep은 "앞에 렌더된 내용이 있으면 페이지 경계 hr을 붙여라" —
// 전체 텍스트 structurePreview의 pushSep(선두/중복 hr 억제)과 동치다.
// cachedHtmls: 확정 페이지별 렌더 HTML 캐시 (빈 문자열 = 내용 없는 페이지).
export function planPreviewRender(raw, cachedHtmls, lastTailMd, lastTailSep) {
  const { pages, tail } = splitPreviewPages(raw);
  let hasBefore = cachedHtmls.some((html) => !!html);
  const newPages = [];
  for (let i = cachedHtmls.length; i < pages.length; i += 1) {
    const md = structurePreview(pages[i], true); // 확정 세그먼트는 완결 — 홀드백 불필요
    newPages.push({ idx: i, md, sep: !!md && hasBefore });
    if (md) hasBefore = true;
  }
  const tailMd = structurePreview(tail, false);
  const tailSep = !!tailMd && hasBefore;
  // 꼬리 md가 같아도 sep이 바뀌면(앞에 내용 있는 페이지가 확정) 재렌더 대상
  const tailChanged = tailMd !== lastTailMd || tailSep !== !!lastTailSep;
  return { newPages, tailMd, tailSep, tailChanged };
}

// 확정 페이지 렌더 요청을 최대 concurrency개까지 겹쳐 보내되, 결과는 페이지 순서대로
// commit한다(순수 오케스트레이션 — tests/에서 검증). 한 페이지가 실패하면 그 앞까지만
// commit하고 멈춘다 — 이미 받은 앞쪽 결과를 버리지 않고, 다음 사이클은 실패한 페이지부터
// 다시 보낸다. 예전에는 백로그를 RTT마다 한 장씩 보내다 한 장만 실패해도 받은 수십 장을
// 모두 버리고 처음부터 다시 보냈다(frontend-11).
//   pages: [{md, …}] · render(page) → Promise<{html}|{status}> · commit(page, html)
//   반환 {failStatus: -1|HTTP 상태, committed: 처리한 페이지 수, stale: 중간에 무효화됨}
export async function renderPagesInOrder(pages, render, commit, options = {}) {
  const concurrency = Math.max(1, Math.floor(Number(options.concurrency)) || 1);
  const isCurrent = typeof options.isCurrent === 'function' ? options.isCurrent : () => true;
  const list = Array.isArray(pages) ? pages : [];
  const pending = new Array(list.length);
  let next = 0;
  let committed = 0;
  const launch = () => {
    while (next < list.length && next - committed < concurrency) {
      const page = list[next];
      pending[next] = page.md ? Promise.resolve().then(() => render(page))
        : Promise.resolve({ html: '' }); // 내용 없는 확정 페이지 — 요청하지 않는다
      next += 1;
    }
  };
  launch();
  while (committed < list.length) {
    let result;
    try {
      result = await pending[committed];
    } catch (_) {
      result = { status: 0 };
    }
    if (!isCurrent()) return { failStatus: -1, committed, stale: true };
    if (!result || result.html == null) {
      return { failStatus: Number((result && result.status) || 0), committed, stale: false };
    }
    commit(list[committed], result.html);
    committed += 1;
    launch();
  }
  return { failStatus: -1, committed, stale: false };
}

// ── SSE 폴링 강등 → 재승격 백오프 (순수 — frontend/tests/에서 직접 검증) ──────
// 강등 후 attempt번째(0부터) 재시도까지 기다릴 지연: 10초 → 20초 → 30초 상한.
export function ssePromoteDelay(attempt) {
  return Math.min(30000, 10000 * ((Number(attempt) || 0) + 1));
}

// raw pane 디바이더 번호(streamPageNo)를 ground 상태머신의 페이지로 재동기화.
// 디바이더 k는 "페이지 k"이고 마커 k가 페이지 k를 시작하므로, streamPageNo는
// "다음 마커가 시작할 페이지 - 1"이어야 한다: 선언 대기 중(expectAnnounce)이면
// 다음 마커는 g.page의 시작 확인이라 g.page-1, 아니면 g.page+1을 시작하라 g.page.
// 재연결 갭으로 마커가 유실돼도 ground.page는 progress 선언(폴링 포함)으로
// 따라가므로 이 보정으로 이후 디바이더 번호가 복구된다. 절대 뒤로 가지 않는다.
export function syncedStreamPageNo(streamPageNo, g) {
  const target = g.expectAnnounce ? g.page - 1 : g.page;
  return Math.max(Number(streamPageNo) || 0, target);
}

// 원시 토큰 pane에서 이번에 걷어낼 앞쪽 노드 수. 수백 페이지 OCR은 rAF마다
// 텍스트 노드를 하나씩 붙여 pane이 무한히 자란다 — 상한을 넘으면 slack만큼
// 넉넉히 잘라 매 프레임 O(n) 삭제가 반복되지 않게 한다.
// 최소 한 노드는 남긴다(잘라내기 안내 줄 자리).
export function streamPaneTrimCount(childCount, max, slack) {
  const count = Math.max(0, Math.floor(Number(childCount)) || 0);
  const cap = Math.max(1, Math.floor(Number(max)) || 1);
  if (count <= cap) return 0;
  const extra = Math.max(0, Math.floor(Number(slack)) || 0);
  return Math.min(count - 1, count - cap + extra);
}

// replay(재연결) 텍스트가 지금까지 받은 원문을 그대로 이어받았는지. 참이면
// 확정 페이지의 렌더 캐시/DOM이 그대로 유효하다 — 버리면 재연결마다 확정
// 페이지 전부를 /render-preview로 다시 POST한다(수백 요청).
export function replayExtendsRaw(prevRaw, replayText) {
  return !!prevRaw && typeof replayText === 'string' && replayText.startsWith(prevRaw);
}

/* ── 질문(Q&A) 순수 코어 (DOM 없음 — frontend/tests/에서 직접 검증) ──────────
 * 완료된 잡의 페이지 텍스트에 대해 선택한 LLM 공급자에게 질문하는 탭의
 * 요청 본문/공급자 카탈로그/안내 문구 로직. POST /api/jobs/{id}/qa 계약:
 *   {question, page, provider, model, reasoning_effort, reasoning_summary, thinking}
 */

// POST /qa 요청 본문 빌드. reasoning_summary는 OpenAI Responses 형식 + Thinking
// 켜짐일 때만 선택값을 보내고, 그 외에는 항상 'none'(다른 공급자는 미지원).
// effort는 그대로 전달('default' = API 기본값), 빈 모델은 null(서버 기본 모델).
export function buildQaBody(s) {
  const provider = (s && s.provider) || '';
  const thinking = !!(s && s.thinking);
  return {
    question: String((s && s.question) || '').trim(),
    page: Number(s && s.page) || 1,
    provider,
    model: (s && s.model) ? s.model : null,
    reasoning_effort: (s && s.effort) || 'default',
    reasoning_summary: (provider === 'openai-responses' && thinking)
      ? ((s && s.summary) || 'none')
      : 'none',
    thinking,
  };
}

// 공급자 미설정(available=false) 시 사용자 안내 문구 (클라이언트 측 가드용).
export function qaProviderHint(provider) {
  const id = String(provider || '');
  if (id.startsWith('openai-')) {
    // 질문(Q&A) 전용 키는 번역용 OPENAI_API_KEY와 분리돼 있다 — 번역 키는 임의
    // 게이트웨이를 가리킬 수 있어 api.openai.com으로 재사용하면 자격증명이 샌다.
    return 'LLM_OPENAI_API_KEY가 설정되지 않았습니다. 서버 환경(.env)에 키를 추가한 뒤 다시 시도해 주세요.';
  }
  if (id === 'openrouter') {
    return 'OpenRouter 질문용 LLM_OPENROUTER_API_KEY와 LLM_OPENROUTER_MODEL을 함께 설정하세요.';
  }
  if (id === 'ollama') {
    return '로컬 Ollama를 사용할 수 없습니다. ollama serve 실행 후 ollama pull qwen3:8b 로 모델을 준비해 주세요.';
  }
  if (id === 'local-openai') {
    // 루프백(또는 host.docker.internal)의 OpenAI 호환 서버 — id가 'openai-'로 시작하지 않아
    // 위 키 안내와 섞이지 않는다. 키보다 서버가 꺼져 있거나 주소·모델 id가 틀린 경우가 흔하다.
    return '로컬 OpenAI 호환 서버를 사용할 수 없습니다. 서버(oMLX·LM Studio·mlx_lm.server)를 켜고 LLM_LOCAL_OPENAI_BASE_URL·LLM_LOCAL_OPENAI_MODEL 설정을 확인해 주세요.';
  }
  return '선택한 LLM 공급자를 사용할 수 없습니다. 서버 설정을 확인해 주세요.';
}

/* ── 429 (남용 방어 상한) 안내 ────────────────────────────────────────────
 * 서버는 QA·번역의 잡/IP 레이트리밋과 동시 실행 상한을 초과하면
 * 429 + Retry-After 헤더 + {"detail": "…"} 본문으로 거절한다(backend/app/api.py).
 * generic 실패 토스트로는 "왜 막혔는지·언제 되는지"를 알 수 없으므로 전용 문구로 바꾼다.
 * ==================================================================== */

export const RETRY_AFTER_FALLBACK_S = 30; // 헤더가 없거나 파싱 불가일 때
export const RETRY_AFTER_MAX_S = 300;     // 상한 — 거대/악의적 값으로 UI가 잠기지 않게

// Retry-After 파싱: RFC 9110에 따라 delta-seconds(정수) 또는 HTTP-date 둘 다 온다.
// 파싱 실패는 기본값으로, 음수·과거 시각은 1초로, 거대값은 상한으로 강등한다.
export function parseRetryAfter(value, nowMs = Date.now()) {
  if (value === null || value === undefined) return RETRY_AFTER_FALLBACK_S;
  const raw = String(value).trim();
  if (!raw) return RETRY_AFTER_FALLBACK_S;
  let secs;
  if (/^[+-]?\d+$/.test(raw)) {
    secs = Number(raw);
  } else {
    const at = Date.parse(raw);
    if (!Number.isFinite(at)) return RETRY_AFTER_FALLBACK_S;
    const base = Number(nowMs);
    secs = (at - (Number.isFinite(base) ? base : Date.now())) / 1000;
  }
  if (!Number.isFinite(secs)) return RETRY_AFTER_FALLBACK_S;
  if (secs < 1) return 1; // 0·음수(이미 지난 시각) — 연타 방지로 최소 1초는 기다린다
  return Math.min(Math.ceil(secs), RETRY_AFTER_MAX_S);
}

// 429 응답(헤더 + detail)에서 대기 초와 한국어 안내 문구를 만든다.
// 서버 detail의 앞부분("요청이 너무 잦습니다" 등)만 살리고 뒤의 모호한
// "잠시 후" 절은 구체적인 초로 바꾼다.
export function rateLimitNotice(retryAfter, detail, nowMs = Date.now()) {
  const seconds = parseRetryAfter(retryAfter, nowMs);
  // detail은 문자열일 때만 신뢰한다 (FastAPI가 객체 detail을 줄 수도 있다)
  const head = (typeof detail === 'string' ? detail : '').split('—')[0].trim();
  return {
    seconds,
    message: `${head || '요청이 많습니다'} — ${seconds}초 후 다시 시도해 주세요.`,
  };
}

// 처음 고를 Q&A 공급자. 의도 = 저장값(사용자가 고른 것) → 서버 기본(운영자가 고른 것) 중 카탈로그에
// 있는 첫 값이다. 의도를 지금 쓸 수 있으면(available) 그대로, 못 쓰면 쓸 수 있는 공급자로 넘어간다
// — 예전에는 LLM_PROVIDER를 비운 배포에서 서버 기본(openai-responses — 키가 없어 '설정 필요')을
// 골라, 쓸 수 있는 공급자가 local-openai뿐인데도 첫 질문이 안내 문구로 막혔다(P4 실앱).
// 단 로컬(remote:false) 의도는 로컬 공급자로만 넘어간다. 가용성은 실시간 프로브라 로컬 서버가
// 아직 안 떴거나 바쁘기만 해도 '못 씀'인데, 그때 원격으로 넘어가면 사용자가 사적 문서 때문에
// 고른 로컬 대신 페이지 원문이 원격 유료 API로 나갔다(delta-api-frontend-infra-2). 넘어갈 곳이
// 없으면 의도 그대로 — 질문 전송 가드가 설정 안내를 보이고 막는다.
export function pickQaProvider(catalog, savedProvider) {
  const providers = (catalog && Array.isArray(catalog.providers))
    ? catalog.providers.filter((p) => p && typeof p.id === 'string' && p.id)
    : [];
  const byId = new Map(providers.map((p) => [p.id, p]));
  const preferred = [savedProvider, catalog && catalog.default_provider];
  const known = id => byId.has(id) || ['local-openai', 'ollama', 'openrouter'].includes(id);
  const intent = preferred.find(known);
  if (intent && byId.get(intent)?.available) return intent;
  // An operator can remove a local server from the catalog between sessions.
  // A saved choice must never route to another remote service after removal.
  const localOnly = intent && (byId.get(intent)?.remote === false ||
    ['local-openai', 'ollama', 'openrouter'].includes(intent));
  const allowed = p => Boolean(p?.available) && (p.remote === false ||
    (!localOnly && (p.id !== 'openrouter' || !intent)));
  const preferredUsable = preferred.find((id) => allowed(byId.get(id)));
  if (preferredUsable) return preferredUsable;
  const fallback = providers.find(allowed);
  if (fallback) return fallback.id;
  if (intent && !byId.has(intent)) return providers.find(p => p.remote === false)?.id || '';
  return intent || (providers[0] ? providers[0].id : '');
}

// Thinking 토글의 값 — 사용자가 고른 적이 있으면 그 값, 없으면 원격(OpenAI) 공급자만 켠다.
// 로컬 사고 모델(mlx_lm·Ollama의 Qwen 등)은 같은 출력 예산에서 사고가 답을 밀어내 잘렸다
// (실측 로컬 0.8B: ON은 8192토큰 사고 뒤 32초 만에 '잘림' 503, OFF는 0.36초에 답 — P4 실앱).
export function qaThinkingDefault(catalog, providerId, saved) {
  if (saved === 'true') return true;
  if (saved === 'false') return false;
  const providers = (catalog && Array.isArray(catalog.providers)) ? catalog.providers : [];
  const p = providers.find((x) => x && x.id === providerId) || null;
  return !(p && p.remote === false);
}

// /api/providers 카탈로그에서 공급자 하나의 모델 목록/기본 모델/가용성 추출.
// 모델 목록이 비어 있으면 default_model 하나로 폴백(선택지 유지), 카탈로그에
// 없는 공급자·비정상 응답은 전부 빈 값/false — 소비처는 가드 문구로 처리.
export function pickQaModels(catalog, providerId) {
  const providers = (catalog && Array.isArray(catalog.providers)) ? catalog.providers : [];
  const p = providers.find((x) => x && x.id === providerId) || null;
  const listed = (p && Array.isArray(p.models))
    ? p.models.filter((m) => typeof m === 'string' && m)
    : [];
  const models = listed.length ? listed.slice()
    : ((p && p.default_model) ? [p.default_model] : []);
  return {
    models,
    defaultModel: (p && p.default_model) || models[0] || '',
    available: !!(p && p.available),
    supportsSummary: !!(p && p.supports_reasoning_summary),
  };
}

// 질문 대상 페이지 번호 보정: 1 이상, 총 페이지 수를 알면 그 이하로.
// totalPages 미상(0·비수치)이면 하한만 적용 — 서버 422가 최후 방어.
export function clampQaPage(value, totalPages) {
  let v = Math.floor(Number(value));
  if (!Number.isFinite(v) || v < 1) v = 1;
  const total = Math.floor(Number(totalPages));
  if (Number.isFinite(total) && total >= 1 && v > total) v = total;
  return v;
}

// 전체 화면 논문 뷰어의 공유 가능한 query 계약. 잡 식별자는 기존 hash가 담당하고
// query는 뷰어 표시 상태만 담당하므로 서로 독립적으로 갱신할 수 있다.
export function parseViewerSearch(search) {
  const params = new URLSearchParams(String(search || '').replace(/^\?/, ''));
  const rawPage = Math.floor(Number(params.get('page')));
  return {
    open: params.get('viewer') === '1',
    page: Number.isFinite(rawPage) && rawPage >= 1 ? rawPage : 1,
    lang: params.get('lang') === 'ko' ? 'ko' : 'orig',
  };
}

export function buildViewerSearch(search, viewer) {
  const params = new URLSearchParams(String(search || '').replace(/^\?/, ''));
  params.delete('viewer');
  params.delete('page');
  params.delete('lang');
  if (viewer && viewer.open) {
    const page = Math.max(1, Math.floor(Number(viewer.page)) || 1);
    params.set('viewer', '1');
    params.set('page', String(page));
    params.set('lang', viewer.lang === 'ko' ? 'ko' : 'orig');
  }
  const result = params.toString();
  return result ? `?${result}` : '';
}

// 긴 논문에서도 모든 페이지 이미지를 한꺼번에 다운로드하지 않는다. 현재 페이지
// 주변과 양 끝만 미리보기로 유지해 탐색성은 보존하고 네트워크/메모리는 제한한다.
export function viewerThumbnailWindow(total, current, radius = 2) {
  const count = Math.max(0, Math.floor(Number(total)) || 0);
  if (!count) return [];
  const active = Math.min(count, Math.max(1, Math.floor(Number(current)) || 1));
  const span = Math.max(0, Math.floor(Number(radius)) || 0);
  const pages = new Set([1, count]);
  for (let page = active - span; page <= active + span; page += 1) {
    if (page >= 1 && page <= count) pages.add(page);
  }
  return [...pages].sort((a, b) => a - b);
}

/* ── 읽기(리더) 탭 + PDF 내보내기 순수 코어 (DOM 없음 — frontend/tests/에서 직접 검증) ──
 * 리더 탭은 /html 응답을 페이지 섹션 단위로 나눠 전 페이지 연속 rail로 보여준다.
 * PDF 내보내기는 GET /api/jobs/{id}/pdf?lang=ko&view=dual 계약(200 pdf | 400 | 404 | 409)을
 * 전제로, 노출 여부만 클라이언트에서 판정한다.
 */

// /html 응답을 서버의 안정 래퍼 <section class="doc-page" data-page="N">…</section>
// 단위로 분해한다 (비중첩 — 정규식 분해로 충분). 속성 순서·따옴표·추가 클래스
// 변형을 허용하고, 섹션이 하나도 없으면(구버전 렌더) 전체 HTML 한 장 폴백.
// 반환: [{page:number, html:string(섹션 전체 마크업)}] — 래퍼를 포함해 돌려줘
// .doc-page 스타일 훅(페이지 번호 꼬리표 등)이 리더에서도 그대로 살아 있다.
export function extractDocPages(html) {
  const s = String(html == null ? '' : html);
  const out = [];
  const re = /<section\b([^>]*)>([\s\S]*?)<\/section\s*>/gi;
  let m;
  while ((m = re.exec(s)) !== null) {
    const attrs = m[1] || '';
    const cm = attrs.match(/\bclass\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))/i);
    const cls = cm ? (cm[1] != null ? cm[1] : (cm[2] != null ? cm[2] : (cm[3] || ''))) : '';
    if ((' ' + cls + ' ').indexOf(' doc-page ') === -1) continue; // 다른 섹션은 무시
    const pm = attrs.match(/\bdata-page\s*=\s*(?:"(\d+)"|'(\d+)'|(\d+))/i);
    const page = pm ? Number(pm[1] || pm[2] || pm[3]) : out.length + 1; // 번호 부재 → 등장 순번
    out.push({ page, html: m[0] });
  }
  if (!out.length) return [{ page: 1, html: s }];
  return out;
}

/* ── 본문에서 찾기 ─────────────────────────────────────────────── */

// 문단·칸·수식의 경계. 검색어에는 나올 수 없어 경계를 건너뛴 일치가 생기지 않는다.
export const SEARCH_BREAK = '\u0000';
// 합쳐지는 글자 묶음 — 풀린 한글 자모, 결합 문자. 묶음 단위로 바꿔야 원래 자리로 되짚을 수 있다.
const SEARCH_CLUSTER = /\s+|[\u1100-\u115f]+[\u1160-\u11a7]*[\u11a8-\u11ff]*\p{M}*|[\uac00-\ud7a3][\u11a8-\u11ff]*\p{M}*|[^\s]\p{M}*/gu;

// NFC·소문자·공백 한 칸으로 맞춘다. 단어 끝의 그리스어 ς는 σ와 같은 글자다.
export function foldSearchText(text) {
  return String(text == null ? '' : text).normalize('NFC').toLowerCase()
    .replace(/ς/g, 'σ').replace(/\s+/g, ' ');
}

// 맞춘 글자와, 그 글자마다 원문에서 차지하는 범위 [starts[i], ends[i]).
export function foldSearchMap(raw) {
  const starts = [];
  const ends = [];
  let text = '';
  for (const { 0: cluster, index } of raw.matchAll(SEARCH_CLUSTER)) {
    const folded = foldSearchText(cluster);
    text += folded;
    for (let i = 0; i < folded.length; i += 1) {
      starts.push(index);
      ends.push(index + cluster.length);
    }
  }
  return { text, starts, ends };
}

const SEARCH_INLINE_TAGS = new Set(['a', 'abbr', 'b', 'cite', 'code', 'del', 'em', 'i', 'ins', 'kbd', 'mark',
  'q', 's', 'small', 'span', 'strong', 'sub', 'sup', 'u']);

// 서버가 만든 본문 조각에서 찾을 글자만 — 문서를 DOM으로 만들지 않아 긴 논문도 한 번에 훑는다.
// 발췌 시 원래 대소문자와 TeX를 보존한다. 기존 본문 검색에서는 수식을 건너뛴다.
export function documentText(html, includeMath = true) {
  const text = String(html == null ? '' : html)
    .replace(/<(div|span) class="math-(?:display|inline)"[^>]*>([^<]*)<\/\1>/gi, (_, tag, tex) => includeMath ? tex : SEARCH_BREAK)
    .replace(/<\/?([a-z][a-z0-9]*)(?:"[^"]*"|'[^']*'|[^'">])*>/gi, (tag, name) => {
      const key = name.toLowerCase();
      if (key === 'br') return ' ';
      return SEARCH_INLINE_TAGS.has(key) ? '' : SEARCH_BREAK;
    });
  return decodeHtmlEntities(text);
}

export function htmlSearchText(html) {
  return foldSearchText(documentText(html, false));
}

export function searchMatches(text, needle) {
  const out = [];
  if (!needle) return out;
  for (let at = text.indexOf(needle); at >= 0; at = text.indexOf(needle, at + needle.length)) out.push(at);
  return out;
}

// 짝을 찾을 때 견주는 앞뒤 글자 수 — 많이 같은 짝부터 잇는다.
const SEARCH_CONTEXTS = [24, 8, 3].flatMap((n) => [[n, n], [0, n], [n, 0]]).concat([[0, 0]]);

// 본문(source)의 일치마다 화면 글자(shown)의 몇 번째 일치인가, 없으면 -1. 좌표 카드는 본문과 순서가
// 다르거나 일부를 빠뜨릴 수 있어 앞뒤 글자로 짝을 찾고, 구별할 수 없으면 앞에서부터 잇는다.
// 화면의 한 자리는 한 번만 쓴다 — 빠진 글자가 같은 말의 다른 자리를 가리키지 않게 한다.
export function pairSearchMatches(shown, shownAt, source, sourceAt, length) {
  // 문단 안의 앞뒤 글자만 견준다 — 문단 사이의 빈칸·경계는 본문과 화면이 다르게 적는다.
  const near = (text, at, before, after) => {
    const end = at + length;
    const left = text.slice(Math.max(0, at - before), at).split(SEARCH_BREAK).pop();
    const right = text.slice(end, end + after).split(SEARCH_BREAK)[0];
    // 한쪽만 볼 때는 다 채워야 한다 — '문단의 끝'이라는 것만으로는 같은 자리라 할 수 없다.
    if (before !== after && left.length + right.length < before + after) return null;
    return `${left.length < before ? left.trimStart() : left}${SEARCH_BREAK}${
      right.length < after ? right.trimEnd() : right}`;
  };
  const pairs = sourceAt.map(() => -1);
  let rest = shownAt.map((_, j) => j);
  for (const [before, after] of SEARCH_CONTEXTS) {
    const waiting = new Map();
    for (const j of rest) {
      const key = near(shown, shownAt[j], before, after);
      if (waiting.has(key)) waiting.get(key).push(j);
      else if (key !== null) waiting.set(key, [j]);
    }
    const used = new Set();
    sourceAt.forEach((at, i) => {
      const next = pairs[i] < 0 && waiting.get(near(source, at, before, after))?.shift();
      if (!Number.isInteger(next)) return;
      pairs[i] = next;
      used.add(next);
    });
    rest = rest.filter((j) => !used.has(j));
    if (!rest.length) break;
  }
  return pairs;
}

// 리더 페이지 번호 보정 — clampQaPage와 동일 규칙(1 이상, total을 알면 그 이하,
// total 미상(0·비수치)이면 하한만). 별도 이름으로 노출해 소비처를 명확히 한다.
export function clampReaderPage(n, total) {
  return clampQaPage(n, total);
}

// 리더 왼쪽은 번역 언어와 무관하게 원문 PDF를 좌표 기준면으로 고정한다.
// 한국어는 오른쪽 alignment rail에 표시하므로 bbox가 가리키는 대상이 바뀌지 않는다.
export function readerImageUrl(jobId, page, _lang = 'orig') {
  let n = Math.floor(Number(page));
  if (!Number.isFinite(n) || n < 1) n = 1;
  return `/api/jobs/${jobId}/page/${n}`;
}

// 라이브 뷰는 렌더 단계 산출물(pages/)을 직접 본다 — /page/{n}은 layout.json에
// 병합 완료된 페이지만 제공하므로, 항상 'OCR 진행 중인 페이지'를 따라가는
// follow-live가 그 URL을 쓰면 영구 404가 된다. 렌더 단계는 첫 OCR 선언 전에
// 전 페이지 PNG를 만든다. updateLeftPane은 ground.ocrSeen 뒤에만 이 URL을 붙여
// render 시작 직후의 아직 없는 파일을 요청하지 않는다.
// (readerImageUrl은 완료 잡 리더/뷰어 전용 — 페이지 보정 규칙은 동일하게 유지)
export function livePageImageUrl(jobId, page) {
  let n = Math.floor(Number(page));
  if (!Number.isFinite(n) || n < 1) n = 1;
  return `/api/jobs/${jobId}/files/pages/page_${String(n).padStart(4, '0')}.png`;
}

// 서버 alignment 응답의 bbox(0..bbox_space)를 퍼센트 좌표로 변환한다.
// 잘못된 값은 null로 제거해 DOM style 주입과 화면 밖 오버레이를 함께 차단한다.
export function alignmentRect(bbox, bboxSpace = 1000) {
  if (!Array.isArray(bbox) || bbox.length !== 4) return null;
  const space = Number(bboxSpace);
  if (!Number.isFinite(space) || space <= 0) return null;
  const values = bbox.map(Number);
  if (!values.every(Number.isFinite)) return null;
  const [rawX1, rawY1, rawX2, rawY2] = values;
  const clamp = (v) => Math.min(space, Math.max(0, v));
  const x1 = clamp(rawX1);
  const y1 = clamp(rawY1);
  const x2 = clamp(rawX2);
  const y2 = clamp(rawY2);
  if (x2 <= x1 || y2 <= y1) return null;
  const pct = (v) => Math.round(((v / space) * 100) * 1_000_000) / 1_000_000;
  return {
    left: pct(x1),
    top: pct(y1),
    width: pct(x2 - x1),
    height: pct(y2 - y1),
  };
}

export function normalizeAlignmentPayload(payload) {
  const data = payload && typeof payload === 'object' ? payload : {};
  const space = Number(data.bbox_space) || 1000;
  const blocks = [];
  for (const raw of Array.isArray(data.blocks) ? data.blocks : []) {
    if (!raw || typeof raw !== 'object') continue;
    const rect = alignmentRect(raw.bbox, space);
    const id = String(raw.id || '');
    const source = String(raw.source || '').trim();
    const target = String(raw.target || '').trim();
    if (!id || !rect || (!source && !target)) continue;
    blocks.push({
      id,
      index: Number.isFinite(Number(raw.index)) ? Number(raw.index) : blocks.length,
      type: String(raw.type || 'text'),
      source,
      target: target || source,
      translated: raw.translated === true,
      rect,
    });
  }
  return {
    page: Math.max(1, Math.floor(Number(data.page) || 1)),
    lang: data.lang === 'ko' ? 'ko' : 'orig',
    blocks,
  };
}

/* ── 연속 스크롤 리더 순수 코어 (DOM 없음 — frontend/tests/에서 직접 검증) ──
 * 리더는 모든 페이지를 세로로 이어 붙인 하나의 스크롤 면이다. 아래 함수들은
 * "어느 페이지를 보고 있는가 / 어디까지 이미지를 붙일 것인가 / 어떤 좌표 블록이
 * 화면 중앙인가"를 순수 계산으로 분리해, 스크롤 핸들러가 DOM 측정 결과만
 * 넘겨받아 결정할 수 있게 한다.
 */

// 페이지 높이 배열 → 누적 밴드 [{page, top, height}]. gap은 페이지 사이 여백(px).
export function readerPageBands(heights, gap = 0) {
  const g = Number.isFinite(Number(gap)) ? Math.max(0, Number(gap)) : 0;
  const bands = [];
  let top = 0;
  for (let i = 0; i < (Array.isArray(heights) ? heights.length : 0); i += 1) {
    const raw = Number(heights[i]);
    const height = Number.isFinite(raw) && raw > 0 ? raw : 0;
    bands.push({ page: i + 1, top, height });
    top += height + g;
  }
  return bands;
}

// 스크롤 오프셋이 놓인 페이지와 그 페이지 안에서의 진행률(0~1).
// 페이지 사이 여백에 걸리면 직전 페이지의 끝(1)으로 본다 — 경계에서 번호가
// 앞뒤로 튀지 않게 하는 쪽이 읽는 사람 기준에 맞다.
export function readerFocusAt(bands, offset) {
  if (!Array.isArray(bands) || !bands.length) return { page: 1, fraction: 0 };
  const y = Number.isFinite(Number(offset)) ? Number(offset) : 0;
  if (y <= bands[0].top) return { page: bands[0].page, fraction: 0 };
  for (let i = 0; i < bands.length; i += 1) {
    const band = bands[i];
    if (y < band.top + band.height) {
      const fraction = band.height > 0 ? (y - band.top) / band.height : 0;
      return { page: band.page, fraction: Math.min(1, Math.max(0, fraction)) };
    }
    const next = bands[i + 1];
    if (next && y < next.top) return { page: band.page, fraction: 1 }; // 페이지 사이 여백
  }
  return { page: bands[bands.length - 1].page, fraction: 1 };
}

// 실제 이미지를 붙여 둘 페이지 구간 (현재 ± radius, 1..total로 클램프).
// 구간 밖은 종횡비만 잡아 둔 자리표시자로 남겨 메모리/네트워크를 제한한다.
export function readerHydrationWindow(total, current, radius = 2) {
  const count = Math.max(0, Math.floor(Number(total)) || 0);
  if (!count) return { start: 1, end: 0 };
  const active = Math.min(count, Math.max(1, Math.floor(Number(current)) || 1));
  const span = Math.max(0, Math.floor(Number(radius)) || 0);
  return {
    start: Math.max(1, active - span),
    end: Math.min(count, active + span),
  };
}

// 아직 없는 정렬(alignment) 페이지를 최소 횟수의 배치 GET으로 덮는 계획.
// loaded는 이미 캐시된 페이지 번호 집합(Set 또는 배열). 서버 상한은 16.
export function alignmentBatchPlan(total, current, radius, loaded, maxBatch = 16) {
  const { start, end } = readerHydrationWindow(total, current, radius);
  if (end < start) return [];
  const have = loaded instanceof Set ? loaded : new Set(Array.isArray(loaded) ? loaded : []);
  const cap = Math.min(16, Math.max(1, Math.floor(Number(maxBatch)) || 1));
  const plan = [];
  let runStart = 0;
  let runEnd = 0;
  const flush = () => {
    if (!runStart) return;
    for (let s = runStart; s <= runEnd; s += cap) {
      plan.push({ start: s, limit: Math.min(cap, runEnd - s + 1) });
    }
    runStart = 0;
    runEnd = 0;
  };
  for (let page = start; page <= end; page += 1) {
    if (have.has(page)) { flush(); continue; }
    if (!runStart) runStart = page;
    runEnd = page;
  }
  flush();
  return plan;
}

// 리더 문서 재진입 때 레일에서 다시 그릴 페이지 (순수 — tests/에서 검증).
// 레일을 새로 만들었으면(잡·언어·총 페이지 변경) 캐시된 페이지를 전부 그리고, 그 밖
// (탭 재활성화·뷰어 열기)에는 아직 한 번도 그리지 않은 섹션만 채운다. 매번 전부 다시
// 그리면 KaTeX 재조판과 활성 블록 스캔이 페이지 수에 비례해 쌓여 메인 스레드가 멈추고,
// 칠해 둔 하이라이트와 레일 안 포커스가 사라진다(frontend-5).
export function railPagesToRender(cachedPages, builtRail, isRendered) {
  const pages = [...(cachedPages || [])];
  if (builtRail) return pages;
  return pages.filter((page) => !isRendered(page));
}

// 정렬 GET 실패가 "이 잡에서는 영영 안 되는" 실패인지 판정한다.
// 서버는 레이아웃 대응이 깨진 잡에 409(블록/페이지/좌표 불일치), 없는 페이지에
// 404, 잘못된 페이지 번호에 422를 준다 — 전부 재시도해도 결과가 같다. 이런 상태를
// transient로 오해하면 백오프 재시도 + '원문 좌표 연결 중…' 안내가 반복된다.
// 408/429는 다시 해볼 값이 있고, 5xx·네트워크 오류(0)도 일시 실패로 본다.
export function alignmentFailureIsPermanent(status) {
  const code = Math.floor(Number(status)) || 0;
  if (code === 408 || code === 429) return false;
  return code >= 400 && code < 500;
}

// 페이지 안 진행률(0~1)에 대응하는 좌표 블록 id — 그 지점을 지나온 마지막 블록.
export function blockAtFraction(blocks, fraction) {
  if (!Array.isArray(blocks) || !blocks.length) return '';
  const pct = Math.min(100, Math.max(0, (Number(fraction) || 0) * 100));
  let best = null;
  let bestTop = -Infinity;
  let first = null;
  let firstTop = Infinity;
  for (const block of blocks) {
    const rect = block && block.rect;
    const top = rect && Number(rect.top);
    if (!Number.isFinite(top)) continue;
    if (top < firstTop) { first = block; firstTop = top; }
    if (top <= pct && top >= bestTop) { best = block; bestTop = top; }
  }
  // 레이아웃 블록은 읽기 순서이며 y좌표 정렬을 보장하지 않는다(다단 문서·세로
  // 머리말). 따라서 첫 큰 y를 만났다고 중단하지 않고, 현재 눈높이를 지나온 블록
  // 중 가장 가까운 것을 고른다. 문서 맨 위에서는 y가 가장 작은 블록으로 폴백.
  return ((best || first) && (best || first).id) || '';
}

// OCR 본문의 수식 구간을 분해한다. 서버 text_with_math_html과 같은 계약 —
// `\( … \)`는 인라인, `\[ … \]`는 디스플레이. 그 외 문자는 그대로 텍스트다.
// (레이아웃 블록 content는 마크다운이 아니라 원문 표기 그대로 온다.)
export function splitInlineMath(text) {
  const s = String(text == null ? '' : text);
  const out = [];
  const re = /\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)/g;
  let pos = 0;
  let m;
  while ((m = re.exec(s)) !== null) {
    if (m.index > pos) out.push({ type: 'text', value: s.slice(pos, m.index) });
    const display = m[1] != null;
    const tex = String(display ? m[1] : m[2]).trim();
    if (tex) out.push({ type: 'math', value: tex, display });
    pos = m.index + m[0].length;
  }
  if (pos < s.length) out.push({ type: 'text', value: s.slice(pos) });
  if (!out.length) out.push({ type: 'text', value: '' });
  return out;
}

/* ── 리더 카드의 표 (순수 — tests/에서 검증) ──────────────────────────────────
 * Unlimited-OCR는 표를 HTML(<table><tr><td>…)로 낸다. 정렬 API는 그 원문을 그대로 싣는데
 * 리더 레일 카드는 텍스트 노드로만 그려, 기본 화면(읽기 탭·논문 뷰어)에 태그가 글자 그대로
 * 보였다(fresh-user-2). 표 구조 태그(table·thead·tbody·tfoot·tr·th·td)와 숫자 colspan/rowspan만
 * 읽어 행·셀 배열로 바꾼다 — 서버 렌더러(render._restore_table_tags)와 같은 허용 목록이다.
 * 그 밖의 태그·속성은 셀 글자로 남고(`<br>`만 줄바꿈), 호출부는 innerHTML 없이 새 노드로
 * 그린다 — 업로드 PDF에서 온 태그가 요소가 되지 않는다.
 *  · 반환: [{type:'text', value} | {type:'table', rows:[[{header, text, colspan, rowspan}]]}]
 *  · 셀 글자의 HTML 엔티티(&amp; &lt; &#62; …)는 푼다. 표 밖 글자는 원문 그대로다.
 *  · 잘린 표(닫는 태그 없음)도 읽고, 중첩 표는 바깥 표의 셀로 펼친다.
 */
const HTML_TABLE_TAG = /<(\/?)(table|thead|tbody|tfoot|tr|th|td)(?=[\s/>])([^<>]{0,300}?)\s*\/?>|<br\s*\/?>/gi;
const HTML_TABLE_SPAN = /(?:^|\s)(colspan|rowspan)\s*=\s*["']?(\d{1,3})(?![\d])/gi;
export const READER_TABLE_MAX_SPAN = 64;
const HTML_ENTITY = /&(#\d{1,7}|#x[0-9a-f]{1,6}|amp|lt|gt|quot|apos|nbsp);/gi;
const HTML_NAMED_ENTITY = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };

function decodeHtmlEntities(text) {
  return text.replace(HTML_ENTITY, (whole, body) => {
    const key = body.toLowerCase();
    if (key[0] !== '#') return HTML_NAMED_ENTITY[key];
    const code = key[1] === 'x' ? parseInt(key.slice(2), 16) : parseInt(key.slice(1), 10);
    return code > 0 && code <= 0x10ffff && !(code >= 0xd800 && code <= 0xdfff)
      ? String.fromCodePoint(code) : whole;
  });
}

function tableSpan(attrs, name) {
  let value = 1;
  for (const m of String(attrs || '').matchAll(HTML_TABLE_SPAN)) {
    if (m[1].toLowerCase() === name) value = Number(m[2]);
  }
  return Math.min(Math.max(value, 1), READER_TABLE_MAX_SPAN);
}

export function splitHtmlTables(text) {
  const s = String(text == null ? '' : text);
  const out = [];
  let table = null;
  let row = null;
  let cell = null;
  let nested = 0;
  const addText = (value) => {
    if (!value) return;
    const last = out[out.length - 1];
    if (last && last.type === 'text') last.value += value;
    else out.push({ type: 'text', value });
  };
  const openRow = () => {
    cell = null;
    row = [];
    table.rows.push(row);
  };
  const openCell = (header, attrs) => {
    if (!row) openRow();
    cell = {
      header, text: '', colspan: tableSpan(attrs, 'colspan'), rowspan: tableSpan(attrs, 'rowspan'),
    };
    row.push(cell);
  };
  const consume = (raw) => {
    if (!raw) return;
    if (cell) cell.text += decodeHtmlEntities(raw);
    else if (!table) addText(raw);
    else if (raw.trim()) { // 셀 밖에 떨어진 글자(망가진 표) — 버리지 않고 셀로
      openCell(false, '');
      cell.text += decodeHtmlEntities(raw);
    }
  };
  let pos = 0;
  for (const m of s.matchAll(HTML_TABLE_TAG)) {
    consume(s.slice(pos, m.index));
    pos = m.index + m[0].length;
    if (m[2] === undefined) { // <br>
      if (cell) cell.text += '\n';
      else if (!table) addText(m[0]);
      continue;
    }
    const closing = m[1] === '/';
    const tag = m[2].toLowerCase();
    if (!table) {
      if (tag === 'table' && !closing) {
        table = { type: 'table', rows: [] };
        out.push(table);
        row = null;
        cell = null;
      } else {
        addText(m[0]); // 표 밖의 구조 태그는 글자 그대로
      }
      continue;
    }
    if (tag === 'table') {
      if (!closing) nested += 1;
      else if (nested > 0) nested -= 1;
      else { table = null; row = null; cell = null; }
    } else if (tag === 'td' || tag === 'th') {
      if (closing) cell = null;
      else openCell(tag === 'th', m[3]);
    } else if (tag === 'tr' && !closing && nested === 0) {
      openRow();
    } else if (nested === 0) { // </tr>·thead·tbody·tfoot — 행 경계로만 쓴다
      row = null;
      cell = null;
    }
  }
  consume(s.slice(pos));
  return out.filter((part) => part.type === 'text' || part.rows.some((r) => r.length));
}

/* ── KaTeX 크기 상한 (순수 — tests/에서 검증) ─────────────────────────────────
 * KaTeX maxSize는 양수 크기만 묶는다(calculateSize = min(크기, maxSize)). 음수 크기 —
 * \raisebox{-4000em}{x}·\rule[-3000em]{1em}{1em}·\kern-5000em·a\\[-900em] b — 는 그대로라
 * 업로드 PDF의 수식 하나가 수만 px 박스·여백이 됐다(frontend-4).
 *  · clampTexSizes: 크기 인자를 받는 명령의 크기 글자만 ±maxEm(같은 단위로 환산)으로 묶는다.
 *    \text{150 cm}처럼 크기가 아닌 자리의 같은 글자는 건드리지 않는다.
 *  · katexStyleOversized: 매크로로 만든 크기(\def\x{-4000em}\kern\x)·\arraystretch처럼 글자로
 *    잡을 수 없는 경우의 뒷문 — 조판 결과 style의 em 길이가 상한을 넘는지 본다.
 */
// 단위 → em (KaTeX 기준: 1em = 10pt, ex = x-height, mu = 1/18 em).
const TEX_EM_PER_UNIT = {
  em: 1, ex: 0.431, mu: 1 / 18, pt: 0.1, mm: 7227 / 25400, cm: 7227 / 2540, in: 7.227,
  bp: 0.1 * 803 / 800, pc: 1.2, dd: 0.1 * 1238 / 1157, cc: 1.2 * 1238 / 1157, nd: 0.1 * 685 / 642,
  nc: 1.2 * 685 / 642, sp: 0.1 / 65536, px: 0.1 * 803 / 800,
};
// 크기 인자를 받는 명령과 그 인자 머리: \kern류(괄호 없는 크기도 받는다), \hspace·\raisebox
// {크기}, \rule[올림]{너비}{높이}, 줄바꿈 \\[크기].
// 공백·괄호 인자 반복에는 모두 상한(64자)을 둔다 — 상한 없는 \s*·[^\]]*는 닫는 괄호 없는
// '\\[' 반복이나 '\kern'+긴 공백에서 입력 길이의 제곱 시간이 걸렸다(머리 안의 긴 공백은
// TEX_SIZE_LITERAL의 '[-+]?\s*'도 제곱으로 만든다). 적대적 PDF 한 쪽(수식 스팬 45만 자)이
// 미리보기·리더·내려받은 HTML을 23초 멈췄다(delta-api-frontend-infra-1). 상한을 넘는 패딩의
// 크기는 묶지 못하지만 조판 결과 상한(katexStyleOversized)이 원문 TeX로 되돌린다.
const TEX_SIZE_HEADER = new RegExp([
  String.raw`\\(?:kern|mkern|hskip|mskip)(?![a-zA-Z])\s{0,64}(?:\{[^{}]{0,64}\}|(?:[-+]\s{0,64})?(?:\d+(?:\.\d*)?|\.\d+)\s{0,64}[a-z]{2})`,
  String.raw`\\(?:hspace\*?|raisebox)(?![a-zA-Z])\s{0,64}\{[^{}]{0,64}\}`,
  String.raw`\\rule(?![a-zA-Z])\s{0,64}(?:\[[^\]]{0,64}\]\s{0,64})?(?:\{[^{}]{0,64}\}\s{0,64}){1,2}`,
  String.raw`\\\\\s{0,64}\[[^\]]{0,64}\]`,
].join('|'), 'g');
const TEX_SIZE_LITERAL = /([-+]?)\s*(\d+(?:\.\d*)?|\.\d+)\s*([a-z]{2})/g;

export function clampTexSizes(tex, maxEm = KATEX_MAX_SIZE_EM) {
  const s = String(tex == null ? '' : tex);
  if (!s.includes('\\')) return s;
  return s.replace(TEX_SIZE_HEADER, (header) => header.replace(TEX_SIZE_LITERAL, (lit, sign, num, unit) => {
    const perEm = TEX_EM_PER_UNIT[unit];
    if (!perEm || !(Number(num) * perEm > maxEm)) return lit; // 모르는 단위는 KaTeX가 오류로 보인다
    return `${sign === '-' ? '-' : ''}${Number((maxEm / perEm).toFixed(3))}${unit}`;
  }));
}

const STYLE_EM_LENGTH = /(-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)em\b/gi;

export function katexStyleOversized(style, limitEm = KATEX_MAX_BOX_EM) {
  for (const m of String(style == null ? '' : style).matchAll(STYLE_EM_LENGTH)) {
    if (Math.abs(Number(m[1])) > limitEm) return true;
  }
  return false;
}

/* ── 리더 인용·하이라이트 (순수 — tests/에서 검증) ────────────────────────────
 * 잡별 localStorage 저장 형식: {v:1, updated, items:[{id, kind, page, lang, text, at}]}.
 * kind는 'highlight' | 'citation' | 'answer'(문답) | 'memo'(직접 기록), lang은 그 메모를 만든 레일 언어('orig' | 'ko').
 * 저장소는 사용자가 손댈 수 있는 입력이다 — 읽을 때마다 검증·정리한다.
 */
export const READER_NOTE_KINDS = ['highlight', 'citation', 'answer', 'memo'];
const NOTE_KIND_LABEL = { highlight: '하이라이트', citation: '인용', answer: '질문 답변', memo: '내 메모' };
const NOTE_LANG_LABEL = { orig: '원문', ko: '한국어' };

export function normalizeReaderNotes(raw) {
  const list = Array.isArray(raw) ? raw : (raw && Array.isArray(raw.items) ? raw.items : []);
  const out = [];
  const ids = new Set();
  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    const kind = READER_NOTE_KINDS.includes(item.kind) ? item.kind : '';
    // 문답은 줄바꿈이 뜻을 갖는다(목록·표). 본문에서 고른 문장은 한 줄로 만든다.
    const raw = String(item.text == null ? '' : item.text);
    const text = (kind === 'answer' || kind === 'memo' ? raw : raw.replace(/\s+/g, ' ')).trim()
      .slice(0, READER_NOTE_MAX_CHARS);
    const page = Math.floor(Number(item.page));
    const id = String(item.id == null ? '' : item.id);
    // id는 data 속성·선택자에 쓰인다 — 손댄 저장값이 선택자를 깨뜨리지 못하게 형식을 묶는다.
    if (!kind || !text || !(page >= 1) || !/^[\w-]{1,64}$/.test(id) || ids.has(id)) continue;
    ids.add(id);
    out.push({
      id, kind, page, lang: item.lang === 'ko' ? 'ko' : 'orig', text,
      at: Number.isFinite(Number(item.at)) ? Number(item.at) : 0,
    });
  }
  return out.slice(-READER_NOTES_MAX);
}

// 같은 종류·페이지·언어·문장이면 새로 쌓지 않는다. 상한을 넘으면 가장 오래된 것부터 버리고,
// 버린 수를 dropped로 돌려준다(호출부가 알린다).
export function addReaderNote(items, note, max = READER_NOTES_MAX) {
  const list = Array.isArray(items) ? items : [];
  const [clean] = normalizeReaderNotes([note]);
  if (!clean) return { items: list, note: null, added: false };
  const dup = list.find((n) => n.kind === clean.kind && n.page === clean.page
    && n.lang === clean.lang && n.text === clean.text);
  if (dup) return { items: list, note: dup, added: false };
  const next = [...list, clean];
  const dropped = Math.max(0, next.length - Math.max(1, max));
  return { items: next.slice(dropped), note: clean, added: true, dropped };
}

export function removeReaderNote(items, id) {
  return (Array.isArray(items) ? items : []).filter((n) => n.id !== id);
}

export function readerNoteKindLabel(kind) { return NOTE_KIND_LABEL[kind] || '메모'; }

export function readerNoteLabel(note) {
  return `${readerNoteKindLabel(note.kind)} · ${notePlace(note)}`;
}

// 문답은 고른 문장이 아니라 페이지에 대한 것이라 언어를 적지 않는다.
function notePlace(note) {
  return note.kind === 'answer' ? `${note.page}페이지`
    : `${note.page}페이지 · ${NOTE_LANG_LABEL[note.lang] || '원문'}`;
}

// 긴 글을 max자(UTF-16) 안으로 — 서로게이트 쌍을 반으로 자르지 않는다.
function cutText(text, max) {
  return text.length <= max ? text : text.slice(0, max).replace(/[\uD800-\uDBFF]$/, '').trimEnd();
}

const ANSWER_NOTE_QUESTION_MAX = 300;

// 문답 하나를 메모 문장으로. cut이면 상한 때문에 답변이나 질문을 잘랐다.
export function answerNoteText(question, answer) {
  const asked = String(question).trim();
  const head = `Q. ${cutText(asked, ANSWER_NOTE_QUESTION_MAX)}\nA. `;
  const full = head + String(answer).trim();
  const text = cutText(full, READER_NOTE_MAX_CHARS);
  return { text, cut: text !== full || asked.length > ANSWER_NOTE_QUESTION_MAX };
}

// Markdown 줄머리에서 제목·목록·인용으로 해석될 문자를 무력화한다.
function escapeMarkdownLineStart(text) {
  return String(text).replace(/^(\s*)([#>+*-]|\d+[.)])/, '$1\\$2');
}

// 메모 Markdown 내보내기. 페이지 순(같은 페이지는 저장 순)으로 묶는다.
export function readerNotesMarkdown(title, items) {
  const notes = normalizeReaderNotes(items).sort((a, b) => a.page - b.page || a.at - b.at);
  const lines = [`# ${String(title || '문서').trim() || '문서'} — 메모`, ''];
  if (!notes.length) lines.push('저장한 메모가 없습니다.', '');
  for (const kind of ['citation', 'highlight', 'answer', 'memo']) {
    const group = notes.filter((n) => n.kind === kind);
    if (!group.length) continue;
    lines.push(`## ${NOTE_KIND_LABEL[kind]} (${group.length})`, '');
    for (const n of group) {
      const quote = kind === 'answer' ? n.text.split('\n') : n.text.split('\n').map(escapeMarkdownLineStart);
      lines.push(...quote.map((line) => `> ${line}`.trimEnd()), '', `— ${notePlace(n)}`, '');
    }
  }
  return `${lines.join('\n').trimEnd()}\n`;
}

// 서버가 렌더한 문서 조각 속 이미지 주소를 그대로 불러도 되는가 (순수 — tests/에서 검증).
// OCR·텍스트 레이어 마크다운의 ![](https://tracker.example/p.png)는 그대로 <img>가 되어,
// 문서를 여는 순간 사용자 IP·열람 시각을 제3자(또는 LAN 기기)에 알린다(frontend-3).
// 같은 출처(서버가 다시 쓴 /api/jobs/…/files/images/…)와 data:image·blob:만 허용한다.
export function imageSrcAllowed(src, pageOrigin) {
  const raw = String(src == null ? '' : src).trim();
  if (!raw) return true; // 빈 src는 요청을 만들지 않는다
  if (/^data:image\//i.test(raw) || /^blob:/i.test(raw)) return true;
  let url;
  try {
    url = new URL(raw, `${pageOrigin}/`);
  } catch (_) {
    return false;
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') return false;
  return url.origin === pageOrigin;
}

// 원문·한국어 대조 PDF 내보내기 버튼 노출 판정.
// 지금 읽고 내려받을 수 있는 한국어 번역본이 있으면 'done', 없으면 실제 번역 상태.
// 다시 번역하는 동안 서버는 이전 성공본(last_success)을 계속 내주므로 화면도 그대로 둔다.
export function readableTranslation(s) {
  return s.translateState === 'running' && s.lastSuccess ? 'done' : s.translateState;
}

// 보임 ⇔ 잡 done ∧ 번역 done ∧ hasLayout !== false (필드 부재는 fail-open —
// 서버 409가 최후 방어). 번역이 없어 숨겨질 때는 그대로 숨김 유지 — 다음 행동
// 안내는 다운로드 행의 번역 UI가 이미 담당한다.
export function pdfExportState(jobStatus, koStatus, hasLayout) {
  if (jobStatus !== 'done') return { visible: false, reason: 'job-not-done' };
  if (koStatus !== 'done') return { visible: false, reason: 'translation-missing' };
  if (hasLayout === false) return { visible: false, reason: 'no-layout' };
  return { visible: true, reason: '' };
}

// HTML(한국어)는 좌표 레이아웃이 없어도 번역 완료만 되면 내보낼 수 있다.
// PDF와 조건을 분리해 figure_only 엔진에서도 명시적인 한국어 HTML을 제공한다.
export function translatedHtmlExportState(jobStatus, koStatus) {
  if (jobStatus !== 'done') return { visible: false, reason: 'job-not-done' };
  if (koStatus !== 'done') return { visible: false, reason: 'translation-missing' };
  return { visible: true, reason: '' };
}

/* ── 503(바쁨) 제한 재시도 + 산출물 조회 실패 분류 (순수 — tests/에서 검증) ────────
 * 서버 계약: 503 + Retry-After = 빌드·예열·내보내기 대기열이 바쁘다 → 기다렸다 다시
 * 시도하면 된다. 404/409만 "그 산출물이 없다/쓸 수 없다"는 확정 답이다. 그 밖의 실패
 * (네트워크·5xx)는 일시 장애다 — 한국어 보기에서 이것을 "번역본 없음"으로 오해해
 * 전역 언어를 원문으로 되돌리면, 번역은 멀쩡한데 사용자가 한국어를 다시 눌러야 한다.
 */
export function langFetchVerdict(status) {
  const code = Math.floor(Number(status)) || 0;
  if (code >= 200 && code < 300) return 'ok';
  if (code === 404 || code === 409) return 'missing';
  if (code === 503) return 'busy';
  return 'error';
}

export const BUSY_RETRY_MAX = 4;              // 바쁨 응답 뒤 자동 재시도 횟수 상한
const BUSY_RETRY_BACKOFF_S = [5, 10, 20, 30]; // Retry-After가 없거나 깨졌을 때의 대기
const BUSY_RETRY_CAP_S = 60;                  // 거대 Retry-After로 화면이 오래 묶이지 않게

// attempt번째(0부터) 바쁨 응답 뒤 기다릴 초. 0이면 더 재시도하지 않는다.
// Retry-After는 delta-seconds와 HTTP-date를 모두 받는다(RFC 9110). 대기는 항상 1..60초.
export function busyRetryDelay(status, retryAfter, attempt = 0, maxAttempts = BUSY_RETRY_MAX,
  nowMs = Date.now()) {
  if (langFetchVerdict(status) !== 'busy') return 0;
  const n = Math.max(0, Math.floor(Number(attempt)) || 0);
  if (n >= Math.max(0, Math.floor(Number(maxAttempts)) || 0)) return 0;
  let seconds = BUSY_RETRY_BACKOFF_S[Math.min(n, BUSY_RETRY_BACKOFF_S.length - 1)];
  const raw = retryAfter == null ? '' : String(retryAfter).trim();
  if (/^\d+$/.test(raw)) {
    if (Number(raw) > 0) seconds = Number(raw);
  } else if (/[a-z]/i.test(raw)) {
    const at = Date.parse(raw);
    if (Number.isFinite(at)) seconds = (at - Number(nowMs)) / 1000;
  }
  return Math.min(BUSY_RETRY_CAP_S, Math.max(1, Math.ceil(seconds)));
}

// 바쁨 대기 중 안내 문구 (예: '한국어 레이아웃 준비 중… 30초 뒤 다시 시도합니다 (1/4)').
export function busyWaitMessage(label, seconds, attempt, max) {
  return `${label} 준비 중… ${seconds}초 뒤 다시 시도합니다 (${attempt}/${max})`;
}

// PDF 다운로드도 같은 계약이다. 번역 직후 첫 클릭은 예열 빌드(큰 문서는 60초 이상)를
// 기다리므로, 한 번만 대신 눌러 주면 빌드가 끝나기 전에 오류 토스트로 끝난다.
// 바쁨 재시도와 같은 상한까지 기다린다. 0을 돌려주면 재시도하지 않는다.
export const PDF_RETRY_MAX = BUSY_RETRY_MAX;

export function pdfRetryDelay(status, retryAfter, attempt = 0) {
  return busyRetryDelay(status, retryAfter, attempt, PDF_RETRY_MAX);
}

// 다운로드 진행 문구. Content-Length가 없으면(청크 전송) 퍼센트를 만들 수 없으므로
// 받은 양을 MB로 보여 준다 — 어느 쪽이든 "멈춰 있지 않다"가 보여야 한다.
export function pdfProgressLabel(received, total) {
  if (total > 0) {
    const pct = Math.max(0, Math.min(100, Math.round((received / total) * 100)));
    return `내려받는 중… ${pct}%`;
  }
  return `내려받는 중… ${(Math.max(0, received) / 1048576).toFixed(1)}MB`;
}

// PDF 응답의 숫자형 생성 리포트 → 사용자에게 보여 줄 짧은 무손실 요약.
// 서버는 비ASCII 경고 본문을 헤더에 싣지 않고 개수만 보내므로 문서 내용이
// 프록시 로그에 새지 않는다.
export function pdfReportMessage(report) {
  const n = (v) => {
    const x = Math.floor(Number(v));
    return Number.isFinite(x) && x >= 0 ? x : 0;
  };
  const r = report || {};
  const replaced = n(r.replaced);
  const kept = n(r.kept);
  const relocated = n(r.relocated);
  const tableCells = n(r.tableCells);
  const warnings = n(r.warnings);
  const specialistKept = n(r.specialistKept);
  const rasterErased = n(r.rasterErased);
  const details = [`번역 ${replaced}개 블록`];
  if (tableCells) details.push(`표 ${tableCells}개 셀`);
  if (rasterErased) details.push(`스캔 원문 ${rasterErased}개 블록 지움`);
  if (relocated) details.push(`충돌 없이 ${relocated}개 재배치`);
  if (kept) details.push(`원문 ${kept}개 보존`);
  if (specialistKept) details.push(`전문 조판 ${specialistKept}개 원형 보존`);
  if (warnings) details.push(`주의 ${warnings}건`);
  return `PDF 생성 완료: ${details.join(' · ')}`;
}

/* ── PDF 생성 리포트 상세 (순수 — tests/에서 검증) ───────────────────────────────
 * 서버는 export.{lang}.report.json에 PdfExportResult.report()를 남긴다
 * (backend/app/pipeline/pdf_export/report.py): {format_version, replaced, kept, relocated,
 * table_cells_replaced, listing_lines_replaced, raster_blocks_erased, specialist_kept,
 * kept_reasons, warning_count, warnings(앞 50건)}. 응답 헤더(X-UOCR-PDF-*)에는 숫자만 실린다 —
 * 원문 보존 사유와 주의 문장은 JSON 리포트(GET /api/jobs/{id}/pdf/report?lang=)에서만 온다.
 */
export const PDF_KEPT_LABELS = {
  unchanged: '번역문이 원문과 같음',
  no_rect: '블록 좌표 없음',
  figure_text: '그림 위 텍스트',
  ambiguous_source: '지울 원문 위치가 모호함',
  listing_line_unaligned: '원문 줄 위치 정렬 실패(그 줄만 원문)',
  listing_line_no_fit: '목록·코드 줄 공간 부족',
  no_fit: '공간 부족',
  flattened_no_fit: '가로 평탄화 블록 리플로우 실패',
  table_grid_untrusted: '표 격자 추정 실패',
  table_cell_no_fit: '표 칸 공간 부족',
  vertical: '세로쓰기',
  page_source_mismatch: '다른 쪽 내용과 겹쳐 건너뛴 페이지',
  form_field: '양식 필드의 값이거나 필드와 겹침',
  outlined_text: '글자가 윤곽선·그림이라 지울 수 없음',
  page_user_unit: '페이지 배율(UserUnit) 미지원으로 건너뜀',
};
const PDF_PRESERVE_TYPE_LABELS = { ref_text: '참고문헌', header: '머리글', footer: '바닥글', page_number: '쪽 번호' };
export const PDF_REPORT_MAX_WARNINGS = 50;

// 보존 사유 키 → 한국어. 'preserve_type:<유형>'(원문 그대로 두는 블록 유형)과
// 'preserved:<사유>'(번역 단계가 일부러 남긴 코드·식별자 등)는 접두사로 읽고, 모르는 키는
// 그대로 보인다 — 새 사유가 생겨도 개수를 잃지 않는다.
export function pdfKeptReasonLabel(key) {
  const k = String(key);
  if (Object.prototype.hasOwnProperty.call(PDF_KEPT_LABELS, k)) return PDF_KEPT_LABELS[k];
  if (k.startsWith('preserve_type:')) {
    const type = k.slice('preserve_type:'.length);
    return `원문 유지 대상(${PDF_PRESERVE_TYPE_LABELS[type] || type})`;
  }
  if (k.startsWith('preserved:')) return `번역 단계에서 보존(${k.slice('preserved:'.length)})`;
  return k;
}

// 서버 경고의 'p3: …' 페이지 표기를 화면 문구('3페이지: …')로 바꾼다.
function pdfWarningText(entry) {
  const text = noteText(entry);
  return text.replace(/^p(\d{1,5}):\s*/, '$1페이지: ');
}

// report() 사전 → 토스트 한 줄(message)과 상세 목록(lines: 정보, warnings: 주의 문장).
// 비정상 값은 0·빈 목록으로 방어하고, 서버가 앞 50건만 싣는 경고의 나머지 수는
// moreWarnings로 알린다.
export function pdfReportDetails(report) {
  const r = report && typeof report === 'object' ? report : {};
  const n = (v) => {
    const x = Math.floor(Number(v));
    return Number.isFinite(x) && x >= 0 ? x : 0;
  };
  const specialist = r.specialist_kept && typeof r.specialist_kept === 'object'
    ? Object.values(r.specialist_kept).reduce((acc, v) => acc + n(v), 0) : 0;
  const warnings = [];
  const seen = new Set();
  for (const entry of Array.isArray(r.warnings) ? r.warnings : []) {
    const text = pdfWarningText(entry);
    if (!text || seen.has(text)) continue;
    seen.add(text);
    warnings.push(text);
    if (warnings.length >= PDF_REPORT_MAX_WARNINGS) break;
  }
  const warningCount = Math.max(n(r.warning_count), warnings.length);
  const kept = n(r.kept);
  const message = pdfReportMessage({
    replaced: r.replaced, kept, relocated: r.relocated, tableCells: r.table_cells_replaced,
    warnings: warningCount, specialistKept: specialist, rasterErased: r.raster_blocks_erased,
  });
  const lines = [];
  const raster = n(r.raster_blocks_erased);
  if (raster) {
    lines.push(`스캔(이미지) 원문 ${raster}개 블록은 픽셀을 바탕색으로 덮고 번역을 넣었습니다`);
  }
  const listing = n(r.listing_lines_replaced);
  if (listing) lines.push(`목록·코드 ${listing}줄은 원문 줄 위치에 맞춰 조판했습니다`);
  const keptPairs = reasonPairs(r.kept_reasons);
  if (keptPairs.length) {
    lines.push(`원문 보존 사유 — ${keptPairs.map(([key, c]) => `${pdfKeptReasonLabel(key)} ${c}`).join(' · ')}`);
  }
  return {
    message,
    tone: kept || warningCount ? 'warn' : '',
    lines,
    warnings,
    moreWarnings: Math.max(0, warningCount - warnings.length),
  };
}

// 대조 PDF 주소(/api/jobs/<id>/pdf?lang=ko&view=dual) → 같은 잡·언어의 JSON 리포트 주소.
// 다른 모양의 주소는 null — 리포트 없이 헤더 요약만 쓴다.
export function pdfReportUrl(pdfUrl) {
  const m = /^(\/api\/jobs\/[^/?#]+\/pdf)(?:\?([^#]*))?$/.exec(String(pdfUrl || ''));
  if (!m) return null;
  const lang = new URLSearchParams(m[2] || '').get('lang') || 'ko';
  return `${m[1]}/report?lang=${encodeURIComponent(lang)}`;
}

/* ── 번역 결과: "왜 이 문단이 원문 그대로인가" 요약 ────────────────────────
 * 서버는 translations/{lang}/report.json에 사유별 집계를 남기고, GET
 * /jobs/{id}/translate/state 가 skip_reasons·kept_reasons·reference_rule을 병합해
 * 준다(backend/app/api.py: _TRANSLATE_REASON_KEYS). SSE done 이벤트에는 counts
 * (total·translated·cached·skipped·kept_original)가 실린다. 둘 중 무엇이 오든
 * 같은 요약으로 접는다 — 사용자가 "번역이 안 된 문단"의 개수와 이유를 알 수 있게.
 */
export const TRANSLATE_KEPT_LABELS = {
  'gate-rejected': '번역 품질 기준 미달',
  'placeholder-mismatch': '수식·태그 자리표시자 불일치',
  'empty-output': '빈 응답',
  'api-rejected': 'API 거절',
  'content-policy': '번역 API 안전 필터 거부',
  truncated: '출력 잘림',
  timeout: '응답 시간 초과',
  'degenerate-output': '같은 출력 반복(축퇴)',
  'markdown-structure': 'Markdown 구조 불일치',
  unknown: '원인 미상',
};
export const TRANSLATE_SKIP_LABELS = {
  references: '참고문헌',
  'already-korean': '이미 한국어',
  'non-linguistic': '수식·기호만',
  identifier: '식별자·코드',
  'identifier-list': '식별자 목록',
  code: '코드',
  unreadable: '인식 못 한 줄',
};

// {사유: 개수} → [[사유, 개수]] 내림차순. 비정상 값·0은 버린다.
export function reasonPairs(raw) {
  if (!raw || typeof raw !== 'object') return [];
  const pairs = [];
  for (const key of Object.keys(raw)) {
    const n = Math.floor(Number(raw[key]));
    if (Number.isFinite(n) && n > 0) pairs.push([String(key), n]);
  }
  pairs.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  return pairs;
}

export function reasonText(pairs, labels) {
  return pairs.map(([key, n]) => `${labels[key] || key} ${n}`).join(' · ');
}

// translate/state(또는 done 이벤트·report.json) 페이로드 → 표시용 요약.
// 근거가 하나도 없으면(구버전 잡·리포트 없음) null — 호출자는 칩을 숨긴다.
export function translateKeptSummary(data) {
  const d = data && typeof data === 'object' ? data : null;
  if (!d) return null;
  if (d.no_targets) {
    const reason = d.no_target_reason || '번역할 영어 문장이 없습니다. 원문을 유지합니다.';
    return { kept: 0, skipped: d.skipped || 0, total: 0, text: '영어 번역 대상 0개', detail: reason, tone: '' };
  }
  const counts = d.counts && typeof d.counts === 'object' ? d.counts : null;
  const keptPairs = reasonPairs(d.kept_reasons);
  const skipPairs = reasonPairs(d.skip_reasons);
  const keptIds = Array.isArray(d.kept_original) ? d.kept_original.length : 0; // report.json의 목록
  const hasReasons = !!(d.kept_reasons && typeof d.kept_reasons === 'object')
    || !!(d.skip_reasons && typeof d.skip_reasons === 'object') || keptIds > 0;
  if (!counts && !hasReasons) return null;
  const num = (v) => {
    const n = Math.floor(Number(v));
    return Number.isFinite(n) && n > 0 ? n : 0;
  };
  const sum = (pairs) => pairs.reduce((acc, [, n]) => acc + n, 0);
  // 사유별 합과 총계 중 큰 값 — 한쪽만 오는 페이로드에서도 개수를 잃지 않는다.
  const kept = Math.max(num(counts && counts.kept_original), sum(keptPairs), keptIds);
  const skipped = Math.max(num(counts && counts.skipped), sum(skipPairs));
  const total = num(counts && counts.total) || num(d.total);

  let text;
  if (kept && skipped) text = `원문 유지 ${kept} · 건너뜀 ${skipped}`;
  else if (kept) text = `원문 유지 ${kept}`;
  else if (skipped) text = `건너뜀 ${skipped}`;
  else text = '전부 번역됨';

  const lines = [];
  if (kept) {
    const why = reasonText(keptPairs, TRANSLATE_KEPT_LABELS);
    lines.push(`번역이 실패해 원문 그대로 남은 문단 ${kept}개${why ? ` — ${why}` : ''}`);
  }
  if (skipped) {
    const why = reasonText(skipPairs, TRANSLATE_SKIP_LABELS);
    lines.push(`의도적으로 번역하지 않은 문단 ${skipped}개${why ? ` — ${why}` : ''}`);
  }
  if (!kept && !skipped) lines.push('모든 문단이 한국어로 교체되었습니다.');
  if (total) lines.push(`총 ${total}개 문단`);
  const notes = translateWarnings(d).length;
  if (notes) lines.push(`번역 참고 사항 ${notes}건`); // 목록은 결과 화면의 '번역 참고 사항'
  return { kept, skipped, total, text, detail: lines.join('\n'), tone: kept ? 'warn' : '' };
}

// translate/state(report.json 병합)의 warnings → 표시용 목록. 캐시 전량 무효화(재번역 비용)·
// 용어집 판정 실패·참고문헌 규칙 불일치·API 성공 0건처럼 결과는 나왔지만 알아야 할 사항이다.
// 필드가 없거나(구버전 서버) 비정상이면 빈 목록. 문자열(또는 {message|text})만 받고, 같은
// 문장은 한 번만, 길이·개수는 묶는다.
export const TRANSLATE_WARNING_MAX_ITEMS = 50;

export function translateWarnings(data) {
  const raw = data && typeof data === 'object' && Array.isArray(data.warnings) ? data.warnings : [];
  const out = [];
  const seen = new Set();
  for (const entry of raw) {
    const text = noteText(entry);
    if (!text || seen.has(text)) continue;
    seen.add(text);
    out.push(text);
    if (out.length >= TRANSLATE_WARNING_MAX_ITEMS) break;
  }
  return out;
}

// 진행 페이로드 → 진행바 좌측 문구 (순수 — frontend/tests/에서 검증).
// note(모델 로딩 대기 등)가 있으면 최우선, 없으면 queued는 대기열 문구, 그 외 phase 라벨.
export function progressPhaseText(p, status, queuePosLabel) {
  if (p && typeof p.note === 'string' && p.note) return p.note;
  if (status === 'queued') return queuePosLabel || '대기중';
  return (p && PHASE_LABELS[p.phase]) || '처리 중';
}

// 끝난 작업의 읽지 못한 쪽만 다시 읽는 동안 서버는 status를 queued·running으로 알리면서 이전
// 결과를 그대로 내준다(rereading). 화면에서는 끝난 작업이다 — 다시 읽기의 상태는 reread로 옮긴다.
// 이 표시가 없는 서버의 작업은 그대로 둔다.
export function splitReread(job) {
  if (!job || job.rereading !== true || !job.result || typeof job.result !== 'object'
      || !['queued', 'running'].includes(job.status)) return job;
  const { status, queue_position, progress } = job;
  return { ...job, status: 'done', reread: { status, queue_position, progress: progress || {} } };
}

// 다시 읽기 진행 줄에 적을 것. 서버는 다시 읽을 쪽을 하나씩 청크로 센다.
export function rereadProgress(reread) {
  const p = reread.progress || {};
  const queued = reread.status === 'queued';
  const total = queued ? 0 : Number(p.total_chunks) || 0;
  const at = Math.min(total, Number(p.chunk) || 0);
  const text = typeof p.note === 'string' && p.note ? p.note
    : queued ? `읽지 못한 쪽을 다시 읽으려고 기다리는 중${queuePlace(reread.queue_position)}`
      : '읽지 못한 쪽을 다시 읽는 중';
  return {
    text,
    count: at ? `${at} / ${total}쪽` : '',
    percent: at ? ((at - 1) / total) * 100 : null, // at번째 쪽을 읽고 있다. null = 아직 모른다
  };
}

// 끝난 작업의 결과가 화면에 그린 것과 달라졌는가. 끝난 결과는 읽지 못한 쪽을 새로 읽었을 때만
// 바뀌고, 그때 failed_pages가 줄어든다. 필드가 없는 서버는 알 수 없으니 그대로 둔다.
export function resultChanged(rendered, job) {
  if (!Array.isArray(rendered?.failed_pages) || !Array.isArray(job?.failed_pages)) return false;
  return failedPages(rendered).join() !== failedPages(job).join();
}

const queuePlace = (pos) => (Number.isInteger(pos) && pos >= 1 ? ` · ${pos}번째` : '');

// 잡 상태 라벨 (순수 — frontend/tests/에서 직접 검증). queued 잡에 선택 필드
// queue_position(1-base, 큐 앞의 queued 잡 수 + 1)이 있으면 '대기중 · N번째'.
// 필드 부재(구버전 서버·SSE 스냅샷)·비정상 값은 기존 라벨 그대로 — 안전 폴백.
export function statusLabel(job) {
  const status = (job && job.status) || 'queued';
  const reread = job && job.reread;
  if (reread) {
    return reread.status === 'queued' ? `다시 읽기 대기${queuePlace(reread.queue_position)}` : '다시 읽는 중';
  }
  const base = STATUS_LABELS[status] || status;
  return status === 'queued' ? base + queuePlace(job && job.queue_position) : base;
}

/* ── 잡 품질 경고/참고 (순수 — tests/에서 검증) ─────────────────────────────
 * 서버는 실제 품질 저하(실패 플레이스홀더·텍스트 레이어 복구·충실도 예산 소진·페이지
 * 경계 불일치·흰 페이지 대체 …)를 job.warnings(문자열 목록)에 남긴다. 정보성 메모를
 * 분리한 job.notices가 생길 수 있고(Phase 2), 항목이 {level, message} 객체로 바뀔 수도
 * 있다 — 둘 다 받아들이고, level이 info인 경고 항목은 참고로 옮긴다.
 */
export const JOB_NOTE_MAX_ITEMS = 200;
const JOB_NOTE_MAX_CHARS = 1000;

function noteText(entry) {
  const raw = typeof entry === 'string' ? entry
    : (entry && typeof entry === 'object' ? (entry.message ?? entry.text ?? '') : '');
  return String(raw).trim().slice(0, JOB_NOTE_MAX_CHARS);
}

function noteIsInfo(entry) {
  return !!entry && typeof entry === 'object'
    && /^(info|notice|note)$/i.test(String(entry.level || entry.severity || ''));
}

export function jobNotices(job) {
  const warnings = [];
  const notices = [];
  const seen = new Set();
  const push = (list, entry) => {
    const text = noteText(entry);
    if (!text || seen.has(text) || list.length >= JOB_NOTE_MAX_ITEMS) return;
    seen.add(text);
    list.push(text);
  };
  const j = job && typeof job === 'object' ? job : {};
  for (const entry of Array.isArray(j.warnings) ? j.warnings : []) {
    push(noteIsInfo(entry) ? notices : warnings, entry);
  }
  for (const entry of Array.isArray(j.notices) ? j.notices : []) push(notices, entry);
  return { warnings, notices };
}

// 경고 문장 속 페이지 언급을 리더 이동 링크 조각으로 나눈다.
//   '3페이지: …', '3–5페이지: …'(첫 쪽으로), '건너뛴 페이지: 3, 5, 7 (…)'(각 번호)
// '2/10페이지 렌더에 실패'처럼 분수의 분모는 페이지 언급이 아니다 — 링크하지 않는다.
// 반환: [{type:'text', value} | {type:'page', page, value}] (이어 붙이면 원문 그대로).
// ⚠ 정규식 lookbehind(후방 탐색)를 쓰지 않는다 — Safari 16.4 미만은 정규식 리터럴의 lookbehind를
// 모듈 파싱 단계의 SyntaxError로 거절해, core.js를 정적으로 가져오는 앱 전체가 빈 화면이
// 됐다(frontend-5). 앞 글자는 매치 뒤에 직접 보고, 거절하면 다음 글자부터 다시 찾는다(같은 결과).
export function warningSegments(text) {
  const s = String(text == null ? '' : text);
  const spans = [];
  const single = /(\d{1,5})(?:\s*[–—-]\s*\d{1,5})?페이지/g;
  let m;
  while ((m = single.exec(s)) !== null) {
    if (m.index > 0 && /[\d/.]/.test(s[m.index - 1])) { // 분수의 분모·소수·더 긴 수의 꼬리
      single.lastIndex = m.index + 1;
      continue;
    }
    spans.push({ start: m.index, end: m.index + m[0].length, page: Number(m[1]) });
  }
  const listed = /페이지:\s*((?:\d{1,5}\s*,\s*)*\d{1,5})(?![\d/])/g;
  while ((m = listed.exec(s)) !== null) {
    let at = m.index + m[0].length - m[1].length;
    for (const part of m[1].split(',')) {
      const offset = part.search(/\d/);
      const digits = part.trim();
      spans.push({ start: at + offset, end: at + offset + digits.length, page: Number(digits) });
      at += part.length + 1;
    }
  }
  spans.sort((a, b) => a.start - b.start);
  const out = [];
  let pos = 0;
  for (const span of spans) {
    if (span.start < pos || !(span.page >= 1)) continue;
    if (span.start > pos) out.push({ type: 'text', value: s.slice(pos, span.start) });
    out.push({ type: 'page', page: span.page, value: s.slice(span.start, span.end) });
    pos = span.end;
  }
  if (pos < s.length || !out.length) out.push({ type: 'text', value: s.slice(pos) });
  return out;
}

/* ── 작업 목록 페이지 (순수 — tests/에서 검증) ─────────────────────────────────
 * GET /api/jobs?limit=1..500&before=<잡 ID> → {jobs, has_more, total}. 인자 없이 부르면
 * 예전과 같은 최신 50건이다. 예전 목록은 최신 50건 고정이라 51번째부터의 잡은 UI에서
 * 보이지도 지워지지도 않았다. before 잡이 그사이 지워졌으면 422 — 처음부터 다시 받는다.
 */
export const JOB_LIST_PAGE = 50;        // 기본 창이자 '더 보기' 한 번에 더하는 줄 수
export const JOB_LIST_LIMIT_MAX = 500;  // 서버 limit 상한 — 넘는 창은 before 커서로 잇는다

export function jobListUrl(limit = JOB_LIST_PAGE, before = null, q = '') {
  const n = Math.min(JOB_LIST_LIMIT_MAX, Math.max(1, Math.floor(Number(limit)) || JOB_LIST_PAGE));
  // 기본 창은 예전 URL 그대로 — 구버전 서버·프록시 캐시 규칙과도 같다.
  if (n === JOB_LIST_PAGE && !before && !q) return '/api/jobs';
  const query = new URLSearchParams({ limit: String(n) });
  if (before) query.set('before', String(before));
  if (q) query.set('q', q);
  return `/api/jobs?${query}`;
}

// 파일명 검색어 — 서버와 같은 규칙(NFC, 대소문자 무시, 부분 일치)으로 맞춘다. macOS에서 온
// 파일명은 한글 자모가 분해돼 있어(NFD) 그대로 비교하면 같은 글자를 못 찾는다.
export function jobQueryText(value) {
  return String(value ?? '').normalize('NFC').trim();
}

export function jobMatchesQuery(job, q) {
  const fold = (text) => jobQueryText(text).toLowerCase();
  return fold(job && job.filename).includes(fold(q));
}

// 목록 응답 정규화. has_more·total이 없는 구버전 서버는 '뒤에 더 없음'으로 본다
// ('더 보기'를 숨긴다). job_id 없는 항목은 키 기반 목록을 깨므로 버린다.
export function normalizeJobPage(data) {
  const d = data && typeof data === 'object' ? data : {};
  const jobs = Array.isArray(d.jobs)
    ? d.jobs.filter((j) => j && typeof j === 'object' && typeof j.job_id === 'string' && j.job_id)
      .map(splitReread)
    : [];
  const total = Math.floor(Number(d.total));
  return {
    jobs,
    hasMore: d.has_more === true,
    total: Number.isFinite(total) && total >= 0 ? total : null,
  };
}

// 지금 목록 뒤에 다음 쪽을 잇는다 — 폴링 사이 새 잡이 생겨 경계가 밀리면 같은 잡이 두 쪽에
// 걸칠 수 있어 이미 있는 잡은 건너뛴다(순서는 그대로).
export function appendJobPage(current, incoming) {
  const seen = new Set((current || []).map((j) => j.job_id));
  const added = (incoming || []).filter((j) => !seen.has(j.job_id) && seen.add(j.job_id));
  return (current || []).concat(added);
}

// '더 보기' 버튼 문구 — 전체 수를 알면 지금 보이는 수와 함께 적는다.
export function jobListMoreLabel(shown, total) {
  const n = Math.max(0, Math.floor(Number(shown)) || 0);
  const all = Math.floor(Number(total));
  return Number.isFinite(all) && all > n ? `더 보기 (${n}/${all})` : '더 보기';
}

// 작업 목록 한 줄의 표시 서명 (순수 — tests/에서 검증). 5초 목록 폴링은 서명이 바뀐
// 줄만 제자리에서 갱신하고, 전부 같으면 DOM을 건드리지 않는다 — 목록 안 키보드
// 포커스(2단계 삭제 무장 포함)와 스크린리더 위치가 폴링마다 날아가지 않게.
export function jobRowSignature(job, active) {
  const j = job || {};
  return JSON.stringify([
    String(j.job_id || ''), String(j.filename || ''), j.status || 'queued', statusLabel(j),
    String(j.created_at || ''), fmtJobTime(j.created_at), j.workflow || 'reader', !!active, jobNotices(j).warnings.length,
  ]);
}

// 작업 시각 표시 — 오늘은 'HH:MM', 다른 날은 'MM.DD HH:MM', 다른 해는 연도까지. 작업은 기본으로
// 계속 보관되므로 시각만으로는 며칠 간격으로 올린 같은 이름의 문서를 구별할 수 없다.
const pad2 = (n) => String(n).padStart(2, '0');

export function fmtJobTime(iso, now = new Date()) {
  const d = iso ? new Date(iso) : null;
  if (!d || isNaN(d.getTime())) return '';
  const time = `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
  const day = `${pad2(d.getMonth() + 1)}.${pad2(d.getDate())}`;
  if (d.getFullYear() !== now.getFullYear()) return `${d.getFullYear()}.${day} ${time}`;
  return d.getMonth() === now.getMonth() && d.getDate() === now.getDate() ? time : `${day} ${time}`;
}

// 실패 표시로 남은 쪽 번호(1부터). 필드가 없는 서버·옛 작업은 빈 목록.
export function failedPages(job) {
  const pages = job && Array.isArray(job.failed_pages) ? job.failed_pages : [];
  return [...new Set(pages.filter((n) => Number.isInteger(n) && n >= 1))].sort((a, b) => a - b);
}

// 서버(runner.py)가 변환하지 못한 쪽 자리에 넣는 줄.
const FAILED_PAGE_LINE = /^> ⚠️ 이 페이지는 변환에 실패했습니다$/m;

// 원문 Markdown에 변환한 쪽이 하나라도 있는가. 실패 표시와 페이지 구분자뿐이면 거짓이다.
// 구분자는 설정으로 바뀌고 응답에 실리지 않는다 — 실패 표시 사이가 모두 같고 한 줄을 넘지
// 않으면 구분자로 본다(사이에 변환한 쪽이 있으면 구분자 두 개와 본문이라 세 줄 이상이다).
export function hasConvertedPage(markdown) {
  const gaps = String(markdown || '').split(FAILED_PAGE_LINE).map((gap) => gap.trim());
  const first = gaps.shift();
  const last = gaps.pop();
  return !!first || !!last || gaps.some((gap) => gap !== gaps[0] || gap.includes('\n'));
}

const FAILED_PAGES_SHOWN = 10;

export function failedPagesText(pages) {
  const rest = pages.length - FAILED_PAGES_SHOWN;
  // '2쪽을 못 읽었다'는 쪽 번호인지 쪽수인지 헷갈린다 — 번호만 나열하고 수는 버튼에 적는다
  return `읽지 못한 쪽 번호: ${pages.slice(0, FAILED_PAGES_SHOWN).join(', ')}${rest > 0 ? ` 외 ${rest}개` : ''}`;
}

// 다시 시도 버튼 문구. 서버가 받아 주지 않는 작업(retryable 아님·필드 없음)이면 ''.
export function jobRetryLabel(job) {
  if (!job || job.retryable !== true) return '';
  if (job.status === 'error' || job.status === 'canceled') return '이어서 다시 시도';
  const count = job.status === 'done' ? failedPages(job).length : 0;
  return count ? `실패한 ${count}쪽 다시 읽기` : '';
}

export function fmtFullTime(iso) {
  const d = iso ? new Date(iso) : null;
  if (!d || isNaN(d.getTime())) return '';
  return `${d.getFullYear()}.${pad2(d.getMonth() + 1)}.${pad2(d.getDate())} `
    + `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
}

export function fmtBytes(n) {
  if (!Number.isFinite(n) || n < 0) return '';
  const units = ['B', 'KB', 'MB', 'GB'];
  let v = n, i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
  const decimals = i > 0 && v < 10 ? 1 : 0;
  return `${v.toFixed(decimals)} ${units[i]}`;
}

// health 응답에서 엔진 capability를 추출하는 순수 코어 (tests에서 직접 검증).
// 구버전 서버(capabilities 부재)는 모두 undefined — 소비처는 기존 UI 그대로 동작.
export function healthCapabilities(d) {
  const caps = (d && d.capabilities && typeof d.capabilities === 'object') ? d.capabilities : {};
  return {
    engine: (d && typeof d.engine === 'string') ? d.engine : undefined,
    streamGranularity: typeof caps.stream_granularity === 'string' ? caps.stream_granularity : undefined,
    layoutCapability: typeof caps.layout === 'string' ? caps.layout : undefined,
  };
}

// health 응답의 운영 상태 요약 (순수 — tests/에서 검증).
//  · loadError: 프리로드가 실패해 모델이 없다(model_load_error). '로딩 중'과 구분해야
//    사용자가 끝없이 기다리지 않는다.
//  · workerDead: 워커 스레드가 죽었다(worker_alive=false) — 잡이 영원히 queued로 남는다.
// 필드가 없는 구버전 서버는 전부 정상으로 본다(fail-open).
export function healthStatus(d) {
  const data = d && typeof d === 'object' ? d : {};
  const raw = typeof data.model_load_error === 'string' ? data.model_load_error.trim() : '';
  const loadError = data.model_loaded === false && raw ? raw.slice(0, 300) : '';
  return {
    loading: data.model_loaded === false && !loadError
      && (data.preload_model !== false || !!data.worker_job_id || data.provider_health?.status === 'starting'),
    loadError,
    workerDead: data.worker_alive === false,
  };
}

// 다음 health 조회까지의 지연. 정상이어도 주기적으로 다시 물어 sidecar·워커의 사후 장애를
// 배지로 띄운다. 로딩·장애·연결 실패 중에는 더 자주 묻는다.
export const HEALTH_POLL_FAST_MS = 10_000;
export const HEALTH_POLL_SLOW_MS = 30_000;
export function healthPollDelay(d, failed = false) {
  if (failed) return HEALTH_POLL_FAST_MS;
  const st = healthStatus(d);
  if (st.loading || st.loadError || st.workerDead || providerIssue(d)) return HEALTH_POLL_FAST_MS;
  return HEALTH_POLL_SLOW_MS;
}

// sidecar provider 장애 요약 (순수). 문제 없으면 null.
// 메인 앱 health가 200이어도 provider가 죽어 있으면 사용자에게 알린다. sglang(Unlimited-OCR-2
// CUDA)의 'starting'은 한 번도 준비된 적 없는 sidecar의 정상 기동(모델 다운로드·CUDA 그래프
// 캡처)이라 장애가 아니다 — 그동안은 '모델 로딩 중…'이고, 대기 상한을 넘기면 model_load_error가
// 된다. 예전에는 local-sidecar만 봐서 sglang sidecar가 죽어도 '로딩 중'으로만 보였다.
const SIDECAR_PROVIDERS = new Set(['local-sidecar', 'sglang']);
const PROVIDER_FINE = new Set(['ok', 'ready', 'starting']);
export function providerIssue(d) {
  if (!d || !SIDECAR_PROVIDERS.has(d.provider)) return null;
  const ph = d.provider_health;
  if (!ph || typeof ph !== 'object' || PROVIDER_FINE.has(ph.status)) return null;
  return String(ph.error || ph.status || '알 수 없음');
}

// 잡 헤더 모델 칩 데이터 (순수). 구버전 잡(메타 없음)은 null → 칩 숨김.
export function jobModelChip(job) {
  if (!job) return null;
  const text = job.model_id || job.engine;
  if (!text) return null;
  const title = (job.model_id || '') +
    (job.model_revision ? ` @ ${String(job.model_revision).slice(0, 8)}` : '') +
    (job.engine ? ` · engine: ${job.engine}` : '') +
    (job.provider ? ` · ${job.provider}` : '');
  return { text, title };
}

// figure_only 엔진(본문 텍스트에 bbox 없음 → 레이아웃 재구성이 빈 흰 페이지)인지 판정 (순수).
// **그 잡을 실제로 변환한 엔진**이 현재 엔진일 때만 확신한다 — 엔진 메타가 없는 구 잡
// (이 기능 이전 변환 = 항상 full layout)이나 다른 엔진의 잡은 제외한다(거짓 판단보다 무표시).
export function docLayoutIsFigureOnly(layoutCapability, jobEngine, healthEngine) {
  return layoutCapability === 'figure_only' && !!jobEngine && jobEngine === healthEngine;
}

// 2단계 삭제 확인의 클릭 전이 (순수 — 테스트 대상). entries는 [key, owner] 쌍의
// 이터러블(owner = 물리 버튼), key는 이번 클릭의 키, owner는 클릭된 버튼.
// 클릭된 key가 이미 무장돼 있으면 confirm(실삭제), 아니면 같은 owner에 남은
// 옛 무장(잡 전환 뒤의 헤더 버튼 등)을 회수(clearKeys)하고 새로 무장한다.
export function armTransition(entries, key, owner) {
  const clearKeys = [];
  let confirm = false;
  for (const [k, o] of entries) {
    if (k === key) confirm = true;
    else if (o === owner) clearKeys.push(k);
  }
  if (confirm) clearKeys.push(key);
  return { confirm, clearKeys };
}

// location.hash → 잡 id (순수 — frontend/tests/에서 직접 검증).
// '#abc' → 'abc'. 빈 해시·잡 id에 쓰이지 않는 문자가 섞인 이상값은 null.
export function jobIdFromHash(hash) {
  const id = String(hash || '').replace(/^#/, '');
  return /^[\w-]+$/.test(id) ? id : null;
}

// URL 언어 파라미터 빌더 (순수 — 테스트 대상). ko가 아니면 원본 URL 그대로.
export function withLangUrl(url, lang) {
  if (lang !== 'ko' || !url) return url;
  return url + (url.indexOf('?') === -1 ? '?' : '&') + 'lang=ko';
}

// translate/state·POST 응답의 status → 노출할 UI (순수 — 테스트 대상).
// 번역 실패 사유(state.json error·SSE error 메시지) → 화면용 한 줄 {text, detail}.
// 상류 오류 본문은 파이썬 dict 미리보기가 200자에서 잘린 채 실려 읽을 수 없다 — 상태코드까지만
// 보이고 전문은 detail(title)로 둔다. 버튼만 되돌아오면 사용자는 실패한 줄도 몰랐다.
const TRANSLATE_ERROR_MAX = 160;
export function translateErrorText(message) {
  const detail = typeof message === 'string' ? message.trim() : '';
  if (!detail) return { text: '서버가 사유를 보내지 않았습니다', detail: '' };
  const http = /^번역 API 오류 \(HTTP (\d{3})\)/.exec(detail);
  if (http) {
    const code = Number(http[1]);
    const text = code >= 500
      ? `번역 API 서버 오류 (HTTP ${code}) — 잠시 후 다시 시도해 주세요`
      : `번역 API가 요청을 거부했습니다 (HTTP ${code}) — 모델명·설정을 확인해 주세요`;
    return { text, detail };
  }
  if (detail.length <= TRANSLATE_ERROR_MAX) return { text: detail, detail };
  const cut = detail.slice(0, TRANSLATE_ERROR_MAX);
  const space = cut.lastIndexOf(' ');
  const head = space > TRANSLATE_ERROR_MAX * 0.6 ? cut.slice(0, space) : cut;
  return { text: `${head.trimEnd()}…`, detail };
}

export function translateUiStateFor(status) {
  if (status === 'running') return 'progress';
  if (status === 'done') return 'toggle';
  return 'button'; // none | error | canceled | 미지의 값 → 버튼(재시도)
}

// 좌측 스테이지에 bbox 오버레이를 붙여 둘 페이지인가 (순수 — tests/에서 검증).
// hydrateReaderPages의 keep 창과 같은 기준 — 걷어내는 쪽과 그리는 쪽이 어긋나면
// 창 밖 페이지 오버레이가 걷히지 않고 쌓인다.
export function overlayInKeepWindow(page, currentPage, total, radius = READER_KEEP_RADIUS) {
  const keep = readerHydrationWindow(total, currentPage, radius);
  return page >= keep.start && page <= keep.end;
}

export function readerRailBandAt(bands, offset) {
  if (!bands || !bands.length) return null;
  let lo = 0;
  let hi = bands.length - 1;
  let found = bands[0];
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (bands[mid].top <= offset) {
      found = bands[mid];
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return found;
}

// ── 레일 스크롤 앵커 (순수 — frontend/tests/에서 직접 검증) ──────────────────
// .reader-content는 overflow-anchor: none이라 지금 보고 있는 밴드 "위쪽" 페이지가
// 뒤늦게 채워지면 화면이 그만큼 아래로 밀린다. 연동(sync on)에서는 원문 면 눈높이가
// 되잡아 주지만 개별(sync off)에서는 잡아 줄 기준이 없다 — 렌더 직전에 밴드 상대
// 오프셋을 기록해 두었다가 렌더 후 같은 오프셋으로 복원한다.
export function railAnchorFrom(bands, scrollTop, viewportHeight, ratio = READER_FOCUS_RATIO) {
  const band = readerRailBandAt(bands, (Number(scrollTop) || 0) + (Number(viewportHeight) || 0) * ratio);
  if (!band) return null;
  return { page: band.page, offset: (Number(scrollTop) || 0) - band.top };
}

// 새 밴드 배열에서 앵커가 가리키던 스크롤 위치. 그 페이지가 사라졌으면 null.
export function railAnchorTarget(bands, anchor) {
  if (!anchor || !bands || !bands.length) return null;
  const band = bands.find((candidate) => candidate.page === anchor.page);
  if (!band) return null;
  return Math.max(0, Math.round(band.top + anchor.offset));
}

// 파일 크기 사전 검증 (순수 — frontend/tests/에서 직접 검증). 상한 초과면 안내
// 문구, 통과면 null. limitMb 미수신(undefined 등 비정상)이면 검증을 생략한다
// — 서버 413이 최후 방어.
export function fileSizeError(sizeBytes, limitMb) {
  const limit = Number(limitMb);
  const size = Number(sizeBytes);
  if (!Number.isFinite(limit) || limit <= 0 || !Number.isFinite(size)) return null;
  if (size <= limit * 1024 * 1024) return null;
  // 표시 반올림이 상한과 같아지는 경계(상한+1바이트 → '100 MB — 상한 100MB')의
  // 자기모순 문구를 피한다 — 반올림 표시가 상한을 명확히 넘을 때만 크기를 병기.
  const sizeMb = size / (1024 * 1024);
  return sizeMb - limit >= 0.05
    ? `파일이 너무 큽니다 (${fmtBytes(size)} — 서버 상한 ${limit}MB)`
    : `파일이 너무 큽니다 (서버 상한 ${limit}MB 초과)`;
}

// 다중 선택 검증 분류 (순수 — frontend/tests/에서 직접 검증). validate(file)는
// 오류 문구 또는 null을 반환. 유효 파일과 '건너뜀' 대상(파일명+사유)으로 나눈다.
export function classifyFiles(files, validate) {
  const valid = [];
  const skipped = [];
  for (const f of Array.from(files || [])) {
    const reason = validate(f);
    if (reason) skipped.push({ file: f, name: (f && f.name) || '(이름 없음)', reason });
    else valid.push(f);
  }
  return { valid, skipped };
}

// file-info 표시 문구 (순수 — 테스트 대상). 1개면 기존 단일 표시(이름·크기),
// 여러 개면 'N개 파일 · 총 X' + title에 파일명 나열. 빈 선택은 null.
export function selectionSummary(files) {
  const list = Array.from(files || []);
  if (!list.length) return null;
  if (list.length === 1) {
    return { name: list[0].name, size: fmtBytes(Number(list[0].size) || 0), title: list[0].name };
  }
  const total = list.reduce((sum, f) => sum + (Number(f.size) || 0), 0);
  return {
    name: `${list.length}개 파일`,
    size: `총 ${fmtBytes(total)}`,
    title: list.map((f) => f.name).join(', '),
  };
}

// '첫 건 + 나머지 개수' 요약 (순수 — 테스트 대상). entries: [{name, reason}].
// prefix 예: '건너뜀' | '업로드 실패'. 빈 배열이면 null.
export function summarizeIssues(prefix, entries) {
  if (!entries || !entries.length) return null;
  const first = `${prefix}: ${entries[0].name} — ${entries[0].reason}`;
  return entries.length === 1 ? first : `${first} 외 ${entries.length - 1}건`;
}
