"""좌표 기반 레이아웃 뷰 (Phase B) — 마크다운 뷰와 독립적인 부가 산출물.

벤더 P14가 남긴 raw_pages.json(치환 전 그라운딩 태그 원문)을 파싱해
페이지별 블록(type, bbox 0–999 정규화, content)을 만들고(merge.py가 layout.json으로
통합), 절대 배치된 HTML로 재구성한다.

**트레이드오프(의도된 한계)**: 웹 폰트·자간이 원본과 달라 텍스트가 박스를
넘치거나 남을 수 있다 — `overflow:hidden`과 대략적 폰트 스케일만 적용하는
best-effort 재현이며 완벽 재현은 목표가 아니다. 텍스트 리플로우·검색·편집성은
마크다운 뷰가 담당한다.

XSS: 블록 텍스트는 escapeHtml로 이스케이프하고, 표만 render.py와 동일한
화이트리스트(_restore_table_tags)로 복원한다. 서버가 만든 좌표/이름만 주입.
"""

from __future__ import annotations

import re

import ast
import base64
import functools
import io
import logging
import math
import stat
import sys
from pathlib import Path

from markdown_it.common.utils import escapeHtml

from .render import _restore_table_tags, text_with_math_html
from ..engine.math_delimiters import recover_math_delimiters
from .artifacts import display_failures

logger = logging.getLogger(__name__)

# 벤더 re_match와 동일한 두 그라운딩 문법.
# 길이 상한(구 `.{1,40}?`/`.{0,400}?`)은 벤더의 무제한 `(.*?)`와 어긋나 있었다 —
# 라벨이 길거나 박스가 20개를 넘는 ref 블록(det 페이로드 400자 초과)을 벤더는
# 매치하는데 여기서만 놓쳐 블록 유실·좌표 문자열 본문 노출·crop_index 밀림
# (벤더는 크롭을 저장했는데 우리 인덱스만 앞당겨짐)이 났다. 대신 여는 태그를
# 넘지 않는 tempered-dot으로 폭주만 막는다(닫는 태그 결손 시 다음 블록까지
# 삼키지 않음) — 정상 입력에서는 벤더와 동일한 매치.
_REF_BLOCK = re.compile(
    r"<\|ref\|>((?:(?!<\|ref\|>).)*?)<\|/ref\|><\|det\|>((?:(?!<\|det\|>).)*?)<\|/det\|>",
    re.DOTALL,
)
_DET_INLINE = re.compile(r"<\|det\|>\s*([A-Za-z_][\w-]*)\s*\[([^\]]+)\]\s*<\|/det\|>")
# 모델이 구조를 표시하는 데 쓰는 제어 태그만 지운다. `<|im_start|>`·`<|endoftext|>` 같은 다른
# `<|…|>`는 LLM 논문·매뉴얼이 설명하는 본문이다(merge._clean도 이 목록을 쓴다).
CONTROL_TAG = re.compile(r"<\|(?:/?ref|/?det|grounding)\|>")
_SAFE_TYPE = re.compile(r"^[a-z][a-z0-9_-]{0,24}$")
# 좌표 숫자 하나의 최대 자릿수. 정상 좌표는 0–999(3자리)이고 여유를 둬도 6자리면
# 충분하다. 퇴화한 모델 출력이 det 괄호에 수천 자리 숫자를 내면 int()가 ValueError
# (파이썬의 int 문자열 변환 상한, 기본 4300자리)를 던져, 이미 끝난 앞 청크까지 포함한
# 잡 전체가 error로 끝났다. 상한 안이라도 터무니없이 큰 좌표는 하류의 `x / 999 * w`
# float 변환에서 OverflowError를 내므로 그 박스는 블록으로 만들지 않는다.
_MAX_COORD_DIGITS = 6


def _quads(payload: str) -> list[tuple[int, int, int, int] | None]:
    """(image가 아닌 블록) det 페이로드 → 4개씩 묶은 좌표. 쓸 수 없는 박스는 자리만 남긴 None.

    크롭 번호와는 무관하다 — image 블록은 벤더 번호 규칙을 그대로 따르는 `_image_slots`를
    쓴다. 정수 변환 상한(4300자리)을 넘는 숫자가 있으면 박스 0개로 돌려준다.
    """
    tokens = re.findall(r"\d+", payload)
    limit = sys.get_int_max_str_digits()
    if limit and any(len(token) > limit for token in tokens):
        return []
    quads: list[tuple[int, int, int, int] | None] = []
    for i in range(0, len(tokens) - 3, 4):
        group = tokens[i : i + 4]
        if any(len(token) > _MAX_COORD_DIGITS for token in group):
            quads.append(None)
            continue
        quads.append(tuple(int(token) for token in group))
    return quads


def _image_slots(payload: str) -> list[tuple[int, int, int, int] | None]:
    """image det 페이로드 → 벤더 크롭 번호 자리. 자리마다 번호 1개, 크롭 파일이 없는 자리는 None.

    벤더 P22(torch modeling_unlimitedocr·MLX postprocess의 draw_bounding_boxes)와 같은 규칙:
    페이로드를 ast.literal_eval로 읽어 비어 있지 않은 list/tuple만 상자 목록으로 보고(중첩되지
    않은 목록은 상자 하나), 상자마다 번호 하나를 쓴다. 읽지 못한 페이로드(literal_eval 실패 —
    쉼표 누락·이름·정수 자릿수 상한 — 또는 문자열·빈 목록·None·숫자)도 번호 하나를 쓴다.
    예전처럼 숫자를 4개씩 묶어 세면 이런 페이로드 뒤 그림의 crop_index가 벤더 파일 번호와
    어긋나 레이아웃 뷰와 이동 페이지 재크롭이 엉뚱한 파일을 가리켰다(감사 mlx-2·torch-2).
    """
    try:
        cor_list = ast.literal_eval(payload)
    except Exception:  # noqa: BLE001 — 벤더도 모든 해석 실패를 같은 한 자리로 본다
        return [None]
    if not isinstance(cor_list, (list, tuple)) or not cor_list:
        return [None]
    if not isinstance(cor_list[0], (list, tuple)):
        cor_list = [cor_list]
    return [_image_box(points) for points in cor_list]


def _image_box(points) -> tuple[int, int, int, int] | None:
    """벤더 `_clamp_box`를 0–999 좌표계에서 — 크롭이 저장되는 상자만 좌표를 돌려준다.

    4개로 풀리고, 모두 숫자(bool 제외)이며 유한해야 한다. 0–999로 clamp한 뒤 폭·높이가
    1 이상이어야 한다(페이지 이미지가 999px 이상이면 벤더도 퇴화로 보지 않는 조건). 음수는
    0으로 자른다 — 숫자만 골라 묶던 예전 방식은 부호를 버려 -50을 50으로 읽었다.
    """
    try:
        x1, y1, x2, y2 = points
    except (TypeError, ValueError):
        return None
    coords = []
    for value in (x1, y1, x2, y2):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            number = float(value)
        except OverflowError:
            return None
        if not math.isfinite(number):
            return None
        coords.append(min(max(number, 0.0), 999.0))
    left, top, right, bottom = coords
    if right - left < 1 or bottom - top < 1:
        return None
    return int(left), int(top), int(right), int(bottom)


def _boxes(label: str, payload: str) -> list[tuple[int, int, int, int] | None]:
    """매치 하나의 상자 자리 — image는 벤더 번호 규칙(_image_slots), 나머지는 숫자 묶음."""
    return _image_slots(payload) if label == "image" else _quads(payload)


def _grounding_events(raw: str) -> list[dict]:
    ref_events = []
    for m in _REF_BLOCK.finditer(raw):
        label = m.group(1).strip()
        ref_events.append({
            "start": m.start(), "end": m.end(),
            "label": label, "boxes": _boxes(label, m.group(2)), "kind": "ref",
        })
    ref_spans = [(e["start"], e["end"]) for e in ref_events]

    det_events = []
    for m in _DET_INLINE.finditer(raw):
        # ref 블록 내부의 det 태그는 중복 매치 — 제외
        if any(s <= m.start() < e for s, e in ref_spans):
            continue
        label = m.group(1).strip()
        det_events.append({
            "start": m.start(), "end": m.end(),
            "label": label, "boxes": _boxes(label, f"[{m.group(2)}]"), "kind": "det",
        })

    # 크롭 인덱스: 벤더 순서 (ref류 전체 → det류), image 매치의 자리당 1개
    crop_index = 0
    for e in ref_events + det_events:
        if e["label"] == "image":
            e["crop_indices"] = list(range(crop_index, crop_index + len(e["boxes"])))
            crop_index += len(e["boxes"])

    return sorted(ref_events + det_events, key=lambda e: e["start"])


def figure_slots(raw: str) -> list[list[int]]:
    """In reading order, the file indices consumed by each figure occurrence."""
    return [e["crop_indices"] for e in _grounding_events(raw) if "crop_indices" in e]


def parse_page_blocks(raw: str, title_levels: list | None = None) -> list[dict]:
    """한 페이지 raw 출력 → 문서 순서의 블록 리스트.

    title_levels(제목 순서대로 모델이 준 깊이)를 주면 제목 블록에 `level`(1–6)을
    남긴다. 제목 수가 다르면 어느 제목의 깊이인지 알 수 없어 쓰지 않는다.

    image 블록의 `crop_index`는 벤더 저장 순서와 동일해야 크롭 파일과 매핑된다:
    re_match는 ref류 매치 전체를 먼저, inline det류를 나중에 모으고
    draw_bounding_boxes가 그 순서로 image 크롭 인덱스를 증가시킨다 —
    image 매치마다 `_image_slots`의 자리 수만큼(상자마다 1개, 읽지 못한 페이로드는 1개)
    그 순서를 그대로 재현한다. 크롭 파일이 없는 자리는 번호만 세고 블록을 만들지 않는다.
    """
    # Keep raw_pages.json as model evidence while presenting the same recovered
    # math as the saved Markdown and live stream in layout views/exports.
    raw = recover_math_delimiters(raw)
    events = _grounding_events(raw)
    titles = [e for e in events if e["label"].lower() == "title"]
    if title_levels and len(titles) == len(title_levels):
        for event, level in zip(titles, title_levels, strict=True):
            event["level"] = level
    blocks: list[dict] = []
    for i, e in enumerate(events):
        content_end = events[i + 1]["start"] if i + 1 < len(events) else len(raw)
        content = CONTROL_TAG.sub("", raw[e["end"]:content_end]).strip()
        for bi, box in enumerate(e["boxes"]):
            if box is None:
                continue  # 쓸 수 없는 박스 — crop 번호만 소비하고 블록은 만들지 않는다
            block: dict = {"type": e["label"].lower(), "bbox": list(box), "content": content}
            if "crop_indices" in e:
                block["crop_index"] = e["crop_indices"][bi]
                block["content"] = ""
            if type(e.get("level")) is int and 1 <= e["level"] <= 6:
                block["level"] = e["level"]
            blocks.append(block)
    return blocks


def blocks_to_raw(blocks: list[dict]) -> str:
    """`parse_page_blocks`의 역 — 블록 목록을 grounding 원문 형식으로 되돌린다.

    복구 패스가 이미 병합한 정상 페이지를 라이브 스트림에 **다시 내보낼 때** 쓴다.
    병합된 마크다운을 그대로 흘리면 `<|det|>` 태그가 없어 그 페이지들의 레이아웃
    박스가 라이브 뷰에서 통째로 사라진다(RAW·미리보기는 남고 박스만 빠진다).
    """
    out: list[str] = []
    for b in blocks or []:
        if not isinstance(b, dict):
            continue
        bbox = b.get("bbox")
        content = str(b.get("content") or "")
        kind = str(b.get("type") or "text")
        if bbox and len(bbox) == 4:
            coords = ", ".join(str(int(v)) for v in bbox)
            out.append(f"<|det|>{kind} [{coords}]<|/det|>{content}")
        elif content:
            out.append(content)
    return "\n".join(out)


def _pct(v: int) -> str:
    return f"{v / 999 * 100:.2f}"


# ── 실제 HTML 태그만 지우는 화이트리스트 ──────────────────────────────────
# 예전 `<[^>]+>`는 'p < 0.05 … n > 30'처럼 부등호 사이의 문장, `<think>`·`<eos>`·
# `<|im_start|>` 같은 특수 토큰을 통째로 삼켰다(번역 PDF에서는 원문이 리댁션돼 독자가
# 손실을 알 수 없다). OCR·번역이 실제로 내는 서식·표 태그 이름만 받고, 이름 뒤 경계
# (공백·`/`·`>`)를 강제해 `<threshold>`의 `th` 같은 접두 오인을 막는다. 속성은
# `이름=값` 꼴만 받아 `a <b and c> d` 같은 산문을 태그로 보지 않는다.
# pdf_export.text도 같은 정규식을 쓴다(한곳에서만 고친다).
_HTML_TAG_NAMES = (
    "a|abbr|b|big|blockquote|br|caption|center|cite|code|col|colgroup|dd|del|div|"
    "dl|dt|em|font|h[1-6]|hr|i|img|ins|kbd|li|mark|ol|p|pre|q|s|samp|small|span|"
    "strike|strong|sub|sup|table|tbody|td|tfoot|th|thead|tr|tt|u|ul|var"
)
_HTML_ATTR = r"""\s+[A-Za-z_:][-\w:.]*\s*=\s*(?:"[^"<>]*"|'[^'<>]*'|[^\s"'<>=`]+)"""
HTML_TAG_RE = re.compile(
    rf"<(?:/(?:{_HTML_TAG_NAMES})\s*|(?:{_HTML_TAG_NAMES})(?:{_HTML_ATTR})*\s*/?)>",
    re.IGNORECASE,
)


# ── 면적 기반 폰트 크기 추정 (cqw 단위, 해상도 독립) ──────────────────────
_TAG_RE = HTML_TAG_RE
_WS_RE = re.compile(r"\s+")
# CJK/전각: 한글 자모·음절, 한자(라디컬 포함), 가나, 전각 폼 — 폭 1.0em 취급
_CJK_RE = re.compile(
    r"[ᄀ-ᇿ⺀-鿿ꥠ-꥿가-퟿豈-﫿＀-￯]"
)

# 면적 모델의 채움 상수. 글자 1개가 대략 (fs·weight) 폭 × (fs·line-height) 높이를
# 차지한다 → 글자당 면적 ≈ fs²·weight·line-height. 박스 면적을 가중 글자수로 나눠
# fs를 역산하며, 이 분모 상수가 곧 "글자당 면적 / fs²"의 기하 항 line-height(≈1.2)다.
# 진실 앵커(2504.19874v1.pdf 실측): 612×792pt 페이지·본문 10.9pt = 1.78cqw. 이를
# 재현하는 케이스(bbox(60,100,940,280)·A4 비율·ASCII 1180자)에서 fs≈1.78cqw가
# 나오도록 1.2로 맞췄다. (구 4.1은 "600자 수용" 잘못된 앵커에서 온 값 — 실제 그
# 박스는 원본 타이포로 ~1180자를 담아 폰트를 55% 크기로 과소추정했다.)
# 이 함수는 어디까지나 폴백이다: 원본 PDF 텍스트 레이어가 있으면 pdf_fonts가
# block["fs"]에 실측값을 심고 렌더러가 그걸 우선한다.
_AREA_FILL = 1.2


def estimate_font_size_cqw(bbox, content: str, page_aspect: float) -> float | None:
    """블록 면적·가중 글자수로 폰트 크기(cqw)를 추정. 불가하면 None(CSS 기본값 유지).

    - bbox = (x1,y1,x2,y2) 0–999 정규화, page_aspect = 페이지높이px / 페이지폭px.
    - cqw = 캔버스 폭의 1% (container-type: inline-size). 창 크기가 바뀌어도
      비율이 유지되는 해상도 독립 단위.
    - 태그 제거(표 블록은 <table> 마크업 포함) → 공백 런 축약 → 가중 글자수:
      ASCII 0.5, CJK/전각 1.0, 그 외 0.65. 가중합<1 또는 빈 텍스트면 None.
    """
    if not content:
        return None
    if not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = bbox
    text = _WS_RE.sub(" ", _TAG_RE.sub(" ", content)).strip()
    if not text:
        return None
    weighted = 0.0
    for ch in text:
        if ord(ch) < 128:
            weighted += 0.5
        elif _CJK_RE.match(ch):
            weighted += 1.0
        else:
            weighted += 0.65
    if weighted < 1:
        return None
    w = (x2 - x1) / 999 * 100
    h = (y2 - y1) / 999 * 100 * page_aspect
    if w <= 0 or h <= 0:
        return None
    # 면적 모델: fs² · _AREA_FILL · weighted = w·h  →  fs = sqrt(w·h / (_AREA_FILL·weighted))
    fs = ((w * h) / (_AREA_FILL * weighted)) ** 0.5
    fs = min(fs, h / 1.25)          # 단일 줄 상한 — 얕은 박스에서 과대추정 방지
    return max(0.8, min(3.6, fs))   # cqw 클램프 [0.8, 3.6]


def render_layout_html(
    pages: list[dict],
    files_base_url: str,
    image_src=None,
    lang: str | None = None,
    page_src=None,
    facsimile: bool = False,
) -> str:
    """layout.json(merge가 통합한 페이지 블록들) → 절대 배치 HTML 프래그먼트.
    image_src(name)->str 을 주면 이미지 src를 그 값으로 (standalone의 data URI용).
    lang을 주면 최상위 컨테이너(.doclayout-body)에 lang 속성을 부여해
    `[lang="ko"] .layout-block` 규칙(한글 서리프·word-break)이 적용되게 한다.
    (standalone은 <main>에 직접 lang을 넣으므로 여기로 전달하지 않는다.)"""
    sections: list[str] = []
    for p in pages:
        width = p.get("width") or 1000
        height = p.get("height") or 1414
        aspect_pct = height / width * 100 if width else 141.4
        page_aspect = height / width if width else 1.414
        blocks_html: list[str] = []
        page_number = int(p.get("page", 0))
        page_url = page_src(page_number) if facsimile and page_src is not None else None
        show_image = bool(page_url and page_url != "data:,")
        warning = ""
        if facsimile and not show_image:
            warning = (
                f'<p class="layout-warning" role="status">{page_number}페이지 이미지를 '
                '불러오지 못해 본문을 표시합니다. 원본 PDF도 확인하세요.</p>'
            )
        if show_image:
            src = escapeHtml(str(page_url))
            blocks_html.append(
                f'<img class="layout-page-image" src="{src}" '
                f'alt="{page_number}페이지" draggable="false">'
            )
        for b in p.get("blocks", ()):
            bbox = b.get("bbox") or []
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (max(0, min(999, int(v))) for v in bbox)
            style = (
                f"left:{_pct(x1)}%;top:{_pct(y1)}%;"
                f"width:{_pct(max(x2 - x1, 4))}%;height:{_pct(max(y2 - y1, 4))}%;"
            )
            btype = b.get("type") or "text"
            if not _SAFE_TYPE.match(btype):
                btype = "text"
            if btype == "unreadable":
                # 영역 재처리로도 못 읽은 줄의 안내 — 같은 상자의 원본 줄 크롭(facsimile이면 페이지
                # 이미지)이 이미 그 줄을 보인다. 얹으면 원본 줄 위를 안내문이 덮는다.
                continue
            image_name = b.get("image")
            if image_name and re.fullmatch(r"[\w.-]+", str(image_name)):
                # facsimile은 완성된 페이지 이미지가 그림·표·수식까지 이미 포함한다.
                # 크롭을 다시 얹으면 원본과 다른 크기/좌표로 중복 렌더되므로 생략한다.
                if show_image:
                    continue
                src = image_src(image_name) if image_src else f"{files_base_url}/images/{image_name}"
                if src == "data:,":
                    warning = f'<p class="layout-warning">{page_number}페이지 그림이 누락되었습니다.</p>'
                blocks_html.append(
                    f'<img class="layout-block layout-image" '
                    f'src="{src}" style="{style}" alt="">'
                )
                continue
            # 이스케이프 + \(..\)/\[..\] 구간은 KaTeX 스팬으로 (클라이언트가 타이포셋)
            content = text_with_math_html(str(b.get("content") or ""))
            if btype == "table":
                content = _restore_table_tags(content)

            # 세로쓰기 블록 (arXiv 왼쪽 여백 스탬프 등 90° 회전 텍스트):
            # 텍스트 레이어의 줄 방향(pdf_fonts block["vertical"])에서 감지되고,
            # 텍스트 레이어가 없으면(스캔 PDF) 극단적으로 좁고 긴 박스를 세로로 간주.
            vertical = b.get("vertical") if b.get("vertical") in ("up", "down") else None
            if vertical is None and "fs" not in b:
                w_cqw = (x2 - x1) / 999 * 100
                h_cqw = (y2 - y1) / 999 * 100 * page_aspect
                if w_cqw > 0 and h_cqw / w_cqw >= 6 and len(str(b.get("content") or "")) >= 12:
                    vertical = "up"
            vcls = f" layout-vertical-{vertical}" if vertical else ""
            # 폰트 크기(cqw): pdf_fonts가 심은 실측 block["fs"]를 우선([0.6,6.0] 클램프),
            # 없으면 면적 휴리스틱으로 폴백. None이면 CSS 기본값 유지.
            # KaTeX도 이 font-size를 상속하므로 수식이 박스와 함께 스케일된다.
            raw_fs = b.get("fs")
            if isinstance(raw_fs, (int, float)):
                fs = max(0.6, min(6.0, float(raw_fs)))
            else:
                fs = estimate_font_size_cqw((x1, y1, x2, y2), content, page_aspect)
            if fs is not None:
                # 논문 조판은 줄간격 ≈1.15–1.2 — 1.22로 좁힌다(잔여 오버플로우는
                # 클라이언트 fitter가 축소로 흡수). 볼드 실측 블록은 굵게(제목 제외 —
                # 제목은 이미 CSS로 굵다).
                fs_css = f"font-size:{fs:.2f}cqw;line-height:1.22;"
                if b.get("bold") and btype != "title":
                    fs_css += "font-weight:600;"
            else:
                fs_css = ""
            facsimile_cls = " facsimile-text-block" if show_image else ""
            blocks_html.append(
                f'<div class="layout-block layout-{btype}{vcls}{facsimile_cls}" '
                f'style="{style}{fs_css}" '
                f'title="{btype}">{content}</div>'
            )
        canvas_cls = "layout-canvas facsimile-canvas" if show_image else "layout-canvas"
        sections.append(
            f'<section class="layout-page" data-page="{page_number}">{warning}'
            f'<div class="{canvas_cls}" style="padding-top:{aspect_pct:.2f}%">'
            + "".join(blocks_html)
            + "</div></section>"
        )
    inner = "\n".join(sections)
    if lang:
        # 페이지 섹션을 감싸는 최상위 컨테이너. .doclayout-body 클래스를 유지해
        # 인앱 주입 시(#doclayout-body 안) 페이지 간 그리드 간격이 보존된다.
        return f'<div class="doclayout-body" lang="{lang}">\n{inner}\n</div>'
    return inner


# ── standalone HTML (다운로드용 단일 파일 — PDF 대응 뷰) ─────────────────
# ⚠ SYNC: frontend/styles.css의 .layout-* 규칙과 시각적으로 동기 유지할 것
# (.layout-block의 pre-wrap/justify/serif, .layout-canvas의 container-type 포함).
_STANDALONE_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; margin: 0; }
body { background: #eceef2; font-family: system-ui, -apple-system, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif; padding: 24px 12px; }
.doclayout-body { display: grid; gap: 26px; max-width: 900px; margin-inline: auto; }
.layout-page::before { content: "페이지 " attr(data-page); display: block; font-size: 11px; color: #666; margin-bottom: 4px; }
.layout-canvas { position: relative; width: 100%; height: 0; background: #fff; border: 1px solid #d5d7dd; border-radius: 6px; box-shadow: 0 1px 5px rgba(0,0,0,.1); overflow: hidden; container-type: inline-size; }
.layout-block { position: absolute; overflow: hidden; font-size: 11px; line-height: 1.35; color: #1a1c22; padding: 1px 3px; white-space: pre-wrap; text-align: justify; hyphens: auto; font-family: Georgia, 'Times New Roman', 'Noto Serif KR', serif; }
.layout-page-image { position: absolute; inset: 0; z-index: 0; display: block; width: 100%; height: 100%; object-fit: fill; background: #fff; user-select: none; -webkit-user-drag: none; }
/* PDF 페이지가 시각 기준면이다. OCR 블록은 검색·복사·접근성을 위한 투명 텍스트
   레이어로만 남겨 웹 폰트가 원본 조판을 두 번 그리지 않게 한다. */
.facsimile-canvas .facsimile-text-block { z-index: 1; color: transparent !important; background: transparent !important; padding: 0; cursor: text; text-shadow: none !important; }
.facsimile-canvas .facsimile-text-block * { color: transparent !important; background: transparent !important; border-color: transparent !important; }
.facsimile-canvas .facsimile-text-block::selection,
.facsimile-canvas .facsimile-text-block *::selection { color: transparent; background: rgba(74, 95, 230, .24); }
.facsimile-document-title { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0,0,0,0); white-space: nowrap; border: 0; }
.layout-title { font-weight: 700; font-size: 14px; color: #b0262c; }
.layout-image { object-fit: contain; padding: 0; }
.layout-table { font-size: 9px; }
.layout-table table { border-collapse: collapse; width: 100%; }
.layout-table td, .layout-table th { border: 1px solid #c9c9d4; padding: 1px 3px; }
.layout-formula, .layout-equation { font-size: 11px; display: flex; align-items: center; justify-content: center; }
.layout-page_number, .layout-header, .layout-footer, .layout-footnote { opacity: .45; font-size: 9px; }
.layout-block .math-display { display: block; text-align: center; }
/* ⚠ SYNC: frontend/styles.css에도 동일 규칙 (번역 뷰 한글 타이포) — 앱의 <html lang="ko">에
   오적용되지 않도록 lang을 받는 래퍼(.doclayout-body) 자체에 스코프 */
.doclayout-body[lang="ko"] .layout-block { font-family: "Noto Serif KR", "Source Han Serif K", "Apple SD Gothic Neo", "Malgun Gothic", serif; word-break: keep-all; }
.layout-vertical-up { writing-mode: sideways-lr; white-space: nowrap; text-align: center; }
.layout-vertical-down { writing-mode: vertical-rl; white-space: nowrap; text-align: center; }
@media print {
  body { background: #fff; padding: 0; }
  .doclayout-body { display: block; max-width: none; }
  .layout-page { break-inside: avoid; break-after: page; margin: 0; }
  .layout-page::before { display: none; }
  .layout-canvas { border: 0; border-radius: 0; box-shadow: none; }
}
"""

# standalone 내려받기 파일은 디스크에서 열려 HTTP 헤더(서버 CSP)를 하나도 받지 못한다.
# 문서 안의 모든 자원(KaTeX css·js·woff2, 크롭·페이지 이미지)은 data: URI·인라인이므로
# 바깥 출처를 전부 막아도 렌더에는 지장이 없다 — 업로드 PDF에서 온 본문이 파일을 연
# 사람의 IP·열람 사실을 제3자·LAN 주소로 흘리는 경로(이미지 비컨 등)를 meta CSP로 끊고,
# 링크를 눌러도 Referer(이 파일을 내준 주소)를 싣지 않는다.
# 순서가 중요하다 — meta CSP는 그 뒤에 나오는 <style>·<script>에만 적용되므로 charset
# 바로 다음에 둔다.
STANDALONE_CSP = (
    "default-src 'none'; img-src data: blob:; font-src data:; "
    "style-src 'unsafe-inline'; script-src 'unsafe-inline'"
)
_STANDALONE_HEAD_META = (
    f'<meta http-equiv="Content-Security-Policy" content="{STANDALONE_CSP}">\n'
    '<meta name="referrer" content="no-referrer">\n'
)

# 내려받기 파일의 수식 조판 — frontend/katex-guard.js(클래식 스크립트)를 KaTeX 번들 뒤에 그대로
# 인라인하고 DOMContentLoaded에서 부른다. 앱(js/ui.js renderMath)과 같은 옵션(maxSize·maxExpand·
# trust·strict 명시 — GHSA-238p-pmpm-9mq7), 크기 인자 묶기(±10em), 조판 결과 상한(100em이면
# 원문 TeX)을 쓴다 — 두 구현은 frontend/tests/katex-guard.test.mjs가 대조한다. 수식 TeX는 업로드
# PDF(OCR·텍스트 레이어)에서 온 신뢰할 수 없는 입력이다: 예전처럼 KaTeX를 직접 부르면 maxSize가
# 양수 크기만 묶어 \raisebox{-4000em}{x} 하나로 내려받은 파일이 수만 px로 늘어났다(감사 frontend-4).
_TYPESET_JS = "if(window.uocrKatexGuard){window.uocrKatexGuard.typesetMath(document);}"


@functools.lru_cache(maxsize=1)
def _katex_inline_bundle(frontend_dir_str: str) -> str:
    """벤더 KaTeX css(woff2 폰트 data-URI 인라인)+js + 크기 가드 — 단일 파일 배포용.
    자산이 하나라도 없으면 빈 문자열 (수식은 원문 LaTeX 표기로 폴백 — 상한 없는 조판보다 낫다)."""
    root = Path(frontend_dir_str)
    fd = root / "vendor" / "katex"
    css_p, js_p, guard_p = fd / "katex.min.css", fd / "katex.min.js", root / "katex-guard.js"
    if not css_p.is_file() or not js_p.is_file() or not guard_p.is_file():
        return ""

    def _font(m: re.Match) -> str:
        p = fd / m.group(1)
        if p.is_file() and p.suffix == ".woff2":
            b64 = base64.b64encode(p.read_bytes()).decode()
            return f"url(data:font/woff2;base64,{b64})"
        return "url(data:,)"  # woff/ttf 미벤더 — 브라우저는 woff2를 우선 선택

    css = re.sub(r"url\((fonts/[^)]+)\)", _font, css_p.read_text(encoding="utf-8"))
    js = js_p.read_text(encoding="utf-8")
    guard = guard_p.read_text(encoding="utf-8")
    return (
        f"<style>{css}</style><script>{js}</script><script>{guard}</script>"
        f"<script>window.addEventListener('DOMContentLoaded',function(){{{_TYPESET_JS}}});</script>"
    )


def _layout_fit_script(frontend_dir: Path | None) -> str:
    """frontend/layout-fit.js를 인라인 <script>로. 앱 뷰와 동일한 단일 소스.
    캐시하지 않고 매번 읽는다(작은 파일 — dev 중 수정이 즉시 반영되도록;
    lru_cache된 KaTeX 번들과 달리 캐시 키 혼동을 피함). 파일이 없으면
    빈 문자열 — fitter 없이도 정상 동작(그레이스풀 디그레이드)."""
    if not frontend_dir:
        return ""
    try:
        js = (Path(frontend_dir) / "layout-fit.js").read_text(encoding="utf-8")
    except OSError:
        return ""
    # KaTeX 타이포셋(위 _katex_inline_bundle의 DOMContentLoaded) 뒤에 등록되도록
    # head에서 katex 다음에 배치한다 → 순서: 타이포셋 → uocrFitLayout(document).
    return (
        f"<script>{js}</script>"
        "<script>window.addEventListener('DOMContentLoaded',function(){"
        "if(window.uocrFitLayout){try{window.uocrFitLayout(document);}catch(_){}}"
        "});</script>"
    )


def _image_data_uri(job_dir: Path, name: str) -> str:
    """images/{name}을 data URI로 — standalone 파일(layout/document) 공용."""
    p = job_dir / "images" / name
    try:
        b64 = base64.b64encode(p.read_bytes()).decode()
        return f"data:image/jpeg;base64,{b64}"
    except OSError:
        return "data:,"  # 결측 크롭 — 빈 이미지로 폴백


# facsimile standalone은 모든 페이지 이미지를 base64로 메모리에 쌓는다(원본의 4/3 +
# HTML 문자열 사본 + 응답 인코딩). 대형 스캔 문서에서 워커를 OOM시키므로 문서에 넣는
# 이미지(페이지·크롭)의 원본 바이트 총량에 상한을 둔다. 200dpi 스캔은 PNG가 쪽당 2MB를 넘어
# 30쪽쯤에서 닿는다 — 그때는 큰 페이지부터 JPEG로 줄여 넣는다(같은 쪽이 0.4MB).
_FACSIMILE_MAX_TOTAL_BYTES = 64 * 1024 * 1024
# 줄이는 순서 (긴 변 px, JPEG 품질) — None은 원래 해상도. 앞에서부터 몫에 드는 첫 단계를 쓴다.
_PAGE_JPEG_STEPS = ((None, 85), (None, 75), (2400, 80), (1600, 75), (1200, 70), (1000, 60))


def _page_image_sizes(pages_dir: Path, page_numbers: list[int]) -> list[int]:
    sizes = []
    for number in page_numbers:
        try:
            sizes.append((pages_dir / f"page_{number:04d}.png").stat().st_size)
        except OSError:
            sizes.append(0)
    return sizes


def _page_image_numbers(pages: list[dict], failed: set[int]) -> list[int]:
    return [number for p in pages if (number := int(p.get("page", 0))) not in failed]


def page_images_fit(pages_dir: Path, pages: list[dict]) -> bool:
    """페이지 PNG를 줄이지 않고 모두 넣을 수 있는가 — 아니면 렌더가 페이지마다 다시 인코딩한다."""
    numbers = _page_image_numbers(pages, display_failures(pages_dir) or set())
    return sum(_page_image_sizes(pages_dir, numbers)) <= _FACSIMILE_MAX_TOTAL_BYTES


def _page_byte_limit(sizes: list[int]) -> int:
    """한 쪽이 쓸 수 있는 최대 바이트. 이보다 작은 쪽은 그대로 두고 큰 쪽만 줄이면 총량이 상한에
    든다 — 똑같이 나누면 디지털 페이지의 작은 PNG까지 더 커질 수 있는 JPEG로 바꾸게 된다."""
    remaining = _FACSIMILE_MAX_TOTAL_BYTES
    ordered = sorted(sizes)
    for index, size in enumerate(ordered):
        share = remaining // (len(ordered) - index)
        if size > share:
            return share
        remaining -= size
    return _FACSIMILE_MAX_TOTAL_BYTES


def _page_jpeg(png: bytes, limit: int, first_steps: dict[int, int]) -> bytes | None:
    """페이지 PNG를 limit 바이트 안의 JPEG로 — 어느 단계로도 안 되거나 깨진 PNG면 None.
    first_steps는 다음 쪽이 시작할 단계다: 한 문서의 쪽들은 비슷해서, 매번 처음부터 시도하면
    수백 쪽 문서의 인코딩 시간이 몇 배가 된다. 큰 쪽이 고른 단계는 작은 쪽에 맞지 않으므로
    쓸 수 있는 단계 수가 같은 쪽끼리만 잇는다. 몫이 절반 넘게 남으면 한 단계 되돌린다."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(png)) as opened:
            page = opened.convert("RGB")
        steps = [step for step in _PAGE_JPEG_STEPS if step[0] is None or step[0] < max(page.size)]
        for index in range(first_steps.get(len(steps), 0), len(steps)):
            side, quality = steps[index]
            image = page
            if side is not None:
                image = page.copy()
                image.thumbnail((side, side), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            image.save(out, "JPEG", quality=quality)
            if out.tell() <= limit:
                first_steps[len(steps)] = max(0, index - 1) if out.tell() * 2 < limit else index
                return out.getvalue()
    except Exception as exc:  # noqa: BLE001 — 한 쪽의 깨진 이미지가 내려받기를 막지 않게 본문으로 둔다
        logger.warning("페이지 이미지를 줄이지 못했습니다: %s", exc)
    return None


class _FacsimileImages:
    """문서 하나에 넣는 페이지 이미지와 크롭 — 원본 바이트 합이 상한을 넘지 않게 나눈다."""

    def __init__(self, job_dir: Path, pages_dir: Path | None, page_numbers: list[int]) -> None:
        self.job_dir = job_dir
        self.pages_dir = pages_dir
        sizes = _page_image_sizes(pages_dir, page_numbers) if pages_dir is not None else []
        self.sizes = dict(zip(page_numbers, sizes))
        self.limit = _page_byte_limit(sizes)
        # 크롭은 페이지 몫을 뺀 나머지와, 줄인 쪽·뺀 쪽이 남긴 몫을 쓴다.
        self.spare = _FACSIMILE_MAX_TOTAL_BYTES - sum(min(size, self.limit) for size in sizes)
        self.jpeg_first_steps: dict[int, int] = {}
        self.dropped_pages = self.dropped_crops = 0

    def page(self, number: int) -> str | None:
        """페이지 이미지의 data URI. None이면 렌더러가 그 쪽을 보이는 본문과 안내로 바꾼다."""
        size = self.sizes.get(number, 0)
        if not size:
            return None
        try:
            data = (self.pages_dir / f"page_{number:04d}.png").read_bytes()
        except OSError:
            data = b""
        if size <= self.limit:
            return f"data:image/png;base64,{base64.b64encode(data).decode()}" if data else None
        jpeg = _page_jpeg(data, self.limit, self.jpeg_first_steps)
        self.spare += self.limit - len(jpeg or b"")
        if jpeg is None:
            self.dropped_pages += 1
            return None
        return f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"

    def crop(self, name: str) -> str:
        size = _image_file_size(self.job_dir, name)
        if size > self.spare:
            self.dropped_crops += 1
            return "data:,"
        self.spare -= size
        return _image_data_uri(self.job_dir, name)

    def notice(self) -> str:
        """상한 때문에 뺀 것이 있으면 읽는 사람에게 알릴 문장, 없으면 빈 문자열."""
        dropped = [
            text for count, text in (
                (self.dropped_pages, f"페이지 이미지 {self.dropped_pages}쪽"),
                (self.dropped_crops, f"그림 {self.dropped_crops}개"),
            ) if count
        ]
        if not dropped:
            return ""
        shown = " 이미지가 빠진 페이지는 인식한 본문으로 표시합니다." if self.dropped_pages else ""
        return (
            f"파일이 너무 커지지 않도록 일부를 뺐습니다({' · '.join(dropped)}).{shown} "
            "원본 PDF를 확인하세요."
        )


def render_layout_standalone(
    pages: list[dict], job_dir: Path, title: str, frontend_dir: Path | None,
    lang: str | None = None,
    pages_dir: Path | None = None,
    facsimile: bool = False,
    notices: list[str] | None = None,
) -> str:
    """이미지 base64·KaTeX 인라인의 완전 자립형 HTML 문서 — 오프라인에서 그대로 열림.
    바깥 출처는 meta CSP(STANDALONE_CSP)로 전부 막는다 — 필요한 자원은 모두 파일 안에 있다.
    lang을 주면 <html>·<main>에 lang 속성을 부여해 번역본에 `[lang="ko"] .layout-block`
    (한글 서리프·word-break) 규칙이 적용된다. 원본(lang=None)에는 lang을 붙이지 않아
    비한국어 문서에 한글 타이포가 잘못 적용되는 것을 막는다.
    상한 때문에 뺀 이미지가 있으면 문서 맨 위에 알리고, 그 문장을 notices에도 담는다."""
    # body에는 lang을 전달하지 않는다 — 컨테이너(<main>)에서 한 번만 부여.
    # 렌더 기록을 읽을 수 없으면(None) 어느 페이지 이미지도 믿지 않는다 — facsimile 모드는 그대로
    # 두어 페이지마다 안내와 보이는 본문이 나가게 한다.
    failed = display_failures(pages_dir) if facsimile and pages_dir is not None else None
    images = _FacsimileImages(
        job_dir, pages_dir, [] if failed is None else _page_image_numbers(pages, failed),
    )
    body = render_layout_html(
        pages,
        files_base_url="",
        image_src=images.crop,
        page_src=images.page,
        facsimile=facsimile,
    )
    notice = images.notice()
    if notice:
        logger.warning("%s (상한 %dMB, 페이지 %d개)", notice,
                       _FACSIMILE_MAX_TOTAL_BYTES // (1024 * 1024), len(pages))
        body = f'<p role="status">{notice}</p>\n{body}'
        if notices is not None:
            notices.append(notice)
    katex = _katex_inline_bundle(str(frontend_dir)) if frontend_dir else ""
    fitter = _layout_fit_script(frontend_dir)  # katex 뒤에 배치 → 타이포셋 후 실행
    lang_attr = f' lang="{lang}"' if lang else ""
    return (
        f'<!doctype html>\n<html{lang_attr}>\n<head>\n<meta charset="utf-8">\n'
        f"{_STANDALONE_HEAD_META}"
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escapeHtml(title)}</title>\n"
        f"<style>{_STANDALONE_CSS}</style>\n{katex}\n{fitter}\n</head>\n"
        f'<body><main class="doclayout-body"{lang_attr}>\n'
        f'<h1 class="facsimile-document-title">{escapeHtml(title)}</h1>\n'
        f"{body}\n</main></body>\n</html>\n"
    )


# ── standalone 문서 HTML (다운로드용 단일 파일 — 미리보기 뷰) ─────────────
# 텍스트 좌표가 없는 이전 작업의 layout.html은
# 빈 캔버스라 내보내기 구실을 못 한다 — 모든 엔진에서 동작하는 문서 뷰(/html과
# 동일 렌더) 내보내기가 이것. ⚠ SYNC: frontend/styles.css의 .markdown-body 규칙과
# 시각적으로 동기 유지할 것 (표 테두리·수식 중앙정렬·doc-page 구분선).
_DOCUMENT_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0 auto; padding: 40px 24px 60px; max-width: 860px; background: #fff;
  color: #1a1c22; font: 15px/1.7 system-ui, -apple-system, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif;
  overflow-wrap: break-word; }
h1, h2, h3, h4, h5, h6 { font-weight: 650; line-height: 1.3; margin: 1.4em 0 0.6em; }
h1 { font-size: 1.7em; padding-bottom: 0.3em; border-bottom: 1px solid #e3e5ea; }
h2 { font-size: 1.4em; padding-bottom: 0.25em; border-bottom: 1px solid #e3e5ea; }
h3 { font-size: 1.2em; }
p, ul, ol, blockquote, table, pre { margin: 0.8em 0; }
ul, ol { padding-left: 1.6em; }
a { color: #4650e5; }
img { max-width: 100%; height: auto; border: 1px solid #e3e5ea; border-radius: 4px; }
blockquote { padding: 0.4em 1em; border-left: 3px solid #d5d7dd; color: #626875; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.9em;
  background: #f0f1f4; padding: 0.15em 0.4em; border-radius: 4px; }
pre { background: #f0f1f4; padding: 12px 14px; border-radius: 6px; overflow-x: auto; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; display: block; max-width: 100%; overflow-x: auto; }
th, td { border: 1px solid #d5d7dd; padding: 7px 11px; text-align: left; }
th { background: #f0f1f4; font-weight: 600; }
tr:nth-child(even) td { background: #f7f8fa; }
.math-display { display: block; text-align: center; margin: 1em 0; overflow-x: auto; }
.doc-page + .doc-page { border-top: 2px dashed #d5d7dd; margin-top: 28px; padding-top: 24px; }
main[lang="ko"] { word-break: keep-all; }
@media print { body { padding: 0; } }
"""

# 렌더가 files_base_url로 재작성한 이미지 참조. 파일명 캡처는 [^"/]+ — 슬래시 배제로
# `..%2F`류 트래버설 문자열은 매치 자체가 안 되고, 이름은 images/ 하위에서만 조회된다.
_DOC_IMG_SRC = re.compile(r'src="[^"]*/images/([^"/]+)"')

# document.html에 인라인하는 그림 원본 바이트 총량 상한 — facsimile과 같은 64MB. 그림 참조는
# 마크다운 본문(OCR 모델이 옮겨 적은 비신뢰 입력 — render._SAFE_IMAGE_SRC)에서
# 오므로 같은 크롭을 수천 번 가리킬 수 있다. 참조마다 base64 사본을 붙이면 1MB 크롭 100번이
# 140MB 문서·서버 피크 약 500MB였고(실측), 페이지당 출력 상한 안에서도 수만 번이 가능해 서버
# 프로세스를 OOM으로 죽일 수 있었다. 상한을 넘는 참조부터는 결측 크롭과 같은 빈 이미지로 둔다.
_DOCUMENT_MAX_INLINE_BYTES = 64 * 1024 * 1024


def _image_file_size(job_dir: Path, name: str) -> int:
    """images/{name}의 크기 — 일반 파일이 아니거나 없으면 0(_image_data_uri가 빈 이미지로 둔다)."""
    try:
        info = (job_dir / "images" / name).stat()
    except OSError:
        return 0
    return info.st_size if stat.S_ISREG(info.st_mode) else 0


def render_document_standalone(
    inner_html: str, job_dir: Path, title: str, frontend_dir: Path | None,
    lang: str | None = None, notices: list[str] | None = None,
) -> str:
    """문서 뷰(/html과 동일 렌더 결과)를 완전 자립형 HTML로 — 이미지 base64·KaTeX
    인라인, 바깥 출처는 meta CSP(STANDALONE_CSP)로 차단. inner_html은 신뢰 경로
    (render_document_html 출력)만 받는다. 인라인 총량은 _DOCUMENT_MAX_INLINE_BYTES까지다.
    넣지 못한 그림이 있으면 문서 맨 위에 알리고, 그 문장을 notices에도 담는다."""
    remaining = _DOCUMENT_MAX_INLINE_BYTES
    uris: dict[str, str] = {}
    dropped = 0

    def inline(match: re.Match) -> str:
        nonlocal remaining, dropped
        name = match.group(1)
        size = _image_file_size(job_dir, name)
        if not size or size > remaining:
            dropped += 1
            return 'src="data:,"'
        remaining -= size
        if name not in uris:
            uris[name] = _image_data_uri(job_dir, name)
        return f'src="{uris[name]}"'

    body = _DOC_IMG_SRC.sub(inline, inner_html)
    if dropped:
        notice = f"그림 {dropped}개를 포함하지 못했습니다. 원본 PDF를 확인하세요."
        body = f'<p role="status">{notice}</p>' + body
        if notices is not None:
            notices.append(notice)
        logger.warning(
            "document.html 그림 인라인 상한(%dMB) 초과 — 그림 참조 %d개를 빈 이미지로 둠",
            _DOCUMENT_MAX_INLINE_BYTES // (1024 * 1024), dropped,
        )
    katex = _katex_inline_bundle(str(frontend_dir)) if frontend_dir else ""
    lang_attr = f' lang="{lang}"' if lang else ""
    return (
        f'<!doctype html>\n<html{lang_attr}>\n<head>\n<meta charset="utf-8">\n'
        f"{_STANDALONE_HEAD_META}"
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escapeHtml(title)}</title>\n"
        f"<style>{_DOCUMENT_CSS}</style>\n{katex}\n</head>\n"
        f'<body><main{lang_attr}>\n{body}\n</main></body>\n</html>\n'
    )
