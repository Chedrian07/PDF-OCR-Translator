"""원문 PDF span 추출·블록 소유권·시각 줄 복원.

OCR 레이아웃의 논리 줄과 원문 PDF의 시각 줄이 어긋나는 블록(가로 평탄화된 표,
의사코드 리스팅)을 여기서 판별하고 되접는다.
"""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from dataclasses import replace
from statistics import median

from ..pdf import quiet_fitz
from .geometry import _rect_overlap_area
from .models import _LineSegment, _SourceSpan, _TextPaint
from .text import _plain_text

# 패키지로 쪼개기 전과 같은 로거 이름을 유지한다(핸들러·필터 설정 호환).
logger = logging.getLogger(__package__)


def _block_rect(fitz, page, bbox):
    """0–999 정규화 bbox → 페이지 내부 좌표 Rect|None (표시 공간 경유, 회전 보정)."""
    if not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = bbox
    w, h = page.rect.width, page.rect.height  # 표시(회전 반영) 공간
    rect = fitz.Rect(x1 / 999 * w, y1 / 999 * h, x2 / 999 * w, y2 / 999 * h)
    rect = rect * page.derotation_matrix  # 내부(비회전) 좌표로
    rect.normalize()
    return rect if not rect.is_empty else None


# 글자가 없는(그려지는 잉크가 없는) span으로 볼 문자 — 진짜 공백류만. TeX 기호 폰트(CMEX10)는
# 확장 괄호 조각(|·‖ 막대)을 0x0C·0x0D 같은 제어 코드로 담고 PyMuPDF는 그 코드를 그대로
# 문자로 낸다. 예전 `str.strip()`은 이것들(\t\n\x0b\x0c\r\x1c–\x1f)까지 공백으로 보고 span을 버려,
# 그 조각은 어느 블록의 원문도 아니게 됐다 — 문단을 번역문으로 바꾸면 세로 막대만 남아
# 번역문에 겹쳤다(실측 25쪽 논문: CMEX10 span 19개).
_BLANK_SPAN_CHARS = (
    " \u00a0\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009"
    "\u200a\u200b\u202f\u205f\u3000\ufeff"
)
# 한 span 안 글자 기준선이 줄 위쪽 방향으로 이만큼(em) 넘게 벌어지면 세로로 쌓인 span이다.
# 같은 줄의 첨자·기호는 기준선이 1pt 남짓만 다르다(실측 MSBM10 'E' 1.0pt = 0.09em) — 확장 괄호
# 조각은 0.6em씩 쌓인다(CMEX10 '\x0c' 6.6pt).
_STACKED_ORIGIN_EM = 0.3


def _page_fields(fitz, page) -> list[tuple[object, bool]]:
    """페이지에 보이는 양식 필드 — `(비회전 사각형, 체크 상자·라디오 단추인가)` 목록."""
    fields: list[tuple[object, bool]] = []
    mu = fitz.mupdf
    try:
        # page.widgets()는 필드마다 속성을 모두 읽어 필드 400개인 쪽에서 0.36초가 걸린다.
        widget = mu.pdf_first_widget(mu.pdf_page_from_fz_page(page.this))
        while widget.m_internal:
            rect = fitz.Rect(mu.pdf_bound_annot(widget)) * page.derotation_matrix
            rect.normalize()
            if not (rect.is_empty or mu.pdf_annot_flags(widget) & fitz.PDF_ANNOT_IS_HIDDEN):
                fields.append((rect, mu.pdf_widget_type(widget) in (
                    fitz.PDF_WIDGET_TYPE_CHECKBOX, fitz.PDF_WIDGET_TYPE_RADIOBUTTON,
                )))
            widget = mu.pdf_next_widget(widget)
    except Exception:  # noqa: BLE001 — 손상된 필드가 내보내기를 막지 않는다
        logger.warning("PDF 내보내기: 양식 필드를 모두 읽지 못함", exc_info=True)
    return fields


def _page_text_blocks(fitz, page) -> tuple[list[dict], list[dict]]:
    """(페이지 글자, 양식 필드의 글자) rawdict 블록.

    한 번에 뽑으면 라벨 'Name:'과 바로 옆 필드의 값이 한 span으로 이어져 가를 수 없다.
    """
    try:
        # rawdict — dict와 같은 구조에 글자별 원점이 붙는다(비용 같음, 실측 25쪽 0.16 s).
        # 세로로 쌓인 span(_STACKED_ORIGIN_EM)은 글자 원점으로만 알 수 있다.
        if page.first_widget is None:
            return page.get_text("rawdict").get("blocks", []), []
        mu = fitz.mupdf
        area = page.rect * page.derotation_matrix
        area.normalize()

        def extract(*runs) -> list[dict]:
            textpage = mu.FzStextPage(mu.FzRect(*area))
            device = mu.fz_new_stext_device(textpage, mu.FzStextOptions(fitz.TEXTFLAGS_RAWDICT))
            for run in runs:
                run(page.this, device, mu.FzMatrix(*page.derotation_matrix), mu.FzCookie())
            mu.fz_close_device(device)
            return fitz.TextPage(textpage).extractRAWDICT().get("blocks", [])

        try:
            return (
                extract(mu.fz_run_page_contents, mu.fz_run_page_annots),
                extract(mu.fz_run_page_widgets),
            )
        except Exception:  # noqa: BLE001 — 가르지 못하면 한 번에 뽑는다
            logger.warning("PDF 내보내기: 양식 필드의 글자를 가르지 못함", exc_info=True)
            return page.get_text("rawdict").get("blocks", []), []
    except Exception:  # noqa: BLE001 — 텍스트 레이어가 없으면 빈 목록
        return [], []


def _source_span_records(fitz, page) -> list[_SourceSpan]:
    """페이지 텍스트 span과 소유권·스타일 판정에 필요한 메타를 읽는다.

    양식 필드의 값은 `field`로 표시한다. 체크 상자의 표시는 글이 아니라서 뺀다.
    """
    blocks, field_blocks = _page_text_blocks(fitz, page)
    records = _span_records(fitz, blocks)
    if field_blocks:
        marks = [rect for rect, is_mark in _page_fields(fitz, page) if is_mark]
        records.extend(
            replace(span, field=True) for span in _span_records(fitz, field_blocks)
            if not any(rect.contains((span.rect.tl + span.rect.br) / 2) for rect in marks)
        )
    return records


def _span_records(fitz, blocks) -> list[_SourceSpan]:
    out: list[_SourceSpan] = []
    for block in blocks:
        for line in block.get("lines", ()):
            raw_dir = line.get("dir") or (1.0, 0.0)
            try:
                direction = (float(raw_dir[0]), float(raw_dir[1]))
            except (TypeError, ValueError, IndexError):
                direction = (1.0, 0.0)
            for span in line.get("spans", ()):
                bbox = span.get("bbox")
                chars = span.get("chars")
                text = (
                    "".join(str(char.get("c") or "") for char in chars)
                    if isinstance(chars, list) else str(span.get("text") or "")
                )
                if bbox and len(bbox) == 4 and text.strip(_BLANK_SPAN_CHARS):
                    origin = span.get("origin") or (bbox[0], bbox[3])
                    size = float(span.get("size") or 0.0)
                    out.append(_SourceSpan(
                        fitz.Rect(bbox),
                        text,
                        size,
                        int(span.get("flags") or 0),
                        (float(origin[0]), float(origin[1])),
                        direction,
                        _span_is_visible(span),
                        _span_metrics(span),
                        _char_origin_stack(chars, direction, size, origin),
                        paint=_span_paint(span),
                        anchor=_first_glyph_origin(chars),
                        font=str(span.get("font") or ""),
                    ))
    return out


def _span_paint(span: dict) -> _TextPaint:
    """span의 글자색(sRGB 정수)과 알파. 읽을 수 없으면 불투명한 검정."""
    try:
        color, alpha = int(span.get("color") or 0), int(span.get("alpha", 255))
    except (TypeError, ValueError):
        return _TextPaint()
    return _TextPaint(
        ((color >> 16 & 255) / 255, (color >> 8 & 255) / 255, (color & 255) / 255),
        min(255, max(0, alpha)) / 255,
    )


def _dominant_paint(spans) -> _TextPaint | None:
    """보이는 글자 수가 가장 많은 색(같으면 나중 것). 보이는 글자가 없으면 None.

    투명 OCR 레이어·이미지에 가려진 글자의 색은 화면에 없던 색이라 세지 않는다.
    """
    counts: dict[_TextPaint, int] = {}
    for span in spans:
        if span.visible:
            size = len(span.text.strip(_BLANK_SPAN_CHARS))
            counts[span.paint] = counts.pop(span.paint, 0) + size
    return max(reversed(counts), key=counts.__getitem__) if counts else None


def _first_glyph_origin(chars) -> tuple[float, float] | None:
    if not isinstance(chars, list):
        return None
    for char in chars:
        if str(char.get("c") or "").strip(_BLANK_SPAN_CHARS):
            try:
                x, y = char["origin"]
                return float(x), float(y)
            except (KeyError, TypeError, ValueError):
                return None
    return None


# rawdict와 texttrace의 같은 글자 원점 오차(pt) — 두 추출의 부동소수 반올림만 다르다.
_ANCHOR_TOLERANCE_PT = 0.05


def _span_paint_order(page) -> "Callable[[_SourceSpan], int | None]":
    """span을 그린 순번(get_drawings의 seqno와 같은 번호)을 찾는 함수.

    같은 자리에 여러 번 그린 글자는 맨 위(나중) 것을 보되, 보이는 span의 순서를 겹쳐 얹은 투명
    레이어(렌더 모드 3)로 정하지 않는다. 기록을 읽지 못했거나 같은 글자를
    찾지 못하면 None — 호출부는 순서를 모르는 것으로 다뤄야 한다.
    """
    cells: dict[tuple[int, int], list[tuple[float, float, int, bool]]] = {}
    try:
        for run in page.get_texttrace():
            for char in run["chars"]:
                x, y = char[2]
                cells.setdefault((round(x), round(y)), []).append(
                    (x, y, run["seqno"], run["type"] == 3),
                )
    except Exception:  # noqa: BLE001 — 순서를 모르면 도형은 예전처럼 장애물이다
        cells = {}

    def order(span: _SourceSpan) -> int | None:
        if span.anchor is None:
            return None
        ax, ay = span.anchor
        return max((
            seqno
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for x, y, seqno, hidden in cells.get((round(ax) + dx, round(ay) + dy), ())
            if not (hidden and span.visible)
            and math.hypot(x - ax, y - ay) <= _ANCHOR_TOLERANCE_PT
        ), default=None)

    return order


def _char_origin_stack(
    chars, direction: tuple[float, float], size: float, origin,
) -> tuple[float, float] | None:
    """글자 원점이 줄 위쪽 방향으로 `_STACKED_ORIGIN_EM`보다 벌어지면 (최저, 최고) 높이.

    높이는 span `origin` 기준 pt다(위가 +). 쌓이지 않았으면 None.
    """
    if not isinstance(chars, list) or len(chars) < 2 or size <= 0:
        return None
    dx, dy = direction
    norm = math.hypot(dx, dy)
    if norm <= 1e-6:
        return None
    ux, uy = dy / norm, -dx / norm  # 글리프 위쪽 방향(_span_redaction_band와 같은 정의)
    ox0, oy0 = float(origin[0]), float(origin[1])
    heights = []
    for char in chars:
        try:
            ox, oy = char["origin"]
            heights.append((float(ox) - ox0) * ux + (float(oy) - oy0) * uy)
        except (KeyError, TypeError, ValueError):
            return None
    low, high = min(heights), max(heights)
    return (low, high) if high - low > _STACKED_ORIGIN_EM * size else None


def _span_metrics(span: dict) -> tuple[float, float] | None:
    """span dict의 원래 폰트 (ascender, descender). 없거나 숫자가 아니면 None."""
    try:
        ascender, descender = float(span["ascender"]), float(span["descender"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(ascender) and math.isfinite(descender)):
        return None
    return ascender, descender


# MuPDF char_flags의 칠하기/긋기 비트. 둘 다 없으면(렌더 모드 3) 화면에 그려지지 않는다.
_CHAR_FILLED = 16
_CHAR_STROKED = 32


def _span_is_visible(span: dict) -> bool:
    """span이 화면에 실제로 칠해지는가.

    스캔 PDF에 Acrobat·ABBYY·ocrmypdf가 얹는 OCR 텍스트 레이어는 렌더 모드 3(투명)
    이라 alpha가 0이고 칠하기·긋기 비트가 없다(클리핑 전용 모드 7도 alpha 0).
    그런 span만 가진 블록의 원문은 래스터 픽셀이므로 텍스트 리댁션으로 지울 수 없다.
    정보가 없으면 보이는 것으로 본다(예전 동작).
    """
    try:
        if int(span.get("alpha", 255)) == 0:
            return False
        flags = span.get("char_flags")
        if flags is not None and not int(flags) & (_CHAR_FILLED | _CHAR_STROKED):
            return False
    except (TypeError, ValueError):
        return True
    return True


# 나중에 그린 이미지가 span을 이만큼 덮으면 그 span은 가려진 것이다.
_OCCLUDED_COVER = 0.9
# bboxlog의 이미지 상자와 get_image_info의 상자를 같은 것으로 보는 오차(pt).
_IMAGE_BOX_TOLERANCE = 0.5


def _box_overlap(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1]),
    )


def _hide_occluded_spans(
    fitz, page, records: list[_SourceSpan], image_infos: list[dict],
) -> list[_SourceSpan]:
    """나중에 그린 불투명 이미지 아래 깔린 span을 '보이지 않음'으로 고친다.

    '이미지 아래 텍스트' 형식의 검색 가능 스캔은 보이는 렌더 모드로 쓴 OCR 텍스트 위에
    전면 스캔 이미지를 덮는다. 칠하기 비트만 보면 그 span이 보여서 블록이 래스터 원문으로
    잡히지 않았고, 한국어가 영어 스캔 픽셀 위에 그대로 겹쳐 찍혔다(감사 pdf-2). 그려진
    순서(get_bboxlog)를 보고, span을 덮는 이미지가 그 span보다 나중에 그려졌고 그 뒤에 같은
    자리에 다시 그린 텍스트가 없으면 가려진 것으로 본다. 소프트 마스크(투명도)가 있는
    이미지는 아래 글자가 비칠 수 있어 가림으로 보지 않는다.

    `image_infos`는 페이지에서 이미 읽은 `get_image_info()` 결과다. 보이는 span을 덮는
    이미지가 하나도 없으면 그리기 기록(get_bboxlog — 페이지 내용을 한 번 더 해석한다)을
    읽지 않고 그대로 돌려준다.
    """
    boxes = [tuple(info["bbox"]) for info in image_infos if info.get("bbox")]
    if not any(
        span.visible and _box_overlap(
            (span.rect.x0, span.rect.y0, span.rect.x1, span.rect.y1), box,
        ) >= max(0.01, span.rect.width * span.rect.height) * _OCCLUDED_COVER
        for span in records
        for box in boxes
    ):
        return records
    try:
        log = page.get_bboxlog()
    except Exception:  # noqa: BLE001 — 순서를 모르면 예전처럼 칠하기 비트만 믿는다
        return records
    masked = [tuple(info["bbox"]) for info in image_infos if info.get("has-mask")]
    texts: list[tuple[int, tuple]] = []
    images: list[tuple[int, tuple]] = []
    for index, (kind, bbox) in enumerate(log):
        if kind in ("fill-text", "stroke-text"):
            texts.append((index, tuple(bbox)))
        elif kind == "fill-image" and not any(
            all(abs(a - b) <= _IMAGE_BOX_TOLERANCE for a, b in zip(bbox, mask))
            for mask in masked
        ):
            images.append((index, tuple(bbox)))
    if not texts or not images:
        return records
    first_text = texts[0][0]
    out = list(records)
    for image_index, image_box in images:
        if image_index < first_text:
            continue                      # 텍스트보다 먼저 그린 배경 — 아무것도 가리지 않는다
        later = [box for index, box in texts if index > image_index]
        for position, span in enumerate(out):
            if not span.visible:
                continue
            rect = (span.rect.x0, span.rect.y0, span.rect.x1, span.rect.y1)
            area = max(0.01, (rect[2] - rect[0]) * (rect[3] - rect[1]))
            if _box_overlap(rect, image_box) < area * _OCCLUDED_COVER:
                continue
            if any(
                _box_overlap(rect, box)
                > 0.5 * min(area, max(0.01, (box[2] - box[0]) * (box[3] - box[1])))
                for box in later
            ):
                continue                  # 이미지 위에 다시 그린 글자 — 보인다
            out[position] = replace(span, visible=False)
    return out


def _source_span_rects(fitz, page) -> list[object]:
    """호환용 페이지 텍스트 span 사각형 목록."""
    return [span.rect for span in _source_span_records(fitz, page)]


def _ownership_text(value: object) -> str:
    """source span과 OCR block의 느슨한 내용 대응을 위한 정규화 문자열.

    `_`도 지운다. `\\w`에는 밑줄이 포함되지만 `_plain_text`는 `current_length`를
    TeX 아래첨자로 보고 `current(length)`로 낮추므로, 밑줄을 남기면 원문을 한
    조각으로 읽었을 때와 span(`current` `_` `length`)별로 읽었을 때의 정규화
    결과가 갈라진다 — 실측: 의사코드 리스팅 30줄 중 1줄에서 정렬이 깨졌다.
    """
    return re.sub(r"[^\w]+|_", "", _plain_text(str(value or "")).casefold())


def _source_span_matches_rect(span: _SourceSpan, rect) -> bool:
    """OCR 오차를 허용하면서 source span이 블록에 실질적으로 속하는지 판정한다."""
    center = (span.rect.tl + span.rect.br) / 2
    inside = (
        rect.x0 - 1 <= center.x <= rect.x1 + 1
        and rect.y0 - 1 <= center.y <= rect.y1 + 1
    )
    span_area = max(0.01, span.rect.width * span.rect.height)
    overlap = _rect_overlap_area(span.rect, rect) / span_area
    return inside or overlap >= 0.35


def _shown(rect, matrix):
    """회전 전 좌표의 사각형 → 화면(표시 공간) 좌표(정규화). matrix가 없으면(회전 0) 그대로."""
    if matrix is None:
        return rect
    shown = rect * matrix
    shown.normalize()
    return shown


# 줄 위·아래로 튀어나온 기호의 소유 규칙(_edge_symbol_owner)
_EDGE_SYMBOL_MAX_CHARS = 2
_EDGE_SYMBOL_MIN_VERTICAL = 0.25
_EDGE_SYMBOL_MIN_HORIZONTAL = 0.8


def _edge_symbol_owner(
    span: _SourceSpan, block_rects: list[object | None], block_texts: list[str],
    matrix=None,
) -> int | None:
    """어느 블록에도 배정되지 않은 짧은 기호 span의 소유자 — 닿는 블록이 하나뿐일 때만.

    근호(√)·큰 괄호·악센트처럼 줄 위·아래로 튀어나온 기호는 줄에 딱 맞는 OCR bbox와 겹침이
    35%에 못 미치고 가운데도 bbox 밖이라 어느 블록 것도 아니게 됐다. 그 블록을 번역으로 바꾸면
    기호만 남아 번역문 바로 위에 떴다(P4 실앱: 25쪽 논문 10쪽 CMSY8 '√' — 겹침 32.5%, 가운데가
    bbox 위 1.4pt). 가로로 쓴 줄의 1–2글자 span이 다른 블록과는 전혀 닿지 않고, 가로로는
    80% 이상 그 블록 안이며 세로로 25% 이상 겹칠 때만 붙인다 — 이웃 블록의 글자를 지울 여지를
    남기지 않는다.

    '가로로 쓴 줄'과 위·아래는 화면(matrix = page.rotation_matrix)에서 본다 — span 좌표·방향은
    회전 전 값이라, 내용을 돌려 그리고 /Rotate로 세운 쪽에서는 화면에서 가로인 줄의 방향이
    (0,-1)로 보고돼 근호를 하나도 붙이지 못했다(감사 delta-pdf-translate-2)."""
    direction = span.dir
    if matrix is not None:
        dx, dy = direction
        direction = (
            round(matrix.a * dx + matrix.c * dy, 6), round(matrix.b * dx + matrix.d * dy, 6),
        )
    if direction != (1.0, 0.0):
        return None
    text = span.text.strip(_BLANK_SPAN_CHARS)
    if not text or len(text) > _EDGE_SYMBOL_MAX_CHARS:
        return None
    if span.rect.width <= 0 or span.rect.height <= 0:
        return None
    touching = [
        index for index, block_rect in enumerate(block_rects)
        if block_rect is not None and _rect_overlap_area(span.rect, block_rect) > 0
    ]
    if len(touching) != 1 or not block_texts[touching[0]]:
        return None
    rect = _shown(span.rect, matrix)
    block_rect = _shown(block_rects[touching[0]], matrix)
    horizontal = (min(rect.x1, block_rect.x1) - max(rect.x0, block_rect.x0)) / rect.width
    vertical = (min(rect.y1, block_rect.y1) - max(rect.y0, block_rect.y0)) / rect.height
    if horizontal < _EDGE_SYMBOL_MIN_HORIZONTAL or vertical < _EDGE_SYMBOL_MIN_VERTICAL:
        return None
    return touching[0]


def _assign_source_spans(
    page,
    block_rects: list[object | None],
    blocks: list[dict],
    source_spans: list[_SourceSpan],
) -> tuple[dict[int, list[_SourceSpan]], list[_SourceSpan], set[int]]:
    """각 PDF span을 최대 한 OCR block에만 배정한다.

    OCR bbox는 서로 겹칠 수 있다. 블록마다 독립적으로 center 포함 여부를 검사하면
    같은 원문 span을 두 교체가 모두 redaction하여, 뒤 블록이 fallback해도 제목이
    사라질 수 있다. 내용 일치와 기하 점수를 함께 사용해 유일 소유자를 정한다.
    """
    owned: dict[int, list[_SourceSpan]] = {
        index: [] for index in range(len(block_rects))
    }
    unowned: list[_SourceSpan] = []
    ambiguous_blocks: set[int] = set()
    block_texts = [
        _ownership_text(block.get("content")) if isinstance(block, dict) else ""
        for block in blocks
    ]
    for span in source_spans:
        center = (span.rect.tl + span.rect.br) / 2
        span_area = max(0.01, span.rect.width * span.rect.height)
        span_text = _ownership_text(span.text)
        span_fragments = {
            _ownership_text(token)
            for token in re.findall(r"\w+", _plain_text(span.text).casefold())
            if len(_ownership_text(token)) >= 3
        }
        fragment_owners = {
            fragment: {
                index
                for index, rect in enumerate(block_rects)
                if rect is not None
                and block_texts[index]
                and _source_span_matches_rect(span, rect)
                and fragment in block_texts[index]
            }
            for fragment in span_fragments
        }
        choices: list[tuple[tuple[float, ...], int]] = []
        for index, rect in enumerate(block_rects):
            if rect is None:
                continue
            # list/table 같은 구조 컨테이너가 자식 텍스트 bbox를 넓게 감싸더라도
            # 빈 컨테이너가 실제 글리프를 소유해서는 안 된다.
            if not block_texts[index]:
                continue
            inside = (
                rect.x0 - 1 <= center.x <= rect.x1 + 1
                and rect.y0 - 1 <= center.y <= rect.y1 + 1
            )
            overlap = _rect_overlap_area(span.rect, rect) / span_area
            if not inside and overlap < 0.35:
                continue
            block_text = block_texts[index]
            content_match = bool(
                block_text
                and (
                    (
                        min(len(span_text), len(block_text)) >= 3
                        and (span_text in block_text or block_text in span_text)
                    )
                    or any(
                        owners == {index}
                        for owners in fragment_owners.values()
                    )
                )
            )
            distance = abs(center.x - (rect.x0 + rect.x1) / 2) + abs(
                center.y - (rect.y0 + rect.y1) / 2
            )
            area = max(0.01, rect.width * rect.height)
            choices.append((
                (
                    float(content_match),
                    float(inside),
                    min(1.0, overlap),
                    -distance / max(1.0, page.rect.width + page.rect.height),
                    -area / max(1.0, page.rect.width * page.rect.height),
                    -float(index),
                ),
                index,
            ))
        if not choices:
            edge_owner = _edge_symbol_owner(
                span, block_rects, block_texts, page.rotation_matrix if page.rotation else None,
            )
            if edge_owner is None:
                unowned.append(span)
            else:
                owned[edge_owner].append(replace(span, edge=True))
            continue
        matching_blocks = {
            index for score, index in choices if score[0] > 0.5
        }
        if len(matching_blocks) > 1:
            # 하나의 PDF span이 여러 OCR 블록의 문자열을 함께 품으면 어느 한쪽이
            # 전체 span을 지우는 순간 다른 블록의 원문도 손실된다. 해당 span과
            # 연관된 블록을 모두 원문 보존 대상으로 표시한다.
            unowned.append(span)
            ambiguous_blocks.update(matching_blocks)
            continue
        _score, owner = max(choices)
        owned[owner].append(span)
    return owned, unowned, ambiguous_blocks


def _leading_bold_prefix(
    source_spans: list[_SourceSpan], translated: str,
) -> tuple[str, str] | None:
    """원문 첫 행의 짧은 bold run을 번역문 접두 라벨에 대응시킨다."""
    if not source_spans or not translated:
        return None
    ordered = sorted(source_spans, key=lambda span: (span.origin[1], span.rect.x0))
    first_y = ordered[0].origin[1]
    first_line = [span for span in ordered if abs(span.origin[1] - first_y) <= 1.25]
    first_line.sort(key=lambda span: span.rect.x0)

    bold_started = False
    bold_text: list[str] = []
    leading_source: list[str] = []
    for span in first_line:
        is_bold = bool(span.flags & 16)
        if is_bold:
            bold_started = True
            bold_text.append(span.text)
        elif bold_started:
            break
        else:
            leading_source.append(span.text)
    source_prefix = "".join(bold_text).strip()
    word_count = len(re.findall(r"\S+", source_prefix))
    if not source_prefix or not (1 <= word_count <= 6) or len(source_prefix) > 80:
        return None
    source_lead = "".join(leading_source).strip()
    marker_re = re.compile(r"(?:[-•·–—]|\(?[A-Za-z0-9]{1,3}[.)])")
    if source_lead and marker_re.fullmatch(source_lead) is None:
        # 문장 중간의 강조(`This is ` + bold `important`)를 run-in label로
        # 오인하면 번역문의 첫 단어가 임의로 굵어진다. 첫 bold run은 문두 또는
        # 목록/번호 marker 바로 뒤에 있을 때만 구조적 접두 라벨로 취급한다.
        return None

    translated_first = translated.splitlines()[0].strip()
    if not translated_first:
        return None
    # 번역기가 run-in label 뒤에 명시적 줄바꿈을 남긴 경우 첫 행 전체가 라벨이다.
    if "\n" in translated:
        return "", translated_first

    tokens = list(re.finditer(r"\S+", translated_first))
    if not tokens:
        return None
    leading = ""
    start = 0
    if source_lead and marker_re.fullmatch(tokens[0].group()):
        leading = translated_first[:tokens[0].end()] + " "
        start = 1
    if len(tokens) < start + word_count:
        return None
    prefix_start = tokens[start].start()
    prefix_end = tokens[start + word_count - 1].end()
    if not leading:
        leading = translated_first[:prefix_start]
    prefix = translated_first[prefix_start:prefix_end]
    return (leading, prefix) if prefix else None


def _visual_line_clusters(
    spans: list[_SourceSpan], base_pt: float,
) -> list[list[_SourceSpan]]:
    """원문 PDF에서 이 블록이 실제로 차지한 시각 줄을 위→아래, 좌→우로 묶는다.

    같은 줄의 span은 baseline이 정확히 같지 않다. 아래/위 첨자(β1, NS)는 약
    0.1em, 표 헤더의 세로 가운데 맞춤 셀은 0.5em까지 어긋난다. 반면 다음 행은
    1.0em 이상 떨어진다(실측 /tmp/p9repro 9.24pt 표: 첨자 1.0pt, 가운데 맞춤
    헤더 4.98pt, 행 간격 8.96~10.36pt). 0.55em 경계가 그 빈 구간 안이다.
    """
    if not spans:
        return []
    tolerance = max(1.25, base_pt * 0.55)
    clusters: list[list[_SourceSpan]] = []
    anchor: float | None = None
    for span in sorted(spans, key=lambda item: item.origin[1]):
        if anchor is None or span.origin[1] - anchor > tolerance:
            clusters.append([])
            anchor = span.origin[1]
        clusters[-1].append(span)
    return [
        sorted(cluster, key=lambda item: item.rect.x0) for cluster in clusters
    ]


def _visual_lines(spans: list[_SourceSpan], base_pt: float) -> list[str]:
    """시각 줄의 텍스트만 필요한 호출부용 얇은 래퍼."""
    return [
        "".join(span.text for span in cluster)
        for cluster in _visual_line_clusters(spans, base_pt)
    ]


def _align_ocr_spans(
    ocr_lines: list[str], normalized: list[str],
) -> list[tuple[int, int, int]] | None:
    """OCR 논리 줄마다 `(시각 줄 index, 정규화 시작 offset, 끝 offset)`을 낸다.

    offset은 시각 줄을 정규화한 문자열 안의 구간이다. 줄 번호만 필요한 호출부는
    `_align_ocr_lines`를, 원문 span까지 되짚어야 하는 호출부는 이 함수를 쓴다.
    """
    if not normalized:
        return None
    spanned: list[tuple[int, int, int]] = []
    index, consumed = 0, 0
    for line in ocr_lines:
        target = _ownership_text(line)
        if not target:
            spanned.append((index, consumed, consumed))
            continue
        # OCR은 합자·첨자·특수기호를 원문 span과 다르게 펼치므로 줄 전체가 항상
        # 일치하지는 않는다. 앞 10자로 위치만 찾고 일치하는 만큼만 소비한다.
        probe = target[:10]
        cursor, offset = index, consumed
        while probe not in normalized[cursor][offset:] and cursor + 1 < len(normalized):
            cursor += 1
            offset = 0
        rest = normalized[cursor][offset:]
        if probe not in rest:
            return None
        matched = target if target in rest else probe
        start = offset + rest.index(matched)
        index, consumed = cursor, start + len(matched)
        spanned.append((index, start, consumed))
    return spanned


def _align_ocr_lines(ocr_lines: list[str], visual_texts: list[str]) -> list[int] | None:
    """각 OCR 논리 줄이 원문의 몇 번째 시각 줄에서 왔는지 단조 정렬로 찾는다."""
    aligned = _align_ocr_spans(
        ocr_lines, [_ownership_text(text) for text in visual_texts],
    )
    return None if aligned is None else [item[0] for item in aligned]


def _reflow_flattened_text(
    original: str, translated: str, spans: list[_SourceSpan], base_pt: float,
) -> str | None:
    """가로 배치가 OCR 줄바꿈으로 평탄화된 블록의 번역문을 원문 줄 수로 되접는다.

    원문에서 한 줄이던 표 헤더 `Dataset | Long Evaluation | Short Evaluation`이
    OCR에서 세 줄로 평탄화되면 bbox 높이는 한 줄뿐인데 textbox 조판은 세 줄을
    요구한다 — 어떤 크기로 축소해도 구조적으로 들어가지 않는다. 원문 span의
    baseline으로 실제 줄 수를 재고 그만큼만 줄바꿈을 남기면 원문의 시각적 모습에
    가까우면서 조판도 가능해진다.

    진짜 여러 줄 문단을 뭉개지 않도록 조건을 좁게 건다: 원문 시각 줄 수가 OCR
    줄 수보다 적고, 번역문의 줄 수가 원문과 1:1로 대응하며, 모든 OCR 줄을 원문
    시각 줄에 단조 정렬할 수 있을 때만 리플로우한다. 하나라도 어긋나면 None을
    반환해 기존 보존 경로를 그대로 탄다.
    """
    original_lines = original.splitlines()
    translated_lines = translated.splitlines()
    if len(original_lines) < 2 or len(original_lines) != len(translated_lines):
        return None
    visual_texts = _visual_lines(spans, base_pt)
    if not visual_texts or len(visual_texts) >= len(original_lines):
        return None
    groups = _align_ocr_lines(original_lines, visual_texts)
    if groups is None:
        return None
    merged = [
        " ".join(
            translated_lines[index].strip()
            for index, group in enumerate(groups)
            if group == line and translated_lines[index].strip()
        )
        for line in range(groups[-1] + 1)
    ]
    reflowed = "\n".join(line for line in merged if line)
    return reflowed if reflowed and reflowed != translated else None


def _listing_segments(
    original: str,
    translated: str,
    spans: list[_SourceSpan],
    base_pt: float,
    right_limit: float,
) -> tuple[_LineSegment, ...]:
    """평탄화된 블록의 OCR 줄을 원문의 줄·열 좌표에 1:1로 되짚는다.

    의사코드 리스팅과 표는 *줄 구조와 열 위치 자체가 의미*다. 번역문을 한 상자에
    흘려 넣는 리플로우는 들여쓰기와 열 정렬을 모두 잃고(리스팅이 무너지고 표가
    왼쪽 한 줄로 흐른다), 애초에 줄 수가 많으면 상자에 들어가지도 않는다.
    `_align_ocr_spans`가 준 정규화 offset을 원문 span 경계로 되돌려 각 OCR 줄이
    차지하던 가로 구간을 그대로 계산한다 — 들여쓰기는 span의 x 좌표로,
    열 경계는 다음 세그먼트의 시작 x로 보존된다.

    OCR 줄 경계가 원문 span 한가운데를 가르거나(그 span을 통째로 리댁션하면 옆
    줄 원문까지 지운다) 어디에도 정렬되지 않은 원문이 사이에 남으면 그 *시각
    줄만* 버린다 — 블록 전체를 포기하지 않는 부분 회수.
    """
    original_lines = original.splitlines()
    translated_lines = translated.splitlines()
    if len(original_lines) < 2 or len(original_lines) != len(translated_lines):
        return ()
    clusters = _visual_line_clusters(spans, base_pt)
    if not clusters:
        return ()
    normalized: list[str] = []
    edges: list[list[int]] = []
    for cluster in clusters:
        parts = [_ownership_text(span.text) for span in cluster]
        offsets = [0]
        for part in parts:
            offsets.append(offsets[-1] + len(part))
        normalized.append("".join(parts))
        edges.append(offsets)
    aligned = _align_ocr_spans(original_lines, normalized)
    if aligned is None:
        return ()

    per_line: dict[int, list[tuple[int, int, int]]] = {}
    for line_index, (cluster_index, start, end) in enumerate(aligned):
        if end <= start or not translated_lines[line_index].strip():
            continue
        per_line.setdefault(cluster_index, []).append((line_index, start, end))

    segments: list[_LineSegment] = []
    for cluster_index, entries in sorted(per_line.items()):
        cluster = clusters[cluster_index]
        offsets = edges[cluster_index]
        cores: list[tuple[int, int, int]] = []
        for line_index, start, end in entries:
            if start not in offsets or end not in offsets:
                cores = []
                break
            cores.append((line_index, offsets.index(start), offsets.index(end) - 1))
        if not cores:
            continue
        line_segments: list[_LineSegment] = []
        for position, (line_index, first, last) in enumerate(cores):
            owned_end = (
                cores[position + 1][1] - 1
                if position + 1 < len(cores)
                else len(cluster) - 1
            )
            if owned_end < last or any(
                _ownership_text(cluster[i].text)
                for i in range(last + 1, owned_end + 1)
            ):
                line_segments = []
                break
            owned = tuple(cluster[first:owned_end + 1])
            x0 = min(span.rect.x0 for span in owned)
            x1 = (
                cluster[cores[position + 1][1]].rect.x0
                if position + 1 < len(cores)
                else right_limit
            )
            if x1 <= x0 + 1.0:
                line_segments = []
                break
            sizes = [span.size for span in owned if span.size > 0]
            # 굵기는 블록이 아니라 세그먼트 단위로 판정한다. run-in 라벨과 표
            # 헤더 셀은 같은 블록 안에서 자기만 bold다(원문 span flags bit 4).
            inked = [span for span in owned if span.text.strip()]
            bold_chars = sum(
                len(span.text.strip()) for span in inked if span.flags & 16
            )
            all_chars = sum(len(span.text.strip()) for span in inked)
            line_segments.append(_LineSegment(
                # 단일 행 조판에는 자동 줄바꿈이 없으므로 고아행 방지용 NBSP는
                # 폰트에 따라 tofu만 남길 뿐이다 — 보통 공백으로 되돌린다.
                translated_lines[line_index].replace("\xa0", " ").strip(),
                original_lines[line_index].replace("\xa0", " ").strip(),
                owned,
                float(x0),
                float(min(x1, right_limit)),
                float(median([span.origin[1] for span in owned])),
                float(median(sizes)) if sizes else base_pt,
                (
                    float(min(span.rect.y0 for span in owned)),
                    float(max(span.rect.y1 for span in owned)),
                ),
                bool(all_chars and bold_chars * 5 >= all_chars * 3),
            ))
        segments.extend(line_segments)
    return tuple(segments)


# MuPDF 리댁션은 사각형에 **닿는** 글리프를 통째로 지운다. 글리프 상자는 폰트
# ascender/descender 상자(= PyMuPDF span bbox의 세로 범위)의 위·아래를 높이의
# 10%씩 깎은 것이다(실측 tiro·helv·cour·Times New Roman·AppleMyungjo 다섯 폰트 모두
# 일치: tiro 10pt면 baseline 위 9.2pt~아래 1.4pt). span bbox 전체를 걸면 행간이
# 1.2em 이하일 때 위·아래 줄의 글리프 상자에 닿아, 번역하지 않는 이웃 줄(수식·보존
# 문단)이 통째로 사라졌다(10pt 글자/12pt 행간에서 아래 줄이 'y ending'만 남음).
# 그래서 그 상자의 **가운데 띠**(최대 0.5em)만 건다 — 같은 span의 모든 글리프 상자
# 안에 들어가고, 행간이 약 0.8em 이상이면 이웃 줄 글리프 상자에 닿지 않는다.
_GLYPH_BOX_SHRINK = 0.10
_BAND_HALF_EM = 0.25
_BAND_PAD_PT = 0.25
# 폰트의 원래 ascender−descender가 이보다 작으면(퇴화 메트릭) 띠를 쓰지 않는다. PyMuPDF는
# 그런 span의 bbox를 1em으로 늘려 보고해, 거기서 거꾸로 구한 띠(기준선 위 0.25–0.75em)가
# MuPDF의 실제 글리프 상자(예: 0–0.2em)에 닿지 않았다 — 원문이 남고 번역이 겹쳐 찍혔다
# (감사 pdf-8: hhea 200/0 Arial, FontBBox [0 0 600 100] Type3). 실패 경계는 약 0.28em이다.
_DEGENERATE_METRICS_EM = 0.5


def _padded_rect(rect):
    out = +rect
    out += (-_BAND_PAD_PT, -_BAND_PAD_PT, _BAND_PAD_PT, _BAND_PAD_PT)
    return out


def _span_redaction_band(fitz, span: _SourceSpan):
    """span 하나를 지우는 baseline 기준 띠. 회전된 줄은 줄 방향(dir)을 따라 만든다.

    세로 범위는 span bbox에서 거꾸로 구한 ascender/descender로 계산하므로 폰트
    메트릭이 특이해도 MuPDF 글리프 상자의 가운데를 겨눈다. 크기·방향을 알 수
    없거나 상자가 퇴화했으면 예전처럼 span bbox(+0.25pt)를 쓴다 — 폰트의 원래
    ascender−descender가 0.5em 미만이라 PyMuPDF가 bbox를 1em으로 늘려 보고한 span도
    그렇다(`_DEGENERATE_METRICS_EM`).
    """
    rect = span.rect
    size = float(span.size or 0.0)
    dx, dy = span.dir
    norm = math.hypot(dx, dy)
    if size <= 0 or norm <= 1e-6:
        return _padded_rect(rect)
    metrics = getattr(span, "metrics", None)
    if metrics is not None and metrics[0] - metrics[1] < _DEGENERATE_METRICS_EM:
        return _padded_rect(rect)
    dx, dy = dx / norm, dy / norm
    # 글리프 위쪽 방향(y가 아래로 커지는 PDF 좌표에서 진행 방향을 반시계 90°).
    ux, uy = dy, -dx
    ox, oy = span.origin
    stack = getattr(span, "stack", None)
    if stack is not None:
        return _stacked_span_band(fitz, span, stack, (dx, dy), (ux, uy))
    corners = (
        (rect.x0, rect.y0), (rect.x1, rect.y0), (rect.x0, rect.y1), (rect.x1, rect.y1),
    )
    along = [(x - ox) * dx + (y - oy) * dy for x, y in corners]
    up = [((x - ox) * ux + (y - oy) * uy) / size for x, y in corners]
    ascender, descender = max(up), min(up)
    height = ascender - descender
    inner_top = ascender - _GLYPH_BOX_SHRINK * height
    inner_bottom = descender + _GLYPH_BOX_SHRINK * height
    if inner_top - inner_bottom <= 0.05:
        return _padded_rect(rect)
    center = (inner_top + inner_bottom) / 2
    half = min(_BAND_HALF_EM, (inner_top - inner_bottom) * 0.4)
    low, high = (center - half) * size, (center + half) * size
    start, end = min(along) - _BAND_PAD_PT, max(along) + _BAND_PAD_PT
    xs = [ox + dx * t + ux * h for t in (start, end) for h in (low, high)]
    ys = [oy + dy * t + uy * h for t in (start, end) for h in (low, high)]
    return fitz.Rect(min(xs), min(ys), max(xs), max(ys))


def _stacked_span_band(fitz, span: _SourceSpan, stack, along_dir, up_dir):
    """세로로 쌓인 span의 띠 — 글자마다의 가운데 띠를 이어 붙인 것.

    span bbox는 쌓인 글자 상자의 합집합이라 거기서 거꾸로 구한 가운데 띠는 가운데 조각만
    덮는다(TeX 확장 괄호의 위·아래 조각이 남아 번역문에 겹쳤다 — 실측 25쪽 논문 p5). MuPDF가
    글리프 상자를 잡는 원래 폰트 메트릭으로 조각 하나의 띠를 구하고, 가장 낮은·높은 원점까지
    잇는다. 메트릭을 모르면 span bbox(+0.25pt)로 지운다.
    """
    metrics = getattr(span, "metrics", None)
    if metrics is None:
        return _padded_rect(span.rect)
    size = float(span.size)
    ascender, descender = metrics
    height = ascender - descender
    inner_top = ascender - _GLYPH_BOX_SHRINK * height
    inner_bottom = descender + _GLYPH_BOX_SHRINK * height
    if inner_top - inner_bottom <= 0.05:
        return _padded_rect(span.rect)
    center = (inner_top + inner_bottom) / 2
    half = min(_BAND_HALF_EM, (inner_top - inner_bottom) * 0.4)
    low = (center - half) * size + stack[0]
    high = (center + half) * size + stack[1]
    dx, dy = along_dir
    ux, uy = up_dir
    ox, oy = span.origin
    rect = span.rect
    corners = (
        (rect.x0, rect.y0), (rect.x1, rect.y0), (rect.x0, rect.y1), (rect.x1, rect.y1),
    )
    along = [(x - ox) * dx + (y - oy) * dy for x, y in corners]
    start, end = min(along) - _BAND_PAD_PT, max(along) + _BAND_PAD_PT
    xs = [ox + dx * t + ux * h for t in (start, end) for h in (low, high)]
    ys = [oy + dy * t + uy * h for t in (start, end) for h in (low, high)]
    return fitz.Rect(min(xs), min(ys), max(xs), max(ys))


def _source_text_rects(page, rect, source_spans: list[object]) -> tuple[object, ...]:
    """원문 span을 행별 비연속 redaction 사각형으로 반환한다.

    검출 bbox가 URL·긴 단어의 끝을 몇 pt 잘라내는 경우 OCR 사각형만 지우면 `f.`
    같은 원문 꼬리가 번역문 옆에 남는다. 반대로 여러 행의 bounding union을 하나로
    지우면 그 사이에 낀 다른 owner의 제목까지 사라지므로 같은 행에서 닿는 span만
    병합하고 각 행을 별도 annotation으로 처리한다.

    `_SourceSpan`을 넘기면 span마다 baseline 띠(`_span_redaction_band`)를 쓴다 —
    span bbox 전체는 일반 행간에서 이웃 줄 글리프까지 지운다. 사각형만 넘기면
    예전처럼 그 사각형(+0.25pt)을 쓴다.
    """
    if not source_spans:
        fallback = +rect
        fallback &= page.mediabox
        return (fallback,) if not fallback.is_empty else ()
    fitz = quiet_fitz()
    boxes = [
        _span_redaction_band(fitz, source)
        if isinstance(source, _SourceSpan)
        else _padded_rect(source)
        for source in source_spans
    ]
    ordered = sorted(boxes, key=lambda box: (box.y0, box.x0))
    groups: list[object] = []
    for source in ordered:
        merged = False
        for group in reversed(groups):
            vertical = max(0.0, min(group.y1, source.y1) - max(group.y0, source.y0))
            required = min(group.height, source.height) * 0.5
            horizontal_gap = max(0.0, source.x0 - group.x1, group.x0 - source.x1)
            if vertical >= required and horizontal_gap <= 1.5:
                group.include_rect(source)
                merged = True
                break
            if source.y0 > group.y1 + 1.5:
                break
        if not merged:
            groups.append(+source)
    output: list[object] = []
    for group in groups:
        group &= page.mediabox
        if not group.is_empty:
            output.append(group)
    return tuple(output)


def _source_text_rect(page, rect, source_spans: list[object]):
    """호환용 union. 실제 export redaction은 `_source_text_rects`를 사용한다."""
    rects = _source_text_rects(page, rect, source_spans)
    if not rects:
        return +rect
    actual = +rects[0]
    for source in rects[1:]:
        actual.include_rect(source)
    return actual
