"""조판 계획 — 번역문이 원문 자리에 들어가는지 검증하고 계획만 만든다.

이 모듈의 어떤 함수도 페이지를 변경하지 않는다. 리댁션·삽입은 계획이 전부
성립한 뒤 `build`가 한 번에 적용한다.
"""
from __future__ import annotations

import contextlib
import contextvars
import re
import math
from collections import Counter, OrderedDict
from dataclasses import replace
from html import escape
from pathlib import Path
from statistics import median

from ..pdf import quiet_fitz
from .constants import (
    _BLOCK_GAP_PT,
    _FLOW_JOIN_GAP_PT,
    _FLOW_OBSTACLE_GAP_PT,
    _FLOW_UPWARD_SLACK_PT,
    _LISTING_COLUMN_GAP_PT,
    _MIN_BODY_FONT_PT,
    _MIN_FONT_PT,
    _SHRINK_STEPS,
    _SINGLE_LINE_SCALES,
)
from .fonts import _metrics_font, _portable_text_for_font, _text_ink_bounds
from .geometry import (
    _ink_collides,
    _page_bounds,
    _rect_horizontal_overlap,
    _shape_has_automatic_orphan,
    _textbox_ink_rect,
)
from .models import _FlowCandidate, _LineSegment, _Replacement, _SourceSpan, _TextFitPlan
from .spans import _dominant_paint, _span_redaction_band
from .text import _TULU_MICROFIX

_TEXT_ORIGIN_RE = re.compile(
    r"1 0 0 1 ([-+0-9.]+) ([-+0-9.]+) Tm"
)

# 조판 시험(dry-run)용 빈 페이지 — 빌드마다 build가 trial_pages()로 연다(밖에서는 원문 페이지).
_TRIAL_PAGES: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "pdf_export_trial_pages", default=None,
)
# 열어 두는 시험 문서 수(최근에 쓴 기하 순) — 넘으면 가장 오래 안 쓴 것을 닫는다. 쪽은 차례로
# 조판하므로 기하가 바뀌면 이전 시험 문서는 거의 다시 쓰이지 않는다. 쪽 크기가 제각각인 문서
# (폰 스캔 자동 자르기·여러 출처를 합친 PDF)는 기하마다 문서를 열어 빌드 끝까지 쥐어, 100쪽에
# 시험 문서 82개·빌드 최대 메모리 379MB → 718MB(300쪽 1.9GB)로 늘고 속도 이득도 없었다
# (감사 delta-pdf-translate-3). 몇 개를 남기는 것은 두 크기가 번갈아 나오는 문서를 위해서다.
_TRIAL_CACHE_MAX = 4
# Shape(insert_textbox)가 읽는 페이지 기하 — 시험 페이지가 이것을 모두 같게 복제할 때만 쓴다
_SHAPE_GEOMETRY = (
    "mediabox", "cropbox", "mediabox_size", "cropbox_position", "transformation_matrix",
    "rotation", "rect",
)


@contextlib.contextmanager
def trial_pages():
    """빌드 한 번 동안 조판 시험용 빈 페이지를 기하별로 재사용하고 끝나면 닫는다.

    최근에 쓴 기하 _TRIAL_CACHE_MAX개만 열어 두고, 밀려난 시험 문서는 바로 닫는다."""
    cache: OrderedDict = OrderedDict()
    token = _TRIAL_PAGES.set(cache)
    try:
        yield
    finally:
        _TRIAL_PAGES.reset(token)
        for doc, _page in cache.values():
            _close_trial_doc(doc)


def _close_trial_doc(doc) -> None:
    if doc is not None:
        with contextlib.suppress(Exception):
            doc.close()


def _new_trial_page(page):
    """(시험 문서, 시험 페이지) — 원문 페이지의 Shape 기하를 그대로 복제하지 못하면 (None, None)."""
    fitz = quiet_fitz()
    doc = fitz.open()
    try:
        mediabox = page.mediabox
        scratch = doc.new_page(width=mediabox.width, height=mediabox.height)
        scratch.set_mediabox(mediabox)
        scratch.set_cropbox(page.cropbox)
        if page.rotation:
            scratch.set_rotation(page.rotation)
        if all(getattr(scratch, name) == getattr(page, name) for name in _SHAPE_GEOMETRY):
            return doc, scratch
    except Exception:  # noqa: BLE001 — 복제할 수 없는 기하면 원문 페이지로 시험한다
        pass
    with contextlib.suppress(Exception):
        doc.close()
    return None, None


def _trial_page(page):
    """조판 시험을 돌릴 페이지 — 빌드 중이면 기하가 같은 빈 페이지, 아니면 page 자체.

    Shape.insert_textbox는 시험마다 page.insert_font → CheckFont → get_page_fonts로 그 페이지의
    리소스 전체(폼 XObject 재귀 포함)를 다시 훑는다. 원문 논문 페이지는 폰트·폼이 많아 그 스캔이
    빌드 시간의 3분의 1을 넘었다(25쪽 cProfile: 시험 58,004회에 33s/87s, CropBox 사본 239,292회에
    110s/309s — P4). 빈 시험 페이지에는 우리 폰트만 있어 스캔이 거의 없다. 시험 결과(남는 높이·
    줄 위치·잉크)는 Shape가 읽는 기하(MediaBox 크기·CropBox 위치·변환 행렬·회전)와 폰트 파일로만
    정해지므로 원문 페이지에서 시험한 것과 같다. 폰트 리소스 이름은 빌드가 문서 전체에서 겹치지
    않게 예약하므로(_reserve_font_resource_names) 원문 페이지의 같은 이름 폰트를 재사용할 일도 없다."""
    cache = _TRIAL_PAGES.get()
    if cache is None:
        return page
    key = (tuple(page.mediabox), tuple(page.cropbox), page.rotation)
    entry = cache.get(key)
    if entry is None:
        entry = cache[key] = _new_trial_page(page)
        while len(cache) > _TRIAL_CACHE_MAX:
            # 쪽은 차례로 조판한다 — 지금 쪽이 쓰는 시험 페이지는 방금 넣은 것이라 닫지 않는다
            _close_trial_doc(cache.popitem(last=False)[1][0])
    else:
        cache.move_to_end(key)
    return entry[1] if entry[1] is not None else page


def _plan_listing_lines(
    page,
    segments: tuple[_LineSegment, ...],
    fontname: str,
    fontfile: str | None,
    avoid_rects: list[object],
    block_index: int,
    *,
    bold: bool = False,
) -> tuple[list[_Replacement], int]:
    """세그먼트를 원문 좌표 그대로 조판한다. `(계획, 교체 대상 세그먼트 수)`.

    조판이 원문 자리를 벗어나지 않으므로 flow 재배치가 필요 없다. 폭이 모자란
    세그먼트만 건너뛰어 그 줄의 원문을 남기고 나머지는 회수한다.
    """
    fitz = quiet_fitz()
    try:
        font = _metrics_font(fontfile, fontname)
    except Exception:  # noqa: BLE001 — 메트릭을 못 읽으면 기존 경로에 맡긴다
        return [], 0
    page_limit = _page_bounds(page).y1 - _BLOCK_GAP_PT
    planned: list[_Replacement] = []
    changed = 0
    for segment in segments:
        if not segment.text or segment.text == segment.original:
            continue
        changed += 1
        segment_bold = bold or segment.bold
        available = segment.x1 - segment.x0 - _LISTING_COLUMN_GAP_PT
        if available <= 1.0:
            continue
        # 원문보다 커지는 축소는 없다. 원문 자체가 6pt 미만인 리스팅은 그
        # 크기까지만 허용해 본문 하한 때문에 통째로 놓치지 않게 한다.
        floor = min(segment.size, _MIN_BODY_FONT_PT)
        for scale in _SINGLE_LINE_SCALES:
            size = max(_MIN_FONT_PT, segment.size * scale)
            if size + 0.01 < floor:
                break
            width = (
                font.text_length(segment.text, fontsize=size)
                if fontfile
                else fitz.get_text_length(
                    segment.text, fontname=fontname, fontsize=size,
                )
            )
            if width > available:
                continue
            # 원문이 이미 점유하던 줄 띠 안에 머무는 대체는 이웃과 새 충돌을
            # 만들지 않는다. 첨자만 있는 얕은 span에서 띠가 0에 가까워지지
            # 않도록 한글 실측 잉크(0.88em/-0.18em)를 하한으로 더한다.
            ink = fitz.Rect(
                segment.x0,
                min(segment.band[0], segment.baseline - size * 0.88),
                segment.x0 + width,
                max(segment.band[1], segment.baseline + size * 0.18),
            )
            if segment_bold:
                ink += (-0.5, -0.5, 0.5, 0.5)
            if ink.y1 > page_limit or _ink_collides(ink, avoid_rects):
                continue
            source_rect = +segment.spans[0].rect
            for span in segment.spans[1:]:
                source_rect |= span.rect
            planned.append(_Replacement(
                _TextFitPlan(
                    +ink,
                    size,
                    False,
                    0,
                    segment_bold,
                    None,
                    (float(segment.x0), float(segment.baseline)),
                    ink,
                    (float(segment.x0), float(segment.baseline)),
                ),
                segment.text,
                "listing",
                None,
                fontname,
                fontfile,
                source_rect,
                block_index,
                None,
                # span bbox가 아니라 baseline 띠 — 줄 단위 조판은 행간이 촘촘한 리스팅에서
                # 쓰이므로 위·아래 줄(보존되는 줄 포함) 글리프를 함께 지우기 쉽다.
                tuple(_span_redaction_band(fitz, span) for span in segment.spans),
                # 평탄화된 표의 머리행처럼 줄마다 색이 다를 수 있다.
                _dominant_paint(segment.spans),
            ))
            break
    return planned, changed


def _microfix_plan(
    fitz,
    rect,
    origin: tuple[float, float],
    text: str,
    fontsize: float,
    fontname: str,
    fontfile: str | None,
    spans: tuple[_SourceSpan, ...] = (),
) -> _Replacement | None:
    """원문 한 행 안에서 더 짧은 안전 치환만 허용하는 보존 텍스트 계획.

    `spans`를 주면 지울 영역을 span별 baseline 띠로 잡는다 — 참고문헌은 행간이
    촘촘해 사각형(+0.3pt)으로 지우면 위·아래 서지 항목의 글리프까지 사라진다.
    """
    try:
        font = _metrics_font(fontfile, fontname)
        width = (
            font.text_length(text, fontsize=fontsize)
            if fontfile
            else fitz.get_text_length(text, fontname=fontname, fontsize=fontsize)
        )
    except Exception:  # noqa: BLE001 — 미세 교정 실패 시 원문 보존
        return None
    if width > rect.width + 3.0:
        return None
    ink = fitz.Rect(
        origin[0],
        origin[1] - fontsize * font.ascender,
        origin[0] + width,
        origin[1] - fontsize * font.descender,
    )
    bands = tuple(_span_redaction_band(fitz, span) for span in spans)
    if bands:
        redact = +bands[0]
        for band in bands[1:]:
            redact.include_rect(band)
    else:
        redact = +rect
        redact += (-0.3, -0.3, 0.3, 0.3)
    return _Replacement(
        _TextFitPlan(
            +redact,
            fontsize,
            origin=origin,
            ink_rect=ink,
            first_origin=origin,
        ),
        text,
        "microfix",
        redact,
        fontname,
        fontfile,
        rect,
        redact_rects=bands,
        paint=_dominant_paint(spans),
    )


def _preserved_reference_microfixes(
    fitz,
    source_spans: list[_SourceSpan],
    fontname: str,
    fontfile: str | None,
) -> list[_Replacement]:
    """참고문헌 전체 reflow 없이 allowlist된 원문 조판 오류만 교정한다."""
    ordered = sorted(source_spans, key=lambda span: (span.origin[1], span.rect.x0))
    fixes: list[_Replacement] = []
    for index in range(len(ordered) - 2):
        first, slash, tail = ordered[index:index + 3]
        if (
            first.text == "T"
            and slash.text == "\\"
            and re.fullmatch(r'"\s*ulu\s+3:', tail.text, re.IGNORECASE)
            and max(
                abs(first.origin[1] - slash.origin[1]),
                abs(first.origin[1] - tail.origin[1]),
            ) <= 0.5
        ):
            union = +first.rect
            union.include_rect(slash.rect)
            union.include_rect(tail.rect)
            # serif 폰트에 'ü'가 없으면(AppleMyungjo) 그대로 찍을 때 'T□lu'와 U+0000이
            # 생긴다. 다른 번역 텍스트와 같은 이식성 보정을 거쳐 'Tulu 3:'로 낮춘다.
            plan = _microfix_plan(
                fitz,
                union,
                first.origin,
                _portable_text_for_font(_TULU_MICROFIX, fontfile),
                max(_MIN_FONT_PT, median((first.size, slash.size, tail.size))),
                fontname,
                fontfile,
                (first, slash, tail),
            )
            if plan is not None:
                fixes.append(plan)

    repeated_scheme = re.compile(r"^(https?://)\1$", re.IGNORECASE)
    for span in ordered:
        match = repeated_scheme.fullmatch(span.text)
        if match is None:
            continue
        plan = _microfix_plan(
            fitz,
            span.rect,
            span.origin,
            match.group(1),
            max(_MIN_FONT_PT, span.size),
            "cour",
            None,
            (span,),
        )
        if plan is not None:
            fixes.append(plan)
    return fixes


def _top_cleared_rect(rect, limit_y1: float, avoid) -> object | None:
    """윗변을 가리는 장애물 **아래에서** 시작하는 상자. 가릴 게 없으면 None.

    상자 후보는 지금까지 `rect`(원래 상자)와 `grown`(아래로 늘린 상자) 둘뿐이고
    둘 다 `rect.y0`에서 시작한다. 그림 범례 조각처럼 상자의 윗변만 2~3pt 덮는
    장애물이 있으면 첫 줄이 항상 충돌해 전부 실패한다 — 바로 아래에 쓸 공간이
    남아 있는데도(실측 p5 그림 캡션: 남은 12pt에 7.8pt 한 줄이 들어간다).
    옆으로 비켜 갈 수 있는 장애물(가로 겹침이 절반 미만)은 대상이 아니다.
    """
    cleared = rect.y0
    for other in avoid:
        if other is None or other.is_empty:
            continue
        if other.y0 > rect.y0 + 0.5 or other.y1 <= rect.y0 + 0.5:
            continue                       # 윗변을 덮고 있지 않다
        if other.y0 >= rect.y1 - 0.5:
            continue
        overlap = min(other.x1, rect.x1) - max(other.x0, rect.x0)
        if overlap < min(rect.width, other.width) * 0.5:
            continue                       # 옆으로 흘려 보낼 수 있다
        cleared = max(cleared, other.y1 + _FLOW_OBSTACLE_GAP_PT)
    if cleared <= rect.y0 + 0.5 or cleared >= limit_y1 - 0.5:
        return None
    out = +rect
    out.y0 = cleared
    out.y1 = limit_y1
    return out


def _text_exceeds_box_capacity(
    text: str,
    box,
    font,
    fontname: str,
    fontfile: str | None,
    base_pt: float,
    scales: tuple[float, ...],
    lineheights: tuple[float | None, ...],
    rotation: int,
) -> bool:
    """가장 낙관적인 조판 용량도 넘는 경우만 native 줄바꿈 전에 거른다.

    공백/명시 줄바꿈의 폭, 첫 행 ascender, 마지막 descender와 줄바꿈 손실은
    모두 무시한다. 가장 작은 글자·행간에서 한 행을 더 허용한 전체 폭조차
    부족한 문자열은 어떤 실제 textbox 후보에도 들어갈 수 없다. 불확실한
    글리프나 폰트 메트릭은 거르지 않고 기존 dry-run으로 넘긴다.
    """
    try:
        size = min(max(_MIN_FONT_PT, base_pt * scale) for scale in scales)
        default_height = float(font.ascender) - float(font.descender)
        if not math.isfinite(default_height) or default_height <= 0:
            return False
        default_height = default_height if default_height > 1.0 else 1.2
        lineheight = min(float(value or default_height) for value in lineheights)
        width, height = float(box.width), float(box.height)
        if rotation % 180:
            width, height = height, width
        advance = size * lineheight
        if not all(math.isfinite(value) and value > 0 for value in (size, width, height, advance)):
            return False
        # PyMuPDF는 파일 폰트의 개별 advance를 더하고 내장 CJK는 전각을 쓴다.
        # 문자열 전체를 매번 재측정하지 않고 고유 문자별 폭을 한 번만 읽는다.
        counts = Counter(char for char in text if not char.isspace())
        required_width = 0.0
        fitz = quiet_fitz()
        for char, count in counts.items():
            if not font.has_glyph(ord(char)):
                return False
            glyph_width = (
                float(font.text_length(char, fontsize=size))
                if fontfile
                else float(fitz.get_text_length(char, fontname=fontname, fontsize=size))
            )
            if not math.isfinite(glyph_width) or glyph_width < 0:
                return False
            # 단일 글리프가 상자보다 넓은 특이 메트릭은 native 삽입기에게 맡긴다.
            if glyph_width > width:
                return False
            required_width += glyph_width * count
        optimistic_lines = math.floor(height / advance) + 1
        capacity = (width + 1.0) * optimistic_lines
        return math.isfinite(required_width) and required_width > capacity + 1.0
    except Exception:  # noqa: BLE001 — 성능 가드는 메트릭 불확실 시 fail-open
        return False


def _plan_shrink_to_fit(
    page, rect, text: str, base_pt: float, fontname: str, fontfile: str | None,
    *, max_rect=None, align: int = 0, bold: bool = False,
    lineheights: tuple[float | None, ...] = (None,),
    avoid_rects: list[object] | None = None,
    scales: tuple[float, ...] = _SHRINK_STEPS,
) -> _TextFitPlan | None:
    """Shape로 실제 삽입과 동일한 조판을 dry-run해 안전한 계획만 반환한다.

    원문 리댁션보다 먼저 실행하는 것이 핵심이다. 번역문이 아무 크기로도 들어가지
    않으면 None을 반환해 해당 원문 블록을 그대로 보존한다.
    """
    rot = page.rotation
    fitz = quiet_fitz()
    metrics_match = True
    try:
        font = _metrics_font(fontfile, fontname)
    except Exception:  # noqa: BLE001 — 삽입기와 동일한 내장 CJK로 메트릭 폴백
        font = _metrics_font(None, "korea")
        metrics_match = False

    page_limit = _page_bounds(page).y1 - _BLOCK_GAP_PT
    grown = +(max_rect if max_rect is not None else rect)
    if max_rect is None:
        grown.y1 = page_limit
    # max_rect은 성장 후보의 폭만 정한다. 원래 상자도 여전히 시도하므로 두
    # 후보를 모두 덮는 낙관적 용량으로 비교해야 좁은 성장 상자 때문에 거르지 않는다.
    capacity_box = +grown
    capacity_box.include_rect(rect)
    if metrics_match and _text_exceeds_box_capacity(
        text, capacity_box, font, fontname, fontfile, base_pt, scales, lineheights, rot,
    ):
        return None
    base = +rect
    base.y1 = min(base.y1, grown.y1)
    if base.y1 <= base.y0 + 0.5:
        return None
    candidates = [(base, False)]
    if grown.y1 > base.y1 + 0.5:
        candidates.append((grown, True))
    avoid = avoid_rects or []
    cleared = _top_cleared_rect(base, grown.y1, avoid)
    if cleared is not None:
        candidates.append((cleared, True))
    orphan_fallback: _TextFitPlan | None = None
    trial = _trial_page(page)

    # OCR bbox는 원본 글리프에 딱 맞지만 CJK 폰트의 ascender/descender는 더 높다.
    # 같은 크기에서 원래 상자 → 충돌 없는 확장 상자 순으로 시도한 뒤에야 축소한다.
    # 그렇지 않으면 18pt 제목이 원래 상자의 12.6pt에 먼저 들어가 계층이 무너진다.
    for scale in scales:
        size = max(_MIN_FONT_PT, base_pt * scale)
        # 한국어 본문은 영문 기본 leading보다 넓은 1.44 이상 행간이 자연스럽다.
        # 같은 글자 크기에서 자연 행간 → 조밀한 행간 순으로 먼저 시도하고,
        # 그 뒤에만 폰트를 축소한다. 이 순서가 짧은 번역문 사이의 큰 흰 구멍과
        # 긴 번역문만 유난히 작아지는 현상을 동시에 줄인다.
        for candidate, expanded in candidates:
            for lineheight in lineheights:
                kwargs = {
                    "fontsize": size,
                    "fontname": fontname,
                    "fontfile": fontfile,
                    "align": align,
                    "rotate": rot,
                    "color": (0, 0, 0),
                    "lineheight": lineheight,
                }
                if bold:
                    # CJK 시스템 폰트가 단일 TTC/regular 파일인 환경에서도 제목 계층을
                    # 보존한다. fill+stroke는 글자 외곽만 약하게 굵게 하며 조판 폭은 같다.
                    kwargs.update({
                        "render_mode": 2,
                        "fill": (0, 0, 0),
                        # border_width는 pt가 아니라 fontsize 비율이다. 2%만 더해
                        # CJK 획이 서로 붙지 않는 얇은 합성 볼드를 만든다.
                        "border_width": 0.02,
                    })
                shape = trial.new_shape()
                spare = shape.insert_textbox(candidate, text, **kwargs)
                if spare >= 0:
                    ink = _textbox_ink_rect(
                        page, candidate, shape, size, font, spare, bold,
                    )
                    if ink.y1 > page_limit:
                        continue
                    if _ink_collides(ink, avoid):
                        continue
                    first_origin = None
                    origins = _TEXT_ORIGIN_RE.findall(shape.text_cont)
                    if origins:
                        raw_x, raw_y = origins[0]
                        point = fitz.Point(float(raw_x), float(raw_y))
                        if page.rotation == 0:
                            point = point * page.transformation_matrix
                        first_origin = (float(point.x), float(point.y))
                    plan = _TextFitPlan(
                        +candidate,
                        size,
                        expanded,
                        align,
                        bold,
                        lineheight,
                        ink_rect=ink,
                        first_origin=first_origin,
                    )
                    if _shape_has_automatic_orphan(shape, text):
                        orphan_fallback = orphan_fallback or plan
                        continue
                    return plan
    # 단일 scale 호출은 상위 flow planner가 다음 scale을 시도하게 None을 준다.
    # 전체 scale 호출에서도 균형 해법이 전혀 없을 때만 읽을 수 있는 첫 계획을 쓴다.
    return orphan_fallback if len(scales) > 1 else None


def _noto_visible_ink_bounds(text: str) -> tuple[float, float] | None:
    """Noto CJK 문자열의 보수적 실측 ascender/descender를 반환한다."""
    if not text:
        return None
    ascender = 0.86
    descender = -0.12
    # Noto CJK에서 직접 실측한 흔한 논문용 문장부호만 허용한다. Unicode의
    # punctuation 전체를 같은 bbox로 취급하면 괄호·쉼표의 하단 잉크를 놓치며,
    # 드문 기호는 모양이 제각각이므로 전역 폰트 메트릭으로 폴백하는 편이 안전하다.
    measured_safe_punctuation = frozenset(
        ".:!?<>-\u2010\u2011\u2012\u2013\u2014\u2026+=*&%#'\""
    )
    measured_mid_punctuation = frozenset(",;[]_/@\\")
    measured_deep_punctuation = frozenset("(){}")
    measured_superscripts = frozenset("\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")
    for char in text:
        codepoint = ord(char)
        if (
            char.isspace()
            or "0" <= char <= "9"
            or 0x1100 <= codepoint <= 0x11FF
            or 0x3130 <= codepoint <= 0x318F
            or 0xA960 <= codepoint <= 0xA97F
            or 0xAC00 <= codepoint <= 0xD7A3
            or 0xD7B0 <= codepoint <= 0xD7FF
            or 0x3040 <= codepoint <= 0x30FF
            or 0x3400 <= codepoint <= 0x4DBF
            or 0x4E00 <= codepoint <= 0x9FFF
        ):
            continue
        if char.isascii() and char.isalpha():
            # 기본 Latin은 한글보다 높지 않지만 g/j/p/q/y의 descender는
            # 약 -0.26em까지 내려온다.
            if char.lower() in "gjpqy":
                descender = min(descender, -0.27)
            continue
        if char in measured_safe_punctuation:
            continue
        if char in measured_mid_punctuation:
            # 쉼표·세미콜론·대괄호는 약 -0.17em까지 내려간다.
            descender = min(descender, -0.20)
            continue
        if char in measured_deep_punctuation:
            # 괄호류는 실측 약 -0.206em이며 반올림 여유를 더한다.
            descender = min(descender, -0.23)
            continue
        if char in measured_superscripts:
            ascender = max(ascender, 1.00)
            descender = min(descender, -0.27)
            continue
        # 결합 악센트·Latin Extended·Greek 및 미실측 문장부호는 Noto의 전역
        # 1.151/-0.286em bbox로 되돌린다. 예: Ắ는 1.0em보다 위까지 올라간다.
        return None
    return ascender, descender


def _font_outline_ink_bounds(font, text: str, max_size: float) -> tuple[float, float] | None:
    """행 메트릭보다 작은 폰트 전체의 윤곽 bbox는 안전한 compact 배치에 쓴다.

    ascender/descender에는 행간용 여백이 포함될 수 있다. Font.bbox는 해당
    폰트의 모든 글리프 윤곽을 덮으므로 Noto 전용 실측값을 다른 폰트에 적용할
    필요가 없다. 폴백 글리프는 이 bbox 밖일 수 있으므로 전부 해당 폰트에
    있는 문자열에만 사용한다.
    """
    try:
        bounds = font.bbox
        ascender, descender = float(bounds.y1), float(bounds.y0)
        metric_ascender, metric_descender = float(font.ascender), float(font.descender)
        if (
            not all(math.isfinite(value) for value in (ascender, descender))
            or not descender <= 0 < ascender
            or ascender - descender >= metric_ascender - metric_descender
            # 충돌 검사는 span 주위 0.5pt를 더 본다. 두 compact 줄의 윤곽이
            # 각각 span 밖으로 나와도 합계가 그 여유보다 작게 제한한다.
            or max(0.0, ascender - metric_ascender, metric_descender - descender)
            * max_size > 0.2
            or not all(font.has_glyph(ord(char)) for char in set(text) if not char.isspace())
        ):
            return None
        return ascender, descender
    except Exception:  # noqa: BLE001 — 윤곽 bbox가 없거나 불확실하면 기존 메트릭 유지
        return None


def _plan_single_line(
    page,
    rect,
    text: str,
    base_pt: float,
    fontname: str,
    fontfile: str | None,
    *,
    max_rect=None,
    align: int = 0,
    bold: bool = False,
    avoid_rects: list[object] | None = None,
    scales: tuple[float, ...] = _SINGLE_LINE_SCALES,
    in_cell: bool = False,
) -> _TextFitPlan | None:
    """한 줄 번역을 원문 baseline 크기로 배치한다.

    `insert_textbox()`는 CJK ascender/descender 전체가 얕은 OCR bbox 안에 들어가야
    성공으로 판정하므로, 실제로는 한 줄이 넉넉히 들어가는 제목·목록 항목도 60~70%로
    축소하는 문제가 있다. 줄바꿈이 필요 없고 가로 폭이 맞는 경우에는 폰트 메트릭으로
    baseline을 계산해 `insert_text()` 경로를 사용한다.

    `in_cell`은 스캔 표의 셀이다. 괘선과 이웃 셀은 픽셀이라 보이는 글자에만 닿지 않으면
    되므로, 폰트의 행 상자 대신 글자 윤곽으로 자리와 충돌을 재고 `ink_rect`도 그 상자다.
    """
    if not text or "\n" in text:
        return None
    fitz = quiet_fitz()
    try:
        font = _metrics_font(fontfile, fontname)
    except Exception:  # noqa: BLE001 — textbox 폴백이 있으므로 품질 경로만 포기
        return None
    vertical = +(max_rect if max_rect is not None else rect)
    working = +rect
    working.y1 = min(working.y1, vertical.y1)
    if working.y1 <= working.y0 + 0.5:
        return None
    capacity_box = +vertical
    capacity_box.include_rect(working)
    # 계획 사각형은 비회전 PDF 좌표지만 줄은 **화면(표시) 공간**에서 가로로 놓인다.
    # 회전 페이지에서 비회전 좌표로 baseline을 계산하면 90/270도 페이지의 끝 글자가
    # 재단되므로, 줄 기하는 표시 공간에서 계산하고 결과(origin·잉크)만 비회전 좌표로
    # 되돌린다. insert_text(origin, rotate=page.rotation)가 그 점에서 화면상 가로로
    # 쓴다. 예전에는 회전 페이지에서 이 경로를 통째로 꺼서, 얕은 OCR 상자의 모든
    # 줄이 textbox 경로의 최후 수단 축소(≈0.7배)로 떨어졌다. 회전 0이면 항등 변환이다.
    to_display = page.rotation_matrix
    to_page = page.derotation_matrix

    def _shown(value):
        out = value * to_display
        out.normalize()
        return out

    vertical = _shown(vertical)
    working_page = working
    working = _shown(working)
    if _text_exceeds_box_capacity(
        text, _shown(capacity_box), font, fontname, fontfile, base_pt, scales,
        (None,), 0,
    ):
        return None
    avoid = avoid_rects or []
    outline_bounds = (
        _font_outline_ink_bounds(
            font, text, max(_MIN_FONT_PT, base_pt * max(scales, default=1.0)),
        ) if fontfile and not bold else None
    )
    outline = _text_ink_bounds(fontfile, text) if in_cell and not bold else None
    for scale in scales:
        size = max(_MIN_FONT_PT, base_pt * scale)
        # PyMuPDF의 내장 CJK 폰트는 ``Font.text_length()``와 실제
        # ``Page.insert_text()``가 서로 다른 폭을 보고한다. 예를 들어 korea
        # 폰트의 Font API는 ASCII 공백을 약 0.26em으로 계산하지만 PDF 삽입기는
        # 모든 문자를 1em 전각으로 인코딩한다. 그 값을 그대로 가운데 정렬에 쓰면
        # Linux 폴백 환경에서 제목이 오른쪽으로 밀린다. 파일 폰트는 Font 메트릭을,
        # 내장 폰트는 실제 삽입기와 계약이 같은 get_text_length()를 사용한다.
        width = (
            font.text_length(text, fontsize=size)
            if fontfile
            else fitz.get_text_length(text, fontname=fontname, fontsize=size)
        )
        if width > working.width + 0.25:
            continue
        if align == 1:
            x = working.x0 + (working.width - width) / 2
        elif align == 2:
            x = working.x1 - width
        else:
            x = working.x0
        layout_ascender = float(font.ascender)
        layout_descender = float(font.descender)
        # Noto CJK는 실제 한글 잉크(약 0.85em/-0.12em)보다 em bbox를
        # 1.151em/-0.286em으로 크게 보고한다. 얕은 표 행과 저자 소속 한 줄에서
        # 그 전역 메트릭을 쓰면 보이는 글자는 충분히 들어가도 통째로 보존된다.
        # 다만 Latin descender·diacritic는 이 범위를 벗어나므로 글자 종류별
        # 보수적 실측 상한이 있고 전체 bbox가 들어가지 않는 문자열에만 줄인다.
        # 높이가 넉넉하면 전역 bbox를 유지해 표의 위쪽 rule 안으로 span이
        # 돌출하지 않게 한다. 알 수 없는 문자와 bold도 전역 bbox를 사용한다.
        visible_bounds = _noto_visible_ink_bounds(text)
        if outline is not None:
            if size * (layout_ascender - layout_descender) > vertical.y1 - working.y0:
                layout_ascender, layout_descender = outline
        elif (
            fontfile
            and not bold
            and layout_ascender - layout_descender > 1.30
            and "Noto" in font.name
            and "CJK" in font.name
            and visible_bounds is not None
            and size * (layout_ascender - layout_descender)
            > vertical.y1 - working.y0
        ):
            measured_ascender, measured_descender = visible_bounds
            layout_ascender = min(layout_ascender, measured_ascender)
            layout_descender = max(layout_descender, measured_descender)
        elif (
            outline_bounds is not None
            and size * (layout_ascender - layout_descender)
            > vertical.y1 - working.y0
        ):
            # Malgun 등은 전역 윤곽 bbox가 행 메트릭보다 작다. 기존 축소
            # 하한을 더 낮추지 않고 그 보수적 윤곽 안에서 baseline만 계산한다.
            layout_ascender, layout_descender = outline_bounds
        baseline = working.y0 + size * layout_ascender
        glyph_bottom = baseline - size * layout_descender
        # max_rect은 다음 블록 앞 5pt에서 끝난다. 폰트 bbox의 descender는 한글
        # 글리프가 실제로 쓰지 않는 하단까지 포함하므로 그 안전 여백만 허용한다.
        if glyph_bottom > vertical.y1:
            continue
        # 실측 잉크는 얕은 OCR 상자 안의 baseline 계산에만 사용한다. 실제 PDF
        # span은 여전히 폰트의 전역 ascender/descender로 추출되므로 같은 범위를
        # 예약해야 다음 블록이 위쪽 glyph bbox 안으로 끌려 들어오지 않는다.
        # Noto에서 작은 실측 상자를 예약하면 flow의 3pt 간격보다 0.291em 위로
        # 돌출하는 다음 행의 bbox가 앞 단락과 겹칠 수 있다.
        ink_ascender, ink_descender = outline or (float(font.ascender), float(font.descender))
        ink = fitz.Rect(
            x, baseline - size * ink_ascender, x + width, baseline - size * ink_descender,
        )
        if bold:
            ink += (-0.5, -0.5, 0.5, 0.5)
        # 충돌 판정·예약은 다른 계획들과 같은 비회전 좌표로 한다.
        ink = ink * to_page
        ink.normalize()
        if _ink_collides(ink, avoid):
            continue
        # Point 타입 없이 행렬을 직접 적용한다(측정용 대역 fitz에도 Point가 없다).
        origin = (
            float(x * to_page.a + baseline * to_page.c + to_page.e),
            float(x * to_page.b + baseline * to_page.d + to_page.f),
        )
        return _TextFitPlan(
            +working_page,
            size,
            False,
            align,
            bold,
            None,
            origin,
            ink,
            origin,
        )
    return None


def _rich_prefix_markup(text: str, bold_prefix: tuple[str, str]) -> str:
    """run-in prefix만 한 번 기록하는 HTML 조각을 만든다."""
    def rich_escape(value: str) -> str:
        """한국어 하이픈 합성어가 글자 중간에서 꺾이지 않는 HTML로 escape."""
        chunks: list[str] = []
        cursor = 0
        for match in re.finditer(r"(?<![가-힣])([가-힣]+(?:[-‐‑][가-힣]+)+)(?![가-힣])", value):
            chunks.append(escape(value[cursor:match.start()]))
            chunks.append(f'<span class="nowrap">{escape(match.group(1))}</span>')
            cursor = match.end()
        chunks.append(escape(value[cursor:]))
        return "".join(chunks)

    leading, prefix = bold_prefix
    first, separator, rest_lines = text.partition("\n")
    start = len(leading)
    if not first.startswith(leading) or first[start:start + len(prefix)] != prefix:
        return ""
    remainder = first[start + len(prefix):]
    first_html = f"{rich_escape(leading)}<b>{rich_escape(prefix)}</b>{rich_escape(remainder)}"
    if separator:
        first_html += "<br>" + "<br>".join(
            rich_escape(line) for line in rest_lines.splitlines()
        )
    return first_html


def _rich_prefix_css(
    fontfile: str,
    fontsize: float,
    align: int,
    lineheight: float,
    archive: object | None = None,
) -> tuple[str, object]:
    """scratch 조판용 CSS와 폰트 Archive. `archive`를 주면 그대로 재사용한다.

    Archive는 폰트 파일을 통째로 읽는다(서브셋이 없으면 시행마다 26MB). 한 블록의
    시행(크기 × 상자 × 행간)은 모두 같은 폰트를 쓰므로 호출부가 한 번만 만든다.
    """
    fitz = quiet_fitz()
    font_path = Path(fontfile)
    if archive is None:
        archive = fitz.Archive(str(font_path), font_path.name)
    text_align = {1: "center", 2: "right", 3: "justify"}.get(align, "left")
    css = (
        f"@font-face {{font-family:uocr-rich;src:url('{font_path.name}');}}"
        "body,p{margin:0;padding:0;}"
        f"body{{font-family:uocr-rich;font-size:{fontsize:.6f}pt;"
        f"line-height:{lineheight:.6f};text-align:{text_align};color:#000;}}"
        # 1/255 blue is visually black but forces Story to split the prefix into
        # a distinct span. The scratch span is never committed; its origin is
        # used to insert each run exactly once with a synthetic bold stroke.
        "b{font-family:uocr-rich;font-weight:400;color:#000001;}"
        ".nowrap{white-space:nowrap;}"
    )
    return css, archive


def _reconstruct_rich_runs(
    source: str,
    raw_runs: tuple[tuple[float, float, str, bool], ...],
) -> tuple[tuple[float, float, str, bool], ...] | None:
    """Story가 NUL/비분리 하이픈으로 바꾼 글자를 원문 순서로 되돌린다."""
    source_index = 0
    rebuilt: list[tuple[float, float, str, bool]] = []

    def equivalent(left: str, right: str) -> bool:
        if left.isspace() and right.isspace():
            return True
        if left in {"-", "‐", "‑"} and right in {"-", "‐", "‑"}:
            return True
        return left == right

    for x, y, raw_text, is_prefix in raw_runs:
        output: list[str] = []
        for raw_char in raw_text:
            while source_index < len(source) and source[source_index] == "\n":
                source_index += 1
            # MuPDF Story는 폰트에 따라 숫자와 일부 기호를 NUL뿐 아니라
            # BMP private-use 문자로 돌려준다. 둘 다 원문의 같은 순서 글자로
            # 복원해 실제 PDF에 tofu가 들어가는 것을 막는다.
            if raw_char == "\x00" or 0xE000 <= ord(raw_char) <= 0xF8FF:
                while source_index < len(source) and source[source_index].isspace():
                    source_index += 1
                if source_index >= len(source):
                    return None
                output.append(source[source_index])
                source_index += 1
                continue
            if not raw_char.isspace():
                # 자동 줄바꿈에서 빠진 원문 공백은 다음 run의 origin이 대신한다.
                while source_index < len(source) and source[source_index].isspace():
                    source_index += 1
            if source_index >= len(source) or not equivalent(
                source[source_index], raw_char,
            ):
                return None
            output.append(source[source_index])
            source_index += 1
        rebuilt.append((x, y, "".join(output), is_prefix))
    while source_index < len(source) and source[source_index].isspace():
        source_index += 1
    if source_index != len(source):
        return None

    # Story는 폰트에 없는 숫자를 PUA run으로 따로 나눌 수 있다. 복원한 각 run을
    # 원래 x-origin에 따로 삽입하면 PUA의 넓은 advance가 남아 `Llama- 3`처럼
    # 보인다. 같은 baseline·스타일의 인접 run은 원문 순서대로 한 번에 삽입해
    # 실제 복원 문자열의 폭으로 자연스럽게 이어지게 한다.
    merged: list[tuple[float, float, str, bool]] = []
    for x, y, run_text, is_prefix in rebuilt:
        if (
            merged
            and abs(merged[-1][1] - y) <= 0.1
            and merged[-1][3] == is_prefix
        ):
            previous = merged[-1]
            merged[-1] = (
                previous[0], previous[1], previous[2] + run_text, is_prefix,
            )
        else:
            merged.append((x, y, run_text, is_prefix))
    return tuple(merged)


def _plan_rich_prefix(
    page,
    rect,
    text: str,
    bold_prefix: tuple[str, str],
    base_pt: float,
    fontfile: str | None,
    *,
    max_rect=None,
    align: int = 0,
    lineheights: tuple[float | None, ...] = (None,),
    avoid_rects: list[object] | None = None,
    scales: tuple[float, ...] = _SHRINK_STEPS,
) -> _TextFitPlan | None:
    """HTML rich text를 scratch page에서 실제 조판해 prefix-only bold를 검증한다."""
    if not fontfile or page.rotation != 0:
        return None
    markup = _rich_prefix_markup(text, bold_prefix)
    if not markup:
        return None
    fitz = quiet_fitz()
    page_limit = _page_bounds(page).y1 - _BLOCK_GAP_PT
    grown = +(max_rect if max_rect is not None else rect)
    if max_rect is None:
        grown.y1 = page_limit
    base = +rect
    base.y1 = min(base.y1, grown.y1)
    if base.y1 <= base.y0 + 0.5:
        return None
    candidates = [(base, False)]
    if grown.y1 > base.y1 + 0.5:
        candidates.append((grown, True))
    avoid = avoid_rects or []
    orphan_fallback: _TextFitPlan | None = None
    archive = None
    for scale in scales:
        size = max(_MIN_FONT_PT, base_pt * scale)
        for candidate, expanded in candidates:
            for requested_lineheight in lineheights:
                lineheight = float(requested_lineheight or 1.44)
                scratch = fitz.open()
                try:
                    scratch_page = scratch.new_page(
                        width=page.mediabox.width,
                        height=page.mediabox.height,
                    )
                    css, archive = _rich_prefix_css(
                        fontfile, size, align, lineheight, archive,
                    )
                    spare, actual_scale = scratch_page.insert_htmlbox(
                        candidate,
                        markup,
                        css=css,
                        archive=archive,
                        scale_low=1,
                    )
                    if spare < 0 or actual_scale < 0.999:
                        continue
                    # 같은 scratch 페이지를 줄 상자와 run 복원에 함께 쓴다(추출 1회).
                    scratch_blocks = scratch_page.get_text("dict").get("blocks", [])
                    scratch_lines = [
                        line
                        for block in scratch_blocks
                        for line in block.get("lines", [])
                        if line.get("bbox")
                    ]
                    line_rects = [fitz.Rect(line.get("bbox")) for line in scratch_lines]
                    if not line_rects:
                        continue
                    raw_runs = tuple(
                        (
                            float((span.get("origin") or span["bbox"][:2])[0]),
                            float((span.get("origin") or span["bbox"][:2])[1]),
                            str(span.get("text") or ""),
                            bool(int(span.get("color") or 0)),
                        )
                        for block in scratch_blocks
                        for line in block.get("lines", [])
                        for span in line.get("spans", [])
                        if str(span.get("text") or "")
                    )
                    rich_runs = _reconstruct_rich_runs(text, raw_runs)
                    if not rich_runs or not any(run[3] for run in rich_runs):
                        continue
                    ink = +line_rects[0]
                    for line_rect in line_rects[1:]:
                        ink.include_rect(line_rect)
                    ink += (-0.5, -0.5, 0.5, 0.5)
                    if ink.y1 > page_limit:
                        continue
                    if _ink_collides(ink, avoid):
                        continue
                    plan = _TextFitPlan(
                        +candidate,
                        size,
                        expanded,
                        align,
                        False,
                        lineheight,
                        ink_rect=ink,
                        rich_runs=rich_runs,
                    )
                    line_texts = [
                        "".join(str(span.get("text") or "") for span in line.get("spans", []))
                        for line in scratch_lines
                    ]
                    explicit_last = re.sub(
                        r"\s+", "", text.splitlines()[-1],
                    ) if text else ""
                    short_last_line = bool(
                        len(explicit_last) > 5
                        and len(line_texts) > 1
                        and 0 < len(re.sub(r"\s+", "", line_texts[-1])) <= 5
                    )
                    if short_last_line:
                        orphan_fallback = orphan_fallback or plan
                        continue
                    return plan
                finally:
                    scratch.close()
    return orphan_fallback if len(scales) > 1 else None


def _flow_components(candidates: list[_FlowCandidate]) -> list[list[_FlowCandidate]]:
    """같은 단에서 맞닿은 번역 블록을 위에서 아래로 묶는다."""
    components: list[list[_FlowCandidate]] = []
    for candidate in sorted(candidates, key=lambda item: (item.rect.y0, item.rect.x0)):
        choices: list[tuple[float, float, float, int]] = []
        for index, component in enumerate(components):
            previous = component[-1]
            overlap = _rect_horizontal_overlap(previous.rect, candidate.rect)
            required = min(previous.rect.width, candidate.rect.width) * 0.35
            gap = candidate.rect.y0 - previous.rect.y1
            if overlap < required or gap > _FLOW_JOIN_GAP_PT:
                continue
            center_distance = abs(
                (previous.rect.x0 + previous.rect.x1)
                - (candidate.rect.x0 + candidate.rect.x1)
            )
            choices.append((overlap / max(1.0, required), -abs(gap), -center_distance, index))
        if choices:
            components[max(choices)[-1]].append(candidate)
        else:
            components.append([candidate])
    return components


def _flow_gap(previous: _FlowCandidate, current: _FlowCandidate) -> float:
    """제목 계층은 보존하면서 본문 흐름의 과도한 흰 구멍을 피한다."""
    if current.block_type == "title":
        return 8.0
    if previous.block_type == "title":
        return 5.0
    if current.block_type in {"caption", "image_caption", "table_caption"}:
        return 2.0
    return 3.0


def _plan_flow_group(
    page,
    candidates: list[_FlowCandidate],
    fixed_rects: list[object],
    *,
    scales: tuple[float, ...] = _SHRINK_STEPS,
    min_pt: float = _MIN_BODY_FONT_PT,
    decorative_rects: list[object] | None = None,
    bounds: object | None = None,
) -> list[_Replacement] | None:
    """인접 블록을 순차 reflow하고 전부 성공할 때만 계획을 확정한다.

    scales/min_pt는 최후 수단 호출이 가독성 하한을 낮춰 다시 시도할 때만 넘긴다
    (원문을 남기는 것보다 작게라도 번역을 놓는 편이 낫기 때문 — constants의
    _LASTRESORT_SHRINK_STEPS 주석 참조).

    `fixed_rects`는 반드시 피해야 하는 장애물(남는 원문 span·그림·이미 계획된
    번역 잉크)이고, `decorative_rects`는 벡터 도형에서 온 장애물이다. 블록 안쪽을
    가로지르는 전폭 띠를 '피할 수 없는 장식'으로 빼 주는 예외는 도형에만 적용한다.

    `bounds`는 원문이 들어 있던 상자의 안쪽이다. 주면 번역문은 그 밖으로 자라거나 옮겨 가지
    않는다 — 안 들어가면 줄이고, 그래도 안 되면 실패한다.
    """
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda item: (item.rect.y0, item.rect.x0))
    column_x0 = min(item.rect.x0 for item in ordered)
    column_x1 = max(item.rect.x1 for item in ordered)
    column_width = max(1.0, column_x1 - column_x0)
    original_start = min(item.rect.y0 for item in ordered)
    original_bottom = max(item.rect.y1 for item in ordered)

    def _in_column(rects) -> list[object]:
        return [
            rect for rect in rects or ()
            if rect is not None
            and not rect.is_empty
            and _rect_horizontal_overlap(
                quiet_fitz().Rect(column_x0, rect.y0, column_x1, rect.y1), rect,
            ) >= min(column_width, rect.width) * 0.15
        ]

    # 자기 세로 구간을 가로지르는 **단 폭 전체** 도형 띠는 피할 방법이 없다.
    # 큰 도형(코드 상자 테두리·배경 채움)을 테두리 띠로 바꿀 때 생기는 가로 띠가
    # 하필 본문 블록 안쪽에 놓이는 경우가 그렇다(실측 p5 블록8: 338–438pt 상자
    # 안의 y=343.0–344.5 전폭 띠). 원문 글자는 그 띠를 가로질러 인쇄돼 있으므로
    # 장애물이 아니라 장식이다 — 남겨 두면 자리가 있는 번역이 no_fit으로 버려진다.
    # 이 예외는 **도형에만** 쓴다. 예전에는 남는 원문 span에도 적용돼, 두 번역 문단
    # 사이에 끼어 남는 전폭 한 줄(OCR이 놓친 줄, 번역이 원문과 같은 줄)이 장애물에서
    # 빠지고 한국어가 그 영문 위에 겹쳐 찍혔다.
    def _unavoidable_interior(rect) -> bool:
        if not (original_start + 0.5 < rect.y0 and rect.y1 < original_bottom - 0.5):
            return False
        covered = min(rect.x1, column_x1) - max(rect.x0, column_x0)
        return covered >= column_width * 0.95

    relevant_fixed = _in_column(fixed_rects)
    relevant_fixed.extend(
        rect for rect in _in_column(decorative_rects)
        if not _unavoidable_interior(rect)
    )
    page_area_bounds = _page_bounds(page)
    lower_bound = page_area_bounds.y0 + _BLOCK_GAP_PT
    if bounds is not None:
        lower_bound = max(lower_bound, bounds.y0)
    for obstacle in relevant_fixed:
        if obstacle.y1 <= original_start + 0.5:
            lower_bound = max(lower_bound, obstacle.y1 + _FLOW_OBSTACLE_GAP_PT)
    shifted_start = max(
        lower_bound,
        original_start - _FLOW_UPWARD_SLACK_PT,
    )
    preferred_start = max(original_start, lower_bound)
    starts = [preferred_start]
    if shifted_start < preferred_start - 0.5:
        starts.append(shifted_start)

    end = page_area_bounds.y1 - _BLOCK_GAP_PT
    if bounds is not None:
        end = min(end, bounds.y1)
    for obstacle in relevant_fixed:
        if obstacle.y0 > original_bottom + 0.5:
            end = min(end, obstacle.y0 - _FLOW_OBSTACLE_GAP_PT)
    if end <= shifted_start + 0.5:
        return None

    # 읽기 순서 하한. compact 재배치는 후보를 앞 후보 잉크 바로 뒤에 붙이므로,
    # 원래 두 후보 사이에 있던 보존 콘텐츠(남는 원문 줄·짧은 수식·그림)를 건너뛰어
    # 뒤 문단을 그 위로 끌어올렸다 — 수식 설명('where x is…')이 수식보다 먼저
    # 나오는 식의 순서 뒤바뀜이다. 후보의 원래 윗변보다 위에서 끝나는(즉 원래
    # 그 후보보다 먼저 읽히던) 이 단의 장애물 아래에서만 시작하게 한다. 원래
    # 윗변보다 아래로는 밀지 않으므로 non-compact 배치는 그대로다.
    def _reading_floor(candidate: _FlowCandidate) -> float:
        floor = original_start
        for obstacle in relevant_fixed:
            if (
                obstacle.y0 >= original_start - 0.5
                and obstacle.y1 <= candidate.rect.y0 + 0.5
            ):
                floor = max(floor, obstacle.y1 + _FLOW_OBSTACLE_GAP_PT)
        return min(candidate.rect.y0, floor)

    reading_floors = {id(candidate): _reading_floor(candidate) for candidate in ordered}

    # 이 flow에서 가장 작은 블록이 _MIN_BODY_FONT_PT 아래로 내려가는 축소는
    # 읽을 수 없는 번역이 된다 — 시도하지 않고 원문을 보존한다.
    smallest_pt = min(item.base_pt for item in ordered)
    readable_scales = tuple(
        scale for scale in scales
        if smallest_pt * scale >= min_pt
    ) or (scales[0],)
    scale_sets = [(scale,) for scale in readable_scales]
    # 모든 블록이 같은 scale에서 불가능할 때만 개별 first-fit을 허용한다.
    scale_sets.append(readable_scales)
    for start in starts:
        for compact in (False, True):
            for scales in scale_sets:
                planned: list[_Replacement] = []
                reserved = list(relevant_fixed)
                cursor = start
                failed = False
                for index, candidate in enumerate(ordered):
                    gap = 0.0 if index == 0 else _flow_gap(ordered[index - 1], candidate)
                    preferred_y0 = candidate.rect.y0 if not compact else cursor + gap
                    y0 = max(start if index == 0 else cursor + gap, preferred_y0)
                    if index > 0:
                        y0 = max(y0, reading_floors[id(candidate)])
                    if y0 >= end - 0.5:
                        failed = True
                        break
                    placement = +candidate.rect
                    if bounds is not None:
                        placement.x0 = max(placement.x0, bounds.x0)
                        placement.x1 = min(placement.x1, bounds.x1)
                    delta = y0 - placement.y0
                    placement.y0 = y0
                    placement.y1 = min(end, placement.y1 + delta)
                    if placement.y1 <= placement.y0 + 0.5:
                        placement.y1 = min(
                            end,
                            placement.y0 + max(candidate.rect.height, candidate.base_pt * 1.6),
                        )
                    vertical = +placement
                    vertical.y1 = end
                    rich_prefix_applied = False
                    if candidate.bold_prefix is not None:
                        plan = _plan_rich_prefix(
                            page,
                            placement,
                            candidate.text,
                            candidate.bold_prefix,
                            candidate.base_pt,
                            candidate.fontfile,
                            max_rect=vertical,
                            align=candidate.align,
                            lineheights=candidate.lineheights,
                            avoid_rects=reserved,
                            scales=scales,
                        )
                        rich_prefix_applied = plan is not None
                        if plan is None:
                            plan = _plan_single_line(
                                page,
                                placement,
                                candidate.text,
                                candidate.base_pt,
                                candidate.fontname,
                                candidate.fontfile,
                                max_rect=vertical,
                                align=candidate.align,
                                bold=candidate.bold,
                                avoid_rects=reserved,
                                scales=_SINGLE_LINE_SCALES,
                            )
                            if plan is None:
                                plan = _plan_shrink_to_fit(
                                    page,
                                    placement,
                                    candidate.text,
                                    candidate.base_pt,
                                    candidate.fontname,
                                    candidate.fontfile,
                                    max_rect=vertical,
                                    align=candidate.align,
                                    bold=candidate.bold,
                                    lineheights=candidate.lineheights,
                                    avoid_rects=reserved,
                                    scales=scales,
                                )
                    else:
                        plan = _plan_single_line(
                            page,
                            placement,
                            candidate.text,
                            candidate.base_pt,
                            candidate.fontname,
                            candidate.fontfile,
                            max_rect=vertical,
                            align=candidate.align,
                            bold=candidate.bold,
                            avoid_rects=reserved,
                            # 한 줄 원문이 1–2% 폭 차이로 두 줄이 되는 것보다
                            # 4–12% 완만한 축소로 한 줄 리듬을 지키는 편이 낫다.
                            scales=_SINGLE_LINE_SCALES,
                        )
                        if plan is None:
                            plan = _plan_shrink_to_fit(
                                page,
                                placement,
                                candidate.text,
                                candidate.base_pt,
                                candidate.fontname,
                                candidate.fontfile,
                                max_rect=vertical,
                                align=candidate.align,
                                bold=candidate.bold,
                                lineheights=candidate.lineheights,
                                avoid_rects=reserved,
                                scales=scales,
                            )
                    if plan is None or plan.ink_rect is None:
                        failed = True
                        break
                    moved = abs(placement.y0 - candidate.rect.y0) > 0.5
                    plan = replace(plan, expanded=plan.expanded or moved)
                    planned.append(_Replacement(
                        plan,
                        candidate.text,
                        "text",
                        candidate.redact_rects[0] if len(candidate.redact_rects) == 1 else None,
                        candidate.fontname,
                        candidate.fontfile,
                        candidate.source_rect,
                        candidate.block_index,
                        candidate.bold_prefix if rich_prefix_applied else None,
                        candidate.redact_rects,
                        candidate.paint,
                    ))
                    reserved.append(plan.ink_rect)
                    cursor = plan.ink_rect.y1
                if not failed and len(planned) == len(ordered):
                    return planned
    return None
