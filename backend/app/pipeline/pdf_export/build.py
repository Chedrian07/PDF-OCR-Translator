"""내보내기 오케스트레이션 — 계획을 모아 리댁션하고 번역문을 삽입한다.

페이지마다 (1) 모든 블록의 삽입 계획 수집 → (2) 원문 텍스트 일괄 리댁션 →
(3) 번역문 삽입 순서를 지킨다. 계획이 전부 끝나기 전에는 어떤 원문도 지우지
않으므로 조판이 실패한 블록은 원문 글리프가 그대로 남는다.
"""
from __future__ import annotations

import json
import logging
import math
import re
import tempfile
import uuid
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, field, replace
from itertools import accumulate
from pathlib import Path
from statistics import median
from urllib.parse import quote

from .. import pdf_worker
from ..layout import estimate_font_size_cqw
from ..pdf import quiet_fitz
from .active_content import strip_active_content
from .constants import (
    _BLOCK_GAP_PT,
    _BODY_LINEHEIGHTS,
    _BODY_TYPES,
    _CAPTION_LINEHEIGHTS,
    _MAX_FONT_PT,
    _MAX_TABLE_CELLS,
    _MIN_BODY_FONT_PT,
    _MIN_FONT_PT,
    _MIN_TABLE_FONT_PT,
    _LASTRESORT_MIN_FONT_PT,
    _LASTRESORT_SHRINK_STEPS,
    _PRESERVE_TYPES,
    _REDACT_CHUNK,
    _REPLACEABLE_TYPES,
    _SHRINK_STEPS,
    _SPECIALIST_TYPES,
    _TITLE_LINEHEIGHTS,
    _VERTICAL_SKIP,
)
from .fitting import (
    _flow_components,
    _plan_flow_group,
    _plan_listing_lines,
    _plan_shrink_to_fit,
    _plan_single_line,
    _preserved_reference_microfixes,
    trial_pages,
)
from .fonts import (
    _SYSTEM_SANS_FONT_CANDIDATES,
    _balance_title_text,
    _document_font_resource_names,
    _metrics_font,
    _missing_glyphs,
    _portable_text_for_font,
    _resolve_font,
    _unique_font_resource_name,
)
from .geometry import (
    _holds_center,
    _ink_collides,
    _page_bounds,
    _rect_overlap_area,
    _subtract_rect,
)
from .layers import LayerStates, declare_hidden_layers, settle_layers
from .models import (
    _FlowCandidate,
    _Replacement,
    _SourceSpan,
    _TableCell,
    _TextFitPlan,
    _TextPaint,
)
from .raster_tables import plan_tilted_cell, raster_table_grid, raster_table_rules
from .report import PdfExportError, PdfExportResult
from .spans import (
    _assign_source_spans,
    _block_rect,
    _dominant_paint,
    _hide_occluded_spans,
    _leading_bold_prefix,
    _listing_segments,
    _ownership_text,
    _page_fields,
    _reflow_flattened_text,
    _source_span_matches_rect,
    _span_paint_order,
    _source_span_records,
    _source_text_rects,
)
from .subset import drawable_charset, subset_font_files
from .surfaces import Hatch, fill_runs, hatches
from .tables import (
    _drawing_horizontal_segments,
    _drawing_rules,
    _narrow_to_source,
    _ruled_cell_rects,
    _spans_in,
    _table_cell_rects,
    _table_cell_source_style,
    _table_cells,
    _table_rules,
    _TableRules,
)
from .text import (
    match_paragraph_shape,
    strip_markdown,
    _TITLE_PREFIX_RE,
    _normalize_inline_spacing,
    _plain_text,
    _protect_trailing_words,
    _restore_title_prefix,
)

# 패키지로 쪼개기 전과 같은 로거 이름을 유지한다(핸들러·필터 설정 호환).
logger = logging.getLogger(__package__)


def _load_pages(path: Path) -> list[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PdfExportError(f"레이아웃 파일을 읽을 수 없습니다: {path.name}") from e
    if not isinstance(data, list):
        raise PdfExportError(f"레이아웃 파일 형식이 올바르지 않습니다: {path.name}")
    return data


def _validate_layout_pair(orig_pages: list[dict], trans_pages: list[dict]) -> None:
    """번역 레이아웃이 원문 레이아웃의 content-only 사본인지 검증한다.

    PDF 내보내기는 두 파일의 같은 인덱스 블록을 서로 대응시킨다. 구조가 어긋난
    파일을 zip()으로 조용히 처리하면 엉뚱한 사각형의 원문을 영구 리댁션할 수
    있으므로, 페이지/블록 수와 블록의 안정 식별자(type, bbox, image)를 먼저
    전부 검증하고 단 하나라도 다르면 문서를 전혀 수정하지 않는다.
    """
    if len(orig_pages) != len(trans_pages):
        raise PdfExportError("원문과 번역 레이아웃의 페이지 수가 일치하지 않습니다")
    seen_pages: set[int] = set()
    for index, (opage, tpage) in enumerate(zip(orig_pages, trans_pages), start=1):
        if not isinstance(opage, dict) or not isinstance(tpage, dict):
            raise PdfExportError(f"레이아웃 {index}페이지 형식이 올바르지 않습니다")
        pno = opage.get("page")
        if not isinstance(pno, int) or pno in seen_pages or tpage.get("page") != pno:
            raise PdfExportError(f"원문과 번역 레이아웃의 {index}페이지 대응이 올바르지 않습니다")
        seen_pages.add(pno)
        oblocks = opage.get("blocks", [])
        tblocks = tpage.get("blocks", [])
        if not isinstance(oblocks, list) or not isinstance(tblocks, list):
            raise PdfExportError(f"레이아웃 {pno}페이지 블록 형식이 올바르지 않습니다")
        if len(oblocks) != len(tblocks):
            raise PdfExportError(f"원문과 번역 레이아웃의 {pno}페이지 블록 수가 일치하지 않습니다")
        for block_no, (ob, tb) in enumerate(zip(oblocks, tblocks), start=1):
            if not isinstance(ob, dict) or not isinstance(tb, dict):
                raise PdfExportError(f"레이아웃 {pno}페이지 {block_no}번 블록 형식이 올바르지 않습니다")
            for key in ("type", "bbox", "image"):
                if ob.get(key) != tb.get(key):
                    raise PdfExportError(
                        f"원문과 번역 레이아웃의 {pno}페이지 {block_no}번 블록이 일치하지 않습니다"
                    )


@dataclass
class _ExportFonts:
    """내보내기 한 번에 쓰는 serif/sans/표 폰트 파일과 PDF resource 이름."""

    serif_ff: str | None
    serif_name: str
    sans_ff: str | None
    sans_name: str
    table_ff: str | None
    table_name: str


def _resolve_export_fonts(fontfile: str) -> _ExportFonts:
    """본문 serif·sans와 표 보조 폰트를 한 번에 해석한다."""
    serif_ff, serif_name = _resolve_font(fontfile)
    sans_ff, sans_name = _resolve_font(
        fontfile, _SYSTEM_SANS_FONT_CANDIDATES, prefer_serif=False,
    )
    if serif_ff:
        serif_name = "uocr-serif"
    if sans_ff:
        sans_name = "uocr-sans"
    # 명시 폰트가 없을 때만 로컬의 조밀한 CJK serif를 표 보조로 허용한다.
    # PDF_EXPORT_FONT가 주어졌다면 표도 같은 파일을 사용해야 배포 환경과 결과가
    # 달라지지 않고, 호출자가 지정한 폰트 계약을 우회하지 않는다.
    compact_ff = None if fontfile else _resolve_font("")[0]
    table_ff = compact_ff or serif_ff
    table_name = "uocr-table" if compact_ff and compact_ff != serif_ff else serif_name
    return _ExportFonts(
        serif_ff, serif_name, sans_ff, sans_name, table_ff, table_name,
    )


def _subset_export_fonts(
    fonts: _ExportFonts, charset: str, out_dir: Path,
) -> _ExportFonts:
    """조판에 쓰는 글리프만 남긴 폰트로 갈아끼운다(실패하면 원본 그대로).

    임베드되는 것은 여기서 정해진 파일이다. 서브셋은 `has_glyph` 동치가 검증된
    경우에만 채택되므로 조판 결과는 바뀌지 않고 파일만 작아진다 — 실측 20.8MB →
    0.95MB. 부수 효과로 조판 시행(`_plan_rich_prefix`)이 폰트를 여는 비용도 함께
    줄어든다: 시행마다 26MB를 파싱하던 것이 180KB가 된다.
    """
    mapping = subset_font_files(
        [fonts.serif_ff, fonts.sans_ff, fonts.table_ff], charset, out_dir,
    )
    if not mapping:
        return fonts
    return replace(
        fonts,
        serif_ff=mapping.get(fonts.serif_ff, fonts.serif_ff),
        sans_ff=mapping.get(fonts.sans_ff, fonts.sans_ff),
        table_ff=mapping.get(fonts.table_ff, fonts.table_ff),
    )


def _reserve_font_resource_names(doc, fonts: _ExportFonts) -> None:
    """원본 page resource와 충돌하지 않는 삽입용 fontname을 예약한다."""
    # PyMuPDF는 fontname을 페이지 resource key로도 사용한다. 원본에 같은 key가
    # 있으면 새 fontfile 대신 기존 글꼴을 재사용할 수 있으므로 문서 전체에서
    # 충돌하지 않는 이름을 먼저 예약한다.
    used_font_names = _document_font_resource_names(doc)
    if fonts.serif_ff:
        fonts.serif_name = _unique_font_resource_name("uocr-serif", used_font_names)
    if fonts.sans_ff:
        fonts.sans_name = (
            fonts.serif_name
            if fonts.sans_ff == fonts.serif_ff
            else _unique_font_resource_name("uocr-sans", used_font_names)
        )
    if fonts.table_ff:
        fonts.table_name = (
            fonts.serif_name
            if fonts.table_ff == fonts.serif_ff
            else _unique_font_resource_name("uocr-table", used_font_names)
        )


def _enrich_source_fonts(src: Path, orig_page_list: list[dict]) -> None:
    """원본 PDF의 실측 폰트 메타를 레이아웃에 메모리 백필한다."""
    # /layout 탭을 먼저 열지 않아도 PDF 내보내기가 원본의 실측 폰트 크기와
    # 세로쓰기 정보를 사용해야 한다. 지연 백필 결과를 메모리에서만 활용하고,
    # 번역본에 없는 메타는 아래에서 원문 블록 값을 폴백으로 읽는다.
    try:
        from ..pdf_fonts import enrich_layout_fonts

        enrich_layout_fonts(src, orig_page_list)
    except Exception:  # noqa: BLE001 — 폰트 메타는 품질 향상용, 내보내기 필수 조건 아님
        logger.warning("PDF 내보내기용 원본 폰트 메타 추출 실패 — 면적 휴리스틱 사용")


@dataclass(frozen=True)
class _PageContext:
    """한 페이지의 계획 단계가 공유하는 읽기 전용 상태."""

    fitz: object
    page: object
    pno: int
    aspect: float
    oblocks: list
    tblocks: list
    block_rects: list
    source_records: list[_SourceSpan]
    source_ownership: dict[int, list[_SourceSpan]]
    unowned_source: list[_SourceSpan]
    ambiguous_blocks: set[int]
    image_regions: list
    fonts: _ExportFonts
    # 이번 계획 패스에서 원문이 **지워질 것으로 가정**하는 블록 인덱스.
    # 계획 단계의 장애물 모델과 실제 리댁션이 어긋나면 두 방향으로 모두 깨진다:
    # 지워질 원문을 장애물로 남기면 들어갈 자리가 있는 번역이 "공간 부족"으로
    # 버려지고(실측 no_fit 81건 중 74건), 반대로 남을 원문을 장애물에서 빼면
    # 그 위에 번역이 찍힌다(실측 겹침 30건). _process_page가 수렴할 때까지
    # 이 집합을 줄여 가며 두 모델을 일치시킨다.
    cleared_indices: frozenset = frozenset()
    # 벡터 도형 장애물(flow의 전폭 장식 예외 대상).
    drawing_visuals: list = field(default_factory=list)
    # 블록 뒤에 깔린 도형 — {블록 인덱스: _BlockBackground}. 그 블록에게만 장애물이 아니다.
    backgrounds: dict = field(default_factory=dict)
    # 원문이 텍스트가 아니라 래스터 픽셀인 블록(스캔 페이지·표 이미지). span이 없으니
    # 남는 동안에는 블록 영역 전체가 장애물이고, 교체되면 그 픽셀을 덮어 지운다.
    raster_blocks: frozenset = frozenset()
    # 이번 패스에서 줄 단위로 확정한 리스팅 블록의 **남는** 원문 span(바뀌지 않은
    # 줄·정렬 실패 줄). 블록은 지워진다고 가정돼도 이 줄들은 남으므로 장애물이다.
    # 패스마다 새 dict다(`_plan_until_consistent`가 replace로 넣는다).
    residual_spans: dict = field(default_factory=dict)
    # 계획 패스 사이에 공유하는 페이지 분석 캐시(표 검색 TextPage, 가로 선분).
    # 패스마다 `replace()`로 새 컨텍스트를 만들어도 같은 dict를 가리킨다 — 리댁션
    # 전의 원본 페이지에서만 유효하므로 `_process_page`가 계획 직후 비운다.
    analysis: dict = field(default_factory=dict)
    # 블록이 소유한 인라인 수식 선(분수선·근호 윗선, `_PageVisuals.inline_rules`). 원문
    # 글리프와 같이 그 블록이 남을 때만 장애물이고, 교체되면 함께 지운다.
    owned_rules: dict = field(default_factory=dict)
    # 원문을 지울 수 없어 번역을 넣지 않는 블록 — {블록 인덱스: 보존 사유}(_unerasable_blocks).
    unerasable: dict = field(default_factory=dict)
    # 양식 필드의 사각형과, 그 필드가 덮은 글자의 주인 — {블록 인덱스: {필드 인덱스}}.
    fields: list = field(default_factory=list)
    fields_over: dict = field(default_factory=dict)
    # 필드 중 체크 상자·라디오 단추의 사각형.
    check_boxes: list = field(default_factory=list)
    # 텍스트 블록 곁의 스캔 표에서 찾은 괘선 — {표의 블록 인덱스: RasterRules | None}(_table_rules_near).
    table_rules: dict = field(default_factory=dict)
    # 텍스트 블록과 그 곁의 기운 표 사이의 경계 — {블록 인덱스: {표의 블록 인덱스: TiltedEdge}}.
    table_edges: dict = field(default_factory=dict)

    def field_obstacles(self, block: int) -> list:
        """이 블록이 비켜 갈 양식 필드 — 그 글자를 처음부터 덮고 있던 필드(투명한 버튼)는 뺀다."""
        over = self.fields_over.get(block, ())
        return [rect for index, rect in enumerate(self.fields) if index not in over]

    def drawing_obstacles(self, blocks: "set[int]", *, in_place: bool = False) -> list:
        """이 블록들이 피해야 할 벡터 도형 — 자기 글자 뒤에 깔린 도형은 뺀다.

        `in_place`는 원문 줄 자리에 그대로 놓는 조판(리스팅)이다.
        """
        behind: set[int] = set()
        for background in (self.backgrounds[b] for b in blocks if b in self.backgrounds):
            behind |= background.behind
            if in_place:
                behind |= background.separate
        if not behind:
            return self.drawing_visuals
        return [
            rect for index, rect in enumerate(self.drawing_visuals) if index not in behind
        ]

    def box_of(self, block: int):
        """블록의 원문이 들어 있던 상자의 안쪽 — 상자에 담기지 않았으면 None."""
        background = self.backgrounds.get(block)
        return None if background is None else background.bounds

    def flow_zone(self, block: int) -> tuple:
        """함께 흘릴 수 있는 블록끼리 같은 값 — 담긴 상자, 밑에 깔린 빗금, 글자를 덮은 양식 필드."""
        background = self.backgrounds.get(block)
        box, hatch = (None, frozenset()) if background is None else (
            background.bounds, background.hatch,
        )
        return (
            None if box is None else tuple(box), hatch, frozenset(self.fields_over.get(block, ())),
        )

    def paint_of(self, block: int, spans) -> _TextPaint | None:
        """원문 span들의 글자색. 원문이 래스터 픽셀이면 밝은 덮개 위라 정하지 않는다(검정)."""
        return None if block in self.raster_blocks else _dominant_paint(spans)

    def obstacle_spans(self, exclude: "set[int] | frozenset[int]" = frozenset()):
        """이번 패스에서 **남을** 원문 span들 — 계획의 장애물 집합."""
        for owner, spans in self.source_ownership.items():
            if owner in self.cleared_indices or owner in exclude:
                continue
            for span in spans:
                yield span.rect
        for owner, rules in self.owned_rules.items():
            if owner not in self.cleared_indices and owner not in exclude:
                yield from rules
        for owner, rects in self.residual_spans.items():
            if owner in self.cleared_indices and owner not in exclude:
                yield from rects
        yield from self.raster_obstacles(self.cleared_indices | frozenset(exclude))

    def raster_obstacles(self, skip: "set[int] | frozenset[int]" = frozenset()):
        """남는 래스터·윤곽선 원문 블록의 영역 — 장애물로 셀 span이 없다.

        이게 없으면 스캔 페이지의 보존 블록(수식·표·머리말 픽셀)은 장애물이 아니어서
        번역이 그 위로 자라 겹쳐 찍힌다.
        """
        for owner in (*self.raster_blocks, *self.unerasable):
            if owner in skip:
                continue
            rect = self.block_rects[owner]
            if rect is not None:
                yield rect


# 페이지 면적의 이 비율을 넘는 벡터 도형은 "큰 도형"으로 본다. 10%면 A4에서
# 대략 8x8cm — 그보다 큰 상자의 내부를 통째로 막으면 본문 한 단이 사라진다.
_LARGE_DRAWING_FRACTION = 0.10
# 이보다 밝은 단색 채움은 배경으로 간주한다(흰 상자·연회색 코드 배경).
_INVISIBLE_FILL_LEVEL = 0.90


def _drawing_interior_is_open(drawing: dict) -> bool:
    """이 도형의 **안쪽**에 글자를 놓아도 가려지지 않는가.

    채움이 없으면(테두리만) 안쪽은 비어 있고, 채움이 배경색이면 글자를 덮지
    않는다. 둘 다 아니면(그래프의 색 채움 등) 통째로 장애물이다.
    """
    fill = drawing.get("fill")
    if fill is None:
        return True
    try:
        return min(float(c) for c in fill) >= _INVISIBLE_FILL_LEVEL
    except (TypeError, ValueError):
        return False


def _rect_edge_bands(fitz, rect, stroke_width: float) -> list:
    """사각형의 네 변만 얇은 띠로 — 테두리는 피하되 내부는 쓸 수 있게."""
    band = max(1.0, float(stroke_width or 1.0)) + 0.5
    return [
        fitz.Rect(rect.x0, rect.y0, rect.x1, min(rect.y1, rect.y0 + band)),
        fitz.Rect(rect.x0, max(rect.y0, rect.y1 - band), rect.x1, rect.y1),
        fitz.Rect(rect.x0, rect.y0, min(rect.x1, rect.x0 + band), rect.y1),
        fitz.Rect(max(rect.x0, rect.x1 - band), rect.y0, rect.x1, rect.y1),
    ]


@dataclass(frozen=True)
class _PageVisuals:
    """리댁션 전에 1회만 수집한 페이지 시각 요소."""

    raster_rects: list
    image_regions: list
    # 벡터 도형 장애물 — flow가 '피할 수 없는 전폭 장식'으로 뺄 수 있는 것은 이것뿐이다
    # (원문 span·그림은 절대 빼지 않는다).
    drawing_rects: list
    # 표 rule 보정이 쓰는 가로 선분 — 같은 get_drawings() 결과에서 뽑는다.
    # None이면 수집 실패(표 쪽이 직접 다시 읽는다).
    horizontal_segments: list | None
    # 페이지 대부분을 덮는 래스터 — 스캔 배경. image_regions에서는 빠지지만 그 위
    # 블록의 원문은 이 픽셀이다.
    scan_rasters: list = field(default_factory=list)
    # get_image_info() 원본(상자·소프트 마스크 여부) — 이미지에 가려진 span 판정이 쓴다.
    image_infos: list = field(default_factory=list)
    # 텍스트 블록 안의 인라인 수식 선 — {블록 인덱스: [선 사각형]}(`_inline_rule_owner`).
    # 장애물(drawing_rects)에서 빠지고, 그 블록이 교체되면 리댁션으로 함께 지운다.
    inline_rules: dict = field(default_factory=dict)
    # 글자를 담을 수 있는 상자 모양 도형 — 블록마다 배경인지 정한다(_block_backgrounds).
    panels: list = field(default_factory=list)
    # 표가 있는 쪽의 가로·세로 선분(_drawing_rules) — 표마다 셀을 나누는 괘선을 고른다.
    rule_segments: list = field(default_factory=list)
    # 여러 조각으로 칠한 바탕(surfaces) — 띠를 이어 그린 그러데이션과 빗금.
    fill_runs: list = field(default_factory=list)
    hatches: list = field(default_factory=list)
    # get_drawings() 목록의 자리마다 그 도형이 만든 장애물 — drawing_rects 인덱스들.
    drawing_obstacles: dict = field(default_factory=dict)


def _page_image_infos(page) -> list:
    """페이지의 래스터 인스턴스(get_image_info). 리댁션 '이전'에 1회만 읽는다 —
    apply_redactions 이후의 get_image_info()는 스테일 캐시를 반환할 수 있다(실측)."""
    try:
        return list(page.get_image_info())
    except Exception:  # noqa: BLE001 — 이미지 목록 실패가 텍스트 교체를 막지 않는다
        return []


# 여러 장으로 나뉜 스캔(가로 띠·타일)을 한 장으로 본다 — 이 거리 안에서 맞닿거나 겹치는
# 래스터는 한 덩어리다.
_SCAN_TILE_GAP_PT = 2.0
# 덩어리가 자기 bbox를 이만큼 채워야 한 장의 스캔이다(띠 사이 틈·떨어져 놓인 그림 제외).
_SCAN_FILL_RATIO = 0.9
# 여백을 두고 놓인 스캔(이미지→PDF 변환기의 인쇄 여백 — 30pt 여백이면 A4의 84%)은 85%
# 규칙에 걸리지 않는다. 페이지의 이만큼 이상을 채운 덩어리가 레이아웃 그림 블록이 아니고
# 그 안에 보이는 텍스트가 하나도 없으면 스캔 배경이다.
_SCAN_MARGIN_FRACTION = 0.5


def _touching_groups(rects, gap: float) -> list[list[int]]:
    """`gap`pt 안에서 맞닿거나 겹치는 사각형끼리 묶은 인덱스 목록들(작은 인덱스 순).

    한 쪽이 수백 장의 띠인 스캔도, 글자마다 이미지를 쓰는 생성기의 수만 장도 온다 — 쌍을
    모두 비교하지 않는다. y로 정렬해 두고, 묶음에 든 사각형마다 세로로 닿을 수 있는 구간의
    아직 묶이지 않은 것만 본다. 큰 사각형부터 시작하므로 전면 배경 위의 조각들은 배경 하나가
    한 번에 거둔다.
    """
    import numpy as np

    boxes = np.array([(r.x0, r.y0, r.x1, r.y1) for r in rects], dtype=float).reshape(-1, 4)
    boxes = boxes[order := np.argsort(boxes[:, 1], kind="stable")]
    x0, y0, x1, y1 = boxes.T
    solid = (x1 > x0) & (y1 > y0)
    free = np.ones(len(boxes), dtype=bool)
    remaining = len(boxes)
    heights = y1 - y0
    seeds = np.argsort(-heights, kind="stable").tolist()
    tallest = 0   # 아직 묶이지 않은 것 중 가장 높은 사각형(seeds의 자리)
    groups = []
    for seed in seeds:
        if not free[seed]:
            continue
        free[seed] = False
        remaining -= 1
        members, queue = [seed], [seed] if solid[seed] else []
        while queue and remaining:
            at = queue.pop()
            while not free[seeds[tallest]]:
                tallest += 1
            # y0가 남은 것의 최대 높이보다 더 위에 있으면 여기까지 닿지 못한다.
            reach = heights[seeds[tallest]] + gap
            low = int(np.searchsorted(y0, y0[at] - reach, side="left"))
            high = int(np.searchsorted(y0, y1[at] + gap, side="left"))
            near = low + np.flatnonzero(
                free[low:high] & solid[low:high] & (y1[low:high] > y0[at] - gap)
                & (x0[low:high] < x1[at] + gap) & (x1[low:high] > x0[at] - gap)
            )
            free[near] = False
            remaining -= len(near)
            members.extend(near.tolist())
            queue.extend(near.tolist())
        groups.append(sorted(order[members].tolist()))
    return sorted(groups)


def _scan_backgrounds(fitz, page, raster_rects, block_rects, oblocks, source_records) -> list:
    """스캔 배경으로 볼 래스터 덩어리 — `(덩어리 bbox, 구성 래스터 인덱스들)` 목록.

    예전에는 래스터 **한 장**이 페이지의 85% 이상일 때만 스캔으로 봤다. 페이지 이미지를
    가로 띠 여러 장으로 나눠 넣은 스캔과 여백을 두고 놓인 스캔은 그 규칙을 피해 그림으로
    분류됐고, 모든 블록이 '그림 위 텍스트'로 보존돼 번역이 하나도 들어가지 않았다(감사 pdf-9).
    맞닿은 래스터를 한 덩어리로 묶어 (a) 덩어리가 페이지의 85% 이상을 채우거나 (b) 50%
    이상을 채우면서 레이아웃 그림이 아니고 안에 보이는 글자가 없으면 스캔 배경이다.
    """
    if not raster_rects:
        return []
    page_area = page.rect.width * page.rect.height or 1.0
    figures = [
        rect for rect, block in zip(block_rects, oblocks)
        if rect is not None
        and isinstance(block, dict)
        and (str(block.get("type") or "") == "image" or block.get("image"))
    ]
    out = []
    for members in _touching_groups(raster_rects, _SCAN_TILE_GAP_PT):
        bounds = +raster_rects[members[0]]
        for index in members[1:]:
            bounds.include_rect(raster_rects[index])
        area = bounds.width * bounds.height
        if area <= 0:
            continue
        filled = sum(raster_rects[i].width * raster_rects[i].height for i in members)
        if min(1.0, filled / area) < _SCAN_FILL_RATIO:
            continue
        if area >= page_area * _SCAN_RASTER_FRACTION:
            out.append((bounds, members))
            continue
        if area < page_area * _SCAN_MARGIN_FRACTION:
            continue
        if sum(_rect_overlap_area(bounds, figure) for figure in figures) >= area * 0.5:
            continue                          # 레이아웃이 그림으로 본 큰 이미지
        if any(
            span.visible and bounds.contains((span.rect.tl + span.rect.br) / 2)
            for span in source_records
        ):
            continue                          # 이미지 위·옆에 보이는 글자가 있는 born-digital 쪽
        out.append((bounds, members))
    return out


def _page_visual_obstacles(
    fitz, page, block_rects, oblocks, *, image_infos: list | None = None,
    source_records: list | None = None,
) -> _PageVisuals:
    """래스터 인스턴스·그림 영역·확장 장애물·가로 선분. 리댁션 전에 1회만 수집한다."""
    if image_infos is None:
        image_infos = _page_image_infos(page)
    raster_rects = [fitz.Rect(info["bbox"]) for info in image_infos]
    # 벡터 표·그래프·구분선도 번역문 확장 영역의 장애물이다. path의 rect가
    # 수평/수직 0폭 선이면 먼저 1pt 패딩해 유효한 사각형으로 만든다.
    #
    # 다만 **큰 도형의 bbox를 통째로** 장애물로 쓰면 안 된다. 흰 배경 채움이나
    # 코드 상자 테두리는 안쪽에 글자를 얼마든지 놓을 수 있는데도 페이지 절반을
    # 막아 버려, 들어갈 자리가 있는 번역이 "공간 부족"으로 버려진다. 큰 도형 중
    # 안쪽이 비었거나(테두리만) 배경색으로 칠해진 것은 **테두리 띠만** 남긴다.
    page_area_all = page.rect.width * page.rect.height or 1.0
    drawing_rects = []
    panels: list[_Panel] = []
    horizontal_segments: list | None = []
    # 인라인 수식 선 후보 — 소유 블록은 그림 영역을 안 뒤에 정한다(_inline_rule_owner).
    rule_candidates: list = []
    # 선 모양(가로·두께·길이)은 화면에서 본다 — 회전 쪽만 좌표를 옮긴다(_is_inline_rule_shape)
    display = page.rotation_matrix if page.rotation else None
    drawings: list = []
    has_table = any(isinstance(b, dict) and str(b.get("type") or "") == "table" for b in oblocks)
    rule_segments: list = []
    runs: list = []
    hatched: list = []
    drawing_obstacles: dict[int, tuple[int, ...]] = {}
    try:
        drawings = page.get_drawings()
        runs, hatched = _visible_fill_runs(page, drawings), hatches(drawings)
        # 얇은 띠와 촘촘한 가로줄은 수식 선이 아니다 — 문단이 소유하면 번역할 때 지워진다.
        patterned = {
            number for run in runs for low, high in run.shades
            for number in (piece.drawing for piece in run.pieces[low:high + 1])
        }.union(*(hatch.drawings for hatch in hatched))
        cut_away = frozenset().union(*(run.hidden for run in runs))
        for number, drawing in enumerate(drawings):
            # 표 rule 보정용 가로 선분도 같은 순회에서 뽑는다 — 표 블록 × 계획 패스마다
            # 페이지 벡터 목록 전체를 다시 파싱하지 않게.
            horizontal_segments.extend(_drawing_horizontal_segments(drawing))
            if has_table:
                rule_segments.extend(_drawing_rules(drawing))
            bbox = drawing.get("rect")
            if bbox is None or number in cut_away:
                continue
            drawing_rect = fitz.Rect(bbox)
            if number not in patterned and _is_inline_rule_shape(drawing, display):
                pad = 0.5 + float(drawing.get("width") or 0.0) / 2
                rule_rect = drawing_rect + (-pad, -pad, pad, pad)
                rule_rect &= page.mediabox
                if not rule_rect.is_empty:
                    rule_candidates.append((fitz.Rect(bbox), rule_rect))
                continue
            drawing_rect += (-0.5, -0.5, 0.5, 0.5)
            drawing_rect &= page.mediabox
            if drawing_rect.is_empty:
                continue
            area_fraction = (drawing_rect.width * drawing_rect.height) / page_area_all
            first = len(drawing_rects)
            interior_open = (
                area_fraction >= _LARGE_DRAWING_FRACTION and _drawing_interior_is_open(drawing)
            )
            if interior_open:
                drawing_rects.extend(
                    _rect_edge_bands(fitz, drawing_rect, drawing.get("width") or 1.0)
                )
            else:
                drawing_rects.append(drawing_rect)
            drawing_obstacles[number] = tuple(range(first, len(drawing_rects)))
            if not (interior_open and area_fraction >= _PAGE_FILL_FRACTION):
                panels.extend(_drawing_panels(fitz, drawing, drawing_obstacles[number]))
    except Exception:  # noqa: BLE001 — 벡터 목록 실패가 텍스트 교체를 막지 않는다
        drawing_rects = []
        panels = []
        horizontal_segments = None
        rule_candidates = []
        rule_segments = []
        runs = hatched = []
    # 그림 위 텍스트 방어용 영역: layout image 블록 ∪ 래스터 인스턴스.
    # 스캔 배경(페이지의 85% 이상을 덮는 래스터 — 띠로 나뉜 스캔이면 그 덩어리, 여백 있는
    # 스캔도 포함: _scan_backgrounds)은 제외한다 — 스캔 문서에서 모든 블록 교체가 생략되는
    # 사고 방지. 대신 그 덩어리는 scan_rasters로 따로 넘겨, 그 위 블록을 교체할 때 원문
    # 픽셀을 덮게 한다.
    page_area = page.rect.width * page.rect.height or 1.0
    backgrounds = _scan_backgrounds(
        fitz, page, raster_rects, block_rects, oblocks, source_records or [],
    )
    scan_members = {index for _bounds, members in backgrounds for index in members}
    image_regions = [
        r
        for r, b in zip(block_rects, oblocks)
        if (
            r is not None
            and isinstance(b, dict)
            and (str(b.get("type") or "") == "image" or b.get("image"))
            and r.width * r.height < page_area * 0.85
        )
    ]
    image_regions += [
        r for index, r in enumerate(raster_rects)
        if index not in scan_members and 0 < r.width * r.height < page_area * 0.85
    ]
    inline_rules: dict[int, list] = {}
    box_edges = _box_edge_candidates(drawings, rule_candidates, display)
    for index, (raw_rect, rule_rect) in enumerate(rule_candidates):
        owner = None
        if index not in box_edges:
            owner = _inline_rule_owner(raw_rect, block_rects, oblocks, image_regions)
        if owner is None:
            drawing_rects.append(rule_rect)  # 주인 없는 선은 예전처럼 고정 장애물
        else:
            inline_rules.setdefault(owner, []).append(rule_rect)
    scan_rasters = [bounds for bounds, _members in backgrounds]
    return _PageVisuals(
        raster_rects, image_regions, drawing_rects, horizontal_segments,
        scan_rasters, image_infos, inline_rules, panels, rule_segments,
        runs, hatched, drawing_obstacles,
    )


# ── 글자 뒤에 깔린 도형 ───────────────────────────────────────────────────────
# 페이지 배경·콜아웃·코드 상자·강조 바탕은 글자보다 먼저 그려져 그 글자를 받치는 도형이다.
# 이것을 장애물로 두면 블록이 제 상자 밖으로 밀려나거나(빈 상자 아래에 번역문) 갈 곳이 없어
# 원문으로 남는다. 글자보다 나중에 그린 도형(형광펜·가림막)과 순서를 모르는 도형은 장애물이다.

# 이보다 작은 도형은 글자를 담지 못한다 — 점·눈금이 수만 개인 차트에서 후보를 줄인다.
_PANEL_MIN_SIDE_PT = 4.0
# 안쪽이 빈 도형이 페이지를 이만큼 덮으면 누구에게도 상자가 아니다(흰 페이지 바탕).
_PAGE_FILL_FRACTION = 0.98
# span 상자의 네 변에서 짧은 변의 이 비율만큼은 글꼴 여백이라 도형 밖이어도 된다.
_PANEL_SPAN_SLACK = 0.2
# 블록 글자의 이 비율이 담기면 그 블록의 상자다(상자 밖 글머리표 하나는 넘어간다).
_PANEL_OWNER_FRACTION = 0.9
# 이 거리 안에서 맞닿은 바탕은 이어진 하나로 본다.
_PANEL_JOIN_GAP_PT = 1.0
# 상자 테두리와 번역문 사이에 남길 간격.
_PANEL_INSET_PT = 0.5


@dataclass(frozen=True)
class _Panel:
    """글자를 담을 수 있는 상자 모양 도형 하나."""

    rect: object
    inner: object                 # 테두리 안쪽
    fill: tuple | None
    visible: bool                 # 테두리나 종이와 구별되는 바탕이 있다(흰 바탕만이면 False)
    seqno: int
    obstacles: tuple[int, ...]    # 이 도형이 만든 장애물 — _PageVisuals.drawing_rects 인덱스
    opacity: float = 1.0          # 채움의 불투명도
    # 사각형이 아닌 도형(삼각형·타원)의 path — rect 안에 도형 밖 종이도 있다. 사각형이면 비어 있다.
    outline: tuple = ()

    def shows(self, color) -> bool:
        return self.fill is None or _shows_on(self, color)


def _shows_on(shape, color) -> bool:
    """도형의 채움 위에서 글자색이 읽히는가. 반투명하면 흰·검은 바탕 중 하나에서라도."""
    return any(
        _contrast(color, [
            value * shape.opacity + under * (1 - shape.opacity) for value in shape.fill
        ]) >= _MIN_CONTRAST
        for under in (1.0, 0.0)
    )


@dataclass(frozen=True)
class _BlockBackground:
    """블록 뒤에 깔린 도형들."""

    behind: frozenset             # 이 블록에게는 장애물이 아닌 drawing_rects 인덱스
    bounds: object | None = None  # 원문을 통째로 담은 상자의 안쪽 — 번역문은 이 밖으로 나가지 않는다
    # 제자리 조판(줄마다 제 색·제 자리)에만 배경인 도형. 낱말을 따로 담고 나란히 떨어져 놓인
    # 상자들은 문단으로 흘리면 번역문이 상자 사이를 가로지르거나 빈 상자를 남기고 옮겨 간다.
    # 블록이 걸쳐 있는 상자는 안팎의 바탕이 다르면 흘린 문단의 한 가지 색이 한쪽에서 사라진다.
    separate: frozenset = frozenset()
    # `behind` 가운데 빗금의 선 — 빗금 밖의 블록은 그 위로 흘러들지 않아야 한다.
    hatch: frozenset = frozenset()


def _drawing_panels(fitz, drawing: dict, obstacles: tuple[int, ...]) -> list[_Panel]:
    """도형에서 글자를 담을 수 있는 상자들 — 사각형 여러 개를 한 path로 그렸으면 각각."""
    seqno, bbox = drawing.get("seqno"), fitz.Rect(drawing["rect"])
    items = drawing.get("items") or ()
    if seqno is None or not items or min(bbox.width, bbox.height) < _PANEL_MIN_SIDE_PT:
        return []
    fill = drawing.get("fill")
    if all(item[0] in ("re", "qu") for item in items):
        shapes = [
            (fitz.Rect(item[1] if item[0] == "re" else item[1].rect), (item,)) for item in items
        ]
    else:
        shapes = [(bbox, tuple(items))]
    stroke = float(drawing.get("width") or 0.0) if "s" in str(drawing.get("type") or "") else 0.0
    visible = stroke > 0 or (fill is not None and min(fill) < _INVISIBLE_FILL_LEVEL)
    opacity = drawing.get("fill_opacity")
    opacity = 1.0 if opacity is None else float(opacity)
    panels = []
    for rect, path in shapes:
        side = min(rect.width, rect.height)
        if side < _PANEL_MIN_SIDE_PT:
            continue
        kind = path[0][0]
        boxy = kind == "re" and len(path) == 1 or _follows_box_outline(path, rect)
        if not boxy and fill is None and kind != "qu":
            continue              # 곡선·대각선·격자 선 — bbox 안이 비었다는 보장이 없다
        inset = min(stroke / 2 + _PANEL_INSET_PT, side / 4)
        inner = rect + (inset, inset, -inset, -inset)
        panels.append(_Panel(
            rect, inner, fill, visible, seqno, obstacles, opacity, () if boxy else path,
        ))
    return panels


# path의 점이 상자의 변 위에 있다고 볼 거리(pt).
_OUTLINE_TOLERANCE_PT = 1.0
# 클립의 점은 더 가까워야 한다 — 가는 테두리만 남긴 클립은 안쪽 변도 상자의 변에서 1pt 안에 있다.
_CLIP_OUTLINE_TOLERANCE_PT = 0.1


def _follows_box_outline(items, bbox, tol: float = _OUTLINE_TOLERANCE_PT) -> bool:
    """선·곡선 path가 자기 bbox의 변만 따라가 안쪽이 비었는가(직사각형·둥근 모서리·알약 모양).

    마주 보는 두 변은 곧아야 한다. 곧은 선은 변 위에만, 곡선은 곧은 변이 끝난 곳과 모서리
    사이에만 있어야 한다.
    """
    middle_x, middle_y = (bbox.x0 + bbox.x1) / 2, (bbox.y0 + bbox.y1) / 2

    def sides(point) -> set[str]:
        distances = {
            "left": point.x - bbox.x0, "right": bbox.x1 - point.x,
            "top": point.y - bbox.y0, "bottom": bbox.y1 - point.y,
        }
        return {name for name, distance in distances.items() if abs(distance) <= tol}

    straight: dict[str, list[float]] = {}
    curves = []
    for item in items:
        if item[0] == "c":
            curves.append(item[1:5])
            continue
        points = _outline_points(item)       # 사다리꼴·마름모도 qu다
        for start, end in zip(points, points[1:]):
            shared = sides(start) & sides(end)
            if not shared:
                return False
            for side in shared:
                straight.setdefault(side, []).extend(
                    point.x if side in ("top", "bottom") else point.y for point in (start, end)
                )
    if not ({"top", "bottom"} <= straight.keys() or {"left", "right"} <= straight.keys()):
        return False

    def in_corner(curve, left: bool, top: bool) -> bool:
        # 모서리의 반지름 — 두 변의 곧은 부분이 시작하는 곳까지, 길어도 변의 절반.
        xs = straight.get("top" if top else "bottom", ())
        ys = straight.get("left" if left else "right", ())
        x = min((*xs, middle_x)) if left else max((*xs, middle_x))
        y = min((*ys, middle_y)) if top else max((*ys, middle_y))
        return all(
            (point.x <= x + tol if left else point.x >= x - tol)
            and (point.y <= y + tol if top else point.y >= y - tol)
            for point in curve
        )

    corners = [(left, top) for left in (True, False) for top in (True, False)]
    return all(any(in_corner(curve, *corner) for corner in corners) for curve in curves)


# path가 이보다 복잡하면(지도·그림을 한 path로 그린 것) 빈자리를 찾지 않고 원문 자리만 쓴다.
_OUTLINE_MAX_ITEMS = 2000


def _room_along_outline(panel: _Panel, spans, sideways: bool):
    """원문 자리에서 줄이 쌓이는 방향으로, 도형의 윤곽을 넘지 않고 넓힌 사각형.

    줄 폭은 원문 그대로다. `sideways`면(90·270° 회전 쪽) 비회전 좌표의 가로로 줄이 쌓인다.
    """
    room = +spans[0].rect
    for span in spans[1:]:
        room.include_rect(span.rect)
    if len(panel.outline) > _OUTLINE_MAX_ITEMS:
        return room
    across, along = (1, 0) if sideways else (0, 1)
    low, high = room[across], room[across + 2]
    start, end = panel.inner[along], panel.inner[along + 2]
    middle = (room[along] + room[along + 2]) / 2
    for points in _closed_outline(panel.outline):
        for first, second in zip(points, points[1:]):
            first, second = sorted((first, second), key=lambda point: point[across])
            if second[across] < low or first[across] > high:
                continue
            run = second[across] - first[across]
            rise = second[along] - first[along]
            crossings = [first[along], second[along]] if run <= 0 else [
                first[along] + rise * (min(high, max(low, edge)) - first[across]) / run
                for edge in (max(low, first[across]), min(high, second[across]))
            ]
            for crossing in crossings:
                if crossing < middle:
                    start = max(start, crossing + _PANEL_INSET_PT)
                else:
                    end = min(end, crossing - _PANEL_INSET_PT)
    room[along] = min(room[along], start)
    room[along + 2] = max(room[along + 2], end)
    return room


def _closed_outline(items):
    """path 항목마다 잇는 점들. 채움은 닫지 않은 조각도 닫아 칠하므로 빠진 마지막 변을 더한다."""
    start = last = None
    for item in items:
        points = _outline_points(item)
        if last is None or abs(points[0] - last) > 0.01:
            if last is not None:
                yield [last, start]
            start = points[0]
        yield points
        last = points[-1]
    if last is not None:
        yield [last, start]


def _outline_points(item) -> list:
    """path 항목을 잇는 점들 — 곡선은 짧은 직선으로 나눈다."""
    if item[0] == "l":
        return [item[1], item[2]]
    if item[0] == "c":
        a, b, c, d = item[1:5]
        return [
            a * (1 - t) ** 3 + b * (3 * t * (1 - t) ** 2) + c * (3 * t * t * (1 - t)) + d * t ** 3
            for t in (step / 8 for step in range(9))
        ]
    shape = item[1].quad if item[0] == "re" else item[1]
    return [shape.ul, shape.ur, shape.lr, shape.ll, shape.ul]


def _visible_fill_runs(page, drawings: list) -> list:
    """이어 칠한 띠들(surfaces)에서 클립 안에 남아 보이는 부분.

    클립으로 잘라 낸 띠는 좌표만 카드 밖까지 이어질 뿐 종이에는 없다 — 바탕도 장애물도 아니다. 클립을
    읽지 못하면 어디까지 보이는지 모르므로 묶지 않는다 — 띠는 예전처럼 장애물이다.
    """
    if not fill_runs(drawings):
        return []
    try:
        clips, doubtful = _clips_in_force(page)
    except Exception:  # noqa: BLE001
        logger.warning("PDF 내보내기: 도형의 클립을 읽지 못해 띠로 칠한 바탕을 가리지 않음")
        return []
    bounds = _page_bounds(page)

    def may_be_cut(run, piece) -> bool:
        # 바탕이 통째로 놓친 클립 밖이면 그 클립은 끝난 것이다. 띠 하나로는 알 수 없다 — 카드보다 긴
        # 그러데이션을 띠마다 따로 자르면 카드 밖의 띠도 카드의 클립에 가려져 있다.
        seen = piece.rect & bounds
        return not seen.is_empty and any(
            outer is None or _rect_overlap_area(run.rect, outer) > 0
            and not (outer + (-1, -1, 1, 1)).contains(seen)
            for outer in doubtful.get(piece.seqno, ())
        )

    while True:
        runs = fill_runs(drawings, clips)
        unknown = {piece.seqno for run in runs for piece in run.pieces if may_be_cut(run, piece)}
        if not unknown:
            return runs
        # 뺀 조각의 앞뒤가 새로 이어질 수 있어 다시 묶는다.
        clips.update(dict.fromkeys(unknown))


# 놓쳤을 수 있는 클립이 이보다 많으면 하나하나 견주지 않고 모른다고 한다 — 아이콘마다 클립과 그룹을 쓰는
# 쪽에는 수천 개다.
_MAX_LOST_CLIPS = 50


def _clips_in_force(page) -> tuple[dict, dict]:
    """({도형의 순번: 걸린 클립 사각형}, {순번: 더 걸려 있을 수 있는 클립들}).

    클립의 모양을 모르면 None이고, 클립이 없는 도형은 앞의 것에 없다.

    소프트 마스크는 목록에 없고, 걷힐 때 깊이(level)만 하나 더 낮춘다 — 그 뒤로는 아직 걸린 바깥
    클립이 끝난 것처럼 보인다. 마스크의 내용은 독립(isolated) 그룹으로 나오므로 그 그룹을 지나 깊이가
    낮아지면 클립 하나를 놓쳤을 수 있다고 본다.
    """
    fitz = quiet_fitz()
    unclipped = fitz.INFINITE_RECT()
    out, doubtful = {}, {}
    # 깊이마다 거기까지 걸린 클립. 글자·이미지로 자른 클립은 목록에 없이 깊이만 늘린다(None).
    stack: list = []
    # 놓친 것까지 아직 걸려 있을 수 있는 클립들 — `stack`보다 `lost`만큼 깊다.
    held: list = []
    lost = 0
    masks: list[int] = []         # 마스크일 수 있는 그룹들이 놓인 `held`의 깊이
    for entry in page.get_cdrawings(extended=True):
        level = entry.get("level", 0)
        while masks and level + lost < masks[-1]:
            masks.pop()
            lost += 1
        for clips, depth in ((stack, level), (held, level + lost)):
            del clips[depth:]
            clips.extend([None] * (depth - len(clips)))
        clip = stack[-1] if stack else unclipped
        kind = entry.get("type")
        if kind in ("clip", "group"):
            if kind == "clip":
                boxy = clip is not None and _is_box_clip(fitz, entry["items"])
                clip = fitz.Rect(entry["scissor"]) if boxy else None
            elif entry.get("isolated"):
                masks.append(level + lost)
            stack.append(clip)
            held.append(clip)
            continue
        if lost:
            doubtful[entry["seqno"]] = (None,) if lost > _MAX_LOST_CLIPS else tuple(held)
        if clip is not unclipped:
            out[entry["seqno"]] = clip
    return out, doubtful


def _is_box_clip(fitz, items) -> bool:
    """클립 path가 상자(모서리가 둥글어도 된다) 하나인가. 같은 상자를 되풀이해 그린 것도 하나다.

    안쪽을 비운 얇은 테두리는 상자가 아니다 — 그 안의 글자 밑에는 아무것도 보이지 않는다.
    """
    if len(items) == 1 and items[0][0] == "re":
        return True
    path, corners = [], []
    for kind, *points in items:
        if kind in ("re", "qu"):      # qu — 처음 점으로 돌아온 뒤에 닫은 상자
            points = fitz.Rect(points[0]).quad if kind == "re" else fitz.Quad(points[0])
            path.append(("qu", points))
        else:
            points = [fitz.Point(point) for point in points]
            path.append((kind, *points))
        corners.extend(points)
    xs, ys = zip(*corners)
    bounds = fitz.Rect(min(xs), min(ys), max(xs), max(ys))
    return _follows_box_outline(path, bounds, _CLIP_OUTLINE_TOLERANCE_PT)


def _span_in_panel(span: _SourceSpan, panel) -> bool:
    slack = _PANEL_SPAN_SLACK * min(span.rect.width, span.rect.height)
    return (
        panel.rect.x0 <= span.rect.x0 + slack and span.rect.x1 - slack <= panel.rect.x1
        and panel.rect.y0 <= span.rect.y0 + slack and span.rect.y1 - slack <= panel.rect.y1
    )


def _pieced_ground(page, visuals: _PageVisuals, held, order, shows, cards: list[int]):
    """여러 조각으로 이룬 바탕들 — (그 조각들의 장애물 번호, 번역문이 머물 자리들, 빗금의 번호).

    `held`는 `(바탕, 그 안의 span들)`이고, `cards`는 이 블록을 담은 불투명한 상자들의 순번이다. 그
    상자에 가려진 조각은 글자색과 견주지 않는다.
    """
    bounds = _page_bounds(page)
    opened: set[int] = set()
    hatched: set[int] = set()
    rooms = []
    for surface, spans in held:
        painted = min(order(span) for span in spans)
        slack = [_PANEL_SPAN_SLACK * min(span.rect.width, span.rect.height) for span in spans]
        inked = [span.rect + (gap, gap, -gap, -gap) for span, gap in zip(spans, slack)]
        if isinstance(surface, Hatch):
            if surface.seqno > painted or not surface.runs_under(inked):
                continue
            drawings, found = surface.drawings, hatched
        else:
            own = {piece.seqno for piece in surface.pieces}
            card = max((seqno for seqno in cards if seqno not in own), default=-1)
            ground = surface.ground(
                inked, painted, lambda piece, card=card: piece.seqno < card or shows(piece), bounds,
            )
            if ground is None:
                continue
            (room, drawings), found = ground, opened
            inset = min(_PANEL_INSET_PT, room.width / 4, room.height / 4)
            rooms.append(room + (inset, inset, -inset, -inset))
        found.update(
            number for drawing in drawings for number in visuals.drawing_obstacles.get(drawing, ())
        )
    return opened, rooms, hatched


def _block_backgrounds(
    page, ownership: dict, raster_blocks, visuals: _PageVisuals, backdrop: "_Backdrop",
) -> dict:
    """블록마다 자기 원문보다 먼저 그려져 그 글자를 담은 도형 — {블록 인덱스: _BlockBackground}.

    블록의 글자를 (거의) 다 담은 도형은 그 블록의 상자다. 일부만 담은 도형(인라인 코드 바탕,
    줄마다 칠한 문단 음영)도 비켜 갈 것이 아니지만, 번역문의 글자색이 그 위에서도 그 밖에서도
    읽혀야 한다. 밖의 바탕은 흰 종이일 수도 어두운 쪽이나 사진일 수도 있어 픽셀로 본다.
    """
    surfaces = [*visuals.fill_runs, *visuals.hatches]
    if not visuals.panels and not surfaces:
        return {}
    sideways = page.rotation in (90, 270)
    entries = sorted(
        (
            ((span.rect.y0 + span.rect.y1) / 2, index, span)
            for index, spans in ownership.items()
            # 투명 OCR 레이어만 있는 블록은 그 레이어의 순서를 본다.
            for span in ([s for s in spans if s.visible] or spans)
            if not span.edge
        ),
        key=lambda entry: entry[0],
    )
    centers = [entry[0] for entry in entries]
    display = page.rotation_matrix if page.rotation else None
    order = None
    # {블록 인덱스: {번호: 담은 span들}} — 상자(panels) 다음 번호가 조각난 바탕(surfaces)이다.
    held: dict[int, dict[int, list[_SourceSpan]]] = {}
    for number, panel in enumerate([*visuals.panels, *surfaces]):
        first = bisect_left(centers, panel.rect.y0)
        for _center, index, span in entries[first:bisect_right(centers, panel.rect.y1)]:
            if not _span_in_panel(span, panel):
                continue
            if order is None:
                order = _span_paint_order(page)
            painted = order(span)
            if painted is not None and (
                number >= len(visuals.panels) or painted > panel.seqno
            ):
                held.setdefault(index, {}).setdefault(number, []).append(span)
    sizes: dict[int, int] = {}
    texts: dict[int, list[_SourceSpan]] = {}
    for _center, index, span in entries:
        sizes[index] = sizes.get(index, 0) + len(span.text.strip())
        texts.setdefault(index, []).append(span)
    out = {}
    for index, by_panel in held.items():
        paint = None if index in raster_blocks else _dominant_paint(ownership[index])
        color = (paint or _TextPaint()).color

        def vanishes(region, ink=None, share=_UNREADABLE_SHARE) -> bool:
            # 래스터 원문은 밝은 덮개 위의 검은 글자라 지금 픽셀과 상관없다.
            return paint is not None and (
                backdrop.unreadable_share(region, paint, ink) > share
            )

        def holds(spans) -> bool:
            return (
                sum(len(s.text.strip()) for s in spans) >= sizes[index] * _PANEL_OWNER_FRACTION
            )

        cards = [
            visuals.panels[number].seqno for number, spans in by_panel.items()
            if number < len(visuals.panels) and visuals.panels[number].fill is not None
            and visuals.panels[number].opacity >= 1 and not visuals.panels[number].outline
            and holds(spans)
        ]
        behind, boxes, hatch = _pieced_ground(
            page, visuals, [
                (surfaces[number - len(visuals.panels)], spans)
                for number, spans in by_panel.items()
                if number >= len(visuals.panels) and holds(spans)
            ],
            order, lambda piece: _shows_on(piece, color), cards,
        )
        pieces = frozenset(behind)
        behind |= hatch
        separate: set[int] = set()
        partial = []
        holders = []
        for number, spans in by_panel.items():
            if number >= len(visuals.panels):
                continue
            panel = visuals.panels[number]
            if pieces.issuperset(panel.obstacles):
                continue              # 이어진 바탕의 한 조각
            if holds(spans):
                holders.append(panel)
                boxes.append(panel.inner)
                behind.update(panel.obstacles)
            elif panel.shows(color):
                partial.append((panel, spans))
            else:
                separate.update(panel.obstacles)  # 검은 본문 블록에 딸린 어두운 머리행
        # 삼각형·타원의 bbox에는 도형 밖 종이도 있다. 글자색이 도형 위나 종이 위 어느 한쪽에서
        # 안 읽히면 번역문은 윤곽을 넘지 않아야 한다. 도형 위에 덮인 카드의 글자는 예외다.
        card = max(
            (p.seqno for p in holders if not p.outline and p.fill is not None and p.shows(color)),
            default=-1,
        )
        for panel in holders:
            if not panel.outline or panel.fill is None or panel.seqno <= card:
                continue
            room = _room_along_outline(panel, texts[index], sideways)
            if not panel.shows(color) or any(
                vanishes(strip) for strip in _strips_beyond(room, panel.inner, sideways)
            ):
                boxes.append(room)
        if partial:
            apart, box = _judge_partial_panels(
                partial, texts[index], vanishes, sideways, display,
            )
            (separate if apart else behind).update(
                number for panel, _spans in partial for number in panel.obstacles
            )
            if box is not None:
                boxes.append(box)
        bounds = None
        if boxes:
            bounds = +boxes[0]
            for box in boxes[1:]:
                bounds &= box
        if behind or separate:
            out[index] = _BlockBackground(
                frozenset(behind), bounds, frozenset(separate), frozenset(hatch),
            )
    return out


def _judge_partial_panels(partial, spans, vanishes, sideways: bool, display):
    """블록의 글자를 일부씩 담은 도형들 — (제자리 조판에만 배경인가, 함께 이룬 상자의 안쪽|None).

    `partial`은 `(도형, 담은 span들)`, `spans`는 블록의 모든 span이다. `vanishes(영역, 그 자리에
    있는 글자의 색, 비율)`은 블록의 글자색이 그 영역의 바탕에서 읽히지 않는지 답한다.
    """
    covered = {id(span) for _panel, held in partial for span in held}
    outside = [span for span in spans if id(span) not in covered]
    size = sum(len(span.text.strip()) for span in spans)
    slack = size - size * _PANEL_OWNER_FRACTION
    if sum(len(span.text.strip()) for span in outside) > slack:
        # 어두운 상자 안의 흰 줄과 그 아래 흰 종이의 줄이 한 블록이면 상자의 글자색은 종이에서
        # 사라진다. 상자 밖에서도 읽히면 문장 속 낱말의 바탕일 뿐이다.
        lost = sum(len(s.text.strip()) for s in outside if vanishes(s.rect, s.paint))
        return lost > slack, None
    line = median(span.size for span in spans)
    whole = _union_rect(panel.rect for panel, _held in partial)
    split = any(
        vanishes(gap)
        for gap in _gaps_between(whole, [panel.rect for panel, _held in partial], line / 2)
    )
    # 흰 바탕은 흰 종이에서는 안 보이지만 어두운 쪽에서는 상자다.
    around = whole + (-line, -line, line, line)
    stands_out = split or all(
        vanishes(strip, share=0.5) for strip in _strips_beyond(whole, around, sideways)
    )
    visible = [panel for panel, _held in partial if panel.visible or stands_out]
    in_row = _is_row_of_boxes([_shown_rect(panel.rect, display) for panel in visible])
    if not visible or split and not in_row:
        return split, None
    return in_row, _union_rect(panel.inner for panel in visible)  # 줄마다 따로 칠한 문단 음영


def _union_rect(rects):
    first, *rest = rects
    union = +first
    for rect in rest:
        union.include_rect(rect)
    return union


def _strips_beyond(room, outer, sideways: bool):
    """줄이 쌓이는 방향으로 `room` 밖에 남은 `outer`의 띠 — 폭은 `room`과 같다."""
    along = 0 if sideways else 1
    for start, end in ((outer[along], room[along]), (room[along + 2], outer[along + 2])):
        if end > start:
            strip = +room
            strip[along], strip[along + 2] = start, end
            yield strip


def _gaps_between(bounds, rects, least: float):
    """`bounds`를 이루는 상자들을 위아래나 좌우로 끝까지 갈라놓는, `least`보다 넓은 빈 띠."""
    for along in (0, 1):
        reach = bounds[along]
        for rect in sorted(rects, key=lambda item: item[along]):
            if rect[along] - reach > least:
                gap = +bounds
                gap[along], gap[along + 2] = reach, rect[along]
                yield gap
            reach = max(reach, rect[along + 2])


def _is_row_of_boxes(rects) -> bool:
    """화면에서 한 줄에 서로 떨어져 놓인 상자들인가 — 여러 줄에 걸친 문단 음영과 구별한다."""
    if not rects or max(rect.y0 for rect in rects) >= min(rect.y1 for rect in rects):
        return False
    reach = None
    for rect in sorted(rects, key=lambda item: item.x0):
        if reach is not None and rect.x0 - reach > _PANEL_JOIN_GAP_PT:
            return True
        reach = rect.x1 if reach is None else max(reach, rect.x1)
    return False


# 글자와 바탕의 WCAG 대비가 이보다 낮으면 읽을 수 없는 것으로 본다(남색 위 검정 1.2, 노랑 위
# 흰색 1.07). 원문의 연한 회색 글자(흰 종이 위 0.8 회색 1.6)는 디자인이라 그대로 둔다.
_MIN_CONTRAST = 1.5


def _luminance(color) -> float:
    if len(color) == 1:
        color = tuple(color) * 3
    linear = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in (min(1.0, max(0.0, float(value))) for value in color[:3])
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(first, second) -> float:
    low, high = sorted((_luminance(first), _luminance(second)))
    return (high + 0.05) / (low + 0.05)


def _reads_on(paint: _TextPaint, under) -> bool:
    return _contrast(under, [
        ink * paint.opacity + base * (1 - paint.opacity) for ink, base in zip(paint.color, under)
    ]) >= _MIN_CONTRAST


# 렌더한 글자 픽셀이 글자색과 채널마다 이만큼 다를 수 있다.
_INK_TOLERANCE = 0.1
# 바탕과 구별되는 픽셀이 이보다 많으면 무언가 그려져 있다(본문 한 줄은 10% 이상). 단 너비
# 상자 속의 짧은 글자는 비율이 0.1–2%라 픽셀 수로도 본다(8pt 'il'이 10픽셀).
_INK_SHARE = 0.02
_INK_PIXELS = 4


# 글자인지 선·티끌인지 모양을 볼 때의 배율.
_SHAPE_ZOOM = 2.0
# 이보다 넓은 쪽(A1 남짓, 제곱pt)은 크게 렌더하지 않고 그려진 것을 모두 글자로 본다.
_SHAPE_MAX_AREA = 4_500_000
# 번짐까지 더한 선의 굵기와 티끌의 크기(pt) — 6pt 글자의 소문자도 티끌보다 높다.
_RULE_INK_PT = 2.0
_SPECK_PT = 2.5
# 가로로 이보다 길거나 아래쪽 1/4에 놓인 선이 밑줄이고('-'가 아니다), 세로로 이보다 길면 칸의
# 테두리다('I'가 아니다).
_RULE_MIN_WIDTH_PT = 12.0
_BORDER_MIN_HEIGHT_PT = 16.0


class _Backdrop:
    """글자가 놓일 바탕 — 지금 페이지를 처음 물을 때 한 번 낮은 해상도로 렌더해 픽셀로 본다."""

    def __init__(self, page) -> None:
        self._page = page
        self._pixmap = None
        self._rendered = False
        self._shapes = None                  # (상자, 줄 간격, 밝기) — _SHAPE_ZOOM배 회색 렌더
        self._shapes_rendered = False
        self._texts: dict[tuple, bool] = {}

    def unreadable_share(
        self, region, paint: _TextPaint, ink: _TextPaint | None = None,
    ) -> float:
        """`region`에서 이 색의 글자가 읽히지 않는 넓이의 비율. 렌더하지 못했으면 0.

        `ink`는 지금 그 자리에 있는 글자의 색 — 그 색의 픽셀은 바탕이 아니라 그 글자다. 다만
        절반을 넘으면 글자가 아니라 바탕이 그 색이다(흰 종이 위 흰 글자).
        """
        colors = self._colors(region)
        if not colors:
            return 0.0
        hidden = total = own = own_hidden = 0
        for under, count in colors:
            unread = 0 if _reads_on(paint, under) else count
            if ink is not None and all(
                abs(base - own_color) <= _INK_TOLERANCE
                for base, own_color in zip(under, ink.color)
            ):
                own += count
                own_hidden += unread
            else:
                total += count
                hidden += unread
        if own > total:
            hidden, total = hidden + own_hidden, total + own
        return hidden / total

    def has_ink(self, region) -> bool:
        """`region`에 바탕(가장 흔한 색)과 뚜렷이 구별되는 것이 그려져 있는가. 렌더하지 못했으면 거짓."""
        edge = 72.0 / _RASTER_SAMPLE_DPI        # _sample_clip이 더하는 1px — 밖의 이웃 글자·괘선
        inner = region + (edge, edge, -edge, -edge)
        colors = [] if inner.is_empty else self._colors(inner)
        if not colors:
            return False
        ground = max(colors, key=lambda item: item[1])[0]
        ink = sum(count for color, count in colors if _contrast(color, ground) >= _MIN_CONTRAST)
        return ink > min(_INK_PIXELS, sum(count for _color, count in colors) * _INK_SHARE)

    def has_text(self, region, *, dots: bool = False) -> bool:
        """`region`에 그려진 것이 글자인가 — 밑줄·칸의 테두리 같은 선과 티끌은 글자가 아니다.

        `dots`면 점도 글자다('__ . __'처럼 필드 사이에 찍힌 구분점).
        """
        key = (*region, dots)
        if key not in self._texts:
            self._texts[key] = self.has_ink(region) and self._looks_like_text(region, dots)
        return self._texts[key]

    def _looks_like_text(self, region, dots: bool) -> bool:
        fitz, edge = quiet_fitz(), 72.0 / _RASTER_SAMPLE_DPI
        bounds = self._page.rect
        if not self._shapes_rendered and bounds.width * bounds.height <= _SHAPE_MAX_AREA:
            self._shapes_rendered = True
            try:
                pixmap = self._page.get_pixmap(
                    matrix=fitz.Matrix(_SHAPE_ZOOM, _SHAPE_ZOOM), colorspace=fitz.csGRAY, alpha=False,
                )
                self._shapes = fitz.IRect(pixmap.irect), pixmap.stride, pixmap.samples
            except Exception:  # noqa: BLE001 — 모양을 모르면 글자로 본다
                logger.warning("PDF 내보내기: 스캔의 선과 글자를 가르는 렌더 실패")
        if self._shapes is None:
            return True
        page_box, stride, samples = self._shapes
        shown = _shown_rect(region + (edge, edge, -edge, -edge), self._page.rotation_matrix)
        clip = fitz.IRect(shown * fitz.Matrix(_SHAPE_ZOOM, _SHAPE_ZOOM)) & page_box
        if clip.is_empty:
            return False
        height = clip.height
        rows = [
            samples[start:start + clip.width]
            for start in (
                (y - page_box.y0) * stride + clip.x0 - page_box.x0 for y in range(clip.y0, clip.y1)
            )
        ]
        ground = Counter(b"".join(rows)).most_common(1)[0][0]
        inks = {
            value for value in set(b"".join(rows))
            if _contrast((value / 255,) * 3, (ground / 255,) * 3) >= _MIN_CONTRAST
        }
        left = {
            (x, y) for y, row in enumerate(rows) for x, value in enumerate(row) if value in inks
        }
        while left:                          # 이어진 픽셀 덩어리마다 크기를 잰다
            stack = [left.pop()]
            xs, ys = [], []
            while stack:
                x, y = stack.pop()
                xs.append(x)
                ys.append(y)
                near = {(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)} & left
                left -= near
                stack.extend(near)
            wide = (max(xs) - min(xs) + 1) / _SHAPE_ZOOM
            tall = (max(ys) - min(ys) + 1) / _SHAPE_ZOOM
            underline = wide >= _RULE_MIN_WIDTH_PT or min(ys) >= height * 3 / 4
            if max(wide, tall) <= _SPECK_PT:
                if dots:
                    return True
            elif tall <= _RULE_INK_PT and wide > tall:
                if not underline:
                    return True
            elif tall <= 2 * _RULE_INK_PT and wide >= 12 * tall:
                pass                         # 조금 기운 스캔의 밑줄
            elif wide > _RULE_INK_PT or tall < 0.9 * height / _SHAPE_ZOOM:
                return True
            else:                            # 자리의 위아래로 얼마나 이어지는지 쪽 전체에서 잰다
                at = clip.x0 + (min(xs) + max(xs)) // 2 - page_box.x0
                line = samples[at::stride]
                top = bottom = clip.y0 + (min(ys) + max(ys)) // 2 - page_box.y0
                while top > 0 and line[top - 1] in inks:
                    top -= 1
                while bottom + 1 < len(line) and line[bottom + 1] in inks:
                    bottom += 1
                if (bottom - top + 1) / _SHAPE_ZOOM < _BORDER_MIN_HEIGHT_PT:
                    return True
        return False

    def _colors(self, region) -> list[tuple[list[float], int]]:
        """`region`의 (색, 픽셀 수) 목록 — 렌더하지 못했거나 페이지 밖이면 비어 있다."""
        fitz, zoom = quiet_fitz(), _RASTER_SAMPLE_DPI / 72.0
        if not self._rendered:
            self._rendered = True
            try:
                self._pixmap = self._page.get_pixmap(
                    matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csRGB, alpha=False,
                )
            except Exception:  # noqa: BLE001 — 확인하지 못하면 원문 색을 믿는다
                logger.warning("PDF 내보내기: 글자 바탕 렌더 실패 — 원문 색을 그대로 사용")
        if self._pixmap is None:
            return []
        clip = _sample_clip(fitz, self._page, region, zoom)
        clip &= fitz.IRect(0, 0, self._pixmap.width, self._pixmap.height)
        if clip.is_empty:
            return []
        return [
            ([component / 255 for component in color[:3]], count)
            for color, count in self._pixmap.color_count(colors=True, clip=clip).items()
        ]


# ── 인라인 수식 선 ────────────────────────────────────────────────────────────
# TeX 계열 PDF의 분수선·근호 윗선·\overline은 글리프가 아니라 얇은 가로 선(path)이다.
# 텍스트 리댁션(LINE_ART_NONE)은 글리프만 지우므로, 그 문단을 번역문으로 바꾸면 원문
# 수식의 가로줄만 번역문 옆에 떠 있었다. 게다가 고정 장애물로 잡혀 자기 블록 안에서
# 번역문의 자리를 막아, 들어갈 자리가 있는 번역이 가독성 하한 아래(5–6pt)로 축소됐다
# (실측: 25쪽 논문 축소 경고 6건 중 5건이 블록 안 선 2–5개). 그래서 블록이 소유한 선은
# 원문 글리프처럼 다룬다 — 블록이 남으면 장애물, 교체되면 함께 지운다.
# 가로로 얇고(두께 ≤ 1.5pt) 짧은(1–160pt) 선 하나만 대상이다. 상자·표·도형·긴 구분선은
# 지금처럼 보존되고, 그림 영역에 걸친 선(QED 상자를 그림으로 본 경우 등)도 건드리지 않는다.
_INLINE_RULE_MAX_THICKNESS_PT = 1.5
_INLINE_RULE_MIN_LENGTH_PT = 1.0
_INLINE_RULE_MAX_LENGTH_PT = 160.0
# OCR bbox가 줄 끝 글자를 1pt 안쪽에서 자르기도 해서 소유 판정에 두는 여유.
_INLINE_RULE_OWNER_SLACK_PT = 1.0
# 그림 영역 겹침 판정에서 선에 주는 두께(사방) — 높이 0인 선 사각형도 겹침을 볼 수 있게.
_INLINE_RULE_REGION_PAD_PT = 0.25
# 상자 판정 — 이 길이 이하의 세로 선 끝점이 가로 선 끝점에서 이 거리 안이면 모서리다.
_BOX_EDGE_MAX_LENGTH_PT = 30.0
_BOX_CORNER_TOLERANCE_PT = 1.0


def _box_edge_candidates(drawings: list, rule_candidates: list, matrix=None) -> set[int]:
    """끝점에 짧은 세로 선이 닿는 후보 — 상자(QED □를 선 네 개로 그린 경우)·괄호의 변.

    가로 변만 인라인 수식 선으로 지우면 세로 변만 남은 깨진 상자가 된다 — 이런 선은
    예전처럼 보존한다. 후보 끝점 주변 1pt 격자만 색인하므로 path가 수십만 개인 차트
    페이지에서도 메모리는 후보 수에 비례하고, 후보가 없으면 다시 훑지 않는다.
    가로·세로는 화면(표시 공간 — matrix = page.rotation_matrix)에서 본다.
    """
    if not rule_candidates:
        return set()
    tol = _BOX_CORNER_TOLERANCE_PT
    cells: dict[tuple[int, int], list[tuple[int, float, float]]] = {}
    for index, (raw, _rule) in enumerate(rule_candidates):
        raw = _shown_rect(raw, matrix)
        y = (raw.y0 + raw.y1) / 2
        for x in (raw.x0, raw.x1):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    cells.setdefault((int(x // 1) + dx, int(y // 1) + dy), []).append((index, x, y))
    touching: set[int] = set()
    for drawing in drawings:
        for item in drawing.get("items") or ():
            try:
                if item[0] != "l":
                    continue
                start, end = _shown_point(item[1], matrix), _shown_point(item[2], matrix)
                height = abs(start.y - end.y)
                if abs(start.x - end.x) > 0.3 or not 0.5 <= height <= _BOX_EDGE_MAX_LENGTH_PT:
                    continue
                points = ((float(start.x), float(start.y)), (float(end.x), float(end.y)))
            except (AttributeError, IndexError, TypeError, ValueError):
                continue
            for px, py in points:
                for index, x, y in cells.get((int(px // 1), int(py // 1)), ()):
                    if abs(px - x) <= tol and abs(py - y) <= tol:
                        touching.add(index)
    return touching


def _shown_point(point, matrix):
    """회전 전 좌표의 점 → 화면(표시 공간) 좌표. matrix가 없으면(회전 0) 그대로."""
    return point if matrix is None else point * matrix


def _shown_rect(rect, matrix):
    """회전 전 좌표의 사각형 → 화면 좌표(정규화). matrix가 없으면 그대로."""
    if matrix is None:
        return rect
    shown = rect * matrix
    shown.normalize()
    return shown


def _is_inline_rule_shape(drawing: dict, matrix=None) -> bool:
    """도형이 얇고 짧은 가로 선 하나인가(인라인 수식의 분수선·근호 윗선 모양).

    가로·두께·길이는 화면(matrix = page.rotation_matrix)에서 본다. get_drawings는 회전 전
    좌표라, 내용을 돌려 그리고 /Rotate로 세운 쪽(pdflscape 가로 쪽 등)의 화면 가로 분수선이
    세로선으로 보고돼 하나도 소유되지 못했다 — 번역 문단이 5–6pt로 축소되고 원문 분수선이
    번역문 사이에 떠 있었다(감사 delta-pdf-translate-2)."""
    items = drawing.get("items") or ()
    rect = drawing.get("rect")
    if len(items) != 1 or rect is None:
        return False
    item = items[0]
    stroke = float(drawing.get("width") or 0.0) if "s" in str(drawing.get("type") or "") else 0.0
    try:
        if item[0] == "l":
            start, end = _shown_point(item[1], matrix), _shown_point(item[2], matrix)
            if abs(start.y - end.y) > 0.3:
                return False
            thickness = stroke
        elif item[0] == "re":
            thickness = abs(_shown_rect(item[1], matrix).height) + stroke
        else:
            return False
        shown = _shown_rect(rect, matrix)
        length = abs(shown.x1 - shown.x0)
    except (AttributeError, IndexError, TypeError, ValueError):
        return False
    return (
        thickness <= _INLINE_RULE_MAX_THICKNESS_PT
        and _INLINE_RULE_MIN_LENGTH_PT <= length <= _INLINE_RULE_MAX_LENGTH_PT
    )


def _inline_rule_owner(rule_rect, block_rects, oblocks, image_regions) -> int | None:
    """선을 담는 내용 있는 교체 가능 블록이 **정확히 하나**면 그 인덱스, 아니면 None.

    글자가 없는 목록 컨테이너('list')는 주인이 아니다 — 안쪽 항목 블록이 주인이다.
    둘 이상의 문단이 겹쳐 담으면 어느 문단의 수식인지 알 수 없으므로 고정 장애물로 둔다.
    그림 영역에 걸친 선은 주인이 없다. get_drawings는 스트로크 선('s'·'l' — 대부분의 TeX
    분수선·matplotlib 범례 선)을 높이 0인 사각형으로 보고하고 빈 사각형의 intersects는 늘
    거짓이라, 이 가드가 채움 사각형에만 걸려 그림 아래쪽에 겹친 캡션이 범례 선을 소유해
    지웠다(감사 delta-pdf-translate-6). 두께를 준 사각형으로 겹침을 본다.
    """
    probe = +rule_rect
    probe += (
        -_INLINE_RULE_REGION_PAD_PT, -_INLINE_RULE_REGION_PAD_PT,
        _INLINE_RULE_REGION_PAD_PT, _INLINE_RULE_REGION_PAD_PT,
    )
    if any(probe.intersects(region) for region in image_regions):
        return None
    owners = []
    for index, (rect, block) in enumerate(zip(block_rects, oblocks)):
        if rect is None or not isinstance(block, dict):
            continue
        if str(block.get("type") or "") not in _REPLACEABLE_TYPES:
            continue
        if not str(block.get("content") or "").strip():
            continue
        grown = +rect
        grown += (
            -_INLINE_RULE_OWNER_SLACK_PT, -_INLINE_RULE_OWNER_SLACK_PT,
            _INLINE_RULE_OWNER_SLACK_PT, _INLINE_RULE_OWNER_SLACK_PT,
        )
        if grown.contains(rule_rect):
            owners.append(index)
    return owners[0] if len(owners) == 1 else None


def _all_owned_rules(ctx: "_PageContext") -> list:
    """모든 블록의 인라인 수식 선 — 선을 지우지 않는 줄 단위 조판이 피할 장애물."""
    return [rect for rules in ctx.owned_rules.values() for rect in rules]


# image_regions의 85% 규칙과 같은 기준 — 이 비율 이상을 덮는 래스터가 스캔 배경이다.
_SCAN_RASTER_FRACTION = 0.85
# 래스터를 원문으로 보는 블록의 겹침 기준. 전면 스캔은 블록 면적의 절반 이상,
# 표 이미지는 표 블록이 한 래스터 안에 거의(80%) 들어 있어야 한다.
_SCAN_BLOCK_OVERLAP = 0.5
_RASTER_TABLE_OVERLAP = 0.8
# 레이아웃 그림 블록과 이만큼 겹치면 그림 속 글자다 — figure_text와 같은 30%.
_FIGURE_OVERLAP = 0.30


# 스캔에는 줄 방향(dir)을 알려 줄 텍스트 레이어가 없다. 레이아웃 뷰(layout.py)와
# 같은 기하 폴백 — 극단적으로 좁고 긴 블록은 세로쓰기(여백의 arXiv 식별자 등)다.
_VERTICAL_ASPECT = 6.0
_VERTICAL_MIN_CHARS = 12
# 세로쓰기는 **한 줄**이다. 세로 한 줄의 블록 폭은 줄 높이(≈글자 크기)라 글자 하나가
# 블록 폭의 약 0.45배를 차지하고, 글자 수 × 그 폭이 블록 높이와 맞아야 한다(여유 1.5배).
# 좁은 단에 가로 본문 여러 줄이 든 블록(신문·잡지 단)은 글자가 그 수십 배다 — 예전에는
# 종횡비만 봐서 74×574pt 단(57줄)을 세로쓰기로 보존해 번역이 통째로 빠졌다(감사 pdf-4).
_VERTICAL_ADVANCE_PER_WIDTH = 0.45
_VERTICAL_LENGTH_SLACK = 1.5


def _raster_block_looks_vertical(ctx: "_PageContext", block_index: int, block) -> bool:
    """래스터 원문 블록이 화면에서 세로로 놓인 글인가(덮고 가로로 다시 쓰면 안 된다).

    텍스트 레이어가 있으면 폰트 백필이 줄 방향으로 `vertical`을 심지만, 스캔은
    그럴 수 없어 세로 스탬프를 덮은 뒤 한국어를 한 글자씩 세로로 쌓아 찍었다.
    좁고 길어도 여러 줄 가로 본문(내용에 줄바꿈이 있거나 글자가 세로 한 줄에 들어갈
    양보다 훨씬 많은 블록)은 세로쓰기가 아니다.
    """
    if block_index not in ctx.raster_blocks or not isinstance(block, dict):
        return False
    rect = ctx.block_rects[block_index]
    if rect is None:
        return False
    shown = rect * ctx.page.rotation_matrix
    shown.normalize()
    if shown.width <= 0:
        return False
    content = str(block.get("content") or "").strip()
    return (
        shown.height / shown.width >= _VERTICAL_ASPECT
        and len(content) >= _VERTICAL_MIN_CHARS
        and "\n" not in content
        and len(content) * shown.width * _VERTICAL_ADVANCE_PER_WIDTH
        <= shown.height * _VERTICAL_LENGTH_SLACK
    )


def _raster_backed_blocks(block_rects, oblocks, source_records, visuals) -> frozenset:
    """원문이 텍스트가 아니라 래스터 픽셀인 블록 인덱스.

    스캔 페이지(또는 투명 OCR 텍스트만 얹힌 스캔)에서는 텍스트 리댁션으로 지울
    원문이 없어, 번역이 영어 스캔 글자 위에 그대로 겹쳐 찍혔다. 그런 블록은 교체할
    때 그 영역을 바탕색으로 덮는다. born-digital 그림을 건드리지 않도록 좁게 고른다:
    보이는 원문 span의 중심이 블록 안에 하나도 없고, (a) 전면 스캔 래스터와 블록
    면적 절반 이상이 겹치거나 (b) 표 블록이 한 래스터 안에 들어 있어야 하며(표
    이미지 — 표는 셀 단위로 번역하는 대상이다), 레이아웃 그림 블록 안의 글자는 뺀다.
    """
    if not visuals.raster_rects:
        return frozenset()
    figures = [
        rect for rect, block in zip(block_rects, oblocks)
        if rect is not None
        and isinstance(block, dict)
        and (str(block.get("type") or "") == "image" or block.get("image"))
    ]
    visible_centers = [
        (span.rect.tl + span.rect.br) / 2 for span in source_records if span.visible
    ]
    out: set[int] = set()
    for index, (rect, block) in enumerate(zip(block_rects, oblocks)):
        if rect is None or not isinstance(block, dict):
            continue
        block_type = str(block.get("type") or "")
        if block_type == "image" or block.get("image"):
            continue
        # 내용이 빈 블록은 자식 블록을 감싼 컨테이너(빈 list 등)다 — 제 원문 픽셀이 없다.
        # 래스터 원문으로 세면 '남는 래스터 블록'이 돼 자식 번역이 자랄 자리를 통째로 막았다.
        if not str(block.get("content") or "").strip():
            continue
        area = rect.width * rect.height
        if area <= 0:
            continue
        on_scan = any(
            _rect_overlap_area(rect, raster) / area >= _SCAN_BLOCK_OVERLAP
            for raster in visuals.scan_rasters
        )
        table_image = block_type == "table" and any(
            _rect_overlap_area(rect, raster) / area >= _RASTER_TABLE_OVERLAP
            for raster in visuals.raster_rects
        )
        if not (on_scan or table_image):
            continue
        if any(_rect_overlap_area(rect, figure) / area >= _FIGURE_OVERLAP for figure in figures):
            continue
        if any(rect.contains(center) for center in visible_centers):
            continue
        out.add(index)
    return frozenset(out)


# 원문을 지울 수 없어 남기는 블록·표 칸의 보존 사유 → 리포트 문구(쪽마다 한 줄로 모은다).
_UNERASABLE_WARNINGS = {
    "form_field": "양식 필드의 값이거나 필드와 겹친 블록·표 칸 {}개는 번역하지 않음 — 원문 보존",
    "outlined_text": "글자가 윤곽선(도형)이나 그림으로 그려져 지울 수 없는 블록·표 칸 {}개 — 원문 보존",
}


def _settle_field_spans(ownership: dict, unowned: list, oblocks) -> set[int]:
    """양식 필드의 값을 원문으로 읽은 블록 인덱스.

    필드 옆에서 상자만 겹친 블록이 받은 필드 글자는 주인 없는 글자로 돌린다.
    """
    held = set()
    for index, spans in ownership.items():
        values = [span for span in spans if span.field]
        if not values:
            continue
        content = _ownership_text(oblocks[index].get("content"))
        if len(values) == len(spans) or any(
            text and text in content for text in (_ownership_text(span.text) for span in values)
        ):
            held.add(index)
        else:
            ownership[index] = [span for span in spans if not span.field]
            unowned.extend(values)
    return held


def _fields_over_blocks(oblocks, ownership: dict, fields) -> dict[int, set[int]]:
    """블록의 글자를 통째로(표는 어느 글자라도) 덮은 양식 필드 — {블록 인덱스: {필드 인덱스}}."""
    out: dict[int, set[int]] = {}
    for index, spans in ownership.items() if fields else ():
        # 필드 밑의 밑줄('______')은 덮여도 필드를 비켜야 할 글자다.
        rects = [
            span.rect for span in spans if not span.field and not _FILL_IN_RE.fullmatch(span.text)
        ]
        covers = any if oblocks[index].get("type") == "table" else all
        if rects:
            out[index] = {
                number for number, field_rect in enumerate(fields)
                if covers(field_rect.contains(rect) for rect in rects)
            }
    return out


def _unerasable_blocks(
    block_rects, oblocks, source_records, ownership, raster_blocks, fields, field_blocks,
    backdrop: _Backdrop,
) -> dict[int, str]:
    """원문을 지울 수 없어 번역을 넣지 않는 블록 — {블록 인덱스: 보존 사유}.

    필드 값은 annotation이고, 보이는 글자도 스캔 바탕도 없는데 무언가 그려져 있으면 그 원문은
    벡터 윤곽선이거나 그림의 일부다. 번역을 넣으면 그대로 남은 원문과 겹치거나 뒤섞인다.
    """
    out: dict[int, str] = {}
    for index, (rect, block) in enumerate(zip(block_rects, oblocks)):
        if (
            rect is None
            or str(block.get("type") or "") not in _REPLACEABLE_TYPES
            or not str(block.get("content") or "").strip()
        ):
            continue
        if index in field_blocks:
            out[index] = "form_field"
        elif index not in raster_blocks and (
            any(span.visible for span in ownership[index])
            or any(
                span.visible and _source_span_matches_rect(span, rect) for span in source_records
            )
            or not backdrop.has_ink(rect)
        ):
            continue
        elif not _FILL_IN_RE.search(str(block["content"])) and any(
            _rect_overlap_area(rect, field_rect) >= rect.width * rect.height / 2
            for field_rect in fields
        ):
            out[index] = "form_field"        # 필드가 덮은 스캔·윤곽선 — 'City: ____'의 빈 줄은 빼고
        elif index not in raster_blocks:
            out[index] = "outlined_text"
    return out


def _align_to_baseline(page, plan: _TextFitPlan, baseline, cell_rect, avoid) -> _TextFitPlan:
    """한 줄 계획을 원문 줄의 baseline(표시 공간 y)으로 옮긴다.

    셀 조판은 셀 위쪽에서 시작하므로, 같은 행에 남는 영어(스캔 픽셀)보다 번역이 떠
    보였다. 옮긴 글자 상자가 셀 안에 들고 남는 원문·괘선에 닿지 않을 때만 옮긴다.
    """
    if plan.origin is None or plan.ink_rect is None or baseline is None:
        return plan
    to_display, to_page = page.rotation_matrix, page.derotation_matrix
    ox, oy = plan.origin
    shown_x = ox * to_display.a + oy * to_display.c + to_display.e
    shown_y = ox * to_display.b + oy * to_display.d + to_display.f
    delta = float(baseline) - shown_y
    if abs(delta) < 0.25:
        return plan
    ink = plan.ink_rect * to_display
    ink.normalize()
    cell = cell_rect * to_display
    cell.normalize()
    if ink.y0 + delta < cell.y0 - 0.01 or ink.y1 + delta > cell.y1 + 0.01:
        return plan
    moved = quiet_fitz().Rect(ink.x0, ink.y0 + delta, ink.x1, ink.y1 + delta) * to_page
    moved.normalize()
    if _ink_collides(moved, avoid):
        return plan
    new_y = shown_y + delta
    origin = (
        float(shown_x * to_page.a + new_y * to_page.c + to_page.e),
        float(shown_x * to_page.b + new_y * to_page.d + to_page.f),
    )
    return replace(plan, origin=origin, first_origin=origin, ink_rect=moved)


def _table_is_unerasable_image(ctx: _PageContext, table_rect) -> bool:
    """보이는 원문 글자가 하나도 없고 이미지와 겹친 표인가(래스터 원문 블록이 아닌 표에서 묻는다).

    원문이 이미지 속 글자인데 덮을 수 있는 이미지(스캔 배경·표 한 장짜리 이미지)로 확인되지
    않았다. 그 위에 셀 번역을 찍으면 원문과 겹쳐 둘 다 읽을 수 없다.
    """
    return not any(
        span.visible and table_rect.contains((span.rect.tl + span.rect.br) / 2)
        for span in ctx.source_records
    ) and any(
        _rect_overlap_area(table_rect, raster) > 1.0
        for raster in ctx.analysis.get("raster_rects") or ()
    )


def _plan_table_block(
    ctx: _PageContext, block_index: int, ob: dict, tb: dict,
    result: PdfExportResult,
) -> list[_Replacement]:
    """표 블록의 셀별 교체 계획. 한 셀이라도 실패하면 표 전체를 보존한다."""
    old_parsed = _table_cells(str(ob.get("content") or ""))
    new_parsed = _table_cells(str(tb.get("content") or ""))
    table_rect = ctx.block_rects[block_index]
    structure_matches = bool(
        old_parsed is not None
        and new_parsed is not None
        and table_rect is not None
        and old_parsed[1:] == new_parsed[1:]
        and len(old_parsed[0]) == len(new_parsed[0])
        and len(old_parsed[0]) <= _MAX_TABLE_CELLS
        and all(
            (old_cell.row, old_cell.col, old_cell.rowspan, old_cell.colspan)
            == (new_cell.row, new_cell.col, new_cell.rowspan, new_cell.colspan)
            for old_cell, new_cell in zip(old_parsed[0], new_parsed[0])
        )
    )
    if not structure_matches:
        result.specialist_kept["table"] = result.specialist_kept.get("table", 0) + 1
        if str(ob.get("content") or "") != str(tb.get("content") or ""):
            result.warnings.append(
                f"p{ctx.pno}: 표 셀 구조 불일치 — 원문 표 보존"
            )
        return []
    old_cells, row_count, col_count = old_parsed
    new_cells = new_parsed[0]
    changed = [
        index
        for index, (old_cell, new_cell) in enumerate(zip(old_cells, new_cells))
        if (
            (new_text := _plain_text(new_cell.text))
            and new_text != (old_text := _plain_text(old_cell.text))
            and new_text.casefold() != old_text.casefold()
        )
    ]
    raster_grid = None
    if block_index in ctx.raster_blocks:
        if not changed:
            return []
        # 스캔 표는 바뀐 셀을 바탕색으로 **덮는다** — 원문 검색이 비어 균등 분할로
        # 떨어진 격자로 덮으면 이웃 셀 글자와 괘선까지 지워진다(감사 pdf-1). 픽셀의 빈
        # 띠로 실제 열·행 경계를 찾고, 확정하지 못하면 표를 덮지 않고 보존한다.
        raster_grid = raster_table_grid(
            ctx.page, table_rect, old_cells, row_count, col_count,
            cache=ctx.analysis, key=block_index,
            fields=[(rect, rect in ctx.check_boxes) for rect in ctx.fields],
        )
        if raster_grid is None:
            result.keep("table_grid_untrusted")
            result.specialist_kept["table"] = result.specialist_kept.get("table", 0) + 1
            result.warnings.append(
                f"p{ctx.pno}: 스캔 표의 열·행 경계를 픽셀에서 확정하지 못함 — 원문 표 보존"
            )
            return []
        cell_rects = list(raster_grid.cell_rects)
    elif changed and _table_is_unerasable_image(ctx, table_rect):
        result.keep("figure_text", len(changed))
        result.specialist_kept["table"] = result.specialist_kept.get("table", 0) + 1
        result.warnings.append(
            f"p{ctx.pno}: 블록 {block_index + 1}의 원문이 이미지 픽셀이라 지우지 못함 — "
            "원문 표 보존"
        )
        return []
    else:
        cell_rects, grid_trusted = _table_cell_rects(
            ctx.page, table_rect, old_cells, row_count, col_count, cache=ctx.analysis,
        )
        if not grid_trusted:
            result.keep("table_grid_untrusted")
            result.specialist_kept["table"] = result.specialist_kept.get("table", 0) + 1
            result.warnings.append(
                f"p{ctx.pno}: 표 셀 격자 추정 실패(원문 검색 불일치) — 원문 표 보존"
            )
            return []
        if changed and not any(
            span.visible and _source_span_matches_rect(span, table_rect)
            for span in ctx.source_records
        ) and any(ctx.analysis["backdrop"].has_ink(cell_rects[index]) for index in changed):
            result.keep("outlined_text", len(changed))
            result.specialist_kept["table"] = result.specialist_kept.get("table", 0) + 1
            return []
    table = (ctx, block_index, old_cells, new_cells, changed)
    plan = _plan_table_cells(*table, cell_rects, raster_grid)
    rules, ruled_rects = (None, None) if raster_grid is not None or not changed else (
        _ruled_table(ctx, block_index, old_cells, row_count, col_count)
    )
    if rules is not None and not (
        _stays_in_rules(plan, changed, rules, ruled_rects)
        and _holds_same_places(ctx, changed, cell_rects, ruled_rects)
    ):
        # 글자 중심으로 짐작한 격자가 괘선과 어긋났다 — 괘선에서, 안 되면 픽셀에서 다시 잡는다.
        in_rules = _plan_in_rules(*table, rules, ruled_rects, row_count, col_count)
        if in_rules is None and plan.failed_cell is None:
            result.keep("table_grid_untrusted")
            result.specialist_kept["table"] = result.specialist_kept.get("table", 0) + 1
            result.warnings.append(
                f"p{ctx.pno}: 표 셀 격자가 괘선과 맞지 않음 — 원문 표 보존"
            )
            return []
        plan = in_rules or plan
    if plan.in_field:
        result.keep("form_field", len(plan.in_field))
    if plan.failed_cell is not None:
        result.keep("table_cell_no_fit", len(changed) - len(plan.in_field))
        result.specialist_kept["table"] = result.specialist_kept.get("table", 0) + 1
        result.warnings.append(
            f"p{ctx.pno}: 표 {plan.failed_cell.row + 1}행 {plan.failed_cell.col + 1}열 "
            "번역 생략(공간/가독성 부족) — 표 전체 원문 보존"
        )
        return []
    if raster_grid is None:
        return plan.targets
    targets = _erasable_targets(
        ctx, block_index, raster_grid,
        [index for index in changed if index not in plan.in_field], plan.targets,
    )
    if targets is None:
        result.keep("table_grid_untrusted")
        result.specialist_kept["table"] = result.specialist_kept.get("table", 0) + 1
        result.warnings.append(
            f"p{ctx.pno}: 스캔 표의 글자가 이웃 블록이나 괘선과 겹쳐 지우지 못함 — 원문 표 보존"
        )
        return []
    return targets


def _on_one_sheet(ctx: _PageContext, *areas) -> bool:
    """이 영역들이 같은 스캔 이미지에 있는가 — 그러면 같은 만큼 기울었다."""
    return any(
        all(_rect_overlap_area(sheet, area) >= 0.9 * area.width * area.height for area in areas)
        for sheet in ctx.analysis["sheets"]
    )


def _erasable_targets(
    ctx: _PageContext, block_index: int, grid, cells: list[int], targets: list[_Replacement],
) -> list[_Replacement] | None:
    """스캔 표의 덮개에서 남는 이웃 블록의 자리를 뺀 교체 계획. 원문 글자가 덮이지 않고
    남는 셀이 있으면 None.

    기운 표는 이웃을 감싼 상자의 귀퉁이까지 빼면 제 글자가 남으므로 여기서 조각을 잘라 두고,
    바른 표의 덮개는 `_raster_erase_regions`가 같은 자리를 뺀다. 괘선이 글자를 가로지르는 셀도
    다 덮을 수 없다.
    """
    if not grid.cut_cells.isdisjoint(cells):
        return None

    neighbours = [
        (rect, _on_one_sheet(ctx, rect, ctx.block_rects[block_index]))
        for index, rect in _kept_areas(ctx, ctx.cleared_indices) if index != block_index
    ]
    out = []
    for index, target in zip(cells, targets):
        before = target.redact_rects or (
            (target.source_rect,) if target.source_rect is not None else ()
        )
        after = list(before)
        for rect, same_sheet in neighbours:
            if before and _rect_overlap_area(rect, target.source_rect) > 0:
                after = grid.clear_of(after, rect, same_sheet=same_sheet)
        if after != list(before):
            after = [
                piece for piece in after
                if min(piece.width, piece.height) > _RASTER_ERASE_MIN_PIECE_PT
            ]
            if grid.loses_glyphs(index, before, after):
                return None
            if target.redact_rects:
                target = replace(target, redact_rects=tuple(after))
        out.append(target)
    return out


@dataclass(frozen=True)
class _TablePlan:
    """표 하나의 셀별 교체 계획."""

    targets: list[_Replacement]
    # 양식 필드의 값이거나 필드와 겹쳐 남기는 셀 — `targets`에는 이것을 뺀 셀이 차례로 있다.
    in_field: frozenset = frozenset()
    # 번역을 넣지 못한 첫 셀 — 있으면 `targets`는 비어 있다.
    failed_cell: _TableCell | None = None


def _ruled_table(
    ctx: _PageContext, block_index: int, cells, rows: int, cols: int,
) -> tuple[_TableRules | None, list | None]:
    """표의 (괘선, 괘선이 정한 셀 사각형). 세로 괘선이 없는 표(여백으로 나눈 열)는 (None, None)."""
    key = ("ruled_table", block_index)
    if key not in ctx.analysis:
        table_rect = ctx.block_rects[block_index]
        rules = _table_rules(ctx.analysis["rule_segments"], table_rect, rows, cols)
        shown = rules.rows if ctx.page.rotation in (90, 270) else rules.columns
        ctx.analysis[key] = (None, None) if not shown else (rules, _ruled_cell_rects(
            ctx.page, table_rect, cells, rows, cols, rules, ctx.source_records,
            cache=ctx.analysis,
        ))
    return ctx.analysis[key]


def _stays_in_rules(plan: _TablePlan, changed: list[int], rules: _TableRules, ruled_rects) -> bool:
    """계획한 번역이 모두 제 셀의 괘선 안에 있는가."""
    inks = [target.plan.ink_rect or target.plan.rect for target in plan.targets]
    placed = [index for index in changed if index not in plan.in_field]
    return (
        plan.failed_cell is None
        and not any(rules.crossed_by(ink) for ink in inks)
        and (ruled_rects is None or all(
            ruled_rects[index].contains((ink.tl + ink.br) / 2) for index, ink in zip(placed, inks)
        ))
    )


def _holds_same_places(ctx: _PageContext, changed: list[int], cell_rects, ruled_rects) -> bool:
    """짐작한 셀이 괘선이 정한 셀과 같은 글자·필드를 품는가.

    다르면 이웃 칸의 글자를 지우거나, 셀 밖으로 나간 제 글자의 첫·끝 글자를 지우지 못한다.
    """
    if ruled_rects is None:
        return not ctx.page.rotation         # 짐작한 격자의 행·열은 회전하지 않은 쪽의 가로·세로다

    def holds(guessed, ruled) -> bool:
        for rect, span in places:
            inside = _holds_center(ruled, rect)
            if _holds_center(guessed, rect) != inside:
                return False
            if not inside or span is None:
                continue
            text = span.text.strip()
            # 리댁션은 사각형에 닿은 글자를 통째로 지운다 — 거의 한 글자가 밖이어야 남는다.
            first, last = (
                ctx.fitz.get_text_length(char, fontsize=span.size) * 0.8
                for char in (text[0], text[-1])
            )
            if (
                guessed.x0 - max(rect.x0, ruled.x0) >= first
                or min(rect.x1, ruled.x1) - guessed.x1 >= last
            ):
                return False
        return True

    places = [(span.rect, span) for span in ctx.source_records if span.text.strip()]
    places += [(field_rect, None) for field_rect in ctx.fields]
    return all(holds(cell_rects[index], ruled_rects[index]) for index in changed)


def _plan_in_rules(
    ctx: _PageContext, block_index: int, old_cells, new_cells, changed: list[int],
    rules: _TableRules, ruled_rects, rows: int, cols: int,
) -> _TablePlan | None:
    """괘선에 맞춘 격자로 다시 세운 계획. 믿을 격자가 없으면 None이다."""
    table = (ctx, block_index, old_cells, new_cells, changed)
    failed = None
    if ruled_rects is not None:
        plan = _plan_table_cells(*table, ruled_rects, in_rules=True)
        if _stays_in_rules(plan, changed, rules, ruled_rects):
            return plan
        failed = plan if plan.failed_cell is not None else None
    pixels = raster_table_grid(
        ctx.page, ctx.block_rects[block_index], old_cells, rows, cols,
        cache=ctx.analysis, key=block_index,
    )
    if pixels is None or pixels.tilt is not None:
        return failed
    plan = _plan_table_cells(*table, pixels.cell_rects, in_rules=True, aligns=pixels.aligns)
    return plan if _stays_in_rules(plan, changed, rules, ruled_rects) else failed


def _plan_table_cells(
    ctx: _PageContext, block_index: int, old_cells, new_cells, changed: list[int], cell_rects,
    raster_grid=None, *, in_rules: bool = False, aligns=(), no_room: frozenset = frozenset(),
) -> _TablePlan:
    """바뀐 셀마다 `cell_rects`의 제 사각형에 번역을 앉힌다.

    `in_rules`는 괘선에 맞춘 격자다 — 번역을 원문이 놓였던 자리에 맞춘다. 원문 자리에 이미
    맞춘 사각형이면 `aligns`에 그 정렬이 있다. `no_room`은 입력란 앞에 번역이 들어가지 않는 스캔
    셀이다 — 표 전체가 아니라 그 칸만 원문을 둔다.
    """
    table_rect = ctx.block_rects[block_index]
    tilted = raster_grid is not None and raster_grid.tilt is not None
    in_field = set(no_room)
    beside_boxes: dict[int, tuple] = {}     # 체크 상자가 있는 셀 — (상자를 뺀 자리, 원문 span들)
    for index in changed if ctx.fields else ():
        cell_rect = cell_rects[index]
        in_cell = _spans_in(cell_rect, ctx.source_records)
        boxes = [
            box for box in ctx.check_boxes if cell_rect.contains((box.tl + box.br) / 2)
        ]
        if raster_grid is not None and any(
            raster_grid.under_field(
                ctx.page, index, field_rect, _FIELD_BORDER_PT, mark=field_rect in ctx.check_boxes,
            )
            for field_rect in ctx.fields
        ):
            in_field.add(index)              # 필드 밑은 덮지 않으므로 원문이 반쯤 남는다
        elif any(span.field for span in in_cell) or _fields_on_text(ctx, block_index, in_cell) or (
            _fields_split_text(ctx, cell_rect, in_cell, ctx.field_obstacles(block_index))
            if in_cell else len(boxes) > 1
        ):
            in_field.add(index)
        elif boxes and not tilted:
            beside_boxes[index] = _beside_fields(ctx, cell_rect, in_cell, boxes), in_cell
    wanted, changed = changed, [index for index in changed if index not in in_field]
    table_targets: list[_Replacement] = []
    changed_cell_specs = [
        (index, old_cells[index], new_cells[index], cell_rects[index]) for index in changed
    ]
    # 이 표에서 **지워지지 않는** 원문 span은 셀 조판의 장애물이다. 격자 추정은
    # 셀 경계를 대략만 맞추므로, 장애물 없이 조판하면 번역 셀이 옆 칸에 남은
    # 원문 글리프에 닿는다(실측 p3: 번역 "실세계"가 앞 칸 끝의 ")"와 겹침).
    cell_zone = [rect for _i, _o, _n, rect in changed_cell_specs]
    table_avoid = [
        span.rect
        for span in ctx.source_records
        if table_rect is not None
        and not (span.rect & table_rect).is_empty
        and not any(
            _rect_overlap_area(span.rect, rect)
            >= max(0.01, span.rect.width * span.rect.height) * 0.5
            for rect in cell_zone
        )
    ]
    if tilted:
        # 기운 표의 셀 사각형은 기운 괘선과 이웃 셀을 이미 피해 잡는다(plan_tilted_cell).
        # 그 똑바른 상자끼리는 겹치므로 장애물로 세면 자리가 있는 셀도 충돌로 떨어진다.
        table_avoid = []
    elif raster_grid is not None:
        # 스캔 표에는 span이 없다 — 남는 원문은 바뀌지 않은 셀의 글자 픽셀과 괘선이다.
        changed_set = set(changed)
        table_avoid.extend(raster_grid.rule_rects)
        table_avoid.extend(
            ink for index, ink in enumerate(raster_grid.ink_rects)
            if ink is not None and index not in changed_set
        )
    table_avoid.extend(ctx.field_obstacles(block_index))
    for cell_index, old_cell, new_cell, cell_rect in changed_cell_specs:
        new_text = _portable_text_for_font(
            _plain_text(new_cell.text), ctx.fonts.table_ff,
        )
        base_pt, cell_align, cell_bold, source_redact = (
            _table_cell_source_style(ctx.page, cell_rect, ctx.source_records)
        )
        # 덮개 — 원문이 픽셀인 셀은 셀 사각형이 아니라 그 셀 글자 잉크만 덮는다.
        cover = cell_rect
        if raster_grid is not None:
            cover = raster_grid.ink_rects[cell_index]
            cell_align = raster_grid.aligns[cell_index]
            if raster_grid.font_pt:
                base_pt = min(12.0, max(_MIN_FONT_PT, raster_grid.font_pt * 1.03))
            if cell_index in raster_grid.beside_marks:
                new_text = _without_box_marks(new_text)
        tilted_plan = None
        if tilted:
            cell_rect, tilted_plan = plan_tilted_cell(
                ctx.page, raster_grid, cell_index, new_text, base_pt,
                ctx.fonts.table_name, ctx.fonts.table_ff, align=cell_align, bold=cell_bold,
                avoid_rects=table_avoid,
            )
        room, source_line = beside_boxes.get(cell_index, (cell_rect, ()))
        if cell_index in beside_boxes:
            new_text = _without_box_marks(new_text)
            cell_align = 0
        elif in_rules:
            source_line = _spans_in(cell_rect, ctx.source_records)
            if aligns:
                cell_align = aligns[cell_index]
            else:
                room = _narrow_to_source(cell_rect, source_line, cell_align)
        plan = tilted_plan or _plan_single_line(
            ctx.page,
            room,
            new_text,
            base_pt,
            ctx.fonts.table_name,
            ctx.fonts.table_ff,
            max_rect=room,
            align=cell_align,
            bold=cell_bold,
            avoid_rects=table_avoid,
            in_cell=raster_grid is not None,
        )
        if plan is None and not (tilted and cell_rect.is_empty):
            plan = _plan_shrink_to_fit(
                ctx.page,
                room,
                new_text,
                base_pt,
                ctx.fonts.table_name,
                ctx.fonts.table_ff,
                max_rect=room,
                align=cell_align,
                bold=cell_bold,
                lineheights=_CAPTION_LINEHEIGHTS,
                avoid_rects=table_avoid,
            )
        source_size = base_pt / 1.03
        readable_floor = max(
            _MIN_TABLE_FONT_PT,
            min(source_size, source_size * 0.80),
        )
        if plan is None or plan.fontsize + 0.01 < readable_floor:
            if raster_grid is not None and _field_in_row_of(ctx, raster_grid.area(ctx.page, cell_index)):
                return _plan_table_cells(
                    ctx, block_index, old_cells, new_cells, wanted, cell_rects, raster_grid,
                    no_room=no_room | {cell_index},
                )
            return _TablePlan([], frozenset(in_field), old_cell)
        if raster_grid is not None and raster_grid.baselines and not tilted:
            plan = _align_to_baseline(
                ctx.page, plan, raster_grid.baselines[cell_index], cell_rect, table_avoid,
            )
        elif source_line:
            shown = ctx.fitz.Point(source_line[0].origin) * ctx.page.rotation_matrix
            plan = _align_to_baseline(ctx.page, plan, shown.y, cell_rect, table_avoid)
        table_targets.append(_Replacement(
            plan,
            new_text,
            "table",
            source_redact,
            ctx.fonts.table_name,
            ctx.fonts.table_ff,
            cover,
            block_index,
            paint=ctx.paint_of(block_index, _spans_in(cell_rect, ctx.source_records)),
            redact_rects=raster_grid.cover_rects[cell_index] if raster_grid is not None else (),
        ))
    return _TablePlan(table_targets, frozenset(in_field))


def _field_in_row_of(ctx: _PageContext, cell) -> bool:
    """표시 공간의 셀 안이나 바로 오른쪽에 입력란이 있는가 — 스캔 셀의 자리는 인쇄된 입력란 앞에서 끝난다."""
    fields = [field * ctx.page.rotation_matrix for field in ctx.fields]
    return any(
        cell.y0 < (field.y0 + field.y1) / 2 < cell.y1
        and cell.x0 < field.x1 and field.x0 < cell.x1 + _FIELD_PAST_CELL_PT
        for field in fields
    )


def _estimated_fs_cqw(ctx: _PageContext, block_type: str, ob: dict) -> float | None:
    """원본 텍스트 레이어에 글자 크기가 없는 블록(스캔 페이지)의 크기(cqw) — 원문 글자로 추정한다.

    번역문으로 추정하면 블록마다 번역 길이 비가 달라 한 쪽의 본문이 8.8–13.3pt로 들쭉날쭉했다
    (실측 스캔 쪽; 같은 쪽의 텍스트 레이어 PDF는 11.2pt 하나). 원문 글자는 원본에 실제로 그
    블록 크기로 찍혀 있던 것이다. 본문(text)은 그 쪽 본문 크기(_page_body_fs_cqw)를 넘지 않게 해
    한 단락만 커 보이지 않게 한다 — 더 작은 블록(각주 등)은 그대로 작다."""
    own = estimate_font_size_cqw(ob.get("bbox"), str(ob.get("content") or ""), ctx.aspect)
    if own is None or block_type not in _BODY_TYPES:
        return own
    body = _page_body_fs_cqw(ctx)
    return min(own, body) if body else own


def _page_body_fs_cqw(ctx: _PageContext) -> float:
    """그 쪽 본문 글자 크기 — 글자 크기 없는 여러 줄 text 블록 추정의 면적 가중 중앙값(없으면 0).

    한 줄 블록은 얕은 상자 상한(h/1.25)에 걸린 값이라, 그림 위 글자(차트 눈금·범례 — 교체하지 않는다)는
    본문이 아니라서 뺀다. 넣으면 7pt 눈금 셋이 11pt 문단 하나를 5.6pt로 끌어내렸다(리뷰). 면적으로
    가중해 작은 조각 여럿이 큰 문단을 이기지 않게 한다."""
    cached = ctx.analysis.get("body_fs_cqw")
    if cached is not None:
        return cached
    samples: list[tuple[float, float]] = []
    for index, block in enumerate(ctx.oblocks):
        if (
            not isinstance(block, dict) or str(block.get("type") or "") not in _BODY_TYPES
            or block.get("fs") or "image" in block
        ):
            continue
        rect = ctx.block_rects[index] if index < len(ctx.block_rects) else None
        bbox = block.get("bbox")
        if rect is None or rect.is_empty or not bbox or len(bbox) != 4:
            continue
        area = rect.width * rect.height
        if any(_rect_overlap_area(rect, region) / area >= 0.30 for region in ctx.image_regions):
            continue
        fs = estimate_font_size_cqw(bbox, str(block.get("content") or ""), ctx.aspect)
        height_cqw = (bbox[3] - bbox[1]) / 999 * 100 * ctx.aspect
        if fs is None or fs >= height_cqw / 1.25 - 1e-6:
            continue  # 한 줄 상자 상한에 걸렸다 — 본문 크기를 대표하지 못한다
        samples.append((fs, area))
    body = 0.0
    if samples:
        samples.sort()
        half, seen = sum(area for _fs, area in samples) / 2, 0.0
        for fs, area in samples:
            seen += area
            if seen >= half:
                body = fs
                break
    ctx.analysis["body_fs_cqw"] = body
    return body


def _plan_text_block(
    ctx: _PageContext, block_index: int, block_type: str, ob: dict, tb: dict,
    targets: list[_Replacement], result: PdfExportResult,
) -> _FlowCandidate | None:
    """일반 텍스트 블록의 flow 후보. 줄 단위로 확정되면 targets에 직접 넣는다."""
    source_raw = str(ob.get("content") or "")
    if not source_raw.strip():
        return None  # 자식 블록을 감싼 빈 컨테이너(list·other)다 — 옮기거나 남길 글이 없다
    old = _plain_text(source_raw)

    def _as_inserted(content: str) -> str:
        # 번역문의 마크다운 표기를 걷어내고, 원문이 한 문단이면 문단 구조도 맞춘다 —
        # 둘 다 지면에 그대로 찍히거나(마커) 높이를 부풀려 블록을 통째로 버리게 한다.
        # 원문을 함께 넘겨 원문에 실제로 있던 목록·`>`·`*`/`__` 표기는 지우지 않는다.
        text = _plain_text(
            strip_markdown(match_paragraph_shape(source_raw, content), source_raw)
        )
        return _restore_title_prefix(old, text) if block_type == "title" else text

    new = _as_inserted(str(tb.get("content") or ""))
    # '바뀌지 않음'은 같은 정규화를 거친 원문과도 비교한다. 정규화는 번역문 쪽에만
    # 걸리므로(원문 '- ' 글머리표 → '• ') 번역에 실패해 원문 그대로인 목록 블록이
    # `old`와 달라 보여, 원본 조판(인라인 수식)이 평문으로 다시 찍히고 분수선만 남았다.
    if not new or new == old or new == _as_inserted(source_raw):
        result.keep("unchanged")
        return None
    rect = ctx.block_rects[block_index]
    if rect is None:
        result.keep("no_rect")
        return None
    # 그림 패널·로고 위 OCR 텍스트 블록은 교체하지 않는다. 그림 속
    # 텍스트는 OCR 오독이 잦고 원본 조판이 항상 우월하며, 번역을
    # 스탬프하면 원문 그림과 이중으로 겹쳐 보인다. 임계값 0.30은
    # 실측 분포(문제 블록 53.7~93% vs 정상 블록 ≤2%)의 빈 구간 안.
    rect_area = rect.width * rect.height
    if rect_area > 0 and any(
        _rect_overlap_area(rect, region) / rect_area >= 0.30
        for region in ctx.image_regions
    ):
        result.keep("figure_text")
        result.specialist_kept["figure_text"] = (
            result.specialist_kept.get("figure_text", 0) + 1
        )
        result.warnings.append(f"p{ctx.pno}: 그림 위 텍스트 — 원문 보존")
        return None
    if block_index in ctx.unerasable:
        result.keep(ctx.unerasable[block_index])
        return None
    if block_index in ctx.raster_blocks:
        ctx.table_edges[block_index] = edges = _tilted_table_edges(ctx, block_index)
        if edges is None:
            result.keep("ambiguous_source")
            result.warnings.append(
                f"p{ctx.pno}: 블록 {block_index + 1} 교체 생략"
                "(기운 표와 겹쳐 원문만 지울 수 없음) — 원문 보존"
            )
            return None
    fs_cqw = ob.get("fs") or tb.get("fs") or _estimated_fs_cqw(ctx, block_type, ob) or 1.8
    base_pt = min(_MAX_FONT_PT, max(
        _MIN_FONT_PT, fs_cqw / 100 * ctx.page.rect.width))
    # 같은 pt에서 AppleMyungjo/Noto Serif CJK는 Times 계열 영문보다
    # 시각적 몸통이 조금 작다. 제목은 계층을 잃지 않도록 더 보정하고,
    # 본문은 3%만 보정해 원문과 비슷한 잉크 밀도를 유지한다.
    base_pt *= 1.06 if block_type == "title" else 1.03
    if ob.get("font_style") == "sans":
        block_fontfile, block_fontname = ctx.fonts.sans_ff, ctx.fonts.sans_name
    else:
        block_fontfile, block_fontname = ctx.fonts.serif_ff, ctx.fonts.serif_name
    new = _normalize_inline_spacing(new)
    new = _portable_text_for_font(new, block_fontfile)
    covering = _fields_on_text(ctx, block_index, ctx.source_ownership.get(block_index, []))
    if covering:
        # '성명: ______'의 밑줄 위에 얹은 필드 — 번역해도 필드 밑에 밑줄만 놓일 때만 바꾼다.
        # 자리를 옮기면 라벨이 어느 필드의 것인지 알 수 없게 된다.
        label = _FILL_IN_RE.sub("", new)
        width = _metrics_font(block_fontfile, block_fontname).text_length(label, fontsize=base_pt)
        if "\n" in label or width > min(covering.values()):
            result.keep("form_field")
            return None
        ctx.fields_over.setdefault(block_index, set()).update(covering)
    owned_records = ctx.source_ownership.get(block_index, [])
    beside = (owned_records, ctx.field_obstacles(block_index))
    room = _beside_fields(ctx, rect, *beside)
    split = _fields_split_text(ctx, rect, *beside)
    boxes = [box for box in ctx.check_boxes if box.intersects(rect)]
    if not split and _marks_are_boxes(old, owned_records, boxes):
        old, new = _without_box_marks(old), _without_box_marks(new)
    old_lines, new_lines = old, new
    right_limit = rect.x1
    if split and not ctx.page.rotation:
        # 상자마다 제 라벨이 있다 — 글자로 읽은 상자에서도 줄을 나눠 라벨을 원문 자리에 하나씩 놓는다.
        old_lines, new_lines = (_CHECK_MARK_BREAK_RE.sub("\n", text).strip() for text in (old, new))
        # 줄 끝의 라벨은 'No'보다 '아니오'가 길어도 된다 — 옆의 글자·필드·도형은 장애물이 막는다.
        box = ctx.box_of(block_index)
        right_limit = max(
            right_limit, _page_bounds(ctx.page).x1 - _BLOCK_GAP_PT if box is None else box.x1,
        )
    if room != rect and boxes:
        new = new.strip(_CHECK_MARKS) or new
    turn = ctx.page.rotation_matrix if ctx.page.rotation else None
    before_field = beside_input = False      # 스캔의 라벨이 필드 앞에 있는가, 입력란의 옆인가
    if block_index in ctx.raster_blocks:
        shown, shown_room = _shown_rect(rect, turn), _shown_rect(room, turn)
        before_field = shown_room.x1 < shown.x1
        beside_input = (before_field or shown_room.x0 > shown.x0) and any(
            field_rect.intersects(rect) and field_rect not in ctx.check_boxes
            and any(_pixel_text_beside(ctx, shown, _shown_rect(field_rect, turn), turn))
            for field_rect in beside[1]
        )
    if before_field:
        if beside_input and any(_goes_past_blank(text) for text in (old, new)):
            result.keep("form_field")
            return None
        new = _FILL_IN_RE.sub("", new) or new    # 필드 밑의 밑줄은 덮지 않아 스캔에 남아 있다
    if block_type != "title":
        new = _protect_trailing_words(new)
    if block_type == "title":
        # 줄 폭은 화면 폭이다 — 회전 페이지에서 비회전 폭은 화면의 높이다.
        shown = rect * ctx.page.rotation_matrix
        shown.normalize()
        new = _balance_title_text(
            new,
            shown.width,
            base_pt,
            block_fontname,
            block_fontfile,
        )
    if block_type == "title":
        lineheights = _TITLE_LINEHEIGHTS
    elif block_type in {
        "caption", "image_caption", "table_caption",
        "page_footnote", "footnote", "aside_text",
    }:
        lineheights = _CAPTION_LINEHEIGHTS
    else:
        lineheights = _BODY_LINEHEIGHTS
    align_value = str(ob.get("align") or "")
    if (
        not align_value
        and block_type == "title"
        and _TITLE_PREFIX_RE.match(old) is None
        and base_pt >= 15.0
    ):
        # 논문 표제처럼 큰 무번호 제목만 OCR의 누락된 center 정렬을
        # 복원한다. 절/부록 제목은 원 논문 관례대로 왼쪽 정렬한다.
        align_value = "center"
    align = {"center": 1, "right": 2, "justify": 3}.get(align_value, 0)
    bold = bool(ob.get("bold")) or block_type == "title"
    # 줄 구조 판단(시각 줄 수·리스팅 정렬·굵은 접두)에는 블록 줄의 span만 — 줄 밖으로 튀어나와
    # 붙인 기호(edge)는 교체할 때 함께 지우기만 한다.
    line_records = [span for span in owned_records if not span.edge]
    local_source_records = [
        span for span in ctx.source_records
        if _source_span_matches_rect(span, rect)
    ]
    if block_index in ctx.ambiguous_blocks or (
        not line_records and local_source_records
    ):
        result.keep("ambiguous_source")
        result.warnings.append(
            f"p{ctx.pno}: 블록 {block_index + 1} 교체 생략"
            "(안전한 원문 span 없음) — 원문 보존"
        )
        return None
    # 원문 PDF의 실제 baseline 수보다 OCR 줄 수가 많으면 그 줄바꿈은
    # 문단의 줄바꿈이 아니라 가로 배치(표 헤더·행)의 평탄화다.
    # bbox 높이는 원문 줄 수만큼뿐이라 축소로는 절대 들어가지 않는다.
    reflow_text = _reflow_flattened_text(
        old, new, line_records, base_pt,
    )
    # 리스팅·표는 줄 구조와 열 위치 자체가 의미다. 원문 좌표에 줄별로
    # 그대로 조판할 수 있으면 흘려 넣기(리플로우)보다 항상 낫다.
    listing_segments = (
        _listing_segments(old_lines, new_lines, line_records, base_pt, right_limit)
        if reflow_text is not None or split
        else ()
    )
    if split and any(
        segment.text != segment.original and _field_between(ctx, segment.spans, beside[1])
        for segment in listing_segments
    ):
        result.keep("form_field")        # 'Sex: M F'를 이어 찍으면 둘째 상자부터 라벨이 없다
        return None
    listing_dropped = _listing_dropped_lines(old_lines, new_lines, listing_segments)
    if listing_segments:
        listing_avoid = [span.rect for span in ctx.unowned_source]
        listing_avoid.extend(
            span.rect
            for owner, spans in ctx.source_ownership.items()
            if owner != block_index
            for span in spans
        )
        listing_avoid.extend(ctx.image_regions)
        listing_avoid.extend(ctx.field_obstacles(block_index))
        listing_avoid.extend(ctx.drawing_obstacles({block_index}, in_place=True))
        # 줄 단위 조판은 인라인 수식 선을 지우지 않는다 — 예전처럼 모두 피한다.
        listing_avoid.extend(_all_owned_rules(ctx))
        listing_avoid.extend(ctx.raster_obstacles(skip={block_index}))
        listing_avoid.extend(
            target.plan.ink_rect
            for target in targets
            if target.plan.ink_rect is not None
        )
        listing_targets, listing_changed = _plan_listing_lines(
            ctx.page,
            listing_segments,
            block_fontname,
            block_fontfile,
            listing_avoid,
            block_index,
            bold=bold,
        )
        # 모든 줄을 제자리에 넣을 수 있을 때만 여기서 확정한다. 일부만
        # 되면 흘려 넣기가 더 많이 회수할 수 있으므로 flow에 맡기고,
        # 그마저 실패하면 아래 개별 배치에서 줄 단위로 부분 회수한다.
        if listing_changed and len(listing_targets) == listing_changed:
            targets.extend(listing_targets)
            _keep_dropped_listing_lines(ctx, block_index, listing_dropped, result)
            # 바뀌지 않은 줄·정렬 실패 줄은 지워지지 않는다 — 같은 패스의 flow가
            # 바로 장애물로 보게 기록한다(다음 패스까지 미루면 계획을 한 번 더 세운다).
            ctx.residual_spans[block_index] = _unplaced_listing_spans(
                ctx, block_index, listing_targets,
            )
            return None
    if split:
        result.keep("form_field")        # 한 덩어리로 흘리면 라벨이 제 필드를 떠난다
        return None
    if beside_input:
        # 라벨 칸을 넘치는 글은 아래로 자라 다음 줄들을 제 필드에서 밀어낸다 — 줄여서라도 칸에 든다.
        font = (new, base_pt, block_fontname, block_fontfile)
        style = {"max_rect": room, "align": align, "bold": bold}
        if _plan_single_line(ctx.page, room, *font, **style) is None:
            fitted = _plan_shrink_to_fit(
                ctx.page, room, *font, **style, lineheights=lineheights,
                scales=(*_SHRINK_STEPS, *(
                    scale for scale in _LASTRESORT_SHRINK_STEPS
                    if base_pt * scale >= _MIN_BODY_FONT_PT
                )),
            )
            if fitted is None:
                result.keep("form_field")
                return None
            base_pt = fitted.fontsize
    return _FlowCandidate(
        block_index,
        block_type,
        new,
        room,
        base_pt,
        block_fontname,
        block_fontfile,
        align,
        bold,
        lineheights,
        # span bbox가 아니라 baseline 띠로 지운다 — 일반 행간에서 이웃 보존 줄을 지키려고.
        _source_text_rects(ctx.page, rect, owned_records),
        rect,
        None if bold else _leading_bold_prefix(line_records, new),
        reflow_text,
        listing_segments,
        listing_dropped,
        ctx.paint_of(block_index, owned_records),
    )


# 양식 필드와 그 옆 글자 사이에 남길 간격.
_FIELD_GAP_PT = 1.0
_FIELD_RASTER_GAP_PT = 3.0
# 라벨 앞의 체크 상자를 글자로 읽은 것 — 상자가 그대로 남으므로 번역문에는 찍지 않는다.
_CHECK_MARKS = "☐☑☒□■✓✔✗✘ "
_CHECK_MARK_BREAK_RE = re.compile(rf"[{_CHECK_MARKS}\s]*[{_CHECK_MARKS.strip()}\n][{_CHECK_MARKS}\s]*")
_EDGE_MARK_RE = re.compile(
    rf"^ *[{_CHECK_MARKS.strip()}][{_CHECK_MARKS}]*|[{_CHECK_MARKS}]*[{_CHECK_MARKS.strip()}] *$", re.MULTILINE,
)
# 상자·동그라미가 글자 코드로 들어 있는 글꼴(ZapfDingbats·Wingdings) — 'o'가 네모로 찍힌다.
_SYMBOL_FONT_RE = re.compile(r"ding|symbol", re.IGNORECASE)
# 필드가 놓일 자리를 그린 줄 끝의 글자('성명: ______').
_FILL_IN_RE = re.compile(r"\s*(?:_{3,}|[.…·]{3,})\s*$")
# 줄 끝이 아닌 빈칸('______에서 서명함')이나, 빈칸을 빼고 읽은 줄의 떨어진 마침표·붙임표('name is .').
_PAST_BLANK_RE = re.compile(r"_{3,}|[.…·]{4,}|\s[.\-–—]$")


def _is_printed_box(span: _SourceSpan, check_boxes) -> bool:
    """체크 상자·라디오 단추 밑에 글자로 찍힌 상자인가 — 필드의 테두리이므로 라벨과 함께 지우지 않는다."""
    text = span.text.strip()
    return (
        len(text) == 1 and not span.field
        and (not text.isalnum() or _SYMBOL_FONT_RE.search(span.font) is not None)
        and any(box.contains((span.rect.tl + span.rect.br) / 2) for box in check_boxes)
    )


def _goes_past_blank(text: str) -> bool:
    """글이 빈칸에서 끝나지 않고 그 뒤로 이어지는가."""
    return _PAST_BLANK_RE.search(_FILL_IN_RE.sub("", text)) is not None


def _marks_are_boxes(text: str, spans, boxes) -> bool:
    """OCR이 읽은 체크 표시가 모두 블록의 체크 상자(`boxes`)인가 — 페이지에 글자로 찍힌 표시가 섞이지 않았다."""
    marks = set(_CHECK_MARKS.strip())
    return 0 < sum(char in marks for char in text) <= len(boxes) and not any(
        marks & set(span.text)
        or len(span.text.strip()) == 1 and _SYMBOL_FONT_RE.search(span.font)
        for span in spans
    )


def _without_box_marks(text: str) -> str:
    """줄 앞뒤의 체크 표시를 뺀다 — 표시뿐인 줄은 없앤다."""
    lines = ((line, _EDGE_MARK_RE.sub("", line)) for line in text.split("\n"))
    return "\n".join(bare for line, bare in lines if bare or not line) or text


def _field_between(ctx: _PageContext, spans, fields) -> bool:
    """한 줄로 묶인 `spans` 사이에 필드가 놓였는가."""
    matrix = ctx.page.rotation_matrix if ctx.page.rotation else None
    words = [_shown_rect(span.rect, matrix) for span in spans]
    for field_rect in fields:
        shown = _shown_rect(field_rect, matrix)
        middle = (shown.x0 + shown.x1) / 2
        beside = [word for word in words if shown.y0 < (word.y0 + word.y1) / 2 < shown.y1]
        if any(word.x1 <= middle for word in beside) and any(word.x0 >= middle for word in beside):
            return True
    return False


def _fields_split_text(ctx: _PageContext, rect, spans, fields) -> bool:
    """`rect`에 놓인 글(`spans`, 비었으면 픽셀)이 양식 필드에서 앞뒤로 나뉘는가 — 'Married: [ ] Yes [ ] No', 문장 속 빈칸.

    라벨 하나의 옆이나 끝에 놓인 필드는 글을 나누지 않는다.
    """
    fields = [
        field_rect for field_rect in fields
        if rect.contains((field_rect.tl + field_rect.br) / 2)
    ]
    if not fields:
        return False
    matrix = ctx.page.rotation_matrix if ctx.page.rotation else None
    block = _shown_rect(rect, matrix)
    words = [_shown_rect(span.rect, matrix) for span in spans]
    alone = len(fields) == 1
    if words and alone:
        middle = _shown_rect(fields[0], matrix)
        alone = not _union_rect(words).contains((middle.tl + middle.br) / 2)

    def has_text(x0, y0, x1, y1) -> bool:
        """화면의 이 자리에 글자가 있는가."""
        area = ctx.fitz.Rect(x0, y0, x1, y1)
        if area.is_empty:
            return False
        if words:
            return any(area.contains((word.tl + word.br) / 2) for word in words)
        if matrix is not None:
            area = _shown_rect(area, ctx.page.derotation_matrix)
        return ctx.analysis["backdrop"].has_text(area, dots=several)

    several = sum(field_rect.intersects(rect) for field_rect in fields) > 1
    gap = 0.0 if words else _FIELD_RASTER_GAP_PT       # 스캔에 인쇄된 상자의 테두리는 글자가 아니다
    for field_rect in fields:
        shown = _shown_rect(field_rect, matrix)
        left = has_text(block.x0, shown.y0, shown.x0 - gap, shown.y1)
        right = has_text(shown.x1 + gap, shown.y0, block.x1, shown.y1)
        if left and right:
            return True
        if alone:
            continue
        if (left or has_text(block.x0, block.y0, block.x1, shown.y0 - gap)) and (
            right or has_text(block.x0, shown.y1 + gap, block.x1, block.y1)
        ):
            return True
    return False


def _pixel_text_beside(ctx: _PageContext, block, field_rect, matrix) -> tuple[bool, bool]:
    """스캔 블록에서 필드와 같은 높이의 (왼쪽, 오른쪽)에 글자가 있는가 — 두 사각형은 화면 좌표다."""
    def has_text(x0, x1) -> bool:
        area = ctx.fitz.Rect(x0, field_rect.y0, max(x0, x1), field_rect.y1)
        if matrix is not None:
            area = _shown_rect(area, ctx.page.derotation_matrix)
        return ctx.analysis["backdrop"].has_text(area)

    return (
        has_text(block.x0, field_rect.x0 - _FIELD_RASTER_GAP_PT),
        has_text(field_rect.x1 + _FIELD_RASTER_GAP_PT, block.x1),
    )


def _beside_fields(ctx: _PageContext, rect, spans, fields):
    """블록·표 칸에서 원문 글자의 옆·위아래에 걸친 양식 필드(라벨 앞의 체크 상자)를 뺀 자리."""
    matrix = None
    if spans:
        ink = _union_rect(span.rect for span in spans)
        gap = _FIELD_GAP_PT
    else:                                    # 글자가 픽셀이면 화면에서 블록 가운데를 글자로 본다
        matrix = ctx.page.rotation_matrix if ctx.page.rotation else None
        gap = _FIELD_RASTER_GAP_PT
    block = _shown_rect(rect, matrix)
    if not spans:
        middle = (block.tl + block.br) / 2
        ink = ctx.fitz.Rect(middle, middle)

    room = +block
    boxes = [_shown_rect(box, matrix) for box in ctx.check_boxes]
    for field_rect in fields:
        if not field_rect.intersects(rect):
            continue
        field_rect = _shown_rect(field_rect, matrix)
        if not field_rect.intersects(room):
            continue
        center = (field_rect.tl + field_rect.br) / 2
        before, after = center.x <= ink.x0, center.x >= ink.x1
        if not spans and field_rect not in boxes:
            # 밑줄이 입력란보다 길면 블록 가운데는 라벨이 아니다 — 한쪽에만 글자가 있으면 그쪽이 라벨이다.
            left, right = _pixel_text_beside(ctx, block, field_rect, matrix)
            if left != right:
                before, after = right, left
        # 글자가 span이면 원문이 시작하던 자리에 맞춘다.
        if before:
            room.x0 = max(room.x0, field_rect.x1 + gap, ink.x0 if spans else room.x0)
        elif after:
            room.x1 = min(room.x1, field_rect.x0 - gap)
        elif center.y <= ink.y0:
            room.y0 = max(room.y0, field_rect.y1 + gap)
        elif center.y >= ink.y1:
            room.y1 = min(room.y1, field_rect.y0 - gap)
    if room.is_empty or room == block:
        return rect
    return room if matrix is None else _shown_rect(room, ctx.page.derotation_matrix)


def _fields_on_text(ctx: _PageContext, block_index: int, spans) -> dict[int, float]:
    """블록의 이 글자들 일부를 덮은 필드 — {필드 인덱스: 화면에서 라벨이 시작한 곳부터 필드까지의 거리}.

    같은 span의 글자가 필드 뒤로도 이어지면('Amount ____ USD') 라벨이 필드에서 나뉘므로 0이다.
    """
    matrix = ctx.page.rotation_matrix if ctx.page.rotation else None
    out: dict[int, float] = {}
    if not ctx.fields:
        return out
    for span in spans:
        shown = _shown_rect(span.rect, matrix)
        middle = (shown.y0 + shown.y1) / 2
        written, whole = (
            ctx.fitz.get_text_length(text) for text in (_FILL_IN_RE.sub("", span.text), span.text)
        )
        end = shown.x0 + shown.width * written / max(whole, 0.01)      # 줄 끝의 밑줄을 뺀 글자의 끝
        for index, field_rect in enumerate(ctx.fields):
            if index in ctx.fields_over.get(block_index, ()):
                continue
            field_shown = _shown_rect(field_rect, matrix)
            covered = min(shown.x1, field_shown.x1) - max(shown.x0, field_shown.x0)
            if field_shown.y0 < middle < field_shown.y1 and covered > span.size / 2:
                room = 0.0 if end > field_shown.x1 + span.size / 2 else field_shown.x0 - shown.x0
                out[index] = min(room, out.get(index, room))
    return out


def _listing_dropped_lines(old: str, new: str, segments) -> int:
    """번역이 바뀐 OCR 줄 중 세그먼트가 되지 못한(원문 시각 줄에 정렬 실패) 줄 수."""
    if not segments:
        return 0
    old_lines, new_lines = old.splitlines(), new.splitlines()
    if len(old_lines) != len(new_lines):
        return 0
    changed = sum(
        1 for before, after in zip(old_lines, new_lines)
        if after.strip() and after.strip() != before.strip()
    )
    covered = sum(1 for segment in segments if segment.text and segment.text != segment.original)
    return max(0, changed - covered)


def _keep_dropped_listing_lines(
    ctx: "_PageContext", block_index: int, dropped: int, result: PdfExportResult,
) -> None:
    """줄 단위 조판에서 빠진 줄(원문이 그대로 남는다)을 보존 사유로 남긴다."""
    if dropped <= 0:
        return
    result.keep("listing_line_unaligned", dropped)
    result.warnings.append(
        f"p{ctx.pno}: 블록 {block_index + 1}의 {dropped}줄 교체 생략"
        "(원문 줄 위치 정렬 실패) — 그 줄만 원문 보존"
    )


def _unplaced_listing_spans(ctx: "_PageContext", block_index: int, placed) -> list:
    """부분 배치된 리스팅 블록에서 리댁션되지 않고 **남는** 원문 span 사각형."""
    regions = [target.source_rect for target in placed if target.source_rect is not None]
    out = []
    for span in ctx.source_ownership.get(block_index, []):
        area = max(0.01, span.rect.width * span.rect.height)
        if not any(_rect_overlap_area(span.rect, region) >= area * 0.9 for region in regions):
            out.append(span.rect)
    return out


def _partially_redacted_blocks(ctx: "_PageContext", targets) -> set[int]:
    """원문 span 일부만 지워지는 교체 블록(줄 단위 부분 배치).

    계획이 '교체됨'으로 세면 그 블록의 남는 원문 줄이 다른 flow의 장애물에서
    빠진다 — 다음 패스에서 지워진다고 가정하지 않도록 돌려준다.
    """
    listing: dict[int, list] = {}
    for target in targets:
        if (
            target.kind == "listing"
            and target.block_index >= 0
            # 같은 패스에서 이미 남는 줄을 장애물로 세운 블록은 일관적이다.
            and target.block_index not in ctx.residual_spans
        ):
            listing.setdefault(target.block_index, []).append(target)
    return {
        index for index, placed in listing.items()
        if _unplaced_listing_spans(ctx, index, placed)
    }


def _plan_page_targets(ctx: _PageContext, result: PdfExportResult):
    """페이지의 모든 블록에서 (확정 계획, flow 후보, 링크 정상화 대상)을 모은다."""
    targets: list[_Replacement] = []
    flow_candidates: list[_FlowCandidate] = []
    repeated_scheme_link_rects: list[object] = []
    for block_index, (ob, tb) in enumerate(zip(ctx.oblocks, ctx.tblocks)):
        if not isinstance(ob, dict) or not isinstance(tb, dict):
            continue
        block_type = str(tb.get("type") or "")
        # 표는 HTML을 통째로 평문 삽입하지 않고 셀 구조가 원문과 정확히
        # 대응할 때만 셀별로 교체한다. 벡터 선은 redaction 옵션으로 보존된다.
        if block_type == "table":
            targets.extend(_plan_table_block(ctx, block_index, ob, tb, result))
            continue

        if block_type in _PRESERVE_TYPES:
            result.keep(f"preserve_type:{block_type}")
            preserve_kind = "reference" if block_type == "ref_text" else "running_text"
            result.specialist_kept[preserve_kind] = (
                result.specialist_kept.get(preserve_kind, 0) + 1
            )
            if block_type == "ref_text":
                microfixes = _preserved_reference_microfixes(
                    ctx.fitz,
                    ctx.source_ownership.get(block_index, []),
                    ctx.fonts.serif_name,
                    ctx.fonts.serif_ff,
                )
                targets.extend(microfixes)
                repeated_scheme_link_rects.extend(
                    target.source_rect
                    for target in microfixes
                    if target.text in {"http://", "https://"}
                    and target.source_rect is not None
                )
            continue
        # 번역 단계가 "번역하지 않기로 결정"한 블록(코드·CLI 트랜스크립트·식별자
        # 나열). 원문과 번역이 같아 아래 `unchanged`로 떨어지면 번역 결함과
        # 구분되지 않는다 — 의도적 보존으로 따로 집계한다.
        preserved = str(tb.get("preserved") or "")
        if preserved:
            result.keep(f"preserved:{preserved}")
            result.specialist_kept[preserved] = (
                result.specialist_kept.get(preserved, 0) + 1
            )
            continue
        if block_type not in _REPLACEABLE_TYPES:
            if block_type in _SPECIALIST_TYPES:
                result.specialist_kept[block_type] = (
                    result.specialist_kept.get(block_type, 0) + 1
                )
            elif str(tb.get("content") or "").strip() != str(ob.get("content") or "").strip():
                # 모델이 바뀌어 새 라벨이 나와도 번역이 조용히 사라지지 않게 남긴다.
                result.keep(f"preserve_type:{block_type}")
                result.warnings.append(
                    f"p{ctx.pno}: 블록 {block_index + 1}은 모르는 종류({block_type})라 번역하고도 원문 보존"
                )
            continue
        declared_vertical = (tb.get("vertical") or ob.get("vertical")) in _VERTICAL_SKIP
        if declared_vertical or _raster_block_looks_vertical(ctx, block_index, ob):
            result.keep("vertical")
            result.specialist_kept["vertical"] = result.specialist_kept.get("vertical", 0) + 1
            if not declared_vertical and (
                str(tb.get("content") or "").strip() != str(ob.get("content") or "").strip()
            ):
                # 스캔의 세로쓰기는 줄 방향 정보 없이 모양으로만 추정한다 — 번역이 빠진
                # 이유를 리포트에서 알 수 있게 남긴다.
                result.warnings.append(
                    f"p{ctx.pno}: 블록 {block_index + 1}을 세로쓰기로 보고 원문 보존"
                    "(스캔 — 좁고 긴 한 줄 모양으로 추정)"
                )
            continue
        candidate = _plan_text_block(
            ctx, block_index, block_type, ob, tb, targets, result,
        )
        if candidate is not None:
            flow_candidates.append(candidate)
    result.warnings.extend(
        f"p{ctx.pno}: {text.format(result.kept_reasons[reason])}"
        for reason, text in _UNERASABLE_WARNINGS.items() if reason in result.kept_reasons
    )
    return targets, flow_candidates, repeated_scheme_link_rects


class _DisplaySpace:
    """회전 페이지의 flow 계획을 표시(화면) 공간에서 한다.

    flow 계획(`_flow_components`·`_plan_flow_group`)은 '아래로 자란다'·'같은 단'을
    비회전 y·x축으로 계산한다. /Rotate 90·270 페이지에서 비회전 y는 화면의 가로라,
    번역 문단이 아래로 자라지 않고 옆 여백·옆 단으로 밀리고 쓸데없이 줄었다(감사
    pdf-5). 그래서 화면 크기와 같은 회전 없는 임시 페이지에서 표시 공간 좌표로
    계획하고, 결과의 사각형·원점만 비회전 좌표로 되돌린다.

    PyMuPDF textbox의 줄바꿈은 rotate=90·270이면 상자의 높이를 줄 폭으로, 폭을 쓸 수
    있는 높이로 쓴다 — 표시 공간 상자를 rotate=0으로 시험한 결과와 그 상자를 되돌린
    비회전 상자를 rotate=page.rotation으로 넣은 결과의 줄바꿈·남는 공간이 같다. 한 줄
    경로(`_plan_single_line`)는 원래부터 표시 공간에서 원점을 계산해 되돌린다.
    """

    def __init__(self, fitz, page) -> None:
        self.to_display = page.rotation_matrix
        self.to_page = page.derotation_matrix
        self._doc = fitz.open()
        self.page = self._doc.new_page(width=page.rect.width, height=page.rect.height)

    @classmethod
    def for_page(cls, fitz, page) -> "_DisplaySpace | None":
        return cls(fitz, page) if page.rotation % 360 else None

    def close(self) -> None:
        self._doc.close()

    def shown(self, rect):
        out = rect * self.to_display
        out.normalize()
        return out

    def unshown(self, rect):
        out = rect * self.to_page
        out.normalize()
        return out

    def unshown_point(self, x: float, y: float) -> tuple[float, float]:
        matrix = self.to_page
        return (
            float(x * matrix.a + y * matrix.c + matrix.e),
            float(x * matrix.b + y * matrix.d + matrix.f),
        )

    def candidate(self, candidate: _FlowCandidate) -> _FlowCandidate:
        # 배치 기하만 옮긴다 — 지울 원문(source_rect·redact_rects)은 비회전 좌표 그대로다.
        return replace(candidate, rect=self.shown(candidate.rect))

    def replacement(self, target: _Replacement) -> _Replacement:
        plan = target.plan
        return replace(target, plan=replace(
            plan,
            rect=self.unshown(plan.rect),
            ink_rect=None if plan.ink_rect is None else self.unshown(plan.ink_rect),
            origin=None if plan.origin is None else self.unshown_point(*plan.origin),
            first_origin=(
                None if plan.first_origin is None else self.unshown_point(*plan.first_origin)
            ),
            rich_runs=tuple(
                (*self.unshown_point(x, y), text, prefix)
                for x, y, text, prefix in plan.rich_runs
            ),
        ))


def _shown_flow_components(
    space: _DisplaySpace | None, candidates: list[_FlowCandidate], zone_of,
):
    """`_flow_components`를 화면 기준으로 — 같은 단·위아래 이웃은 화면에서 정한다.

    한 흐름은 같은 구역(`zone_of(블록 인덱스)`)의 블록끼리만 이룬다 — 흐름은 장애물과 자랄 수
    있는 범위를 함께 쓴다.
    """
    shown = (
        candidates if space is None else [space.candidate(candidate) for candidate in candidates]
    )
    original = {id(item): candidate for item, candidate in zip(shown, candidates)}
    by_zone: dict = {}
    for item in shown:
        by_zone.setdefault(zone_of(item.block_index), []).append(item)
    components = [component for items in by_zone.values() for component in _flow_components(items)]
    components.sort(key=lambda component: (component[0].rect.y0, component[0].rect.x0))
    return [[original[id(item)] for item in component] for component in components]


def _shown_flow_group(
    page, space: _DisplaySpace | None, candidates: list[_FlowCandidate],
    fixed_rects: list, *, decorative_rects=None, bounds=None, **kwargs,
) -> list[_Replacement] | None:
    """`_plan_flow_group`을 화면 기준으로 — 회전 페이지면 표시 공간 임시 페이지에서 계획한다."""
    if space is None:
        return _plan_flow_group(
            page, candidates, fixed_rects, decorative_rects=decorative_rects, bounds=bounds,
            **kwargs,
        )
    planned = _plan_flow_group(
        space.page,
        [space.candidate(candidate) for candidate in candidates],
        [space.shown(rect) for rect in fixed_rects if rect is not None],
        decorative_rects=[space.shown(rect) for rect in decorative_rects or () if rect is not None],
        bounds=None if bounds is None else space.shown(bounds),
        **kwargs,
    )
    return None if planned is None else [space.replacement(target) for target in planned]


def _plan_flow_targets(
    ctx: _PageContext, flow_candidates: list[_FlowCandidate],
    targets: list[_Replacement], result: PdfExportResult,
) -> None:
    """같은 단의 인접 본문을 원자적으로 reflow하고, 실패하면 단계적으로 회수한다.

    회전 페이지는 화면(표시 공간) 기준으로 계획한다(`_DisplaySpace`).
    """
    space = _DisplaySpace.for_page(ctx.fitz, ctx.page) if flow_candidates else None
    try:
        _plan_flow_components(ctx, flow_candidates, targets, result, space)
    finally:
        if space is not None:
            space.close()


def _plan_flow_components(
    ctx: _PageContext, flow_candidates: list[_FlowCandidate],
    targets: list[_Replacement], result: PdfExportResult, space: _DisplaySpace | None,
) -> None:
    # 일반 텍스트는 페이지에서 모두 수집한 뒤 같은 단의 인접 블록을
    # 원자적으로 reflow한다. 이 단계 전에는 어떤 원문도 redaction하지 않는다.
    for component in _shown_flow_components(space, flow_candidates, ctx.flow_zone):
        component_indices = {candidate.block_index for candidate in component}
        fixed_rects = [span.rect for span in ctx.unowned_source]
        # 이번 패스에서 지워질 블록의 원문은 장애물이 아니다 — 남을 블록만 센다.
        fixed_rects.extend(ctx.obstacle_spans(exclude=component_indices))
        fixed_rects.extend(ctx.image_regions)
        fixed_rects.extend(ctx.field_obstacles(component[0].block_index))
        fixed_rects.extend(
            target.plan.ink_rect
            for target in targets
            if target.plan.ink_rect is not None
        )
        # 벡터 도형 장애물은 따로 넘긴다 — flow가 블록 안쪽 전폭 장식 띠를 뺄 때
        # 남는 원문 span까지 함께 빼면 번역이 보존 원문 위에 겹쳐 찍힌다.
        decorative = ctx.drawing_obstacles(component_indices)
        bounds = ctx.box_of(component[0].block_index)
        # 가로 평탄화 블록은 OCR 줄바꿈을 그대로 조판하면 구조적으로
        # 들어갈 수 없다. 원문의 시각적 줄 수로 되돌린 대안을 함께 시도한다.
        variants = [component]
        if any(candidate.reflow_text for candidate in component):
            variants.append([
                replace(candidate, text=candidate.reflow_text)
                if candidate.reflow_text
                else candidate
                for candidate in component
            ])
        planned = None
        for variant in variants:
            planned = _shown_flow_group(
                ctx.page, space, variant, fixed_rects, decorative_rects=decorative,
                bounds=bounds,
            )
            if planned is not None:
                break
        if planned is None:
            # 최후 수단: 한 블록이 안 들어간다고 같은 단의 나머지 문단까지
            # 원문으로 되돌리면 사용자에게는 문단 대여섯 개가 통째로
            # 미번역으로 보인다. 위에서 아래로 개별 배치해 들어가는 만큼만
            # 회수하고, 아직 계획하지 않은 이웃의 원문은 보존될 수 있으므로
            # 장애물로 예약해 번역문이 그 위에 겹치지 않게 한다.
            planned = []
            # 아직 배치되지 않은 형제의 원문은 남을 수 있으므로 장애물로 예약한다.
            # 앞쪽(이미 실패한) 형제도 반드시 포함해야 한다 — 빼면 그 자리를 빈
            # 공간으로 보고 번역문을 최대 48pt 위로 끌어올려 지워지지 않은 영문
            # 위에 찍는다(실측: p2 "Main Contributions" 100% 피복, p8 5줄 겹침).
            pending = {candidate.block_index for candidate in component}
            # 줄 단위로 일부만 들어간 형제의 남는 원문 줄. pending에서 빠져도 그 줄은
            # 지워지지 않으므로, 뒤 형제가 그 위로 당겨지지 않게 계속 장애물로 둔다.
            residual: list = []
            for candidate in component:
                decorative = ctx.drawing_obstacles({candidate.block_index})
                obstacles = list(fixed_rects)
                obstacles.extend(residual)
                obstacles.extend(
                    target.plan.ink_rect
                    for target in planned
                    if target.plan.ink_rect is not None
                )
                obstacles.extend(
                    span.rect
                    for other in pending
                    if other != candidate.block_index
                    for span in ctx.source_ownership.get(other, [])
                )
                # 래스터 원문 형제는 span이 없다 — 남을 수 있는 블록 영역을 예약한다.
                obstacles.extend(ctx.raster_obstacles(
                    frozenset(ctx.raster_blocks) - (pending - {candidate.block_index}),
                ))
                single = None
                for text in (candidate.text, candidate.reflow_text):
                    if text is None:
                        continue
                    single = _shown_flow_group(
                        ctx.page, space, [replace(candidate, text=text)], obstacles,
                        decorative_rects=decorative, bounds=bounds,
                    )
                    if single:
                        break
                if single:
                    planned.extend(single)
                    pending.discard(candidate.block_index)
                    continue
                # 흘려 넣기가 전부 실패해도 리스팅·표는 줄 단위로는 제자리에
                # 들어간다. 폭이 모자란 줄만 원문으로 남기고 나머지를 회수한다.
                listing_targets, listing_changed = _plan_listing_lines(
                    ctx.page,
                    candidate.listing_segments,
                    candidate.fontname,
                    candidate.fontfile,
                    obstacles
                    + ctx.drawing_obstacles({candidate.block_index}, in_place=True)
                    + _all_owned_rules(ctx),
                    candidate.block_index,
                    bold=candidate.bold,
                )
                if listing_targets:
                    planned.extend(listing_targets)
                    pending.discard(candidate.block_index)
                    missing = listing_changed - len(listing_targets)
                    if missing:
                        result.keep("listing_line_no_fit", missing)
                        result.warnings.append(
                            f"p{ctx.pno}: 블록 {candidate.block_index + 1}의 "
                            f"{missing}줄 교체 생략(줄 폭 부족) — 그 줄만 원문 보존"
                        )
                    _keep_dropped_listing_lines(
                        ctx, candidate.block_index, candidate.listing_dropped, result,
                    )
                    residual.extend(_unplaced_listing_spans(
                        ctx, candidate.block_index, listing_targets,
                    ))
                    continue
                # 최후 수단: 가독성 하한 아래로 축소해서라도 놓는다. 여기서
                # 포기하면 번역 면에 영문 원문이 그대로 남고, 그건 사용자가
                # 금지한 상태다(미번역·원문 혼재). 계층이 무너지는 편이 낫다.
                for text in (candidate.text, candidate.reflow_text):
                    if text is None:
                        continue
                    single = _shown_flow_group(
                        ctx.page, space, [replace(candidate, text=text)], obstacles,
                        scales=_LASTRESORT_SHRINK_STEPS,
                        min_pt=_LASTRESORT_MIN_FONT_PT,
                        decorative_rects=decorative, bounds=bounds,
                    )
                    if single:
                        break
                if single:
                    planned.extend(single)
                    pending.discard(candidate.block_index)
                    smallest = min(t.plan.fontsize for t in single)
                    result.warnings.append(
                        f"p{ctx.pno}: 블록 {candidate.block_index + 1} 축소 배치"
                        f"({smallest:.1f}pt) — 원문을 남기지 않으려 가독성 하한 아래로 조판"
                    )
                    continue
                flattened = candidate.reflow_text is not None
                result.keep("flattened_no_fit" if flattened else "no_fit")
                reason = (
                    "가로 평탄화 블록 — 리플로우 실패"
                    if flattened
                    else "공간 부족"
                )
                result.warnings.append(
                    f"p{ctx.pno}: 블록 {candidate.block_index + 1} 교체 생략"
                    f"({reason}) — 원문 보존"
                )
        targets.extend(planned)


def _normalize_repeated_scheme_links(page, source_rects: list[object]) -> None:
    """미세 교정한 중복 URL의 클릭 annotation도 같은 정상 URI로 맞춘다."""
    fitz = quiet_fitz()
    if not source_rects:
        return
    links = page.get_links()
    matched_uris: set[str] = set()
    for link in links:
        uri = str(link.get("uri") or "")
        match = re.match(r"^(https?://)(?:\1)+(.*)$", uri, re.IGNORECASE)
        if link.get("kind") != fitz.LINK_URI or match is None:
            continue
        raw_rect = link.get("from")
        if raw_rect is None:
            continue
        try:
            link_rect = fitz.Rect(raw_rect)
        except Exception:  # noqa: BLE001 — 손상 annotation은 건너뛴다
            continue
        if not any(_rect_overlap_area(link_rect, rect) > 0.01 for rect in source_rects):
            continue
        matched_uris.add(uri)
    for link in links:
        uri = str(link.get("uri") or "")
        if uri not in matched_uris:
            continue
        match = re.match(r"^(https?://)(?:\1)+(.*)$", uri, re.IGNORECASE)
        if match is None:
            continue
        normalized = match.group(1) + match.group(2)
        updated = dict(link)
        updated["uri"] = normalized
        page.update_link(updated)


def _hide_visible_link_borders(page) -> None:
    """URI 동작은 보존하고 논문 본문 위의 유색 annotation 테두리만 숨긴다.

    get_links()는 링크마다 쪽의 annotation 전체를 다시 읽어 링크 수의 제곱으로 느려진다
    (쪽마다 5,000개인 4쪽에서 39초 → 2초)."""
    doc = page.parent
    for xref, _gen in _page_annot_refs(quiet_fitz(), doc, page):
        try:
            if (
                doc.xref_get_key(xref, "Subtype") != ("name", "/Link")
                or doc.xref_get_key(xref, "A/S") != ("name", "/URI")
            ):
                continue
            # PDF 기본 border width 1은 Semantic Scholar 링크처럼 본문 두 행을
            # 청록색 상자로 둘러싼다. Border와 우선순위가 높은 BS를 모두 0으로
            # 만들고 기존 appearance를 제거해도 URI와 클릭 영역은 그대로다.
            doc.xref_set_key(xref, "Border", "[0 0 0]")
            doc.xref_set_key(xref, "BS", "<< /W 0 >>")
            doc.xref_set_key(xref, "AP", "null")
        except (RuntimeError, ValueError, TypeError):
            logger.warning("PDF 링크 테두리를 숨기지 못했습니다: xref=%s", xref)


# ── 리댁션이 걷어낸 링크 되살리기 ────────────────────────────────────────────────
# MuPDF 리댁션은 지우는 영역과 겹친 링크 annotation을 페이지 /Annots에서 뺀다(객체는 남는다).
# 그래서 번역으로 바꾼 블록 위의 인용·절·URL·이메일 링크가 사라졌다(실측 25쪽 논문: 원본 링크
# 167개 중 17개만 남음). 같은 annotation 객체를 다시 달아 목적지·동작·테두리가 원본 그대로다.
# 인용 번호·URL·이메일·그림·표·절 참조는 번역 때 마스킹돼 원문 그대로 복원되므로, 링크 아래
# 원문이 그 블록의 번역문에 같은 수만큼 다시 나오면 클릭 영역을 그 글자로 옮긴다(같은 25쪽:
# 147개 중 135개). 못 찾거나 모호하면(번역된 '정리 1'의 '1'처럼) 원래 자리에 둔다 — 번역문은
# 같은 블록 영역에 들어가므로 링크가 없어지는 것보다 낫다. 능동 콘텐츠 정리(strip_active_content)
# 는 그 뒤 xref 전체를 훑으므로 되단 링크의 위험한 동작도 똑같이 지운다.
_PDF_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)")
# 링크 원문 끝의 구두점 — 'Section 4.1,'의 쉼표는 번역문에서 조사·다른 구두점으로 바뀐다
_ANCHOR_TRAILING_PUNCT = ",.;:"
# 링크 바로 앞의 '단어 + 사이 공백' — 'Section 4.1'은 'Section ', '[5,'는 '['
_ANCHOR_PREFIX_RE = re.compile(r"(\S+\s*)$")


@dataclass(frozen=True)
class _PageLink:
    """리댁션 전 페이지의 링크 annotation 하나."""

    xref: int
    gen: int
    rect: object      # 비회전 페이지 좌표 — get_text·리댁션 사각형과 같은 공간
    anchor: str = ""  # 그 영역 아래 원문(공백 정규화, 끝 구두점 제외) — 새 자리를 찾는 열쇠
    prefix: str = ""  # 같은 줄에서 바로 앞 단어 — 번호만 링크인 참조('Section 4.1')용


def _page_annots(fitz, doc, page, *, create: bool = False):
    """페이지 /Annots 배열(MuPDF 객체 — 간접 참조여도 그대로 쓴다), 없으면 None(create면 새로 단다).

    문자열로 풀어 다시 쓰지 않는다 — 배열 안의 직접(인라인) annotation 사전이 사라지고 그 사전의
    /P 같은 참조가 annotation으로 끼어들었다(리뷰)."""
    mu = fitz.mupdf
    pdoc = mu.pdf_document_from_fz_document(doc.this)
    page_obj = mu.pdf_load_object(pdoc, page.xref)
    annots = mu.pdf_dict_gets(page_obj, "Annots")
    if mu.pdf_is_array(annots):
        return mu, pdoc, annots
    if not create:
        return mu, pdoc, None
    annots = mu.pdf_new_array(pdoc, 4)
    mu.pdf_dict_puts(page_obj, "Annots", annots)
    return mu, pdoc, annots


def _page_annot_refs(fitz, doc, page) -> list[tuple[int, int]]:
    """페이지 /Annots의 간접 참조 (xref, 세대) 목록 — 직접 사전 항목은 건너뛴다."""
    mu, _pdoc, annots = _page_annots(fitz, doc, page)
    if annots is None:
        return []
    refs = []
    for index in range(mu.pdf_array_len(annots)):
        item = mu.pdf_array_get(annots, index)
        if mu.pdf_is_indirect(item):
            refs.append((mu.pdf_to_num(item), mu.pdf_to_gen(item)))
    return refs


def _link_annot_rect(fitz, doc, page, xref: int):
    """링크 annotation의 /Rect를 비회전 페이지 좌표로 — 링크가 아니거나 못 읽으면 None.

    get_links()의 'from'은 회전한 쪽(/Rotate 90·180·270)에서 화면 좌표라 get_text(비회전)와
    어긋난다. /Rect를 직접 읽어 transformation_matrix로 옮기면 같은 공간이 된다(insert_link가
    'from'을 /Rect로 바꿀 때 쓰는 변환의 역)."""
    try:
        if doc.xref_get_key(xref, "Subtype") != ("name", "/Link"):
            return None
        kind, value = doc.xref_get_key(xref, "Rect")
    except Exception:  # noqa: BLE001 — 지워졌거나 손상된 객체
        return None
    numbers = _PDF_NUMBER_RE.findall(value) if kind == "array" else []
    if len(numbers) != 4:
        return None
    rect = fitz.Rect(*(float(n) for n in numbers)) * page.transformation_matrix
    rect.normalize()
    return None if rect.is_empty else rect


def _target_redaction_rects(target) -> tuple:
    return target.redact_rects or (
        target.redact_rect if target.redact_rect is not None else target.plan.rect,
    )


def _link_text_lines(fitz, page) -> list[tuple[object, bool, str, list[tuple[float, ...]]]]:
    """[(줄 사각형, 가로줄인가, 줄 글자열, 글자별 bbox)] — rawdict 한 번(쪽당 수 ms).

    링크마다 get_textbox를 부르면 매번 페이지 전체 글자를 다시 훑어 25쪽 논문에서 1.4 s가
    더 들었다."""
    try:
        raw = page.get_text("rawdict", flags=(
            fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_PRESERVE_LIGATURES | fitz.TEXT_MEDIABOX_CLIP
        ))
    except Exception:  # noqa: BLE001 — 글자를 못 읽으면 링크는 원래 자리에 되단다
        return []
    out = []
    for block in raw.get("blocks", ()):
        for line in block.get("lines", ()):
            bbox = line.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            chars = [
                (str(c.get("c") or " ")[:1] or " ", tuple(c["bbox"]))
                for span in line.get("spans", ()) for c in span.get("chars", ())
                if c.get("bbox") and len(c["bbox"]) == 4
            ]
            direction = line.get("dir") or (1.0, 0.0)
            out.append((
                fitz.Rect(bbox),
                abs(direction[1]) < 1e-3 and direction[0] > 0,
                "".join(c for c, _box in chars),
                [box for _c, box in chars],
            ))
    return out


def _link_anchor(lines, rect) -> tuple[str, str]:
    """링크 사각형 안 글자(중심 기준)와, 가로줄이면 같은 줄에서 바로 앞 단어."""
    parts: list[str] = []
    prefix = ""
    for line_rect, horizontal, text, boxes in lines:
        if not line_rect.intersects(rect):
            continue
        centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
        inside = "".join(
            c for c, (x, y) in zip(text, centers)
            if rect.x0 <= x <= rect.x1 and rect.y0 <= y <= rect.y1
        )
        if not inside.strip():
            continue
        parts.append(inside)
        if horizontal and not prefix:
            before = "".join(
                c for c, (x, y) in zip(text, centers) if x < rect.x0 and rect.y0 <= y <= rect.y1
            )
            match = _ANCHOR_PREFIX_RE.search(before)
            prefix = re.sub(r"\s+", " ", match.group(1)) if match else ""
    anchor = " ".join(" ".join(parts).split())
    return (anchor.rstrip(_ANCHOR_TRAILING_PUNCT) or anchor), prefix


def _snapshot_page_links(fitz, page, targets) -> list[_PageLink]:
    """리댁션 전에 페이지의 링크 annotation과, 지워질 링크는 그 아래 원문을 적어 둔다.

    원문은 이번에 지울 블록(targets의 리댁션 사각형)과 겹친 링크만 읽는다."""
    doc = page.parent
    links: list[_PageLink] = []
    for xref, gen in _page_annot_refs(fitz, doc, page):
        rect = _link_annot_rect(fitz, doc, page, xref)
        if rect is not None:
            links.append(_PageLink(xref, gen, rect))
    doomed = [
        index for index, link in enumerate(links)
        if any(
            _rect_overlap_area(link.rect, rect) > 0
            for target in targets for rect in _target_redaction_rects(target)
        )
    ]
    if doomed:
        lines = _link_text_lines(fitz, page)
        for index in doomed:
            anchor, prefix = _link_anchor(lines, links[index].rect)
            links[index] = replace(links[index], anchor=anchor, prefix=prefix)
    return links


def _anchor_pattern(text: str) -> str:
    """원문 조각의 정규식 — 공백은 공백 여럿과, 숫자로 시작·끝나면 이웃 숫자 없이만 맞는다
    ('5'가 '52'·'15'의 일부로, '[5'가 '[53'의 일부로 잡히지 않게)."""
    body = r"\s+".join(re.escape(part) for part in text.split())
    if text[:1].isdigit():
        body = r"(?<!\d)" + body
    if text[-1:].isdigit():
        body += r"(?!\d)"
    return body


def _anchor_hits(fitz, lines, anchor: str, clip, prefix: str = "") -> list:
    """번역문 줄들에서 원문 조각(anchor)이 나온 자리 — 글자 중심이 clip 안인 것만.

    prefix를 주면 'prefix+anchor'로 찾고 그중 anchor 부분의 사각형을 돌려준다."""
    pattern = re.compile(
        (re.escape(prefix.rstrip()) + (r"\s+" if prefix != prefix.rstrip() else "") if prefix else "")
        + "(" + _anchor_pattern(anchor) + ")"
    )
    hits = []
    for line_rect, _horizontal, text, boxes in lines:
        if not line_rect.intersects(clip):
            continue
        for match in pattern.finditer(text):
            span = boxes[match.start(1):match.end(1)]
            if not span:
                continue
            hit = fitz.Rect(
                min(b[0] for b in span), min(b[1] for b in span),
                max(b[2] for b in span), max(b[3] for b in span),
            )
            if clip.contains(fitz.Point((hit.x0 + hit.x1) / 2, (hit.y0 + hit.y1) / 2)):
                hits.append(hit)
    return hits


def _relocated_link_rects(fitz, page, lost: list[_PageLink], targets) -> dict[int, object]:
    """되달 링크 중 원문이 그 블록의 번역문에 같은 수만큼 다시 나오는 것의 새 자리 {xref: Rect}.

    링크마다 그 링크를 지운 교체 블록(리댁션 사각형이 겹친 블록)이 정확히 하나일 때만 옮긴다.
    (블록, 원문, 같은 줄의 바로 앞 단어)로 묶어 먼저 앞 단어까지 붙여('Section 4.1'·'[5') 찾고,
    못 찾으면 그 블록에서 그 원문의 링크가 모두 같은 앞 단어일 때만 원문만으로 다시 찾는다 — 앞
    단어가 다른 링크('Figure 3'·'Section 3')를 순서로 짝지으면 번역이 순서를 바꿀 때 목적지가
    뒤바뀐다(리뷰). 한 묶음 안에서는 원문과 번역문에서 같은 순서로 짝짓는다."""
    groups: dict[tuple[int, str, str], list[_PageLink]] = {}
    for link in lost:
        if not link.anchor:
            continue
        owners = [
            index for index, target in enumerate(targets)
            if any(_rect_overlap_area(link.rect, rect) > 0 for rect in _target_redaction_rects(target))
        ]
        if len(owners) == 1:
            groups.setdefault((owners[0], link.anchor, link.prefix), []).append(link)
    if not groups:
        return {}
    prefix_groups: dict[tuple[int, str], int] = {}
    for index, anchor, _prefix in groups:
        prefix_groups[(index, anchor)] = prefix_groups.get((index, anchor), 0) + 1
    lines = _link_text_lines(fitz, page)
    moved: dict[int, object] = {}
    for (index, anchor, prefix), group in groups.items():
        clip = targets[index].plan.rect
        hits = _anchor_hits(fitz, lines, anchor, clip, prefix) if prefix else []
        if len(hits) != len(group) and prefix_groups[(index, anchor)] == 1:
            hits = _anchor_hits(fitz, lines, anchor, clip)
        if len(hits) != len(group):
            continue
        for link, hit in zip(
            sorted(group, key=lambda link: _reading_key(link.rect)), sorted(hits, key=_reading_key),
        ):
            moved[link.xref] = hit
    return moved


def _reading_key(rect) -> tuple[float, float]:
    return (round(rect.y0, 1), rect.x0)


def _restore_redacted_links(fitz, page, links: list[_PageLink], targets) -> int:
    """리댁션이 /Annots에서 뺀 링크 annotation을 다시 단다 — 되단 수."""
    if not links:
        return 0
    doc = page.parent
    attached = {xref for xref, _gen in _page_annot_refs(fitz, doc, page)}
    lost = [
        link for link in links
        if link.xref not in attached and _link_annot_rect(fitz, doc, page, link.xref) is not None
    ]
    if not lost:
        return 0
    moved = _relocated_link_rects(fitz, page, lost, targets)
    to_pdf = ~page.transformation_matrix
    for link in lost:
        hit = moved.get(link.xref)
        if hit is None:
            continue
        rect = hit * to_pdf
        rect.normalize()
        doc.xref_set_key(link.xref, "Rect", f"[{rect.x0:g} {rect.y0:g} {rect.x1:g} {rect.y1:g}]")
        # 옛 자리의 QuadPoints가 남으면 그것을 따르는 뷰어에서는 클릭 영역이 원래 자리다
        if doc.xref_get_key(link.xref, "QuadPoints")[0] != "null":
            doc.xref_set_key(link.xref, "QuadPoints", "null")
    mu, pdoc, annots = _page_annots(fitz, doc, page, create=True)
    for link in lost:
        mu.pdf_array_push(annots, mu.pdf_new_indirect(pdoc, link.xref, link.gen))
    return len(lost)


def _redact_in_chunks(page, rects, chunk: int = _REDACT_CHUNK, **apply_kwargs) -> None:
    """리댁션을 나눠 건다 — PyMuPDF의 annot 이름 부여가 페이지당 2차이기 때문.

    `page.add_redact_annot`는 삽입할 때마다 `JM_add_annot_id`가 페이지의 **기존
    annot을 전수 순회**해 `/NM`이 겹치지 않는지 본다. 그래서 한 페이지에 N개를
    쌓으면 비용이 N²로 큰다(실측: annot당 0.245ms@N=100 → 2.773ms@N=1000).
    실제 문서는 페이지당 최대 547개, 문서 전체 4,190개였다.

    `apply_redactions`가 지운 annot을 페이지에서 걷어내므로, 끊어서 add→apply를
    반복하면 순회 대상이 매번 chunk 크기로 리셋된다. 지우는 사각형 집합과 순서는
    같으므로 결과 문서는 달라지지 않는다(실측: 6.14s → 1.83s, 리포트·추출 텍스트
    동일). 빈 목록이면 apply_redactions를 아예 부르지 않는다 — 호출자는 지금
    targets가 빈 페이지에서 먼저 빠져나가지만, 여기서도 지울 게 없으면 페이지를
    건드리지 않는 편이 안전하다.
    """
    for start in range(0, len(rects), chunk):
        batch = rects[start:start + chunk]
        if not batch:
            continue
        for rect in batch:
            page.add_redact_annot(rect)
        page.apply_redactions(**apply_kwargs)


def _apply_page_redactions(
    fitz, page, targets, raster_rects, raster_covers=(), rule_rects=(), raster_blocks=frozenset(),
) -> None:
    """원문 텍스트(그리고 이모지의 이미지 절반)만 지운다 — 그래픽은 보존.

    `raster_covers`는 `(영역, 바탕색)` 목록이다. 원문이 스캔 픽셀인 교체 블록의
    영역을 바탕색으로 덮는다 — 텍스트 리댁션으로는 지울 수 없는 원문이다.
    `rule_rects`는 교체한 블록이 소유한 인라인 수식 선(`_PageVisuals.inline_rules`)이다.
    `raster_blocks`는 원문이 이미지 픽셀인 블록이다 — 그 안의 작은 이미지는 이모지가 아니라
    스캔 조각이고, 원문은 어차피 덮으므로 지우지 않는다.
    """
    # 2) 원문 텍스트 리댁션 (이미지·그래픽 보존) — 삽입 전에 일괄 적용
    source_rects = []
    text_rects = []
    for target in targets:
        # 삽입 bbox가 아래 빈 공간으로 커져도 실제 원문 bbox만 지운다.
        # 확장 사각형 전체를 리댁션하면 인접한 원문 글리프가 함께 사라질 수 있다.
        # 링크 되살리기(_snapshot_page_links)도 같은 사각형으로 지워질 링크를 고른다.
        target_redactions = _target_redaction_rects(target)
        text_rects.extend(target_redactions)
        if target.block_index in raster_blocks:
            continue
        source_rects.append((
            +(
                target.source_rect
                if target.source_rect is not None
                else target_redactions[0]
            ),
            # 이모지는 글자 한 칸 크기다. 블록 폰트의 2배를 넘는 인스턴스는
            # 인라인 그림·로고·아이콘이므로 제거 대상에서 뺀다.
            max(2.0 * target.plan.fontsize, 20.0),
        ))
    # 텍스트만 제거한다. graphics 기본값(REMOVE_IF_COVERED)을 그대로 두면
    # 블록 안의 밑줄·도형·차트 선까지 사라져 "레이아웃 보존"을 위반한다.
    _redact_in_chunks(
        page, text_rects,
        images=fitz.PDF_REDACT_IMAGE_NONE,
        graphics=fitz.PDF_REDACT_LINE_ART_NONE,
        text=fitz.PDF_REDACT_TEXT_REMOVE,
    )
    # 2b) 이모지의 '이미지 절반' 제거. macOS Quartz 산출 PDF는 컬러
    # 이모지를 (보이지 않는 텍스트 글리프 + 이미지 XObject) 이중으로
    # 기록해 텍스트 리댁션만으로는 이미지가 번역문 위에 남는다. 교체
    # 사각형에 완전히 포함된 소형(25% 이하) 인스턴스만 별도 pass로
    # 지운다 — 부분 겹침 rect에 IMAGE_REMOVE를 쓰면 걸친 그림에 흰
    # 구멍이 나므로 절대 블록 rect 전체로 걸지 않는다. 면적비만으로는
    # 넓은 블록 안의 100pt 인라인 그림도 걸리므로 '글자 한 칸 크기의
    # 정사각형'이라는 이모지 고유 성질을 절대 크기·종횡비로 함께 건다.
    emoji_boxes = []
    for bbox in raster_rects:
        area = bbox.width * bbox.height
        for rr, size_limit in source_rects:
            # Quartz 반올림으로 이미지가 글리프 상자를 1pt 미만 벗어나는
            # 경우가 있어 1pt 허용 오차로 '완전 포함'을 판정한다.
            if (
                bbox.x0 >= rr.x0 - 1.0
                and bbox.y0 >= rr.y0 - 1.0
                and bbox.x1 <= rr.x1 + 1.0
                and bbox.y1 <= rr.y1 + 1.0
                and 0 < area <= rr.width * rr.height * 0.25
                and max(bbox.width, bbox.height) <= size_limit
                and 0.5 <= bbox.width / max(bbox.height, 0.01) <= 2.0
            ):
                emoji_boxes.append(bbox)
                break
    if emoji_boxes:
        _redact_in_chunks(
            page, emoji_boxes,
            images=fitz.PDF_REDACT_IMAGE_REMOVE,
            graphics=fitz.PDF_REDACT_LINE_ART_NONE,
            text=fitz.PDF_REDACT_TEXT_NONE,
        )
    # 2b') 교체한 블록의 인라인 수식 선(분수선·근호 윗선). 글리프가 아니라 선이라 위
    # 텍스트 리댁션으로는 남는다. 선 자신의 사각형으로만 걸어(REMOVE_IF_COVERED) 그 선
    # 말고는 아무 도형도 덮이지 않게 하고, 채움은 끈다(바탕이 흰색이 아닐 수 있다).
    rules = list(rule_rects)
    for start in range(0, len(rules), _REDACT_CHUNK):
        for rect in rules[start:start + _REDACT_CHUNK]:
            page.add_redact_annot(rect, fill=False)
        page.apply_redactions(
            images=fitz.PDF_REDACT_IMAGE_NONE,
            graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
            text=fitz.PDF_REDACT_TEXT_NONE,
        )
    # 2c) 스캔 픽셀 덮기. 리댁션의 채움(fill)은 적용 시 페이지 내용 맨 위에 그려지고,
    # 번역문은 그 뒤에 삽입되므로 '바탕색 사각형 위 한국어'가 된다. 이미지 객체와
    # 다른 영역의 픽셀은 그대로다. PDF_REDACT_IMAGE_PIXELS로 실제 픽셀까지 지우지
    # 않는 이유: 화면 결과는 같은데 MuPDF가 이미지를 디코드해 비압축(Flate)으로 다시
    # 써서 JPEG 스캔이 페이지당 0.92→1.73MB(회색)·0.96→2.69MB(컬러)로 불어났다(실측,
    # 300dpi). JPX 스캔이면 더 크다.
    covers = list(raster_covers)
    for start in range(0, len(covers), _REDACT_CHUNK):
        for rect, fill in covers[start:start + _REDACT_CHUNK]:
            page.add_redact_annot(rect, fill=fill)
        page.apply_redactions(
            images=fitz.PDF_REDACT_IMAGE_NONE,
            graphics=fitz.PDF_REDACT_LINE_ART_NONE,
            text=fitz.PDF_REDACT_TEXT_NONE,
        )


# 덮을 영역의 바탕색을 고를 때 쓰는 렌더 해상도. 50dpi면 A4가 413x585px라 페이지당
# 한 번 렌더하는 비용이 작고, 글자 획은 흐려져도 가장 흔한 색은 종이색이다.
_RASTER_SAMPLE_DPI = 50
# 표 셀은 글자에 바짝 붙은 제 덮개 안에서만 고른다 — 괘선은 가늘어 고른 회색이고 옆 칸은 색이 다를 수
# 있다. 획 사이의 종이가 흐려지지 않아야 하므로 이 해상도로 렌더한다.
_CELL_SAMPLE_DPI = 144
# OCR bbox는 0–999 정수 좌표라 글리프 가장자리를 1pt 안쪽에서 자르기도 한다.
_RASTER_ERASE_PAD_PT = 0.8
# 잡음 낀 종이는 이만큼의 밝기 단계(0–255)에 흩어진다. 한 색만 세면 한 줄이 고른 회색인 괘선이
# 종이의 어느 색보다 흔할 수 있다.
_PAPER_NOISE = 7
# 바탕색이 이보다 어두우면(어두운 띠 위 흰 글자 등) 검은 번역 글자가 보이지 않으므로
# 흰색으로 덮는다.
_RASTER_DARK_LUMA = 0.5


# 이 두께 이하로 남은 덮개 조각은 버린다 — 덮개의 여유와 남는 블록 쪽 여유가 겹친
# 자리(예: 캡션 덮개가 그림 bbox 옆으로 삐져나온 1.6pt 띠)라 블록 자신의 글자가 아니라
# 이웃의 가장자리 픽셀(눈금 라벨 끝 등)만 지운다.
_RASTER_ERASE_MIN_PIECE_PT = 2 * _RASTER_ERASE_PAD_PT + 0.01
# apply_redactions는 채움과 같은 색의 1pt 테두리도 그어, 덮개가 사방으로 이만큼 번진다.
_REDACT_FILL_SPREAD_PT = 0.5
# 텍스트 덮개가 스캔 표의 괘선에서 떨어지는 거리 — 채움이 번지는 폭과 괘선의 옅은 가장자리.
_TABLE_RULE_GAP_PT = _REDACT_FILL_SPREAD_PT + 0.5
# 기운 표의 괘선이 OCR 상자 밖으로 나가는 높이(표 폭의 비율).
_TABLE_LEAN = 0.03
# 스캔에 인쇄된 상자의 테두리가 그 위의 양식 필드보다 바깥에 놓이는 거리.
_FIELD_BORDER_PT = 1.5
# 스캔 셀의 자리가 끝나는 곳과 그 옆 입력란의 양식 필드 사이 — 인쇄된 칸은 필드와 이만큼 어긋난다.
_FIELD_PAST_CELL_PT = 9.0


def _rules_past_fields(ctx: _PageContext, backdrop: _Backdrop, region) -> list:
    """`region`에서 라벨의 반대쪽, 필드부터 끝까지 선만 있는 자리들 — 필드 밑과 뒤의 밑줄이다.

    필드 위아래의 얇은 띠는 잘린 글자 끝이 선처럼 보이므로, `region`의 높이 전체로 판정한다.
    """
    matrix = ctx.page.rotation_matrix if ctx.page.rotation else None
    whole = _shown_rect(region, matrix)

    def column(x0, x1):
        x0, x1 = max(whole.x0, x0), min(whole.x1, x1)
        shown = ctx.fitz.Rect(x0, whole.y0, max(x0, x1), whole.y1)
        return shown if matrix is None else _shown_rect(shown, ctx.page.derotation_matrix)

    kept = []
    for field_rect in ctx.fields:
        if not field_rect.intersects(region):
            continue
        field_rect = _shown_rect(field_rect, matrix)
        x0, x1 = field_rect.x0 - _FIELD_BORDER_PT, field_rect.x1 + _FIELD_BORDER_PT
        left, right = column(whole.x0, x0), column(x1, whole.x1)
        for label, rests in (
            (left, (column(x0, whole.x1), right)), (right, (column(whole.x0, x1), left)),
        ):
            if backdrop.has_text(label):
                kept.extend([
                    rest for rest in rests if backdrop.has_ink(rest) and not backdrop.has_text(rest)
                ][:1])
    return kept


def _kept_areas(ctx: _PageContext, replaced) -> list[tuple[int, object]]:
    """스캔 덮개가 지우면 안 되는 블록의 `(인덱스, 영역)` — 레이아웃 그림·표와 교체되지 않는 블록."""
    areas: list[tuple[int, object]] = []
    for index, (rect, block) in enumerate(zip(ctx.block_rects, ctx.oblocks)):
        if rect is None or not isinstance(block, dict):
            continue
        block_type = str(block.get("type") or "")
        if block_type in ("image", "table") or block.get("image"):
            keep = True
        else:
            # 내용이 빈 블록은 자식 블록을 감싼 컨테이너(빈 list 등)다 — 제 픽셀이 없으므로
            # 지키면 그 안의 교체 블록을 하나도 덮지 못한다(실측: 목록 항목 11개).
            keep = index not in replaced and bool(str(block.get("content") or "").strip())
        if keep:
            keep_out = +rect
            keep_out += (
                _RASTER_ERASE_PAD_PT, _RASTER_ERASE_PAD_PT,
                -_RASTER_ERASE_PAD_PT, -_RASTER_ERASE_PAD_PT,
            )
            if keep_out.x1 > keep_out.x0 and keep_out.y1 > keep_out.y0:
                areas.append((index, keep_out))
    return areas


def _table_rules_near(ctx: _PageContext, pieces: list) -> dict[int, object]:
    """텍스트 블록의 덮개 `pieces`가 닿는 스캔 표마다 그 괘선 — {표의 블록 인덱스: RasterRules}."""
    near = {}
    for index, block in enumerate(ctx.oblocks):
        rect = ctx.block_rects[index]
        if index not in ctx.raster_blocks or rect is None or block.get("type") != "table":
            continue
        # OCR 상자는 기운 표의 괘선 끝을 자르기도 한다.
        reach = max(rect.width, rect.height) * _TABLE_LEAN + _REDACT_FILL_SPREAD_PT
        area = rect + (-reach, -reach, reach, reach)
        if not any(piece.intersects(area) for piece in pieces):
            continue
        if index not in ctx.table_rules:
            ctx.table_rules[index] = raster_table_rules(ctx.page, rect)
        if ctx.table_rules[index] is not None:
            near[index] = ctx.table_rules[index]
    return near


def _tilted_table_edges(ctx: _PageContext, block_index: int) -> dict[int, object] | None:
    """텍스트 블록과 그 곁의, 함께 기운 스캔 표 사이의 경계 — {표의 블록 인덱스: TiltedEdge}.

    기운 표를 감싼 똑바른 상자는 옆 문단의 첫 줄이나 끝 줄까지 품는다. 상자째 비키면 문단의 원문이
    번역 밑에 남는다. 표와 문단의 글자를 가릴 수 없으면 None이다.
    """
    rect = ctx.block_rects[block_index]
    edges = {}
    for index, rules in _table_rules_near(ctx, [rect]).items():
        if rules.tilted and _on_one_sheet(ctx, rect, ctx.block_rects[index]):
            edges[index] = rules.edge_beside(ctx.block_rects[index], rect)
            if edges[index] is None:
                return None
    return edges


def _raster_erase_regions(ctx: _PageContext, targets) -> tuple[list, list, set[int]]:
    """원문이 래스터인 교체 대상마다 덮을 원래 영역(번역이 옮겨 가도 원래 자리).

    `(덮을 영역 목록, 영역마다 바탕색을 고를 (해상도, 사각형들), 덮을 곳이 남지 않은 블록 인덱스)`를
    낸다.
    바탕색은 덮을 영역에서 고르되, 기운 표의 셀은 잘게 나뉜 조각마다 글자색이 골라지거나
    조각끼리 색이 달라지지 않게 셀 전체에서 하나를 고른다. 표 셀의 `source_rect`는
    셀 사각형이 아니라 그 셀 글자 잉크의 상자다(raster_tables) — 괘선과 이웃 셀 글자를
    덮지 않으므로 여유를 더하지 않는다. 괘선 바로 앞에서 멈추도록 잰 상자라, 그려질 때
    번지는 만큼 줄여 낸다. 줄이지 않으면 디센더 아래의 가는 괘선이 지워진다.

    OCR bbox는 0–999 격자라 캡션과 그림, 문단과 수식 상자가 몇 pt씩 겹친다. 덮개가 그
    겹침까지 덮으면 이웃 그림의 축 라벨·남는 수식·참고문헌 줄 픽셀이 지워졌다(감사
    pdf-3). 그래서 남아야 하는 영역 — 레이아웃 그림·표 블록과 교체되지 않는 블록 —
    을 덮개에서 뺀다. 경계가 맞닿은 정상 레이아웃이 예전과 같게, 이웃 쪽으로 여유
    (`_RASTER_ERASE_PAD_PT`)만큼은 들어가도 된다.
    """
    protected = _kept_areas(
        ctx, {target.block_index for target in targets if target.block_index >= 0},
    )
    # 필드의 테두리는 흔히 스캔에 인쇄된 상자다 — 필드보다 조금 크다.
    protected.extend(
        (-1, field_rect + (-_FIELD_BORDER_PT, -_FIELD_BORDER_PT, _FIELD_BORDER_PT, _FIELD_BORDER_PT))
        for field_rect in ctx.fields
    )
    regions: list = []
    samples: list = []
    uncovered: set[int] = set()
    seen: set[tuple] = set()
    backdrop = _Backdrop(ctx.page)
    for target in targets:
        if target.block_index not in ctx.raster_blocks:
            continue
        if target.kind not in ("text", "listing", "table") or target.source_rect is None:
            continue
        sliced = target.kind == "table" and bool(target.redact_rects)
        if sliced:
            # 기운 스캔 표의 셀 — 상자 하나로 덮으면 옆의 기운 괘선과 이웃 행까지 지운다.
            pieces = [+rect for rect in target.redact_rects]
        else:
            pieces = [+target.source_rect]
        if target.kind == "text":
            pieces[0] += (
                -_RASTER_ERASE_PAD_PT, -_RASTER_ERASE_PAD_PT,
                _RASTER_ERASE_PAD_PT, _RASTER_ERASE_PAD_PT,
            )
        pieces = [piece & ctx.page.mediabox for piece in pieces]
        pieces = [piece for piece in pieces if not piece.is_empty]
        if not pieces:
            continue
        cover, split = pieces[0], False
        edges = {}
        if target.kind != "table":
            for keep_out in _rules_past_fields(ctx, backdrop, cover):
                pieces = [part for piece in pieces for part in _subtract_rect(piece, keep_out)]
            edges = ctx.table_edges.get(target.block_index, {})
        for index, keep_out in protected:
            # 기운 표의 조각은 계획할 때 이웃 블록을 이미 비켰다(_erasable_targets).
            if index != target.block_index and index not in edges and not (sliced and index >= 0):
                pieces = [
                    part for piece in pieces for part in _subtract_rect(piece, keep_out)
                ]
        if target.kind != "table":
            uncut = pieces
            for index, edge in edges.items():
                pieces = [
                    part for piece in pieces for part in edge.clip(piece, ctx.block_rects[index])
                ]
            # 표 상자의 가장자리가 곧 바깥 괘선이라, 상자끼리 맞닿거나(여유만큼 들어간다) 표가
            # 기울면(괘선 끝이 상자의 귀퉁이에 놓인다) 문단의 덮개가 괘선을 지운다.
            for rules in _table_rules_near(ctx, pieces).values():
                pieces = [
                    part for piece in pieces for part in rules.clear_of(piece, _TABLE_RULE_GAP_PT)
                ]
            split = pieces != uncut
        pieces = [
            piece for piece in pieces
            if piece.width > _RASTER_ERASE_MIN_PIECE_PT
            and piece.height > _RASTER_ERASE_MIN_PIECE_PT
        ]
        if not pieces:
            uncovered.add(target.block_index)
            continue
        whole = None                         # 조각들이 함께 쓸 색을 고를 자리
        if target.kind == "table":
            whole = _CELL_SAMPLE_DPI, target.redact_rects or (target.source_rect,)
        elif split:
            whole = _RASTER_SAMPLE_DPI, (cover,)
        for piece in pieces:
            key = tuple(round(value, 2) for value in piece)
            if key in seen:
                continue
            seen.add(key)
            spread = _REDACT_FILL_SPREAD_PT if target.kind == "table" else 0.0
            regions.append(piece + (spread, spread, -spread, -spread))
            samples.append(whole or (_RASTER_SAMPLE_DPI, (piece,)))
    return regions, samples, uncovered


def _sample_clip(fitz, page, region, zoom: float, margin: int = 1):
    """비회전 영역이 `zoom`배로 렌더한 화면에서 차지하는 픽셀 상자(가장자리 `margin`px 포함)."""
    shown = region * page.rotation_matrix
    shown.normalize()
    return fitz.IRect(
        int(shown.x0 * zoom) - margin, int(shown.y0 * zoom) - margin,
        int(shown.x1 * zoom) + 1 + margin, int(shown.y1 * zoom) + 1 + margin,
    )


def _raster_background_fills(fitz, page, samples) -> list:
    """덮을 영역마다 스캔 바탕색(가장 흔한 밝기대의 색). 알 수 없으면 흰색.

    누렇게 바랜 스캔을 흰색으로 덮으면 블록마다 흰 사각형이 도드라진다. `samples`는
    `_raster_erase_regions`가 낸 (해상도, 사각형들)이고, 페이지는 해상도마다 한 번만
    렌더한다(표시 공간).
    """
    white = (1.0, 1.0, 1.0)
    pixmaps: dict[int, tuple] = {}
    for dpi in {dpi for dpi, _rects in samples} | {_RASTER_SAMPLE_DPI}:
        zoom = dpi / 72.0
        area = page.rect.width * page.rect.height
        if dpi > _RASTER_SAMPLE_DPI and area > _SHAPE_MAX_AREA:
            zoom *= math.sqrt(_SHAPE_MAX_AREA / area)       # 큰 쪽은 글자도 크다
        try:
            pixmaps[dpi] = zoom, page.get_pixmap(
                matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csRGB, alpha=False,
            )
        except Exception:  # noqa: BLE001 — 렌더 실패는 흰색 덮기로 폴백
            logger.warning("PDF 내보내기: 스캔 바탕색 렌더 실패 — 흰색으로 덮음")

    def fill_of(dpi: int, rects) -> tuple:
        if dpi not in pixmaps:
            return white
        zoom, pixmap = pixmaps[dpi]
        bounds = fitz.IRect(0, 0, pixmap.width, pixmap.height)
        # 셀의 덮개는 괘선 바로 앞에서 멈추므로 가장자리에 걸친 픽셀을 뺀다.
        margin = -1 if dpi == _CELL_SAMPLE_DPI else 1
        counts: Counter = Counter()
        for rect in rects:
            clip = _sample_clip(fitz, page, rect, zoom, margin) & bounds
            if clip.is_empty:
                continue
            try:
                counts.update(pixmap.color_count(colors=True, clip=clip))
            except Exception:  # noqa: BLE001
                return white
        if not counts:
            return white
        shades = [
            (int(0.299 * red + 0.587 * green + 0.114 * blue), count, (red, green, blue))
            for (red, green, blue), count in counts.items()
        ]
        histogram = [0] * 256
        for luma, count, _color in shades:
            histogram[luma] += count
        low = max(range(256), key=lambda level: sum(histogram[level:level + _PAPER_NOISE]))
        paper = [shade for shade in shades if low <= shade[0] < low + _PAPER_NOISE]
        if low + _PAPER_NOISE / 2 < _RASTER_DARK_LUMA * 255:
            if dpi == _CELL_SAMPLE_DPI:
                # 굵은 글자의 고른 검정이, 잡음에 흩어진 종이의 어느 밝기대보다 흔할 수 있다 —
                # 어두운 칸으로 여기기 전에 글자 둘레까지 넣어 다시 본다.
                around = +fitz.Rect(rects[0])
                for rect in rects:
                    around |= rect
                return fill_of(_RASTER_SAMPLE_DPI, (around + (-4, -1, 4, 1),))
            return white
        total = sum(count for _luma, count, _color in paper)
        _luma, most, common = max(paper, key=lambda shade: shade[1])
        if most * 4 >= total:                # 고른 종이는 그 색 그대로 덮는다
            return tuple(part / 255.0 for part in common)

        def middle(channel: int) -> int:
            """`paper`의 한 색 성분의 중앙값 — 잡음 낀 종이에서 가장 흔한 색 하나는 우연히 정해진다."""
            values = sorted((color[channel], count) for _luma, count, color in paper)
            seen = accumulate(count for _value, count in values)
            return next(value for (value, _count), part in zip(values, seen) if part * 2 >= total)

        return tuple(middle(channel) / 255.0 for channel in range(3))

    fills: dict[int, tuple] = {}
    for sample in samples:
        if id(sample) not in fills:          # 조각들은 한 자리를 함께 쓴다
            fills[id(sample)] = fill_of(*sample)
    return [fills[id(sample)] for sample in samples]


def _warn_unerased_raster_sources(ctx: _PageContext, targets, visuals, result) -> None:
    """보이는 원문 텍스트 없이 이미지 일부와 겹친 교체 블록 — 덮지 못하므로 알린다.

    전면 스캔·표 이미지는 덮지만, 그 밖의 래스터(그림 일부 등)는 born-digital 그림을
    지키려고 덮지 않는다. 그 위에 번역이 찍히면 이미지 속 글자와 겹쳐 보일 수 있다 —
    리포트가 '깨끗한 교체'로만 세지 않도록 경고로 남긴다.
    """
    if not visuals.raster_rects:
        return
    warned: set[int] = set()
    for target in targets:
        index = target.block_index
        if index < 0 or index in warned or index in ctx.raster_blocks:
            continue
        if target.kind not in ("text", "listing", "table"):
            continue
        if any(span.visible for span in ctx.source_ownership.get(index, [])):
            continue
        rect = ctx.block_rects[index] if index < len(ctx.block_rects) else None
        if rect is None or not any(
            _rect_overlap_area(rect, raster) > 1.0 for raster in visuals.raster_rects
        ):
            continue
        warned.add(index)
        result.warnings.append(
            f"p{ctx.pno}: 블록 {index + 1}의 원문이 이미지 픽셀이라 지우지 못함 — "
            "번역이 이미지 속 글자와 겹쳐 보일 수 있음"
        )


# 번역문이 놓이는 자리의 픽셀이 이만큼 넘게 글자와 구별되지 않으면 색을 바꾼다. 상자 테두리나
# 사진의 밝은 점 몇 개는 넘어간다.
_UNREADABLE_SHARE = 0.2


def _readable_targets(page, targets, raster_blocks) -> list[_Replacement]:
    """놓일 자리의 바탕에서 읽히지 않는 글자색을 검정·흰색 중 잘 읽히는 쪽으로 바꾼다.

    원문 색은 원문 자리의 바탕에 맞춘 색이다. 벡터 상자는 번역문을 안에 가두지만, 그라데이션이나
    사진 위의 글자는 바탕을 벗어날 수 있고, 상자에 걸친 블록은 상자 밖으로 옮겨 가며, 흰 종이 위
    흰 글자처럼 원문부터 안 보이던 색도 있다. 원문 글리프를 지운 뒤의 페이지를 렌더해 확인한다.
    래스터 원문은 밝은 덮개 위의 검은 글자다.
    """
    backdrop = _Backdrop(page)

    def readable(target: _Replacement) -> _Replacement:
        if target.plan.ink_rect is None or target.block_index in raster_blocks:
            return target

        def unreadable(paint: _TextPaint) -> float:
            return backdrop.unreadable_share(target.plan.ink_rect, paint)

        share = unreadable(target.paint or _TextPaint())
        if share <= _UNREADABLE_SHARE:
            return target
        best = min((_TextPaint(), _TextPaint((1.0, 1.0, 1.0))), key=unreadable)
        return replace(target, paint=best) if unreadable(best) < share else target

    return [readable(target) for target in targets]


def _insert_fitted_text(
    page, plan: _TextFitPlan, text: str, fontname: str, fontfile: str | None,
    bold_prefix: tuple[str, str] | None = None, paint: _TextPaint | None = None,
) -> None:
    """검증된 계획을 적용한다. dry-run과 달라지면 손상 PDF를 저장하지 않고 중단.

    글자색은 조판(줄바꿈·폭)에 영향이 없어 dry-run은 검정으로 하고 여기서만 칠한다.
    """
    paint = paint or _TextPaint()
    paint_kwargs = {"color": paint.color}
    if paint.opacity < 1.0:
        paint_kwargs.update(fill_opacity=paint.opacity, stroke_opacity=paint.opacity)
    if bold_prefix is not None:
        if not fontfile or not plan.rich_runs:
            raise PdfExportError("접두 강조용 한글 폰트가 없어 PDF 생성을 중단했습니다")
        for x, y, run_text, is_prefix in plan.rich_runs:
            run_kwargs = {
                "fontsize": plan.fontsize,
                "fontname": fontname,
                "fontfile": fontfile,
                "rotate": page.rotation,
                **paint_kwargs,
            }
            if is_prefix:
                run_kwargs.update({
                    "render_mode": 2,
                    "fill": paint.color,
                    "border_width": 0.02,
                })
            page.insert_text(
                quiet_fitz().Point(x, y),
                run_text,
                **run_kwargs,
            )
        return
    kwargs = {
        "fontsize": plan.fontsize,
        "fontname": fontname,
        "fontfile": fontfile,
        "align": plan.align,
        "rotate": page.rotation,
        **paint_kwargs,
        "lineheight": plan.lineheight,
    }
    if plan.bold:
        kwargs.update({
            "render_mode": 2,
            "fill": paint.color,
            "border_width": 0.02,
        })
    if plan.origin is not None:
        fitz = quiet_fitz()
        single_kwargs = dict(kwargs)
        single_kwargs.pop("align", None)
        page.insert_text(fitz.Point(*plan.origin), text, **single_kwargs)
    else:
        leftover = page.insert_textbox(plan.rect, text, **kwargs)
        if leftover < 0:
            raise PdfExportError("번역 텍스트 조판 결과가 사전 검증과 달라 PDF 생성을 중단했습니다")


def _insert_page_targets(page, targets, result: PdfExportResult) -> None:
    """계획대로 번역문을 삽입하고 결과 집계를 갱신한다."""
    # 3) 번역 텍스트 삽입
    for target in targets:
        _insert_fitted_text(
            page,
            target.plan,
            target.text,
            target.fontname,
            target.fontfile,
            target.bold_prefix,
            target.paint,
        )
        for char in _missing_glyphs(target.text, target.fontname, target.fontfile):
            result.missing_glyphs.setdefault(char, set()).add(page.number + 1)
        result.replaced += 1
        if target.plan.expanded:
            result.relocated += 1
        if target.kind == "table":
            result.table_cells_replaced += 1
        elif target.kind == "listing":
            result.listing_lines_replaced += 1


# 판정에 쓸 블록의 최소 길이 — 짧은 라벨은 우연 일치가 잦다.
_REGISTRATION_MIN_CHARS = 20
_REGISTRATION_PROBE = 40
# 판정에 필요한 최소 프로브 수. 블록이 한둘뿐인 페이지는 비율이 요동쳐 오탐이 난다.
_REGISTRATION_MIN_PROBES = 3
# 이웃 페이지가 이만큼 더 잘 맞으면 "이 페이지의 layout이 아니다"로 본다.
# 절대 점수는 OCR 잡음 때문에 정상 페이지도 0.5까지 내려간다(실측 p7 0.55) —
# 판별력이 있는 건 **이웃과의 차이**다(실측: 어긋난 페이지는 이웃이 0.83~1.00,
# 자기 자리는 0.08~0.30으로 격차가 0.5 이상 벌어졌다).
_REGISTRATION_MARGIN = 0.25
_REGISTRATION_NEIGHBOUR_MIN = 0.50
_REGISTRATION_RADIUS = 2


def _registration_probes(oblocks) -> list[str]:
    probes = [
        _ownership_text(b.get("content"))[:_REGISTRATION_PROBE]
        for b in oblocks
        if (b.get("type") or "").lower() not in _SPECIALIST_TYPES
    ]
    return [t for t in probes if len(t) >= _REGISTRATION_MIN_CHARS]


def _registration_score(probes: list[str], haystack: str) -> float:
    if not probes or not haystack:
        return 0.0
    return sum(1 for t in probes if t in haystack) / len(probes)


def _unregistered_layout_pages(doc, orig_pages: dict) -> dict:
    """layout 페이지가 **다른** 물리 페이지를 설명하고 있는 경우를 찾는다.

    OCR 단계가 페이지를 밀어 매핑하면(모델이 페이지를 쪼개거나 건너뛴 경우)
    여기서 걸러야 한다. 걸러지지 않으면 `_assign_source_spans`가 순전히 기하로
    소유권을 배정해 **엉뚱한 페이지의 원문을 영구 리댁션**하고 그 자리에 다른
    페이지의 번역을 찍는다(실측: 46p 논문에서 23쪽 프로젝트명 29개가 삭제되고
    24쪽 캡션이 그 자리에 찍혔다).

    반환: {layout 페이지 번호: (더 잘 맞는 물리 페이지, 그 점수, 제자리 점수)}
    """
    texts: dict = {}

    def page_text(idx: int) -> str:
        if idx not in texts:
            texts[idx] = (
                _ownership_text(doc[idx].get_text())
                if 0 <= idx < doc.page_count else ""
            )
        return texts[idx]

    out: dict = {}
    for pno, opage in orig_pages.items():
        if not isinstance(pno, int):
            continue
        probes = _registration_probes(opage.get("blocks", []))
        if len(probes) < _REGISTRATION_MIN_PROBES:
            continue  # 판정 근거 부족 — 기존 동작 유지
        mine = _registration_score(probes, page_text(pno - 1))
        best_score, best_page = mine, pno
        for delta in range(-_REGISTRATION_RADIUS, _REGISTRATION_RADIUS + 1):
            if delta == 0:
                continue
            other = _registration_score(probes, page_text(pno - 1 + delta))
            if other > best_score:
                best_score, best_page = other, pno + delta
        if (
            best_page != pno
            and best_score >= _REGISTRATION_NEIGHBOUR_MIN
            and best_score >= mine + _REGISTRATION_MARGIN
        ):
            out[pno] = (best_page, best_score, mine)
    return out


# 계획 ↔ 리댁션 일치까지 허용하는 최대 패스 수. 매 패스마다 "지워진다고 가정한
# 블록" 집합이 **엄격히 줄어들므로** 블록 수 안에서 반드시 수렴한다. 상한은
# 병리적 입력의 CPU 방어일 뿐이다(실측 46p 논문: 페이지당 1~2패스).
_MAX_PLAN_PASSES = 6


def _optimistically_cleared(oblocks, tblocks) -> frozenset:
    """원문이 지워질 **후보** 블록 — 계획 1패스의 낙관적 가정.

    표는 셀 단위로 리댁션하므로 블록 통째로 지워진다고 가정하지 않는다.
    """
    out = set()
    for i, (ob, tb) in enumerate(zip(oblocks, tblocks)):
        if not isinstance(ob, dict) or not isinstance(tb, dict):
            continue
        btype = str(tb.get("type") or "")
        if btype not in _REPLACEABLE_TYPES:
            continue
        if (tb.get("vertical") or ob.get("vertical")) in _VERTICAL_SKIP:
            continue
        if str(tb.get("content") or "").strip() == str(ob.get("content") or "").strip():
            continue
        out.add(i)
    return frozenset(out)


def _plan_until_consistent(base_ctx: _PageContext, result: PdfExportResult):
    """계획의 장애물 모델과 실제 리댁션이 일치할 때까지 다시 계획한다.

    1패스는 교체 후보의 원문이 **전부 지워진다**고 가정한다 — 그래야 같은 단의
    이웃 원문이 자리를 막아 번역이 통째로 버려지는 일이 없다. 배치에 실패한
    블록은 원문이 남으므로 그 원문을 장애물로 되돌리고 다시 계획한다. 가정
    집합이 매 패스 줄어들어 수렴하며, 수렴 시점에는 "장애물로 본 것 = 실제로
    남는 것"이 되어 번역문이 남은 원문 위에 찍히는 일이 구조적으로 없다.
    """
    cleared = frozenset(
        index
        for index in _optimistically_cleared(base_ctx.oblocks, base_ctx.tblocks)
        if index not in base_ctx.unerasable
        and not _raster_block_looks_vertical(base_ctx, index, base_ctx.oblocks[index])
    )
    targets: list[_Replacement] = []
    links: list[object] = []
    trial = result
    for attempt in range(_MAX_PLAN_PASSES):
        # 마지막 패스가 아니면 집계를 버린다 — 중간 패스의 keep 사유가 리포트에
        # 섞이면 실제 산출물과 다른 수치가 남는다.
        trial = PdfExportResult(path=result.path)
        ctx = replace(base_ctx, cleared_indices=cleared, residual_spans={})
        targets, flow_candidates, links = _plan_page_targets(ctx, trial)
        _plan_flow_targets(ctx, flow_candidates, targets, trial)
        # 줄 단위로 일부만 들어간 블록은 '지워졌다'고 볼 수 없다 — 남는 줄이 있다.
        placed = {t.block_index for t in targets if t.block_index >= 0}
        placed -= _partially_redacted_blocks(ctx, targets)
        missing = cleared - placed
        if not missing:
            break
        if attempt == _MAX_PLAN_PASSES - 1:
            # 수렴하지 못한 계획은 장애물 모델이 실제 리댁션과 어긋날 수 있다. 아무것도
            # 지워진다고 가정하지 않는(가장 보수적인) 계획으로 한 번 더 세운다 — 모든
            # 원문이 장애물이므로 남는 원문 위에 번역이 찍힐 수 없다.
            logger.warning(
                "PDF 내보내기: p%d 계획이 %d패스 안에 수렴하지 않음 — 보수적 계획 사용",
                base_ctx.pno, _MAX_PLAN_PASSES,
            )
            trial = PdfExportResult(path=result.path)
            ctx = replace(base_ctx, cleared_indices=frozenset(), residual_spans={})
            targets, flow_candidates, links = _plan_page_targets(ctx, trial)
            _plan_flow_targets(ctx, flow_candidates, targets, trial)
            break
        cleared = cleared - missing
    result.merge(trial, page=base_ctx.pno)
    return targets, links


def _user_unit(fitz, page) -> float:
    """페이지의 /UserUnit 배율. PyMuPDF는 rect·글자 좌표에만 곱하고 리댁션·삽입에는 곱하지 않는다."""
    mu = fitz.mupdf
    page_obj = mu.pdf_load_object(mu.pdf_document_from_fz_document(page.parent.this), page.xref)
    value = mu.pdf_dict_gets(page_obj, "UserUnit")
    return mu.pdf_to_real(value) if mu.pdf_is_number(value) else 1.0


def _process_page(
    fitz, page, pno, tpage, opage, fonts, result, misregistered=None,
) -> None:
    """한 페이지를 계획 → 리댁션 → 삽입 순서로 처리한다."""
    # 0) 페이지 등록 확인 — 다른 페이지를 설명하는 레이아웃이면 **한 글자도
    #    건드리지 않는다**. 건드리면 그 페이지의 원문이 영구 삭제된다.
    hit = (misregistered or {}).get(pno)
    if hit is not None:
        elsewhere, score, mine = hit
        blocks = opage.get("blocks", [])
        result.keep("page_source_mismatch", max(1, len(blocks)), page=pno)
        result.warnings.append(
            f"p{pno}: 레이아웃이 {elsewhere}쪽 내용과 일치해 이 페이지는 건너뜀 "
            f"(대조 {score:.0%} vs 제자리 {mine:.0%}) — 재변환이 필요합니다"
        )
        logger.warning(
            "PDF 내보내기: p%d 레이아웃이 p%d와 일치(%.2f vs %.2f) — 페이지 미수정",
            pno, elsewhere, score, mine,
        )
        return

    unit = _user_unit(fitz, page)
    if unit != 1.0:
        skipped = sum(
            str(block.get("type") or "") in _REPLACEABLE_TYPES | _PRESERVE_TYPES | {"table"}
            for block in tpage.get("blocks", [])
        )
        if skipped:
            result.keep("page_user_unit", skipped, page=pno)
            result.warnings.append(
                f"p{pno}: 페이지 배율(UserUnit {unit:g})을 지원하지 않아 이 페이지는 건너뜀 — 원문 보존"
            )
        return

    _hide_visible_link_borders(page)
    width = tpage.get("width") or 1
    height = tpage.get("height") or 1
    aspect = height / width if width else 1.0

    # 1) 교체 대상 수집. 모든 블록 사각형을 먼저 만들고, 일반 텍스트가
    # 공간을 늘릴 때 같은 단의 다음 블록과 충돌하지 않는 하단을 계산한다.
    oblocks = opage.get("blocks", [])
    tblocks = tpage.get("blocks", [])
    block_rects = [_block_rect(fitz, page, b.get("bbox")) for b in oblocks]
    image_infos = _page_image_infos(page)
    # 나중에 그린 이미지에 가려진 글자는 원문이 아니라 그 이미지 픽셀이다(이미지 아래 텍스트
    # 형식의 스캔) — 소유권을 정하기 전에 고쳐야 래스터 원문 판정·경고가 같은 span을 본다.
    source_records = _hide_occluded_spans(
        fitz, page, _source_span_records(fitz, page), image_infos,
    )
    page_fields = _page_fields(fitz, page)
    fields = [rect for rect, _is_mark in page_fields]
    check_boxes = [rect for rect, is_mark in page_fields if is_mark]
    source_records = [span for span in source_records if not _is_printed_box(span, check_boxes)]
    source_ownership, unowned_source, ambiguous_blocks = _assign_source_spans(
        page, block_rects, oblocks, source_records,
    )
    visuals = _page_visual_obstacles(
        fitz, page, block_rects, oblocks,
        image_infos=image_infos, source_records=source_records,
    )
    raster_blocks = _raster_backed_blocks(block_rects, oblocks, source_records, visuals)
    backdrop = _Backdrop(page)
    field_blocks = _settle_field_spans(source_ownership, unowned_source, oblocks)
    base_ctx = _PageContext(
        fitz, page, pno, aspect, oblocks, tblocks, block_rects,
        source_records, source_ownership, unowned_source, ambiguous_blocks,
        visuals.image_regions, fonts,
        drawing_visuals=visuals.drawing_rects,
        backgrounds=_block_backgrounds(page, source_ownership, raster_blocks, visuals, backdrop),
        raster_blocks=raster_blocks,
        analysis={
            "horizontal_segments": visuals.horizontal_segments,
            "rule_segments": visuals.rule_segments,
            "raster_rects": visuals.raster_rects,
            "sheets": [*visuals.scan_rasters, *visuals.raster_rects],
            "backdrop": backdrop,
        },
        owned_rules=visuals.inline_rules,
        unerasable=_unerasable_blocks(
            block_rects, oblocks, source_records, source_ownership, raster_blocks, fields,
            field_blocks, backdrop,
        ),
        fields=fields,
        fields_over=_fields_over_blocks(oblocks, source_ownership, fields),
        check_boxes=check_boxes,
    )
    try:
        targets, repeated_scheme_link_rects = _plan_until_consistent(base_ctx, result)
    finally:
        # TextPage 등 원본 페이지 분석 결과는 리댁션 뒤에는 쓸모없고 메모리만 잡는다.
        base_ctx.analysis.clear()
    if not targets:
        return

    # 반복 scheme의 첫 링크 annotation은 아래 redaction에서 사라질 수
    # 있다. 겹친 annotation으로 bad URI 집합을 식별할 수 있을 때 같은
    # URI를 가진 wrapped 링크까지 먼저 정상화한다.
    if repeated_scheme_link_rects:
        _normalize_repeated_scheme_links(page, repeated_scheme_link_rects)

    # 래스터 원문을 덮을 영역과 그 바탕색은 페이지를 건드리기 **전에** 정한다 —
    # 리댁션 뒤 렌더는 이미 덮인 색을 샘플링한다.
    erase_regions, erase_samples, uncovered = _raster_erase_regions(base_ctx, targets)
    erase_fills = _raster_background_fills(fitz, page, erase_samples)
    _warn_unerased_raster_sources(base_ctx, targets, visuals, result)
    for index in sorted(uncovered):
        result.warnings.append(
            f"p{pno}: 블록 {index + 1}의 원문 픽셀이 이웃 그림·보존 블록과 겹쳐 덮지 못함 — "
            "번역이 원문과 겹쳐 보일 수 있음"
        )
    # 통째로 교체된(flow) 텍스트 블록의 인라인 수식 선은 원문 글리프와 함께 지운다.
    # 줄 단위 리스팅은 남는 줄이 있을 수 있어 지금처럼 둔다.
    replaced_blocks = sorted({
        target.block_index for target in targets
        if target.kind == "text" and target.block_index in visuals.inline_rules
    })
    links = _snapshot_page_links(fitz, page, targets)
    _apply_page_redactions(
        fitz, page, targets, visuals.raster_rects, list(zip(erase_regions, erase_fills)),
        rule_rects=[rect for index in replaced_blocks for rect in visuals.inline_rules[index]],
        raster_blocks=raster_blocks,
    )
    result.raster_blocks_erased += len({
        target.block_index for target in targets
        if target.block_index in base_ctx.raster_blocks
        and target.block_index not in uncovered
    })
    targets = _readable_targets(page, targets, raster_blocks)
    _insert_page_targets(page, targets, result)
    _restore_redacted_links(fitz, page, links, targets)


_TOUNICODE_BFCHAR_RE = re.compile(
    rb"beginbfchar(.*?)endbfchar", re.DOTALL,
)


def _space_sharing_glyph(fontfile: str | None) -> int | None:
    """공백(U+0020)과 NBSP(U+00A0)가 **같은 글리프**인 폰트면 그 gid. 아니면 None."""
    if not fontfile:
        return None
    try:
        font = quiet_fitz().Font(fontfile=fontfile)
        space, nbsp = int(font.has_glyph(0x20)), int(font.has_glyph(0xA0))
    except Exception:  # noqa: BLE001 — 확인 불가면 손대지 않는다
        return None
    return space if space and space == nbsp else None


def _restore_space_tounicode(doc, fonts: _ExportFonts) -> int:
    """삽입 폰트의 ToUnicode에서 공백 글리프가 U+00A0으로 역매핑된 것을 U+0020으로.

    AppleSDGothicNeo처럼 공백과 NBSP가 같은 글리프인 폰트로 삽입하면 PyMuPDF가
    만드는 ToUnicode가 그 글리프를 U+00A0 하나로만 적어, 번역문의 **모든** 공백이
    NBSP로 추출된다(복사·검색·grep이 어긋난다). 화면은 같고 추출만 틀리므로, 같은
    글리프임을 폰트 cmap으로 확인한 경우에만 그 bfchar 한 줄을 U+0020으로 고친다.
    고친 ToUnicode 스트림 수를 돌려준다.
    """
    targets: dict[str, int] = {}
    for name, fontfile in (
        (fonts.serif_name, fonts.serif_ff),
        (fonts.sans_name, fonts.sans_ff),
        (fonts.table_name, fonts.table_ff),
    ):
        gid = _space_sharing_glyph(fontfile)
        if gid is not None:
            targets[name] = gid
    if not targets:
        return 0
    seen: set[int] = set()
    fixed = 0
    for page in doc:
        try:
            page_fonts = page.get_fonts(full=True)
        except Exception:  # noqa: BLE001
            continue
        for entry in page_fonts:
            xref, resource = entry[0], str(entry[4]) if len(entry) > 4 else ""
            gid = targets.get(resource)
            if gid is None or xref in seen:
                continue
            seen.add(xref)
            try:
                kind, value = doc.xref_get_key(xref, "ToUnicode")
                if kind != "xref":
                    continue
                cmap_xref = int(value.split()[0])
                stream = doc.xref_stream(cmap_xref)
            except Exception:  # noqa: BLE001 — 손상 font dict는 건너뛴다
                continue
            wrong = f"<{gid:04x}> <00a0>".encode()
            right = f"<{gid:04x}> <0020>".encode()
            updated = _TOUNICODE_BFCHAR_RE.sub(
                lambda match: match.group(0).replace(wrong, right)
                .replace(wrong.upper(), right), stream,
            )
            if updated != stream:
                doc.update_stream(cmap_xref, updated)
                fixed += 1
    return fixed


def _write_export_report(job_dir: Path, lang: str, result: PdfExportResult) -> None:
    """UI가 보존·재배치 정보를 읽을 수 있게 리포트를 원자적으로 저장한다."""
    # 캐시된 PDF 요청에서도 UI가 보존/재배치 정보를 읽을 수 있게 별도 리포트를
    # 원자적으로 저장한다. 본문·API 응답·비밀은 포함하지 않는다.
    report_path = job_dir / f"export.{lang}.report.json"
    report_tmp = job_dir / f".export.{lang}.report.{uuid.uuid4().hex}.tmp"
    try:
        report_tmp.write_text(json.dumps(result.report(), ensure_ascii=False), encoding="utf-8")
        report_tmp.replace(report_path)
    except OSError:
        logger.warning("PDF 내보내기 리포트 저장 실패: %s", report_path.name)
    finally:
        report_tmp.unlink(missing_ok=True)


# ── 빌드 격리: export 풀 워커에서 실행 ─────────────────────────────────────
# 빌드는 페이지마다 벡터·텍스트 분석·리댁션·저장을 하는 수십 초짜리 MuPDF 작업이다. 서버
# 프로세스 안에서 돌리면 GIL을 쥐어 같은 프로세스의 OCR 디코드가 31.7→1.0 tok/s로 굶고
# (감사 gap1-metal-real-e2e-2·concurrency-2), 빌드 스레드 N개는 코어 하나를 나눠 쓸 뿐이며
# (가속비 1.00 — concurrency-3·pdf-export-9), 손상 PDF의 MuPDF 크래시가 서버를 죽인다.
# 그래서 export 풀(PDF_EXPORT_MAX_CONCURRENT개)의 워커에서 돌리고 결과(리포트)만 받는다.
# 잡 락·캐시 판정은 호출부(derived)가 부모 프로세스에서 그대로 쥔다.


def _sweep_build_leftovers(directory: Path, patterns: tuple[str, ...]) -> None:
    """종료당한 빌드 워커는 finally를 못 돌린다 — 원자적 교체용 임시 파일을 부모가 지운다.
    같은 잡의 빌드는 잡 락으로 직렬이라 진행 중인 다른 빌드의 파일을 지우지 않는다."""
    for pattern in patterns:
        try:
            leftovers = list(directory.glob(pattern))
        except OSError:
            return
        for leftover in leftovers:
            leftover.unlink(missing_ok=True)


def _memory_error(what: str) -> PdfExportError:
    return PdfExportError(
        f"{what} 중 메모리가 부족했던 것 같습니다 — {pdf_worker.OUT_OF_MEMORY_ADVICE}"
    )


def _run_isolated_build(
    target: str, args: tuple, *, what: str, leftovers: tuple[Path, tuple[str, ...]],
):
    """빌드 작업을 export 풀 워커에서 — 상한 초과·워커 사망·옮길 수 없는 예외는 PdfExportError."""
    timeout = pdf_worker.export_build_timeout()
    try:
        return pdf_worker.run(target, args, pool=pdf_worker.POOL_EXPORT, timeout=timeout)
    except pdf_worker.PdfWorkerTimeout as error:
        _sweep_build_leftovers(*leftovers)
        limit = f"{timeout:g}초" if timeout else "상한"
        raise PdfExportError(
            f"{what}이 시간 상한({limit})을 넘어 중단했습니다 — 지나치게 크거나 복잡한 "
            "PDF입니다 (PDF_EXPORT_BUILD_TIMEOUT_S)"
        ) from error
    except pdf_worker.PdfWorkerCrashed as error:
        _sweep_build_leftovers(*leftovers)
        if error.out_of_memory:
            raise _memory_error(what) from error
        raise PdfExportError(
            f"{what} 중 처리 프로세스가 비정상 종료했습니다 — 손상되었거나 처리할 수 없는 "
            "PDF입니다"
        ) from error
    except PdfExportError:
        raise
    except Exception as error:  # noqa: BLE001 — 메모리가 모자라면 작업의 임포트·오류 처리도 실패한다
        if pdf_worker.out_of_memory(error):
            _sweep_build_leftovers(*leftovers)
            raise _memory_error(what) from error
        if isinstance(error, pdf_worker.PdfWorkerRemoteError):
            raise PdfExportError(f"{what}에 실패했습니다 ({error.type_name})") from error
        raise


def build_translated_pdf(
    job_dir: Path, lang: str, *, fontfile: str = "", output_dir: Path | None = None,
) -> PdfExportResult:
    """source.pdf + layout.json + layout.{lang}.json → export.{lang}.pdf (원자적 교체).

    export 풀 워커에서 실행한다(위 '빌드 격리' — 시간 상한 PDF_EXPORT_BUILD_TIMEOUT_S).
    실패는 전부 PdfExportError(사용자에게 그대로 보여 줄 수 있는 문구)로 낸다.
    """
    return _run_isolated_build(
        "app.pipeline.pdf_export.build:translated_pdf_local",
        (job_dir, lang, fontfile, output_dir),
        what="번역 PDF 생성",
        leftovers=(output_dir or job_dir, (f".export.{lang}.*.tmp",)),
    )


def translated_pdf_local(job_dir: Path, lang: str, fontfile: str = "", output_dir: Path | None = None) -> PdfExportResult:
    """(PDF 워커) build_translated_pdf의 본체.

    실패는 전부 PdfExportError로 낸다. 예전에는 fitz.open만 감싸 페이지 조판·저장 중의
    MuPDF·조판 예외가 그대로 새어 /pdf·/page가 문구 없는 500을 내고 예열 스레드가
    traceback을 남겼다(호출부 derived._call_builder는 MuPDF 예외만 정규화한다). 원래 예외는
    로그와 예외 사슬(__cause__)에 남긴다.
    """
    try:
        return _build_translated_pdf(job_dir, lang, fontfile=fontfile, output_dir=output_dir)
    except Exception as error:  # noqa: BLE001 — MuPDF·조판 예외를 사용자 메시지로 정규화
        # 원인 사슬은 부모 프로세스로 넘어가지 않는다 — 메모리 부족은 여기서 가린다
        starved = pdf_worker.out_of_memory(error)
        if isinstance(error, PdfExportError) and not starved:
            raise
        logger.warning("번역 PDF 생성 실패(lang=%s): %s", lang, type(error).__name__, exc_info=True)
        if starved:
            raise _memory_error("번역 PDF 생성") from error
        raise PdfExportError(
            f"번역 PDF를 만들 수 없습니다 — PDF 처리 중 오류가 났습니다 ({type(error).__name__})"
        ) from error


def _build_translated_pdf(job_dir: Path, lang: str, *, fontfile: str, output_dir: Path | None = None) -> PdfExportResult:
    fitz = quiet_fitz()
    src = job_dir / "source.pdf"
    orig_path = job_dir / "layout.json"
    output_dir = output_dir or job_dir
    trans_path = output_dir / f"layout.{lang}.json"
    for p, msg in (
        (src, "원본 PDF가 없습니다"),
        (orig_path, "레이아웃 정보가 없습니다"),
        (trans_path, "번역 레이아웃이 없습니다 — 먼저 번역을 실행하세요"),
    ):
        if not p.is_file():
            raise PdfExportError(msg)

    orig_page_list = _load_pages(orig_path)
    trans_pages = _load_pages(trans_path)
    _validate_layout_pair(orig_page_list, trans_pages)

    _enrich_source_fonts(src, orig_page_list)

    orig_pages = {p.get("page"): p for p in orig_page_list}
    fonts = _resolve_export_fonts(fontfile)

    result = PdfExportResult(path=output_dir / f"export.{lang}.pdf")
    if fonts.serif_ff is None and fonts.sans_ff is None:
        # 내장 CJK(비임베드 Dotum)는 라틴 포함 전 문자를 1em 전각으로 조판해
        # "R e i n f o r c e m e n t"처럼 자간이 찢어진다. 내보내기는 계속하되
        # (폰트 때문에 실패하지 않는다는 모듈 계약) 품질 열화를 리포트·UI 토스트
        # 파이프라인(report.json → X-UOCR-PDF-Warnings 헤더)으로 드러낸다.
        result.warnings.append(
            "한글 폰트 파일을 찾지 못해 PyMuPDF 내장 CJK(비임베드)로 대체합니다 — "
            "글자 간격 품질이 낮아집니다. 컨테이너에 fonts-noto-cjk를 설치하거나 "
            "PDF_EXPORT_FONT로 폰트 파일을 지정하세요"
        )
    try:
        doc = fitz.open(src)
    except Exception as e:  # noqa: BLE001 — mupdf 예외 타입이 다양함
        raise PdfExportError("원본 PDF를 열 수 없습니다") from e

    # 서브셋 폰트 파일은 doc.save()가 글리프를 임베드할 때까지 살아 있어야 한다.
    # 잡 디렉터리가 아니라 시스템 임시 경로에 둔다 — 강제 종료로 남더라도 잡
    # 산출물 목록을 더럽히지 않고 OS가 청소한다.
    with tempfile.TemporaryDirectory(prefix="uocr-font-") as fontdir:
        fonts = _subset_export_fonts(
            fonts,
            drawable_charset(trans_pages, orig_page_list),
            Path(fontdir),
        )
        _reserve_font_resource_names(doc, fonts)

        # 어느 페이지의 레이아웃이 **다른** 물리 페이지를 설명하는지 먼저 판정한다.
        # 리댁션은 되돌릴 수 없으므로 한 페이지라도 건드리기 전에 알아야 한다.
        misregistered = _unregistered_layout_pages(doc, orig_pages)
        try:
            with trial_pages():  # 조판 시험은 기하가 같은 빈 페이지에서(fitting._trial_page)
                _process_pages(fitz, doc, trans_pages, orig_pages, fonts, result, misregistered)
            tmp = output_dir / f".export.{lang}.{uuid.uuid4().hex}.tmp"
            try:
                _restore_space_tounicode(doc, fonts)
                # 원본의 문서 열기 스크립트·추가 동작·첨부 파일은 번역 PDF로 옮기지 않는다
                # (업로드 PDF는 적대적 입력 — 감사 security-3). garbage가 남은 객체를 버린다.
                stripped = strip_active_content(fitz, doc)
                if stripped:
                    logger.info("번역 PDF에서 원본의 능동 콘텐츠 %d개를 뺐습니다(lang=%s)", stripped, lang)
                # 같은 객체를 합치는 garbage=3은 쓰지 않는다 — 객체를 짝지어 견줘 링크 2만 개에서
                # 14초가 걸리고, 이름이 같은 레이어를 하나로 합쳐 켜진 내용까지 숨겼다. 크기는
                # 객체 스트림이 더 줄인다(견본 논문 802 → 720KB).
                doc.save(tmp, garbage=2, deflate=True, use_objstms=1)
                tmp.replace(result.path)
            except Exception as error:  # noqa: BLE001 — 디스크 만원·삭제된 잡 디렉터리 등
                logger.warning("번역 PDF 저장 실패(lang=%s)", lang, exc_info=True)
                raise PdfExportError(
                    f"번역 PDF를 저장하지 못했습니다 ({type(error).__name__})"
                ) from error
            finally:
                tmp.unlink(missing_ok=True)
        finally:
            doc.close()

    result.warn_missing_glyphs()
    if result.warnings:
        for w in result.warnings[:5]:
            logger.warning("PDF 내보내기: %s", w)
    _write_export_report(output_dir, lang, result)
    return result


def _process_pages(fitz, doc, trans_pages, orig_pages, fonts, result, misregistered) -> None:
    """번역 레이아웃의 페이지를 차례로 조판한다 — 실패는 어느 페이지인지 문구에 남긴다."""
    for tpage in trans_pages:
        pno = tpage.get("page")
        opage = orig_pages.get(pno)
        if not isinstance(pno, int) or not (1 <= pno <= doc.page_count) or opage is None:
            continue
        # 앞에서 읽은 쪽(등록 판정·이전 쪽)의 글꼴·이미지 캐시를 비운다. 리소스를 쪽마다 따로 든
        # 200쪽 합본에서 빌드 201 → 171초, 최대 메모리 409 → 279MB이고 출력은 같다.
        fitz.TOOLS.store_shrink(100)
        try:
            _process_page(fitz, doc[pno - 1], pno, tpage, opage, fonts, result, misregistered)
        except PdfExportError:
            raise
        except Exception as error:  # noqa: BLE001 — 어느 페이지인지 문구에 남긴다
            logger.warning("번역 PDF %d페이지 조판 실패", pno, exc_info=True)
            raise PdfExportError(
                f"{pno}페이지를 번역 PDF로 조판하지 못했습니다 ({type(error).__name__})"
            ) from error


def build_dual_pdf(source_pdf: Path, translated_pdf: Path, out: Path) -> Path:
    """원본·번역 PDF를 페이지별 좌우 대조 스프레드로 원자적으로 묶는다.

    각 출력 페이지는 왼쪽에 원본, 오른쪽에 같은 번호의 번역 페이지를 원래 크기로
    배치한다. 주석·양식 값은 쪽 내용으로 굳히고 웹·메일·전화 링크와 문서 안 이동·책갈피를
    옮긴다(능동 콘텐츠는 뺀다). ``show_pdf_page``를 써서 래스터화하지 않으므로 텍스트 선택·벡터
    그림·원본 해상도를 보존한다. 두 입력의 페이지 수가 다르면 잘못 짝지은 대조본을
    만들지 않고 명시적으로 실패한다. export 풀 워커에서 실행한다(위 '빌드 격리').
    """
    return _run_isolated_build(
        "app.pipeline.pdf_export.build:dual_pdf_local",
        (source_pdf, translated_pdf, out),
        what="원문·번역 대조 PDF 생성",
        leftovers=(out.parent, (f".{out.stem}.*.tmp",)),
    )


# 화면에 그리지 않는 주석 플래그 — Hidden(2)·NoView(32, 인쇄 전용)
_UNSEEN_ANNOT_FLAGS = 2 | 32
# 대조 PDF로 옮기는 URI — 그 밖의 스킴은 스크립트를 돌리거나(javascript:) 공유 폴더의 파일
# (smb:)이나 컴퓨터의 프로그램(ms-msdt:)을 열 수 있다
_LINK_SCHEMES = ("http:", "https:", "mailto:", "tel:")


def _open_as_shown(fitz, path: Path):
    """대조면으로 쓸 문서를 연다 — 주석과 양식 값을 화면에 보이는 그대로 쪽 내용으로 굳히고,
    레이어를 기본 상태로 맞춘다.

    show_pdf_page는 쪽 내용만 옮긴다. 고치는 것은 메모리의 사본이고 파일은 그대로다. 굳히지 못하는
    손상된 주석이 있으면 주석 없이라도 만든다."""
    doc = fitz.open(str(path))
    if doc.needs_pass:
        return doc
    strip_active_content(fitz, doc)
    try:
        _settle_annots(fitz, doc)
        doc.bake()
    except Exception as error:  # noqa: BLE001 — MuPDF 예외 타입이 다양함
        if pdf_worker.out_of_memory(error):
            raise
        logger.warning("대조 PDF: 주석·양식 값을 옮기지 못했습니다: %s", path.name, exc_info=True)
        doc.close()
        doc = fitz.open(str(path))
        strip_active_content(fitz, doc)
    _best_effort("레이어 상태를", None, settle_layers, fitz, doc)
    return doc


def _settle_annots(fitz, doc) -> None:
    """주석·필드를 화면에 보이는 대로 맞춘다 — bake()는 저장된 모양을 있는 그대로 굳힌다.

    인쇄 전용이거나 꺼진 레이어의 것은 뺀다. 값만 바꾸고 모양은 뷰어에 맡긴 양식
    (/NeedAppearances)은 낡은 모양을 버려, 쪽을 읽을 때 MuPDF가 지금 값으로 새로 그리게 한다."""
    mu = fitz.mupdf
    pdoc = mu.pdf_document_from_fz_document(doc.this)
    form = mu.pdf_dict_gets(mu.pdf_dict_gets(mu.pdf_trailer(pdoc), "Root"), "AcroForm")
    redraw = mu.pdf_to_bool(mu.pdf_dict_gets(form, "NeedAppearances"))
    states = LayerStates(mu, pdoc)
    for index in range(doc.page_count):
        annots = mu.pdf_dict_gets(mu.pdf_lookup_page_obj(pdoc, index), "Annots")
        for i in reversed(range(mu.pdf_array_len(annots))):
            annot = mu.pdf_array_get(annots, i)
            flags = mu.pdf_to_int(mu.pdf_dict_gets(annot, "F"))
            layer = mu.pdf_dict_gets(annot, "OC")
            if flags & _UNSEEN_ANNOT_FLAGS or states.hidden(layer):
                mu.pdf_array_delete(annots, i)
                continue
            mu.pdf_dict_dels(annot, "OC")  # 보이는 것으로 정했다 — 굳힐 때 다시 따지지 않게 한다
            if redraw and mu.pdf_to_name(
                mu.pdf_dict_gets_inheritable(annot, "FT")
            ) in ("Tx", "Ch"):
                mu.pdf_dict_dels(annot, "AP")
        doc.load_page(index)  # 모양이 없는 주석은 쪽을 읽을 때 만들어진다


def _jump_target(doc, uri: str | None, is_external: bool):
    """링크·책갈피가 가는 곳 — 웹·메일·전화 주소(str)나 문서 안 (쪽 번호, x, y), 옮기지 않을 것이면 None.

    좌표는 그 쪽의 화면 좌표다. 이름 붙은 목적지는 get_links()의 'to'가 PDF 좌표라 쓰지 않는다."""
    if not uri:
        return None
    if is_external:
        if uri.startswith("file://www."):
            return uri.removeprefix("file://")  # 스킴 없는 주소('www.…')에 MuPDF가 붙인 것
        scheme = re.sub(r"[\x00-\x20]", "", uri).lower()
        return uri if scheme.startswith(_LINK_SCHEMES) else None
    index, x, y = doc.resolve_link(uri)
    if not 0 <= index < doc.page_count:
        return None
    # 자리를 정하지 않은 목적지(/Fit 등)는 NaN이다 — 쪽의 왼쪽 위로 본다
    return index, x if math.isfinite(x) else 0.0, y if math.isfinite(y) else 0.0


def _page_jumps(fitz, doc, index: int) -> list[tuple]:
    """쪽의 링크 [(화면 좌표 사각형, 가는 곳)]."""
    page = doc[index]
    jumps = []
    for link in fitz.mupdf.fz_load_links(page.this):
        box, uri = link.m_internal.rect, link.m_internal.uri
        rect = fitz.Rect(box.x0, box.y0, box.x1, box.y1) & page.rect
        target = _jump_target(doc, uri, fitz.mupdf.fz_is_external_link(uri or ""))
        if target is not None and not rect.is_empty:
            jumps.append((rect, target))
    return jumps


def _write_jumps(fitz, dual, index: int, jumps, spreads: list[tuple[float, float]]) -> None:
    """대조 쪽에 링크를 단다 — jumps는 (사각형, 가는 곳, 오른쪽 면인가), spreads는 쪽마다
    (왼쪽 면 너비, 높이)."""
    left_width, height = spreads[index]
    refs = []
    for rect, target, is_right in jumps:
        x = left_width if is_right else 0.0
        if isinstance(target, str):
            # URI는 ASCII만 담는다 — 그 밖의 글자는 퍼센트 표기로
            uri = "".join(c if " " <= c <= "~" else quote(c, errors="replace") for c in target)
            action = f"/S/URI/URI{fitz.get_pdf_str(uri)}"
        else:
            goal, to_x, to_y = target
            goal_left_width, goal_height = spreads[goal]
            to_x += goal_left_width if is_right else 0.0
            to_y = goal_height - to_y
            action = f"/S/GoTo/D[{dual.page_xref(goal)} 0 R/XYZ {to_x:.2f} {to_y:.2f} 0]"
        xref = dual.get_new_xref()
        dual.update_object(xref, (
            f"<</Type/Annot/Subtype/Link/Border[0 0 0]/Rect[{rect.x0 + x:.2f} "
            f"{height - rect.y1:.2f} {rect.x1 + x:.2f} {height - rect.y0:.2f}]/A<<{action}>>>>"
        ))
        refs.append(f"{xref} 0 R")
    if refs:
        dual.xref_set_key(dual.page_xref(index), "Annots", f"[{' '.join(refs)}]")


def _bookmarks(fitz, doc) -> list[list]:
    """책갈피를 set_toc 형식으로 — 단계·펼침 상태를 지키고, 가는 곳은 왼쪽 면이다."""
    items = []
    stack = [(doc.outline, 1, False)]
    while stack:
        item, level, collapsed = stack.pop()
        if item is None or not item.this.m_internal:  # 책갈피 없는 문서는 빈 껍데기를 준다
            continue
        target = _jump_target(doc, item.uri, item.is_external)
        page_number, dest = -1, {"kind": fitz.LINK_NONE}
        if isinstance(target, str):
            dest = {"kind": fitz.LINK_URI, "uri": target}
        elif target is not None:
            page_number = target[0] + 1
            dest = {"kind": fitz.LINK_GOTO, "to": fitz.Point(target[1], target[2])}
        title = (item.title or "").encode("utf-8", "ignore").decode("utf-8")  # 깨진 글자는 뺀다
        items.append([level, title or " ", page_number, {**dest, "collapse": collapsed}])
        stack.append((item.next, level, collapsed))
        stack.append((item.down, level + 1, not item.is_open))
    return items


def _best_effort(what: str, default, build, *args):
    """링크·책갈피·레이어 상태는 부가 정보다 — 손상돼 읽지 못해도 대조 PDF는 만든다."""
    try:
        return build(*args)
    except Exception as error:  # noqa: BLE001 — MuPDF 예외 타입이 다양함
        if pdf_worker.out_of_memory(error):
            raise
        logger.warning("대조 PDF: %s 옮기지 못했습니다", what, exc_info=True)
        return default


def dual_pdf_local(source_pdf: Path, translated_pdf: Path, out: Path) -> Path:
    """(PDF 워커) build_dual_pdf의 본체."""
    for path, message in (
        (source_pdf, "원본 PDF가 없습니다"),
        (translated_pdf, "번역 PDF가 없습니다 — 먼저 번역 PDF를 생성하세요"),
    ):
        if not path.is_file():
            raise PdfExportError(message)
    # 출력 디렉터리(잡 디렉터리)는 만들지 않는다 — 삭제(DELETE·TTL GC)와 겹친 빌드가
    # parents=True로 meta.json 없는 잡 디렉터리를 되살려 영구 고아를 남겼다.
    if not out.parent.is_dir():
        raise PdfExportError("삭제된 작업입니다 — 대조 PDF를 만들 디렉터리가 없습니다")

    fitz = quiet_fitz()
    source = translated = dual = None
    tmp = out.parent / f".{out.stem}.{uuid.uuid4().hex}.tmp"
    placed = tmp.with_suffix(".placed.tmp")  # 링크·책갈피를 달기 전의 쪽들
    try:
        source = _open_as_shown(fitz, source_pdf)
        translated = _open_as_shown(fitz, translated_pdf)
        if source.needs_pass or translated.needs_pass:
            raise PdfExportError("암호화된 PDF는 원문·번역 대조 내보내기를 지원하지 않습니다")
        if source.page_count != translated.page_count:
            raise PdfExportError(
                "원본과 번역 PDF의 페이지 수가 일치하지 않아 대조 PDF를 만들 수 없습니다"
            )
        if source.page_count == 0:
            raise PdfExportError("페이지가 없는 PDF는 대조 내보내기를 지원하지 않습니다")

        # 링크·책갈피의 좌표는 아래에서 회전을 풀기 전의 화면 좌표다
        jumps = [
            [
                (rect, target, half is translated)
                for half in (source, translated)
                for rect, target in _best_effort(
                    f"{index + 1}쪽의 링크를", [], _page_jumps, fitz, half, index)
            ]
            for index in range(source.page_count)
        ]
        bookmarks = _best_effort("책갈피를", [], _bookmarks, fitz, source)
        spreads = []
        dual = fitz.open()
        for index in range(source.page_count):
            left = source[index].rect
            right = translated[index].rect
            left_width, left_height = float(left.width), float(left.height)
            right_width, right_height = float(right.width), float(right.height)
            if min(left_width, left_height, right_width, right_height) <= 0:
                raise PdfExportError(f"{index + 1}페이지 크기를 읽을 수 없습니다")

            page_height = max(left_height, right_height)
            page = dual.new_page(width=left_width + right_width, height=page_height)
            spreads.append((left_width, page_height))
            for half, area in (
                (source, fitz.Rect(0, 0, left_width, left_height)),
                (translated, fitz.Rect(left_width, 0, left_width + right_width, right_height)),
            ):
                # show_pdf_page()는 원본 페이지의 /Rotate를 승계하지 않는다 — 열린 사본에서
                # 회전을 풀고 그만큼 돌려 놓아 화면에 보이던 방향·자르기 그대로 들어가게 한다.
                rotation = half[index].rotation
                half[index].set_rotation(0)
                page.show_pdf_page(area, half, index, rotate=-rotation)
            # 대조할 두 면을 명확히 나누는 1pt 중앙선. 참조 Doclingo 대조 PDF와
            # 같은 구조이며 페이지 여백 안에만 있으므로 원문 콘텐츠를 가리지 않는다.
            page.draw_line(
                fitz.Point(left_width, 0),
                fitz.Point(left_width, page_height),
                color=(0, 0, 0),
                width=1,
            )

        _best_effort("레이어 상태를", None, declare_hidden_layers, fitz, dual)
        dual.save(str(tmp), garbage=3, deflate=True)
        if bookmarks or any(jumps):
            # 중복 제거(garbage=3)는 객체를 서로 견줘 수의 제곱으로 느려진다 — 링크·책갈피는
            # 쪽만 저장해 다시 연 뒤에 단다(양면 합쳐 링크 2만 개에서 30초 → 3초).
            dual.close()
            dual = None
            tmp.replace(placed)
            dual = fitz.open(str(placed), filetype="pdf")
            for index, page_jumps in enumerate(jumps):
                _write_jumps(fitz, dual, index, page_jumps, spreads)
            if bookmarks:
                _best_effort("책갈피를", 0, dual.set_toc, bookmarks, 0)
            dual.save(str(tmp), garbage=1)
        tmp.replace(out)
        return out
    except PdfExportError:
        raise
    except Exception as error:  # noqa: BLE001 — MuPDF 오류를 사용자 메시지로 정규화
        if pdf_worker.out_of_memory(error):
            raise _memory_error("원문·번역 대조 PDF 생성") from error
        raise PdfExportError("원문·번역 대조 PDF를 만들 수 없습니다") from error
    finally:
        if dual is not None:
            dual.close()
        if translated is not None:
            translated.close()
        if source is not None:
            source.close()
        tmp.unlink(missing_ok=True)
        placed.unlink(missing_ok=True)
