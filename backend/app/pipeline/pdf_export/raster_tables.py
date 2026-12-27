"""스캔(래스터) 표의 셀 격자 — 원문 픽셀의 빈 띠로 실제 열·행 경계를 찾는다.

텍스트 레이어가 없는 표 이미지에서는 셀 검색(search_for)이 아무것도 찾지 못해 격자가
균등 분할로 떨어진다. born-digital 표는 원문 span 단위로 지우므로 격자가 어긋나도 번역
위치만 틀리지만, 스캔 표는 바뀐 셀의 영역을 바탕색으로 **덮는다**. 균등 격자로 덮으면
바뀌지 않은 이웃 셀의 글자와 괘선이 영구히 지워졌다(감사 pdf-1: 열 폭 50/90/340pt 표에서
'DOI' 머리글이 사라지고 괘선이 끊겼으며, 번역은 엉뚱한 열에 찍혔다).

그래서 표 영역을 렌더해(표시 공간)
 1) 표 폭·높이의 상당 부분을 잇는 긴 어두운 선분을 괘선으로 떼어 내고,
 2) 남은 글자 잉크의 가로 투영으로 줄 띠(→ 행)를, 세로 투영의 빈 띠로 열 경계를 찾고
    (괘선이 지나가는 빈 띠는 무조건 경계이고, 통째로 빈 열은 세로 괘선으로만 찾는다),
 3) HTML 셀 구조와 맞는지 검증한다 — 글자가 있는 셀마다 잉크가 있고, 서로 다른 셀
    사이 경계를 가로지르는 잉크가 없고, 고른 경계가 단어 사이 간격(여러 줄 셀이면
    행간)보다 뚜렷이 넓어야 하며, 셀의 잉크 폭이 글자 수에 비해 터무니없이 넓지
    않아야 한다(이웃 칸 글자를 품었다는 뜻).
하나라도 어긋나면 None — 호출부는 표 전체를 덮지 않고 원문 그대로 보존한다.

덮개는 셀 사각형이 아니라 **셀 안 글자 잉크의 bbox(+여유)** 다. 괘선 픽셀은 잉크에서
빠져 있고 덮개도 괘선을 넘지 않게 자르므로, 바뀐 셀의 글자만 지워진다.

평판·급지 스캐너의 페이지는 0.2~1.5도쯤 기울어 있다. 기운 괘선은 픽셀 행 하나를 길게
잇지 못해 글자 잉크로 남고 행 띠를 모두 이어 버렸다. 그래서 표의 기울기를 먼저 재고,
기울었으면 **바로 세워 다시 렌더한 사본**에서 같은 분석을 한 뒤 결과를 페이지로 되돌린다.
번역은 똑바로 찍으므로 셀 사각형은 기운 셀 안에 드는 것만 쓰고(`place`), 덮개는 기운
글자 띠를 따라가는 짧은 사각형 여러 장으로 나눈다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from statistics import median

from ..pdf import quiet_fitz
from .constants import _MIN_FONT_PT, _SINGLE_LINE_SCALES
from .fitting import _plan_single_line
from .fonts import _metrics_font, _text_ink_bounds
from .geometry import _ink_collides, _subtract_rect
from .models import _TableCell, _TextFitPlan
from .text import _plain_text

# 분석 렌더 배율. 144dpi면 8pt 글자도 획이 2px 이상이라 빈 띠와 잉크가 갈린다.
_ZOOM = 2.0
# 스캔의 픽셀을 두 배 이상 키우는 렌더는 MuPDF가 보간 없이 네모로 늘린다. 돌린 렌더에서는 괘선의
# 계단이 2px가 되어 괘선 밖에 글자처럼 남으므로, 배율을 그 바로 아래로 낮춘다. 픽셀 하나를 1pt로
# 적은 쪽이 그렇다. 스캔이 그보다 거칠면 낮춘 렌더에서 가는 괘선이 사라지므로 그대로 둔다.
_MAX_ENLARGE = 1.99
_MIN_TILTED_ZOOM = 1.8
# OCR bbox는 0–999 정수 좌표라 가장자리 글리프를 1pt쯤 자르기도 한다 — 그만큼 더 본다.
_CLIP_PAD_PT = 1.5
# 이보다 적은 어두운 픽셀만 있는 줄·열은 비어 있다고 본다(스캔 티끌).
_MIN_PROJ_PX = 2
# 바탕 밝기의 이 비율보다 어두우면 잉크다. 흰 종이(250)면 155, 바랜 종이(228)면 141 —
# 글자(20~80)와 옅은 셀 음영(≥180)이 둘 다 이 문턱의 반대편에 온다.
_DARK_RATIO = 0.62
# 괘선: 이만큼 이어진 어두운 런. 글자 획(가장 긴 것이 대시·'T'의 가로획 1em 남짓)보다
# 훨씬 길고, 부분 괘선(cmidrule)도 잡히도록 표 폭의 일부만 요구한다.
_HRULE_MIN_PT = 18.0
_HRULE_MIN_FRACTION = 0.15
_VRULE_MIN_PT = 16.0
_VRULE_MIN_FRACTION = 0.45
# 위아래 가로 괘선을 잇는 세로 토막은 짧아도 괘선이다. 번진 가장자리까지 이 굵기와 토막 길이의 이 비율을
# 모두 넘으면 칠한 칸이다.
_LINK_MAX_PT = 5.0
_LINK_MAX_ASPECT = 0.25
# i·j의 점, 악센트처럼 같은 줄인데 몇 px 떨어진 잉크를 한 줄 띠로 합치는 간격.
_BAND_MERGE_PT = 1.0
# 표 옆 문단의 글자·단어 사이처럼, 세로 투영에서 한 덩어리로 보는 간격.
_LETTER_GAP_PT = 3.0
# 이보다 잉크가 적은 줄 띠는 티끌로 버린다.
_MIN_BAND_INK_PX = 6
# 고른 경계(열 사이·행 사이 빈 띠)는 고르지 않은 것(단어 사이·여러 줄 셀의 행간)보다
# 이만큼 넓어야 한다 — 그렇지 않으면 어느 쪽이 경계인지 픽셀만으로는 모른다.
_GAP_MARGIN = 1.25
_GAP_MARGIN_PX = 2
# 열을 나누는 세로 괘선은 (가로 병합이 없는) 행 높이의 이 비율을 넘게 지난다 — 입력란의 옆변은 그러지
# 않는다. 이만큼 가까운 두 줄은 이중선이다.
_COLUMN_RULE_SHARE = 0.7
_DOUBLE_RULE_PT = 3.0
# 한 줄의 글자가 괘선의 양옆에 이만큼 바짝 붙어 있으면 괘선을 넘어간 글이다.
_CROSSING_GAP_PT = 1.5
# 글자가 있는 셀이 가져야 할 최소 잉크(마침표 하나 남짓).
_MIN_CELL_INK_PX = 3
# 셀 잉크 폭/글자 수가 표의 중앙값보다 이 배수 넘게 크면 이웃 칸 글자를 품은 것이다.
_WIDTH_PER_CHAR_RATIO = 3.0
_WIDTH_CHECK_MIN_CHARS = 3
# 덮개 여유 — 안티앨리어싱 가장자리와 임계값 아래의 옅은 획 끝까지 덮는다. 글자가 큰 쪽은 작게 줄여
# 보므로 여유도 글자만큼 키운다 — 그대로면 줄여 볼 때 글자 끝이 덮개 밖으로 번진다.
_INK_PAD_PT = 1.0
# 번역 글자와 괘선·열 경계 사이에 남길 간격. 조판 충돌 판정이 글자 상자를 위아래로
# 0.5pt 넓혀 보므로 그보다 커야 괘선 바로 아래 셀이 늘 '충돌'로 떨어지지 않는다.
_RULE_TEXT_GAP_PT = 0.75
_CELL_EDGE_PAD_PT = 2.0
# 기운 표의 셀 사각형은 기울기만큼 높이를 이미 내줬고 괘선을 장애물로 세지 않는다.
_TILT_RULE_TEXT_GAP_PT = 0.4
# baseline: 줄 띠에서 가로 투영이 정점의 이 비율 이상인 마지막 픽셀 줄. 그 아래는
# 디센더(g·p·y의 가는 획)뿐이라 투영이 뚝 떨어진다.
_BASELINE_DENSITY = 0.35
# 줄 띠 윗변~baseline(대문자·어센더·숫자의 높이) 대비 글자 크기. 셋 다 약 0.68em이고
# 144dpi 분석의 번짐(≈0.25pt)을 더하면 0.71em이다. 띠 전체 높이는 디센더가 있는 행과
# 없는 행이 0.68em/0.9em로 갈려 크기 추정에 쓰지 않는다(실측: 같은 표에서 ±15%).
_ASCENT_EM = 0.71
# 기울기 탐색 범위(±3도)와 투영을 모으는 세로 조각의 폭.
_MAX_TILT = math.tan(math.radians(3.0))
_TILT_STRIP_PX = 8
# 표가 이보다 넓으면(px) 줄인 사본에서 기울기를 먼저 찾는다 — 탐색 비용은 폭의 제곱에 비례한다.
# A4 가로(1684px)까지는 줄이지 않는다.
_TILT_SEARCH_PX = 1700
# 바탕의 이 비율보다 밝으면 종이(와 스캔 잡음)다. 기울기는 흐린 괘선의 농도 중심으로
# 재므로 잉크 문턱(_DARK_RATIO)보다 옅은 픽셀까지 센다.
_PAPER_RATIO = 0.85
# 괘선이 표 폭에서 이만큼(px) 넘게 어긋나야 기운 것이다. 바른 스캔의 실측은 0.02px 이하다.
_TILT_MIN_DRIFT_PX = 0.4
# 괘선 하나를 따라가는 창의 반높이(px).
_TILT_WINDOW_PX = 4
# 괘선의 농도 중심이 직선에서 이만큼(px) 벗어나는 것은 픽셀 격자에 걸친 계단이다.
_TILT_FIT_SLACK_PX = 0.25
# 괘선으로 재지 못해 투영만 볼 때: 날카로움(제곱합)이 바른 투영보다 이만큼 높아야 한다.
_TILT_MIN_GAIN = 1.05
# 바로 세운 렌더의 흐린 괘선: 세 행의 농도 합이 검정 한 행의 이 비율 이상이면 선 후보다.
# 0.2pt 밝은 회색(70%) 괘선이 0.12다.
_FAINT_RULE_LEVEL = 0.10
# 후보는 이만큼(px) 떨어진 위아래 행에 잉크가 이 비율(평균 창에서 1px)까지만 있는 곳이다. 글자
# 획은 넘고, 옅은 셀 음영과 가로지르는 가는 세로 괘선은 넘지 않는다.
_FAINT_RULE_REACH_PX = 3
_FAINT_RULE_BLANK = 0.06
# 가장 짙은 행은 위아래보다 이만큼 짙어야 한다 — 셀 음영의 경계는 선이 아니다.
_FAINT_RULE_PEAK = 0.03
# 후보는 선을 따라 앞뒤 이만큼(px) 평균한 농도로 본다 — 잡음과 JPEG 얼룩을 누른다.
_FAINT_RULE_HALF_PX = 8
# 괘선은 끊기지 않는다: 3px 평균이 어디서도 그 선 농도의 이 비율 아래로 꺼지지 않는다. 실측한
# 최솟값은 괘선이 0.9(잡음 낀 가장 흐린 선은 0.5), 여러 행에 겹쳐 선 글자 세로획은 0.05다.
_RULE_SOLID = 0.4
# 두 가로 괘선 사이가 이보다 낮으면(px) 그 사이의 흐린 세로선은 찾지 않는다.
_FAINT_LINK_MIN_PX = 12
# 쪽 전체를 여러 배열로 계산하는 단계는 이만큼(행)씩 나눠 메모리를 묶는다.
_CHUNK_ROWS = 512
# 기운 띠를 똑바른 사각형으로 나눠 덮을 때 한 장이 띠 밖으로 나가도 되는 높이. 글자가
# 괘선에 이보다 가까우면 그 틈만큼으로 줄인다(하한까지) — 덮개는 괘선에 닿지 않는다.
_TILT_STEP_PT = 0.4
_TILT_MIN_STEP_PT = 0.15
# 글자가 이보다 크면(픽셀 하나가 1pt인 스캔 쪽) 조각도 그 비율로 키운다 — 조각 수가 쪽의 크기가
# 아니라 표의 셀 수를 따른다.
_TILT_STEP_FONT_PT = 14.0
# 이웃한 덮개 조각이 겹치는 폭 — 딱 맞대면 안티앨리어싱된 이음매로 원문이 비친다.
_TILT_LAP_PT = 0.5
# 덮개 조각이 표 하나에서 이보다 많으면 지우는 데 몇 분이 걸린다(3만 개에 40초쯤) — 표를 보존한다.
# 글자가 괘선에 붙은 3도 기운 A4 표가 한 쪽을 다 채워도 넘지 않는다.
_MAX_TABLE_STRIPS = 30_000
# 괘선 상자에서 가장 짙은 행의 이 비율에 못 미치는 행은 선이 아니라 상자의 여백이다.
_RULE_CORE = 0.3
# 바른 괘선 바로 옆 행에서 이 비율(괘선의 짙기, 글자는 바탕의 밝기)을 넘어야 비치는 것으로 본다.
_RULE_FADE = 0.1
# 괘선에 닿은 디센더의 끝은 이만큼(px, 큰 글자는 em 비율)까지 덮개 밖에 남아도 된다.
_MAX_TICK_PX = 4
_MAX_TICK_EM = 0.2
# 기운 괘선에 닿은 디센더의 획은 끝까지 더 덮는다 — 그 획은 같은 행의 다른 곳보다 바탕의 이 비율
# 넘게 짙고, 덮개는 괘선 짙기의 이 비율까지만 가져간다.
_TICK_DARK = 0.15
_TICK_RULE_SHARE = 0.1
# 그 덮개의 최소 변(px) — 더 작은 조각은 내보낼 때 버려진다(build의 _RASTER_ERASE_MIN_PIECE_PT).
_TICK_MIN_PX = 4.0
# 덮개나 필드 밑에서 이만큼(px)까지의 잉크는 글자의 번진 가장자리다.
_MAX_LOST_INK_PX = 3
# 필드가 글자의 가장자리를 이보다 많이 가리면 번역 옆에 비친다 — 픽셀마다 짙기와 걸친 넓이를 곱한 합이다.
_MAX_LOST_EDGE = 0.6
# 스캔에 인쇄된 입력란의 선: 이보다 얇고, 가로줄은 이보다 길며, 옆변은 필드 높이의 이 비율을 넘는다.
_FIELD_LINE_MAX_PT = 2.0
_FIELD_LINE_MIN_PT = 12.0
_FIELD_EDGE_SHARE = 0.8
# 필드 밑의 이보다 작은 점은 점선이나 티끌이다.
_FIELD_SPECK_PT = 2.5
# 인쇄된 입력란의 네모는 필드와 이만큼까지 어긋나거나 크기가 다르고, 변의 길이는 필드의 이 비율을,
# 선 굵기와 둥근 모서리는 필드 짧은 변의 이 비율을 기준으로 가린다.
_FIELD_FRAME_REACH_PT = 9.0
_MARK_FRAME_REACH_PT = 6.0
_FIELD_FRAME_SHARE = 0.4
_FIELD_FRAME_THICK = 0.25
_FIELD_FRAME_CORNER = 0.3
# 필드보다 길게 이어진 줄에 붙은 눈금은 필드의 양옆 이만큼까지만 찾는다.
_FIELD_LINE_MARGIN_PT = 1.5


@dataclass(frozen=True)
class RasterTableGrid:
    """래스터 표 한 개의 격자. 사각형은 모두 비회전 PDF 좌표다(셀 순서 = HTML 셀 순서)."""

    # 번역을 앉힐 셀 사각형(괘선·열 경계 안쪽, 정렬에 맞춰 원문 글자 자리에 붙인다).
    cell_rects: tuple
    # 셀 안 원문 글자 잉크를 덮을 사각형. 잉크가 없는 셀은 None.
    ink_rects: tuple
    # 0=왼쪽, 1=가운데, 2=오른쪽 — 원문 잉크가 그 열 안에서 놓인 자리.
    aligns: tuple
    # 래스터 괘선 — 번역이 그 위에 찍히지 않게 장애물로 쓴다. 기운 표에서는 비어 있다:
    # 기운 선의 똑바른 상자는 옆 행까지 막으므로 `place`가 괘선 안쪽만 내준다.
    rule_rects: tuple
    # 원문 글자 크기 추정(pt). 모르면 None.
    font_pt: float | None
    # 셀 첫 줄의 원문 baseline — **표시 공간** y(pt). 한 줄 번역을 같은 행의 남는 영어와
    # 같은 높이에 앉힐 때 쓴다. 잉크가 없는 셀은 None.
    baselines: tuple = ()
    # 셀마다 원문 잉크를 덮는 사각형들 — 기운 글자를 따라가거나(`ink_rects`는 그 합의 상자다), 괘선에 닿은
    # 디센더의 끝을 더 덮는다. 바른 표에서 `ink_rects` 하나로 다 덮이는 셀은 비어 있다.
    cover_rects: tuple = ()
    # 기운 표에서만: 바로 세운 좌표의 (x0, y0, x1, y1) 셀 상자와 그 좌표계.
    tilted_cells: tuple = ()
    tilt: "_Tilt | None" = None
    # 가로 괘선이 글자를 가로질러, 덮개가 글자의 일부만 덮는 셀의 인덱스.
    cut_cells: frozenset = frozenset()
    # 글자 옆에 인쇄된 체크 상자가 하나 있어, 셀 사각형이 상자가 아니라 글자에서 시작하는 셀의 인덱스.
    beside_marks: frozenset = frozenset()
    # 셀 글자의 실제 픽셀 — 덮개가 잘리거나 양식 필드에 가린 글자를 가려낸다.
    glyphs: "_CellGlyphs | None" = field(default=None, compare=False, repr=False)

    def area(self, page, index: int):
        """셀의 자리를 감싼 표시 공간의 사각형 — 기운 표의 `cell_rects`는 원문 폭까지만이다."""
        if self.tilt is None:
            return self.cell_rects[index] * page.rotation_matrix
        x0, y0, x1, y1 = self.tilted_cells[index]
        shown = quiet_fitz().Rect(self.tilt.shown(x0, y0), self.tilt.shown(x0, y0))
        for corner in ((x1, y0), (x0, y1), (x1, y1)):
            shown.include_point(self.tilt.shown(*corner))
        return shown

    def place(self, index: int, width: float = math.inf):
        """폭 `width`pt인 글이 들어갈 셀 안 사각형(기본은 셀 전체 폭). 높이가 없으면 빈 사각형.

        글은 똑바로 찍히고 셀은 기울어 있으므로, 넓게 쓸수록 쓸 수 있는 높이가 준다 —
        필요한 폭만큼만 잘라야 넓은 셀에서도 높이가 남는다.
        """
        if self.tilt is None:
            return self.cell_rects[index]
        return self.tilt.inner_rect(self.tilted_cells[index], self.aligns[index], width)

    def baseline(self, index: int, x: float) -> float | None:
        """셀 첫 줄의 원문 baseline이 표시 공간 x에서 지나는 y."""
        base = self.baselines[index] if self.baselines else None
        if base is None or self.tilt is None:
            return base
        return self.tilt.line_y(base, x)

    def clear_of(self, pieces, keep_out, *, same_sheet: bool) -> list:
        """덮개 조각들에서 남길 블록의 영역 `keep_out`을 뺀 것.

        기운 블록을 감싼 똑바른 상자의 귀퉁이는 그 블록이 아니라 표의 자리일 수 있다.
        `same_sheet`면 함께 기운 것이므로 상자 안의 기운 사각형만 뺀다.
        """
        if self.tilt is not None and same_sheet:
            core = self.tilt.leaning_box(keep_out)
            holes = [self.tilt.overlap(piece, core) for piece in pieces]
        else:
            holes = [keep_out] * len(pieces)
        return [
            part for piece, hole in zip(pieces, holes)
            for part in ([piece] if hole is None else _subtract_rect(piece, hole))
        ]

    def loses_glyphs(self, index: int, before, after) -> bool:
        """덮개 `before`가 `after`로 줄면 셀의 원문 글자가 덮이지 않고 남는가."""
        if self.glyphs is None:
            return False
        xs, ys = self.glyphs.page_points(index)
        lost = _inside_any(xs, ys, before) & ~_inside_any(xs, ys, after)
        return int(lost.sum()) > _MAX_LOST_INK_PX

    def under_field(self, page, index: int, field_rect, border: float, *, mark: bool) -> bool:
        """양식 필드(테두리 폭 `border` 포함)가 셀의 원문 글자를 덮는가. `mark`는 체크 상자다."""
        cover = self.ink_rects[index]
        if (
            self.glyphs is None or cover is None
            or field_rect.x0 - border >= cover.x1 or field_rect.x1 + border <= cover.x0
            or field_rect.y0 - border >= cover.y1 or field_rect.y1 + border <= cover.y0
        ):
            return False
        return self.glyphs.under_field(page, index, field_rect, border, mark)


def _inside_any(xs, ys, rects):
    """점마다 `rects` 중 하나에 드는가."""
    import numpy as np

    out = np.zeros(xs.shape, dtype=bool)
    for rect in rects:
        out |= (xs >= rect.x0) & (xs <= rect.x1) & (ys >= rect.y0) & (ys <= rect.y1)
    return out


@dataclass(frozen=True)
class _CellGlyphs:
    """셀마다의 원문 잉크 픽셀(괘선과 인쇄된 입력란의 네모는 빠져 있다)."""

    ink: object
    # 셀의 덮개가 차지하는 px 상자 (x0, y0, x1, y1) — 이 밖의 잉크는 이웃 칸의 것이다.
    cells: tuple
    # 분석 px → 페이지
    frame: "_Tilt"
    # 분석 렌더의 밝기
    gray: object

    def _pixels(self, index: int):
        """(셀의 잉크 마스크, 잉크 픽셀의 셀 안 행·열, 표시 공간 x·y)."""
        import numpy as np

        x0, y0, x1, y1 = self.cells[index]
        ink = self.ink[y0:y1, x0:x1]
        rows, cols = np.nonzero(ink)
        return ink, rows, cols, self.frame.shown(cols + x0 + 0.5, rows + y0 + 0.5)

    def page_points(self, index: int):
        """셀 잉크 픽셀의 페이지 좌표 (x 배열, y 배열)."""
        _ink, _rows, _cols, (xs, ys) = self._pixels(index)
        to_page = self.frame.to_page
        return (
            xs * to_page.a + ys * to_page.c + to_page.e,
            xs * to_page.b + ys * to_page.d + to_page.f,
        )

    def under_field(self, page, index: int, field_rect, border: float, mark: bool) -> bool:
        """필드 자리의 잉크 중 스캔에 인쇄된 입력란(테두리·밑줄·체크 표시)과 티끌이 아닌 것이
        있는가."""
        import numpy as np

        zoom = self.frame.zoom
        shown = field_rect * page.rotation_matrix
        shown.normalize()
        ink, rows, cols, (xs, ys) = self._pixels(index)
        zone = shown + (-border, -border, border, border)
        covered = _inside_any(xs, ys, [zone])

        # 입력란의 선: 어디에 있든 긴 가로줄과, 필드 높이만큼 이어진 필드 옆변의 세로줄.
        thick = int(_FIELD_LINE_MAX_PT * zoom) + 1
        across = max(1, int(min(_FIELD_LINE_MIN_PT, shown.width * _FIELD_EDGE_SHARE) * zoom))
        down = max(1, int(shown.height * _FIELD_EDGE_SHARE * zoom))
        level = _long_runs(_grown(ink), across) & ~_long_runs(ink.T, thick).T
        upright = _long_runs(_grown(ink.T), down).T & ~_long_runs(ink, thick)
        side = np.zeros_like(ink)
        edge = np.minimum(np.abs(xs - shown.x0), np.abs(xs - shown.x1)) <= border + 0.5
        side[rows[edge], cols[edge]] = True
        lines = level | (upright & side)
        lines = _grown(_grown(lines).T).T

        inside = np.zeros_like(ink)
        inside[rows[covered], cols[covered]] = True
        left = ink & ~lines
        if self._edge_under(index, zone, left & ~inside, lines):
            return True
        if int(covered.sum()) <= _MAX_LOST_INK_PX:
            return False
        speck = _FIELD_SPECK_PT * zoom
        for y, x in zip(*np.nonzero(left & inside)):
            if not left[y, x]:
                continue
            blob_rows, blob_cols = _take_blob(left, int(y), int(x))
            if (
                blob_rows.max() - blob_rows.min() < speck
                and blob_cols.max() - blob_cols.min() < speck
            ):
                continue
            hidden = int(inside[blob_rows, blob_cols].sum())
            if mark and hidden == len(blob_rows):
                continue                     # 체크 상자 자리에 인쇄된 상자·동그라미·체크 표시
            if hidden > _MAX_LOST_INK_PX:
                return True
        return False

    def _edge_under(self, index: int, zone, letters, lines) -> bool:
        """표시 공간의 `zone`이, 그 밖에 있는 글자 `letters`의 가장자리를 눈에 띌 만큼 가리는가.

        덮개는 `zone` 앞에서 잘리므로, 잉크 문턱보다 옅은 픽셀이나 반쯤 걸친 픽셀도 번역 옆에 비친다.
        """
        import numpy as np

        x0, y0, x1, y1 = self.cells[index]
        near = letters
        for _ in range(2):
            near = _grown(_grown(near).T).T
        rows, cols = np.nonzero(near & ~lines)
        xs, ys = self.frame.shown(cols + x0 + 0.5, rows + y0 + 0.5)
        half = 0.5 / self.frame.zoom
        share = (
            np.clip(np.minimum(xs + half, zone.x1) - np.maximum(xs - half, zone.x0), 0, None)
            * np.clip(np.minimum(ys + half, zone.y1) - np.maximum(ys - half, zone.y0), 0, None)
        ) * self.frame.zoom ** 2
        if not share.any():
            return False
        gray = self.gray[y0:y1, x0:x1]
        paper = float(np.median(gray[~self.ink[y0:y1, x0:x1]]))
        depth = np.clip(_PAPER_RATIO - gray[rows, cols] / paper, 0, None)
        return float((share * depth).sum()) > _MAX_LOST_EDGE


def _take_blob(mask, y: int, x: int):
    """`mask`에서 (y, x)와 이어진(8방향) 덩어리를 지우고 그 픽셀의 (행 배열, 열 배열)을 낸다."""
    import numpy as np

    height, width = mask.shape
    mask[y, x] = False
    stack, rows, cols = [(y, x)], [], []
    while stack:
        y, x = stack.pop()
        rows.append(y)
        cols.append(x)
        for near_y in range(max(0, y - 1), min(height, y + 2)):
            for near_x in range(max(0, x - 1), min(width, x + 2)):
                if mask[near_y, near_x]:
                    mask[near_y, near_x] = False
                    stack.append((near_y, near_x))
    return np.array(rows), np.array(cols)


@dataclass(frozen=True)
class _Tilt:
    """바로 세운 분석 픽셀 좌표와 페이지 좌표 사이의 변환."""

    cos: float
    sin: float
    origin_x: int
    origin_y: int
    to_page: object                     # page.derotation_matrix
    zoom: float                         # 바로 세운 px / 표시 공간 pt

    def shown(self, x: float, y: float) -> tuple[float, float]:
        """바로 세운 px → 표시 공간 pt."""
        u, v = (self.origin_x + x) / self.zoom, (self.origin_y + y) / self.zoom
        return u * self.cos - v * self.sin, u * self.sin + v * self.cos

    def line_y(self, v: float, x: float) -> float:
        """바로 세운 좌표에서 높이 `v`pt인 가로줄이 표시 공간 x에서 지나는 y."""
        return (v + x * self.sin) / self.cos

    def line_at(self, px: float, axis: int, along: float) -> float:
        """바로 세운 px에서 x(`axis` 0)나 y(1)가 `px`인 줄이, 표시 공간의 다른 좌표 `along`에서
        지나는 자리."""
        if axis == 1:
            return self.line_y((self.origin_y + px) / self.zoom, along)
        return ((self.origin_x + px) / self.zoom - along * self.sin) / self.cos

    def _page_rect(self, x0, y0, x1, y1):
        rect = quiet_fitz().Rect(x0, y0, x1, y1) * self.to_page
        rect.normalize()
        return rect

    def _upright(self, x: float, y: float) -> tuple[float, float]:
        """표시 공간 pt → 바로 세운 px(`shown`의 역)."""
        return (
            (x * self.cos + y * self.sin) * self.zoom - self.origin_x,
            (y * self.cos - x * self.sin) * self.zoom - self.origin_y,
        )

    def leaning_box(self, rect) -> tuple[float, float, float, float]:
        """페이지 사각형 `rect`가 감싼, 표와 함께 기운 상자(바로 세운 px)."""
        shown = rect * ~self.to_page
        shown.normalize()
        x0, y0, x1, y1 = self.unwrap(shown)
        # 상자가 기운 내용을 다 감싸지 못했어도 그 가운데 줄은 그 블록의 자리다.
        x, y, least = (x0 + x1) / 2, (y0 + y1) / 2, _ZOOM
        return min(x0, x - least), min(y0, y - least), max(x1, x + least), max(y1, y + least)

    def loose_box(self, rect) -> tuple[float, float, float, float]:
        """페이지 사각형 `rect`가 기울기 전의 크기로 잰 상자일 때의, 표와 함께 기운 상자(바로 세운 px)."""
        shown = rect * ~self.to_page
        shown.normalize()
        x, y = self._upright((shown.x0 + shown.x1) / 2, (shown.y0 + shown.y1) / 2)
        half_w, half_h = shown.width * self.zoom / 2, shown.height * self.zoom / 2
        return x - half_w, y - half_h, x + half_w, y + half_h

    def unwrap(self, shown) -> tuple[float, float, float, float]:
        """기운 상자를 감싼 표시 공간의 `shown`에서 그 상자 자신(바로 세운 px)을 되찾는다."""
        double = self.cos * self.cos - self.sin * self.sin
        half_w = (shown.width * self.cos - shown.height * abs(self.sin)) / double * self.zoom / 2
        half_h = (shown.height * self.cos - shown.width * abs(self.sin)) / double * self.zoom / 2
        x, y = self._upright((shown.x0 + shown.x1) / 2, (shown.y0 + shown.y1) / 2)
        return x - half_w, y - half_h, x + half_w, y + half_h

    def overlap(self, piece, box):
        """작은 페이지 사각형 `piece`와 기운 상자 `box`가 겹친 자리(페이지 좌표). 없으면 None."""
        shown = piece * ~self.to_page
        shown.normalize()
        corners = [self._upright(x, y) for x in (shown.x0, shown.x1) for y in (shown.y0, shown.y1)]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        x0, y0 = max(min(xs), box[0]), max(min(ys), box[1])
        x1, y1 = min(max(xs), box[2]), min(max(ys), box[3])
        if x1 <= x0 or y1 <= y0:
            return None
        corners = [self.shown(x, y) for x in (x0, x1) for y in (y0, y1)]
        xs, ys = [c[0] for c in corners], [c[1] for c in corners]
        return self._page_rect(min(xs), min(ys), max(xs), max(ys))

    def inner_rect(self, box, align: int, width: float):
        """기운 상자 안에 완전히 드는, 정렬 쪽에 붙은 폭 `width`pt의 똑바른 사각형."""
        x0, y0, x1, y1 = box
        span = min(x1 - x0, max(1.0, width * self.zoom / self.cos))
        if align == 1:
            x0, x1 = (x0 + x1 - span) / 2, (x0 + x1 + span) / 2
        elif align == 2:
            x0 = x1 - span
        else:
            x1 = x0 + span
        top_left, top_right = self.shown(x0, y0), self.shown(x1, y0)
        low_left, low_right = self.shown(x0, y1), self.shown(x1, y1)
        # 좌우는 기운 변의 가운데다 — 셀 높이만큼의 가로 어긋남(18pt·1.3도에 0.4pt)은
        # 열 여백 안이고, 폭을 줄이면 딱 맞는 한 줄이 들어가지 못한다.
        top, bottom = max(top_left[1], top_right[1]), min(low_left[1], low_right[1])
        if bottom <= top:
            return quiet_fitz().Rect()
        return self._page_rect(
            (top_left[0] + low_left[0]) / 2, top, (top_right[0] + low_right[0]) / 2, bottom,
        )

    def strips(self, box, step: float) -> tuple:
        """기운 상자를 덮는 똑바른 사각형들. 한 장은 상자를 `step`px까지만 넘는다."""
        out = []
        for y0, y1 in self._slices(box[1], box[3], step):
            for x0, x1 in self._slices(box[0], box[2], step):
                corners = [self.shown(x, y) for x in (x0, x1) for y in (y0, y1)]
                xs, ys = [c[0] for c in corners], [c[1] for c in corners]
                out.append(self._page_rect(min(xs), min(ys), max(xs), max(ys)))
        return tuple(out)

    def strip_count(self, box, step: float) -> int:
        """`strips`가 낼 사각형의 수."""
        return self._slice_count(box[0], box[2], step) * self._slice_count(box[1], box[3], step)

    def _slice_count(self, low: float, high: float, step: float) -> int:
        return max(1, math.ceil((high - low) * abs(self.sin) / step))

    def _slices(self, low: float, high: float, step: float) -> list[tuple[float, float]]:
        """[low, high)를 기울기로 `step`px 안팎만 어긋나는, 조금씩 겹친 구간으로 나눈다."""
        count = self._slice_count(low, high, step)
        size, lap = (high - low) / count, _TILT_LAP_PT * _ZOOM / 2
        return [
            (
                low + index * size - (lap if index else 0.0),
                low + (index + 1) * size + (lap if index < count - 1 else 0.0),
            )
            for index in range(count)
        ]


@dataclass(frozen=True)
class _TablePixels:
    """표 영역의 잉크·괘선 픽셀. 기울었으면 바로 세운 좌표다."""

    gray: object                        # 렌더의 밝기(uint8)와 그 종이 밝기
    background: int
    dark: object
    shade: object                       # 종이보다 짙은 만큼의 농도(uint8)
    hrule: object
    vrule: object
    # 픽셀 좌표의 표 상자 (x0, y0, x1, y1)
    table: tuple[int, int, int, int]
    # 픽셀 → 페이지. 바른 표는 기울기가 0이다.
    frame: _Tilt
    # `vrule` 가운데 두 가로 괘선 사이만 잇는 토막 — 병합 셀이 끊은 열 괘선이거나 입력란의 옆변이다.
    links: object = None

    @property
    def tilt(self) -> _Tilt | None:
        return self.frame if self.frame.sin else None


def raster_table_grid(
    page, table_rect, cells: list[_TableCell], rows: int, cols: int,
    *, cache: dict | None = None, key: object = None, fields=(),
) -> RasterTableGrid | None:
    """래스터 표의 셀 격자. 픽셀로 확정할 수 없으면 None(호출부가 표를 보존한다).

    `fields`는 이 쪽의 양식 필드 `(사각형, 체크 상자인가)`다 — 그 자리에 인쇄된 입력란의 네모를
    셀의 글자로 세지 않는다.

    `cache`는 한 페이지 계획 동안 살아 있는 분석 캐시다 — 계획 패스마다 같은 표를
    다시 렌더하지 않는다. 분석 실패(렌더 오류 등)도 None이다.
    """
    cache_key = ("raster_table", key)
    if cache is not None and key is not None and cache_key in cache:
        return cache[cache_key]
    try:
        grid = _estimate_grid(page, table_rect, cells, rows, cols, fields)
    except Exception:  # noqa: BLE001 — 분석 실패는 '확정 불가'와 같다(표 보존)
        grid = None
    if cache is not None and key is not None:
        cache[cache_key] = grid
    return grid


@dataclass(frozen=True)
class TiltedEdge:
    """기운 표와 그 옆 텍스트 블록 사이의, 표와 함께 기운 경계."""

    frame: _Tilt
    # 0이면 블록이 표의 왼쪽이나 오른쪽에, 1이면 위나 아래에 있다. `after`는 오른쪽이나 아래다.
    axis: int
    after: bool
    # 표가 끝나는 자리와 블록이 시작할 수 있는 자리(바로 세운 px)
    cut: float
    start: float

    def clip(self, piece, keep_out) -> list:
        """똑바른 덮개 `piece`에서 블록 쪽만 남긴 조각들.

        표의 똑바른 상자 `keep_out` 안에서는 블록 자신의 자리까지만 들어간다. 경계가
        `_TILT_STEP_PT`만큼만 어긋나는 토막으로 나눠 토막마다 자른다.
        """
        frame, axis, along = self.frame, self.axis, 1 - self.axis
        shown, kept = piece * ~frame.to_page, keep_out * ~frame.to_page
        shown.normalize()
        kept.normalize()
        near = axis if self.after else axis + 2          # 표를 마주 보는 변
        inner, outer = (max, min) if self.after else (min, max)
        table_end = kept[axis + 2 if self.after else axis]

        def limit(at: float) -> float:
            """다른 좌표가 `at`인 곳에서 덮개의 표 쪽 변이 놓일 자리."""
            cut, start = (frame.line_at(value, axis, at) for value in (self.cut, self.start))
            return inner(shown[near], cut, outer(start, table_end))

        low, high = shown[along], shown[along + 2]
        if limit(low) == limit(high) == shown[near]:
            return [piece]
        count = max(1, math.ceil((high - low) * abs(frame.sin) / _TILT_STEP_PT))
        size, out = (high - low) / count, []
        for index in range(count):
            part = [*shown]
            part[along], part[along + 2] = low + index * size, low + (index + 1) * size
            part[near] = limit(low + (index + 0.5) * size)
            if part[axis] < part[axis + 2]:
                out.append(frame._page_rect(*part))
        return out


@dataclass(frozen=True)
class RasterRules:
    """래스터 표의 괘선 — 셀 격자를 확정하지 못했거나 번역하지 않는 표에도 있다."""

    # 괘선마다 px 상자 (x0, y0, x1, y1)
    boxes: tuple
    # 분석 px → 페이지
    frame: "_Tilt"
    # 표 둘레까지의 잉크에서 괘선을 뺀 것
    ink: object = field(compare=False, repr=False)

    @property
    def tilted(self) -> bool:
        return bool(self.frame.sin)

    def edge_beside(self, table_rect, rect) -> TiltedEdge | None:
        """기운 표와 그 옆 텍스트 블록 `rect` 사이의 경계. 어느 쪽 글자인지 가릴 수 없으면 None.

        둘을 감싼 똑바른 상자는 겹치므로, 바로 세운 좌표에서 글자 띠마다 주인을 정한다. 표의 끝은
        표의 상자와 괘선이 정하고, 그 너머의 띠는 블록의 것이다.
        """
        table = self.frame.leaning_box(table_rect)
        tight, loose = self.frame.leaning_box(rect), self.frame.loose_box(rect)
        gap, axis, after = max(
            (gap, axis, after)
            for axis in (1, 0)
            for after, gap in (
                (True, tight[axis] - table[axis + 2]), (False, table[axis] - tight[axis + 2]),
            )
        )
        along = 1 - axis
        low = max(0, int(max(table[along], tight[along])))
        high = max(low, math.ceil(min(table[along + 2], tight[along + 2])))
        ink = self.ink if axis == 1 else self.ink.T
        size = len(ink)
        inked = ink[:, low:high].sum(axis=1)
        ends = [
            box[axis + 2] if after else size - box[axis] for box in self.boxes
            if box[along] < high and box[along + 2] > low
        ]
        if after:
            end, own, own_loose = table[axis + 2], tight[axis], loose[axis]
        else:
            inked = inked[::-1]
            end, own, own_loose = (
                size - value for value in (table[axis], tight[axis + 2], loose[axis + 2])
            )
        rule_end = max(ends, default=-math.inf)
        end = max(end, rule_end)
        merge = (_BAND_MERGE_PT if axis == 1 else _LETTER_GAP_PT) * self.frame.zoom
        bands: list[list[int]] = []
        for start, stop in _runs(inked >= _MIN_PROJ_PX):
            if bands and start - bands[-1][1] <= merge and not bands[-1][1] <= rule_end <= start:
                bands[-1][1] = stop
            else:
                bands.append([start, stop])
        cut, first = rule_end, None
        for start, stop in bands:
            if int(inked[start:stop].sum()) < _MIN_BAND_INK_PX:
                continue
            middle = (start + stop) / 2
            if middle >= max(end, own_loose):
                first = start
                break
            if middle >= own:
                return None
            cut = max(cut, stop)
        if first is None:
            cut = max(cut, end)
            first = max(own, cut)
        elif cut == -math.inf:
            cut = min(end, first)            # 블록과 나란한 자리에 표의 글자도 괘선도 없다
        if cut - first > _MAX_TICK_PX:
            return None                      # 괘선이 블록의 글자를 가로지른다
        cut = max(cut, (cut + first) / 2)
        if after:
            return TiltedEdge(self.frame, axis, after, cut, own_loose)
        return TiltedEdge(self.frame, axis, after, size - cut, size - own_loose)

    def clear_of(self, piece, gap: float) -> list:
        """똑바른 덮개 `piece`에서 괘선과 그 둘레 `gap`pt를 뺀 조각들.

        기운 괘선은 똑바른 상자 하나로 빼면 옆 글자까지 남으므로, 괘선이 `_TILT_STEP_PT`만큼만
        어긋나는 폭의 세로 토막으로 나눠 토막마다 뺀다.
        """
        frame, pad = self.frame, gap * self.frame.zoom
        boxes = [
            box for x0, y0, x1, y1 in self.boxes
            if frame.overlap(piece, box := (x0 - pad, y0 - pad, x1 + pad, y1 + pad)) is not None
        ]
        if not boxes:
            return [piece]
        shown = piece * ~frame.to_page
        shown.normalize()
        count = max(1, math.ceil(shown.width * abs(frame.sin) / _TILT_STEP_PT))
        width = shown.width / count
        out = []
        for index in range(count):
            parts = [frame._page_rect(
                shown.x0 + index * width, shown.y0, shown.x0 + (index + 1) * width, shown.y1,
            )]
            for box in boxes:
                parts = [
                    rest for part in parts
                    for hole in [frame.overlap(part, box)]
                    for rest in ([part] if hole is None else _subtract_rect(part, hole))
                ]
            out.extend(parts)
        return out


def raster_table_rules(page, table_rect) -> RasterRules | None:
    """래스터 표의 괘선. 분석하지 못하거나, 바른 표에 괘선이 없으면 None.

    기운 표는 괘선이 없어도 낸다 — 옆 문단과의 경계(`edge_beside`)는 글자의 줄만으로도 잡힌다.
    """
    shown = table_rect * page.rotation_matrix
    shown.normalize()
    try:
        pixels = _ruled_pixels(page, shown, bare=True)
    except Exception:  # noqa: BLE001 — 괘선을 모르면 없는 것과 같다
        return None
    if pixels is None:
        return None
    boxes = _rule_boxes(pixels.hrule, horizontal=True) + _rule_boxes(pixels.vrule, horizontal=False)
    ink = (pixels.gray < pixels.background * _DARK_RATIO) & ~pixels.hrule & ~pixels.vrule
    return RasterRules(tuple(boxes), pixels.frame, ink) if boxes or pixels.tilt is not None else None


def plan_tilted_cell(
    page, grid: RasterTableGrid, index: int, text: str, base_pt: float,
    fontname: str, fontfile: str | None, *, align: int, bold: bool, avoid_rects=(),
) -> tuple[object, _TextFitPlan | None]:
    """기운 표의 셀에 글을 똑바로 앉힐 `(사각형, 한 줄 계획)`.

    넓게 쓸수록 남는 높이가 줄므로 글자 크기마다 그 줄 폭만큼만 잘라 본다. 사각형이
    기운 괘선과 이웃 셀을 이미 피하므로 `avoid_rects`는 그 밖의 장애물(양식 필드)이다.
    한 줄로 안 되면 계획은 None이고 사각형은 여러 줄 조판에 쓸 것이다(높이가 없으면
    빈 사각형).
    """
    font = _metrics_font(fontfile, fontname)

    def line_width(line: str, size: float) -> float:
        if fontfile:
            return font.text_length(line, fontsize=size)
        return quiet_fitz().get_text_length(line, fontname=fontname, fontsize=size)

    if "\n" in text:
        # 가장 긴 줄이 원래 크기로 들어가는 폭 — 조판 반올림으로 접히지 않게 1pt 더 준다.
        return grid.place(
            index, max(line_width(line, base_pt) for line in text.splitlines()) + 1.0,
        ), None
    for scale in _SINGLE_LINE_SCALES:
        size = max(_MIN_FONT_PT, base_pt * scale)
        rect = grid.place(index, line_width(text, size))
        plan = None if rect.is_empty else _plan_single_line(
            page, rect, text, base_pt, fontname, fontfile,
            max_rect=rect, align=align, bold=bold, scales=(scale,), avoid_rects=avoid_rects,
            in_cell=True,
        )
        if plan is not None:
            return rect, _on_tilted_baseline(
                page, grid, index, plan, rect, text, font, fontfile, avoid_rects,
            )
    return grid.place(index), None


def _on_tilted_baseline(
    page, grid, index: int, plan, rect, text: str, font, fontfile, avoid_rects,
) -> _TextFitPlan:
    """계획을 줄 가운데에서 원문 baseline에 맞춘다 — 글자 잉크가 `rect` 안에 남고 장애물에
    닿지 않는 만큼만."""
    fitz = quiet_fitz()
    to_display, to_page = page.rotation_matrix, page.derotation_matrix
    ink, limit = plan.ink_rect * to_display, rect * to_display
    ink.normalize()
    limit.normalize()
    wanted = grid.baseline(index, (ink.x0 + ink.x1) / 2)
    if wanted is None:
        return plan
    origin = fitz.Point(*plan.origin) * to_display
    ascender, descender = _text_ink_bounds(fontfile, text) or (font.ascender, font.descender)
    highest = limit.y0 + ascender * plan.fontsize
    lowest = limit.y1 + descender * plan.fontsize
    if highest > lowest:
        return plan
    shift = min(max(wanted, highest), lowest) - origin.y
    moved = (ink + (0, shift, 0, shift)) * to_page
    moved.normalize()
    if _ink_collides(moved, avoid_rects):
        return plan
    point = tuple(fitz.Point(origin.x, origin.y + shift) * to_page)
    return replace(plan, origin=point, first_origin=point, ink_rect=moved)


def _runs(mask) -> list[tuple[int, int]]:
    """1차원 bool 배열의 True 구간 [start, end) 목록."""
    import numpy as np

    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1).tolist()
    ends = np.flatnonzero(edges == -1).tolist()
    return list(zip(starts, ends))


def _long_runs(mask, length: int):
    """각 행(axis=1)에서 길이 `length` 이상 이어진 True 런에 속한 픽셀만 True."""
    import numpy as np

    height, width = mask.shape
    if length <= 0 or length > width:
        return np.zeros_like(mask)
    prefix = np.zeros((height, width + 1), dtype=np.int32)
    np.cumsum(mask, axis=1, out=prefix[:, 1:])
    full = (prefix[:, length:] - prefix[:, :-length]) == length   # 시작점 s: [s, s+length)
    starts = np.zeros((height, width + length), dtype=np.int32)   # 양끝을 늘려 조각의 차로 센다
    np.cumsum(full, axis=1, out=starts[:, length:width + 1])
    starts[:, width + 1:] = starts[:, width:width + 1]
    return starts[:, length:] > starts[:, :-length]


def _without_rule_fringe(ink, hrule, vrule, reach: int):
    """글자 잉크에서 바른 괘선의 번진 가장자리를 뺀다.

    괘선 옆 `reach`px은 밝기가 잉크 문턱에 걸쳐, 다른 괘선과 만나는 곳이나 잡음이 낀 곳만 군데군데
    잉크가 된다. 그 점들이 빈 띠를 쪼개고 셀의 잉크 상자를 괘선까지 늘린다. 괘선에서 더 떨어진
    잉크와 맞닿은 픽셀은 괘선에 닿은 글자의 끝이므로 남긴다.
    """
    across, along = hrule, vrule.T
    for _ in range(reach):
        across, along = _grown(across), _grown(along)
    letters = ink & ~(across | along.T)
    ends = letters
    for _ in range(reach):
        ends = _grown(_grown(ends).T).T
    return ink & ends


def _linking_rules(pixels: _TablePixels):
    """위아래의 가로 괘선을 끊김 없이 잇는 세로 선분의 픽셀.

    표 폭을 다 쓰는 소제목 행이나 병합 셀은 세로 괘선을 몇 행짜리 토막으로 나눈다. 표의 높이로만 재면
    그 토막이 글자로 섞여 덮개에 지워진다. 글자의 세로획은 위아래 괘선에 함께 닿지 않는다.
    """
    import numpy as np

    dark, hrule, zoom = pixels.dark, pixels.hrule, pixels.frame.zoom
    out = np.zeros_like(hrule)
    start = np.full(hrule.shape[1], -1)          # 열마다 이어져 온 토막의 윗변. 끊겼으면 -1
    above = 0
    for top, bottom in _runs(hrule.any(axis=1)):
        solid = dark[above:top].all(axis=0)
        if pixels.tilt is not None:              # 바로 세운 괘선은 두세 열에 번져 있다
            solid = _grown(dark[above:top].T).all(axis=1)
        solid |= _faint_lines(pixels.gray[above:top], pixels.background)
        start[~solid] = -1
        crossed = hrule[top:bottom].any(axis=0)
        linked = crossed & (start >= 0)
        for y in np.unique(start[linked]).tolist():
            most = max(_LINK_MAX_PT * zoom, _LINK_MAX_ASPECT * (top - y))
            for x0, x1 in _runs(linked & (start == y)):
                if x1 - x0 <= most:
                    out[y:top, x0:x1] = True
        start[crossed] = above = bottom
    return out


def _faint_lines(gray, background: int):
    """두 가로 괘선 사이의 렌더 `gray`에서 위부터 아래까지 끊기지 않는 흐린 세로선이 지나는 열.

    기준은 `_follow_rules`와 같다. 세 행씩 모아 잡음을 누르되, 촘촘한 행의 글자와 괘선 사이는 1px뿐이기도
    하므로 위아래 끝은 한 행씩 본다.
    """
    import numpy as np

    (height, width), reach = gray.shape, _FAINT_RULE_REACH_PX
    if height < _FAINT_LINK_MIN_PX or width <= 2 * reach:
        return np.zeros(width, dtype=bool)
    ends = _FAINT_LINK_MIN_PX // 3
    step = max(3, height // _CHUNK_ROWS)                          # 쪽 전체를 봐도 메모리를 묶는다
    starts = np.r_[:ends, ends:height - ends:step, height - ends:height]
    counts = np.diff(np.append(starts, height))[:, None]
    shade = np.zeros((len(starts), width + 2 * reach), dtype=np.float32)
    shade[:, reach:-reach] = 1.0 - np.add.reduceat(gray, starts, dtype=np.int32) / (counts * background)
    left, right = shade[:, :-2 * reach], shade[:, 2 * reach:]
    near = [shade[:, reach + shift:width + reach + shift] for shift in (-1, 0, 1)]
    line = near[0] + near[1] + near[2] - 3 * np.minimum(left, right)
    level = line.mean(axis=0)
    core = np.max([part.mean(axis=0) for part in near], axis=0)
    return (
        (level >= _FAINT_RULE_LEVEL) & (line.min(axis=0) >= _RULE_SOLID * level)
        & (core >= np.maximum(left.mean(axis=0), right.mean(axis=0)) + _FAINT_RULE_PEAK)
        & (near[1].mean(axis=0) >= _RULE_CORE * core)
    )


def _rule_boxes(mask, horizontal: bool) -> list[tuple[int, int, int, int]]:
    """괘선 마스크 → 이어진 선분마다 px 상자 (x0, y0, x1, y1)."""
    out: list[tuple[int, int, int, int]] = []
    if horizontal:
        for y0, y1 in _runs(mask.any(axis=1)):
            for x0, x1 in _runs(mask[y0:y1].any(axis=0)):
                out.append((x0, y0, x1, y1))
    else:
        for x0, x1 in _runs(mask.any(axis=0)):
            for y0, y1 in _runs(mask[:, x0:x1].any(axis=1)):
                out.append((x0, y0, x1, y1))
    return out


def _choose_gaps(
    gaps: list[tuple[int, int]], need: int, forced: set[int] | frozenset = frozenset(),
) -> list[int] | None:
    """빈 띠 후보 `(인덱스, 폭)`에서 경계 `need`개를 고른다. 모호하면 None.

    `forced`(괘선이 지나가는 빈 띠)는 무조건 경계다. 나머지는 넓은 순으로 고르되, 고른
    것 중 가장 좁은 것이 고르지 않은 것 중 가장 넓은 것보다 뚜렷이 넓어야 한다.
    """
    if need < 0 or len(gaps) < need or len(forced) > need:
        return None
    rest = sorted(
        ((width, index) for index, width in gaps if index not in forced), reverse=True,
    )
    picked = rest[: need - len(forced)]
    left = rest[need - len(forced):]
    if picked and left and picked[-1][0] < left[0][0] * _GAP_MARGIN + _GAP_MARGIN_PX:
        return None
    return sorted(list(forced) + [index for _width, index in picked])


def _column_rules(vrule, rows, zoom: float) -> list[tuple[int, int]]:
    """행 `rows`(px 마스크)를 위에서 아래까지 지나는 세로 괘선의 (왼변, 오른변). 이중선은 하나로 센다."""
    share = _grown(vrule[rows].T).mean(axis=1)
    lines: list[tuple[int, int]] = []
    for x0, x1 in _runs(share >= _COLUMN_RULE_SHARE):
        if lines and x0 - lines[-1][1] <= _DOUBLE_RULE_PT * zoom:
            x0 = lines.pop()[0]
        lines.append((x0, x1))
    return lines


def _ruled_columns(lines, column_ink, filled: list[bool]) -> list[list[int]]:
    """세로 괘선 `lines`가 표를 `filled`의 열로 나누는 배치마다 그 경계의 x. 열 수가 맞지 않으면 비어 있다.

    바깥 괘선은 왼쪽이나 오른쪽에만 있기도 하므로, 글자가 있는 열(`filled`, HTML)마다 잉크가 있는 배치를
    모두 낸다.
    """
    found = []
    for left, right in ((1, 1), (1, 0), (0, 1), (0, 0)):
        if len(lines) - left - right != len(filled) - 1:
            continue
        inner = [(x0 + x1) // 2 for x0, x1 in lines[left:len(lines) - right]]
        edges = [0, *inner, len(column_ink)]
        if (
            not (left and column_ink[:lines[0][0]].any())
            and not (right and column_ink[lines[-1][1]:].any())
            and all(column_ink[a:b].any() for a, b, text in zip(edges, edges[1:], filled) if text)
        ):
            found.append(inner)
    return found


def _set_against_right(low: int, high: int, lines, least: float) -> bool:
    """글자가 [low, high)에만 있는 열이 왼쪽 괘선에서는 멀고 오른쪽 괘선에는 붙어 있는가."""
    before = [low - x1 for _x0, x1 in lines if x1 <= low]
    after = [x0 - high for x0, _x1 in lines if x0 >= high]
    return bool(before and after) and min(before) > max(2 * min(after), min(after) + least)


def _grown(mask):
    """위아래로 1px 키운 마스크."""
    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    return out


def _field_lines(window, level, left: float, right: float, zoom: float):
    """필드의 가로 범위 [left, right)를 지나는 긴 가로줄 `level`과, 그 줄에 한쪽 끝이 붙은 가는 세로 토막의
    픽셀.

    글자마다 칸을 나누는 눈금은 칸의 높이를 다 지나지 않기도 하고, 윗줄이나 옆변이 없는 칸도 있다. 줄에
    닿은 글자는 획이 옆으로 퍼지고(h·n·p), 눈금은 다른 끝이 비어 있거나 다른 가로줄에 닿는다.
    """
    import numpy as np

    thick, margin = int(_FIELD_LINE_MAX_PT * zoom) + 3, _FIELD_LINE_MARGIN_PT * zoom
    out = np.zeros_like(window)
    narrow = window & ~_long_runs(window, thick)
    for step in (1, -1):                     # 줄 위에 선 눈금, 줄 아래로 매달린 눈금
        ink, line, stroke, found = (mask[::step] for mask in (window, level, narrow, out))
        for top, bottom in _runs(line.any(axis=1)):
            if not top:
                continue
            gaps = _long_runs(~line[top:bottom].any(axis=0)[None], thick)[0]
            for a, c in _runs(~gaps):        # 눈금이 선 자리에서는 줄이 끊겨 보인다
                whole = slice(max(0, a - thick), c + thick)
                found[top:bottom, whole] |= ink[top:bottom, whole]
                # 옆 라벨까지 이어진 줄이면 라벨의 글자도 줄에 닿는다 — 눈금은 필드 자리에서만 찾는다.
                a = whole.start if a else max(0, int(left - margin))
                c = whole.stop if c < len(gaps) else int(right + margin)
                for x0, x1 in _runs(stroke[top - 1, a:c]):
                    side = slice(max(0, a + x0 - 1), a + x1 + 1)
                    around = slice(max(0, a + x0 - 2), a + x1 + 2)
                    breaks = np.flatnonzero(~stroke[:top, side].any(axis=1))
                    end = int(breaks[-1]) + 1 if len(breaks) else 0
                    if end and (line[end - 1, around].any() or not ink[end - 1, around].any()):
                        found[end:top, side] |= stroke[end:top, side]
    return out


def _field_frames(shaded, dark, vrule, frame: _Tilt, fields):
    """양식 필드(표시 공간) 자리에 인쇄된 입력란의 `(픽셀 마스크, 체크 상자의 px 상자 목록)`.

    입력란은 네모이거나, 눈금이 붙기도 한 긴 가로줄(`_field_lines`)이다.

    네모는 필드의 가운데를 둘러싼 선이다: 가운데의 좌우에 세로줄이 있고, 그 위아래 끝이 긴
    가로줄까지 끊기지 않고 이어진다(둥근 모서리도 있다). 필드 밑에 깔린 글자의 세로획은 가로줄에
    닿지 않는다. 표의 괘선 `vrule`로만 둘러싸인 자리는 입력란이 아니라 셀이다.
    """
    import numpy as np

    def past_line(window, level, row: int, step: int, span: slice, corner: int) -> int | None:
        """세로줄의 끝 `row`에서 `corner` 안의 가로줄까지 잉크가 이어지면 그 가로줄 바로 밖의 행."""
        end = row + step * corner
        while 0 <= row < len(window) and not level[row, span].any():
            if row == end or not window[row, span].any():
                return None
            row += step
        if not 0 <= row < len(window):
            return None
        while 0 <= row < len(window) and level[row, span].any():
            row += step
        return row

    out, marks, zoom = np.zeros_like(dark), [], frame.zoom
    for shown, mark in fields:
        short = min(shown.width, shown.height)
        reach = _MARK_FRAME_REACH_PT if mark else _FIELD_FRAME_REACH_PT
        area = shown + (-reach, -reach, reach, reach)
        xs, ys = zip(*(frame._upright(*point) for point in (area.tl, area.tr, area.bl, area.br)))
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        left, top = max(0, int(x0)), max(0, int(y0))
        place = np.s_[top:max(0, int(y1) + 1), left:max(0, int(x1) + 1)]
        window = shaded[place]                # 가는 선은 잉크 문턱에서 끊긴다
        if not window.any():
            continue
        if window.mean() > 0.5:
            window = dark[place]             # 바탕을 칠한 셀
        thick = int(max(_FIELD_LINE_MAX_PT, short * _FIELD_FRAME_THICK) * zoom) + 3
        corner = int(short * _FIELD_FRAME_CORNER * zoom)
        across = shown.width * _FIELD_FRAME_SHARE
        if not mark:
            across = max(_FIELD_LINE_MIN_PT, across)     # 작은 필드 밑의 'E'·'D'는 네모가 아니다
        down = max(1, int(shown.height * _FIELD_FRAME_SHARE * zoom))
        level = _long_runs(_grown(window), int(across * zoom))
        level &= window & ~_long_runs(window.T, thick).T
        upright = _long_runs(_grown(window.T), down).T & window & ~_long_runs(window, thick)
        x, y = (x0 + x1) / 2 - left, (y0 + y1) / 2 - top
        if not mark:
            edges = x0 + reach * zoom - left, x1 - reach * zoom - left
            out[place] |= _grown(_grown(_field_lines(window, level, *edges, zoom)).T).T
        lines, sides, drawn = np.zeros_like(window), [], False
        for a, b, c, d in _rule_boxes(upright, horizontal=False):
            if not b < y < d:
                continue
            divider = a < x < c              # 칸이 짝수 개인 입력란은 가운데에 칸막이가 있다
            span = slice(
                max(0, a - (corner if a >= x else 1)), c + (corner if c <= x else 1),
            )
            above = past_line(window, level, b - 1, -1, span, corner)
            below = past_line(window, level, d, 1, span, corner)
            if above is None or below is None:
                continue
            for rows in (slice(above + 1, b), slice(d, below)):
                lines[rows, span] |= window[rows, span]
            lines[b:d, a:c] |= window[b:d, a:c]
            if divider:
                continue
            sides.append((a, above + 1, c, below, b, d))
            drawn = drawn or vrule[place][b:d, a:c].any(axis=1).mean() < 0.5
        if not drawn or not any(s[2] <= x for s in sides) or not any(s[0] >= x for s in sides):
            continue
        a, b, c, d = (
            min(s[0] for s in sides), min(s[1] for s in sides),
            max(s[2] for s in sides), max(s[3] for s in sides),
        )
        for rows in (slice(b, max(s[4] for s in sides)), slice(min(s[5] for s in sides), d)):
            lines[rows, a:c] |= level[rows, a:c]
        out[place] |= _grown(_grown(lines).T).T
        if mark:
            marks.append((left + a, top + b, left + c, top + d))
    return out, marks


def _strip_profiles(shade):
    """세로 조각마다의 가로 투영(조각 x 행)과, 표 가운데에서 잰 조각 중심의 x(px)."""
    import numpy as np

    width = shade.shape[1]
    edges = np.arange(0, width, _TILT_STRIP_PX)
    profiles = np.add.reduceat(shade, edges, axis=1, dtype=np.int64).T
    return profiles, np.minimum(edges + _TILT_STRIP_PX / 2, width) - width / 2


def _strip_shifts(centers, slope: float) -> list[int]:
    """기울기 `slope`인 선이 조각마다 표 가운데보다 내려간 행 수."""
    import numpy as np

    return np.rint(centers * slope).astype(int).tolist()


def _project(profiles, centers, slope: float, pad: int):
    """`slope` 방향의 투영. 앞뒤로 `pad`행이 더 있다."""
    import numpy as np

    height = profiles.shape[1]
    total = np.zeros(height + 2 * pad, dtype=np.int64)
    for shift, profile in zip(_strip_shifts(centers, slope), profiles):
        total[pad - shift:pad - shift + height] += profile
    return total


def _tilt_pad(width: int) -> int:
    return int(math.ceil(_MAX_TILT * width)) + _TILT_WINDOW_PX + 2


def _sharpness(profiles, centers, slope: float, pad: int, blur: bool = False) -> float:
    """투영의 날카로움(제곱합) — 괘선은 맞는 기울기에서만 한 줄에 모인다."""
    import numpy as np

    total = _project(profiles, centers, slope, pad).astype(np.float64)
    if blur:
        total = total[1:] + total[:-1]
    return float((total * total).sum())


def _sharpest(profiles, centers, candidates, pad: int, blur: bool = False) -> float:
    # 같은 점수면 덜 기운 쪽 — 바른 표가 반올림 때문에 기운 표가 되지 않는다.
    return max(candidates, key=lambda slope: (
        _sharpness(profiles, centers, slope, pad, blur), -abs(slope),
    ))


def _search_slope(shade) -> float:
    """±`_MAX_TILT` 전체에서 투영이 가장 날카로운 기울기(표 폭에서 0.25px 단위)."""
    width = shade.shape[1]
    profiles, centers = _strip_profiles(shade)
    pad = _tilt_pad(width)
    coarse, fine = 2.0 / width, 0.25 / width
    reach = int(_MAX_TILT / coarse)
    guess = _sharpest(
        profiles, centers, [index * coarse for index in range(-reach, reach + 1)], pad, blur=True,
    )
    return _sharpest(profiles, centers, [guess + index * fine for index in range(-12, 13)], pad)


def _fit_line(xs, ys) -> float:
    """직선의 기울기. 괘선 곁의 글자(디센더)가 농도 중심을 끌어간 점은 빼고 맞춘다."""
    import numpy as np

    line = np.polyfit(xs, ys, 1)
    for _ in range(3):
        error = np.abs(ys - np.polyval(line, xs))
        kept = error <= max(_TILT_FIT_SLACK_PX, 3.0 * float(np.median(error)))
        line = np.polyfit(xs[kept], ys[kept], 1)
    return float(line[0])


def _rule_slope(shade) -> float:
    """표 잉크의 기울기(표시 공간 dy/dx). 바르거나 알 수 없으면 0. `shade`는 픽셀 농도다.

    후보 기울기마다 농도를 그 방향으로 투영해 가장 날카로운 것을 고르고, 가장 짙은 괘선을
    따라가며 조각마다 농도 중심을 재어 직선을 맞춘다(1px 아래의 기울기까지 갈린다). 세로
    조각별 투영을 한 번 만들어 밀어 더하므로 비용은 어두운 픽셀 수와 무관하다.
    """
    import numpy as np

    height, width = shade.shape
    factor = math.ceil(width / _TILT_SEARCH_PX)
    if factor > 1 and height >= factor:
        rows, cols = height // factor, width // factor
        small = shade[:rows * factor, :cols * factor].reshape(rows, factor, cols, factor)
        guess = _search_slope(small.sum(axis=(1, 3), dtype=np.int64))
    else:
        factor = 1
        guess = _search_slope(shade)
    profiles, centers = _strip_profiles(shade)
    pad = _tilt_pad(width)
    if factor > 1:
        # 줄인 사본의 1px은 원래의 `factor`px이다.
        fine, reach = 0.25 / width, max(12, 4 * factor)
        guess = _sharpest(
            profiles, centers, [guess + index * fine for index in range(-reach, reach + 1)], pad,
        )

    # 가장 짙은 줄이 위아래가 빈 얇은 선(괘선)이면 그 농도 중심에 직선을 맞춘다.
    offsets = np.arange(-_TILT_WINDOW_PX, _TILT_WINDOW_PX + 1)
    row = int(_project(profiles, centers, guess, pad).argmax()) - pad
    lines = row + np.array(_strip_shifts(centers, guess))[:, None] + offsets
    seen = (lines >= 0) & (lines < height)
    window = np.where(
        seen, np.take_along_axis(profiles, np.clip(lines, 0, height - 1), axis=1), 0,
    )
    weight = window.sum(axis=1)
    typical = float(np.median(weight[weight > 0])) if weight.any() else 0.0
    on_rule = (weight > typical * 0.4) & (window[:, 0] + window[:, -1] <= weight * 0.05)
    if typical > 0 and int(on_rule.sum()) >= max(6, len(centers) / 3):
        # 괘선 곁의 옅은 잉크(흐린 글자 끝)가 중심을 끌어가면 바른 표가 기운 표로 재진다.
        core = np.maximum(window - 0.1 * window.max(axis=1, keepdims=True), 0.0)[on_rule]
        middle = (lines[on_rule] * core).sum(axis=1) / core.sum(axis=1)
        slope = _fit_line(centers[on_rule], middle)
        return slope if abs(slope) * width >= _TILT_MIN_DRIFT_PX else 0.0
    if abs(guess) * width < 1.0 or (
        _sharpness(profiles, centers, guess, pad)
        < _sharpness(profiles, centers, 0.0, pad) * _TILT_MIN_GAIN
    ):
        return 0.0
    return guess


def _tilted_rules(dark, gray, background: int, length: int):
    """바로 세운 렌더에서 길이 `length`px 이상인 가로 괘선의 픽셀(위아래 1px 여백 포함).

    바로 세운 괘선은 두세 행에 번져 있어, 위아래로 1px 키운 잉크에서 긴 런을 찾는다.
    """
    return _follow_rules(_long_runs(_grown(dark), length), dark, gray, background, length)


def _straight_rules(rule, dark, gray, background: int, length: int):
    """바른 렌더의 긴 잉크 런 `rule`에 길이 `length`px 이상인 흐린 가로 괘선을 더한 마스크.

    짙은 괘선은 그대로 두고, 흐린 괘선은 실제로 그려진 행만 더한다 — 넓게 잡으면 촘촘한 표의
    글자 자리가 준다.
    """
    out = rule.copy()
    near = _grown(_grown(rule))
    found = _follow_rules(rule, dark, gray, background, length)
    for x0, y0, x1, y1 in _rule_boxes(found, horizontal=True):
        if near[y0:y1, x0:x1].any(axis=0).all():
            continue
        y0, y1 = _drawn_rows(gray, background, y0, y1, x0, x1)
        for start, end in _runs(~near[y0:y1, x0:x1].any(axis=0)):
            out[y0:y1, x0 + start:x0 + end] = True
    return out


def _follow_rules(rule, dark, gray, background: int, length: int):
    """긴 런으로 찾은 괘선 `rule`에 흐린 가로 괘선(위아래 1px 여백 포함)을 더한 마스크.

    0.2~0.4pt 괘선은 분석 배율에서 1px이 안 되어 잉크 문턱을 군데군데만 넘거나 아예 넘지
    못한다. 놓친 토막은 글자로 섞이거나 덮개에 지워진다. 그래서 한 행이 아니라 세 행의 농도
    합으로 두 단계에 걸쳐 찾는다. 행마다 가까운 행만 보므로 몇 행씩 나눠 메모리를 묶는다.
     1) 후보: 선을 따라 평균한 농도가 있고 위아래가 빈 곳 — 글자 획은 위아래가 비지 않는다.
     2) 후보에서 이어진 선 전체: 디센더 아래처럼 위아래가 비지 않은 곳도 농도가 끊기지 않는
        데까지는 같은 선이다. 끊기면 선이 아니다 — 여러 행에 겹쳐 선 'I'의 세로획은 평균하면
        이어져 보이지만 행 사이마다 종이가 드러난다.
    """
    import numpy as np

    height, reach = dark.shape[0], _FAINT_RULE_REACH_PX
    out = np.zeros_like(rule)
    for top in range(0, height, _CHUNK_ROWS):
        low, high = max(0, top - reach), min(height, top + _CHUNK_ROWS + reach)
        rows = slice(top, min(height, top + _CHUNK_ROWS))
        part = _follow_rules_in(
            *(np.ascontiguousarray(mask[low:high]) for mask in (rule, dark, gray)),
            background, length,
        )
        out[rows] = part[top - low:top - low + rows.stop - rows.start]
    return out


def _follow_rules_in(rule, dark, gray, background: int, length: int):
    """`_follow_rules`의 한 조각 — 조각 밖은 빈 종이로 본다."""
    import numpy as np

    height, width = dark.shape
    rule = rule.copy()
    reach = _FAINT_RULE_REACH_PX
    xs = np.arange(width)

    def mean(values, half: int):
        """행마다 앞뒤 `half`px을 평균한 값. 렌더 밖(위아래 `reach`행)은 0이다."""
        size = 2 * half + 1
        total = np.zeros((height + 2 * reach, width + size), dtype=np.int32)     # 양끝을 늘렸다
        rows = total[reach:-reach]
        np.cumsum(values, axis=1, out=rows[:, half + 1:half + 1 + width])
        rows[:, half + 1 + width:] = rows[:, half + width:half + 1 + width]
        out = (total[:, size:] - total[:, :-size]).astype(np.float32)
        out /= (np.minimum(xs + half + 1, width) - np.maximum(xs - half, 0)).astype(np.float32)
        return out

    shade = background - gray.astype(np.int32)
    level = mean(shade, _FAINT_RULE_HALF_PX) / np.float32(background)
    above, below = level[:-2 * reach], level[2 * reach:]
    rows = [level[reach + shift:height + reach + shift] for shift in (-1, 0, 1)]
    seed = rows[0] + rows[1] + rows[2] - 1.5 * (above + below) >= _FAINT_RULE_LEVEL
    seed &= np.maximum(np.maximum(rows[0], rows[1]), rows[2]) >= (
        np.maximum(above, below) + _FAINT_RULE_PEAK
    )
    blank = mean(dark, _FAINT_RULE_HALF_PX) <= _FAINT_RULE_BLANK
    seed &= blank[:-2 * reach] & blank[2 * reach:]
    seed |= rule

    # 종이(또는 셀 음영)의 농도는 위아래 중 옅은 쪽이다 — 한쪽에 글자가 있어도 맞는다. 길게
    # 평균한 값만 보면 음영이 끝나는 곳에서 옆의 음영이 섞여 선이 끊긴 것처럼 보인다.
    fine = mean(shade, 1) / np.float32(background)
    paper = 3 * np.minimum(
        np.minimum(above, below), np.minimum(fine[:-2 * reach], fine[2 * reach:]),
    )
    for y in np.flatnonzero(seed.sum(axis=1) >= length).tolist():
        line = fine[y + reach - 1:y + reach + 2].sum(axis=0) - paper[y]
        for x0, x1 in _runs(line >= _RULE_SOLID * _FAINT_RULE_LEVEL):
            found = seed[y, x0:x1]
            if found.sum() < length:
                continue
            typical = float(np.median(line[x0:x1][found]))
            for start, end in _runs(line[x0:x1] >= _RULE_SOLID * typical):
                if found[start:end].sum() >= length:
                    rule[y, x0 + start:x0 + end] = True
    return rule


def _rules_of_table(rule, inside, length: int):
    """`inside`에 `length`px 이상 든 가로 선분만 남긴 괘선 마스크 — 나머지는 이웃의 선이다."""
    import numpy as np

    out = np.zeros_like(rule)
    for x0, y0, x1, y1 in _rule_boxes(rule, horizontal=True):
        part = rule[y0:y1, x0:x1]
        if (part & inside[y0:y1, x0:x1]).any(axis=0).sum() >= length:
            out[y0:y1, x0:x1] = part
    return out


def _drawn_rows(gray, background: int, y0: int, y1: int, x0: float, x1: float) -> tuple[int, int]:
    """괘선 상자의 행 [y0, y1)에서 [x0, x1) 구간의 선이 실제로 그려진 행의 범위.

    바로 세운 분석의 상자는 선보다 위아래로 1px쯤 넓다. 덮개가 상자 앞에서 멈추면 괘선에 닿은
    디센더의 끝이 그 여백에 점처럼 남는다. 중앙값이라 디센더 자신은 세지 않는다.
    """
    import numpy as np

    part = gray[y0:y1, max(0, int(x0)):max(1, math.ceil(x1))]
    depth = background - np.median(part, axis=1)
    drawn = np.flatnonzero(depth >= max(1.0, float(depth.max()) * _RULE_CORE))
    if not len(drawn):
        return y0, y1
    return y0 + int(drawn[0]), y0 + int(drawn[-1]) + 1


def _tick_boxes(gray, background: int, hrules, box, cover, *, straight: bool) -> list[tuple]:
    """셀 잉크 `box`가 아래 괘선에 닿았을 때, 덮개 `cover` 밑에 남는 디센더 끝마다 더 덮을 px 상자.

    글자 끝은 괘선의 옅은 가장자리 행에 섞여 있다. 덮개를 단어 폭으로 그 행까지 내리면 괘선이
    그만큼 가늘어지므로, 획이 있는 곳만 내린다. 글자 밑에서 끝나는 괘선은 그 자신이 획처럼 보이므로
    건드리지 않는다. 바른 괘선의 상자에는 여백이 없다 — 1px 위에서 끝난 잉크도 옅은 끝은 괘선에 닿고,
    괘선이 그려진 행은 가져가지 않는다.
    """
    import numpy as np

    left, right = math.ceil(cover[0]), int(cover[2])
    touched = [
        (y0, y1) for x0, y0, x1, y1 in hrules
        if x0 <= box[0] and x1 >= box[2] and y0 - straight <= box[3] and y1 > cover[3]
        and y0 + y1 > box[1] + box[3]
    ]
    if not touched or right <= left:
        return []
    y0, y1 = min(touched)
    depth = np.maximum(background - np.median(gray[y0:y1, left:right], axis=1), 0.0)
    bottom, budget = float(y0), 0.0 if straight else float(depth.sum()) * _TICK_RULE_SHARE
    for row in depth.tolist():
        if row > budget:
            bottom += budget / row
            break
        bottom, budget = bottom + 1.0, budget - row
    if bottom <= cover[3]:
        return []
    rows = gray[int(cover[3]):math.ceil(bottom), left:right]
    marks = rows < np.median(rows, axis=1, keepdims=True) - background * _TICK_DARK
    out, top = [], min(cover[3] - 1.0, bottom - _TICK_MIN_PX)     # 위 덮개와 이어진다
    for x0, x1 in _runs(marks.any(axis=0)):
        half = min(max(x1 - x0 + 2, _TICK_MIN_PX), cover[2] - cover[0]) / 2
        center = min(max(left + (x0 + x1) / 2, cover[0] + half), cover[2] - half)
        out.append((center - half, top, center + half, bottom))
    return out


def _with_edge_rows(gray, background: int, y0: int, y1: int, x0: float, x1: float,
                    ink_top: int, ink_bottom: int) -> tuple[int, int]:
    """바른 괘선의 행 [y0, y1)을 셀 덮개가 비킬 범위로 — 글자(행 [ink_top, ink_bottom))가 닿지 않은
    쪽은 옆 행까지 넓힌다. 가는 괘선은 확대에 따라 그 행에 걸쳐, 덮으면 반쯤 옅어진다.

    글자의 옅은 가장자리가 남은 행은 괘선이 비칠 때만 비킨다."""
    import numpy as np

    top = max(0, y0 - 1)
    part = gray[top:y1 + 1, max(0, int(x0)):max(1, math.ceil(x1))]
    middle = np.median(part, axis=1)
    depth = background - middle
    free = (
        (depth >= max(1.0, float(depth.max()) * _RULE_FADE))
        | (part.min(axis=1) >= middle - background * _RULE_FADE)
    )
    if top < y0 and ink_bottom < y0 and free[0]:
        y0 = top
    if len(free) > y1 - top and ink_top > y1 and free[-1]:
        y1 += 1
    return y0, y1


def _rule_lengths(table) -> tuple[int, int]:
    """px 표 상자에서 (가로, 세로) 선분이 괘선이려면 넘어야 할 길이(px)."""
    x0, y0, x1, y1 = table
    return (
        max(int(round(_HRULE_MIN_PT * _ZOOM)), int(round((x1 - x0) * _HRULE_MIN_FRACTION))),
        max(int(round(_VRULE_MIN_PT * _ZOOM)), int(round((y1 - y0) * _VRULE_MIN_FRACTION))),
    )


def _with_faint_rules(pixels: _TablePixels) -> _TablePixels:
    """바른 표의 괘선에 잉크 문턱보다 옅은 것까지 더한다."""
    dark, gray, background = pixels.dark, pixels.gray, pixels.background
    h_length, v_length = _rule_lengths(pixels.table)
    return replace(
        pixels,
        hrule=_straight_rules(pixels.hrule, dark, gray, background, h_length),
        vrule=_straight_rules(pixels.vrule.T, dark.T, gray.T, background, v_length).T,
    )


def _scan_resolution(page, shown) -> float:
    """표 자리(표시 공간)에 놓인 가장 고운 이미지의 px/pt. 이미지가 없으면 0."""
    finest = 0.0
    for info in page.get_image_info():
        a, b, c, d = info["transform"][:4]
        area = abs(a * d - b * c)
        rect = quiet_fitz().Rect(info["bbox"]) * page.rotation_matrix
        rect.normalize()
        if area and rect.intersects(shown):
            finest = max(finest, math.sqrt(info["width"] * info["height"] / area))
    return finest


def _tilted_zoom(page, shown) -> float:
    """표 자리(표시 공간)를 돌려 렌더할 배율."""
    zoom = _scan_resolution(page, shown) * _MAX_ENLARGE
    return zoom if _MIN_TILTED_ZOOM <= zoom < _ZOOM else _ZOOM


def _ruled_pixels(page, shown, *, bare: bool = False) -> _TablePixels | None:
    """표 영역의 잉크와, 기울었으면 바로 세워 가른 괘선. `bare`면 괘선이 없는 표도 바로 세운다."""
    pixels = _table_pixels(page, shown)
    if pixels is None:
        return None
    left, top, right, bottom = pixels.table
    slope = _rule_slope(pixels.shade[top:bottom, left:right])
    if slope:
        upright = _table_pixels(page, shown, slope)
        # 바로 세워도 괘선이 없으면 기울기의 근거가 없다(괘선 없는 표는 기운 채로도 풀린다).
        if upright is not None and (bare or upright.hrule.any() or upright.vrule.any()):
            pixels = upright
    if pixels.tilt is None:
        pixels = _with_faint_rules(pixels)
    links = _linking_rules(pixels) & ~pixels.vrule
    return replace(pixels, vrule=pixels.vrule | links, links=links)


def _table_pixels(page, shown, slope: float = 0.0) -> _TablePixels | None:
    """표 영역을 렌더해 잉크와 괘선을 가른다. `slope`가 있으면 그만큼 바로 세워 렌더한다."""
    import numpy as np

    fitz = quiet_fitz()
    clip = +shown
    clip += (-_CLIP_PAD_PT, -_CLIP_PAD_PT, _CLIP_PAD_PT, _CLIP_PAD_PT)
    clip &= page.rect
    if clip.is_empty or clip.width < 4 or clip.height < 4:
        return None
    cos = 1.0 / math.hypot(1.0, slope)
    sin = slope * cos
    zoom = _tilted_zoom(page, shown) if slope else _ZOOM
    pixmap = page.get_pixmap(
        matrix=(
            fitz.Matrix(zoom * cos, -zoom * sin, zoom * sin, zoom * cos, 0, 0)
            if slope else fitz.Matrix(_ZOOM, _ZOOM)
        ),
        clip=clip, colorspace=fitz.csGRAY, alpha=False,
    )
    height, width = pixmap.height, pixmap.width
    if height < 4 or width < 4:
        return None
    gray = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        height, pixmap.stride,
    )[:, :width]
    origin_x, origin_y = pixmap.x, pixmap.y
    frame = _Tilt(cos, sin, origin_x, origin_y, page.derotation_matrix, zoom)
    tilt = frame if slope else None
    inside = None
    if slope:
        # 돌린 렌더의 네 귀퉁이에는 표 상자 밖(위 캡션·아래 본문)이 들어온다 — 뺀다.
        inside = np.empty((height, width), dtype=bool)
        for top in range(0, height, _CHUNK_ROWS):
            rows = np.arange(top, min(height, top + _CHUNK_ROWS))
            xs, ys = tilt.shown(np.arange(width)[None, :] + 0.5, rows[:, None] + 0.5)
            inside[rows] = (
                (xs >= clip.x0) & (xs < clip.x1) & (ys >= clip.y0) & (ys < clip.y1)
            )
        # 기운 표를 감싼 상자에서 표 자신의 폭·높이를 되찾는다.
        bounds = tilt.unwrap(shown)
    else:
        bounds = (
            shown.x0 * _ZOOM - origin_x, shown.y0 * _ZOOM - origin_y,
            shown.x1 * _ZOOM - origin_x, shown.y1 * _ZOOM - origin_y,
        )
    table_x0 = max(0, int(round(bounds[0])))
    table_x1 = min(width, int(round(bounds[2])))
    table_y0 = max(0, int(round(bounds[1])))
    table_y1 = min(height, int(round(bounds[3])))
    if table_x1 - table_x0 < 4 or (table_y1 - table_y0 < 4 and tilt is None):
        return None

    # 1) 바탕(가장 흔한 밝기)과 잉크. 어두운 바탕(흰 글자 표)은 다루지 않는다.
    background = int(np.bincount(
        gray.ravel() if inside is None else gray[inside], minlength=256,
    ).argmax())
    if background < 128:
        return None
    dark = gray < background * _DARK_RATIO
    shade = int(background * _PAPER_RATIO) - np.minimum(gray, int(background * _PAPER_RATIO))
    if not (dark if inside is None else dark & inside).any():
        return None

    # 2) 괘선을 떼어 낸다 — 글자 잉크의 투영을 흐리고, 덮개가 지워서는 안 되는 픽셀이다.
    #    바로 세운 렌더의 괘선은 픽셀 행 두셋에 번져 있다. 1px 키워 이어 붙이고, 키운
    #    채로 떼어 내야 가장자리의 옅은 픽셀이 글자로 남지 않는다.
    h_length, v_length = _rule_lengths((table_x0, table_y0, table_x1, table_y1))
    if tilt is None:
        hrule = _long_runs(dark, h_length)
        vrule = _long_runs(dark.T, v_length).T
    else:
        # OCR 상자가 기운 표의 모서리를 자르면 괘선과 글자가 상자 밖으로 이어진다. 괘선은 상자
        # 밖까지 따라가고, 맨 위와 맨 아래 괘선 사이는 상자 밖이어도 표다.
        hrule = _rules_of_table(
            _tilted_rules(dark, gray, background, h_length), inside, h_length,
        )
        vrule = _rules_of_table(
            _tilted_rules(dark.T, gray.T, background, v_length), inside.T, v_length,
        ).T
        rule_rows = np.flatnonzero(hrule.any(axis=1))
        if len(rule_rows):
            first, last = int(rule_rows[0]), int(rule_rows[-1]) + 1
            rule_columns = np.flatnonzero(hrule.any(axis=0))
            inside[first:last, int(rule_columns[0]):int(rule_columns[-1]) + 1] = True
            table_y0, table_y1 = min(table_y0, first), max(table_y1, last)
        dark &= inside
        shade[~inside] = 0
    return _TablePixels(
        gray, background, dark, shade, hrule, vrule, (table_x0, table_y0, table_x1, table_y1), frame,
    )


def _estimate_grid(
    page, table_rect, cells, rows: int, cols: int, fields=(),
) -> RasterTableGrid | None:
    import numpy as np

    fitz = quiet_fitz()
    if rows <= 0 or cols <= 0 or not cells:
        return None
    # 분석은 표시 공간에서 한다 — 회전 페이지에서도 HTML의 행·열이 화면의 가로·세로다.
    shown = table_rect * page.rotation_matrix
    shown.normalize()
    pixels = _ruled_pixels(page, shown)
    if pixels is None:
        return None
    tilt, frame = pixels.tilt, pixels.frame
    dark, hrule, vrule = pixels.dark, pixels.hrule, pixels.vrule
    table_x0, table_y0, table_x1, table_y1 = pixels.table
    origin_x, origin_y, zoom = frame.origin_x, frame.origin_y, frame.zoom
    height, width = dark.shape

    def to_rect(x0: float, y0: float, x1: float, y1: float):
        """px 상자 → 비회전 PDF 좌표 Rect."""
        rect = fitz.Rect(
            (origin_x + x0) / zoom, (origin_y + y0) / zoom,
            (origin_x + x1) / zoom, (origin_y + y1) / zoom,
        )
        rect = rect * page.derotation_matrix
        rect.normalize()
        return rect

    ink = dark & ~hrule & ~vrule
    if tilt is None:
        # 픽셀 하나를 1pt로 적은 쪽에서는 스캔 픽셀 하나가 분석 렌더의 2px이다.
        coarse = 0 < _scan_resolution(page, shown) < _ZOOM / 1.5
        ink = _without_rule_fringe(ink, hrule, vrule, 2 if coarse else 1)
    hrules = _rule_boxes(hrule, horizontal=True)
    vrules = _rule_boxes(vrule, horizontal=False)

    # 3) 줄 띠 — 가로 투영. 점·악센트 간격은 합치고, 표 밖(여유 띠)에 중심이 있는 띠와
    #    티끌은 버린다.
    row_counts = ink.sum(axis=1)
    merge_px = max(1, int(round(_BAND_MERGE_PT * _ZOOM)))
    merged: list[list[int]] = []
    for y0, y1 in _runs(row_counts >= _MIN_PROJ_PX):
        if merged and y0 - merged[-1][1] <= merge_px:
            merged[-1][1] = y1
        else:
            merged.append([y0, y1])
    bands = [
        (y0, y1) for y0, y1 in merged
        if table_y0 <= (y0 + y1) / 2 <= table_y1
        and int(row_counts[y0:y1].sum()) >= _MIN_BAND_INK_PX
        # 표 상자가 기운 괘선을 비스듬히 자르면 뾰족해진 끝이 괘선에서 떨어져 줄처럼 남고, 굵은
        # 괘선의 번진 가장자리도 1~2px 띠로 남는다.
        and not (tilt is not None and any(
            y0 >= rule[1] - merge_px and y1 <= rule[3] + merge_px for rule in hrules
        ))
    ]
    if len(bands) < rows:
        return None
    in_band = np.zeros(height, dtype=bool)
    for y0, y1 in bands:
        in_band[y0:y1] = True
    ink &= in_band[:, None]

    # 4) 줄 띠 → 행. 괘선이 지나가는 빈 띠는 무조건 행 경계다.
    row_gaps = [(index, bands[index + 1][0] - bands[index][1]) for index in range(len(bands) - 1)]
    forced = {
        index for index, _width in row_gaps
        if hrule[bands[index][1]:bands[index + 1][0]].any()
    }
    row_breaks = _choose_gaps(row_gaps, rows - 1, forced)
    if row_breaks is None:
        return None
    groups: list[tuple[int, int]] = []
    start = 0
    for index in row_breaks + [len(bands) - 1]:
        groups.append((bands[start][0], bands[index][1]))
        start = index + 1
    if len(groups) != rows:
        return None
    row_bounds = [min(table_y0, groups[0][0])]
    row_bounds += [(groups[i][1] + groups[i + 1][0]) // 2 for i in range(rows - 1)]
    row_bounds.append(max(table_y1, groups[-1][1]))

    # 5) 열 경계 — 가로 병합 셀이 없는 행들의 세로 투영에서 빈 띠를 고른다. 표 밖(여유
    #    띠)에 중심이 있는 잉크 덩어리는 이웃 내용이므로 표에서 뺀다.
    simple_rows = [
        row for row in range(rows)
        if not any(
            cell.colspan > 1 and cell.row <= row < cell.row + cell.rowspan for cell in cells
        )
    ] or list(range(rows))
    use = np.zeros(height, dtype=bool)
    for row in simple_rows:
        use[groups[row][0]:groups[row][1]] = True
    column_ink = ink[use].sum(axis=0) >= _MIN_PROJ_PX
    kept_runs = [
        (x0, x1) for x0, x1 in _runs(column_ink)
        if table_x0 <= (x0 + x1) / 2 <= table_x1
    ]
    if not kept_runs:
        return None
    first, last = kept_runs[0][0], kept_runs[-1][1]
    left_edge, right_edge = min(table_x0, first), max(table_x1, last)
    ink[:, :left_edge] = False
    ink[:, right_edge:] = False
    column_ink[:first] = False
    column_ink[last:] = False
    column_gaps = [(x0 + first, x1 + first) for x0, x1 in _runs(~column_ink[first:last])]
    for row in simple_rows:
        use[row_bounds[row]:row_bounds[row + 1]] = True
    lines = _column_rules(vrule, use, zoom)
    beside = round(_CROSSING_GAP_PT * zoom)
    crossed = {
        (x0, x1) for x0, x1 in lines
        if any(
            ink[slice(*groups[row]), max(0, x0 - beside):x0].any()
            and ink[slice(*groups[row]), x1:x1 + beside].any()
            for row in simple_rows
        )
    }
    filled = [
        any(
            cell.col <= col < cell.col + cell.colspan and _plain_text(cell.text).strip()
            and any(cell.row <= row < cell.row + cell.rowspan for row in simple_rows)
            for cell in cells
        )
        for col in range(cols)
    ]
    layouts = []
    if not all(filled):
        # 통째로 빈 열은 글자 사이의 빈 띠로 찾을 수 없다. 빈 칸으로 넘어간 글은 괘선에서 잘려 반만 지워진다.
        layouts = _ruled_columns(lines, column_ink, filled)
        if crossed or len(layouts) > 1:
            return None
    if layouts:
        [inner] = layouts
    else:
        ruled = {
            index for index, (x0, x1) in enumerate(column_gaps)
            if any(x0 <= sum(line) / 2 <= x1 for line in lines if line not in crossed)
        }
        chosen = _choose_gaps(
            [(index, x1 - x0) for index, (x0, x1) in enumerate(column_gaps)], cols - 1, ruled,
        )
        if chosen is None:
            return None
        # 빈 열이 있으면 단어 사이의 틈이 열 경계로 뽑힌다 — 틈이 글자의 높이보다는 넓어야 열이다.
        letter = median(y1 - y0 for y0, y1 in bands)
        if not all(filled) and any(
            index not in ruled and column_gaps[index][1] - column_gaps[index][0] < letter
            for index in chosen
        ):
            return None
        inner = [(column_gaps[index][0] + column_gaps[index][1]) // 2 for index in chosen]
    col_bounds = [left_edge, *inner, right_edge]

    # 6) 서로 다른 셀 사이의 열 경계를 가로지르는 잉크가 없어야 한다 — 가로 병합 셀이
    #    있는 행은 위 빈 띠 계산에 들어가지 않았으므로 여기서 따로 본다.
    owner = {}
    for cell_index, cell in enumerate(cells):
        for row in range(cell.row, cell.row + cell.rowspan):
            for col in range(cell.col, cell.col + cell.colspan):
                owner[(row, col)] = cell_index
    for row in range(rows):
        y0, y1 = groups[row]
        for col in range(1, cols):
            if owner.get((row, col - 1)) == owner.get((row, col)):
                continue
            x = col_bounds[col]
            if int(ink[y0:y1, max(0, x - 1):x + 2].sum()) >= _MIN_PROJ_PX:
                return None

    # 인쇄된 입력란의 네모는 열·행의 자리는 알려 주지만 셀의 글자가 아니다 — 글자로 세면 덮개가
    # 네모를 지우고, 네모를 가로지른 열 경계 너머의 변이 옆 칸 글자가 된다.
    with_frames, marks = ink, []
    fields = [((rect * page.rotation_matrix).normalize(), mark) for rect, mark in fields]
    if fields:
        frame_px, marks = _field_frames(
            pixels.shade > 0, dark, vrule & ~pixels.links, frame, fields,
        )
        ink = ink & ~frame_px
    check_boxes = [frame._upright(*((rect.tl + rect.br) / 2)) for rect, mark in fields if mark]

    # 7) 셀마다 잉크 상자 — 글자가 있는 셀에 잉크가 없으면 격자가 HTML과 다르다. 셀
    #    잉크 폭이 글자 수에 비해 지나치게 넓으면 이웃 칸 글자를 품은 것이다.
    boxes: list[tuple[int, int, int, int] | None] = []
    # 셀 안의 체크 상자까지 품은 상자 — 번역 자리는 이것으로, 덮개는 글자만으로 잡는다.
    spots: list[tuple[int, int, int, int] | None] = []
    beside_marks = set()
    widths_per_char: list[float] = []
    for cell in cells:
        x0, x1 = col_bounds[cell.col], col_bounds[cell.col + cell.colspan]
        y0, y1 = row_bounds[cell.row], row_bounds[cell.row + cell.rowspan]
        ys, xs = np.nonzero(ink[y0:y1, x0:x1])
        text = _plain_text(cell.text).strip()
        if len(ys) < _MIN_CELL_INK_PX and text:
            ys, xs = np.nonzero(with_frames[y0:y1, x0:x1])     # '☐'만 있는 셀
        if len(ys) < _MIN_CELL_INK_PX:
            if text:
                return None
            boxes.append(None)
            spots.append(None)
            continue
        box = (
            x0 + int(xs.min()), y0 + int(ys.min()),
            x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1,
        )
        boxes.append(box)
        spot = [box] + [
            area for area in marks
            if x0 <= (area[0] + area[2]) / 2 < x1 and y0 <= (area[1] + area[3]) / 2 < y1
        ]
        # 상자가 하나뿐이면 번역은 원문 글자 자리에서 시작한다. 기운 표는 상자를 나중에 비킬 수 없다.
        if (
            len(spot) == 2 and sum(x0 <= x < x1 and y0 <= y < y1 for x, y in check_boxes) == 1
            and (spot[1][2] <= box[0] or tilt is not None and box[2] <= spot[1][0])
        ):
            beside_marks.add(len(spots))
        spots.append((
            min(area[0] for area in spot), min(area[1] for area in spot),
            max(area[2] for area in spot), max(area[3] for area in spot),
        ))
        chars = len("".join(text.split()))
        if "\n" not in text and chars >= _WIDTH_CHECK_MIN_CHARS:
            widths_per_char.append((box[2] - box[0]) / chars)
    if len(widths_per_char) >= 3:
        typical = median(widths_per_char)
        if typical > 0 and max(widths_per_char) > typical * _WIDTH_PER_CHAR_RATIO:
            return None

    def baseline_px(y0: int, y1: int, x0: int, x1: int) -> int:
        """줄 띠 [y0, y1)·열 [x0, x1)에서 투영이 짙은 마지막 픽셀 줄의 아랫변."""
        counts = ink[y0:y1, x0:x1].sum(axis=1)
        dense = np.flatnonzero(counts >= max(1, counts.max() * _BASELINE_DENSITY))
        return y0 + int(dense[-1]) + 1 if len(dense) else y1

    # 줄 띠는 입력란의 네모까지 품는다 — 크기는 글자의 윗변에서 잰다.
    ascents = [
        (baseline_px(y0, y1, 0, width) - y0 - int(inked.argmax())) / zoom
        for y0, y1 in bands if (inked := ink[y0:y1].any(axis=1)).any()
    ]
    font_pt = median(ascents) / _ASCENT_EM if ascents else None

    # 글자가 큰 표는 글자마다 다른 옆 여백도 번진 가장자리도 그만큼 크다.
    enlarged = max(1.0, (font_pt or 0.0) * zoom / (_TILT_STEP_FONT_PT * _ZOOM))

    # 8) 정렬 — 원문 잉크가 열(병합 셀이면 그 셀이 덮는 열들)의 글자 범위 안 어디에 있나.
    column_extent: dict[int, tuple[int, int]] = {}
    for cell, box in zip(cells, spots):
        if box is None or cell.colspan != 1:
            continue
        low, high = column_extent.get(cell.col, (box[0], box[2]))
        column_extent[cell.col] = (min(low, box[0]), max(high, box[2]))
    slack = 2.0 * _ZOOM * enlarged
    aligns = []
    for index, (cell, box) in enumerate(zip(cells, spots)):
        if box is None or index in beside_marks:
            aligns.append(0)
            continue
        spans = [column_extent[c] for c in range(cell.col, cell.col + cell.colspan) if c in column_extent]
        low = min((extent[0] for extent in spans), default=box[0])
        high = max((extent[1] for extent in spans), default=box[2])
        before, after = box[0] - low, high - box[2]
        if before > slack and after > slack and abs(before - after) <= max(slack, (high - low) * 0.15):
            aligns.append(1)
        elif after <= slack < before:
            aligns.append(2)
        elif before <= slack and after <= slack and cell.colspan == 1:
            aligns.append(None)
        else:
            aligns.append(0)
    # 열의 폭을 정한 가장 긴 글은 어느 쪽에 맞춰도 그 자리다 — 같은 열의 다른 칸을 따라야 그쪽 여백을 쓴다.
    column_aligns: dict[int, set[int]] = {}
    for cell, box, align in zip(cells, spots, aligns):
        if box is not None and align is not None and cell.colspan == 1:
            column_aligns.setdefault(cell.col, set()).add(align)
    for index, cell in enumerate(cells):
        if aligns[index] is None:
            others = column_aligns.get(cell.col)
            if others is None:               # 모두 같은 폭이면 양옆 괘선까지의 여백으로 본다
                right = _set_against_right(*column_extent[cell.col], lines, 2 * slack)
                others = {2 if right else 0}
            aligns[index] = min(others) if len(others) == 1 else 0
    spots = [boxes[index] if index in beside_marks else spot for index, spot in enumerate(spots)]

    # 9) 조판 사각형과 덮개. 괘선은 셀 안쪽으로 들어온 것만 잘라 낸다.
    rule_gap = (_RULE_TEXT_GAP_PT if tilt is None else _TILT_RULE_TEXT_GAP_PT) * _ZOOM
    edge = _CELL_EDGE_PAD_PT * _ZOOM
    cell_rects = []
    ink_rects = []
    cover_rects = []
    tilted_cells = []
    covers = []
    cut_cells = set()
    strip_count = 0
    pad = _INK_PAD_PT * _ZOOM * enlarged
    tick = max(_MAX_TICK_PX, _MAX_TICK_EM * (font_pt or 0.0) * zoom)
    for cell, spot, box, align in zip(cells, spots, boxes, aligns):
        x0, x1 = col_bounds[cell.col], col_bounds[cell.col + cell.colspan]
        y0, y1 = row_bounds[cell.row], row_bounds[cell.row + cell.rowspan]
        center_x = (spot[0] + spot[2]) / 2 if spot else (x0 + x1) / 2
        center_y = (spot[1] + spot[3]) / 2 if spot else (y0 + y1) / 2
        # 열 경계(빈 띠 가운데)에서는 조금 띄우고, 표 바깥 가장자리는 그대로 쓴다.
        lo_x = float(x0) + (edge if cell.col > 0 else 0.0)
        hi_x = float(x1) - (edge if cell.col + cell.colspan < cols else 0.0)
        lo_y, hi_y = float(y0), float(y1)
        # 셀 경계(빈 띠 가운데)가 괘선 가장자리에 딱 붙는 경우도 있다 — 간격 안에 든 괘선도 민다.
        for rx0, ry0, rx1, ry1 in hrules:
            if (
                min(rx1, x1) - max(rx0, x0) < (x1 - x0) * 0.5
                or ry1 + rule_gap <= lo_y or ry0 - rule_gap >= hi_y
            ):
                continue
            if tilt is not None:
                ry0, ry1 = _drawn_rows(
                    pixels.gray, pixels.background, ry0, ry1, max(rx0, x0), min(rx1, x1),
                )
            if (ry0 + ry1) / 2 < center_y:
                lo_y = max(lo_y, ry1 + rule_gap)
            else:
                hi_y = min(hi_y, ry0 - rule_gap)
        for rx0, ry0, rx1, ry1 in vrules:
            if (
                min(ry1, y1) - max(ry0, y0) < (y1 - y0) * 0.5
                or rx1 + rule_gap <= lo_x or rx0 - rule_gap >= hi_x
            ):
                continue
            if tilt is not None:
                rx0, rx1 = _drawn_rows(
                    pixels.gray.T, pixels.background, rx0, rx1, max(ry0, y0), min(ry1, y1),
                )
            if (rx0 + rx1) / 2 < center_x:
                lo_x = max(lo_x, rx1 + rule_gap)
            else:
                hi_x = min(hi_x, rx0 - rule_gap)
        # 원문 글자 자리에 맞춘다 — 왼쪽 정렬이면 원문이 시작하던 x에서, 오른쪽이면 끝나던
        # x까지, 가운데면 원문 중심을 축으로(열 경계 안에서 좌우 대칭) 쓴다.
        if spot is not None and align == 0:
            lo_x = max(lo_x, min(float(spot[0]), hi_x - 2))
        elif spot is not None and align == 2:
            hi_x = min(hi_x, max(float(spot[2]), lo_x + 2))
        elif spot is not None and align == 1:
            half = min(center_x - lo_x, hi_x - center_x)
            lo_x, hi_x = center_x - half, center_x + half
        if hi_x - lo_x < 2 or hi_y - lo_y < 2:
            return None
        if tilt is None:
            cell_rects.append(to_rect(lo_x, lo_y, hi_x, hi_y))
        else:
            inner = (lo_x, lo_y, hi_x, hi_y)
            # 대표 사각형 — 원문 글자 폭만큼. 긴 글이면 높이가 절반은 남는 폭까지만.
            source_width = spot[2] - spot[0] if spot else 0
            widest = (hi_y - lo_y) / 2 / abs(tilt.sin)
            tilted_cells.append(inner)
            cell_rects.append(tilt.inner_rect(inner, align, min(source_width, widest) / zoom))
        if box is None:
            ink_rects.append(None)
            cover_rects.append(())
            covers.append((0, 0, 0, 0))
            continue
        center_x, center_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        cover = [
            max(float(x0), box[0] - pad), max(float(y0), box[1] - pad),
            min(float(x1), box[2] + pad), min(float(y1), box[3] + pad),
        ]
        # 기운 덮개 조각은 띠를 `step`만큼 넘으므로 괘선 앞에서 그만큼 먼저 멈춘다.
        step = 0.0
        if tilt is not None:
            step = min([_TILT_STEP_PT * _ZOOM * enlarged] + [
                max(gap, _TILT_MIN_STEP_PT * _ZOOM * enlarged)
                for rx0, ry0, rx1, ry1 in hrules
                if rx1 > cover[0] and rx0 < cover[2]
                for gap in (box[1] - ry1, ry0 - box[3])
                if gap > -(ry1 - ry0)
            ])
        near = step if tilt is not None else 1.0
        touched = tilt is not None           # 덮개 밑에 디센더의 끝이 남을 수 있는가
        for rx0, ry0, rx1, ry1 in hrules:
            if (
                rx1 <= cover[0] or rx0 >= cover[2]
                or ry1 + near <= cover[1] or ry0 - near >= cover[3]
            ):
                continue
            if tilt is not None:
                ry0, ry1 = _drawn_rows(
                    pixels.gray, pixels.background, ry0, ry1,
                    max(rx0, cover[0]), min(rx1, cover[2]),
                )
            else:
                drawn = ry0
                ry0, ry1 = _with_edge_rows(
                    pixels.gray, pixels.background, ry0, ry1,
                    max(rx0, cover[0]), min(rx1, cover[2]), box[1], box[3],
                )
                if ry0 == drawn > center_y and rx0 <= box[0] and rx1 >= box[2]:
                    # 디센더가 닿은 행도 괘선의 가장자리다 — 획만 따로 덮는다.
                    ry0, touched = ry0 - 1, True
            if (ry0 + ry1) / 2 < center_y:
                cover[1] = max(cover[1], float(ry1) + step)
            else:
                cover[3] = min(cover[3], float(ry0) - step)
        for rx0, ry0, rx1, ry1 in vrules:
            if (
                rx1 + near <= cover[0] or rx0 - near >= cover[2]
                or ry1 <= cover[1] or ry0 >= cover[3]
            ):
                continue
            if (
                rx0 >= box[0] and rx1 <= box[2]
                and min(ry1, box[3]) - max(ry0, box[1]) < (box[3] - box[1]) * 0.5
            ):
                # 병합 셀의 글자 위나 아래에서 끝나는 괘선이다. 옆에서 자르면 그 너머의 글자가 남는다.
                if (ry0 + ry1) / 2 < center_y:
                    cover[1] = max(cover[1], float(ry1) + step)
                else:
                    cover[3] = min(cover[3], float(ry0) - step)
                continue
            if tilt is not None:
                rx0, rx1 = _drawn_rows(
                    pixels.gray.T, pixels.background, rx0, rx1,
                    max(ry0, cover[1]), min(ry1, cover[3]),
                )
            else:
                rx0, rx1 = _with_edge_rows(
                    pixels.gray.T, pixels.background, rx0, rx1,
                    max(ry0, cover[1]), min(ry1, cover[3]), box[0], box[2],
                )
            if (rx0 + rx1) / 2 < center_x:
                cover[0] = max(cover[0], float(rx1) + step)
            else:
                cover[2] = min(cover[2], float(rx0) - step)
        if cover[2] <= cover[0] or cover[3] <= cover[1]:
            return None                      # 글자를 덮을 자리가 없으면 번역과 겹친다
        # 세로 괘선 너머의 잉크는 병합 셀이나 괘선을 넘어간 글이 아니면 옆 칸의 것(입력란 테두리 등)이다.
        beyond = [cover[1] - box[1], box[3] - cover[3]]
        if cell.colspan > 1 or any(box[0] < left and right < box[2] for left, right in crossed):
            beyond += [cover[0] - box[0], box[2] - cover[2]]
        if max(beyond) > tick + step:
            cut_cells.add(len(ink_rects))
        covers.append((
            int(cover[0]), int(cover[1]), math.ceil(cover[2]), math.ceil(cover[3]),
        ))
        tick_boxes = _tick_boxes(
            pixels.gray, pixels.background, hrules, box, cover, straight=tilt is None,
        ) if touched else []
        if tilt is None:
            ink_rects.append(to_rect(*cover))
            cover_rects.append(tuple(to_rect(*area) for area in (cover, *tick_boxes)) if tick_boxes else ())
        else:
            if strip_count + tilt.strip_count(cover, step) > _MAX_TABLE_STRIPS:
                return None
            strips = tilt.strips(cover, step)
            bounds = +strips[0]
            for strip in strips[1:]:
                bounds.include_rect(strip)
            ink_rects.append(bounds)
            for tick_box in tick_boxes:
                strips += tilt.strips(tick_box, step)
            cover_rects.append(strips)
            strip_count += len(strips)

    baselines = []
    for box in boxes:
        # 셀 잉크가 시작하는 줄 띠에서 그 셀 글자의 baseline.
        band = None if box is None else next(
            ((y0, y1) for y0, y1 in bands if y1 > box[1]), None,
        )
        if band is None:
            baselines.append(None)
            continue
        baselines.append((origin_y + baseline_px(band[0], band[1], box[0], box[2])) / zoom)
    glyphs = _CellGlyphs(ink, tuple(covers), frame, pixels.gray)
    if tilt is None:
        rules = tuple(to_rect(*box) for box in hrules + vrules)
        return RasterTableGrid(
            tuple(cell_rects), tuple(ink_rects), tuple(aligns), rules, font_pt,
            tuple(baselines), tuple(cover_rects), cut_cells=frozenset(cut_cells),
            beside_marks=frozenset(beside_marks), glyphs=glyphs,
        )
    return RasterTableGrid(
        tuple(cell_rects), tuple(ink_rects), tuple(aligns), (), font_pt,
        tuple(baselines), tuple(cover_rects), tuple(tilted_cells), tilt,
        frozenset(cut_cells), frozenset(beside_marks), glyphs,
    )
