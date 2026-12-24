"""HTML 표 파싱과 원문 PDF 위 셀 격자 복원."""
from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
from statistics import median

from ..pdf import quiet_fitz
from .constants import _MAX_TABLE_CELLS, _MIN_FONT_PT, _TABLE_RULE_TEXT_GAP_PT
from .geometry import _holds_center, _rect_horizontal_overlap
from .models import _RawTableCell, _SourceSpan, _TableCell
from .spans import _ownership_text, _source_span_records, _span_redaction_band
from .text import _plain_text


class _TableParser(HTMLParser):
    """번역 레이아웃의 HTML table을 span 정보와 함께 파싱한다."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[_RawTableCell]] = []
        self._row: list[_RawTableCell] | None = None
        self._cell: list[str] | None = None
        self._rowspan = 1
        self._colspan = 1

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
            values = {str(key).lower(): str(value) for key, value in attrs if value is not None}
            try:
                self._rowspan = max(1, int(values.get("rowspan", "1")))
                self._colspan = max(1, int(values.get("colspan", "1")))
            except ValueError:
                self._rowspan = self._colspan = 1
        elif tag == "br" and self._cell is not None:
            self._cell.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("td", "th") and self._row is not None and self._cell is not None:
            self._row.append(_RawTableCell(
                _plain_text("".join(self._cell)),
                self._rowspan,
                self._colspan,
            ))
            self._cell = None
            self._rowspan = self._colspan = 1
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def _table_cells(content: str) -> tuple[list[_TableCell], int, int] | None:
    """HTML 표를 rowspan/colspan을 보존한 논리 셀과 격자 크기로 변환한다."""
    parser = _TableParser()
    try:
        parser.feed(content)
        parser.close()
    except Exception:  # noqa: BLE001 — 손상 OCR HTML은 표 번역만 보수적으로 생략
        return None
    if not parser.rows or not parser.rows[0]:
        return None

    occupied: dict[tuple[int, int], _TableCell] = {}
    cells: list[_TableCell] = []
    max_col = 0
    for row_index, raw_row in enumerate(parser.rows):
        col_index = 0
        for raw in raw_row:
            if (
                len(cells) >= _MAX_TABLE_CELLS
                or raw.rowspan > _MAX_TABLE_CELLS
                or raw.colspan > _MAX_TABLE_CELLS
                or raw.rowspan * raw.colspan > _MAX_TABLE_CELLS
            ):
                return None
            while (row_index, col_index) in occupied:
                col_index += 1
            cell = _TableCell(
                row_index,
                col_index,
                raw.rowspan,
                raw.colspan,
                raw.text,
            )
            for rr in range(row_index, row_index + raw.rowspan):
                for cc in range(col_index, col_index + raw.colspan):
                    if (rr, cc) in occupied:
                        return None
                    occupied[(rr, cc)] = cell
            cells.append(cell)
            col_index += raw.colspan
            max_col = max(max_col, col_index)

    row_count = max((row + 1 for row, _ in occupied), default=0)
    if row_count == 0 or max_col == 0:
        return None
    if any((row, col) not in occupied
           for row in range(row_count) for col in range(max_col)):
        return None
    return cells, row_count, max_col


def _table_matrix(content: str) -> list[list[str]] | None:
    """호환용 펼친 행렬. span 셀은 점유하는 모든 격자 위치에 같은 값을 둔다."""
    parsed = _table_cells(content)
    if parsed is None:
        return None
    cells, rows, cols = parsed
    matrix = [["" for _ in range(cols)] for _ in range(rows)]
    for cell in cells:
        for row in range(cell.row, cell.row + cell.rowspan):
            for col in range(cell.col, cell.col + cell.colspan):
                matrix[row][col] = cell.text
    return matrix


def _grid_boundaries(
    centers: list[list[float]], lo: float, hi: float, *, rules=(), extents=(),
) -> list[float]:
    """행/열별 관측 중심값을 경계로 변환. 관측이 비면 균등 분할 폴백.

    경계는 이웃한 중심의 가운데다. `rules`(괘선 위치)와 `extents`(행/열별 관측 글자의 `(시작, 끝)`)를
    주면 두 중심 사이의 괘선이, 없으면 두 열의 글자 사이 빈 자리의 가운데가 경계다.
    """
    n = len(centers)
    values: list[float] = []
    for i, samples in enumerate(centers):
        values.append(median(samples) if samples else lo + (i + 0.5) * (hi - lo) / n)
    # OCR/search 오차로 순서가 뒤집히면 안전한 균등 격자로 폴백한다.
    if any(values[i] >= values[i + 1] for i in range(n - 1)):
        values = [lo + (i + 0.5) * (hi - lo) / n for i in range(n)]

    def edge(i: int) -> float:
        middle = (values[i] + values[i + 1]) / 2
        between = [rule for rule in rules if values[i] < rule < values[i + 1]]
        if between:
            return min(between, key=lambda rule: abs(rule - middle))
        if extents and extents[i] and extents[i + 1]:
            end = max(high for _low, high in extents[i])
            start = min(low for low, _high in extents[i + 1])
            if end < start:
                return (end + start) / 2
        return middle

    return [lo] + [edge(i) for i in range(n - 1)] + [hi]


def _drawing_horizontal_segments(drawing: dict) -> list[tuple[float, float, float, float]]:
    """벡터 도형 하나에서 가로 선분 `(x0, x1, y, width)`만 뽑는다."""
    segments: list[tuple[float, float, float, float]] = []
    width = max(0.1, float(drawing.get("width") or 0.1))
    for item in drawing.get("items", []):
        if not item or item[0] != "l" or len(item) < 3:
            continue
        start, end = item[1], item[2]
        if abs(float(start.y) - float(end.y)) > max(0.5, width):
            continue
        x0, x1 = sorted((float(start.x), float(end.x)))
        y = (float(start.y) + float(end.y)) / 2
        segments.append((x0, x1, y, width))
    return segments


# 이보다 얇은 사각형은 채운 괘선이다(Word·Chrome은 괘선을 선이 아니라 사각형으로 그린다).
_RULE_MAX_THICKNESS_PT = 2.0
# 이만큼 안에 나란한 선은 괘선 하나다(겹선, 셀마다 따로 그린 테두리).
_RULE_MERGE_PT = 2.5
# 괘선은 평균 행 높이·열 폭의 이 비율보다 길다 — 셀 안의 작은 상자·밑줄은 셀을 나누지 않는다.
_RULE_MIN_CELL_FRACTION = 0.6
# OCR 표 상자가 바깥 괘선에서 벗어나는 거리.
_RULE_BOX_SLACK_PT = 6.0


def _drawing_rules(drawing: dict) -> list[tuple[bool, float, float, float]]:
    """벡터 도형 하나의 가로·세로 선분 `(세로인가, 위치, 시작, 끝)` — 가는 사각형과 상자의 네 변도 선이다."""
    out: list[tuple[bool, float, float, float]] = []
    for item in drawing.get("items", ()):
        if item[0] == "l":
            start, end = item[1], item[2]
            width, height = abs(start.x - end.x), abs(start.y - end.y)
            if min(width, height) <= 0.5 < max(width, height):
                vertical = height > width
                low, high = sorted((start.y, end.y) if vertical else (start.x, end.x))
                middle = (start.x + end.x) / 2 if vertical else (start.y + end.y) / 2
                out.append((vertical, middle, low, high))
        elif item[0] == "re":
            rect = item[1]
            if rect.width <= _RULE_MAX_THICKNESS_PT < rect.height:
                out.append((True, (rect.x0 + rect.x1) / 2, rect.y0, rect.y1))
            elif rect.height <= _RULE_MAX_THICKNESS_PT < rect.width:
                out.append((False, (rect.y0 + rect.y1) / 2, rect.x0, rect.x1))
            elif "s" in str(drawing.get("type") or ""):
                out.extend((True, x, rect.y0, rect.y1) for x in (rect.x0, rect.x1))
                out.extend((False, y, rect.x0, rect.x1) for y in (rect.y0, rect.y1))
    return out


@dataclass(frozen=True)
class _TableRules:
    """표를 나누는 괘선 — 선마다 `(위치, [(시작, 끝), …])`. 병합 셀을 지나지 않는 선은 끊겨 있다."""

    columns: tuple
    rows: tuple

    def crossed_by(self, ink) -> bool:
        """글자 상자가 괘선에 걸쳤는가. 글자 상자의 위아래에는 빈 자리가 있어 가운데만 본다."""
        margin = ink.height * 0.3
        return any(
            ink.x0 + 0.5 < x < ink.x1 - 0.5
            and any(low < ink.y1 - margin and high > ink.y0 + margin for low, high in pieces)
            for x, pieces in self.columns
        ) or any(
            ink.y0 + margin < y < ink.y1 - margin
            and any(low < ink.x1 - 0.5 and high > ink.x0 + 0.5 for low, high in pieces)
            for y, pieces in self.rows
        )


def _table_rules(segments, table_rect, rows: int, cols: int) -> _TableRules:
    """페이지의 선분(`_drawing_rules`)에서 이 표의 셀을 나누는 괘선을 고른다."""
    zone = table_rect + (
        -_RULE_BOX_SLACK_PT, -_RULE_BOX_SLACK_PT, _RULE_BOX_SLACK_PT, _RULE_BOX_SLACK_PT,
    )

    def lines(vertical: bool, near, far, start, end, least: float) -> tuple:
        found: list[tuple[list[float], list[list[float]]]] = []
        for _kind, position, low, high in sorted(
            segment for segment in segments
            if segment[0] == vertical and near <= segment[1] <= far
            and min(segment[3], end) > max(segment[2], start)
        ):
            if not found or position - found[-1][0][-1] > _RULE_MERGE_PT:
                found.append(([], []))
            found[-1][0].append(position)
            found[-1][1].append([max(low, start), min(high, end)])
        out = []
        for positions, pieces in found:
            joined: list[list[float]] = []
            for low, high in sorted(pieces):
                if joined and low <= joined[-1][1] + _RULE_MERGE_PT:
                    joined[-1][1] = max(joined[-1][1], high)
                else:
                    joined.append([low, high])
            if max(high - low for low, high in joined) >= least:
                out.append(((positions[0] + positions[-1]) / 2, tuple(map(tuple, joined))))
        return tuple(out)

    return _TableRules(
        lines(True, zone.x0, zone.x1, zone.y0, zone.y1,
              table_rect.height / rows * _RULE_MIN_CELL_FRACTION),
        lines(False, zone.y0, zone.y1, zone.x0, zone.x1,
              table_rect.width / cols * _RULE_MIN_CELL_FRACTION),
    )


def _ruled_boundaries(lines, count: int, centers, low: float, high: float) -> list[float] | None:
    """괘선 위치로 정한 행·열 `count`개의 경계. 괘선 수가 맞지 않으면 None.

    `centers`는 표 안 글자의 중심, `low`·`high`는 바깥 괘선이 없을 때의 가장자리다.
    """
    if not centers:
        return None
    positions = [position for position, _pieces in lines]
    first, last = min(centers), max(centers)
    inner = [position for position in positions if first < position < last]
    if len(inner) == count - 1:
        return [
            max((position for position in positions if position <= first), default=min(low, first)),
            *inner,
            min((position for position in positions if position >= last), default=max(high, last)),
        ]
    # 가장자리 열·행이 통째로 비었으면 글자가 한쪽에만 있는 괘선도 안쪽 경계다.
    if len(positions) == count + 1 and positions[0] < first and last < positions[-1]:
        return positions
    return None


def _ruled_cell_rects(
    page, table_rect, cells: list[_TableCell], rows: int, cols: int, rules: _TableRules,
    records: list[_SourceSpan], *, cache: dict | None = None,
) -> list[object] | None:
    """벡터 괘선에 맞춘 셀 사각형. 셀에 제 글자가 없으면 괘선이 표와 맞지 않는 것이라 None."""
    if page.rotation:
        return None                          # HTML의 행·열은 화면의 가로·세로다
    centers = [
        (span.rect.tl + span.rect.br) / 2 for span in records
        if span.visible and table_rect.contains((span.rect.tl + span.rect.br) / 2)
    ]
    xs = _ruled_boundaries(
        rules.columns, cols, [center.x for center in centers], table_rect.x0, table_rect.x1,
    )
    ys = _ruled_boundaries(
        rules.rows, rows, [center.y for center in centers], table_rect.y0, table_rect.y1,
    )
    rects, _trusted = _table_cell_rects(
        page, table_rect, cells, rows, cols, cache=cache, rules=rules, bounds=(xs, ys),
    )
    filled = matched = 0
    for cell, rect in zip(cells, rects):
        text = _ownership_text(cell.text)
        if not text:
            continue
        inside = _ownership_text("".join(span.text for span in _spans_in(rect, records)))
        if not inside:
            return None
        filled += 1
        matched += text in inside or inside in text
    return rects if matched * 2 >= filled else None


def _spans_in(rect, records: list[_SourceSpan]) -> list[_SourceSpan]:
    """중심이 `rect` 안에 있는 span."""
    return [span for span in records if _holds_center(rect, span.rect)]


def _narrow_to_source(rect, spans: list[_SourceSpan], align: int):
    """셀 사각형을 원문이 시작하던 자리(오른쪽 정렬이면 끝나던 자리)에 맞춘다."""
    out = +rect
    if spans and align == 0:
        out.x0 = max(out.x0, min(span.rect.x0 for span in spans))
    elif spans and align == 2:
        out.x1 = min(out.x1, max(span.rect.x1 for span in spans))
    return rect if out.is_empty else out


def _horizontal_table_rules(
    page, table_rect, segments: list[tuple[float, float, float, float]] | None = None,
) -> list[tuple[float, float, float, float]]:
    """표 영역의 가로 rule을 `(x0, x1, y, width)`로 반환한다.

    `segments`는 페이지에서 이미 한 번 뽑아 둔 가로 선분이다(`build`가 장애물을
    모을 때 같은 `get_drawings()` 결과에서 만든다). 넘기지 않으면 직접 읽지만,
    표 블록 수 × 계획 패스 수만큼 페이지 벡터 목록 전체를 다시 파싱하게 된다 —
    path가 10^5~10^6개인 차트 페이지에서 그만큼 빌드가 늘어난다.
    """
    if segments is None:
        try:
            drawings = page.get_drawings()
        except Exception:  # noqa: BLE001 — rule 보정은 품질 향상용
            return []
        segments = [
            segment
            for drawing in drawings
            for segment in _drawing_horizontal_segments(drawing)
        ]
    return [
        (x0, x1, y, width)
        for x0, x1, y, width in segments
        if not (
            x1 < table_rect.x0 - 2
            or x0 > table_rect.x1 + 2
            or y < table_rect.y0 - 3
            or y > table_rect.y1 + 3
        )
    ]


def _search_textpage(page, clip, cache: dict | None):
    """표 검색 영역의 TextPage 하나 — 셀 검색과 원문 유무 판정이 같이 쓴다.

    `page.search_for(text, clip=...)`는 textpage를 넘기지 않으면 **호출마다** 새
    TextPage를 만들고 clip과 무관하게 페이지 콘텐츠 스트림 전체를 다시 해석한다.
    셀이 200개면 200번이다(벡터 과다 페이지에서 표 하나에 수 초~수십 초). 플래그는
    textpage 없이 부를 때 search_for가 쓰는 기본값과 같아야 검색 결과가 같다.
    실패하면 None — 호출부는 예전처럼 호출마다 만드는 경로로 돌아간다.
    """
    fitz = quiet_fitz()
    key = ("textpage", round(clip.x0, 3), round(clip.y0, 3), round(clip.x1, 3), round(clip.y1, 3))
    if cache is not None and key in cache:
        return cache[key]
    try:
        textpage = page.get_textpage(
            clip=clip,
            flags=(
                fitz.TEXT_DEHYPHENATE
                | fitz.TEXT_PRESERVE_WHITESPACE
                | fitz.TEXT_PRESERVE_LIGATURES
                | fitz.TEXT_MEDIABOX_CLIP
            ),
        )
    except Exception:  # noqa: BLE001 — 검색은 호출별 TextPage로 폴백
        textpage = None
    if cache is not None:
        cache[key] = textpage
    return textpage


def _table_cell_rects(
    page,
    table_rect,
    original: list[_TableCell],
    rows: int,
    cols: int,
    *,
    cache: dict | None = None,
    rules: _TableRules | None = None,
    bounds: tuple[list[float] | None, list[float] | None] = (None, None),
) -> tuple[list[object], bool]:
    """원문 셀 검색 중심으로 표 격자를 추정해 `(셀 사각형, 격자 신뢰 여부)`를 낸다.

    `grid_trusted=False`는 원문 셀을 거의 찾지 못해 균등 분할로 강행했다는 뜻이다
    — 호출부는 그런 표를 교체하지 말고 원문 그대로 보존해야 한다.

    `cache`는 한 페이지의 계획 동안 살아 있는 분석 캐시다. 같은 표를 계획 패스마다
    다시 볼 때 TextPage와 가로 선분 목록을 재사용한다. `rules`를 주면 경계를 괘선에 맞추고,
    `bounds`는 괘선만으로 이미 정한 (열, 행) 경계다.
    """
    x_centers: list[list[float]] = [[] for _ in range(cols)]
    y_centers: list[list[float]] = [[] for _ in range(rows)]
    x_extents: list[list[tuple[float, float]]] = [[] for _ in range(cols)]
    y_extents: list[list[tuple[float, float]]] = [[] for _ in range(rows)]
    fitz = quiet_fitz()
    search_clip = +table_rect
    search_clip += (-2.0, -12.0, 2.0, 12.0)
    search_clip &= page.mediabox
    textpage = _search_textpage(page, search_clip, cache)
    observed: list[object] = []
    for cell in original:
        if not cell.text:
            continue
        expected_x = table_rect.x0 + (
            cell.col + cell.colspan / 2
        ) * table_rect.width / cols
        expected_y = table_rect.y0 + (
            cell.row + cell.rowspan / 2
        ) * table_rect.height / rows
        # 괘선에 맞춰 다시 볼 때와 다음 계획 패스에서 같은 검색을 되풀이하지 않는다.
        key = ("cell_hits", tuple(search_clip), cell.text)
        hits = cache.get(key) if cache is not None else None
        if hits is None:
            hits = (
                page.search_for(cell.text, textpage=textpage)
                if textpage is not None
                else page.search_for(cell.text, clip=search_clip)
            )
            if cache is not None:
                cache[key] = hits
        if not hits:
            continue
        hit = min(hits, key=lambda r: abs((r.x0 + r.x1) / 2 - expected_x)
                  + abs((r.y0 + r.y1) / 2 - expected_y))
        observed.append(hit)
        if cell.colspan == 1:
            x_centers[cell.col].append((hit.x0 + hit.x1) / 2)
            x_extents[cell.col].append((hit.x0, hit.x1))
        if cell.rowspan == 1:
            y_centers[cell.row].append((hit.y0 + hit.y1) / 2)
            y_extents[cell.row].append((hit.y0, hit.y1))
    grid_x0 = min([table_rect.x0] + [hit.x0 - 2.0 for hit in observed])
    grid_x1 = max([table_rect.x1] + [hit.x1 + 2.0 for hit in observed])
    grid_y0 = min([table_rect.y0] + [hit.y0 - 1.0 for hit in observed])
    grid_y1 = max([table_rect.y1] + [hit.y1 + 1.0 for hit in observed])
    # 텍스트 레이어가 있는 표에서 원문 셀 검색이 절반도 맞지 않으면 아래 균등
    # 격자는 실제 열 폭과 무관하다 — 번역문이 엉뚱한 셀에 찍히고 인접 셀 원문이
    # 리댁션된다. 텍스트 레이어가 없는 표는 여기서 신뢰로 둔다: 원문이 스캔 픽셀인
    # 표(래스터 원문 블록)는 이 격자를 쓰지 않는다 — 바뀐 셀을 바탕색으로 덮으므로
    # 균등 격자는 이웃 셀 글자와 괘선을 지운다(감사 pdf-1). 그런 표는 raster_tables가
    # 픽셀의 빈 띠로 경계를 찾는다. 여기 오는 것은 덮개도 지울 원문도 없는 표뿐이다.
    try:
        source_text = (
            textpage.extractText()
            if textpage is not None
            else page.get_text("text", clip=search_clip)
        )
        has_source_text = bool(source_text.strip())
    except Exception:  # noqa: BLE001 — 추출 실패는 스캔 표와 같게 취급
        has_source_text = False
    grid_trusted = not has_source_text or (
        len(observed) * 2 >= sum(1 for cell in original if cell.text)
    )
    if rules is None:
        xs = _grid_boundaries(x_centers, grid_x0, grid_x1)
        ys = _grid_boundaries(y_centers, grid_y0, grid_y1)
    else:
        columns, lines = ([position for position, _pieces in axis] for axis in (rules.columns, rules.rows))
        xs = bounds[0] or _grid_boundaries(x_centers, grid_x0, grid_x1, rules=columns, extents=x_extents)
        ys = bounds[1] or _grid_boundaries(y_centers, grid_y0, grid_y1, rules=lines, extents=y_extents)
    horizontal_rules = _horizontal_table_rules(
        page, table_rect, cache.get("horizontal_segments") if cache is not None else None,
    )
    rects: list[object] = []
    for cell in original:
        rect = fitz.Rect(
            xs[cell.col],
            ys[cell.row],
            xs[cell.col + cell.colspan],
            ys[cell.row + cell.rowspan],
        )
        xpad = min(2.0, rect.width * 0.04)
        ypad = min(0.6, rect.height * 0.04)
        rect.x0 += xpad
        rect.x1 -= xpad
        rect.y0 += ypad
        rect.y1 -= ypad
        # OCR table bbox가 LaTeX `\toprule`보다 2–3pt 위에서 시작하면 CJK의
        # 큰 ascender가 rule에 관통된다. 셀 윗부분 *안쪽*에 들어온 rule만
        # 실제 상단으로 삼고, 가까운 다음 rule까지의 안전한 띠를 사용한다.
        spanning_rules = sorted(
            (y, width)
            for x0, x1, y, width in horizontal_rules
            if _rect_horizontal_overlap(
                fitz.Rect(x0, y - width / 2, x1, y + width / 2), rect,
            ) >= rect.width * 0.5
        )
        interior_top = next((
            (y, width)
            for y, width in spanning_rules
            if (
                rect.y0 - max(1.0, width / 2 + 0.25)
                <= y
                <= rect.y0 + min(3.5, rect.height * 0.35)
            )
        ), None)
        if interior_top is not None:
            top_y, top_width = interior_top
            # 기존처럼 rule이 셀 내부에 충분히 들어온 경우 0.25pt면 안전하다.
            # 표 최상단 rule도 기존 header 여백을 유지한다. 그 밖의 내부 rule을
            # OCR 중심 경계가 이미 지나친 경우에만 더 큰 간격을 쓴다.
            gap = (
                0.25
                if top_y <= table_rect.y0 + 4.0
                or top_y > rect.y0 + 0.25
                else _TABLE_RULE_TEXT_GAP_PT
            )
            rect.y0 = max(
                rect.y0,
                top_y + top_width / 2 + gap,
            )
            lower = next((
                (y, width) for y, width in spanning_rules
                if y > top_y + 1.0 and y <= rect.y1 + 2.0
            ), None)
            if lower is not None:
                lower_y, lower_width = lower
                rect.y1 = max(rect.y1, lower_y - lower_width / 2 - 0.1)
        rects.append(rect)
    return rects, grid_trusted


def _table_cell_source_style(
    page, cell_rect, records: list[_SourceSpan] | None = None,
) -> tuple[float, int, bool, object]:
    """원본 셀의 실제 span 크기·정렬·굵기와 텍스트 redaction 영역을 추정한다.

    `records`는 페이지에서 이미 한 번 읽어둔 span 목록이다. 넘기지 않으면 이
    함수가 직접 추출하지만, 셀마다 페이지 전체를 재추출하면 큰 표에서 비용이
    셀 수만큼 곱해진다.
    """
    if records is None:
        records = _source_span_records(quiet_fitz(), page)
    # `get_text(..., clip=...)`는 경계에 걸친 이웃 span을 잘라서 반환한다.
    # 그 잘린 조각까지 현재 셀의 redaction으로 합치면, 왼쪽 셀 번역이 오른쪽
    # 값의 첫 글자들을 지우는 일이 생긴다. 전체 span의 중심이 실제 셀 안에
    # 있는 경우만 소유하게 해 인접 셀 경계를 침범하지 않는다.
    spans = _spans_in(cell_rect, records)

    if not spans:
        size = min(12.0, max(_MIN_FONT_PT, cell_rect.height * 0.65))
        return size, 0, False, +cell_rect

    sizes = [span.size for span in spans if span.size > 0]
    source_size = median(sizes) if sizes else cell_rect.height * 0.65
    ink = +spans[0].rect
    bold_chars = total_chars = 0
    for span in spans:
        ink.include_rect(span.rect)
        count = max(1, len(span.text.strip()))
        total_chars += count
        if span.flags & 16:
            bold_chars += count

    center = (ink.x0 + ink.x1) / 2
    if abs(center - (cell_rect.x0 + cell_rect.x1) / 2) <= cell_rect.width * 0.12:
        align = 1
    elif ink.x1 >= cell_rect.x1 - cell_rect.width * 0.08:
        align = 2
    else:
        align = 0
    # 지울 영역은 span bbox가 아니라 baseline 띠의 합이다 — 행 간격이 촘촘한 표에서
    # span bbox(+0.3pt)는 다음 행 글리프 상자에 닿아, 번역하지 않는 아래 셀 값까지
    # 지울 수 있다. 여러 줄 셀도 띠의 합집합이 첫 줄~끝 줄 사이를 모두 덮는다.
    fitz = quiet_fitz()
    redact = _span_redaction_band(fitz, spans[0])
    for span in spans[1:]:
        redact.include_rect(_span_redaction_band(fitz, span))
    redact &= cell_rect
    if redact.is_empty:
        redact = ink + (-0.4, -0.3, 0.4, 0.3)
        redact &= cell_rect
    return min(12.0, max(_MIN_FONT_PT, source_size * 1.03)), align, (
        bold_chars > total_chars * 0.5
    ), redact
