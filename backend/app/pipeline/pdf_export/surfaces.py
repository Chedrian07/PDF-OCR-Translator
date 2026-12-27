"""여러 조각으로 칠한 바탕 — 단계 그러데이션의 띠와 빗금을 이어진 한 면으로 묶는다.

조각 하나하나는 글자를 담지 못해 상자(`build._Panel`)로 보이지 않지만, 이어 붙이면 글자 뒤에
깔린 바탕이다. 여기서는 도형의 모양과 색만 본다. 어느 블록의 바탕인지는 `build._block_backgrounds`가
정한다.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace

from ..pdf import quiet_fitz

# 맞닿은 조각 사이의 틈과, 나란한 변이 어긋난 정도로 봐줄 거리(pt).
_SEAM_PT = 0.3
# 이보다 얇은 바탕은 글자를 받치지 못한다.
_MIN_SIDE_PT = 4.0
# 이웃한 조각의 색이 채널마다 이보다 적게 다르면 이어진 색이다. 16단 그러데이션은 0.02 안팎이고,
# 번갈아 칠한 표의 행(0.03–0.07)은 색이 되돌아오므로 이보다 옅어도 이어지지 않는다.
_COLOR_STEP = 0.045
_SAME_COLOR = 0.004
# 색이 조금씩 바뀌는 조각이 이만큼 이어져야 그러데이션이다 — 옅은 색 카드 두셋이 붙은 것과 구별한다.
_GRADIENT_MIN_STEPS = 8

# 빗금 — 같은 간격으로 놓인 같은 모양의 선이 이만큼 이어진다.
_HATCH_MIN_LINES = 8
# 수평·수직선은 이보다 촘촘해야 빗금이다. 표의 괘선·밑줄·차트의 눈금선은 글자 한 줄보다 넓게 놓인다.
_HATCH_LEVEL_GAP_PT = 8.0
# 수평·수직에서 이만큼(도) 벗어난 선은 괘선이 아니라 사선이다.
_HATCH_SLANT_DEG = 10.0
# 사선도 글자 한 줄보다 성기면 도해나 등고선이다.
_HATCH_SLANT_GAP_PT = 16.0
# 블록의 글자를 이만큼의 선이 지나야 그 글자 밑의 빗금이다.
_HATCH_MIN_CROSSINGS = 3


@dataclass(frozen=True)
class _Piece:
    """한 색으로 칠한 사각형."""

    rect: object
    fill: tuple
    opacity: float
    seqno: int
    drawing: int                  # get_drawings() 목록의 자리
    whole: object                 # 이 사각형이 속한 도형 전체의 상자
    clip: object | None = None    # 걸린 클립 — 이 밖은 종이에 없다

    def cut(self) -> _Piece:
        """클립 안에 보이는 만큼만 남긴 조각. 보이지 않으면 `rect`가 비어 있다."""
        if self.clip is None:
            return self
        return replace(self, rect=self.rect & self.clip, whole=self.whole & self.clip)


@dataclass(frozen=True)
class FillRun:
    """차례로 그려 맞닿거나 겹친 사각형들.

    `axis`는 띠가 쌓이는 방향(0 가로, 1 세로), None이면 안으로 줄어드는 사각형들(네 변이든 마주
    보는 두 변이든)이다. `parts`는 조각마다 뒤 조각에 덮이지 않고 보이는 자리다. `shades`는 색이
    이어진 구간의 (처음, 끝) 번호. `hidden`은 클립 안에 보이는 데가 없는 도형들의 번호다.
    """

    pieces: tuple
    axis: int | None
    parts: tuple
    rect: object
    shades: tuple
    hidden: frozenset

    def _touched(self, spans) -> tuple[int, int] | None:
        """글자(`spans` — 글꼴 여백을 뺀 상자들)가 놓인 조각의 처음과 끝."""
        if self.axis is None:
            holding = [
                index for index, part in enumerate(self.parts)
                if all(part.contains(span) for span in spans)
            ]
            if not holding:
                return None
            reached = [
                index for index, part in enumerate(self.parts)
                if any(part.intersects(span) for span in spans)
            ]
            return holding[-1], reached[-1]
        start = min(span[self.axis] for span in spans)
        end = max(span[self.axis + 2] for span in spans)
        reached = [
            index for index, part in enumerate(self.parts)
            if part[self.axis] < end and part[self.axis + 2] > start
        ]
        return (min(reached), max(reached)) if reached else None

    def _fills(self, page) -> bool:
        """쪽 전체를 덮는가 — 쪽의 바탕이지 표가 아니다."""
        return (self.rect + (-1, -1, 1, 1)).contains(page)

    def _splits(self, spans, first: int, last: int) -> bool:
        """조각의 경계가 글자를 가르는가 — 조각마다 제 글자를 담았으면 거짓."""
        if self.axis is None:
            return first < last
        return not all(
            any(part.contains(span) for part in self.parts[first:last + 1]) for span in spans
        )

    def ground(self, spans, painted: int, shows, page) -> tuple[object, list[int]] | None:
        """`spans` 밑에 이어진 바탕 — (그 자리, 이룬 도형들의 번호). 바탕이 아니면 None.

        색이 이어진 구간은 통째로, 색이 끊긴 곳은 글자가 걸친 조각까지만 바탕이다. `painted`보다
        나중에 그린 조각과 글자색이 읽히지 않는(`shows`) 조각은 바탕이 아니다.
        """
        touched = self._touched(spans)
        if touched is None:
            return None
        first, last = touched
        around = [shade for shade in self.shades if shade[0] <= last and shade[1] >= first]
        shaded = any(low <= first and last <= high for low, high in around)
        if self.axis is None and not shaded:
            return None
        if not self._splits(spans, first, last) and not (shaded and self._fills(page)):
            # 조각마다 제 글자를 담고 있으면 따로따로 상자다(표의 행·막대의 구간) — 이어진 색으로
            # 칠한 표도 행을 넘나들면 옆 칸의 숫자와 어긋난다. 쪽 전체의 바탕만 예외다.
            return None

        def usable(index) -> bool:
            piece = self.pieces[index]
            return piece.seqno < painted and shows(piece)

        if not all(usable(index) for index in range(first, last + 1)):
            return None
        low = min((first, *(shade[0] for shade in around)))
        high = max((last, *(shade[1] for shade in around)))
        while first > low and usable(first - 1):
            first -= 1
        while last < high and usable(last + 1):
            last += 1
        room = +self.parts[first]
        if self.axis is not None:
            room.include_rect(self.parts[last])
        grown = room + (-1, -1, 1, 1)
        return room, [
            piece.drawing for piece in self.pieces[first:last + 1]
            if piece.whole == piece.rect or grown.contains(piece.whole)
        ]


@dataclass(frozen=True)
class Hatch:
    """같은 간격으로 나란한 선들."""

    lines: tuple                  # ((시작점, 끝점), …)
    drawings: frozenset
    seqno: int                    # 가장 나중에 그린 선의 순번
    rect: object

    def runs_under(self, spans) -> bool:
        """이 빗금의 선이 글자 상자들을 지나는가."""
        crossed = 0
        for start, end in self.lines:
            if any(_crosses(start, end, span) for span in spans):
                crossed += 1
                if crossed >= _HATCH_MIN_CROSSINGS:
                    return True
        return False


def fill_runs(drawings: list, clips: dict | None = None) -> list[FillRun]:
    """차례로 그린 채움 사각형들에서 이어진 바탕이 될 수 있는 것들.

    `clips`는 `{도형의 순번: 걸린 클립 사각형}` — 바탕은 클립 안에 보이는 만큼이다. 클립의 모양을
    모르는(None) 도형은 어디까지 보이는지 모르므로 뺀다.
    """
    runs: list[FillRun] = []
    chain: list[_Piece] = []
    kind = None

    def close() -> None:
        run = _fill_run(chain, kind) if len(chain) > 1 else None
        if run is not None:
            runs.append(run)

    for number, drawing in enumerate(drawings):
        for piece in _fill_pieces(number, drawing, clips or {}):
            step = None
            if chain:
                step = _continues(*_comparable(chain[-1], piece))
            if step is None or kind not in (None, step):
                close()
                # 앞의 큰 바탕에 이어진 첫 띠도 이 띠들의 조각이다.
                chain = [] if step is None else chain[-1:]
            kind = step
            chain.append(piece)
    close()
    return runs


def _fill_pieces(number: int, drawing: dict, clips: dict):
    """칠하기만 한 도형의 사각형들. 사각형이 아닌 조각이 섞였으면 없다."""
    fill, seqno, items = drawing.get("fill"), drawing.get("seqno"), drawing.get("items") or ()
    if fill is None or seqno is None or not items or drawing.get("rect") is None:
        return
    if "s" in str(drawing.get("type") or "") and _color_gap(fill, drawing.get("color")) > _SAME_COLOR:
        return                    # 테두리가 보이는 상자는 저마다 상자다
    fitz = quiet_fitz()
    whole = fitz.Rect(drawing["rect"])
    clip = clips.get(seqno)
    if clip is None and seqno in clips:
        return
    if all(item[0] == "re" for item in items):
        rects = [fitz.Rect(item[1]) for item in items]
    elif len(items) in (3, 4) and _is_drawn_box(items, whole):
        rects = [whole]
    else:
        return
    opacity = drawing.get("fill_opacity")
    for rect in rects:
        if not rect.is_empty:
            yield _Piece(
                rect, tuple(fill), 1.0 if opacity is None else float(opacity), seqno, number, whole,
                clip,
            )


def _is_drawn_box(items, bounds) -> bool:
    """선 서넛(닫는 변은 빠질 수 있다)으로 그린 똑바른 사각형인가."""
    corners = set()
    for item in items:
        if item[0] == "qu":
            points = (item[1].ul, item[1].ur, item[1].lr, item[1].ll)
        elif item[0] == "l":
            points = item[1:3]
            if min(abs(points[0].x - points[1].x), abs(points[0].y - points[1].y)) > 0.01:
                return False
        else:
            return False
        for point in points:
            left, right = abs(point.x - bounds.x0), abs(point.x - bounds.x1)
            top, bottom = abs(point.y - bounds.y0), abs(point.y - bounds.y1)
            if min(left, right) > 0.01 or min(top, bottom) > 0.01:
                return False
            corners.add((left < right, top < bottom))
    return len(corners) == 4


def _color_gap(first, second) -> float:
    if second is None or len(first) != len(second):
        return 1.0
    return max(abs(a - b) for a, b in zip(first, second))


def _comparable(before: _Piece, after: _Piece) -> tuple:
    """이웃한 두 조각을 견줄 사각형 — 클립이 다르면 저마다 보이는 만큼만 이어지고 덮는다."""
    if before.clip == after.clip:
        return before.rect, after.rect
    return before.cut().rect, after.cut().rect


def _continues(before, after) -> tuple[int | None, int] | None:
    """`after`가 `before`에 이어진 조각이면 (쌓이는 축, 방향), 안으로 줄어들었으면 (None, 1)."""
    sides = (
        (after.x0 - before.x0, before.x1 - after.x1), (after.y0 - before.y0, before.y1 - after.y1),
    )
    if min(*sides[0], *sides[1]) > 0.01:
        return None, 1
    for insets, others in (sides, sides[::-1]):
        # 가운데로 모이는 띠는 마주 보는 두 변이 고르게 줄어든다. 한 변의 반올림 오차만큼 줄어든
        # 것은 끝을 맞춰 겹친 사각형이다.
        if min(insets) > max(0.01, max(insets) / 4) and max(map(abs, others)) <= 0.01:
            return None, 1
    for axis in (1, 0):
        across = 1 - axis
        if (
            abs(before[across] - after[across]) > _SEAM_PT
            or abs(before[across + 2] - after[across + 2]) > _SEAM_PT
        ):
            continue
        low = after[axis] - before[axis]
        high = after[axis + 2] - before[axis + 2]
        if low > 0.01 and high > -_SEAM_PT and after[axis] <= before[axis + 2] + _SEAM_PT:
            return axis, 1
        if high < -0.01 and low < _SEAM_PT and after[axis + 2] >= before[axis] - _SEAM_PT:
            return axis, -1
    return None


def _fill_run(chain: list[_Piece], kind: tuple[int | None, int]) -> FillRun | None:
    axis, way = kind
    if axis is None and len(chain) < _GRADIENT_MIN_STEPS:
        return None               # 카드 속의 카드
    parts = [+piece.rect for piece in chain]
    if axis is not None:
        for part, piece, following in zip(parts, chain, chain[1:]):
            _rect, cover = _comparable(piece, following)
            if way > 0:
                part[axis + 2] = cover[axis]
            else:
                part[axis] = cover[axis + 2]
    # 단의 수는 잘려 나간 조각까지 센다 — 작은 카드에는 긴 그러데이션의 몇 단만 보인다.
    shades, hidden = list(_shades(chain, axis is None)), frozenset()
    if any(piece.clip is not None for piece in chain):
        parts = [
            part if piece.clip is None else part & piece.clip for piece, part in zip(chain, parts)
        ]
        shown = [index for index, part in enumerate(parts) if not part.is_empty]
        if not shown:
            return None
        hidden = frozenset(piece.drawing for piece in chain if piece.whole == piece.rect)
        chain, parts = [chain[index].cut() for index in shown], [parts[index] for index in shown]
        hidden -= {piece.drawing for piece in chain}
        shades = [
            (bisect_left(shown, low), bisect_right(shown, high) - 1) for low, high in shades
        ]
    whole = +parts[0]
    for part in parts[1:]:
        whole.include_rect(part)
    if min(whole.width, whole.height) < _MIN_SIDE_PT:
        return None               # 토막 내어 그린 괘선·밑줄
    return FillRun(
        tuple(chain), axis, tuple(parts), whole,
        tuple(shade for shade in shades if shade[0] <= shade[1]), hidden,
    )


def _shades(chain: list[_Piece], nested: bool):
    """색이 이어진 구간들 — 한 색이거나, 한쪽으로만 조금씩 바뀌는 조각이 충분히 많다."""
    start, trend = 0, None
    for index in range(1, len(chain) + 1):
        if index < len(chain):
            before, after = chain[index - 1], chain[index]
            gap = _color_gap(before.fill, after.fill)
            if gap <= _COLOR_STEP and abs(before.opacity - after.opacity) <= _COLOR_STEP:
                turn = [
                    0 if abs(b - a) <= _SAME_COLOR else math.copysign(1, b - a)
                    for a, b in zip(before.fill, after.fill)
                ]
                if trend is None or all(old * new >= 0 for old, new in zip(trend, turn)):
                    trend = [new or old for old, new in zip(trend or turn, turn)]
                    continue
        plain = not any(trend or (0,)) and index - start > 1 and not nested
        if plain or index - start >= _GRADIENT_MIN_STEPS:
            yield start, index - 1
        start, trend = index, None


def hatches(drawings: list) -> list[Hatch]:
    """선만으로 그린 도형들에서 같은 간격의 나란한 선 무리."""
    found: list[Hatch] = []
    # 선의 (색, 굵기)마다 아직 이어지는 무리 — 교차 빗금은 두 방향을 번갈아 그린다.
    growing: dict[tuple, list[dict]] = {}

    def close(group: dict) -> None:
        if len(group["lines"]) >= _HATCH_MIN_LINES:
            lines, numbers, order = zip(*group["lines"])
            points = [point for line in lines for point in line]
            found.append(Hatch(
                lines, frozenset(numbers), max(order),
                quiet_fitz().Rect(
                    min(p.x for p in points), min(p.y for p in points),
                    max(p.x for p in points), max(p.y for p in points),
                ),
            ))

    for number, drawing in enumerate(drawings):
        items, seqno = drawing.get("items") or (), drawing.get("seqno")
        if drawing.get("type") != "s" or seqno is None or any(item[0] != "l" for item in items):
            continue
        groups = growing.setdefault((drawing.get("color"), drawing.get("width")), [])
        last = None
        for _kind, start, end in items:
            if last == (end, start):
                continue              # 닫은 path는 같은 선을 되돌아온다
            last = start, end
            run, rise = end.x - start.x, end.y - start.y
            length = math.hypot(run, rise)
            if length < 0.01:
                continue
            angle = math.degrees(math.atan2(rise, run)) % 180
            offset = (start.x * rise - start.y * run) / length
            if rise < 0 or rise == 0 and run < 0:
                offset = -offset
            line = ((start, end), number, seqno)
            for group in groups:
                turned = abs(group["angle"] - angle)
                if min(turned, 180 - turned) > 1:
                    continue
                gap = (offset if turned < 90 else -offset) - group["offset"]
                regular = abs(gap) > 0.5 and _is_hatch_gap(angle, gap)
                even = group["gap"] is None or abs(gap - group["gap"]) <= 0.1 * abs(gap) + 0.1
                if not (regular and even):
                    close(group)
                    # 앞의 외딴 선이 첫 간격을 정했으면 바로 앞 선부터 다시 센다.
                    group["lines"] = group["lines"][-1:] if regular and len(group["lines"]) == 2 else []
                group["gap"] = gap if group["lines"] else None
                group["angle"], group["offset"] = angle, offset
                group["lines"].append(line)
                break
            else:
                groups.append({"angle": angle, "offset": offset, "gap": None, "lines": [line]})
                if len(groups) > 2:
                    close(groups.pop(0))
    for groups in growing.values():
        for group in groups:
            close(group)
    return found


def _is_hatch_gap(angle: float, gap: float) -> bool:
    slanted = min(angle % 90, 90 - angle % 90) > _HATCH_SLANT_DEG
    return abs(gap) <= (_HATCH_SLANT_GAP_PT if slanted else _HATCH_LEVEL_GAP_PT) + 0.1


def _crosses(start, end, rect) -> bool:
    """선분이 사각형을 지나는가(Liang–Barsky)."""
    low, high = 0.0, 1.0
    for at, move, least, most in (
        (start.x, end.x - start.x, rect.x0, rect.x1), (start.y, end.y - start.y, rect.y0, rect.y1),
    ):
        if abs(move) < 1e-9:
            if not least <= at <= most:
                return False
            continue
        near, far = sorted(((least - at) / move, (most - at) / move))
        low, high = max(low, near), min(high, far)
        if low > high:
            return False
    return True
