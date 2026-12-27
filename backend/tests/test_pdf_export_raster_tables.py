"""스캔 표 픽셀 격자(raster_tables) 단위 테스트 — 픽셀 단위로 정확히 그린 합성 표.

분석 배율(2px/pt)과 같은 해상도로 그린 전면 이미지라 행·열 빈 띠와 괘선 위치를 픽셀까지
정할 수 있다. 글자는 괘선으로 오인되지 않게 좁은 막대(6px) 여러 개로 그린다.

기울어진 스캔은 벡터로 그린 표를 이미지로 만들고 돌려서 만든다 — 괘선만·셀 하나만 그린 같은
쪽을 겹쳐 보면 무엇이 지워졌고 무엇이 남았는지 픽셀로 갈린다.
"""

from __future__ import annotations

import io
import itertools
import json
import math
import sys

import fitz
import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.pipeline.pdf_export import build_translated_pdf, raster_tables
from app.pipeline.pdf_export.raster_tables import raster_table_grid
from app.pipeline.pdf_export.tables import _table_cells

PAGE_W, PAGE_H = 595, 842
SCALE = 2                                    # 이미지 px/pt = 분석 배율
TABLE = fitz.Rect(60, 100, 300, 150)
ROW_TOPS = (208, 264)                         # 글자 막대 윗변(px)
LETTER_H = 16
COLUMN_LEFTS = (140, 440)


def _page_with_table(rule_top: int | None, paint=None):
    """`paint`는 글자를 그린 이미지에 더 그릴 것이 있을 때 부른다."""
    image = Image.new("L", (PAGE_W * SCALE, PAGE_H * SCALE), 250)
    draw = ImageDraw.Draw(image)
    for top in ROW_TOPS:
        for left in COLUMN_LEFTS:
            for letter in range(5):          # 'Alpha' 다섯 글자 — 6px 막대, 3px 간격
                x = left + letter * 9
                draw.rectangle([x, top, x + 5, top + LETTER_H - 1], fill=20)
    if rule_top is not None:
        draw.rectangle([TABLE.x0 * SCALE, rule_top, TABLE.x1 * SCALE - 1, rule_top + 1], fill=0)
    if paint is not None:
        paint(draw)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    doc = fitz.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_image(page.rect, stream=buffer.getvalue())
    return doc, page


def _cells():
    parsed = _table_cells(
        "<table><tr><td>Alpha</td><td>Alpha</td></tr><tr><td>Alpha</td><td>Alpha</td></tr></table>"
    )
    assert parsed is not None
    return parsed


@pytest.mark.parametrize("rule_top", range(238, 247))
def test_cell_rects_keep_clear_of_a_rule_wherever_the_row_gap_falls(rule_top):
    """행 사이 빈 띠 가운데(px 244)가 괘선 가장자리에 딱 붙어도 셀은 괘선과 떨어진다.

    예전에는 경계가 괘선 아랫변과 정확히 같으면 그 괘선을 '셀 밖'으로 보고 밀어내지 않아,
    셀 조판이 늘 괘선 장애물과 충돌해 표 전체가 '공간 부족'으로 보존됐다(글꼴에 따라 우연히).
    """
    doc, page = _page_with_table(rule_top)
    cells, rows, cols = _cells()

    grid = raster_table_grid(page, TABLE, cells, rows, cols)
    doc.close()

    assert grid is not None
    rules = [rect for rect in grid.rule_rects if rect.width > 100]
    assert len(rules) == 1, grid.rule_rects
    rule = rules[0]
    for rect in grid.cell_rects:
        # 조판 충돌 판정은 글자 상자를 위아래로 0.5pt 넓혀 본다 — 그보다 떨어져 있어야 한다.
        assert rect.y1 <= rule.y0 - 0.5 or rect.y0 >= rule.y1 + 0.5, (rect, rule)


def test_table_without_any_ink_is_not_trusted():
    """글자 픽셀이 하나도 없는 표 이미지는 격자를 확정할 수 없다 — 덮지 않고 보존한다."""
    doc = fitz.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    blank = Image.new("L", (64, 64), 235)
    buffer = io.BytesIO()
    blank.save(buffer, "PNG")
    page.insert_image(TABLE, stream=buffer.getvalue(), keep_proportion=False)
    cells, rows, cols = _cells()

    assert raster_table_grid(page, TABLE, cells, rows, cols) is None
    doc.close()


def test_grid_finds_columns_and_rows_from_the_pixels():
    """균등 분할이 아니라 실제 글자 자리에서 열·행이 나온다(열 폭 80pt vs 160pt)."""
    doc, page = _page_with_table(None)
    cells, rows, cols = _cells()

    grid = raster_table_grid(page, TABLE, cells, rows, cols)
    doc.close()

    assert grid is not None
    first, second = grid.cell_rects[0], grid.cell_rects[1]
    # 글자는 70pt·220pt에서 시작한다 — 균등 격자(60·180pt 경계)와 다르다.
    assert first.x0 == pytest.approx(70, abs=1.0) and second.x0 == pytest.approx(220, abs=1.0)
    assert first.x1 < 220 - 1 and second.x1 >= 299
    ink = grid.ink_rects[0]
    assert ink is not None and ink.contains(fitz.Rect(70, 104, 92, 112))
    assert ink.y1 <= 122                       # 아래 행 글자(132pt~)를 덮지 않는다


# ── 기울어진 스캔 ────────────────────────────────────────────────────────────
TILT_ROWS = (
    ("Method", "Dataset", "Accuracy"),
    ("Baseline", "ImageNet", "71.25"),
    ("Ours small", "CIFAR", "96.40"),
)
TILT_KO = (
    ("방법", "데이터셋", "정확도"),
    ("기준선", "ImageNet", "칠십일"),
    ("제안 소형", "CIFAR", "96.40"),
)
TILT_CHANGED = {(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0)}
TILT_XS = (72, 220, 380, 510)
TILT_YS = (200, 220, 240, 260)
TILT_BOX = (72, 200, 510, 260)
NEIGHBOURS = (
    (72, 194, "Table 2. Results of every method on both datasets."),
    (72, 273, "The next paragraph starts right below the table."),
)


def _draw_tilt_table(
    rule_pt: float, *, cells=None, rules=True, neighbours=False, grid=False, rows=TILT_ROWS,
    xs=TILT_XS, ys=TILT_YS, header_fill=None, rule_gray=0.0, rule_ys=None, fontsize=10, right=(),
    font="helv", rule_xs=None, tints=None, pad=6,
):
    """`cells`에 든 셀(없으면 전부)과 괘선(`rule_ys`·`rule_xs`가 없으면 모든 행·열 사이)을 벡터로 그린 쪽.

    글이 None인 자리까지 왼쪽 셀이 병합되어 있다 — 그 사이에는 세로 괘선이 없다. `right`열은 오른쪽에
    맞춘다. `tints`는 칠한 셀의 밝기, `pad`는 글자와 셀 옆변 사이다.
    """
    doc = fitz.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    for (row, col), level in (tints or {}).items():
        page.draw_rect(
            fitz.Rect(xs[col], ys[row], xs[col + 1], ys[row + 1]), color=None, fill=(level,) * 3,
        )
    if header_fill is not None:
        page.draw_rect(fitz.Rect(xs[0], ys[0], xs[-1], ys[1]), color=None, fill=header_fill)
    for row, values in enumerate(rows):
        for col, text in enumerate(values):
            if text is not None and (cells is None or (row, col) in cells):
                x = xs[col] + pad
                if col in right:
                    x = xs[col + 1] - pad - fitz.get_text_length(text, font, fontsize)
                page.insert_text(
                    (x, (ys[row] + ys[row + 1]) / 2 + 0.4 * fontsize), text, fontname=font,
                    fontsize=fontsize,
                )
    if neighbours:
        for x, y, text in NEIGHBOURS:
            page.insert_text((x, y), text, fontsize=10)
    if rules:
        ink = (rule_gray,) * 3
        for y in rule_ys or ys:
            page.draw_line((xs[0], y), (xs[-1], y), width=rule_pt, color=ink)
        for x in (rule_xs or xs) if grid else ():
            inner = [x in xs[:-1] and values[xs.index(x)] is None for values in rows]
            for _merged, run in itertools.groupby(
                (row for row, merged in enumerate(inner) if not merged),
                key=lambda row: inner[:row].count(True),
            ):
                run = list(run)
                page.draw_line((x, ys[run[0]]), (x, ys[run[-1] + 1]), width=rule_pt, color=ink)
    return doc


def _scan_of(doc, degrees: float, dpi: int, *, noisy: bool = False, in_pixels: bool = False):
    """첫 쪽을 `degrees`만큼(반시계) 돌려 찍은 JPEG 스캔 쪽. `noisy`면 그늘진 누런 종이와 잡음,
    `in_pixels`면 스캔의 픽셀 하나가 1pt인 쪽."""
    pixmap = doc[0].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    doc.close()
    image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
    image = image.rotate(degrees, resample=Image.BICUBIC, fillcolor=255)
    if noisy:
        pixels = np.asarray(image, dtype=float) * (238 / 255)
        pixels *= 1 - 0.1 * np.linspace(0, 1, pixels.shape[1])
        pixels += np.random.default_rng(7).normal(0, 8, pixels.shape)
        image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    out = fitz.open()
    size = image.size if in_pixels else (PAGE_W, PAGE_H)
    page = out.new_page(width=size[0], height=size[1])
    page.insert_image(page.rect, stream=buffer.getvalue(), keep_proportion=False)
    return out


def _tilted(x: float, y: float, degrees: float) -> fitz.Point:
    """돌리기 전 점이 돌린 쪽에서 놓이는 자리."""
    angle = math.radians(degrees)
    dx, dy = x - PAGE_W / 2, y - PAGE_H / 2
    return fitz.Point(
        dx * math.cos(angle) + dy * math.sin(angle) + PAGE_W / 2,
        dy * math.cos(angle) - dx * math.sin(angle) + PAGE_H / 2,
    )


def _tilted_box(degrees: float, box=TILT_BOX) -> fitz.Rect:
    """기운 표를 감싸는 똑바른 상자 — 레이아웃 모델이 내는 bbox."""
    corners = [_tilted(x, y, degrees) for x in (box[0], box[2]) for y in (box[1], box[3])]
    return fitz.Rect(
        min(c.x for c in corners), min(c.y for c in corners),
        max(c.x for c in corners), max(c.y for c in corners),
    )


def _html(rows) -> str:
    """None은 왼쪽 셀이 차지한 자리다."""
    html = ""
    for row in rows:
        html += "<tr>"
        for col, cell in enumerate(row):
            if cell is not None:
                span = 1 + len(list(itertools.takewhile(lambda text: text is None, row[col + 1:])))
                html += f'<td colspan="{span}">{cell}</td>' if span > 1 else f"<td>{cell}</td>"
        html += "</tr>"
    return f"<table>{html}</table>"


def _cut_box(degrees: float, box=TILT_BOX) -> fitz.Rect:
    """기울기 전 크기의 상자 — 기운 표의 모서리를 자른다."""
    around = _tilted_box(degrees, box)
    x, y = (around.x0 + around.x1) / 2, (around.y0 + around.y1) / 2
    half_w, half_h = (box[2] - box[0]) / 2, (box[3] - box[1]) / 2
    return fitz.Rect(x - half_w, y - half_h, x + half_w, y + half_h)


def _tilt_grid(doc, degrees: float, *, cut: bool = False):
    cells, rows, cols = _table_cells(_html(TILT_ROWS))
    box = _cut_box(degrees) if cut else _tilted_box(degrees)
    return raster_table_grid(doc[0], box, cells, rows, cols)


@pytest.mark.parametrize(
    ("rule_pt", "dpi"),
    [(rule_pt, dpi) for rule_pt in (0.3, 0.5, 1.5) for dpi in (150, 200, 300)] + [(2.0, 72)],
)
@pytest.mark.parametrize("degrees", [0.3, 1.3, -1.3, 2.2])
@pytest.mark.parametrize("cut", [False, True])
def test_tilted_ruled_table_is_resolved_and_mapped_back_to_the_page(cut, degrees, rule_pt, dpi):
    """기운 괘선은 픽셀 행을 길게 잇지 못해 글자로 섞였고, 괘선 있는 표가 늘 보존됐다.

    표 상자는 기운 표를 다 감싸거나, 더 낮아서 바깥 괘선의 끝을 자른다(`cut`).
    """
    doc = _scan_of(_draw_tilt_table(rule_pt), degrees, dpi)
    grid = _tilt_grid(doc, degrees, cut=cut)
    doc.close()

    assert grid is not None
    slope = -math.tan(math.radians(degrees))
    for index, text in enumerate(text for row in TILT_ROWS for text in row):
        row, col = divmod(index, 3)
        start_x, baseline_y = TILT_XS[col] + 6, TILT_YS[row] + 14
        length = fitz.get_text_length(text, fontsize=10)
        start = _tilted(start_x, baseline_y, degrees)
        middle = _tilted(start_x + length / 2, baseline_y - 3.5, degrees)
        # 번역이 앉을 자리는 원문이 시작하던 곳이고, 덮개는 원문 글자 위에 있다.
        assert grid.cell_rects[index].x0 == pytest.approx(start.x, abs=1.5), text
        assert grid.cell_rects[index].contains(middle), text
        assert any(strip.contains(middle) for strip in grid.cover_rects[index]), text
        assert grid.baseline(index, start.x) == pytest.approx(start.y, abs=1.0), text
        # 셀 사각형도 덮개도 기운 괘선에 닿지 않는다. 상자가 잘라 내 보이지 않는 괘선 끝은
        # 셀 사각형이 알 수 없다.
        cell_rect = () if cut else (grid.cell_rects[index],)
        for rect in (*cell_rect, *grid.cover_rects[index]):
            for x in (rect.x0, rect.x1):
                above, below = (
                    (corner := _tilted(TILT_XS[0], TILT_YS[row + side], degrees)).y
                    + (x - corner.x) * slope
                    for side in (0, 1)
                )
                assert rect.y0 >= above + rule_pt / 2 - 0.1, (text, rect)
                assert rect.y1 <= below - rule_pt / 2 + 0.1, (text, rect)


@pytest.mark.parametrize("level", [0.85, 0.72])
@pytest.mark.parametrize("degrees", [0.3, 1.3, -1.3])
def test_hairline_rule_under_a_shaded_header_is_found(degrees, level):
    """머리글 음영의 가장자리에 놓인 0.3pt 괘선 — 한쪽만 옅게 칠해져 있어도 선이다."""
    doc = _scan_of(_draw_tilt_table(0.3, header_fill=(level,) * 3), degrees, 150)
    grid = _tilt_grid(doc, degrees)
    doc.close()

    assert grid is not None and grid.tilt is not None
    for x in (100, 300, 480):
        rule = _tilted(x, TILT_YS[1], degrees)
        assert not any(strip.contains(rule) for strips in grid.cover_rects for strip in strips)


@pytest.mark.parametrize("degrees", [1.3, -2.0])
def test_vertical_hairline_is_followed_into_a_shaded_header(degrees):
    """음영이 끝나는 곳에서 세로 괘선이 끊긴 것으로 보여, 머리글 칸의 토막이 글자로 섞였다."""
    doc = _scan_of(_draw_tilt_table(0.3, grid=True, header_fill=(0.7,) * 3), degrees, 150)
    grid = _tilt_grid(doc, degrees)
    doc.close()

    assert grid is not None and grid.tilt is not None
    for col in (1, 2):
        rule = _tilted(TILT_XS[col], TILT_YS[0] + 10, degrees)
        assert not any(strip.contains(rule) for strips in grid.cover_rects for strip in strips)
        start = _tilted(TILT_XS[col] + 6, TILT_YS[0] + 14, degrees)
        assert grid.cell_rects[col].x0 == pytest.approx(start.x, abs=1.5)


@pytest.mark.parametrize("degrees", [3.0, -3.0])
def test_box_much_lower_than_the_tilted_table_still_finds_every_row(degrees):
    """상자가 바깥 행까지 비스듬히 자른 표 — 괘선이 보이는 데까지는 표다."""
    doc = _scan_of(_draw_tilt_table(1.0), degrees, 200)
    grid = _tilt_grid(doc, degrees, cut=True)
    doc.close()

    assert grid is not None
    for index, text in enumerate(text for row in TILT_ROWS for text in row):
        row, col = divmod(index, 3)
        length = fitz.get_text_length(text, fontsize=10)
        middle = _tilted(TILT_XS[col] + 6 + length / 2, TILT_YS[row] + 10.5, degrees)
        assert any(strip.contains(middle) for strip in grid.cover_rects[index]), text


@pytest.mark.parametrize(
    ("rule_pt", "noisy"),
    [(0.0, False), (0.0, True), (0.4, False), (1.0, False), (1.0, True), (2.0, False), (2.0, True)],
)
def test_straight_table_never_takes_the_tilted_path(monkeypatch, rule_pt, noisy):
    """바른 표는 기울기 0이다 — 결과가 기울기를 재지 않은 것과 완전히 같다."""
    doc = _scan_of(
        _draw_tilt_table(rule_pt or 1.0, rules=bool(rule_pt)), 0.0, 200, noisy=noisy,
    )
    grid = _tilt_grid(doc, 0.0)
    monkeypatch.setattr(raster_tables, "_rule_slope", lambda shade: 0.0)
    reference = _tilt_grid(doc, 0.0)
    doc.close()

    assert grid is not None and grid.tilt is None
    assert grid == reference


def test_faint_ink_beside_a_rule_does_not_tilt_a_straight_table():
    """흐린 글자 끝이 괘선 왼쪽 절반에만 닿은 바른 표 — 괘선의 농도 중심이 그쪽만 올라가
    기운 표로 재졌다."""
    left, middle, right = (int(x * SCALE) for x in (TABLE.x0, 180, TABLE.x1))

    def paint(draw):
        draw.rectangle([left, 244, right - 1, 244], fill=100)
        for x in range(left + 4, middle, 8):
            draw.line([(x, 240), (x, 243)], fill=160)

    doc, page = _page_with_table(None, paint)
    grid = raster_table_grid(page, TABLE, *_cells())
    doc.close()

    assert grid is not None and grid.tilt is None


@pytest.mark.parametrize("degrees", [0.0, 0.3, 1.3, -1.3])
@pytest.mark.parametrize("kind", ["chart", "photo"])
def test_tilted_picture_does_not_become_a_table(kind, degrees):
    """축선·눈금선이 있는 기운 그림은 바로 세워도 HTML 셀 구조와 맞지 않는다."""
    scale = 200 / 72
    image = Image.new("L", (int(PAGE_W * scale), int(PAGE_H * scale)), 250)
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = (value * scale for value in TILT_BOX)
    if kind == "chart":
        for step in range(5):
            y = top + step * (bottom - top) / 4
            draw.line([(left, y), (right, y)], fill=90, width=1)
        draw.line([
            (left + step * (right - left) / 20, (top + bottom) / 2 + 60 * math.sin(step))
            for step in range(21)
        ], fill=0, width=4)
    else:
        blocks = np.random.default_rng(3).integers(20, 240, (6, 40)).astype(np.uint8)
        photo = Image.fromarray(blocks).resize(
            (int(right - left), int(bottom - top)), Image.BICUBIC,
        )
        image.paste(photo, (int(left), int(top)))
    image = image.rotate(degrees, resample=Image.BICUBIC, fillcolor=250)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    doc = fitz.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_image(page.rect, stream=buffer.getvalue(), keep_proportion=False)

    assert _tilt_grid(doc, degrees) is None
    doc.close()


def test_slope_search_does_not_grow_with_the_square_of_the_page_size():
    """쪽 크기를 픽셀로 적은 스캔의 표 — 후보 수와 조각 수가 함께 늘어 표마다 몇 초씩 걸렸다."""
    def steps(width: int) -> int:
        shade = np.zeros((120, width), dtype=np.uint8)
        shade[[20, 60, 100]] = 200                 # 바른 괘선 셋
        count = 0

        def trace(frame, event, _arg):
            nonlocal count
            if frame.f_code.co_filename != raster_tables.__file__:
                return None
            count += event == "line"
            return trace

        previous = sys.gettrace()
        sys.settrace(trace)
        try:
            assert raster_tables._rule_slope(shade) == 0.0
        finally:
            sys.settrace(previous)
        return count

    assert steps(6400) < steps(1600) * 4


def test_cover_pieces_do_not_multiply_on_a_page_measured_in_pixels():
    """300dpi 스캔의 픽셀 하나를 1pt로 만든 쪽 — 같은 표를 4배 큰 좌표로 볼 뿐인데 덮개 조각이
    10배로 늘어 한 쪽에 십여 초가 걸렸다. 큰 조각도 글자를 다 덮고 괘선에는 닿지 않는다."""
    degrees, scale = 1.5, 300 / 72

    def enlarged(**parts):
        with _scan_of(_draw_tilt_table(0.8, **parts), degrees, 300) as doc:
            pixmap = doc[0].get_pixmap(dpi=300, colorspace=fitz.csGRAY)
        big = fitz.open()
        page = big.new_page(width=PAGE_W * scale, height=PAGE_H * scale)
        page.insert_image(page.rect, stream=pixmap.tobytes("png"))
        return big

    cells, rows, cols = _table_cells(_html(TILT_ROWS))
    with _scan_of(_draw_tilt_table(0.8), degrees, 300) as doc:
        normal = _tilt_grid(doc, degrees)
    with enlarged() as doc:
        grid = raster_table_grid(doc[0], _tilted_box(degrees) * fitz.Matrix(scale, scale), cells, rows, cols)

    def count(found) -> int:
        return sum(len(pieces) for pieces in found.cover_rects)

    assert grid is not None and grid.tilt is not None
    assert count(grid) <= 2 * count(normal), (count(grid), count(normal))
    layers = []
    for parts in ({"rules": False}, {"cells": ()}):
        with enlarged(**parts) as doc:
            pixmap = doc[0].get_pixmap(colorspace=fitz.csGRAY)
        layers.append(np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.stride,
        )[:, :pixmap.width] < 120)
    text, rules = layers
    covered = np.zeros_like(text)
    for piece in (piece for pieces in grid.cover_rects for piece in pieces):
        covered[round(piece.y0):round(piece.y1), round(piece.x0):round(piece.x1)] = True
    assert text.sum() > 5000 and (text & ~covered).sum() == 0
    assert rules.sum() > 5000 and (rules & covered).sum() == 0


WORDS = (
    "Voltage", "Current", "Gain", "Typography", "Supply", "Output", "Package", "jpqy range",
    "Item A", "Total",
)


def _dense_table(rows: int, cols: int, pitch: float) -> dict:
    """쪽을 채우는 격자 표 — `_draw_tilt_table`의 인자."""
    return {
        "rows": tuple(
            tuple(f"{WORDS[(row * 3 + col) % len(WORDS)]} {row}{col}" for col in range(cols))
            for row in range(rows)
        ),
        "xs": tuple(62 + 470 / cols * col for col in range(cols + 1)),
        "ys": tuple(70 + pitch * row for row in range(rows + 1)),
        "grid": True, "fontsize": 8,
    }


def _grid_in_pixels(table: dict, degrees: float, dpi: int, rule_pt: float = 0.5):
    """픽셀로 잰 스캔 쪽의 격자와, 덮개가 덮은 (글자 픽셀, 괘선 픽셀, 덮인 픽셀) 마스크."""
    box = _tilted_box(degrees, (table["xs"][0], table["ys"][0], table["xs"][-1], table["ys"][-1]))
    box = fitz.Rect(*(                              # OCR bbox는 0–999 정수다
        round(value / size * 999) / 999 * size for value, size in zip(box, (PAGE_W, PAGE_H) * 2)
    ))
    cells, rows, cols = _table_cells(_html(table["rows"]))
    with _scan_of(_draw_tilt_table(rule_pt, **table), degrees, dpi, in_pixels=True) as doc:
        page = doc[0]
        scale = fitz.Matrix(page.rect.width / PAGE_W, page.rect.height / PAGE_H)
        grid = raster_table_grid(page, box * scale, cells, rows, cols)
    layers = []
    for parts in ({"rules": False}, {"cells": ()}):
        with _scan_of(
            _draw_tilt_table(rule_pt, **{**table, **parts}), degrees, dpi, in_pixels=True,
        ) as doc:
            pixmap = doc[0].get_pixmap(colorspace=fitz.csGRAY)
        layers.append(np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
            pixmap.height, pixmap.stride,
        )[:, :pixmap.width] < 120)
    covered = np.zeros_like(layers[0])
    for piece in (piece for pieces in (grid.cover_rects if grid else ()) for piece in pieces):
        covered[round(piece.y0):round(piece.y1), round(piece.x0):round(piece.x1)] = True
    return grid, *layers, covered


@pytest.mark.parametrize(
    ("rows", "cols", "degrees", "dpi", "most"),
    [
        (40, 6, 1.5, 300, 10),
        (20, 4, -2.5, 200, 30),
    ],
)
def test_dense_table_on_a_page_measured_in_pixels(rows, cols, degrees, dpi, most):
    """분석이 스캔의 픽셀을 두 배로 늘려 보면 기운 괘선의 계단이 괘선 밖에 남았다. 그 토막이 줄마다
    있어 행 전체가 한 줄의 글자로 이어졌고, 글자 크기가 세 배로 재지고 덮개는 셀마다 수백 조각이었다."""
    table = _dense_table(rows, cols, 17.5)
    grid, text, rules, covered = _grid_in_pixels(table, degrees, dpi)

    assert grid is not None and grid.tilt is not None
    assert grid.font_pt == pytest.approx(8 * dpi / 72, rel=0.15)
    assert max(len(pieces) for pieces in grid.cover_rects) <= most
    assert text.sum() > 5000 and (text & ~covered).sum() == 0
    assert rules.sum() > 5000 and (rules & covered).sum() == 0
    # 이런 쪽은 줄여서 본다 — 덮개의 여유가 한 픽셀뿐이면 글자 끝이 덮개 밖으로 번져 점선처럼 보인다.
    around = _grown_by(text, dpi // 150) & ~_grown_by(rules, 8)
    assert (around & ~covered).sum() == 0


def _grown_by(mask, reach: int):
    """사방으로 `reach`픽셀 키운 마스크."""
    out = mask.copy()
    for axis, step in itertools.product((0, 1), range(-reach, reach + 1)):
        out |= np.roll(mask, step, axis=axis)
    return out


@pytest.mark.parametrize(("degrees", "columns"), [(0.0, False), (1.5, True)])
def test_input_boxes_in_every_row_do_not_enlarge_the_type(degrees, columns):
    """입력란의 네모는 글자보다 높아, 줄 띠의 윗변에서 잰 글자 크기가 두 배였다."""
    ys = tuple(200 + 24 * row for row in range(len(TILT_ROWS) + 1))
    frames = [fitz.Rect(138, y + 4, 212, y + 20) for y in ys[:-1]]
    doc = _draw_tilt_table(0.8, ys=ys, grid=columns)
    for frame in frames:
        doc[0].draw_rect(frame, width=0.7)
    cells, rows, cols = _table_cells(_html(TILT_ROWS))
    with _scan_of(doc, degrees, 200) as scan:
        grid = raster_table_grid(
            scan[0], fitz.Rect(_tilted_box(degrees, (TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]))),
            cells, rows, cols, fields=[(fitz.Rect(_tilted_box(degrees, f)), False) for f in frames],
        )

    assert grid is not None
    assert grid.font_pt == pytest.approx(10, rel=0.12)


def test_table_that_needs_too_many_cover_pieces_is_kept(tmp_path):
    """괘선에 붙은 글이 셀 폭을 채운 3도 기운 표 — 조각을 수만 개 지우느라 내보내기가 끝나지 않았다."""
    line = "The quick brown fox jumps over the lazy dog by the river bank while packing my jug quietly"
    table = _dense_table(58, 1, 12)
    table |= {"rows": tuple((line[:len(line) - row % 7],) for row in range(58)), "fontsize": 9}
    grid, *_ = _grid_in_pixels(table, 3.0, 200)

    assert grid is None
    with _scan_of(_draw_tilt_table(0.5, **table), 3.0, 200, in_pixels=True) as doc:
        before = _gray(doc[0])
        _job, result = _export_tilted(
            tmp_path, doc, 3.0, ko=(("번역",),) * 58, rows=table["rows"],
            box=(table["xs"][0], table["ys"][0], table["xs"][-1], table["ys"][-1]),
        )
    assert result.table_cells_replaced == 0
    assert any("픽셀에서 확정하지 못함" in warning for warning in result.warnings)
    with fitz.open(result.path) as exported:
        assert (_gray(exported[0]) == before).all()


def _gray(page, dpi: int = 144) -> np.ndarray:
    pixmap = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
    pixels = np.frombuffer(pixmap.samples, dtype=np.uint8)
    return pixels.reshape(pixmap.height, pixmap.stride)[:, :pixmap.width].astype(int)


def _dark(page, level: int = 120) -> np.ndarray:
    return _gray(page) < level


PARAGRAPH = "Values are averaged over five runs with different seeds."
PARAGRAPH_KO = "값은 서로 다른 시드로 다섯 번 실행한 평균이다."


def _export_tilted(
    tmp_path, source, degrees: float, rotation: int = 0, ko=TILT_KO, rows=TILT_ROWS, box=TILT_BOX,
    cut: bool = False, figure=None, paragraph=None,
):
    """`figure`는 표와 함께 스캔된 그림 블록의, `paragraph`는 번역되는 문단의 (기울기 전) 상자다."""
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    if rotation:                                    # 화면은 그대로, /Rotate만 건 쪽
        turned = fitz.open()
        page = turned.new_page(width=PAGE_H, height=PAGE_W)
        page.show_pdf_page(page.rect, source, 0, rotate=rotation)
        page.set_rotation(rotation)
        source = turned
    source.save(job_dir / "source.pdf")
    def bbox(rect):
        return [
            rect.x0 / PAGE_W * 999, rect.y0 / PAGE_H * 999,
            rect.x1 / PAGE_W * 999, rect.y1 / PAGE_H * 999,
        ]

    box = _cut_box(degrees, box) if cut else _tilted_box(degrees, box)
    for name, values in (("layout.json", rows), ("layout.ko.json", ko)):
        blocks = [{"type": "table", "bbox": bbox(box), "content": _html(values)}]
        if figure is not None:
            blocks.append({
                "type": "image", "bbox": bbox(_tilted_box(degrees, figure)), "content": "",
            })
        if paragraph is not None:
            blocks.append({
                "type": "text", "bbox": bbox(_tilted_box(degrees, paragraph)),
                "content": PARAGRAPH if name == "layout.json" else PARAGRAPH_KO,
            })
        layout = [{"page": 1, "width": PAGE_W, "height": PAGE_H, "blocks": blocks}]
        (job_dir / name).write_text(json.dumps(layout, ensure_ascii=False), encoding="utf-8")
    return job_dir, build_translated_pdf(job_dir, "ko")


@pytest.mark.parametrize(
    ("degrees", "rule_pt", "dpi", "noisy", "grid", "rotation"),
    [
        (0.3, 0.5, 200, False, False, 0),
        (1.3, 1.5, 150, False, False, 0),
        (-1.3, 1.0, 300, False, True, 0),
        (1.3, 1.0, 200, True, True, 0),
        (1.3, 1.0, 200, False, False, 90),
    ],
)
def test_tilted_scan_table_is_translated_in_place(
    tmp_path, degrees, rule_pt, dpi, noisy, grid, rotation,
):
    """원문 글자(숫자 포함)는 사라지고, 괘선·바뀌지 않은 셀·이웃 문단은 픽셀까지 남는다."""
    source = _scan_of(
        _draw_tilt_table(rule_pt, neighbours=True, grid=grid), degrees, dpi, noisy=noisy,
    )
    job_dir, result = _export_tilted(tmp_path, source, degrees, rotation)

    assert result.table_cells_replaced == len(TILT_CHANGED), result.report()
    assert result.raster_blocks_erased == 1, result.report()
    assert not [text for text in result.warnings if text.startswith("p1")], result.warnings

    def layer(**parts):
        with _scan_of(_draw_tilt_table(rule_pt, **parts), degrees, dpi) as doc:
            return _dark(doc[0])

    kept_cells = {(row, col) for row in range(3) for col in range(3)} - TILT_CHANGED
    kept = layer(cells=kept_cells, neighbours=True, grid=grid)
    erased = layer(cells=TILT_CHANGED, rules=False)
    with fitz.open(job_dir / "source.pdf") as before, fitz.open(result.path) as after:
        original, exported = _dark(before[0]), _dark(after[0])
        page = after[0]
        words = {
            word[4]: fitz.Rect(word[:4]) * page.rotation_matrix for word in page.get_text("words")
        }
        for info in page.get_images(full=True):
            page.delete_image(info[0])
        translation = _dark(page)
    assert (kept & original).sum() > 2000 and (erased & original).sum() > 500
    lost = (kept & original & ~exported).sum()
    left = (erased & exported & ~translation).sum()
    assert lost <= (kept & original).sum() * 0.005, lost
    assert left == 0, left
    # 번역은 원문이 있던 칸에서 시작해, 줄 가운데가 기운 baseline에 얹힌다.
    for row, col in ((0, 0), (1, 0), (0, 1), (0, 2), (1, 2)):
        word = words[TILT_KO[row][col]]
        start = _tilted(TILT_XS[col] + 6, TILT_YS[row] + 14, degrees)
        assert word.x0 == pytest.approx(start.x, abs=2.0), (row, col, word)
        assert word.y0 < start.y - 5 and word.y1 > start.y, (row, col, word)


@pytest.mark.parametrize(("degrees", "dpi"), [(0.4, 150), (-1.3, 150)])
def test_hairline_rules_of_a_tilted_table_survive_the_covers(tmp_path, degrees, dpi):
    """0.3pt 괘선은 토막만 괘선으로 보이고 나머지가 글자로 섞여, 덮개가 괘선을 지웠다."""
    ys = tuple(200 + 15 * index for index in range(4))
    source = _scan_of(_draw_tilt_table(0.3, ys=ys), degrees, dpi)
    _job_dir, result = _export_tilted(
        tmp_path, source, degrees, box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    )

    assert result.table_cells_replaced == len(TILT_CHANGED), result.report()
    with _scan_of(_draw_tilt_table(0.3, cells=(), ys=ys), degrees, dpi) as doc:
        rules = _dark(doc[0], 200)
    with fitz.open(result.path) as after:
        lost = (rules & ~_dark(after[0], 215)).sum()
    assert rules.sum() > 4000 and lost <= rules.sum() * 0.01, lost


DENSE_ROWS = (
    ("Item", "Dataset", "Status"),
    ("Item A", "ImageNet", "Full"),
    ("Item B", "ImageNet", "Full"),
    ("Group jpqy", "CIFAR", "Null"),
    ("Item D", "CIFAR", "Null"),
    ("Typography", "Digits", "Yes"),
)
DENSE_KO = tuple(
    tuple(f"번역{'가나다라마바'[row]}{'가나다'[col]}" for col in range(3)) for row in range(6)
)


def _export_dense(tmp_path, degrees: float, dpi: int, pitch: float, rule_pt: float, *,
                  noisy=False, cut=False, order=range(6), left_level=120, **drawn):
    """행이 촘촘한 표를 모두 번역해 내보낸다.

    `(결과, 괘선 픽셀 수, 지워진 괘선 픽셀 수, 번역 밖에 남은 원문 글자 픽셀 수)`.
    """
    rows = tuple(DENSE_ROWS[index] for index in order)
    ys = tuple(200 + pitch * index for index in range(len(rows) + 1))
    return _export_ruled(
        tmp_path, degrees, dpi, rule_pt, rows, DENSE_KO[:len(rows)], ys, noisy=noisy, cut=cut,
        left_level=left_level, **drawn,
    )


def _export_ruled(tmp_path, degrees: float, dpi: int, rule_pt: float, rows, ko, ys, *,
                  noisy=False, cut=False, left_level=120, xs=TILT_XS, **drawn):
    """글이 있는 칸을 모두 번역해 내보낸다. 결과는 `_export_dense`와 같다."""
    def scan(**parts):
        return _scan_of(
            _draw_tilt_table(rule_pt, rows=rows, xs=xs, ys=ys, **drawn, **parts), degrees, dpi,
            noisy=noisy and not parts,
        )

    job_dir, result = _export_tilted(
        tmp_path, scan(), degrees, ko=ko, rows=rows, cut=cut, box=(xs[0], ys[0], xs[-1], ys[-1]),
    )
    with scan(cells=()) as doc:
        rules = _dark(doc[0], 235)
    with scan(rules=False) as doc:
        text = _gray(doc[0])
    with fitz.open(job_dir / "source.pdf") as before, fitz.open(result.path) as after:
        original, exported = _gray(before[0]), _gray(after[0])
        for info in after[0].get_images(full=True):
            after[0].delete_image(info[0])
        translation = _dark(after[0], 200)
    # 괘선은 스캔 그대로거나(번역이 겹치면 더 짙다) 덮여서 밝아졌거나 둘 중 하나다.
    rules &= text > 250
    lost = (rules & (exported >= original + 12)).sum()
    left = ((text < left_level) & (exported < left_level) & ~translation).sum()
    return result, rules.sum(), lost, left


@pytest.mark.parametrize(
    ("degrees", "dpi", "pitch", "rule_pt", "drawn"),
    [
        (2.3, 300, 13, 0.5, {}),
        (0.9, 150, 13, 1.0, {"rule_ys": (200, 213, 265)}),
        (2.3, 300, 13, 0.5, {"grid": True}),
    ],
    ids=["rows", "booktabs", "grid"],
)
def test_letter_stems_stacked_in_dense_rows_are_not_a_rule(
    tmp_path, degrees, dpi, pitch, rule_pt, drawn,
):
    """행마다 같은 말로 시작하는 표 — 위아래로 겹친 'I'의 세로획을 세로 괘선으로 보고 남겼다."""
    result, rules, lost, left = _export_dense(
        tmp_path, degrees, dpi, pitch, rule_pt, order=(0, 1, 2, 1, 2), fontsize=9, **drawn,
    )

    assert result.table_cells_replaced == 15, result.report()
    assert left <= 10, left
    assert rules > 2000 and lost <= rules * 0.02, (rules, lost)


@pytest.mark.parametrize(
    ("degrees", "dpi", "pitch", "rule_pt", "rule_gray", "noisy"),
    [
        (0.6, 300, 14, 0.3, 0.5, True),
        (-1.5, 200, 16, 0.2, 0.3, False),
        (-2.0, 300, 15, 0.3, 0.5, True),
        (-2.8, 300, 14, 0.4, 0.5, False),
        (1.3, 200, 15, 0.4, 0.0, False),
        (-1.3, 200, 13, 0.3, 0.0, False),          # 디센더 끝이 괘선에 닿는다
    ],
)
def test_faint_hairlines_survive_under_words_with_descenders(
    tmp_path, degrees, dpi, pitch, rule_pt, rule_gray, noisy,
):
    """흐린 가는 괘선은 디센더 아래에서 괘선으로 보이지 않아 단어 폭만큼 지워졌다. 디센더의
    끝은 괘선 바로 앞까지 지워져야 한다."""
    result, rules, lost, left = _export_dense(
        tmp_path, degrees, dpi, pitch, rule_pt, rule_gray=rule_gray, noisy=noisy,
    )

    assert result.table_cells_replaced == 18, result.report()
    assert rules > 4000 and lost <= rules * 0.01, (rules, lost)
    assert left <= 10, left


@pytest.mark.parametrize(
    ("degrees", "dpi", "pitch", "rule_pt", "rule_gray"),
    [
        (-0.9, 200, 13.5, 0.6, 0.0),
        (-0.9, 200, 13.5, 0.3, 0.5),
        (1.3, 200, 13.5, 0.6, 0.0),
        (-2.0, 200, 13.5, 0.6, 0.0),
    ],
)
def test_descenders_touching_a_tilted_rule_leave_no_ticks_on_it(
    tmp_path, degrees, dpi, pitch, rule_pt, rule_gray,
):
    """덮개는 괘선의 옅은 가장자리 앞에서 멈춘다 — 거기 섞인 디센더의 끝이 괘선 위에 검은 점으로
    남았다. 획이 있는 곳만 더 덮으므로 괘선은 단어 폭만큼 가늘어지지 않는다."""
    result, rules, lost, left = _export_dense(
        tmp_path, degrees, dpi, pitch, rule_pt, rule_gray=rule_gray, left_level=180,
    )

    assert result.table_cells_replaced == 18, result.report()
    assert left <= 10, left
    assert rules > 4000 and lost <= rules * 0.02, (rules, lost)


@pytest.mark.parametrize("degrees", [0.9, -1.3])
def test_rule_that_ends_under_a_word_is_not_taken_for_its_descenders(tmp_path, degrees):
    """글자 밑에서 끝나는 부분 괘선은 같은 행의 다른 곳보다 짙어 디센더의 획처럼 보인다."""
    rows = (("Group jpqy", "Typing", "Party"), ("Quality gypsy", "Paraguay", "Tiny")) * 2
    ys = tuple(200 + 13.5 * index for index in range(5))

    def scan(**parts):
        doc = _draw_tilt_table(0.6, rows=rows, ys=ys, rule_ys=(ys[0], ys[-1]), **parts)
        for y, values in zip(ys[1:-1], rows):
            for col, text in enumerate(values):
                middle = TILT_XS[col] + 6 + fitz.get_text_length(text, fontsize=10) * 0.6
                doc[0].draw_line((middle, y), (TILT_XS[col + 1] - 20, y), width=0.6)
        return _scan_of(doc, degrees, 200, noisy=True)

    _job_dir, result = _export_tilted(
        tmp_path, scan(), degrees, ko=DENSE_KO[:4], rows=rows,
        box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    )

    assert result.table_cells_replaced == 12, result.report()
    with scan(cells=()) as doc, fitz.open(result.path) as after:
        rules, exported = _dark(doc[0]), _dark(after[0], 180)
    assert rules.sum() > 2000 and (rules & ~exported).sum() <= 5, (rules & ~exported).sum()


@pytest.mark.parametrize("degrees", [2.8, -2.8])
def test_box_that_cuts_the_corners_of_a_tilted_table_erases_whole_words(tmp_path, degrees):
    """상자가 바깥 행을 비스듬히 자르면 잘린 글자의 나머지가 번역 곁에 남고, 상자 밖으로
    이어진 괘선은 지워졌다."""
    result, rules, lost, left = _export_dense(tmp_path, degrees, 200, 18, 0.4, cut=True)

    assert result.table_cells_replaced == 18, result.report()
    assert left <= 10, left
    assert rules > 4000 and lost <= rules * 0.01, (rules, lost)


@pytest.mark.parametrize("rule_pt", [0.4, 0.5])
def test_rules_of_a_straight_table_survive_under_descenders(tmp_path, rule_pt):
    """덮개는 괘선 앞에서 멈추도록 재지만, 0.5pt씩 더 크게 그려져 괘선을 깎았다."""
    result, rules, lost, left = _export_dense(tmp_path, 0.0, 200, 16, rule_pt)

    assert result.table_cells_replaced == 18, result.report()
    assert rules > 4000 and lost <= rules * 0.01, (rules, lost)
    assert left == 0, left


@pytest.mark.parametrize(
    ("degrees", "dpi", "pitch", "rule_pt", "rule_gray", "noisy", "grid"),
    [
        (0.0, 300, 15, 0.2, 0.3, False, False),
        (0.0, 200, 15, 0.3, 0.5, True, False),
        (0.03, 200, 15, 0.4, 0.5, False, True),
        (0.02, 150, 16, 0.2, 0.0, False, True),
    ],
)
def test_faint_hairlines_of_a_straight_table_survive_the_covers(
    tmp_path, degrees, dpi, pitch, rule_pt, rule_gray, noisy, grid,
):
    """바른 스캔의 흐린 가는 괘선은 잉크 문턱을 넘지 못해, 디센더 아래에서 단어 폭만큼 지워졌다."""
    result, rules, lost, left = _export_dense(
        tmp_path, degrees, dpi, pitch, rule_pt, rule_gray=rule_gray, noisy=noisy, grid=grid,
    )

    assert result.table_cells_replaced == 18, result.report()
    assert rules > 4000 and lost <= rules * 0.02, (rules, lost)
    assert left == 0, left


@pytest.mark.parametrize(
    ("degrees", "dpi", "rule_pt", "rule_gray"), [(0.02, 200, 0.3, 0.5), (0.02, 200, 0.2, 0.0)],
)
def test_covers_do_not_thin_the_hairline_beside_them(tmp_path, degrees, dpi, rule_pt, rule_gray):
    """덮개가 괘선 바로 옆 행까지 닿으면, 두 행에 걸쳐 보이는 가는 괘선이 단어 폭만큼 옅어졌다."""
    ys = tuple(200 + 15 * index for index in range(7))

    def scan(**parts):
        drawn = _draw_tilt_table(rule_pt, rows=DENSE_ROWS, ys=ys, rule_gray=rule_gray, **parts)
        return _scan_of(drawn, degrees, dpi)

    _job_dir, result = _export_tilted(
        tmp_path, scan(), degrees, ko=DENSE_KO, rows=DENSE_ROWS,
        box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    )

    assert result.table_cells_replaced == 18, result.report()
    with scan(cells=()) as doc, fitz.open(result.path) as after:
        drawn, kept = (255.0 - _gray(page) for page in (doc[0], after[0]))
    for y in ys:
        rows = slice(round(y * 2) - 2, round(y * 2) + 3)
        cols = slice(round(TILT_XS[0] * 2) + 8, round(TILT_XS[-1] * 2) - 8)
        share = kept[rows, cols].sum(axis=0) / drawn[rows, cols].sum(axis=0)
        assert share.min() > 0.75, (y, share.min())


@pytest.mark.parametrize(("pitch", "rule_pt"), [(14.5, 0.8), (15, 0.6)])
def test_cover_of_descenders_does_not_thin_the_straight_rule_they_touch(tmp_path, pitch, rule_pt):
    """디센더가 닿은 행은 괘선의 가장자리이기도 하다 — 그 행까지 단어 폭으로 덮으면, 분석과 다른
    배율로 볼 때 괘선이 그 폭만큼 가늘었다."""
    ys = tuple(200.3 + pitch * index for index in range(7))

    def scan(**parts):
        return _scan_of(
            _draw_tilt_table(rule_pt, rows=DENSE_ROWS, ys=ys, grid=True, **parts), 0.0, 150,
        )

    _job_dir, result = _export_tilted(
        tmp_path, scan(), 0.0, ko=DENSE_KO, rows=DENSE_ROWS,
        box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    )

    assert result.table_cells_replaced == 18, result.report()
    with scan(cells=()) as doc, fitz.open(result.path) as after:
        drawn, kept = (255.0 - _gray(page, 288) for page in (doc[0], after[0]))
    cols = slice(round(TILT_XS[0] * 4) + 8, round(TILT_XS[-1] * 4) - 8)
    for y in ys:
        rows = slice(round(y * 4) - 5, round(y * 4) + 6)
        share = kept[rows, cols].sum(axis=0) / drawn[rows, cols].sum(axis=0)
        assert np.convolve(share, np.ones(40) / 40, "valid").min() > 0.85, y       # 10pt 폭의 평균


def _spans(page) -> list[tuple[dict, fitz.Point]]:
    """번역 span마다 `(span, baseline의 가운데 점)`."""
    return [
        (span, fitz.Point((span["bbox"][0] + span["bbox"][2]) / 2, span["origin"][1]))
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", ()) for span in line["spans"]
    ]


TIGHT_KO = (
    ("번역가가", "평균gjpqy", "(값), Q"),
    ("번역나가", "Å단위", "오차±값"),
    ("번역다가", "합계;y", "값 [a]"),
    ("번역라가", "평균βy", "값|계"),
    ("번역마가", "Åg단위", "번역마다"),
    ("번역바가", "(항목)", "번역바다"),
)


@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize(("degrees", "pitch", "fontsize"), [(0.0, 13, 9), (0.0, 14, 10), (0.9, 13, 9)])
def test_text_that_visibly_fits_between_close_rules_is_translated(
    tmp_path, degrees, pitch, fontsize, grid,
):
    """폰트의 행 상자(Noto는 1.44em)는 보이는 글자보다 훨씬 높다. 그 상자로 괘선과의 충돌을 재면
    촘촘한 표가 자리가 있는데도 원문으로 남았다. 디센더와 악센트는 괘선에 닿지 않아야 한다."""
    ys = tuple(200 + pitch * index for index in range(7))
    drawn = {"rows": DENSE_ROWS, "ys": ys, "rule_gray": 0.5, "grid": grid, "fontsize": fontsize}
    _job_dir, result = _export_tilted(
        tmp_path, _scan_of(_draw_tilt_table(0.4, **drawn), degrees, 200), degrees,
        ko=TIGHT_KO, rows=DENSE_ROWS, box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    )

    assert result.table_cells_replaced == 18, result.report()
    with _scan_of(_draw_tilt_table(0.4, cells=(), **drawn), degrees, 200) as doc:
        rules = _dark(doc[0], 235)
    with fitz.open(result.path) as after:
        page = after[0]
        lines = [(span["size"], fitz.Point(span["origin"])) for span, _middle in _spans(page)]
        for info in page.get_images(full=True):
            page.delete_image(info[0])
        translation = _dark(page)
    assert rules.sum() > 4000 and translation.sum() > 2000
    assert (translation & rules).sum() == 0
    # 글자는 원문보다 작아지지 않고, 줄마다 원문의 baseline 곁에 있다.
    assert len(lines) == 18 and min(size for size, _origin in lines) > fontsize * 0.85, lines
    for _size, origin in lines:
        height = _tilted(origin.x, origin.y, -degrees).y - ys[0]
        assert abs(height % pitch - (pitch / 2 + 0.4 * fontsize)) < 2.5, origin


@pytest.mark.parametrize("degrees", [1.3, -1.3])
def test_translation_sits_on_the_tilted_baseline_of_the_source(tmp_path, degrees):
    """큰 CJK 폰트는 글자마다의 상자 대신 폰트 전체의 상자를 돌려준다. 문서에 '—'가 하나만 있어도
    Noto의 그 상자는 셀보다 높아, 번역이 원문의 줄로 내려오지 못하고 셀 위쪽에 떠 있었다."""
    ys = (200, 228, 256, 284)
    ko = (*TILT_KO[:2], ("제안 — 소형", *TILT_KO[2][1:]))
    source = _scan_of(_draw_tilt_table(0.8, ys=ys), degrees, 200)
    _job_dir, result = _export_tilted(
        tmp_path, source, degrees, ko=ko, box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    )

    assert result.table_cells_replaced == len(TILT_CHANGED), result.report()
    with fitz.open(result.path) as after:
        middles = {span["text"]: middle for span, middle in _spans(after[0])}
    for row, col in TILT_CHANGED:
        middle = middles[ko[row][col]]
        assert _tilted(middle.x, middle.y, -degrees).y == pytest.approx(ys[row] + 18, abs=0.6)


def test_translation_stays_right_of_a_grey_vertical_hairline(tmp_path):
    """흐린 세로 괘선을 모르면 가운데 정렬로 본 번역이 괘선을 가로질러 놓였다."""
    ys = tuple(200 + 16 * index for index in range(7))
    source = _scan_of(
        _draw_tilt_table(0.4, rows=DENSE_ROWS, ys=ys, grid=True, rule_gray=0.5), 0.0, 150,
    )
    _job_dir, result = _export_tilted(
        tmp_path, source, 0.0, ko=DENSE_KO, rows=DENSE_ROWS,
        box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    )

    assert result.table_cells_replaced == 18, result.report()
    with fitz.open(result.path) as after:
        words = {word[4]: word for word in after[0].get_text("words")}
    for row, values in enumerate(DENSE_KO):
        for col, text in enumerate(values):
            x0, y0, x1, y1 = words[text][:4]
            assert TILT_XS[col] < x0 and x1 < TILT_XS[col + 1], (text, x0, x1)
            assert ys[row] < (y0 + y1) / 2 < ys[row + 1], (text, y0, y1)


@pytest.mark.parametrize(
    ("top", "pitch", "rule_pt", "rule_gray"),
    [(200, 13, 0.4, 0.5), (200, 15, 0.4, 0.5), (200.4, 13, 0.6, 0.0)],
)
def test_cover_of_a_cell_has_the_paper_colour_not_that_of_its_rules(
    tmp_path, top, pitch, rule_pt, rule_gray,
):
    """작은 덮개에서는 낮은 해상도로 본 괘선의 고른 회색이 가장 흔해, 흰 종이에 회색 상자가 남았다."""
    ys = tuple(top + pitch * index for index in range(7))
    drawn = _draw_tilt_table(
        rule_pt, rows=DENSE_ROWS, ys=ys, rule_gray=rule_gray, grid=True, fontsize=9,
    )
    _job_dir, result = _export_tilted(
        tmp_path, _scan_of(drawn, 0.0, 150), 0.0, ko=DENSE_KO, rows=DENSE_ROWS,
        box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    )

    assert result.table_cells_replaced == 18, result.report()
    with fitz.open(result.path) as after:
        fills = [drawing["fill"] for drawing in after[0].get_drawings() if drawing["fill"]]
    assert len(fills) >= 18 and min(min(fill) for fill in fills) >= 0.97, sorted(fills)[:3]


@pytest.mark.parametrize(("top", "fontsize"), [(200, 7), (201.05, 8)])
def test_cover_of_small_type_has_the_paper_colour_not_that_of_its_strokes(tmp_path, top, fontsize):
    """위아래 괘선을 비켜 고른 낮은 자리에는 흐려진 획의 회색이 종이보다 많기도 하다 — 번역 뒤에 회색
    상자가 남았다."""
    rows = (
        ("Supply voltage", "Study group", "Quantity"), ("Typography", "Frequency", "Early type"),
        ("Weight, g", "Package", "ImageNet"), ("Hygiene", "Physics", "Copyright"),
        ("jpqy group", "Output", "Length"),
    )
    ys = tuple(top + 16 * index for index in range(len(rows) + 1))
    drawn = _draw_tilt_table(0.75, rows=rows, ys=ys, grid=True, fontsize=fontsize, font="cour")
    _job_dir, result = _export_tilted(
        tmp_path, _scan_of(drawn, 0.0, 200), 0.0, ko=_numbered(rows), rows=rows,
        box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    )

    assert result.table_cells_replaced == 15, result.report()
    with fitz.open(result.path) as after:
        fills = [drawing["fill"] for drawing in after[0].get_drawings() if drawing["fill"]]
    assert len(fills) >= 15 and min(min(fill) for fill in fills) >= 0.97, sorted(fills)[:3]


@pytest.mark.parametrize("pad", [1.5, 3])
@pytest.mark.parametrize(("degrees", "dpi"), [(0.0, 200), (0.0, 300), (0.8, 200), (-1.5, 150), (2.2, 300)])
@pytest.mark.parametrize("font", ["helv", "hebo"])
def test_cover_of_a_tinted_cell_has_its_tint_not_the_white_of_the_next_cell(
    tmp_path, degrees, dpi, pad, font,
):
    """글자 양옆 4pt까지 본 바탕에는 여백이 좁은 칸의 옆 칸이 들어와, 칠한 칸에 흰 상자가 남았다."""
    rows = (
        ("Status 11", "Supply 12", "Output 13", "Item 14"),
        ("Typo 15", "Output 16", "Supply 17", "Gain 18"),
        ("Voltage 19", "Query 20", "Package 21", "Status 22"),
        ("Gain 23", "Typo 24", "Status 25", "Voltage 26"),
        ("Package 27", "Item 28", "Voltage 29", "Item 30"),
    )
    tints = {
        (row, col): 0.85 for row in range(len(rows)) for col in range(4) if (row + col) % 2
    }
    width = max(fitz.get_text_length(text, font, 7) for row in rows for text in row) + 2 * pad + 1
    xs, ys = tuple(72 + width * col for col in range(5)), tuple(200 + 12 * row for row in range(6))
    drawn = dict(rows=rows, xs=xs, ys=ys, fontsize=7, font=font, tints=tints, pad=pad)
    _job_dir, result = _export_tilted(
        tmp_path, _scan_of(_draw_tilt_table(0.5, **drawn), degrees, dpi), degrees,
        ko=_numbered(rows), rows=rows, box=(xs[0], ys[0], xs[-1], ys[-1]),
    )

    assert result.table_cells_replaced == 20, result.report()
    with _scan_of(_draw_tilt_table(0.5, cells=(), **drawn), degrees, dpi) as doc:
        empty = _gray(doc[0])
    with fitz.open(result.path) as after:
        # 디센더 끝만 덮는 작은 조각의 자리에는 괘선도 있다.
        covers = [
            item for item in after[0].get_drawings() if item["fill"] and item["rect"].height > 5
        ]
    tinted = 0
    for cover in covers:
        x0, y0, x1, y1 = (round(value * 2) for value in cover["rect"])
        paper = np.median(empty[y0:y1, x0:x1])
        tinted += paper < 235
        assert cover["fill"][0] * 255 == pytest.approx(paper, abs=5), cover["rect"]
    assert tinted >= 10 and len(covers) - tinted >= 10


@pytest.mark.parametrize(
    ("degrees", "top", "pitch", "fontsize", "rule_pt", "rule_gray"),
    [
        (0.04, 200.5, 13, 9, 0.4, 0.5),
        (0.4, 200, 11.5, 8, 0.6, 0.0),
    ],
)
def test_cover_of_a_cell_on_noisy_paper_has_the_colour_of_that_paper(
    tmp_path, degrees, top, pitch, fontsize, rule_pt, rule_gray,
):
    """잡음 낀 종이는 색이 흩어져, 회색 괘선 한 줄의 고른 색이나 빽빽한 글자의 회색이 종이의 어느
    색보다 흔했다."""
    ys = tuple(top + pitch * index for index in range(7))
    drawn = _draw_tilt_table(
        rule_pt, rows=DENSE_ROWS, ys=ys, rule_gray=rule_gray, grid=True, fontsize=fontsize,
    )
    job_dir, result = _export_tilted(
        tmp_path, _scan_of(drawn, degrees, 300, noisy=True), degrees, ko=DENSE_KO, rows=DENSE_ROWS,
        box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    )

    assert result.table_cells_replaced == 18, result.report()
    with fitz.open(job_dir / "source.pdf") as before, fitz.open(result.path) as after:
        original = _gray(before[0])
        # 디센더 끝만 덮는 낮은 조각은 괘선 바로 위라 그 자리에 견줄 종이가 없다.
        covers = [
            item for item in after[0].get_drawings() if item["fill"] and item["rect"].height > 3
        ]
    assert len(covers) >= 18
    for cover in covers:
        x0, y0, x1, y1 = (round(value * 2) for value in cover["rect"])
        paper = np.percentile(original[y0:y1, x0:x1], 80)
        assert cover["fill"][0] * 255 == pytest.approx(paper, abs=8), cover["rect"]


@pytest.mark.parametrize(("degrees", "dpi", "level"), [(0.0, 200, 1.0), (0.0, 300, 0.85), (0.8, 200, 1.0)])
def test_cover_of_bold_text_on_grainy_paper_is_not_white(tmp_path, degrees, dpi, level):
    """잡음 낀 종이는 밝기가 흩어지고 굵은 글자의 검정은 고르다 — 글자 자리만 본 바탕이 검정으로
    정해져, 어두운 칸처럼 흰 상자로 덮였다."""
    rows = (("NUMBER", "TOTAL", "MMM"), ("WWW", "BILL", "NUMBER"), ("AMOUNT", "MWM", "TOTAL"))
    ys = tuple(200 + 26 * index for index in range(4))
    drawn = _draw_tilt_table(
        0.8, rows=rows, ys=ys, grid=True, fontsize=16, font="hebo",
        tints={(row, col): level for row in range(3) for col in range(3)},
    )
    job_dir, result = _export_tilted(
        tmp_path, _scan_of(drawn, degrees, dpi, noisy=True), degrees, ko=_numbered(rows), rows=rows,
        box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    )

    assert result.table_cells_replaced == 9, result.report()
    with fitz.open(job_dir / "source.pdf") as before, fitz.open(result.path) as after:
        original = _gray(before[0])
        covers = [
            item for item in after[0].get_drawings() if item["fill"] and item["rect"].height > 5
        ]
    assert len(covers) >= 9
    for cover in covers:
        x0, y0, x1, y1 = (round(value * 2) for value in cover["rect"])
        paper = np.percentile(original[y0:y1, x0:x1], 80)
        assert cover["fill"][0] * 255 == pytest.approx(paper, abs=10), cover["rect"]


@pytest.mark.parametrize(
    ("degrees", "gap", "below", "translated", "rotation"),
    [
        (0.0, 0.5, True, True, 0),
        (0.0, 0.5, False, False, 0),
        (2.5, 4, True, True, 0),
        (-2.5, 4, False, True, 0),
        (3.0, 4, True, False, 90),
    ],
)
def test_translated_paragraph_beside_a_table_leaves_its_rules(
    tmp_path, degrees, gap, below, translated, rotation,
):
    """표 상자의 가장자리는 바깥 괘선이고, 기운 표에서는 괘선 끝이 상자의 귀퉁이에 놓인다 —
    문단의 덮개가 그 가장자리까지 덮어 괘선을 지웠다. 번역하지 않는 표도 마찬가지다."""
    top = TILT_YS[-1] + gap if below else TILT_YS[0] - gap - 11
    area = (TILT_XS[0], top, TILT_XS[0] + fitz.get_text_length(PARAGRAPH, fontsize=10), top + 11)
    drawn = _draw_tilt_table(1.0, grid=True)
    drawn[0].insert_text((area[0], top + 8), PARAGRAPH, fontsize=10)
    _job_dir, result = _export_tilted(
        tmp_path, _scan_of(drawn, degrees, 200), degrees, rotation,
        ko=TILT_KO if translated else TILT_ROWS, paragraph=area,
    )

    assert result.table_cells_replaced == (len(TILT_CHANGED) if translated else 0), result.report()
    assert result.raster_blocks_erased == 1 + translated, result.report()
    with _scan_of(_draw_tilt_table(1.0, grid=True, cells=()), degrees, 200) as doc:
        rules = _dark(doc[0])
    with fitz.open(result.path) as after:
        lost = (rules & ~_dark(after[0], 180)).sum()
        fills = {item["fill"] for item in after[0].get_drawings() if item["fill"]}
    assert rules.sum() > 4000 and lost == 0, lost
    levels = [level for fill in fills for level in fill]     # 토막마다 색이 달라지지 않는다
    assert max(levels) - min(levels) <= 2 / 255, fills


def _export_beside_table(tmp_path, degrees, area, rotation=0, cut=False, box=TILT_BOX, rules=True):
    """표와 `area`에 찍힌 문단을 함께 스캔해 내보낸다. `(결과, 원본 화소, 결과 화소, 번역 글자, 문단만의
    글자)`."""
    drawn = _draw_tilt_table(1.0, grid=True, rules=rules)
    alone = _draw_tilt_table(1.0, rules=False, cells=())
    for doc in (drawn, alone):
        doc[0].insert_text((area[0], area[1] + 8), PARAGRAPH, fontsize=10)
    job_dir, result = _export_tilted(
        tmp_path, _scan_of(drawn, degrees, 200), degrees, rotation, paragraph=area, cut=cut, box=box,
    )
    with _scan_of(alone, degrees, 200) as doc:
        text = _dark(doc[0], 160)
    with fitz.open(job_dir / "source.pdf") as before, fitz.open(result.path) as after:
        original, exported = _gray(before[0]), _gray(after[0])
        for info in after[0].get_images(full=True):
            after[0].delete_image(info[0])
        translation = _dark(after[0], 200)
    return result, original, exported, translation, text


@pytest.mark.parametrize(
    ("degrees", "gap", "below", "cut", "rotation"),
    [
        (1.5, 4, True, False, 0),
        (-2.5, 4, False, False, 0),
        (3.0, 3, True, False, 90),
        (2.0, 6, True, True, 0),                   # 두 상자가 모두 모서리를 자른다
        (0.7, 2, False, False, 0),
    ],
)
def test_translated_paragraph_beside_a_tilted_table_leaves_none_of_its_source(
    tmp_path, degrees, gap, below, cut, rotation,
):
    """기운 표를 감싼 똑바른 상자는 옆 문단의 줄까지 품는다. 그 상자째 비켜, 문단 끝의 원문이 번역
    밑에 남았다. 표의 괘선과 글자는 그대로여야 한다."""
    top = TILT_YS[-1] + gap if below else TILT_YS[0] - gap - 11
    width = fitz.get_text_length(PARAGRAPH, fontsize=10)
    for left in (TILT_XS[0], TILT_XS[-1] - width):               # 기울기에 따라 한쪽 끝이 표에 걸린다
        run = tmp_path / str(left)
        run.mkdir()
        result, original, exported, translation, text = _export_beside_table(
            run, degrees, (left, top, left + width, top + 11), rotation, cut,
        )

        assert result.table_cells_replaced == len(TILT_CHANGED), result.report()
        assert result.raster_blocks_erased == 2 and not result.kept, result.report()
        assert text.sum() > 1500 and (text & (exported < 160) & ~translation).sum() == 0
        with _scan_of(_draw_tilt_table(1.0, grid=True, cells={(1, 1), (2, 1), (2, 2)}), degrees, 200) as doc:
            kept = _dark(doc[0])
        assert kept.sum() > 5000 and (kept & (exported >= original + 60)).sum() == 0


@pytest.mark.parametrize("below", [True, False])
@pytest.mark.parametrize("degrees", [0.8, -2.5, 3.0])
def test_translated_paragraph_beside_a_tilted_table_without_rules_leaves_none_of_its_source(
    tmp_path, degrees, below,
):
    """괘선이 없는 표도 옆 문단과 함께 기울어 있다 — 똑바른 상자째 비켜, 문단의 한 줄이 반쯤 지워진 채
    번역 곁에 남았다."""
    top = TILT_YS[-1] + 3 if below else TILT_YS[0] - 3 - 11
    width = fitz.get_text_length(PARAGRAPH, fontsize=10)
    area = (TILT_XS[0], top, TILT_XS[0] + width, top + 11)
    result, original, exported, translation, text = _export_beside_table(
        tmp_path, degrees, area, rules=False,
    )

    assert result.replaced - result.table_cells_replaced == 1, result.report()
    assert text.sum() > 1500 and (text & (exported < 160) & ~translation).sum() == 0
    kept = {(1, 1), (2, 1), (2, 2)} if result.table_cells_replaced else None
    with _scan_of(_draw_tilt_table(1.0, rules=False, cells=kept), degrees, 200) as doc:
        cells = _dark(doc[0])
    assert cells.sum() > 700 and (cells & (exported >= original + 60)).sum() == 0


def test_paragraph_inside_the_box_of_a_tilted_table_is_kept(tmp_path):
    """표의 상자가 문단까지 품으면 그 글자가 표의 것인지 문단의 것인지 모른다 — 덮지 않으면 번역이
    원문과 겹치고, 덮으면 표의 줄을 지울 수 있다."""
    top = TILT_YS[-1] + 4
    area = (TILT_XS[0], top, TILT_XS[0] + fitz.get_text_length(PARAGRAPH, fontsize=10), top + 11)
    result, original, exported, translation, text = _export_beside_table(
        tmp_path, 1.5, area, box=(*TILT_BOX[:3], top + 14),
    )

    assert result.replaced == 0 and result.kept_reasons["ambiguous_source"] == 1, result.report()
    assert any("원문만 지울 수 없음" in warning for warning in result.warnings)
    assert (exported[text] == original[text]).all() and not (text & translation).any()


def _draw_table_and_figure(figure, *, table=True):
    """표와 회색 그림 상자를 함께 그린 쪽."""
    doc = _draw_tilt_table(0.8, cells=None if table else (), rules=table)
    doc[0].draw_rect(fitz.Rect(figure), color=(0, 0, 0), fill=(0.8, 0.8, 0.8), width=1)
    doc[0].draw_line((figure[0] + 20, figure[3] - 5), (figure[0] + 60, figure[1] + 5), width=2)
    return doc


@pytest.mark.parametrize("gap", [4, 10])
@pytest.mark.parametrize("degrees", [2.5, 3.0])
def test_tilted_table_beside_a_figure_is_erased_completely(tmp_path, degrees, gap):
    """기운 그림을 감싼 똑바른 상자는 위 표의 마지막 행에 걸친다 — 그만큼 덮개를 잘라 원문
    위에 번역이 겹쳐 찍혔다."""
    figure = (TILT_XS[0], TILT_YS[-1] + gap, TILT_XS[-1], TILT_YS[-1] + gap + 80)
    source = _scan_of(_draw_table_and_figure(figure), degrees, 200)
    job_dir, result = _export_tilted(tmp_path, source, degrees, figure=figure)

    assert result.table_cells_replaced == len(TILT_CHANGED), result.report()
    assert not [text for text in result.warnings if text.startswith("p1")], result.warnings
    with _scan_of(_draw_tilt_table(0.8, cells=TILT_CHANGED, rules=False), degrees, 200) as doc:
        text = _dark(doc[0])
    with _scan_of(_draw_table_and_figure(figure, table=False), degrees, 200) as doc:
        drawn = _dark(doc[0], 230)
    with fitz.open(job_dir / "source.pdf") as before, fitz.open(result.path) as after:
        original, exported = _gray(before[0]), _gray(after[0])
        for info in after[0].get_images(full=True):
            after[0].delete_image(info[0])
        translation = _dark(after[0])
    assert text.sum() > 1000 and (text & (exported < 120) & ~translation).sum() == 0
    assert drawn.sum() > 50000 and (abs(original - exported)[drawn] > 8).sum() == 0


def test_table_text_inside_a_neighbouring_figure_block_keeps_the_table(tmp_path):
    """그림 블록이 표의 마지막 행까지 덮으면 그 글자는 어느 쪽인지 모른다 — 덮개를 자르거나
    그림을 지우지 않고 표를 남긴다."""
    figure = (TILT_XS[0], TILT_YS[2] + 9, TILT_XS[-1], 340)
    source = _scan_of(_draw_tilt_table(0.8), 0.0, 200)
    job_dir, result = _export_tilted(tmp_path, source, 0.0, figure=figure)

    assert result.table_cells_replaced == 0, result.report()
    assert result.kept_reasons == {"table_grid_untrusted": 1}, result.report()
    assert any("이웃 블록" in text for text in result.warnings), result.warnings
    with fitz.open(job_dir / "source.pdf") as before, fitz.open(result.path) as after:
        assert (_gray(before[0]) == _gray(after[0])).all()


@pytest.mark.parametrize("rule_gray", [0.0, 0.6])
def test_rule_drawn_through_the_letters_keeps_the_table(tmp_path, rule_gray):
    """괘선이 글자를 가로지르면(줄 친 종이) 괘선을 지우지 않고는 글자를 다 덮을 수 없다."""
    ys = (200, 230, 260, 290)
    source = _scan_of(
        _draw_tilt_table(0.5, ys=ys, rule_ys=(*ys, ys[1] + 16), rule_gray=rule_gray), 0.0, 200,
    )
    job_dir, result = _export_tilted(tmp_path, source, 0.0, box=(TILT_XS[0], 200, TILT_XS[-1], 290))

    assert result.kept_reasons == {"table_grid_untrusted": 1}, result.report()
    assert any("원문 표 보존" in text for text in result.warnings), result.warnings
    with fitz.open(job_dir / "source.pdf") as before, fitz.open(result.path) as after:
        assert (_gray(before[0]) == _gray(after[0])).all()


@pytest.mark.parametrize("degrees", [2.5, -2.5])
def test_wide_tilted_cell_is_covered_without_touching_its_rules(tmp_path, degrees):
    """넓은 셀은 기울기만큼 괘선 높이가 달라진다 — 상자 하나로 덮으면 괘선이 지워진다."""
    xs = (72, 360, 440, 510)
    rows = (
        ("Pretrained on a large collection of scanned documents", "Set A", "71.25"),
        ("Trained from scratch on the same scanned documents", "Set B", "96.40"),
    )
    ko = (("스캔 문서로 사전 학습", "Set A", "71.25"), ("처음부터 학습", "Set B", "96.40"))
    ys = (200, 222, 244)
    source = _scan_of(_draw_tilt_table(1.0, rows=rows, xs=xs, ys=ys), degrees, 200)
    job_dir, result = _export_tilted(
        tmp_path, source, degrees, ko=ko, rows=rows, box=(xs[0], ys[0], xs[-1], ys[-1]),
    )

    assert result.table_cells_replaced == 2, result.report()

    def layer(**parts):
        drawn = _draw_tilt_table(1.0, rows=rows, xs=xs, ys=ys, **parts)
        with _scan_of(drawn, degrees, 200) as doc:
            return _dark(doc[0])

    rules, text = layer(cells=()), layer(cells={(0, 0), (1, 0)}, rules=False)
    with fitz.open(result.path) as after:
        exported = _dark(after[0])
        for info in after[0].get_images(full=True):
            after[0].delete_image(info[0])
        translation = _dark(after[0])
    assert rules.sum() > 2000 and (rules & ~exported).sum() == 0
    assert text.sum() > 2000 and (text & exported & ~translation).sum() == 0


def test_tilted_table_keeps_the_original_when_a_translation_cannot_fit(tmp_path):
    """기운 칸에 똑바로 들어갈 수 없는 긴 번역 — 괘선을 뚫지 않고 표 전체를 남긴다."""
    ko = (TILT_KO[0], ("기준선이 되는 방법에 관한 매우 길고 자세한 설명", *TILT_KO[1][1:]), TILT_KO[2])
    source = _scan_of(_draw_tilt_table(1.0), 2.5, 200)
    job_dir, result = _export_tilted(tmp_path, source, 2.5, ko=ko)

    assert result.table_cells_replaced == 0, result.report()
    assert any("원문 보존" in warning for warning in result.warnings), result.warnings
    with fitz.open(job_dir / "source.pdf") as before, fitz.open(result.path) as after:
        assert (_dark(before[0]) == _dark(after[0])).all()


@pytest.mark.parametrize("degrees", [1.3, -1.3])
def test_tilted_cell_is_not_printed_over_a_form_field(tmp_path, degrees):
    """바뀐 셀의 글자 위에 빈 양식 필드가 얹힌 기운 스캔 — 그 셀만 원문을 남긴다."""
    source = _scan_of(_draw_tilt_table(1.0), degrees, 200)
    start = _tilted(TILT_XS[0] + 6, TILT_YS[1] + 14, degrees)
    field = fitz.Rect(start.x - 4, start.y - 9, start.x + 16, start.y + 3)
    widget = fitz.Widget()
    widget.field_name, widget.field_type, widget.rect = "check", fitz.PDF_WIDGET_TYPE_TEXT, field
    source[0].add_widget(widget)
    _job_dir, result = _export_tilted(tmp_path, source, degrees)

    assert result.kept_reasons == {"form_field": 1}, result.report()
    assert result.table_cells_replaced == len(TILT_CHANGED) - 1, result.report()
    with fitz.open(result.path) as after:
        printed = [fitz.Rect(word[:4]) for word in after[0].get_text("words")]
    assert not any(rect.intersects(field) for rect in printed), printed


def test_tiles_of_a_finely_tiled_scan_are_not_taken_for_emoji(tmp_path):
    """글자보다 작은 조각으로 나뉜 스캔 — 셀 상자에 든 조각을 이모지로 보고 지워, 기운 셀
    곁의 괘선이 조각째 사라졌다."""
    degrees, tile = 1.3, 4
    source = _scan_of(_draw_tilt_table(1.0), degrees, 144)
    pixmap = source[0].get_pixmap(dpi=144)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    page = source[0]
    first = _tilted_box(degrees, (*TILT_BOX[:2], TILT_XS[1], TILT_BOX[3]))
    for y in range(int(first.y0), int(first.y1) + 1, tile):
        for x in range(int(first.x0), int(first.x1) + 1, tile):
            buffer = io.BytesIO()
            image.crop((x * 2, y * 2, (x + tile) * 2, (y + tile) * 2)).save(buffer, "PNG")
            page.insert_image(fitz.Rect(x, y, x + tile, y + tile), stream=buffer.getvalue())
    before = len(page.get_image_info())
    _job_dir, result = _export_tilted(tmp_path, source, degrees)

    assert result.table_cells_replaced == len(TILT_CHANGED), result.report()
    with fitz.open(result.path) as after:
        assert len(after[0].get_image_info()) == before > 400


# ── 바른 스캔의 격자 표 ──────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("dpi", "pitch", "rule_pt"),
    [
        (150, 18, 1.0), (150, 26, 0.6), (150, 23, 0.8),
        (200, 20, 0.8), (200, 26, 0.8), (200, 30, 1.0),
        (300, 20, 1.0), (300, 24, 0.8), (300, 28, 0.6),
        (300, 21, 0.8),                            # 격자는 풀렸지만 칸의 정렬을 잘못 읽었다
    ],
)
def test_straight_full_grid_is_translated_in_place(tmp_path, dpi, pitch, rule_pt):
    """괘선 옆 1px은 밝기가 잉크 문턱에 걸쳐, 두 괘선이 만나는 곳만 점점이 글자로 남았다. 그 점들이
    행·열의 빈 띠를 쪼개 표가 원문으로 남거나, 셀 상자를 괘선까지 늘려 번역이 옆으로 밀렸다."""
    result, rules, lost, left = _export_dense(tmp_path, 0.0, dpi, pitch, rule_pt, grid=True)

    assert result.table_cells_replaced == 18, result.report()
    assert rules > 4000 and lost <= rules * 0.005, (rules, lost)
    assert left == 0, left
    with fitz.open(result.path) as after:
        words = {word[4]: word[0] for word in after[0].get_text("words")}
    for row in DENSE_KO:
        for col, text in enumerate(row):
            assert words[text] == pytest.approx(TILT_XS[col] + 6, abs=2.0), text


def test_letter_tail_that_touches_a_straight_rule_is_covered_up_to_it():
    """괘선 옆 1px의 점은 괘선의 번진 가장자리지만, 글자에서 내려온 획의 끝이면 글자다 — 그 획만큼만
    괘선까지 덮는다."""
    rule_top = 240

    def paint(draw):
        draw.rectangle([120, rule_top - 1, 599, rule_top - 1], fill=215)           # 번진 행
        draw.rectangle([140, ROW_TOPS[0], 142, rule_top - 1], fill=20)             # 디센더
        draw.rectangle([400, rule_top - 1, 402, rule_top - 1], fill=20)            # 그 행의 짙은 점

    doc, page = _page_with_table(rule_top, paint)
    cells, rows, cols = _cells()
    grid = raster_table_grid(page, TABLE, cells, rows, cols)
    doc.close()

    assert grid is not None
    word, tail = grid.cover_rects[0]
    assert word.y1 == pytest.approx(rule_top / 2 - 0.5, abs=0.01), word
    assert tail.y1 == pytest.approx(rule_top / 2, abs=0.01) and tail.width < 4, tail
    assert tail.contains(fitz.Rect(70, 119.5, 71.5, 120)), tail
    plain = grid.ink_rects[1]
    assert plain.x0 > 210 and plain.y1 <= 114, plain


def test_rule_fringe_on_a_page_measured_in_pixels_is_two_pixels_wide():
    """픽셀 하나가 1pt인 쪽은 분석 렌더가 스캔 픽셀을 두 배로 키우므로, 번진 점도 2px이다."""
    image = Image.new("L", (1240, 1754), 250)
    draw = ImageDraw.Draw(image)
    for top in (112, 162):
        for left in (80, 400):
            for letter in range(5):
                x = left + letter * 9
                draw.rectangle([x, top, x + 5, top + 15], fill=20)
    draw.rectangle([380, 100, 381, 200], fill=0)
    draw.rectangle([382, 118, 382, 122], fill=100)                                 # 번진 점
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    doc = fitz.open()
    page = doc.new_page(width=1240, height=1754)
    page.insert_image(page.rect, stream=buffer.getvalue())
    cells, rows, cols = _cells()
    grid = raster_table_grid(page, fitz.Rect(60, 100, 660, 200), cells, rows, cols)
    doc.close()

    assert grid is not None
    assert grid.ink_rects[1].x0 == pytest.approx(grid.ink_rects[3].x0, abs=0.01)
    assert grid.aligns == (0, 0, 0, 0)


def test_margins_around_large_type_grow_with_it():
    """픽셀 하나가 1pt인 스캔 쪽은 글자도 번짐도 몇 배 크다 — 1pt만 넓힌 덮개 둘레에 원문의 가장자리가
    비쳤고, 'T'와 '1'의 옆 여백 차이를 오른쪽 정렬로 읽어 번역이 칸 안에서 밀렸다."""
    rows = (("Type", "Index", "Total"), ("Method", "120", "Baseline"), ("Bolt", "Jay", "12 May"))
    ys = tuple(200 + 26 * index for index in range(4))

    def page_in_pixels(**parts):
        scan = _scan_of(_draw_tilt_table(0.8, rows=rows, ys=ys, grid=True, **parts), 0.0, 300)
        info = scan[0].get_image_info()[0]
        out = fitz.open()
        page = out.new_page(width=info["width"], height=info["height"])
        page.insert_image(page.rect, stream=scan.extract_image(scan[0].get_images()[0][0])["image"])
        scan.close()
        return out

    with page_in_pixels() as doc, page_in_pixels(rules=False) as text:
        page = doc[0]
        scale = page.rect.width / PAGE_W
        box = fitz.Rect(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]) * fitz.Matrix(scale, scale)
        cells, count, cols = _table_cells(_html(rows))
        grid = raster_table_grid(page, box, cells, count, cols)
        glyphs = _gray(text[0]) < 235

    assert grid is not None and set(grid.aligns) == {0}, grid and grid.aligns
    for rect in grid.ink_rects:
        x0, y0, x1, y1 = (round(value * 2) for value in rect)
        glyphs[y0:y1, x0:x1] = False
    assert not glyphs.any(), glyphs.sum()


# ── 병합 셀과 빈 열 ──────────────────────────────────────────────────────────
SECTION_ROWS = (
    ("Group one", None, None),
    ("Voltage", "Supply", "Output"),
    ("Gain", "Total", "Weight"),
    ("Typography (jpq)", None, None),
    ("Status", "Length", "Price"),
    ("Item", "Type", "Joy"),
    ("Query", None, None),
    ("Package", "Bias", "Egypt"),
)


def _numbered(rows):
    """빈 칸과 병합된 자리는 그대로 두고 칸마다 다른 번역을 넣는다."""
    return tuple(
        tuple(
            text and f"번역{'가나다라마바사아'[row]}{'가나다라'[col]}"
            for col, text in enumerate(values)
        )
        for row, values in enumerate(rows)
    )


@pytest.mark.parametrize(
    ("degrees", "dpi", "pitch", "rule_pt", "rule_gray"),
    [
        (0.0, 150, 24, 1.5, 0.0),
        (0.0, 200, 26, 0.8, 0.0),
        (0.0, 300, 18, 1.0, 0.0),
        (0.0, 200, 22, 0.3, 0.0),                  # 잉크 문턱을 넘지 못하는 괘선
        (0.0, 300, 24, 0.5, 0.55),
        (-1.0, 200, 22, 0.8, 0.0),
        (1.5, 300, 20, 0.4, 0.3),
        (0.7, 200, 18, 2.0, 0.0),
        (2.2, 150, 18, 2.5, 0.0),
    ],
)
def test_column_rules_between_full_width_rows_survive_the_covers(
    tmp_path, degrees, dpi, pitch, rule_pt, rule_gray,
):
    """소제목 행이 세로 괘선을 두 행짜리 토막으로 나눈 표 — 표 높이의 절반이 안 되는 토막을 글자로 보고
    지웠고, 번역은 괘선이 있던 자리에 찍혔다."""
    ko = _numbered(SECTION_ROWS)
    ys = tuple(200 + pitch * index for index in range(len(SECTION_ROWS) + 1))
    result, rules, lost, left = _export_ruled(
        tmp_path, degrees, dpi, rule_pt, SECTION_ROWS, ko, ys, grid=True, rule_gray=rule_gray,
    )

    assert result.table_cells_replaced == 18, result.report()
    assert rules > 5000 and lost <= rules * 0.005, (rules, lost)
    assert left == 0, left
    with fitz.open(result.path) as after:
        words = {word[4]: word[0] for word in after[0].get_text("words")}
    for row, values in enumerate(ko):
        for col, text in enumerate(values):
            if text:
                start = _tilted(TILT_XS[col] + 6, (ys[row] + ys[row + 1]) / 2, degrees)
                assert words[text] == pytest.approx(start.x, abs=2.5), text


BLANK_COLUMN_ROWS = {
    "last": (("Full name", ""), ("Birth date 1", ""), ("Address 13", ""), ("Phone (home)", ""), ("City", "")),
    "middle": (
        ("Group 11", "", "Item 17"), ("Address", "", "Gain 13"), ("Birth date", "", "Total"),
        ("Status 4", "", "Item 11"),
    ),
    "first": (("", "Item 17", "Weight"), ("", "Bolt 13", "Gain 1"), ("", "Yes 11", "Output 5")),
}


@pytest.mark.parametrize(
    ("place", "degrees", "dpi", "borders"),
    [
        ("last", 0.0, 150, "both"), ("last", 0.05, 200, "none"), ("last", 0.0, 300, "right"),
        ("last", -2.0, 300, "left"), ("middle", 0.0, 150, "both"), ("middle", 1.0, 200, "none"),
        ("middle", 0.0, 200, "double"), ("first", 0.0, 300, "both"), ("first", 0.05, 200, "right"),
        ("first", -2.0, 300, "left"),
    ],
)
def test_empty_column_does_not_put_a_boundary_inside_the_words(tmp_path, place, degrees, dpi, borders):
    """통째로 빈 열은 글자의 빈 띠로 보이지 않아, 단어의 가장 넓은 틈이 열 경계가 되었다. 그 오른쪽의
    글자는 빈 칸의 것이 되어 번역 옆에 '7'이나 '13'이 남았다. 바깥 괘선은 없기도 하고, 열 사이의 선은
    두 줄이기도 하다."""
    rows = BLANK_COLUMN_ROWS[place]
    xs = TILT_XS if len(rows[0]) == 3 else (72, 290, 510)
    ys = tuple(200 + 24 * index for index in range(len(rows) + 1))
    rule_xs = {
        "both": xs, "none": xs[1:-1], "left": xs[:-1], "right": xs[1:],
        "double": (*xs, *(x + 3.2 for x in xs[1:-1])),
    }[borders]
    result, rules, lost, left = _export_ruled(
        tmp_path, degrees, dpi, 0.8, rows, _numbered(rows), ys, xs=xs, grid=True, rule_xs=rule_xs,
    )

    assert result.table_cells_replaced == sum(bool(text) for row in rows for text in row), result.report()
    assert rules > 4000 and lost <= rules * 0.005, (rules, lost)
    assert left == 0, left


def _keeps_the_original(job_dir, result):
    """표를 원문 그대로 남기고 이유를 알렸는가."""
    assert result.table_cells_replaced == 0, result.report()
    assert result.kept_reasons == {"table_grid_untrusted": 1}, result.report()
    assert any("원문 표 보존" in warning for warning in result.warnings), result.warnings
    with fitz.open(job_dir / "source.pdf") as before, fitz.open(result.path) as after:
        assert (_gray(before[0]) == _gray(after[0])).all()


@pytest.mark.parametrize("degrees", [0.0, 1.0])
def test_empty_column_without_rules_keeps_the_table(tmp_path, degrees):
    """세로 괘선이 없으면 빈 열이 어디인지 모른다 — 'Item'과 번호 사이를 갈라 반만 지우지 않는다."""
    rows = (("Item 17", ""), ("Item 13", ""), ("Item 11", ""), ("Item 19", ""))
    ys = tuple(200 + 24 * index for index in range(len(rows) + 1))
    source = _scan_of(_draw_tilt_table(0.8, rows=rows, xs=(72, 290, 510), ys=ys), degrees, 200)
    _keeps_the_original(*_export_tilted(
        tmp_path, source, degrees, ko=_numbered(rows), rows=rows, box=(72, ys[0], 510, ys[-1]),
    ))


@pytest.mark.parametrize("degrees", [0.0, 1.0])
def test_columns_that_ocr_read_as_one_keep_the_table(tmp_path, degrees):
    """괘선이 나눈 두 열을 한 칸으로 읽은 표 — 덮개가 괘선에서 잘려 괘선 너머의 글자가 남았다."""
    drawn = (("Item", "A 1", "Voltage"), ("Type", "B 2", "Supply"), ("Bolt", "C 3", "Output"))
    rows = tuple((f"{first} {second}", third) for first, second, third in drawn)
    ys = tuple(200 + 24 * index for index in range(len(rows) + 1))
    source = _scan_of(
        _draw_tilt_table(0.8, rows=drawn, xs=(72, 110, 350, 510), ys=ys, grid=True), degrees, 200,
    )
    _keeps_the_original(*_export_tilted(
        tmp_path, source, degrees, ko=_numbered(rows), rows=rows, box=(72, ys[0], 510, ys[-1]),
    ))


@pytest.mark.parametrize("degrees", [0.0, 1.0])
def test_rule_beside_a_word_is_the_column_boundary_not_the_wider_gap_in_a_cell(tmp_path, degrees):
    """칸 안에서 벌려 적은 글의 틈이 열 사이보다 넓어도, 괘선이 지나가는 곳이 경계다."""
    rows = (("No.          7", "Gain"), ("No.          8", "Total"), ("No.          9", "Bias"))
    end = 78 + fitz.get_text_length(rows[0][0], fontsize=10)
    ys = tuple(200 + 24 * index for index in range(len(rows) + 1))
    result, rules, lost, left = _export_ruled(
        tmp_path, degrees, 200, 0.8, rows, _numbered(rows), ys, xs=(72, end + 3, 510), grid=True,
    )

    assert result.table_cells_replaced == 6, result.report()
    assert left == 0 and lost <= rules * 0.005, (rules, lost, left)


def _grid_of(rows, xs, ys, degrees, rule_pt=0.8, dpi=200, paint=None, **drawn):
    """그린 표의 격자. `paint`는 쪽에 더 그릴 것이 있을 때 부른다."""
    doc = _draw_tilt_table(rule_pt, rows=rows, xs=xs, ys=ys, **drawn)
    if paint is not None:
        paint(doc[0])
    cells, count, cols = _table_cells(_html(rows))
    with _scan_of(doc, degrees, dpi) as scan:
        return raster_table_grid(
            scan[0], _tilted_box(degrees, (xs[0], ys[0], xs[-1], ys[-1])), cells, count, cols,
        )


@pytest.mark.parametrize("degrees", [0.0, 1.0])
def test_boxes_printed_in_an_empty_column_are_not_column_rules(degrees):
    """빈 열마다 인쇄된 입력란의 옆변은 행을 다 지나지 않는다 — 열 괘선으로 세면 열 수가 맞지 않는다."""
    rows = (("Name", "", ""), ("City", "", ""), ("Status", "", ""))
    xs, ys = (72, 150, 330, 510), (200, 230, 260, 290)

    def paint(page):
        for y in ys[:-1]:
            page.draw_rect(fitz.Rect(160, y + 8, 320, y + 22), width=0.8)

    grid = _grid_of(rows, xs, ys, degrees, grid=True, paint=paint)

    assert grid is not None
    for index in (0, 3, 6):
        assert grid.cell_rects[index].x1 <= _tilted(xs[1], ys[index // 3], degrees).x + 1


@pytest.mark.parametrize(
    ("degrees", "dpi", "fontsize", "pitch"),
    [(0.0, 150, 8, 11.8), (1.2, 150, 8, 11.5), (1.2, 300, 7, 9.2)],
)
def test_tall_letters_between_close_rules_are_not_a_column_rule(degrees, dpi, fontsize, pitch):
    """촘촘한 행에서 위아래 괘선에 1px까지 다가간 'j'·'l'의 획을 괘선 사이를 잇는 흐린 선으로 보면 글자가
    지워지지 않는다."""
    rows = (("Bolt (j)", "Jelly"), ("Fjord", "All jig"), ("Object", "Lj [f]"), ("Majority", "fill j"))
    ys = tuple(200 + pitch * index for index in range(len(rows) + 1))
    grid = _grid_of(
        rows, (72, 290, 510), ys, degrees, rule_pt=1.5, dpi=dpi, grid=True, font="hebo", fontsize=fontsize,
    )

    assert grid is not None
    for index, text in enumerate(text for row in rows for text in row):
        row, col = divmod(index, 2)
        start = 78 + 218 * col
        width = fitz.get_text_length(text, "hebo", fontsize)
        middle = _tilted(start + width / 2, (ys[row] + ys[row + 1]) / 2 + 0.8, degrees)
        pieces = grid.cover_rects[index] or (grid.ink_rects[index],)
        assert grid.cell_rects[index].x0 == pytest.approx(_tilted(start, ys[row], degrees).x, abs=1.6), text
        assert any(piece.contains(middle) for piece in pieces), text
        box = grid.ink_rects[index]
        assert box.width >= width - 1, (text, box)


@pytest.mark.parametrize("degrees", [0.0, 1.0])
def test_edge_of_a_shaded_cell_is_not_a_column_rule(degrees):
    """가로 괘선 사이를 칠한 칸의 옆 가장자리는 위아래로 이어져 있어도 선이 아니다."""
    rows = (("Item", "Voltage", "Gain"), ("Type", "Supply", "Total"), ("Bolt", "Output", "Bias"))
    ys = (200, 224, 248, 272)

    def paint(page):
        page.draw_rect(fitz.Rect(200, 224.4, 300, 247.6), color=None, fill=(0.7,) * 3, overlay=False)

    grid = _grid_of(rows, TILT_XS, ys, degrees, paint=paint)
    plain = _grid_of(rows, TILT_XS, ys, degrees)

    assert grid is not None
    assert not [rect for rect in grid.rule_rects if rect.width < 20]
    for rect, expected in zip(grid.cell_rects, plain.cell_rects):
        assert (rect.x0, rect.x1) == pytest.approx((expected.x0, expected.x1), abs=0.8)


def test_narrow_black_cell_between_rules_is_not_a_rule(tmp_path):
    """흰 글자를 쓴 좁은 검은 칸은 위아래 괘선에 닿지만 괘선이 아니다 — 괘선으로 떼면 그 칸에 글자가 없어
    표가 원문으로 남는다."""
    rows = (("1", "Voltage", "Gain"), ("2", "Supply", "Total"), ("3", "Output", "Bias"))
    xs, ys = (72, 92, 300, 510), (200, 224, 248, 272)

    def paint(page):
        page.draw_rect(fitz.Rect(72, 224, 92, 248), color=None, fill=(0, 0, 0))

    grid = _grid_of(rows, xs, ys, 0.0, grid=True, paint=paint)

    assert grid is not None and grid.ink_rects[3] is not None


@pytest.mark.parametrize("degrees", [0.0, 1.0])
def test_box_in_an_empty_column_beside_an_open_border_keeps_the_table(tmp_path, degrees):
    """왼쪽 괘선이 없는 표의 양쪽 열이 비었고 한쪽에 상자만 인쇄되었으면, 글자가 어느 열의 것인지 두 가지로
    읽힌다 — 상자를 글자로 알고 지우지 않는다."""
    rows = (("", "Item 17", ""), ("", "Status", ""), ("", "Bolt 13", ""))
    ys = (200, 230, 260, 290)
    drawn = _draw_tilt_table(0.8, rows=rows, ys=ys, grid=True, rule_xs=TILT_XS[1:])
    for y in ys[:-1]:
        drawn[0].draw_rect(fitz.Rect(400, y + 9, 412, y + 21), width=0.8)
    _keeps_the_original(*_export_tilted(
        tmp_path, _scan_of(drawn, degrees, 200), degrees, ko=_numbered(rows), rows=rows,
        box=(TILT_XS[0], ys[0], TILT_XS[-1], ys[-1]),
    ))


@pytest.mark.parametrize("degrees", [0.0, 1.0])
def test_text_that_runs_over_a_rule_into_an_empty_column_keeps_the_table(tmp_path, degrees):
    """이웃한 빈 칸까지 넘어간 글은 괘선에서 잘라 덮으면 넘어간 만큼 남는다."""
    rows = (("Name", ""), ("Signature of the applicant", ""), ("City", ""))
    xs, ys = (72, 150, 510), (200, 224, 248, 272)
    source = _scan_of(_draw_tilt_table(0.8, rows=rows, xs=xs, ys=ys, grid=True), degrees, 200)
    job_dir, result = _export_tilted(
        tmp_path, source, degrees, ko=_numbered(rows), rows=rows, box=(72, ys[0], 514, ys[-1]),
    )

    _keeps_the_original(job_dir, result)


@pytest.mark.parametrize("degrees", [0.0, 1.0])
def test_text_that_ends_just_behind_a_rule_keeps_the_table(tmp_path, degrees):
    """좁은 열의 글이 괘선을 조금 넘으면 괘선에서 자른 덮개 밖에 마지막 글자가 남는다."""
    rows = (("Item", "12.5"), ("Supply voltage", "7.25"), ("Gain", "96.4"))
    ko = (("항목", "12.5"), ("공급 전압", "7.25"), ("이득", "96.4"))
    width = fitz.get_text_length("Supply voltag", fontsize=10)
    xs, ys = (72, 78 + width, 300), (200, 224, 248, 272)
    source = _scan_of(_draw_tilt_table(0.5, rows=rows, xs=xs, ys=ys, grid=True, right=(1,)), degrees, 200)
    _keeps_the_original(*_export_tilted(
        tmp_path, source, degrees, ko=ko, rows=rows, box=(xs[0], ys[0], xs[-1], ys[-1]),
    ))


@pytest.mark.parametrize(
    ("degrees", "dpi", "pitch", "underlined"),
    [
        (0.0, 200, 15, True), (0.1, 200, 14, True), (0.8, 150, 15, True), (-1.5, 300, 16, True),
        (0.0, 200, 15, False), (-1.5, 300, 15, False),       # 머리글 밑에 가로 괘선이 없다
    ],
)
def test_merged_header_over_column_rules_is_erased_to_its_ends(
    tmp_path, degrees, dpi, pitch, underlined,
):
    """병합 머리글 바로 밑에서 시작하는 세로 괘선이 덮개를 옆에서 잘라, 머리글의 가운데만 지워졌다."""
    rows = (
        ("Item", "Measured output voltage and typical gain (jpq)", None, None),
        ("Voltage", "Supply", "Output", "Gain"), ("Weight", "Total", "Length", "Price"),
        ("Status", "Type", "Joy", "Bias"),
    )
    ys = tuple(200 + pitch * index for index in range(len(rows) + 1))
    result, rules, lost, left = _export_ruled(
        tmp_path, degrees, dpi, 0.8, rows, _numbered(rows), ys, xs=(72, 170, 255, 340, 510),
        grid=True, fontsize=9, rule_ys=ys if underlined else (ys[0], *ys[2:]),
    )

    assert result.table_cells_replaced == 14, result.report()
    assert rules > 4000 and lost <= rules * 0.01, (rules, lost)
    assert left == 0, left


@pytest.mark.parametrize("degrees", [0.0, 1.0])
def test_merged_cell_with_a_rule_through_its_text_keeps_the_table(tmp_path, degrees):
    """OCR은 병합했다는데 세로 괘선이 그 글자를 가로지르면, 괘선 너머의 글자는 덮이지 않는다."""
    drawn = (
        ("Item", "Measured output voltage", ""), ("Status", "Supply", "Output"), ("Weight", "Total", "Length"),
    )
    rows = (("Item", "Measured output voltage", None), *drawn[1:])
    xs, ys = (72, 220, 300, 510), (200, 224, 248, 272)
    source = _scan_of(_draw_tilt_table(0.8, rows=drawn, xs=xs, ys=ys, grid=True), degrees, 200)
    job_dir, result = _export_tilted(
        tmp_path, source, degrees, ko=_numbered(rows), rows=rows, box=(xs[0], ys[0], xs[-1], ys[-1]),
    )

    _keeps_the_original(job_dir, result)


def test_cover_of_a_merged_header_stops_above_the_rules_below_it():
    """머리글의 디센더 바로 밑에서 시작하는 세로 괘선 — 덮개의 여유가 괘선의 끝을 지우지 않는다."""
    rows = (("Item", "Typical voltage (jpq)", None), ("Status", "Supply", "Output"), ("Weight", "Total", "Gain"))
    ys = tuple(200 + 12.4 * index for index in range(4))
    grid = _grid_of(
        rows, (72, 220, 270, 510), ys, 0.0, grid=True, fontsize=9, rule_ys=(ys[0], *ys[2:]),
    )

    assert grid is not None and not grid.cut_cells
    assert grid.ink_rects[1].width > fitz.get_text_length(rows[0][1], fontsize=9)
    assert grid.ink_rects[1].y1 <= ys[1], grid.ink_rects[1]


def test_merged_text_does_not_follow_the_alignment_of_its_first_column():
    """두 열의 글자 범위를 꽉 채운 병합 머리글은 첫 열이 오른쪽 정렬이어도 제자리에서 시작한다."""
    rows = (("Voltage and typical gain", None), ("12", "Supply"), ("340", "Total"))
    grid = _grid_of(
        rows, (72, 150, 260), (200, 224, 248, 272), 0.0, right=(0,), rule_xs=(72, 260), grid=True,
        cells={(1, 0), (1, 1), (2, 0), (2, 1)},
        paint=lambda page: page.insert_text((124, 216), rows[0][0], fontsize=6),
    )

    assert grid is not None
    assert grid.aligns[:2] == (0, 2), grid.aligns


@pytest.mark.parametrize(
    ("words", "aligned"),
    [(("Gain", "Length", "Bias", "Joy"), (0, 1)), (("Gain", "Item", "Gain", "Item"), (0, 1)),
     (("Gain", "Item", "Gain", "Item"), ())],
    ids=["longest", "same-width", "same-width-left"],
)
def test_longest_text_of_a_right_aligned_column_uses_the_room_before_it(tmp_path, words, aligned):
    """열에서 가장 긴 글은 왼쪽 정렬로 보여, 번역이 제 폭과 괘선 사이의 좁은 틈에만 들어가야 했다."""
    first = ("Item", "Type", "Status", "Bolt")
    rows = tuple(zip(first, words))
    ko = tuple(zip(("항목", "종류", "상태", "볼트"), ("이득", "길이의 단위와 값", "편향", "기쁨")))
    ys = tuple(200 + 26 * index for index in range(5))
    result, rules, lost, left = _export_ruled(
        tmp_path, 0.0, 150, 0.4, rows, ko, ys, xs=(72, 290, 510), grid=True, right=aligned, fontsize=9,
    )

    assert result.table_cells_replaced == 8, result.report()
    assert left == 0 and lost <= rules * 0.005, (rules, lost, left)
    with fitz.open(result.path) as after:
        words = [word for word in after[0].get_text("words") if word[0] > 290]
    edge = max(word[2] for word in words) if aligned else min(word[0] for word in words)
    assert edge == pytest.approx(504 if aligned else 296, abs=1.5), words
