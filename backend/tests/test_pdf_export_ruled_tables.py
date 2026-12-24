"""글자가 텍스트인 괘선 표 — 번역은 제 셀의 괘선 안에 놓인다.

열 경계를 글자 중심들의 가운데로 잡으면 왼쪽 정렬한 넓은 열에서는 경계가 괘선보다 왼쪽에 온다.
그 경계에서 시작한 둘째 열의 번역이 첫 열에 찍혔다.
"""
from __future__ import annotations

import pymupdf as fitz
import pytest

from app.pipeline.pdf_export import build
from app.pipeline.pdf_export.fonts import _resolve_font
from test_pdf_export_backgrounds import _build

KO = {
    "Applicant": "신청인", "Occupation": "직업", "Signature": "서명", "Comment": "의견",
    "Name": "성명", "Date": "날짜", "Yes": "예", "No": "아니오", "Total": "합계",
    "Personal details": "인적 사항", "Phone number": "전화번호",
}
SIZE = 11
FORM = [["Applicant", "Occupation"], ["Signature", "Comment"]]


@pytest.fixture(autouse=True)
def _korean_font():
    if _resolve_font("")[0] is None:
        pytest.skip("한글 폰트 파일 없음")


def _cells(rows):
    return [
        (row, col, 1, 1, text) for row, texts in enumerate(rows) for col, text in enumerate(texts)
    ]


def _html(cells, translate=str):
    rows: dict[int, str] = {}
    for row, _col, rowspan, colspan, text in cells:
        rows[row] = rows.get(row, "") + (
            f'<td rowspan="{rowspan}" colspan="{colspan}">{translate(text)}</td>'
        )
    return "<table>" + "".join(f"<tr>{rows[row]}</tr>" for row in sorted(rows)) + "</table>"


def _korean(text):
    return KO.get(text, text)


def _draw(xs, ys, cells, *, rules="line", align="left", rotation=0, drawn=None):
    """`drawn`은 세로 괘선을 긋는 x — 없으면 모든 열 경계다."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=600)
    page.set_rotation(rotation)
    matrix = page.derotation_matrix
    for row, col, rowspan, colspan, text in cells:
        box = fitz.Rect(xs[col], ys[row], xs[col + colspan], ys[row + rowspan])
        for start, end in ((box.tl, box.tr), (box.bl, box.br), (box.tl, box.bl), (box.tr, box.br)):
            if drawn is not None and start.x == end.x and start.x not in drawn:
                continue
            if rules == "open" and start.x == end.x and start.x in (xs[0], xs[-1]):
                continue
            if rules == "columns" and start.y == end.y and start.y not in (ys[0], ys[-1]):
                continue
            if rules == "filled":           # Word·Chrome은 괘선을 가는 채움 사각형으로 그린다
                line = fitz.Rect(start, end) + (-0.25, -0.25, 0.25, 0.25)
                page.draw_rect(line, color=None, fill=(0, 0, 0))
            elif rules != "box":
                page.draw_line(start * matrix, end * matrix, width=0.7)
        if rules == "box":
            page.draw_rect(box, width=0.7)
        width = fitz.get_text_length(text, fontsize=SIZE)
        x = {
            "left": box.x0 + 6, "center": (box.x0 + box.x1 - width) / 2, "right": box.x1 - 6 - width,
        }[align]
        page.insert_text(
            fitz.Point(x, box.y0 + 16) * matrix, text, fontsize=SIZE, rotate=rotation,
        )
    return doc


def _export(tmp_path, doc, xs, ys, cells, *, slack=0, source=None):
    source = source or cells
    return _build(tmp_path, doc, [(
        "table", (xs[0] - slack, ys[0] - slack, xs[-1] + slack, ys[-1] + slack),
        _html(source), _html(source, _korean),
    )])


def _shown_spans(page):
    return [
        (span["text"].replace("\xa0", " ").strip(),
         (fitz.Rect(span["bbox"]) * page.rotation_matrix).normalize())
        for block in page.get_text("dict")["blocks"]
        for line in block.get("lines", ())
        for span in line["spans"] if span["text"].strip()
    ]


def _assert_each_in_its_cell(page, xs, ys, cells):
    left = _shown_spans(page)
    for row, col, rowspan, colspan, text in cells:
        if not text:
            continue
        cell = fitz.Rect(xs[col], ys[row], xs[col + colspan], ys[row + rowspan])
        [span] = [
            (label, rect) for label, rect in left
            if cell.contains((rect.tl + rect.br) / 2)
        ]
        assert span[0] == _korean(text) and cell.x0 <= span[1].x0 and span[1].x1 <= cell.x1, (
            text, tuple(cell), span,
        )
        left.remove(span)
    assert not left


TWO, THREE = (60, 240, 420), (60, 260, 310, 520)
ROWS2, ROWS3 = (100, 124, 148), (100, 124, 148, 172)


@pytest.mark.parametrize("xs, ys, cells, options", [
    (TWO, ROWS2, _cells(FORM), {}),
    (TWO, ROWS2, _cells(FORM), {"rules": "box"}),
    (TWO, ROWS2, _cells(FORM), {"rules": "filled"}),
    (TWO, ROWS2, _cells(FORM), {"rules": "open"}),
    (TWO, ROWS2, _cells(FORM), {"rules": "columns"}),
    (TWO, ROWS2, _cells(FORM), {"rotation": 90}),
    ((60, 130, 420), ROWS2, _cells([["Name", "Occupation"], ["Date", "Comment"]]), {}),
    ((60, 320, 420), ROWS2, _cells([["Personal details", "No"], ["Date", "Yes"]]), {}),
    (TWO, (100, 160, 184, 260), _cells([*FORM, ["Name", "Date"]]), {}),
    # 짧은 낱말·되풀이된 낱말 — 'No'는 다른 칸의 글자에서도 찾힌다
    (THREE, ROWS3, _cells([["Name", "Date", "Comment"], ["Yes", "No", "Yes"], ["No", "No", "Yes"]]),
     {}),
    # 빈 칸·빈 열
    (THREE, ROWS3, _cells([["Name", "", "Comment"], ["", "Yes", ""], ["Total", "", "No"]]), {}),
    (THREE, ROWS2, _cells([["Name", "", "Comment"], ["Total", "", "No"]]), {}),
    (TWO, ROWS2, _cells([["", "Occupation"], ["", "Comment"]]), {}),
    # 병합 셀
    (THREE, ROWS3, [
        (0, 0, 1, 3, "Personal details"), (1, 0, 2, 1, "Applicant"), (1, 1, 1, 1, "Name"),
        (1, 2, 1, 1, "Phone number"), (2, 1, 1, 1, "Date"), (2, 2, 1, 1, "Comment"),
    ], {}),
])
def test_translations_stay_in_their_own_ruled_cells(tmp_path, xs, ys, cells, options):
    result, exported = _export(tmp_path, _draw(xs, ys, cells, **options), xs, ys, cells)

    filled = sum(1 for cell in cells if cell[-1])
    assert (result.table_cells_replaced, result.kept, result.warnings) == (filled, 0, [])
    _assert_each_in_its_cell(exported[0], xs, ys, cells)


def test_table_box_larger_than_its_rules_does_not_push_text_out_of_the_table(tmp_path):
    cells = _cells(FORM)
    result, exported = _export(tmp_path, _draw(TWO, ROWS2, cells), TWO, ROWS2, cells, slack=5)

    assert (result.table_cells_replaced, result.kept) == (4, 0), result.report()
    _assert_each_in_its_cell(exported[0], TWO, ROWS2, cells)


def test_translation_in_a_ruled_cell_starts_where_the_source_started(tmp_path):
    cells = _cells(FORM)
    _result, exported = _export(tmp_path, _draw(TWO, ROWS2, cells), TWO, ROWS2, cells)

    spans = {text: rect for text, rect in _shown_spans(exported[0])}
    assert spans["직업"].x0 == pytest.approx(246, abs=1)
    assert spans["의견"].x0 == pytest.approx(246, abs=1)
    origins = [
        span["origin"][1] for block in exported[0].get_text("dict")["blocks"]
        for line in block["lines"] for span in line["spans"]
    ]
    assert sorted(origins) == pytest.approx([116, 116, 140, 140], abs=0.5)


def test_table_ruled_between_some_columns_keeps_those_columns_apart(tmp_path):
    """논문 표처럼 첫 열 뒤에만 세로줄이 있다 — 줄이 없는 열은 글자 사이의 빈 자리로 나눈다."""
    xs = (60, 100, 330, 520)
    cells = _cells([["No", "Occupation", "Comment"], ["Yes", "Date", "12"], ["No", "Name", "3"]])
    doc = _draw(xs, ROWS3, cells, drawn=(100,))
    result, exported = _export(tmp_path, doc, xs, ROWS3, cells)

    assert (result.table_cells_replaced, result.kept) == (7, 0), result.report()
    _assert_each_in_its_cell(exported[0], xs, ROWS3, cells)


def test_untranslated_neighbours_survive_in_a_ruled_table(tmp_path):
    cells = _cells([["Name", "12.5", "Comment"], ["Total", "12", "125"], ["Date", "3", "No"]])
    result, exported = _export(tmp_path, _draw(THREE, ROWS3, cells), THREE, ROWS3, cells)

    assert (result.table_cells_replaced, result.kept) == (5, 0), result.report()
    _assert_each_in_its_cell(exported[0], THREE, ROWS3, cells)


@pytest.mark.parametrize("align", ["center", "right"])
def test_table_already_inside_its_rules_does_not_take_the_ruled_grid(tmp_path, monkeypatch, align):
    cells = _cells(FORM)

    def unexpected(*_args, **_kwargs):
        raise AssertionError("괘선 안에 놓이는 표를 다시 계획했다")

    monkeypatch.setattr(build, "raster_table_grid", unexpected)
    monkeypatch.setattr(build, "_narrow_to_source", unexpected, raising=False)
    result, exported = _export(
        tmp_path, _draw(TWO, ROWS2, cells, align=align), TWO, ROWS2, cells,
    )

    assert (result.table_cells_replaced, result.kept) == (4, 0), result.report()
    _assert_each_in_its_cell(exported[0], TWO, ROWS2, cells)


def test_table_whose_columns_disagree_with_its_rules_is_kept(tmp_path):
    """OCR이 세 열을 두 열로 읽었다 — 어느 셀의 번역인지 괘선으로 가릴 수 없다."""
    drawn = _cells([["Name", "Date", "Comment"], ["Total", "Yes", "No"]])
    read = _cells([["Name Date", "Comment"], ["Total Yes", "No"]])
    xs = (60, 100, 330, 520)
    doc = _draw(xs, ROWS2, drawn)
    before = doc[0].get_pixmap().samples
    korean = {"Name Date": "성명과 날짜", "Total Yes": "합계는 예"}
    result, exported = _build(tmp_path, doc, [(
        "table", (60, 100, 520, 148), _html(read),
        _html(read, lambda text: korean.get(text, _korean(text))),
    )])

    assert (result.table_cells_replaced, result.kept_reasons) == (0, {"table_grid_untrusted": 1})
    assert len(result.warnings) == 1 and "원문 표 보존" in result.warnings[0]
    assert exported[0].get_pixmap().samples == before
