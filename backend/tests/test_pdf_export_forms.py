"""양식 필드(AcroForm)가 있는 페이지 — 필드의 글자는 번역하지 않고 필드 위에는 아무것도 놓지 않는다.

필드의 모양은 페이지 내용이 아니라 annotation이라 텍스트 리댁션으로 지워지지 않는다. 예전에는
필드 값을 번역한 블록이 '교체'로 집계되면서 그대로 보이는 영어 값 밑에 한국어가 겹쳐 찍혔다.
"""
from __future__ import annotations

import io
import random

import pymupdf as fitz
import pytest
from PIL import Image

from app.pipeline.pdf_export.build import _resolve_export_fonts
from app.pipeline.pdf_export.constants import _SINGLE_LINE_SCALES
from app.pipeline.pdf_export.fonts import _resolve_font
from app.pipeline.pdf_export.spans import _page_fields, _source_span_records
from test_pdf_export_backgrounds import EN, KO, _build, _ink, _korean_spans

LABEL = "Reason for the request"
LABEL_KO = "요청 사유"
VALUE = "Please describe the reason for your request here"
VALUE_KO = "요청하는 이유를 여기에 설명해 주세요"
FIELD = fitz.Rect(60, 105, 400, 127)


@pytest.fixture(autouse=True)
def _korean_font():
    if _resolve_font("")[0] is None:
        pytest.skip("한글 폰트 파일 없음")


def _field(page, name, rect, kind=fitz.PDF_WIDGET_TYPE_TEXT, **options):
    widget = fitz.Widget()
    widget.field_type, widget.field_name, widget.rect = kind, name, fitz.Rect(rect)
    if kind == fitz.PDF_WIDGET_TYPE_TEXT:
        widget.text_fontsize = 11
    for key, value in options.items():
        setattr(widget, key, value)
    page.add_widget(widget)


def _reopened(doc):
    return fitz.open("pdf", doc.tobytes())


def _pixels(page, rect):
    return page.get_pixmap(dpi=100, clip=rect).samples


def _warnings(result) -> list[str]:
    return [warning for warning in result.warnings if "양식 필드" in warning]


@pytest.mark.parametrize("fill", [None, (0.85, 0.9, 1)])
def test_field_value_is_kept_and_its_label_is_translated(tmp_path, fill):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 98), LABEL, fontsize=11)
    page.insert_textbox((60, 150, 535, 190), EN, fontsize=11)
    _field(page, "reason", FIELD, field_value=VALUE, fill_color=fill)
    doc = _reopened(doc)
    before = _pixels(doc[0], FIELD)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 87, 180, 102), LABEL, LABEL_KO),
        ("text", (60, 107, 330, 125), VALUE, VALUE_KO),
        ("text", (60, 151, 535, 181), EN, KO),
    ])

    out = exported[0]
    text = out.get_text().replace("\xa0", " ")
    assert (result.replaced, result.kept) == (2, 1), result.report()
    assert result.kept_reasons == {"form_field": 1}
    assert len(_warnings(result)) == 1 and _warnings(result)[0].startswith("p1: ")
    assert LABEL_KO in text and LABEL not in text
    assert VALUE in text and "설명해" not in text
    assert _pixels(out, FIELD) == before          # 값도 바탕도 그대로, 위에 찍힌 것 없음


def test_field_still_works_in_the_exported_file(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 98), LABEL, fontsize=11)
    _field(page, "reason", FIELD, field_value=VALUE)
    _result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (60, 87, 180, 102), LABEL, LABEL_KO),
        ("text", (60, 107, 330, 125), VALUE, VALUE_KO),
    ])

    out = exported[0]
    [widget] = out.widgets()
    assert (widget.field_name, widget.field_type_string, widget.field_value) == (
        "reason", "Text", VALUE,
    )
    widget.field_value = "A new answer"
    widget.update()
    edited = _reopened(exported)[0]
    assert "A new answer" in edited.get_text() and VALUE not in edited.get_text()


def test_label_and_value_read_as_one_block_are_kept(tmp_path):
    """값이 라벨과 한 줄로 이어져 한 블록이 되면 값을 지울 수 없으므로 블록째 남긴다."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 120), "Name:", fontsize=11)
    _field(page, "name", (92, 108, 300, 124), field_value="John Smith")
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (60, 109, 150, 123), "Name: John Smith", "이름: 존 스미스"),
    ])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1})
    assert len(_warnings(result)) == 1
    text = exported[0].get_text()
    assert "Name:" in text and "John Smith" in text and not _korean_spans(exported[0])


@pytest.mark.parametrize("kind, checked", [
    (fitz.PDF_WIDGET_TYPE_CHECKBOX, True),
    (fitz.PDF_WIDGET_TYPE_CHECKBOX, False),
    (fitz.PDF_WIDGET_TYPE_RADIOBUTTON, False),
])
def test_checkbox_label_is_translated_beside_the_box(tmp_path, kind, checked):
    """체크 표시는 값이 아니다 — 블록이 체크 상자까지 감싸도 라벨은 번역하고 상자는 비켜 놓는다."""
    box = fitz.Rect(60, 140, 72, 152)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((78, 150), "I agree to the terms of service", fontsize=11)
    _field(page, "agree", box, kind, field_value=checked, border_width=1, border_color=(0, 0, 0))
    doc = _reopened(doc)
    before = _pixels(doc[0], box)
    result, exported = _build(tmp_path, doc, [
        ("text", (59, 139, 232, 153), "I agree to the terms of service", "서비스 약관에 동의합니다"),
    ])

    assert (result.replaced, result.kept, result.warnings) == (1, 0, [])
    out = exported[0]
    assert "I agree" not in out.get_text()
    spans = _korean_spans(out)
    assert spans and all(span["bbox"][0] >= box.x1 for span in spans)
    assert all(abs(span["origin"][1] - 150) < 3 for span in spans), spans
    assert spans[0]["bbox"][0] == pytest.approx(78, abs=1)      # 원문이 시작하던 자리
    assert _pixels(out, box) == before


def test_check_mark_read_as_text_is_not_printed_beside_the_live_box(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((78, 150), "I agree", fontsize=11)
    _field(page, "agree", (60, 140, 72, 152), fitz.PDF_WIDGET_TYPE_CHECKBOX, field_value=True)
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (59, 139, 120, 153), "☑ I agree", "☑ 동의합니다"),
    ])

    assert (result.replaced, result.warnings) == (1, [])
    assert "☑" not in exported[0].get_text()


BOX = {"border_width": 1, "border_color": (0, 0, 0)}


def _options(rows, **style):
    """체크 상자 뒤에 낱말이 오는 페이지 — rows: 줄마다 (기준선 y, [(상자 x|None, 글자 x, 글)])."""
    doc = fitz.open()
    page = doc.new_page()
    for y, items in rows:
        for box, x, text in items:
            page.insert_text((x, y), text, fontsize=11)
            if box is not None:
                _field(page, f"box{y}-{box}", (box, y - 10, box + 12, y + 2),
                       fitz.PDF_WIDGET_TYPE_CHECKBOX, **(style or BOX))
    return _reopened(doc)


MARRIED = (150, [(None, 60, "Married:"), (120, 135, "Yes"), (180, 195, "No")])
YES, NO = [(60, 78, "Yes")], [(60, 78, "No")]


@pytest.mark.parametrize("rows, bbox, source, translated", [
    ([MARRIED], (59, 139, 212, 153), "Married: Yes No", "기혼: 예 아니오"),
    ([(150, YES), (180, NO)], (59, 139, 150, 183), "Yes No", "예 아니오"),
    # 번역이 표시 하나를 잃어 어느 상자의 라벨인지 알 수 없다
    ([(150, YES), (180, NO)], (59, 139, 150, 183), "☐ Yes ☐ No", "☐ 예 아니오"),
])
def test_block_with_several_check_boxes_is_kept_when_labels_cannot_be_told_apart(
    tmp_path, rows, bbox, source, translated,
):
    doc = _options(rows)
    before = _pixels(doc[0], None)
    result, exported = _build(tmp_path, doc, [("text", bbox, source, translated)])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert len(result.warnings) == len(_warnings(result)) == 1
    assert _pixels(exported[0], None) == before


@pytest.mark.parametrize("rows, bbox, source, translated, expected", [
    ([MARRIED], (59, 139, 212, 153), "Married: ☐ Yes ☐ No", "기혼: ☐ 예 ☐ 아니오",
     {"기혼:": (60, 150), "예": (135, 150), "아니오": (195, 150)}),
    ([(150, YES), (180, NO)], (59, 139, 150, 183), "☐ Yes\n☐ No", "☐ 예\n☐ 아니오",
     {"예": (78, 150), "아니오": (78, 180)}),
    ([(150, YES), (180, NO)], (59, 139, 150, 183), "Yes\nNo", "예\n아니오",
     {"예": (78, 150), "아니오": (78, 180)}),
])
def test_labels_of_several_check_boxes_stay_at_their_boxes(
    tmp_path, rows, bbox, source, translated, expected,
):
    doc = _options(rows)
    boxes = [
        (box, y - 10, box + 12, y + 2) for y, items in rows
        for box, _x, _text in items if box is not None
    ]
    before = [_pixels(doc[0], box) for box in boxes]
    result, exported = _build(tmp_path, doc, [("text", bbox, source, translated)])

    # 줄 단위 조판은 놓은 라벨마다 센다
    assert (result.replaced, result.kept, result.warnings) == (len(expected), 0, [])
    text = exported[0].get_text()
    assert "Yes" not in text and "☐" not in text
    spans = {span["text"].strip(): span["origin"] for span in _korean_spans(exported[0])}
    assert spans.keys() == expected.keys()
    for label, origin in expected.items():
        assert spans[label] == pytest.approx(origin, abs=1), label
    assert [_pixels(exported[0], box) for box in boxes] == before


def test_label_too_long_for_the_space_before_its_box_is_not_printed_over_the_box(tmp_path):
    """라벨은 상자 앞(60pt)에 들어가야 한다 — 다음 라벨 앞(75pt)까지가 아니다."""
    # 가장 작게 줄여도 60pt를 넘지만 75pt에는 드는 라벨 — 글자 폭은 폰트마다 다르다.
    resolved = _resolve_export_fonts("")
    fonts = [fitz.Font(fontfile=path) for path in (resolved.serif_ff, resolved.sans_ff)]

    def widths(label):
        return [font.text_length(label, 11 * min(_SINGLE_LINE_SCALES)) for font in fonts]

    label = next(
        text for ones in range(12)
        if min(widths(text := f"{'1' * ones}현재 혼인 여부는:")) > 61
    )
    assert max(widths(label)) < 73, (label, widths(label))
    doc = _options([MARRIED], border_width=0)
    before = _pixels(doc[0], None)
    result, exported = _build(tmp_path, doc, [(
        "text", (59, 139, 212, 153), "Married: ☐ Yes ☐ No", f"{label} ☐ 예 ☐ 아니오",
    )])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert _pixels(exported[0], None) == before


@pytest.mark.parametrize("rotation", [90, 180])
def test_several_check_boxes_on_a_rotated_page_are_kept(tmp_path, rotation):
    doc = fitz.open()
    page = doc.new_page(width=600, height=600)
    page.set_rotation(rotation)
    matrix = page.derotation_matrix
    for y, text in ((150, "Yes"), (180, "No")):
        page.insert_text(fitz.Point(78, y) * matrix, text, fontsize=11, rotate=rotation)
        box = fitz.Rect(60, y - 10, 72, y + 2) * matrix
        box.normalize()
        _field(page, text, box, fitz.PDF_WIDGET_TYPE_CHECKBOX, **BOX)
    doc = _reopened(doc)
    before = _pixels(doc[0], None)
    result, exported = _build(tmp_path, doc, [
        ("text", (59, 139, 150, 183), "☐ Yes\n☐ No", "☐ 예\n☐ 아니오"),
    ])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert _pixels(exported[0], None) == before


def test_last_label_of_a_row_stays_inside_its_panel(tmp_path):
    panel = fitz.Rect(50, 130, 216, 160)
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(panel, color=(0, 0, 0), fill=(0.9, 0.95, 1))
    for x, text in ((60, "Married:"), (135, "Yes"), (195, "No")):
        page.insert_text((x, 150), text, fontsize=11)
    for x in (120, 180):
        _field(page, f"box{x}", (x, 140, x + 12, 152), fitz.PDF_WIDGET_TYPE_CHECKBOX, **BOX)
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (59, 139, 212, 153), "Married: ☐ Yes ☐ No", "기혼: ☐ 예 ☐ 아니오"),
    ])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert not _korean_spans(exported[0])


def test_box_centred_beside_a_label_of_three_lines_does_not_split_it(tmp_path):
    lines = ("I have read the terms of", "service and I agree that my", "data may be processed.")
    box = fitz.Rect(60, 154, 72, 166)
    doc = fitz.open()
    page = doc.new_page()
    for y, text in zip((150, 164, 178), lines):
        page.insert_text((78, y), text, fontsize=11)
    _field(page, "agree", box, fitz.PDF_WIDGET_TYPE_CHECKBOX, **BOX)
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (59, 139, 232, 182), " ".join(lines),
         "서비스 약관을 읽었으며 내 데이터가 처리되는 데 동의합니다."),
    ])

    assert (result.replaced, result.kept, result.warnings) == (1, 0, []), result.report()
    assert all(span["bbox"][0] >= box.x1 for span in _korean_spans(exported[0]))


def test_field_inside_a_sentence_keeps_the_sentence(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 150), "I,", fontsize=11)
    page.insert_text((232, 150), "agree to the terms.", fontsize=11)
    _field(page, "name", (75, 138, 228, 154), **BOX)
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (59, 139, 335, 154), "I, agree to the terms.", "본인은 약관에 동의합니다."),
    ])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert "agree" in exported[0].get_text() and not _korean_spans(exported[0])


def test_field_after_the_last_line_of_its_label_does_not_block_the_label(tmp_path):
    field = fitz.Rect(150, 153, 320, 168)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 150), "Full name of the applicant exactly as shown on the", fontsize=11)
    page.insert_text((60, 164), "travel document:", fontsize=11)
    _field(page, "name", field, **BOX)
    result, exported = _build(tmp_path, _reopened(doc), [(
        "text", (59, 139, 322, 169),
        "Full name of the applicant exactly as shown on the travel document:",
        "여행 서류에 적힌 신청인의 성명:",
    )])

    assert (result.replaced, result.kept, result.warnings) == (1, 0, []), result.report()
    assert all(not _ink(span).intersects(field) for span in _korean_spans(exported[0]))


def test_scanned_row_with_several_check_boxes_is_kept(tmp_path):
    boxes = [(120, 140, 132, 152), (180, 140, 192, 152)]
    drawn = fitz.open()
    page = drawn.new_page()
    for x, text in ((60, "Married:"), (135, "Yes"), (195, "No")):
        page.insert_text((x, 150), text, fontsize=11)
    for box in boxes:
        page.draw_rect(box)
    pixmap = page.get_pixmap(dpi=150)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=pixmap)
    for box in boxes:
        _field(page, f"box{box[0]}", box, fitz.PDF_WIDGET_TYPE_CHECKBOX)
    doc = _reopened(doc)
    before = _pixels(doc[0], None)
    result, exported = _build(tmp_path, doc, [
        ("text", (59, 139, 212, 153), "Married: Yes No", "기혼: 예 아니오"),
    ])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert _pixels(exported[0], None) == before


def _with_printed_box(kind=fitz.PDF_WIDGET_TYPE_CHECKBOX):
    """상자가 필드의 테두리가 아니라 페이지에 찍힌 기호 글꼴의 글자인 양식(Word에서 만든 양식)."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 150), "o", fontname="zadb", fontsize=11)
    page.insert_text((78, 150), "I agree to the terms", fontsize=11)
    _field(page, "agree", (59, 140, 71, 152), kind, field_value=False)
    return _reopened(doc)


@pytest.mark.parametrize("mark", ["☐ ", ""])
@pytest.mark.parametrize("kind", [
    fitz.PDF_WIDGET_TYPE_CHECKBOX, fitz.PDF_WIDGET_TYPE_RADIOBUTTON,
])
def test_box_printed_as_a_glyph_stays_and_its_label_is_translated(tmp_path, kind, mark):
    doc, box = _with_printed_box(kind), (58, 139, 72, 153)
    before = _pixels(doc[0], box)
    result, exported = _build(tmp_path, doc, [
        ("text", (59, 139, 200, 153), f"{mark}I agree to the terms", f"{mark}약관에 동의합니다"),
    ])

    assert (result.replaced, result.kept, result.warnings) == (1, 0, []), result.report()
    out = exported[0]
    assert "I agree" not in out.get_text() and "☐" not in out.get_text()
    assert _korean_spans(out)[0]["bbox"][0] == pytest.approx(78, abs=1)
    assert _pixels(out, box) == before


def test_number_under_a_radio_button_is_not_taken_for_a_printed_box(tmp_path):
    """척도의 숫자 위에 얹은 단추 — 숫자는 라벨의 일부라 그 앞에 번역문을 붙이면 두 번 찍힌다."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((62, 150), "1", fontsize=11)
    page.insert_text((90, 150), "Strongly agree", fontsize=11)
    _field(
        page, "scale", (59, 140, 71, 152), fitz.PDF_WIDGET_TYPE_RADIOBUTTON, field_value=False,
    )
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (59, 139, 170, 153), "1 Strongly agree", "1 매우 동의함"),
    ])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert "1" in exported[0].get_text() and not _korean_spans(exported[0])


def test_check_mark_after_the_label_is_not_printed_beside_the_live_box(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 150), "I agree to the terms", fontsize=11)
    _field(page, "agree", (170, 140, 182, 152), fitz.PDF_WIDGET_TYPE_CHECKBOX, **BOX)
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (59, 139, 183, 153), "I agree to the terms ☐", "약관에 동의합니다 ☐"),
    ])

    assert (result.replaced, result.kept, result.warnings) == (1, 0, []), result.report()
    assert "☐" not in exported[0].get_text() and _korean_spans(exported[0])


def test_bullet_beside_a_text_field_is_not_taken_for_a_check_mark(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((78, 150), "* Delivery address", fontsize=11)
    _field(page, "count", (50, 138, 74, 154))
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (60, 139, 180, 153), "■ Delivery address", "■ 배송 주소"),
    ])

    assert (result.replaced, result.kept) == (1, 0), result.report()
    assert "■" in exported[0].get_text()


@pytest.mark.parametrize("rotation", [0, 90])
@pytest.mark.parametrize("label, translated", [("도시", True), ("현재 거주하고 있는 도시의 이름", False)])
def test_label_on_the_line_under_its_field(tmp_path, label, translated, rotation):
    """'City: ____' 밑줄 위의 필드 — 라벨이 필드 앞에 들어가면 제자리에서 바꾸고 아니면 남긴다."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=600)
    page.set_rotation(rotation)
    matrix = page.derotation_matrix
    page.insert_text(
        fitz.Point(60, 166) * matrix, "City: ______________________", fontsize=11, rotate=rotation,
    )
    field = fitz.Rect(88, 152, 235, 169) * matrix
    field.normalize()
    _field(page, "city", field)
    # 바로 위 문단과 한 흐름으로 묶이면 필드를 피하느라 함께 밀려났다
    page.insert_text(fitz.Point(60, 148) * matrix, "Address", fontsize=11, rotate=rotation)
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (60, 137, 105, 151), "Address", "주소"),
        ("text", (60, 155, 212, 169), "City: ______________________",
         f"{label}: ______________________"),
    ])

    out = exported[0]
    if not translated:
        assert (result.replaced, result.kept_reasons) == (1, {"form_field": 1})
        assert "City:" in out.get_text()
        return
    assert (result.replaced, result.kept, result.warnings) == (2, 0, [])
    [span] = [span for span in _korean_spans(out) if label in span["text"]]
    x, y = fitz.Point(span["origin"]) * out.rotation_matrix
    assert (x, y) == pytest.approx((60, 166), abs=3)


def test_boxes_and_lines_printed_on_a_scan_survive_under_their_fields(tmp_path):
    """스캔 양식 — 체크 상자와 밑줄은 스캔에 인쇄돼 있고 필드에는 테두리가 없다."""
    drawn = fitz.open()
    page = drawn.new_page()
    page.draw_rect((60, 140, 72, 152))
    page.insert_text((78, 150), "I agree to the terms of service", fontsize=11)
    page.insert_text((60, 200), "City: ______________________", fontsize=11)
    pixmap = page.get_pixmap(dpi=150)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=pixmap)
    _field(page, "agree", (60, 140, 72, 152), fitz.PDF_WIDGET_TYPE_CHECKBOX)
    _field(page, "city", (88, 186, 235, 204))
    doc = _reopened(doc)
    printed = [(59, 139, 72.5, 152.5), (88, 186, 235, 204)]
    before = [_pixels(doc[0], rect) for rect in printed]
    result, exported = _build(tmp_path, doc, [
        ("text", (59, 139, 232, 153), "I agree to the terms of service", "서비스 약관에 동의합니다"),
        ("text", (60, 189, 212, 203), "City: ______________________", "도시: ______________________"),
    ])

    assert (result.replaced, result.raster_blocks_erased) == (2, 2), result.report()
    assert [_pixels(exported[0], rect) for rect in printed] == before
    assert "도시:" in exported[0].get_text() and "_" not in exported[0].get_text()


def test_scanned_answer_under_a_field_is_kept(tmp_path):
    """스캔에 이미 적힌 답 위에 필드를 얹은 양식 — 필드 밑의 픽셀은 덮지 않으므로 번역하지 않는다."""
    drawn = fitz.open()
    drawn.new_page().insert_text((66, 120), "Software engineer", fontsize=11)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=drawn[0].get_pixmap(dpi=150))
    _field(page, "occupation", (60, 107, 300, 125))
    doc = _reopened(doc)
    before = _pixels(doc[0], None)
    result, exported = _build(tmp_path, doc, [
        ("text", (65, 109, 152, 123), "Software engineer", "소프트웨어 엔지니어"),
    ])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert len(_warnings(result)) == 1
    assert _pixels(exported[0], None) == before


def test_translation_does_not_grow_over_an_empty_field(tmp_path):
    field = fitz.Rect(60, 82, 535, 160)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 50, 535, 80), EN, fontsize=11)
    _field(page, "answer", field)
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (60, 51, 535, 80), EN, KO + " " + KO),
    ])

    assert result.replaced + result.kept == 1
    for span in _korean_spans(exported[0]):
        assert not _ink(span).intersects(field), span


def test_field_drawn_over_page_text_does_not_block_that_text(tmp_path):
    """글자 위에 얹은 투명한 버튼(슬라이드의 이동 버튼)은 그 글자의 자리를 막지 않는다."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 50, 535, 90), EN, fontsize=11)
    _field(page, "next", (50, 40, 545, 100), fitz.PDF_WIDGET_TYPE_BUTTON)
    result, exported = _build(tmp_path, _reopened(doc), [("text", (60, 51, 535, 80), EN, KO)])

    assert (result.replaced, result.kept) == (1, 0), result.report()
    assert "Machine" not in exported[0].get_text()
    assert abs(_korean_spans(exported[0])[0]["bbox"][1] - 50) < 5


def test_table_cells_with_a_field_are_kept_and_the_others_translated(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    xs, ys = (60, 200, 420), (100, 124, 148)
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]))
    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y))
    page.insert_text((66, 116), "Applicant", fontsize=11)
    page.insert_text((66, 140), "Occupation", fontsize=11)
    first, second = fitz.Rect(204, 103, 416, 121), fitz.Rect(204, 127, 416, 145)
    _field(page, "applicant", first, field_value="John Smith")
    _field(page, "occupation", second, field_value="Software engineer")
    doc = _reopened(doc)
    before = [_pixels(doc[0], rect) for rect in (first, second)]
    html = "<table><tr><td>{}</td><td>{}</td></tr><tr><td>{}</td><td>{}</td></tr></table>"
    result, exported = _build(tmp_path, doc, [(
        "table", (60, 100, 420, 148),
        html.format("Applicant", "John Smith", "Occupation", "Software engineer"),
        html.format("신청인", "존 스미스", "직업", "소프트웨어 엔지니어"),
    )])

    out = exported[0]
    text = out.get_text()
    assert (result.table_cells_replaced, result.kept) == (2, 2), result.report()
    assert result.kept_reasons == {"form_field": 2} and len(_warnings(result)) == 1
    assert "신청인" in text and "직업" in text and "Applicant" not in text
    assert "John Smith" in text and "스미스" not in text and "엔지니어" not in text
    assert [_pixels(out, rect) for rect in (first, second)] == before


def test_field_under_part_of_a_cell_keeps_only_that_cell(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    for y in (100, 124, 148):
        page.draw_line((60, y), (420, y))
    page.insert_text((66, 116), "Applicant", fontsize=11)
    page.insert_text((246, 116), "Occupation", fontsize=11)
    page.insert_text((66, 140), "Signature", fontsize=11)
    page.insert_text((246, 140), "Date: ____________", fontsize=11)
    _field(page, "date", (274, 127, 416, 145))
    html = "<table><tr><td>{}</td><td>{}</td></tr><tr><td>{}</td><td>{}</td></tr></table>"
    result, exported = _build(tmp_path, _reopened(doc), [(
        "table", (60, 100, 420, 148),
        html.format("Applicant", "Occupation", "Signature", "Date: ____________"),
        html.format("신청인", "직업", "서명", "날짜: ____________"),
    )])

    assert (result.table_cells_replaced, result.kept_reasons) == (3, {"form_field": 1})
    text = exported[0].get_text()
    assert "Date:" in text and "날짜" not in text and "서명" in text


CELL_BOX = (66, 106, 78, 118)
TABLE_HTML = "<table><tr><td>{}</td><td>{}</td></tr><tr><td>{}</td><td>{}</td></tr></table>"


def _form_table(texts):
    """첫 칸만 양식인 2×2 표 — texts: 첫 칸의 (x, 글[, 글꼴])."""
    doc = fitz.open()
    page = doc.new_page()
    for x in (60, 240, 420):
        page.draw_line((x, 100), (x, 148))
    for y in (100, 124, 148):
        page.draw_line((60, y), (420, y))
    for x, text, *font in texts:
        page.insert_text((x, 116), text, fontsize=11, fontname=font[0] if font else "helv")
    for x, y, text in ((246, 116, "Occupation"), (66, 140, "Signature"), (246, 140, "Comment")):
        page.insert_text((x, y), text, fontsize=11)
    return doc, page


def _table_block(source, translated):
    return ("table", (60, 100, 420, 148),
            TABLE_HTML.format(source, "Occupation", "Signature", "Comment"),
            TABLE_HTML.format(translated, "직업", "서명", "의견"))


@pytest.mark.parametrize("printed", [False, True])
@pytest.mark.parametrize("checked", [False, True])
def test_check_box_label_in_a_table_cell_is_translated_beside_the_box(tmp_path, checked, printed):
    if printed:
        doc, page = _form_table([(67, "o", "zadb"), (84, "Yes")])
        style = {}
    else:
        doc, page = _form_table([(84, "Yes")])
        style = BOX
    _field(page, "yes", CELL_BOX, fitz.PDF_WIDGET_TYPE_CHECKBOX, field_value=checked, **style)
    doc = _reopened(doc)
    before = _pixels(doc[0], CELL_BOX)
    mark = "☑" if checked else "☐"
    result, exported = _build(tmp_path, doc, [_table_block(f"{mark} Yes", f"{mark} 예")])

    assert (result.table_cells_replaced, result.kept, result.warnings) == (4, 0, [])
    out = exported[0]
    assert "Yes" not in out.get_text() and mark not in out.get_text()
    [label] = [span for span in _korean_spans(out) if "예" in span["text"]]
    assert label["origin"] == pytest.approx((84, 116), abs=1)
    assert _pixels(out, CELL_BOX) == before


def test_check_mark_between_the_lines_of_a_cell_is_not_printed(tmp_path):
    doc, page = _form_table([])
    page.insert_text((66, 110), "Email", fontsize=8)
    page.insert_text((66, 120), "Every week", fontsize=8)
    _field(page, "email", (140, 102, 150, 112), fitz.PDF_WIDGET_TYPE_CHECKBOX, **BOX)
    result, exported = _build(tmp_path, _reopened(doc), [
        _table_block("Email ☐<br>Every week", "메일 ☐<br>매주"),
    ])

    # 글꼴에 없는 표시는 네모로 찍히고 경고로 남는다
    assert (result.table_cells_replaced, result.kept, result.warnings) == (4, 0, [])
    text = exported[0].get_text()
    assert "메일" in text and "매주" in text and "☐" not in text


def test_check_box_label_that_fills_its_cell_starts_at_the_box(tmp_path):
    """라벨이 셀 폭을 거의 채우면 가운데 정렬처럼 보이지만, 번역도 상자 바로 옆에서 시작한다."""
    doc, page = _form_table([(84, "I agree to the terms of service")])
    _field(page, "agree", CELL_BOX, fitz.PDF_WIDGET_TYPE_CHECKBOX, **BOX)
    result, exported = _build(tmp_path, _reopened(doc), [
        _table_block("I agree to the terms of service", "동의함"),
    ])

    assert (result.table_cells_replaced, result.kept) == (4, 0), result.report()
    [label] = [span for span in _korean_spans(exported[0]) if "동의함" in span["text"]]
    assert label["bbox"][0] == pytest.approx(84, abs=1)


def test_table_cell_with_several_check_boxes_keeps_only_that_cell(tmp_path):
    doc, page = _form_table([(84, "Yes"), (134, "No")])
    for box in (CELL_BOX, (116, 106, 128, 118)):
        _field(page, f"box{box[0]}", box, fitz.PDF_WIDGET_TYPE_CHECKBOX, **BOX)
    result, exported = _build(
        tmp_path, _reopened(doc), [_table_block("☐ Yes ☐ No", "☐ 예 ☐ 아니오")],
    )

    assert (result.table_cells_replaced, result.kept_reasons) == (3, {"form_field": 1})
    text = exported[0].get_text()
    assert "Yes" in text and "No" in text and "아니오" not in text and "직업" in text


def test_scanned_table_cell_with_several_check_boxes_keeps_only_that_cell(tmp_path):
    boxes = [CELL_BOX, (116, 106, 128, 118)]
    drawn, page = _form_table([(84, "Yes"), (134, "No")])
    for box in boxes:
        page.draw_rect(box)
    pixmap = page.get_pixmap(dpi=200)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=pixmap)
    for box in boxes:
        _field(page, f"box{box[0]}", box, fitz.PDF_WIDGET_TYPE_CHECKBOX)
    doc = _reopened(doc)
    before = _pixels(doc[0], (62, 102, 160, 122))
    result, exported = _build(tmp_path, doc, [_table_block("☐ Yes ☐ No", "☐ 예 ☐ 아니오")])

    assert (result.table_cells_replaced, result.kept_reasons) == (3, {"form_field": 1})
    assert _pixels(exported[0], (62, 102, 160, 122)) == before


def _scanned_form_table(
    label, field, *, frame=None, degrees=0.0, kind=fitz.PDF_WIDGET_TYPE_TEXT, line=0.7, radius=None,
    x=66, boxes=1, divider=None, side=None,
):
    """첫 칸의 `label` 근처에 필드를 얹은, 텍스트 레이어 없는 표 스캔. `frame`은 인쇄된 테두리이고
    글자 하나씩 적는 `boxes`칸으로 나뉘어 있다.

    `divider`는 밑변에 선 칸막이의 높이(없으면 테두리의 높이)다. `side`가 있으면 윗변이 없고 옆변이 그
    높이다(0이면 밑줄뿐이다).
    """
    drawn, page = _form_table([(x, label)])
    if frame is not None:
        x0, y0, x1, y1 = frame
        if side is None:
            page.draw_rect(frame, width=line, radius=radius)
        else:
            page.draw_line((x0, y1), (x1, y1), width=line)
            for edge in (x0, x1) if side else ():
                page.draw_line((edge, y1 - side), (edge, y1), width=line)
        for index in range(1, boxes):
            between = x0 + (x1 - x0) * index / boxes
            page.draw_line((between, y1 - divider if divider else y0), (between, y1), width=line)
    pixmap = page.get_pixmap(dpi=200, colorspace=fitz.csGRAY)
    image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
    # 첫 칸을 축으로 돌려 필드 자리는 그대로 둔다.
    pivot = (110 * 200 / 72, 112 * 200 / 72)
    image = image.rotate(degrees, resample=Image.BICUBIC, center=pivot, fillcolor=255)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, stream=buffer.getvalue())
    _field(page, "field", field, kind)
    return _reopened(doc)


@pytest.mark.parametrize("degrees", [0.0, 2.0])
@pytest.mark.parametrize(
    "field",
    [
        (90, 104, 160, 120),         # 라벨의 뒤쪽 절반
        (64, 116, 160, 122),         # 디센더 끝 2pt
        (68, 107, 84, 118),          # 라벨 한가운데
    ],
    ids=["half", "descenders", "inside"],
)
def test_field_over_part_of_a_scanned_label_keeps_that_cell(tmp_path, field, degrees):
    """필드 밑의 픽셀은 덮지 않으므로, 라벨을 번역하면 가려진 만큼 원문이 번역 옆에 남았다."""
    doc = _scanned_form_table("Signing person", field, degrees=degrees)
    cell = (62, 106, 150, 121)
    before = _pixels(doc[0], cell)
    label, *others = ("Signing person", "Occupation", "Signature", "Comment")
    result, exported = _build(tmp_path, doc, [(
        "table", (58, 94, 422, 154) if degrees else (60, 100, 420, 148),
        TABLE_HTML.format(label, *others), TABLE_HTML.format("서명자", "직업", "서명", "의견"),
    )])

    assert (result.table_cells_replaced, result.kept_reasons) == (3, {"form_field": 1})
    assert _warnings(result), result.warnings
    text = exported[0].get_text()
    assert "서명자" not in text and "직업" in text
    assert _pixels(exported[0], cell) == before


@pytest.mark.parametrize("degrees", [0.0, 2.0])
@pytest.mark.parametrize(
    "field, framed, kind",
    [
        ((100, 104, 200, 120), True, fitz.PDF_WIDGET_TYPE_TEXT),
        ((100, 104, 200, 120), False, fitz.PDF_WIDGET_TYPE_TEXT),
        ((100, 106, 111, 117), True, fitz.PDF_WIDGET_TYPE_CHECKBOX),
    ],
    ids=["framed", "bare", "check-box"],
)
def test_scanned_label_beside_a_field_is_translated(tmp_path, field, framed, kind, degrees):
    """스캔에 인쇄된 입력란의 테두리는 필드가 덮은 글자가 아니다."""
    doc = _scanned_form_table(
        "Name", field, frame=field if framed else None, degrees=degrees, kind=kind,
    )
    result, exported = _build(tmp_path, doc, [(
        "table", (58, 94, 422, 154) if degrees else (60, 100, 420, 148),
        TABLE_HTML.format("Name", "Occupation", "Signature", "Comment"),
        TABLE_HTML.format("성명", "직업", "서명", "의견"),
    )])

    assert (result.table_cells_replaced, result.kept) == (4, 0), result.report()
    assert all(not _ink(span).intersects(field) for span in _korean_spans(exported[0]))


@pytest.mark.parametrize("degrees", [0.0, 2.0])
def test_scanned_label_without_room_before_its_field_leaves_the_other_cells(tmp_path, degrees):
    """입력란 앞에 번역이 들어가지 않는 라벨 하나 때문에 표 전체가 원문으로 남았다."""
    frame = fitz.Rect(86, 104, 200, 120)
    doc = _scanned_form_table("ID", frame, frame=frame, degrees=degrees)
    result, exported = _build(tmp_path, doc, [(
        "table", (58, 94, 422, 154) if degrees else (60, 100, 420, 148),
        TABLE_HTML.format("ID", "Occupation", "Signature", "Comment"),
        TABLE_HTML.format("주민등록번호", "직업", "서명", "의견"),
    )])

    assert (result.table_cells_replaced, result.kept_reasons) == (3, {"form_field": 1}), result.report()
    assert _warnings(result), result.warnings
    text = exported[0].get_text()
    assert "주민등록번호" not in text and "직업" in text
    assert all(not _ink(span).intersects(frame) for span in _korean_spans(exported[0]))


@pytest.mark.parametrize("degrees", [0.0, 2.0])
@pytest.mark.parametrize(
    "grow, shift, line, radius",
    [
        (2.5, (0, 0), 0.7, None),
        (4, (0, 0), 0.7, None),
        (-3, (0, 0), 0.7, None),
        (0, (2, 2), 0.7, None),
        (0, (-3, 0), 0.7, None),
        (0, (0, 0), 2.6, None),
        (2.5, (0, 0), 0.4, None),
        (1.5, (0, 0), 0.7, 0.2),
    ],
    ids=["larger", "much-larger", "smaller", "right-down", "left", "thick", "hairline", "rounded"],
)
def test_box_printed_beside_a_scanned_label_need_not_match_its_field(
    tmp_path, grow, shift, line, radius, degrees,
):
    """필드와 어긋난 입력란의 변을 글자로 읽어 라벨과 옆 칸을 남기거나, 라벨의 덮개로 지웠다."""
    frame = fitz.Rect(140, 104, 224, 120)
    field = frame + (-grow, -grow, grow, grow) + (*shift, *shift)
    doc = _scanned_form_table(
        "Full name", field, frame=frame, degrees=degrees, line=line, radius=radius,
    )
    around = frame + (-3, -5, 3, 5) if degrees else frame + (-2, -2, 2, 2)
    before = _pixels(doc[0], around)
    result, exported = _build(tmp_path, doc, [(
        "table", (58, 94, 422, 154) if degrees else (60, 100, 420, 148),
        TABLE_HTML.format("Full name", "Occupation", "Signature", "Comment"),
        TABLE_HTML.format("성명", "직업", "서명", "의견"),
    )])

    assert (result.table_cells_replaced, result.kept) == (4, 0), result.report()
    assert _pixels(exported[0], around) == before
    starts = {span["text"].strip(): span["bbox"][0] for span in _korean_spans(exported[0])}
    assert starts["직업"] == pytest.approx(246, abs=3)


@pytest.mark.parametrize("degrees", [0.0, 2.0])
@pytest.mark.parametrize("boxes", [2, 5, 8])
@pytest.mark.parametrize(
    "divider, side", [(None, None), (4, None), (11, None), (6, 7), (2, 0)],
    ids=["boxes", "ticks", "tall-ticks", "no-top-line", "base-line-only"],
)
def test_scanned_label_beside_a_row_of_character_boxes_is_translated(
    tmp_path, divider, side, boxes, degrees,
):
    """필드 한가운데의 칸막이(칸이 짝수 개)나, 칸의 높이를 다 지나지 않는 칸막이를 필드에 가린 글자로
    읽어 라벨을 원문으로 남겼다."""
    frame = fitz.Rect(130, 105, 130 + 12 * boxes, 119)
    doc = _scanned_form_table(
        "Birth date", frame, frame=frame, degrees=degrees, boxes=boxes, divider=divider, side=side,
    )
    around = frame + (-3, -4, 3, 4) if degrees else frame + (-2, -2, 2, 2)
    before = _pixels(doc[0], around)
    result, exported = _build(tmp_path, doc, [(
        "table", (58, 94, 422, 154) if degrees else (60, 100, 420, 148),
        TABLE_HTML.format("Birth date", "Occupation", "Signature", "Comment"),
        TABLE_HTML.format("생일", "직업", "서명", "의견"),
    )])

    assert (result.table_cells_replaced, result.kept) == (4, 0), result.report()
    assert _pixels(exported[0], around) == before


@pytest.mark.parametrize("degrees", [0.0, 2.0])
@pytest.mark.parametrize("label, divider", [("Hill 1", None), ("Hill 1", 4), ("Illinois", None)])
def test_letters_that_stand_on_the_line_of_their_field_keep_the_cell(tmp_path, label, divider, degrees):
    """밑줄에 닿은 'l'·'1'은 칸막이처럼 보이지만, 함께 가려진 다른 글자가 있다."""
    field = (64, 104, 124, 117)
    doc = _scanned_form_table(
        label, field, frame=(64, 104, 124, 116.6), degrees=degrees, boxes=5 if divider else 1,
        divider=divider, side=0,
    )
    before = _pixels(doc[0], field)
    result, exported = _build(tmp_path, doc, [(
        "table", (58, 94, 422, 154) if degrees else (60, 100, 420, 148),
        TABLE_HTML.format(label, "Occupation", "Signature", "Comment"),
        TABLE_HTML.format("언덕", "직업", "서명", "의견"),
    )])

    assert (result.table_cells_replaced, result.kept_reasons) == (3, {"form_field": 1})
    assert _pixels(exported[0], field) == before


@pytest.mark.parametrize("degrees", [0.0, 0.7])
@pytest.mark.parametrize("reach, kept", [(-1.0, 0), (0.1, 1)])
def test_field_that_reaches_the_first_letter_of_a_scanned_label(tmp_path, reach, kept, degrees):
    """필드 둘레까지 비우는 덮개가 첫 글자의 가장자리를 남겨, 번역 앞에 'H'의 왼쪽 끝이 비쳤다."""
    label = "Home"
    stem = 86 + 11 * fitz.Font("helv").glyph_bbox(ord("H")).x0
    # 라벨의 덮개는 필드에서 1.5pt 떨어진다 — 그 자리가 글자에 `reach`만큼 걸친다.
    field = fitz.Rect(62, 102, stem - 1.5 + reach, 122)
    doc = _scanned_form_table(
        label, field, frame=(66, 106, 78, 118), degrees=degrees, kind=fitz.PDF_WIDGET_TYPE_CHECKBOX, x=86,
    )
    cell = (81, 105, 130, 121)
    before = _pixels(doc[0], cell)
    result, exported = _build(tmp_path, doc, [(
        "table", (58, 94, 422, 154) if degrees else (60, 100, 420, 148),
        TABLE_HTML.format(label, "Occupation", "Signature", "Comment"),
        TABLE_HTML.format("주소", "직업", "서명", "의견"),
    )])

    assert result.table_cells_replaced == 4 - kept, result.report()
    assert result.kept_reasons == ({"form_field": 1} if kept else {}), result.report()
    assert (_pixels(exported[0], cell) == before) == bool(kept)


@pytest.mark.parametrize("degrees", [0.0, 2.0, -1.3])
@pytest.mark.parametrize(
    "box", [(66, 106, 78, 118), (69, 109, 75, 115), (65, 105, 79, 119)],
    ids=["same", "smaller", "larger"],
)
def test_printed_check_box_beside_a_scanned_label_stays_whole(tmp_path, box, degrees):
    """기운 표는 번역을 상자의 왼쪽 끝부터 앉히려다 자리가 없어 표 전체를 원문으로 남겼고, 바른 표는
    필드 옆에 앉혀 필드보다 큰 상자에 닿았다."""
    printed = fitz.Rect(66, 106, 78, 118)
    doc = _scanned_form_table(
        "Yes", box, frame=printed, degrees=degrees, kind=fitz.PDF_WIDGET_TYPE_CHECKBOX, x=86,
    )
    around = printed + (-1.5, -1.5, 1.5, 1.5)
    before = _pixels(doc[0], around)
    result, exported = _build(tmp_path, doc, [(
        "table", (58, 94, 422, 154) if degrees else (60, 100, 420, 148),
        TABLE_HTML.format("☐ Yes", "Occupation", "Signature", "Comment"),
        TABLE_HTML.format("☐ 예", "직업", "서명", "의견"),
    )])

    assert (result.table_cells_replaced, result.kept, result.warnings) == (4, 0, [])
    assert _pixels(exported[0], around) == before
    [label] = [span for span in _korean_spans(exported[0]) if "예" in span["text"]]
    assert label["bbox"][0] == pytest.approx(86, abs=2)            # 원문 라벨이 시작하던 자리
    assert abs((label["bbox"][1] + label["bbox"][3]) / 2 - 112) < 4        # 상자의 위나 아래가 아니다


@pytest.mark.parametrize("degrees", [0.0, 2.0])
@pytest.mark.parametrize(
    "field, framed", [((64, 104, 160, 120), True), ((76, 107, 84, 116), False)], ids=["boxed", "stems"],
)
def test_label_strokes_under_a_field_are_not_the_sides_of_a_box(tmp_path, field, framed, degrees):
    """입력란 안에 인쇄된 라벨이나, 필드만큼 높은 세로획('ll')을 입력란의 변으로 읽지 않는다."""
    doc = _scanned_form_table(
        "Full name", field, frame=field if framed else None, degrees=degrees,
    )
    before = _pixels(doc[0], field)
    result, exported = _build(tmp_path, doc, [(
        "table", (58, 94, 422, 154) if degrees else (60, 100, 420, 148),
        TABLE_HTML.format("Full name", "Occupation", "Signature", "Comment"),
        TABLE_HTML.format("성명", "직업", "서명", "의견"),
    )])

    assert (result.table_cells_replaced, result.kept_reasons) == (3, {"form_field": 1})
    assert _pixels(exported[0], field) == before


@pytest.mark.parametrize("line_font", ["helv", "cour"])
def test_underline_beneath_a_field_in_a_table_cell_is_not_replaced(tmp_path, line_font):
    """밑줄이 라벨과 다른 글꼴이면 필드가 그 글자를 통째로 덮는다 — 투명한 버튼이 아니다."""
    doc, page = _form_table([(66, "Date:"), (100, "____________", line_font)])
    field = (98, 103, 190, 121)
    _field(page, "date", field)
    doc = _reopened(doc)
    before = _pixels(doc[0], field)
    result, exported = _build(
        tmp_path, doc, [_table_block("Date: ____________", "날짜: ____________")],
    )

    assert (result.table_cells_replaced, result.kept_reasons) == (3, {"form_field": 1})
    assert "Date:" in exported[0].get_text()
    assert _pixels(exported[0], field) == before


@pytest.mark.parametrize("translated, replaced", [("성명", 4), ("신청인의 성명 전체", 0)])
def test_cell_translation_is_not_printed_over_an_empty_field(tmp_path, translated, replaced):
    field = fitz.Rect(100, 103, 238, 121)
    doc, page = _form_table([(66, "Name")])
    _field(page, "name", field, **BOX)
    result, exported = _build(tmp_path, _reopened(doc), [_table_block("Name", translated)])

    assert (result.table_cells_replaced, result.kept) == (replaced, 4 - replaced), result.report()
    assert all(not _ink(span).intersects(field) for span in _korean_spans(exported[0]))


def test_label_box_that_overlaps_the_field_value_is_translated(tmp_path):
    """라벨의 상자가 아래 필드에 걸쳐 값까지 안아도, 라벨에 그 값이 없으면 라벨만의 블록이다."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 98), LABEL, fontsize=11)
    _field(page, "reason", FIELD, field_value="N/A")
    doc = _reopened(doc)
    before = _pixels(doc[0], FIELD)
    result, exported = _build(tmp_path, doc, [("text", (60, 87, 180, 118), LABEL, LABEL_KO)])

    assert (result.replaced, result.kept, result.warnings) == (1, 0, []), result.report()
    assert LABEL_KO in exported[0].get_text().replace("\xa0", " ")
    assert _pixels(exported[0], FIELD) == before


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_field_rects_share_the_coordinates_of_the_text(rotation):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((200, 300), "Label", fontsize=11)
    _field(page, "value", (240, 288, 400, 304), field_value="Value")
    page.set_cropbox((100, 150, 500, 700))
    page.set_rotation(rotation)
    page = _reopened(doc)[0]

    label, value = _source_span_records(fitz, page)
    [(rect, is_mark)] = _page_fields(fitz, page)
    assert (label.text, label.field, value.text, value.field) == ("Label", False, "Value", True)
    assert rect == fitz.Rect(140, 138, 300, 154) and not is_mark
    assert rect.contains((value.rect.tl + value.rect.br) / 2)
    assert label.origin == pytest.approx((100, 150), abs=0.01)


def _labels_and_fields(rows, kind=fitz.PDF_WIDGET_TYPE_CHECKBOX):
    """한 줄에 글과 필드가 번갈아 놓인 양식 — rows: 줄마다 (기준선 y, [(x, 글)], [필드 (x0, x1)])."""
    doc = fitz.open()
    page = doc.new_page()
    for y, texts, fields in rows:
        for x, text in texts:
            page.insert_text((x, y), text, fontsize=11)
        for x0, x1 in fields:
            _field(page, f"f{y}-{x0}", (x0, y - 10, x1, y + 3), kind, **BOX)
    return _reopened(doc)


@pytest.mark.parametrize("kind, rows, bbox, source, translated", [
    (fitz.PDF_WIDGET_TYPE_CHECKBOX, [
        (150, [(60, "Sex:"), (136, "M"), (186, "F")], [(120, 132), (170, 182)]),
        (172, [(60, "Age:"), (136, "A"), (186, "B")], [(120, 132), (170, 182)]),
    ], (59, 139, 200, 175), "Sex: M F\nAge: A B", "성별: 남 여\n나이: 가 나"),
    (fitz.PDF_WIDGET_TYPE_TEXT, [
        (150, [(60, "First name"), (300, "Last name")], [(120, 280), (360, 520)]),
        (180, [(60, "City"), (300, "Country")], [(120, 280), (360, 520)]),
    ], (59, 139, 522, 184), "First name Last name\nCity Country", "이름 성\n도시 국가"),
])
def test_rows_of_fields_read_as_one_line_each_are_kept(
    tmp_path, kind, rows, bbox, source, translated,
):
    """한 줄로 이어 찍으면 둘째 필드부터 라벨이 사라진다."""
    doc = _labels_and_fields(rows, kind)
    before = _pixels(doc[0], None)
    result, exported = _build(tmp_path, doc, [("text", bbox, source, translated)])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert len(result.warnings) == len(_warnings(result)) == 1
    assert _pixels(exported[0], None) == before


@pytest.mark.parametrize("text, fields, source, translated", [
    ("First name ____________ Last name ____________", [(118, 192), (249, 322)],
     "First name Last name", "이름 성"),
    ("Total amount ____________ USD", [(130, 203)], "Total amount USD", "합계 달러"),
])
def test_label_printed_after_a_field_on_the_same_line_is_not_moved_before_it(
    tmp_path, text, fields, source, translated,
):
    """글 전체가 span 하나면 필드 사이의 라벨도 그 안에 있다."""
    doc = _labels_and_fields([(150, [(60, text)], fields)], fitz.PDF_WIDGET_TYPE_TEXT)
    result, exported = _build(tmp_path, doc, [("text", (59, 139, 325, 154), source, translated)])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert not _korean_spans(exported[0])


NEWSLETTER = {"소식지": "Newsletter", "월간 요약": "Monthly digest"}


@pytest.mark.parametrize("mark", ["☐", "☑"])
@pytest.mark.parametrize("box, first, second, pattern", [
    ((60, 150), (78, 150), (190, 150), "{mark} {first}\n{second}"),      # 원문은 한 줄이다
    ((60, 150), (78, 150), (78, 166), "{mark} {first}\n{second}"),
    ((60, 166), (78, 150), (78, 166), "{first}\n{mark} {second}"),
    ((118, 150), (60, 150), (60, 166), "{first} {mark}\n{second}"),      # 라벨 뒤의 상자
    ((262, 150), (60, 150), (180, 150), "{first}\n{second} {mark}"),
])
def test_check_mark_read_from_the_box_is_not_printed_when_lines_are_set_one_by_one(
    tmp_path, mark, box, first, second, pattern,
):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(first, "Newsletter", fontsize=11)
    page.insert_text(second, "Monthly digest", fontsize=11)
    rect = (box[0], box[1] - 10, box[0] + 12, box[1] + 2)
    _field(page, "news", rect, fitz.PDF_WIDGET_TYPE_CHECKBOX, field_value=mark == "☑", **BOX)
    doc = _reopened(doc)
    before = _pixels(doc[0], rect)
    result, exported = _build(tmp_path, doc, [(
        "text", (59, 139, max(first[0] + 60, second[0] + 74, box[0] + 13), second[1] + 4),
        pattern.format(mark=mark, first="Newsletter", second="Monthly digest"),
        pattern.format(mark=mark, first="소식지", second="월간 요약"),
    )])

    assert result.kept == 0 and "Newsletter" not in exported[0].get_text(), result.report()
    texts = [
        span["text"].replace("\xa0", " ").strip()
        for block in exported[0].get_text("dict")["blocks"] for line in block["lines"]
        for span in line["spans"]
        if span["text"].strip() and not fitz.Rect(rect).contains(span["origin"])
    ]
    assert sorted(texts) == sorted(NEWSLETTER)
    assert _pixels(exported[0], rect) == before



def _scanned_label(end, *, after="", speck=None, frame=None, noise=False):
    """'City:'와 `end`까지 그은 밑줄이 스캔에 인쇄된 줄 — 필드는 88–235pt다."""
    drawn = fitz.open()
    page = drawn.new_page()
    page.insert_text((60, 200), "City:", fontsize=11)
    page.draw_line((88, 202), (end, 202), width=1)
    if after:
        page.insert_text((max(end, 235) + 5, 200), after, fontsize=11)
    if speck:
        page.draw_rect(speck, color=None, fill=(0, 0, 0))
    if frame:
        page.draw_line((frame, 170), (frame, 215), width=1)
    pixmap = page.get_pixmap(dpi=150, colorspace=fitz.csGRAY)
    if noise:
        rng = random.Random(1)
        samples = bytes(
            min(255, max(0, value * 235 // 255 + int(rng.gauss(0, 6)))) for value in pixmap.samples
        )
        pixmap = fitz.Pixmap(fitz.csGRAY, pixmap.width, pixmap.height, samples, False)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=pixmap)
    _field(page, "city", (88, 186, 235, 204))
    right = max(end, 235, frame or 0) + (50 if after else 1)
    return _reopened(doc), [(
        "text", (60, 189, right, 204), f"City: ______________________ {after}".strip(),
        f"도시: ______________________ {after}".strip(),
    )]


def _scan_pixels(page, rect):
    """쪽 전체를 스캔 해상도로 그려 자른 픽셀 — 스캔을 `clip`으로 축소해 그리면 가장자리가 달라진다."""
    pixmap = page.get_pixmap(dpi=150, colorspace=fitz.csGRAY)
    x0, y0, x1, y1 = (round(value * 150 / 72) for value in rect)
    return [pixmap.samples[y * pixmap.stride:][x0:x1] for y in range(y0, y1)]


@pytest.mark.parametrize("end, options", [
    (241, {}), (245, {}), (300, {}), (300, {"noise": True}),
    (245, {"speck": (241, 193, 242.5, 194.5)}),
    (235, {"frame": 245}),
])
def test_scanned_rule_past_the_field_is_not_text(tmp_path, end, options):
    """필드 뒤로 이어진 밑줄·칸의 테두리·티끌은 글자가 아니다 — 라벨은 번역하고 선은 남는다."""
    doc, blocks = _scanned_label(end, **options)
    behind = (235, 186, blocks[0][1][2] + 4, 204)
    before = _scan_pixels(doc[0], behind)
    result, exported = _build(tmp_path, doc, blocks)

    assert (result.replaced, result.kept, result.warnings) == (1, 0, []), result.report()
    [label] = _korean_spans(exported[0])
    assert label["text"].strip() == "도시:" and label["bbox"][2] <= 88
    assert _scan_pixels(exported[0], behind) == before


@pytest.mark.parametrize("end", [235, 255])
@pytest.mark.parametrize("after", ["USD", "km", "1"])
def test_scanned_text_after_the_field_still_keeps_the_label(tmp_path, end, after):
    doc, blocks = _scanned_label(end, after=after)
    result, exported = _build(tmp_path, doc, blocks)

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert not _korean_spans(exported[0])


def test_scanned_rule_below_the_field_stays(tmp_path):
    """필드가 밑줄보다 조금 위에 있어도 밑줄은 통째로 남는다."""
    drawn = fitz.open()
    page = drawn.new_page()
    page.insert_text((60, 200), "City:", fontsize=11)
    page.draw_line((88, 202), (300, 202), width=1)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=drawn[0].get_pixmap(dpi=150, colorspace=fitz.csGRAY))
    _field(page, "city", (88, 190, 235, 199))
    doc = _reopened(doc)
    rule = (89, 200, 302, 205)
    before = _scan_pixels(doc[0], rule)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 189, 301, 205), "City: ______________", "도시: ______________"),
    ])

    assert (result.replaced, result.kept) == (1, 0), result.report()
    assert _scan_pixels(exported[0], rule) == before


def test_scanned_label_taller_than_its_box_is_erased_completely(tmp_path):
    """상자 위아래의 띠에 걸린 글자 끝을 선으로 보고 남기지 않는다."""
    drawn = fitz.open()
    page = drawn.new_page()
    page.draw_rect((60, 194, 66, 200), width=0.7)
    page.insert_text((75, 202), "I fully agree with the tall terms", fontsize=14)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=drawn[0].get_pixmap(dpi=150, colorspace=fitz.csGRAY))
    _field(page, "agree", (60, 194, 66, 200), fitz.PDF_WIDGET_TYPE_CHECKBOX)
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (59, 188, 290, 206), "I fully agree with the tall terms", "동의"),
    ])

    assert (result.replaced, result.kept) == (1, 0), result.report()
    [label] = _korean_spans(exported[0])
    rest = _scan_pixels(exported[0], (label["bbox"][2] + 2, 180, 300, 215))
    assert set(b"".join(rest)) == {255}


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_scanned_label_on_a_rotated_page_stays_before_its_rule(tmp_path, rotation):
    doc, blocks = _scanned_label(300)
    image = doc[0].get_pixmap(dpi=150, colorspace=fitz.csGRAY, annots=False)
    turned = fitz.open()
    size = doc[0].rect
    turned.new_page(
        width=size.height if rotation % 180 else size.width,
        height=size.width if rotation % 180 else size.height,
    ).set_rotation(rotation)
    page = turned[0]
    page.insert_image(
        (page.rect * page.derotation_matrix).normalize(), pixmap=image, rotate=rotation,
    )
    _field(page, "city", (fitz.Rect(88, 186, 235, 204) * page.derotation_matrix).normalize())
    result, exported = _build(tmp_path, _reopened(turned), blocks)

    assert (result.replaced, result.kept) == (1, 0), result.report()
    [label] = _korean_spans(exported[0])
    shown = (fitz.Rect(label["bbox"]) * exported[0].rotation_matrix).normalize()
    assert label["text"].strip() == "도시:"
    assert 59 <= shown.x0 and shown.x1 <= 89 and 180 < shown.y0 and shown.y1 < 210


@pytest.mark.parametrize("words, rules, fields, text, translated", [
    # 상자보다 큰 'I'는 칸의 테두리가 아니다
    ([(72, "I"), (107, "II")], [], [(60, 193, 66, 199), (95, 193, 101, 199)],
     "☐ I ☐ II", "☐ 일 ☐ 이"),
    ([(60, "SSN:"), (125, "-"), (160, "-")], [(90, 120), (133, 155), (168, 205)],
     [(90, 187, 120, 203), (133, 187, 155, 203), (168, 187, 205, 203)],
     "SSN: ___-__-____", "번호: ___-__-____"),
    ([(60, "Date:"), (125, ".")], [(95, 120), (133, 155)],
     [(95, 187, 120, 203), (133, 187, 155, 203)], "Date: __ . __", "날짜: __ . __"),
])
def test_scanned_marks_that_look_like_rules_between_fields_are_text(
    tmp_path, words, rules, fields, text, translated,
):
    drawn = fitz.open()
    page = drawn.new_page()
    for x, word in words:
        page.insert_text((x, 200), word, fontsize=11)
    for x0, x1 in rules:
        page.draw_line((x0, 202), (x1, 202), width=1)
    for field in () if rules else fields:
        page.draw_rect(field, width=0.7)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=drawn[0].get_pixmap(dpi=150, colorspace=fitz.csGRAY))
    kind = fitz.PDF_WIDGET_TYPE_TEXT if rules else fitz.PDF_WIDGET_TYPE_CHECKBOX
    for index, field in enumerate(fields):
        _field(page, f"f{index}", field, kind)
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (59, 189, fields[-1][2] + 60, 204), text, translated),
    ])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert not _korean_spans(exported[0])


def _scanned_form(words, rules):
    drawn = fitz.open()
    page = drawn.new_page()
    for point, word in words:
        page.insert_text(point, word, fontsize=11)
    for x0, x1, y in rules:
        page.draw_line((x0, y), (x1, y), width=1)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=drawn[0].get_pixmap(dpi=150, colorspace=fitz.csGRAY))
    return doc, page


BLANK = "______________"
HINT = "Write the city where you live now, in capitals"
HINT_KO = "현재 거주하는 도시를 대문자로 쓰십시오"
NEXT = "This paragraph is another block of the page and stays where it is."
NEXT_KO = "이 문단은 같은 쪽의 다른 블록이며 제자리에 있어야 합니다."


@pytest.mark.parametrize("end", [150, 200, 300])       # 밑줄이 필드에서 끝나거나 필드를 지나간다
@pytest.mark.parametrize("words, top, bottom, text, translated", [
    ([((60, 200), "City:"), ((60, 216), HINT)], 189, 220,
     f"City: {BLANK}\n{HINT}", f"도시: {BLANK}\n{HINT_KO}"),
    ([((60, 200), "City:"), ((60, 216), HINT)], 189, 220, f"City:\n{HINT}", f"도시:\n{HINT_KO}"),
    ([((60, 184), "Please print in capital letters"), ((60, 200), "City:")], 173, 204,
     f"Please print in capital letters\nCity: {BLANK}", f"대문자로 기재하십시오\n도시: {BLANK}"),
    ([((60, 200), "City:")], 189, 204, f"City: {BLANK}", f"현재 거주하는 도시: {BLANK}"),
])
def test_scanned_label_that_does_not_fit_before_its_field_is_kept(
    tmp_path, end, words, top, bottom, text, translated,
):
    """라벨 칸에 다 들어가지 않는 글을 그 좁은 칸에 흘리면 쪽 아래까지 한두 글자씩 이어진다."""
    doc, page = _scanned_form([*words, ((60, 260), NEXT)], [(88, end, 202)])
    _field(page, "city", (88, 188, 150, 204))
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (60, top, max(end + 1, 290 if len(words) > 1 else 0), bottom), text, translated),
        ("text", (60, 249, 400, 264), NEXT, NEXT_KO),
    ])

    assert (result.replaced, result.kept_reasons) == (1, {"form_field": 1}), result.report()
    [below] = _korean_spans(exported[0])
    assert below["bbox"][1] == pytest.approx(249, abs=2)


def test_scanned_label_of_two_lines_beside_a_tall_field_is_translated(tmp_path):
    doc, page = _scanned_form(
        [((60, 200), "Full name of the"), ((60, 214), "applicant")], [(160, 360, 216)],
    )
    _field(page, "name", (160, 188, 300, 218))
    result, exported = _build(tmp_path, _reopened(doc), [(
        "text", (60, 189, 361, 218), f"Full name of the applicant {BLANK}",
        f"신청인의 성명 전체 {BLANK}",
    )])

    assert (result.replaced, result.kept) == (1, 0), result.report()
    lines = _korean_spans(exported[0])
    assert "".join("".join(line["text"].split()) for line in lines) == "신청인의성명전체"
    assert all(line["bbox"][2] <= 160 and line["origin"][1] <= 220 for line in lines)


@pytest.mark.parametrize("end", [150, 200])
@pytest.mark.parametrize("start, label, tail, text, translated", [
    (222, "I hereby certify that my name is", ".",
     f"I hereby certify that my name is {BLANK}.", f"본인의 이름이 {BLANK}임을 증명합니다."),
    (112, "Signed at", ".", f"Signed at {BLANK}.", f"{BLANK}에서 서명함."),
    (100, "Office:", "-", f"Office: {BLANK} -", f"사무실: {BLANK} -"),
    (100, "Office:", ":", f"Office: {BLANK} :", f"사무실: {BLANK} :"),
])
def test_scanned_row_with_marks_after_the_blank_is_kept(
    tmp_path, end, start, label, tail, text, translated,
):
    """빈칸 뒤의 마침표·붙임표는 스캔에서 티끌만 하지만 읽은 글이 빈칸에서 나뉜다."""
    end += start - 88
    doc, page = _scanned_form([((60, 200), label), ((end + 5, 200), tail)], [(start, end, 202)])
    _field(page, "blank", (start, 186, start + 62, 204))
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (60, 189, end + 12, 204), text, translated),
    ])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert not _korean_spans(exported[0])


@pytest.mark.parametrize("after", ["USD", "km", "1", "l"])
def test_scanned_text_the_ocr_missed_after_a_narrow_field_keeps_the_label(tmp_path, after):
    """읽은 글이 빈칸으로 끝나고 필드도 좁으면 필드 뒤의 글자는 픽셀로만 알 수 있다."""
    doc, page = _scanned_form([((60, 200), "City:"), ((205, 200), after)], [(88, 200, 202)])
    _field(page, "city", (88, 186, 150, 204))
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (60, 189, 260, 204), f"City: {BLANK}", f"도시: {BLANK}"),
    ])

    assert (result.replaced, result.kept_reasons) == (0, {"form_field": 1}), result.report()
    assert not _korean_spans(exported[0])


@pytest.mark.parametrize("box, second, text, translated", [
    ((100, 190, 112, 202), "Tick the box only if you agree with all the terms",
     "Agree ☐\nTick the box only if you agree with all the terms",
     "동의 ☐\n모든 약관에 동의하는 경우에만 표시하십시오"),
    ((150, 206, 162, 218), "privacy policy",
     "I agree to the terms of service and the general privacy policy ☐",
     "본인은 서비스 약관과 일반 개인정보 처리방침에 동의합니다 ☐"),
])
def test_scanned_box_after_one_line_of_a_block_does_not_squeeze_the_block(
    tmp_path, box, second, text, translated,
):
    first = "Agree" if second.startswith("Tick") else "I agree to the terms of service and the general"
    doc, page = _scanned_form([((60, 200), first), ((60, 216), second)], [])
    _field(page, "agree", box, fitz.PDF_WIDGET_TYPE_CHECKBOX, **BOX)
    result, exported = _build(tmp_path, _reopened(doc), [
        ("text", (60, 189, 300, 220), text, translated),
    ])

    assert (result.replaced, result.kept) == (1, 0), result.report()
    assert len(_korean_spans(exported[0])) <= 3


def test_scanned_label_above_its_field_may_grow(tmp_path):
    """필드와 같은 줄에 글자가 없으면 라벨 칸이 아니다 — 필드 줄의 높이에 가두지 않는다."""
    doc, page = _scanned_form([((60, 186), "Describe the reason for the request")], [(60, 150, 204)])
    _field(page, "reason", (60, 190, 150, 206))
    result, exported = _build(tmp_path, _reopened(doc), [(
        "text", (60, 175, 250, 206), "Describe the reason for the request",
        "이 요청을 하게 된 사유를 되도록 구체적으로 설명하십시오",
    )])

    assert (result.replaced, result.kept) == (1, 0), result.report()
    lines = _korean_spans(exported[0])
    assert lines and all(line["size"] > 10 for line in lines)
