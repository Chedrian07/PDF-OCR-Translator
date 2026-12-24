"""글자가 윤곽선(벡터 도형)으로 바뀐 PDF — 지울 글자가 없으므로 원문을 두고 알린다.

예전에는 번역문을 근처 빈틈에 끼워 넣고 '교체'로 세어, 한 페이지에 영어와 한국어가 섞였다.
"""
from __future__ import annotations

import pymupdf as fitz
import pytest

from app.pipeline.pdf_export.fonts import _resolve_font
from test_pdf_export_backgrounds import EN, KO, _build, _ink, _korean_spans

FIRST = (60, 101, 535, 131)
SECOND = (60, 141, 535, 171)


@pytest.fixture(autouse=True)
def _korean_font():
    if _resolve_font("")[0] is None:
        pytest.skip("한글 폰트 파일 없음")


def _outlined(doc):
    """모든 글자를 path로 바꾼 사본."""
    svg = doc[0].get_svg_image(text_as_path=True)
    out = fitz.open("pdf", fitz.open("svg", svg.encode()).convert_to_pdf())
    assert not out[0].get_text().strip() and out[0].get_drawings()
    return out


def _two_paragraphs():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox((60, 100, 535, 135), EN, fontsize=11)
    page.insert_textbox((60, 140, 535, 175), EN, fontsize=11)
    return doc


def _pixels(page, rect=None):
    return page.get_pixmap(dpi=100, clip=rect).samples


def test_outlined_paragraphs_stay_and_are_reported_as_kept(tmp_path):
    doc = _outlined(_two_paragraphs())
    before = _pixels(doc[0])
    result, exported = _build(tmp_path, doc, [("text", FIRST, EN, KO), ("text", SECOND, EN, KO)])

    assert (result.replaced, result.kept) == (0, 2), result.report()
    assert result.kept_reasons == {"outlined_text": 2}
    [warning] = result.warnings
    assert warning.startswith("p1: ") and "2개" in warning and "원문 보존" in warning
    assert not _korean_spans(exported[0])
    assert _pixels(exported[0]) == before


def test_outline_under_an_invisible_text_layer_is_kept(tmp_path):
    """윤곽선 위에 투명 OCR 텍스트가 얹혀 있어도 보이는 것은 지울 수 없는 윤곽선이다."""
    doc = _outlined(_two_paragraphs())
    doc[0].insert_textbox((60, 100, 535, 135), EN, fontsize=11, render_mode=3)
    before = _pixels(doc[0])
    result, exported = _build(tmp_path, doc, [("text", FIRST, EN, KO)])

    assert (result.replaced, result.kept_reasons) == (0, {"outlined_text": 1})
    assert len(result.warnings) == 1
    assert _pixels(exported[0]) == before


def test_real_text_beside_an_outlined_paragraph_is_translated_without_touching_it(tmp_path):
    doc = _outlined(_two_paragraphs())
    page = doc[0]
    page.insert_textbox((60, 60, 535, 95), EN, fontsize=11)
    outlined = fitz.Rect(60, 101, 535, 175)
    before = _pixels(page, outlined)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 61, 535, 91), EN, KO),
        ("text", FIRST, EN, KO),
        ("text", SECOND, EN, KO),
    ])

    assert (result.replaced, result.kept_reasons) == (1, {"outlined_text": 2}), result.report()
    out = exported[0]
    assert "Machine" not in out.get_text()
    spans = _korean_spans(out)
    assert spans and all(_ink(span).y1 <= outlined.y0 for span in spans)
    # 페이지를 고쳐 쓰면 좌표 반올림으로 안티앨리어싱만 조금 달라진다
    assert max(abs(a - b) for a, b in zip(_pixels(out, outlined), before, strict=True)) < 32


def test_outlined_paragraph_is_an_obstacle_when_drawings_cannot_be_read(tmp_path, monkeypatch):
    """도형 목록을 못 읽는 쪽에서도 이웃 번역문이 남은 윤곽선 위로 자라지 않는다."""
    doc = _outlined(_two_paragraphs())
    doc[0].insert_textbox((60, 65, 535, 100), EN, fontsize=11)

    def unreadable(*_args, **_kwargs):
        raise RuntimeError("path 오류")

    monkeypatch.setattr(fitz.Page, "get_drawings", unreadable)
    result, exported = _build(tmp_path, doc, [
        ("text", (60, 66, 535, 96), EN, " ".join([KO] * 2)),
        ("text", FIRST, EN, KO),
        ("text", SECOND, EN, KO),
    ])

    assert (result.replaced, result.kept_reasons) == (1, {"outlined_text": 2}), result.report()
    spans = _korean_spans(exported[0])
    assert spans and all(_ink(span).y1 <= FIRST[1] for span in spans)


def test_outlined_table_is_kept(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    for y in (100, 124, 148):
        page.draw_line((60, y), (420, y))
    for (x, y), text in zip(
        ((66, 116), (246, 116), (66, 140), (246, 140)),
        ("Method", "Accuracy", "Baseline", "Moderate"),
    ):
        page.insert_text((x, y), text, fontsize=11)
    doc = _outlined(doc)
    before = _pixels(doc[0])
    html = "<table><tr><td>{}</td><td>{}</td></tr><tr><td>{}</td><td>{}</td></tr></table>"
    result, exported = _build(tmp_path, doc, [(
        "table", (60, 100, 420, 148),
        html.format("Method", "Accuracy", "Baseline", "Moderate"),
        html.format("방법", "정확도", "기준선", "보통"),
    )])

    assert (result.replaced, result.kept_reasons) == (0, {"outlined_text": 4}), result.report()
    assert len(result.warnings) == 1
    assert _pixels(exported[0]) == before


@pytest.mark.parametrize("text, translated, size, color", [
    ("Results", "결과", 11, 0), ("Fig. 1", "그림 1", 8, 0), ("il", "일", 8, 0),
    ("Results", "결과", 10, 0.6),
])
def test_short_outlined_text_in_a_wide_block_is_kept(tmp_path, text, translated, size, color):
    """짧은 제목의 레이아웃 상자는 흔히 단 너비 전체다 — 글자가 상자의 1%도 채우지 않는다."""
    doc = fitz.open()
    doc.new_page().insert_text((60, 100), text, fontsize=size, color=(color,) * 3)
    doc = _outlined(doc)
    before = _pixels(doc[0])
    result, exported = _build(tmp_path, doc, [("text", (60, 86, 535, 106), text, translated)])

    assert (result.replaced, result.kept_reasons) == (0, {"outlined_text": 1}), result.report()
    assert len(result.warnings) == 1
    assert _pixels(exported[0]) == before


def test_blank_block_between_text_and_a_rule_is_not_taken_for_outlined_text(tmp_path):
    """빈 자리의 블록 바로 밖에 있는 글자와 괘선은 그 블록의 원문이 아니다."""
    block = fitz.Rect(60, 100, 535, 120)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((60, 95), "Typography gauge jumpy", fontsize=11)
    page.draw_line((60, block.y1 + 2), (535, block.y1 + 2))
    result, exported = _build(tmp_path, doc, [("text", block, "Results", "결과")])

    assert (result.replaced, result.kept) == (1, 0), result.report()
    assert _korean_spans(exported[0])
