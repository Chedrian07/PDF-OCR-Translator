"""/UserUnit이 1이 아닌 페이지는 번역문을 넣지 않고 원본 그대로 둔다.

PyMuPDF는 페이지 크기와 글자 좌표에는 UserUnit 배율을 곱하고 리댁션·삽입에는 곱하지 않는다.
예전에는 원문이 군데군데만 지워지고 한국어가 두 배 크기로 페이지 밖까지 나갔다.
"""
from __future__ import annotations

import json

import pymupdf as fitz
import pytest

from app.pipeline.pdf_export import build_translated_pdf
from app.pipeline.pdf_export.fonts import _resolve_font
from test_pdf_export_backgrounds import EN, KO, _korean_spans


@pytest.fixture(autouse=True)
def _korean_font():
    if _resolve_font("")[0] is None:
        pytest.skip("한글 폰트 파일 없음")


def _job(tmp_path, unit, *, indirect=False):
    """두 쪽 — 첫 쪽에만 UserUnit이 있다."""
    doc = fitz.open()
    for _ in range(2):
        page = doc.new_page()
        page.insert_textbox((60, 50, 535, 90), EN, fontsize=11)
        page.insert_textbox((60, 110, 535, 150), EN, fontsize=11)
    if indirect:
        xref = doc.get_new_xref()
        doc.update_object(xref, unit)
        unit = f"{xref} 0 R"
    doc.xref_set_key(doc[0].xref, "UserUnit", unit)
    doc.save(tmp_path / "source.pdf")

    def pages(text):
        return [{"page": number, "width": 595, "height": 842, "blocks": [
            {"type": "image", "bbox": [100, 600, 400, 900], "content": "", "image": "a.jpg"},
            *({"type": "text", "bbox": [60 / 595 * 999, y / 842 * 999, 535 / 595 * 999,
                                        (y + 30) / 842 * 999], "content": text}
              for y in (51, 111)),
        ]} for number in (1, 2)]

    (tmp_path / "layout.json").write_text(json.dumps(pages(EN)), encoding="utf-8")
    (tmp_path / "layout.ko.json").write_text(json.dumps(pages(KO)), encoding="utf-8")
    source = fitz.open(tmp_path / "source.pdf")
    result = build_translated_pdf(tmp_path, "ko")
    return result, source, fitz.open(result.path)


@pytest.mark.parametrize("unit, indirect", [("2", False), ("0.5", False), ("2", True)])
def test_scaled_page_is_left_untouched_and_reported(tmp_path, unit, indirect):
    result, source, exported = _job(tmp_path, unit, indirect=indirect)

    assert (result.replaced, result.kept) == (2, 2), result.report()
    report = result.report()
    assert report["kept_reasons"] == {"page_user_unit": 2} and report["kept_pages"] == [[1, 2]]
    [warning] = result.warnings
    assert warning.startswith("p1: ") and "UserUnit" in warning and "원문" in warning
    assert exported[0].rect == source[0].rect
    assert exported[0].get_pixmap().samples == source[0].get_pixmap().samples
    assert _korean_spans(exported[1]) and "Machine" not in exported[1].get_text()


def test_user_unit_of_one_is_an_ordinary_page(tmp_path):
    result, _source, exported = _job(tmp_path, "1.0")

    assert (result.replaced, result.kept, result.warnings) == (4, 0, [])
    assert "Machine" not in exported[0].get_text()
