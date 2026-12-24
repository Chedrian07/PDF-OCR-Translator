"""번역 글꼴에 없는 글자는 빈칸이나 네모로 찍힌다 — 어떤 글자가 몇 쪽에서 빠졌는지 알린다."""
from __future__ import annotations

import json

import pymupdf as fitz
import pytest

from app.pipeline.pdf_export import build_translated_pdf
from app.pipeline.pdf_export.fonts import _portable_text_for_font, _resolve_font
from app.pipeline.pdf_export.report import PdfExportResult
from test_pdf_export_backgrounds import EN, KO

# 고대 이탈리아 문자 — 한글 글꼴에 없고 대신 쓸 글자도 없다.
MISSING = [chr(0x10300 + index) for index in range(9)]


@pytest.fixture(autouse=True)
def fontfile():
    path = _resolve_font("")[0]
    if path is None:
        pytest.skip("한글 폰트 파일 없음")
    font = fitz.Font(fontfile=path)
    assert not any(font.has_glyph(ord(char)) for char in MISSING)
    return path


def _export(tmp_path, translations, source=EN):
    """translations: 쪽마다 번역문 하나."""
    doc = fitz.open()
    for _ in translations:
        doc.new_page().insert_textbox((60, 50, 535, 90), source, fontsize=11)
    doc.save(tmp_path / "source.pdf")

    def layout(texts):
        return json.dumps([{"page": number, "width": 595, "height": 842, "blocks": [{
            "type": "text", "content": text,
            "bbox": [60 / 595 * 999, 51 / 842 * 999, 535 / 595 * 999, 81 / 842 * 999],
        }]} for number, text in enumerate(texts, start=1)])

    (tmp_path / "layout.json").write_text(layout([source] * len(translations)), encoding="utf-8")
    (tmp_path / "layout.ko.json").write_text(layout(translations), encoding="utf-8")
    return build_translated_pdf(tmp_path, "ko")


def test_missing_characters_are_named_once_with_their_page_count(tmp_path):
    first, second = MISSING[:2]
    result = _export(tmp_path, [
        f"{first} {KO} {first}", KO, f"{KO} {second}{first}",
    ])

    assert (result.replaced, result.kept) == (3, 0)
    [warning] = result.warnings
    assert warning.count(first) == warning.count(second) == 1
    assert "2종" in warning and "2개 페이지" in warning
    assert result.report()["warnings"] == [warning]
    page = fitz.open(result.path)[0]
    text = page.get_text().replace("\xa0", " ")
    assert "기계 학습" in text and "Machine" not in text
    assert min(page.get_pixmap(clip=(60, 45, 535, 90)).samples) < 80      # 글자가 실제로 보인다


def test_only_a_handful_of_missing_characters_is_shown(tmp_path):
    result = _export(tmp_path, [KO + " " + "".join(MISSING)])

    [warning] = result.warnings
    assert sum(char in warning for char in MISSING) == 5
    assert f"{len(MISSING)}종" in warning and "1개 페이지" in warning


def test_replaceable_and_invisible_characters_are_not_reported(tmp_path, fontfile):
    """대신 쓸 글자가 있거나(−→-) 원래 보이지 않는 글자(이모지 변형 선택자)는 빠진 것이 아니다."""
    result = _export(tmp_path, [f"{KO} 1 \u2212 2 \ufe0f\u200d\u2060"])

    assert (result.replaced, result.warnings) == (1, [])
    font = fitz.Font(fontfile=fontfile)
    kept = _portable_text_for_font("가\ufe0f", fontfile)
    assert kept == ("가\ufe0f" if font.has_glyph(0xFE0F) else "가")


def test_characters_of_a_kept_block_are_not_reported(tmp_path):
    """원문으로 남은 블록은 번역 글꼴로 찍지 않는다."""
    source = f"{EN} {MISSING[0]}"
    result = _export(tmp_path, [source], source=source)

    assert (result.replaced, result.warnings) == (0, [])


def test_missing_glyph_warning_is_within_the_report_sample(tmp_path):
    """경고 표본은 앞 50건이다 — 문서 전체에 관한 이 경고가 잘려 나가지 않는다."""
    result = PdfExportResult(path=tmp_path / "export.ko.pdf")
    result.warnings += [f"p{number}: 블록 1 교체 생략" for number in range(1, 61)]
    result.missing_glyphs = {MISSING[0]: {3}, "\ue000": {3, 4}}
    result.warn_missing_glyphs()

    report = result.report()
    assert report["warning_count"] == 61
    assert MISSING[0] in report["warnings"][0] and "U+E000" in report["warnings"][0]
    assert "2종" in report["warnings"][0] and "2개 페이지" in report["warnings"][0]


def test_warning_comes_back_from_the_worker_process(pdf_worker_processes, tmp_path):
    result = _export(tmp_path, [f"{KO} {MISSING[0]}"])

    [warning] = result.warnings
    assert MISSING[0] in warning and result.missing_glyphs == {MISSING[0]: {1}}
