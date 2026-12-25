"""대조(나란히 보기) PDF의 두 면은 저마다의 문서를 화면에서 본 그대로다.

show_pdf_page는 쪽 내용만 옮긴다 — 주석·양식 값·링크·책갈피는 따로 옮기지 않으면 사라져,
메모와 입력값이 든 문서의 '원문' 면이 빈 양식으로 보였다. 옮기는 링크는 웹·메일·전화 주소와
문서 안 이동뿐이다(위험한 동작은 test_pdf_export_active_content.py).
"""

from __future__ import annotations

import hashlib
import inspect
import re
import sys

import fitz
import numpy as np
import pytest

from app.pipeline.pdf_export import PdfExportError, build_dual_pdf, build_translated_pdf
from app.pipeline.pdf_export.layers import LayerStates

from tests.test_pdf_export import _unit_job

_NOTE, _VALUE, _UNSEEN = "Reviewer note", "Field value 42", "Unseen stamp"


def _render(doc, index: int = 0, clip=None) -> np.ndarray:
    pixmap = doc[index].get_pixmap(dpi=72, clip=clip)
    return np.frombuffer(pixmap.samples, np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n).astype(int)


def _add_text_field(page, rect, value: str) -> None:
    widget = fitz.Widget()
    widget.field_name = f"field-{rect.y0:g}"
    widget.field_type = fitz.PDF_WIDGET_TYPE_TEXT
    widget.rect = rect
    widget.field_value = value
    page.add_widget(widget)


def _annotate(page, layer: int) -> None:
    """화면에 보이는 것(자유 텍스트·형광펜·입력값)과 보이지 않는 것을 함께 단다."""
    page.add_freetext_annot(fitz.Rect(80, 420, 260, 450), _NOTE, fontsize=14)
    page.add_highlight_annot(fitz.Rect(60, 86, 160, 104))
    _add_text_field(page, fitz.Rect(80, 480, 260, 504), _VALUE)
    for y, flags in ((520, fitz.PDF_ANNOT_IS_HIDDEN), (560, fitz.PDF_ANNOT_IS_NO_VIEW)):
        page.add_freetext_annot(
            fitz.Rect(80, y, 260, y + 24), _UNSEEN, fontsize=14).set_flags(flags)
    page.add_freetext_annot(fitz.Rect(80, 600, 260, 624), _UNSEEN, fontsize=14).set_oc(layer)
    _add_text_field(page, fitz.Rect(80, 640, 260, 664), _UNSEEN)
    unseen = [widget.xref for widget in page.widgets()][-1]
    page.parent.xref_set_key(unseen, "F", str(fitz.PDF_ANNOT_IS_NO_VIEW))


@pytest.mark.parametrize("rotate", [0, 90, 180, 270])
@pytest.mark.parametrize("cropped", [False, True], ids=["full", "cropped"])
def test_each_half_shows_what_its_own_page_shows(tmp_path, rotate, cropped):
    source, translated = tmp_path / "source.pdf", tmp_path / "export.ko.pdf"
    for path, body in ((source, "Original body text"), (translated, "Translated body text")):
        doc = fitz.open()
        page = doc.new_page(width=420, height=720)
        page.draw_rect(fitz.Rect(20, 30, 400, 700), color=(1, 0, 0), width=3)
        page.insert_text((62, 100), body, fontsize=14)
        off = doc.add_ocg("off", on=False)
        page.insert_text((62, 200), _UNSEEN, fontsize=14, oc=off)
        page.insert_text((62, 230), "Shown layer", fontsize=14, oc=doc.add_ocg("on"))
        _annotate(page, off)
        if not rotate:  # 뷰어는 메모 아이콘만 쪽 회전과 상관없이 세워 그린다
            page.add_text_annot(fitz.Point(300, 430), "sticky")
        if cropped:
            page.set_cropbox(fitz.Rect(40, 60, 380, 690))
        page.set_rotation(rotate)
        doc.save(path)
        doc.close()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()

    out = build_dual_pdf(source, translated, tmp_path / "export.ko.dual.pdf")

    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    with fitz.open(source) as left, fitz.open(translated) as right, fitz.open(out) as dual:
        width, height = left[0].rect.width, left[0].rect.height
        assert tuple(dual[0].rect) == (0, 0, 2 * width, height)
        for doc, x in ((left, 0), (right, width)):
            shown = _render(doc)
            half = _render(dual, clip=fitz.Rect(x, 0, x + width, height))
            assert half.shape == shown.shape
            # 양쪽 끝 2px은 가운데 선이 걸린다
            assert np.abs(half - shown)[:, 2:-2].max() <= 2
        text = dual[0].get_text().replace("\xa0", " ")
        assert text.count(_NOTE) == 2 and text.count(_VALUE) == 2
        assert text.count("Shown layer") == 2 and _UNSEEN not in text
        assert not dual.is_form_pdf and not list(dual[0].annots())


def _link_pages(path, *, width: int, extra=()) -> None:
    """1쪽에 링크, 2쪽(더 좁다)에 목적지가 있는 문서 — 이름 붙은 목적지는 LaTeX 문서의 형식이다."""
    doc = fitz.open()
    doc.new_page(width=width, height=800)
    doc.new_page(width=width - 100, height=600)
    page, target = doc[0], doc[1].xref
    page.insert_text((60, 700), f"half of {width}", fontsize=12)
    doc.xref_set_key(doc.pdf_catalog(), "Dests", f"<</sec[{target} 0 R/XYZ 70 400 0]>>")
    # PDF 좌표(왼쪽 아래 원점)의 줄 하나에 링크 하나 — 위에서부터
    objects = [
        "/Rect[60 740 160 760]/A<</S/URI/URI(https://doi.org/10.1000/a\\(1\\))>>",
        f"/Rect[60 710 160 730]/Dest[{target} 0 R/XYZ 50 500 0]",
        "/Rect[60 680 160 700]/A<</S/GoTo/D/sec>>",
        f"/Rect[60 650 160 670]/A<</S/GoTo/D[{target} 0 R/Fit]>>",
        "/Rect[60 620 160 640]/A<</S/URI/URI(www.example.com/x)>>",
        "/Rect[-50 590 160 610]/A<</S/URI/URI(https://edge.example/)>>",
        *extra,
    ]
    refs = []
    for body in objects:
        xref = doc.get_new_xref()
        doc.update_object(xref, f"<</Type/Annot/Subtype/Link/Border[0 0 1]{body}>>")
        refs.append(f"{xref} 0 R")
    doc.xref_set_key(page.xref, "Annots", f"[{' '.join(refs)}]")
    doc.save(path)
    doc.close()


def _links(path, index: int = 0) -> list[tuple]:
    with fitz.open(path) as doc:
        found = []
        for link in doc[index].get_links():
            where = tuple(round(v) for v in link["from"])
            if link["kind"] == fitz.LINK_GOTO:
                goal = (link["page"], round(link["to"].x), round(link["to"].y))
            else:
                goal = doc.xref_get_key(link["xref"], "A/URI")[1]
            found.append((where, goal))
        return found


def test_links_of_both_halves_lead_to_the_same_half(tmp_path):
    source, translated = tmp_path / "source.pdf", tmp_path / "export.ko.pdf"
    _link_pages(source, width=400)
    _link_pages(translated, width=500)
    out = build_dual_pdf(source, translated, tmp_path / "export.ko.dual.pdf")

    # 둘째 쪽의 왼쪽 면은 300pt다 — 오른쪽 면의 이동은 거기서 시작한다
    def half(x: int, goal: int) -> list[tuple]:
        return [
            ((x + 60, 40, x + 160, 60), "https://doi.org/10.1000/a(1)"),
            ((x + 60, 70, x + 160, 90), (1, goal + 50, 100)),
            ((x + 60, 100, x + 160, 120), (1, goal + 70, 200)),
            ((x + 60, 130, x + 160, 150), (1, goal, 0)),
            ((x + 60, 160, x + 160, 180), "www.example.com/x"),
            ((x, 190, x + 160, 210), "https://edge.example/"),
        ]

    assert _links(out) == half(0, 0) + half(400, 300)


def test_mail_and_phone_links_are_kept(tmp_path):
    source = tmp_path / "source.pdf"
    extra = ["/Rect[60 500 160 520]/A<</S/URI/URI(mailto:author@example.org)>>",
             "/Rect[60 470 160 490]/A<</S/URI/URI(TEL:+82-2-000-0000)>>",
             "/Rect[60 440 160 460]/A<</S/URI/URI(http://plain.example/)>>"]
    _link_pages(source, width=400, extra=extra)
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    goals = [goal for _where, goal in _links(out)]
    assert goals[6:9] == goals[15:18] == [
        "mailto:author@example.org", "TEL:+82-2-000-0000", "http://plain.example/"]


def test_links_that_leave_the_document_or_are_not_shown_stay_behind(tmp_path):
    source, translated = tmp_path / "source.pdf", tmp_path / "export.ko.pdf"
    extra = [
        "/Rect[60 500 160 520]/A<</S/URI/URI(javascript:alert\\(1\\))>>",
        "/Rect[60 470 160 490]/A<</S/URI/URI( Java\\nScript:alert\\(1\\))>>",
        "/Rect[60 440 160 460]/A<</S/URI/URI(file:///etc/passwd)>>",
        "/Rect[60 410 160 430]/A<</S/URI/URI(file://server/share/x.exe)>>",
        "/Rect[60 535 160 555]/A<</S/URI/URI(smb://server/share/smb.exe)>>",
        "/Rect[60 560 160 580]/A<</S/URI/URI(ms-msdt:/id PCWDiagnostic)>>",
        "/Rect[60 380 160 400]/A<</S/GoToR/F(other.pdf)/D[0/Fit]>>",
        "/Rect[60 350 160 370]/A<</S/Launch/F(calc.exe)>>",
        "/Rect[60 320 160 340]/A<</S/GoTo/D(no-such-place)>>",
        "/Rect[60 290 160 310]/F 2/A<</S/URI/URI(https://hidden.example/)>>",
        "/Rect[60 260 160 280]/A<</S/URI/URI(https://chain.example/)"
        "/Next<</S/JavaScript/JS(app.alert\\(1\\))>>>>",
        "/Rect[900 230 990 250]/A<</S/URI/URI(https://outside.example/)>>",
    ]
    _link_pages(source, width=400, extra=extra)
    _link_pages(translated, width=400, extra=extra)
    out = build_dual_pdf(source, translated, tmp_path / "export.ko.dual.pdf")

    links = _links(out)
    assert len(links) == 12 and all(where[3] <= 210 for where, _goal in links)
    with fitz.open(out) as dual:
        objects = "\n".join(dual.xref_object(x) for x in range(1, dual.xref_length()))
    for marker in ("cript", "file:", "other.pdf", "calc.exe", "smb", "msdt", "hidden", "/Next"):
        assert marker not in objects, marker


def test_bookmarks_keep_their_tree_and_places(tmp_path):
    source, translated = tmp_path / "source.pdf", tmp_path / "export.ko.pdf"
    _link_pages(source, width=400)
    _link_pages(translated, width=400)
    with fitz.open(source) as doc:
        goto = {"kind": fitz.LINK_GOTO}
        doc.set_toc([
            [1, "1 서론", 1, {**goto, "to": fitz.Point(0, 120)}],
            [2, "1.1 Named", 2],
            [3, "1.1.1 Deep", 2, {**goto, "to": fitz.Point(0, 250)}],
            [1, "No target", -1],
            [1, "Site", -1, {"kind": fitz.LINK_URI, "uri": "https://example.com/"}],
            [1, "Script", -1, {"kind": fitz.LINK_URI, "uri": "javascript:alert(1)"}],
            [1, "Broken title", 1],
        ], collapse=2)
        doc.xref_set_key(doc.get_toc(simple=False)[-1][3]["xref"], "Title", "<FEFFD800>")
        named = doc.get_toc(simple=False)[1][3]["xref"]
        doc.xref_set_key(named, "A", "<</S/GoTo/D/sec>>")
        doc.saveIncr()
        opened = [_is_open(doc, title) for title in ("1 서론", "1.1 Named")]
    out = build_dual_pdf(source, translated, tmp_path / "export.ko.dual.pdf")

    with fitz.open(out) as dual:
        toc = dual.get_toc(simple=False)
        assert [item[:3] for item in toc] == [
            [1, "1 서론", 1], [2, "1.1 Named", 2], [3, "1.1.1 Deep", 2],
            [1, "No target", -1], [1, "Site", -1], [1, "Script", -1], [1, " ", 1],
        ]
        assert [round(toc[i][3]["to"].y) for i in range(3)] == [120, 200, 250]
        assert toc[4][3]["uri"] == "https://example.com/"
        assert "uri" not in toc[5][3]
        assert [_is_open(dual, title) for title in ("1 서론", "1.1 Named")] == opened


def test_links_and_bookmarks_are_added_after_duplicate_objects_are_merged(tmp_path, monkeypatch):
    """중복 제거(garbage 3 이상)는 객체를 서로 견준다 — 링크가 만 개면 그것만으로 30초가 걸렸다."""
    source = tmp_path / "source.pdf"
    _link_pages(source, width=400)
    with fitz.open(source) as doc:
        doc.set_toc([[1, "Intro", 1]])
        doc.saveIncr()
    merged = []
    save = fitz.Document.save

    def _spy(self, filename, garbage=0, **options):
        if garbage >= 3:
            merged.append((sum(len(page.get_links()) for page in self), len(self.get_toc())))
        return save(self, filename, garbage=garbage, **options)

    monkeypatch.setattr(fitz.Document, "save", _spy)
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    assert merged == [(0, 0)]
    assert len(_links(out)) == 12
    with fitz.open(out) as dual:
        assert dual.get_toc() == [[1, "Intro", 1]]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["export.ko.dual.pdf", "source.pdf"]


def _is_open(doc, title: str) -> bool:
    xref = next(item[3]["xref"] for item in doc.get_toc(simple=False) if item[1] == title)
    return int(doc.xref_get_key(xref, "Count")[1]) > 0


def test_translated_job_keeps_links_and_values_on_both_sides(tmp_path):
    """업로드 → 번역 PDF → 대조 PDF: 주석·입력값·링크가 번역 면에도 남는다."""
    job_dir = _unit_job(tmp_path)
    source = job_dir / "source.pdf"
    with fitz.open(source) as doc:
        page = doc[0]
        page.add_freetext_annot(fitz.Rect(80, 420, 260, 450), _NOTE, fontsize=14)
        _add_text_field(page, fitz.Rect(80, 480, 260, 504), _VALUE)
        page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(80, 600, 160, 620),
                          "uri": "https://doi.org/10.1000/p5"})
        doc.set_toc([[1, "Intro", 1]])
        doc.saveIncr()
    translated = build_translated_pdf(job_dir, "ko")
    out = build_dual_pdf(source, translated.path, job_dir / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        text = dual[0].get_text().replace("\xa0", " ")
        assert text.count(_NOTE) == 2 and text.count(_VALUE) == 2
        assert [round(link["from"].x0) for link in dual[0].get_links()] == [80, 675]
        assert dual.get_toc() == [[1, "Intro", 1]]


@pytest.mark.parametrize("stale", ["", "Old value"], ids=["without-appearance", "stale"])
def test_values_drawn_by_the_viewer_are_shown(tmp_path, stale):
    """값만 채우고 모양은 뷰어에 맡긴 양식(/NeedAppearances)과 배열 안에 직접 든 메모."""
    source = tmp_path / "source.pdf"
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    _add_text_field(page, fitz.Rect(40, 40, 300, 64), stale or "x")
    widget = next(page.widgets()).xref
    doc.xref_set_key(widget, "V", f"({_VALUE})")
    if not stale:
        doc.xref_set_key(widget, "AP", "null")
    doc.xref_set_key(doc.pdf_catalog(), "AcroForm/NeedAppearances", "true")
    doc.xref_set_key(page.xref, "Annots", f"[{widget} 0 R <</Type/Annot/Subtype/FreeText"
                     f"/Contents({_NOTE})/DA(0 g /Helv 12 Tf)/Rect[40 100 300 130]>>]")
    doc.save(source)
    doc.close()
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        text = dual[0].get_text().replace("\xa0", " ")
    assert text.count(_VALUE) == 2 and text.count(_NOTE) == 2 and "Old" not in text


def test_unusable_annotations_do_not_block_the_dual_pdf(tmp_path, monkeypatch, caplog):
    source, translated = tmp_path / "source.pdf", tmp_path / "export.ko.pdf"
    _link_pages(source, width=400)
    _link_pages(translated, width=400)

    def _boom(self, **_kwargs):
        raise RuntimeError("broken appearance")

    monkeypatch.setattr(fitz.Document, "bake", _boom)
    out = build_dual_pdf(source, translated, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        assert dual[0].get_text().count("half of 400") == 2
    assert "주석" in caplog.text


def test_owner_locked_source_keeps_its_annotations(tmp_path):
    """열람 암호 없이 권한만 잠근 PDF도 메모와 링크를 옮긴다."""
    source, translated = tmp_path / "source.pdf", tmp_path / "export.ko.pdf"
    plain = tmp_path / "plain.pdf"
    _link_pages(plain, width=400)
    with fitz.open(plain) as doc:
        doc[0].add_freetext_annot(fitz.Rect(80, 420, 260, 450), _NOTE, fontsize=14)
        doc.save(source, encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", permissions=0)
        doc.save(translated)
    out = build_dual_pdf(source, translated, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        assert dual[0].get_text().replace("\xa0", " ").count(_NOTE) == 2
    assert [goal for _where, goal in _links(out)][0] == "https://doi.org/10.1000/a(1)"


# 레이어 이름 → (설정 /D에서 꺼져 있는가, 레이어 사전에 더할 것)
_GROUPS = {
    "on": (False, ""),
    "off": (True, ""),
    "print": (False, "/Usage<</Print<</PrintState/ON>>/View<</ViewState/OFF>>>>"),  # 인쇄 전용
}
# 쪽 내용이 걸린 레이어나 묶음과, 그 내용이 보이는가 — {이름}은 레이어의 참조로 바뀐다
_LAYER_CASES = [
    ("{on}", True),
    ("{off}", False),
    ("{print}", False),
    ("<</Type/OCMD/OCGs {off}>>", False),
    ("<</Type/OCMD/OCGs[{on} {off}]>>", True),
    ("<</Type/OCMD/OCGs[{off} {print}]/P/AnyOn>>", False),
    ("<</Type/OCMD/OCGs[{on} {off}]/P/AllOn>>", False),
    ("<</Type/OCMD/OCGs[{off}]/P/AllOn>>", False),
    ("<</Type/OCMD/OCGs[{on} {on}]/P/AllOn>>", True),
    ("<</Type/OCMD/OCGs[{on} {off}]/P/AnyOff>>", True),
    ("<</Type/OCMD/OCGs[{on}]/P/AnyOff>>", False),
    ("<</Type/OCMD/OCGs[{off}]/P/AllOff>>", True),
    ("<</Type/OCMD/OCGs[{on} {off}]/P/AllOff>>", False),
    ("<</Type/OCMD/OCGs[null {off}]>>", False),
    ("<</Type/OCMD/OCGs[null]>>", True),
    ("<</Type/OCMD/VE[/Not {on}]>>", False),
    ("<</Type/OCMD/VE[/And {on} [/Not {off}]]/OCGs {off}>>", True),
    ("<</Type/OCMD/VE[/Or {off} [/And {on} {print}]]>>", False),
    ("<</Type/OCMD/VE[/Or {off} {on}]>>", True),
    # 값을 정할 수 없으면 보인다
    ("<</Type/OCMD/VE[/Xor {on} {off}]>>", True),
    ("<</Type/OCMD/VE[/Not {on} {on}]>>", True),
    ("<</Type/OCMD/VE[/Or]>>", True),
    ("<</Type/OCMD/VE[/And {off} /None]>>", True),
    ("<</Type/Other>>", True),
]


def _layered_page(doc, groups: dict[str, tuple[bool, str]], way: str) -> None:
    """경우마다 20pt 칸 하나를 칠한다 — 왼쪽 위부터 한 줄에 10칸."""
    refs = {}
    for name, (_off, extra) in groups.items():
        xref = doc.get_new_xref()
        doc.update_object(xref, f"<</Type/OCG/Name(Layer){extra}>>")
        refs[name] = f"{xref} 0 R"
    off = " ".join(refs[name] for name, (is_off, _extra) in groups.items() if is_off)
    doc.xref_set_key(doc.pdf_catalog(), "OCProperties",
                     f"<</OCGs[{' '.join(refs.values())}]/D<</OFF[{off}]/AS["
                     f"<</Event/View/Category[/View]/OCGs[{refs['print']}]>>"
                     f"<</Event/Print/Category[/Print]/OCGs[{refs['print']}]>>]>>>>")

    def stream(body: str, data: str) -> str:
        xref = doc.get_new_xref()
        doc.update_object(xref, body)
        doc.update_stream(xref, data.encode())
        return f"{xref} 0 R"

    page = doc.new_page(width=200, height=60)
    content, properties, forms = [], "", ""
    form = "<</Type/XObject/Subtype/Form/BBox[0 0 200 60]"
    for index, (layer, _shown) in enumerate(_LAYER_CASES):
        layer = layer.format(**refs)
        paint = f"{index % 10 * 20} {40 - index // 10 * 20} 20 20 re f"
        marked = f"/OC /L{index} BDC {paint} EMC"
        if way == "form":  # 폼 자체가 레이어에 있다
            forms += f"/F{index} {stream(f'{form}/OC {layer}>>', paint)}"
            content.append(f"/F{index} Do")
        elif way == "in-form":  # 폼 안의 구간이 레이어에 있다
            inner = f"{form}/Resources<</Properties<</L{index} {layer}>>>>>>"
            forms += f"/F{index} {stream(inner, marked)}"
            content.append(f"/F{index} Do")
        else:
            properties += f"/L{index} {layer}"
            content.append(marked)
    doc.xref_set_key(page.xref, "Contents", stream("<<>>", "\n".join(content)))
    doc.xref_set_key(page.xref, "Resources",
                     f"<</Properties<<{properties}>>/XObject<<{forms}>>>>")


def _painted(doc, x: int = 0) -> list[bool]:
    pixels = _render(doc, clip=fitz.Rect(x, 0, x + 200, 60))
    return [bool(pixels[index // 10 * 20 + 10, index % 10 * 20 + 10, 0] < 128)
            for index in range(len(_LAYER_CASES))]


@pytest.mark.parametrize("bookmarked", [False, True], ids=["plain", "bookmarked"])
@pytest.mark.parametrize("way", ["page", "form", "in-form"])
def test_layers_are_shown_as_a_viewer_shows_them_first(tmp_path, way, bookmarked):
    source = tmp_path / "source.pdf"
    with fitz.open() as doc:
        _layered_page(doc, _GROUPS, way)
        if bookmarked:  # 링크·책갈피가 있으면 한 번 저장한 뒤 다시 열어 고친다
            doc.set_toc([[1, "Intro", 1]])
        doc.save(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    expected = [shown for _layer, shown in _LAYER_CASES]
    with fitz.open(out) as dual:
        assert [_painted(dual), _painted(dual, 200)] == [expected, expected]
        assert len(dual.get_toc()) == int(bookmarked)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


def test_each_half_keeps_its_own_layer_states(tmp_path):
    """두 문서의 같은 레이어가 서로 다르게 켜져 있어도 섞이지 않는다."""
    source, translated = tmp_path / "source.pdf", tmp_path / "export.ko.pdf"
    swapped = {**_GROUPS, "on": _GROUPS["off"], "off": _GROUPS["on"]}
    for path, groups in ((source, _GROUPS), (translated, swapped)):
        with fitz.open() as doc:
            _layered_page(doc, groups, "page")
            doc.save(path)
    out = build_dual_pdf(source, translated, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        assert _painted(dual)[:2] == [True, False]
        assert _painted(dual, 200)[:2] == [False, True]


def test_annotations_follow_layer_memberships(tmp_path):
    source = tmp_path / "source.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=400, height=300)
        on, off = (doc.add_ocg("layer", on=state) for state in (True, False))
        for y, policy, text in ((40, "AllOn", _UNSEEN), (80, "AnyOff", _NOTE)):
            layer = doc.set_ocmd(ocgs=[on, off], policy=policy)
            page.add_freetext_annot(
                fitz.Rect(40, y, 300, y + 30), text, fontsize=14).set_oc(layer)
        doc.save(source)
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        text = dual[0].get_text().replace("\xa0", " ")
    assert text.count(_NOTE) == 2 and _UNSEEN not in text


def test_layers_with_a_generation_number_stay_hidden(tmp_path):
    """객체 번호를 다시 쓴 파일의 레이어는 세대 번호가 0이 아니다."""
    source = tmp_path / "source.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=200, height=60)
        layer = doc.add_ocg("layer", on=False)
        page.draw_rect(fitz.Rect(40, 20, 60, 40), fill=(0, 0, 0), oc=layer)
        data = doc.tobytes()
    data = re.sub(rb"\b%d 0 (obj|R)\b" % layer, rb"%d 1 \1" % layer, data)
    entry = b"%010d 0000%%d n" % data.index(b"%d 1 obj" % layer)
    assert data.count(entry % 0) == 1
    source.write_bytes(data.replace(entry % 0, entry % 1))
    with fitz.open(source) as doc:
        assert not doc.is_repaired and _render(doc)[30, 50, 0] == 255
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        pixels = _render(dual)
    assert pixels[30, 50, 0] == 255 and pixels[30, 250, 0] == 255


@pytest.mark.parametrize("with_hidden", [False, True], ids=["alone", "beside-hidden"])
def test_a_visible_layer_may_have_the_name_of_the_hidden_one(tmp_path, with_hidden):
    source = tmp_path / "source.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=200, height=60)
        page.draw_rect(fitz.Rect(40, 20, 60, 40), fill=(0, 0, 0),
                       oc=doc.add_ocg("Hidden in the original", on=True))
        if with_hidden:
            page.draw_rect(fitz.Rect(80, 20, 100, 40), fill=(0, 0, 0),
                           oc=doc.add_ocg("draft", on=False))
        doc.save(source)
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        pixels = _render(dual)
    for x in (0, 200):
        assert pixels[30, x + 50, 0] == 0 and pixels[30, x + 90, 0] == 255
    # 만든 레이어의 표시가 남으면, 다시 올린 대조본에서 사용자가 켜 둔 레이어도 꺼진다
    assert b"UOCRHidden" not in out.read_bytes()


# 레이어 이름 → 사전에 더할 것. d는 설정의 목록(/OCGs)에 없다
_PLAIN_LAYERS = {
    "a": "", "b": "/Intent/Design", "c": "/Usage<</View<</ViewState/OFF>>>>", "d": "",
    "e": "/Intent[/Other/View]", "f": "/Intent[]", "g": "/Intent/All",
}
# 레이어 설정과 보이는 레이어들 — {이름}은 레이어의 참조로 바뀐다
_SETTINGS = [
    ("<</OCGs{listed}/D<<>>>>", "abdefg"),
    ("<</OCGs{listed}/D<</OFF[{a} {d} {e}]>>>>", "bdfg"),  # 목록에 없는 레이어는 끄지 못한다
    ("<</OCGs{listed}/D<</OFF[{stale}]>>>>", "abdefg"),  # 세대 번호가 다르면 다른 객체다
    ("<</OCGs{listed}/D<</BaseState/OFF>>>>", "d"),
    ("<</OCGs{listed}/D<</BaseState/OFF/ON[{a} {b} {c}]/OFF[{b}]>>>>", "ad"),  # /OFF가 나중이다
    ("<</OCGs{listed}/D<</BaseState/Unchanged/OFF[{a}]>>>>", "bdefg"),
    ("<</OCGs{listed}/D<</Intent/View>>>>", "adeg"),  # 레이어의 /Intent는 적지 않으면 View다
    ("<</OCGs{listed}/D<</Intent[/Odd/Design]>>>>", "bg"),
    ("<</OCGs{listed}/D<</Intent/All/OFF[{a}]>>>>", "bdeg"),
    ("<</OCGs{listed}/D<</Intent[]>>>>", "abdefg"),
    ("<</OCGs[]/D<</OFF[{a}]>>>>", "abcdefg"),  # 목록이나 설정이 없으면 모두 보인다
    ("<</OCGs{listed}>>", "abcdefg"),
]


def _squares(doc, page, layers, y: int = 20) -> None:
    """레이어(묶음)마다 20pt 간격으로 검은 칸 하나를 그린다."""
    for index, layer in enumerate(layers):
        page.draw_rect(fitz.Rect(index * 20, y, index * 20 + 16, y + 16), fill=(0, 0, 0),
                       oc=int(str(layer).split()[0]))


def _drawn(doc, count: int, x: int = 0, y: int = 20) -> list[bool]:
    pixels = _render(doc)
    return [bool(pixels[y + 8, x + index * 20 + 8, 0] < 128) for index in range(count)]


def _add_object(doc, body: str) -> str:
    xref = doc.get_new_xref()
    doc.update_object(xref, body)
    return f"{xref} 0 R"


def _add_reference(doc, xref: int) -> str:
    """다른 객체를 가리키기만 하는 객체 — update_object는 참조를 정수로 읽는다."""
    mupdf, pdoc = fitz.mupdf, fitz.mupdf.pdf_document_from_fz_document(doc.this)
    own = doc.get_new_xref()
    mupdf.pdf_update_object(pdoc, own, mupdf.pdf_new_indirect(pdoc, xref, 0))
    return f"{own} 0 R"


@pytest.mark.parametrize("settings, shown", _SETTINGS)
def test_layer_settings_are_read_as_mupdf_reads_them(tmp_path, settings, shown):
    source = tmp_path / "source.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=200, height=60)
        refs = {name: _add_object(doc, f"<</Type/OCG/Name({name}){extra}>>")
                for name, extra in _PLAIN_LAYERS.items()}
        listed = [ref for name, ref in refs.items() if name != "d"]
        settings = settings.replace("{listed}", f"[{' '.join(listed)}]").format(
            **refs, stale=refs["a"].replace(" 0 R", " 1 R"))
        doc.xref_set_key(doc.pdf_catalog(), "OCProperties", settings)
        _squares(doc, page, refs.values())
        doc.save(source)
    expected = [name in shown for name in _PLAIN_LAYERS]
    with fitz.open(source) as doc:
        assert _drawn(doc, len(refs)) == expected
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        assert [_drawn(dual, len(refs), x) for x in (0, 200)] == [expected, expected]


def _sharing_page(doc, shape: str, count: int) -> list[bool]:
    """레이어·묶음 count개가 길이 count의 목록을 함께 쓰는 쪽 — 칸마다 보이는가를 돌려준다."""
    page = doc.new_page(width=200, height=60)
    keys = "".join(f"/Key{i} 0" for i in range(count)) if shape == "keys" else ""
    off = _add_object(doc, f"<</Type/OCG/Name(off){keys}>>")
    extra, listed, config, key = "", "", f"/OFF[{off}]", "OCGs"
    shared = " ".join([off] * count)
    if shape == "intents":  # 레이어마다 설정의 /Intent와 견준다 — 하나도 맞지 않는다
        names = _add_object(doc, "[" + "".join(f"/A{i}" for i in range(count)) + "]")
        config += "/Intent[/View" + "".join(f"/B{i}" for i in range(count)) + "]"
        extra = f"/Intent {names}"
    elif shape == "order":  # 레이어 창의 목록 — 펼치면 항이 2의 count제곱 개다
        inner = f"[{off}]"
        for _ in range(count):
            inner = "[{0} {0}]".format(_add_object(doc, inner))
        config += f"/Order{inner}"
    layers = [_add_object(doc, f"<</Type/OCG/Name({i}){extra}>>") for i in range(count)]
    if shape in ("intents", "listed"):
        listed = " ".join(layers)
    if shape == "listed":  # /OFF의 항마다 레이어 목록에서 찾는다
        config = f"/OFF[{off} {' '.join(reversed(layers))}]"
    if shape == "repeated":  # 목록에 없는 레이어는 목록을 끝까지 훑는다
        listed = shared
    if shape == "expression":
        key, shared = "VE", f"/Or {shared}"
    array = doc.get_new_xref()
    doc.update_object(array, f"[{shared}]")
    memberships = [
        _add_object(doc, f"<</Type/OCMD/{key} {array} 0 R/N {i}>>" if shape != "references" else
                    f"<</Type/OCMD/{key} {_add_reference(doc, array)}/N {i}>>")
        for i in range(count)]
    if shape == "membership":  # 주석들이 긴 목록을 품은 묶음 하나를 함께 가리킨다
        memberships = [_add_object(doc, f"<</Type/OCMD/OCGs[{' '.join([shared] * 5)}]>>")] * count
    ends = [layers[0], layers[-1], memberships[0], memberships[-1], off]
    if shape in ("annotations", "membership"):
        for layer in memberships:
            annot = page.add_rect_annot(fitz.Rect(41, 21, 55, 35))  # 꺼진 레이어의 칸 위
            annot.set_colors(fill=(0, 0, 0))
            annot.update()
            annot.set_oc(int(layer.split()[0]))
        ends = [*ends[:2], off]
    _squares(doc, page, ends)
    # 그리는 함수가 쪽을 읽으므로 설정은 마지막에 단다
    doc.xref_set_key(doc.pdf_catalog(), "OCProperties", f"<</OCGs[{off} {listed}]/D<<{config}>>>>")
    return [shape not in ("intents", "listed")] * 2 + [False] * (len(ends) - 2)


@pytest.mark.parametrize("shape", [
    "groups", "references", "expression", "annotations", "membership", "intents", "listed",
    "repeated", "keys", "order"])
def test_layer_work_grows_with_the_document_only(tmp_path, monkeypatch, shape):
    """여럿이 함께 쓰는 목록을 그때마다 다시 훑으면 1MB가 안 되는 파일이 내보내기 제한 시간을 넘긴다.
    문서가 두 배면 일도 두 배쯤이어야 한다 — 짝마다 따지면 네 배다."""
    mupdf = fitz.mupdf
    array_get, dict_del, work = mupdf.pdf_array_get, mupdf.pdf_dict_del, 0

    def _array_get(array, index):
        nonlocal work
        work += 1
        return array_get(array, index)

    def _dict_del(obj, key):  # MuPDF는 지울 키를 사전의 처음부터 찾는다
        nonlocal work
        name, index = mupdf.pdf_to_name(key), 0
        while mupdf.pdf_to_name(mupdf.pdf_dict_get_key(obj, index)) != name:
            index += 1
        work += index + 1
        dict_del(obj, key)

    def _mupdf_lookup(*_args):  # 부를 때마다 설정의 목록을 훑고 /Order를 펼친다
        pytest.fail("MuPDF에 레이어의 상태를 묻는다")

    works = []
    for count in (40, 80):
        source = tmp_path / f"{count}.pdf"
        with fitz.open() as doc:
            expected = _sharing_page(doc, shape, count)
            doc.save(source)
        work = 0
        with monkeypatch.context() as patch:
            patch.setattr(mupdf, "pdf_array_get", _array_get)
            patch.setattr(mupdf, "pdf_dict_del", _dict_del)
            patch.setattr(mupdf, "pdf_is_ocg_hidden", _mupdf_lookup)
            out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
        works.append(work)
        with fitz.open(out) as dual:
            assert [_drawn(dual, len(expected), x) for x in (0, 200)] == [expected, expected]
    assert works[1] < 3 * works[0]


def test_a_huge_expression_does_not_uncover_hidden_layers(tmp_path):
    """조건식 하나가 아무리 커도 그 값은 정해지고, 옆의 평범한 레이어와 묶음도 가려진 채다."""
    source = tmp_path / "source.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=200, height=60)
        on, off = (doc.add_ocg("layer", on=state) for state in (True, False))
        plain = f"<</Type/OCMD/OCGs[{on} 0 R {off} 0 R]/P/AllOn>>"
        before = _add_object(doc, plain)
        double = f"[/Not {off} 0 R]"  # 펼치면 항이 2의 60제곱 개다
        for _ in range(60):
            double = "[/And {0} {0}]".format(_add_object(doc, double))
        deep = f"[/And {off} 0 R]"  # 재귀로는 내려가지 못하는 깊이다
        for _ in range(3000):
            deep = f"[/Not {_add_object(doc, deep)}]"
        loop = [doc.get_new_xref() for _ in range(2)]
        for xref, other in zip(loop, reversed(loop), strict=True):
            doc.update_object(xref, f"[/Or {on} 0 R {other} 0 R]")
        shown, hidden, endless = (_add_object(doc, f"<</Type/OCMD/VE {expression}>>")
                                  for expression in (double, deep, f"{loop[0]} 0 R"))
        layers = [off, before, shown, hidden, endless, _add_object(doc, plain)]
        _squares(doc, page, layers)
        for index, layer in enumerate(layers):
            annot = page.add_rect_annot(fitz.Rect(index * 20 + 1, 41, index * 20 + 15, 55))
            annot.set_colors(fill=(0, 0, 0))
            annot.update()
            annot.set_oc(int(str(layer).split()[0]))
        doc.save(source)
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        for x in (0, 200):
            for y in (20, 40):  # 서로를 가리키는 식은 값이 없어 보인다
                assert _drawn(dual, 6, x, y) == [False, False, True, False, True, False]


def test_objects_that_only_point_at_others_do_not_uncover_a_layer(tmp_path):
    source = tmp_path / "source.pdf"
    with fitz.open() as doc:
        page = doc.new_page(width=200, height=60)
        layer = doc.add_ocg("layer", on=False)
        pointer = _add_reference(doc, layer)
        loop = _add_reference(doc, doc.xref_length() + 1)  # 둘이 서로를 가리킨다
        _add_reference(doc, int(loop.split()[0]))
        membership = _add_object(doc, f"<</Type/OCMD/OCGs[{loop} {pointer}]>>")
        _squares(doc, page, [layer, membership])
        doc.save(source)
    assert re.search(rb"\d 0 obj\s+%d 0 R\s+endobj" % layer, source.read_bytes())
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        assert _drawn(dual, 2) == _drawn(dual, 2, 200) == [False, False]


def test_long_chains_of_references_do_not_change_the_state_of_their_layer():
    """참조만 든 객체를 따라가다 재귀 상한에 걸리면, 끝의 레이어가 레이어 아닌 것으로 남았다."""
    with fitz.open() as doc:
        doc.new_page()
        layer = doc.add_ocg("layer", on=False)
        plain = int(_add_object(doc, f"<</Type/OCMD/OCGs {layer} 0 R>>").split()[0])
        chain = [layer]
        for _ in range(150):
            chain.append(int(_add_reference(doc, chain[-1]).split()[0]))
        mu = fitz.mupdf
        pdoc = mu.pdf_document_from_fz_document(doc.this)
        limit = sys.getrecursionlimit()
        sys.setrecursionlimit(len(inspect.stack(0)) + 100)
        try:
            for start in chain:
                states = LayerStates(mu, pdoc)
                hidden = [states.hidden(mu.pdf_new_indirect(pdoc, num, 0)) for num in (start, plain)]
                assert hidden == [True, True], chain.index(start)
        finally:
            sys.setrecursionlimit(limit)


def test_a_layer_that_fails_once_is_read_again(monkeypatch):
    with fitz.open() as doc:
        doc.new_page()
        layer = doc.add_ocg("layer", on=False)
        mu = fitz.mupdf
        pdoc = mu.pdf_document_from_fz_document(doc.this)
        states = LayerStates(mu, pdoc)
        reference = mu.pdf_new_indirect(pdoc, layer, 0)
        with monkeypatch.context() as patch:
            patch.setattr("app.pipeline.pdf_export.layers._type_of", _raise_value_error)
            assert states.hidden(reference) is False
        assert states.hidden(reference) is True


def _raise_value_error(*_args):
    raise ValueError("damaged")


def test_memory_exhaustion_while_reading_layers_is_reported(tmp_path, monkeypatch):
    source = tmp_path / "source.pdf"
    with fitz.open() as doc:
        _layered_page(doc, _GROUPS, "page")
        doc.save(source)

    def _boom(*_args):
        raise MemoryError

    monkeypatch.setattr(fitz.mupdf, "pdf_obj_parent_num", _boom)
    with pytest.raises(PdfExportError, match="메모리"):
        build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")


def test_layers_that_cannot_be_evaluated_are_shown(tmp_path, monkeypatch):
    source = tmp_path / "source.pdf"
    with fitz.open() as doc:
        _layered_page(doc, _GROUPS, "page")
        doc.save(source)

    def _boom(*_args):
        raise RuntimeError("broken layer")

    monkeypatch.setattr("app.pipeline.pdf_export.layers.LayerStates._layer_shown", _boom)
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        assert all(_painted(dual)) and all(_painted(dual, 200))


@pytest.mark.parametrize("step", ["settle_layers", "declare_hidden_layers"])
def test_unusable_layers_do_not_block_the_dual_pdf(tmp_path, monkeypatch, caplog, step):
    source = tmp_path / "source.pdf"
    with fitz.open() as doc:
        _layered_page(doc, _GROUPS, "page")
        doc.save(source)

    def _boom(*_args):
        raise RuntimeError("broken layers")

    monkeypatch.setattr(f"app.pipeline.pdf_export.build.{step}", _boom)
    out = build_dual_pdf(source, source, tmp_path / "export.ko.dual.pdf")
    with fitz.open(out) as dual:
        assert all(_painted(dual)) and all(_painted(dual, 200))
    assert "레이어" in caplog.text
