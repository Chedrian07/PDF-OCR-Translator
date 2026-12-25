"""번역으로 바꾼 블록 위의 링크도 번역 PDF에 남는다 (실측: 25쪽 논문의 링크 167개 중 17개만 남음).

MuPDF 리댁션은 지우는 영역과 겹친 링크 annotation을 페이지 /Annots에서 뺀다. 내보내기는 같은
annotation 객체를 다시 달고, 링크 아래 원문(인용 번호·URL — 번역 때 마스킹돼 그대로 복원된다)이
번역문에 다시 나오면 클릭 영역을 그 글자로 옮긴다. 모호하면 원래 자리에 둔다.
"""

from __future__ import annotations

import json

import fitz
import pytest

from app.pipeline.pdf_export import build_translated_pdf

from tests.test_pdf_export import _unit_job

SRC_TEXT = "Prior work [12] studies this problem. Code is at https://example.org/turbo for all."
KO_TEXT = "선행 연구 [12]는 이 문제를 다룬다. 코드는 https://example.org/turbo 에 있다."


def _translate_to(job_dir, text: str) -> None:
    path = job_dir / "layout.ko.json"
    pages = json.loads(path.read_text(encoding="utf-8"))
    pages[0]["blocks"][0]["content"] = text
    path.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")


def _add_links(job_dir, links: list[dict]) -> list:
    """source.pdf에 링크를 단다 — 'anchor' 키는 원문에서 찾아 그 자리를 'from'으로 쓴다."""
    src = job_dir / "source.pdf"
    staged = job_dir / "linked.pdf"
    doc = fitz.open(src)
    page = doc[0]
    rects = []
    for link in links:
        spec = dict(link)
        anchor = spec.pop("anchor")
        hits = page.search_for(anchor)
        assert len(hits) == 1, (anchor, hits)
        # 회전 쪽에서 insert_link의 'from'은 비회전 좌표(search_for와 같은 공간)다
        spec["from"] = hits[0]
        page.insert_link(spec)
        rects.append(hits[0])
    doc.save(staged)
    doc.close()
    staged.replace(src)
    return rects


def _exported_links(path) -> list[tuple[dict, str]]:
    """번역 PDF 첫 쪽의 (링크, 그 클릭 영역 아래 글자)."""
    doc = fitz.open(path)
    try:
        page = doc[0]
        out = []
        for link in page.get_links():
            # get_links의 'from'은 화면(회전) 좌표 — 글자 추출은 비회전 좌표다
            area = fitz.Rect(link["from"]) * page.derotation_matrix
            out.append((link, " ".join(page.get_textbox(area).split())))
        return out
    finally:
        doc.close()


@pytest.mark.parametrize("rotate", [0, 90])
def test_links_over_replaced_text_stay_and_move_onto_their_text(tmp_path, rotate):
    job_dir = _unit_job(tmp_path, src_text=SRC_TEXT, rotate=rotate)
    _translate_to(job_dir, KO_TEXT)
    _add_links(job_dir, [
        {"anchor": "[12]", "kind": fitz.LINK_GOTO, "page": 0, "to": fitz.Point(0, 0)},
        {"anchor": "https://example.org/turbo", "kind": fitz.LINK_URI,
         "uri": "https://example.org/turbo"},
    ])

    result = build_translated_pdf(job_dir, "ko")
    assert result.replaced == 1

    links = _exported_links(result.path)
    by_kind = {link["kind"]: text for link, text in links}
    assert sorted(by_kind) == [fitz.LINK_GOTO, fitz.LINK_URI], links   # 둘 다 남는다
    assert "12" in by_kind[fitz.LINK_GOTO]                     # 번역문의 [12] 위로 옮겨졌다
    assert "example.org" in by_kind[fitz.LINK_URI]
    uri = next(link for link, _text in links if link["kind"] == fitz.LINK_URI)
    assert uri["uri"] == "https://example.org/turbo"           # 목적지는 원본 그대로


def test_ambiguous_link_text_keeps_the_link_where_it_was(tmp_path):
    """번역문에 같은 번호가 더 많이 나오면(번역된 '정리 3') 어느 것인지 모른다 — 원래 자리."""
    src = "As shown in Lemma 3 the bound holds for every input vector."
    job_dir = _unit_job(tmp_path, src_text=src)
    _translate_to(job_dir, "보조정리 3 에서 보였듯이 상한은 3 개의 모든 입력 벡터에 대해 성립한다.")
    (original,) = _add_links(job_dir, [
        {"anchor": "3", "kind": fitz.LINK_GOTO, "page": 0, "to": fitz.Point(0, 0)},
    ])

    result = build_translated_pdf(job_dir, "ko")

    links = _exported_links(result.path)
    assert len(links) == 1
    assert tuple(fitz.Rect(links[0][0]["from"])) == pytest.approx(tuple(original), abs=0.05)


def test_restored_link_still_loses_a_dangerous_action(tmp_path):
    """되단 링크도 능동 콘텐츠 정리를 받는다 — 번역문 위 Launch 링크가 실행 동작을 되찾지 않는다."""
    job_dir = _unit_job(tmp_path, src_text=SRC_TEXT)
    _translate_to(job_dir, KO_TEXT)
    _add_links(job_dir, [{"anchor": "[12]", "kind": fitz.LINK_LAUNCH, "file": "calc.exe"}])

    result = build_translated_pdf(job_dir, "ko")

    doc = fitz.open(result.path)
    try:
        exported = "\n".join(doc.xref_object(x) for x in range(1, doc.xref_length()))
        kinds = [link["kind"] for link in doc[0].get_links()]
    finally:
        doc.close()
    assert "/Launch" not in exported and "calc.exe" not in exported
    assert fitz.LINK_LAUNCH not in kinds


def test_links_away_from_replaced_text_are_left_alone(tmp_path):
    job_dir = _unit_job(tmp_path, src_text=SRC_TEXT)
    _translate_to(job_dir, KO_TEXT)
    doc = fitz.open(job_dir / "source.pdf")
    far = fitz.Rect(60, 700, 200, 720)                         # 번역 블록과 겹치지 않는 자리
    doc[0].insert_link({"kind": fitz.LINK_URI, "from": far, "uri": "https://example.org/far"})
    doc.saveIncr()
    doc.close()

    result = build_translated_pdf(job_dir, "ko")

    (link, _text), = _exported_links(result.path)
    assert link["uri"] == "https://example.org/far"
    assert tuple(fitz.Rect(link["from"])) == pytest.approx(tuple(far), abs=0.05)


def test_number_only_links_keep_their_own_reference_when_the_translation_reorders(tmp_path):
    """'Figure 3'과 'Section 3'의 '3'에만 걸린 링크 둘 — 번역이 둘의 순서를 바꾸면 원문 '3'만으로
    순서대로 짝지은 링크가 서로의 목적지로 뒤바뀌었다(리뷰). 앞 단어까지 붙여 찾는다."""
    src = "As shown in Figure 3, the method of Section 3 works well in practice."
    job_dir = _unit_job(tmp_path, src_text=src)
    _translate_to(job_dir, "Section 3의 방법은 Figure 3에서 보듯이 실제로 잘 작동한다.")
    doc = fitz.open(job_dir / "source.pdf")
    page = doc[0]
    figure, section = page.search_for("Figure 3")[0], page.search_for("Section 3")[0]
    for phrase, uri in ((figure, "https://example.org/fig3"), (section, "https://example.org/sec3")):
        three = [hit for hit in page.search_for("3") if phrase.contains(hit)]
        page.insert_link({"kind": fitz.LINK_URI, "from": three[0], "uri": uri})
    doc.saveIncr()
    doc.close()

    result = build_translated_pdf(job_dir, "ko")

    with fitz.open(result.path) as doc:
        page = doc[0]
        targets = {"https://example.org/fig3": page.search_for("Figure 3")[0],
                   "https://example.org/sec3": page.search_for("Section 3")[0]}
        links = page.get_links()
        assert sorted(link["uri"] for link in links) == sorted(targets)
        for link in links:
            rect = fitz.Rect(link["from"])
            center = fitz.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
            assert targets[link["uri"]].contains(center), (link["uri"], rect)


def test_restoring_links_keeps_inline_annotations_in_the_page_array(tmp_path):
    """/Annots를 문자열로 풀어 다시 쓰면 배열 안의 직접(인라인) annotation 사전이 사라지고 그 /P(쪽)
    참조가 annotation으로 끼어들었다(리뷰). MuPDF 객체로 링크만 덧붙인다."""
    job_dir = _unit_job(tmp_path, src_text=SRC_TEXT)
    _translate_to(job_dir, KO_TEXT)
    _add_links(job_dir, [{"anchor": "[12]", "kind": fitz.LINK_GOTO, "page": 0, "to": fitz.Point(0, 0)}])
    doc = fitz.open(job_dir / "source.pdf")
    page = doc[0]
    kind, value = doc.xref_get_key(page.xref, "Annots")
    inline = f"<</Type/Annot/Subtype/Text/Rect[500 780 520 800]/Contents(note)/P {page.xref} 0 R>>"
    doc.xref_set_key(page.xref, "Annots", value[:-1] + " " + inline + "]")
    doc.saveIncr()
    doc.close()

    result = build_translated_pdf(job_dir, "ko")

    with fitz.open(result.path) as doc:
        page = doc[0]
        _kind, annots = doc.xref_get_key(page.xref, "Annots")
        assert "/Subtype/Text" in annots.replace(" ", ""), annots   # 인라인 메모가 남는다
        assert f"{page.xref} 0 R" not in annots.split("/P")[0], annots  # 쪽 자신이 끼지 않는다
        assert [link["kind"] for link in page.get_links()] == [fitz.LINK_GOTO]


def _many_links(job_dir, count: int) -> None:
    """웹 링크와 문서 안 이동을 번갈아 count개, 책갈피와 입력란, 웹 주소를 여는 단추 하나씩."""
    src = job_dir / "source.pdf"
    with fitz.open(src) as doc:
        page = doc[0]
        refs = []
        for index in range(count):
            action = (f"/URI/URI(https://example.org/{index})" if index % 2
                      else f"/GoTo/D[{page.xref} 0 R/XYZ 0 {index} 0]")
            xref = doc.get_new_xref()
            doc.update_object(xref, f"<</Type/Annot/Subtype/Link/Border[0 0 1]/A<</S{action}>>"
                                    f"/Rect[60 {100 + index} 160 {101 + index}]>>")
            refs.append(f"{xref} 0 R")
        doc.xref_set_key(page.xref, "Annots", f"[{' '.join(refs)}]")
        widget = fitz.Widget()
        widget.field_name, widget.field_type = "name", fitz.PDF_WIDGET_TYPE_TEXT
        widget.rect, widget.field_value = fitz.Rect(300, 600, 400, 620), "typed value"
        page.add_widget(widget)
        button = fitz.Widget()
        button.field_name, button.field_type = "open", fitz.PDF_WIDGET_TYPE_BUTTON
        button.rect, button.button_caption = fitz.Rect(300, 640, 400, 660), "Open site"
        page.add_widget(button)
        doc.xref_set_key([w.xref for w in page.widgets()][-1], "A", "<</S/URI/URI(https://example.org/button)>>")
        doc.set_toc([[1, "Intro", 1], [2, "Detail", 1]])
        doc.saveIncr()


def test_work_does_not_grow_with_the_square_of_the_links(tmp_path, monkeypatch):
    """링크마다 쪽의 annotation 전체를 다시 읽거나 저장이 객체를 짝지어 견주면(garbage 3 이상)
    링크 2만 개에서 1분이 걸렸다."""
    scans, saves = [], []
    annot_xrefs, save = fitz.Page.annot_xrefs, fitz.Document.save

    def _count_scan(self):
        scans.append(self.number)
        return annot_xrefs(self)

    def _record_save(self, filename, garbage=0, **options):
        saves.append(garbage)
        return save(self, filename, garbage=garbage, **options)

    monkeypatch.setattr(fitz.Page, "annot_xrefs", _count_scan)
    counts = []
    for count in (4, 40):
        (tmp_path / str(count)).mkdir()
        job_dir = _unit_job(tmp_path / str(count))
        _many_links(job_dir, count)
        scans.clear()
        with monkeypatch.context() as patch:
            patch.setattr(fitz.Document, "save", _record_save)
            build_translated_pdf(job_dir, "ko")
        counts.append(len(scans))
    assert counts[0] == counts[1]
    assert saves and all(0 < garbage < 3 for garbage in saves)


def test_links_outline_and_fields_survive_the_save(tmp_path):
    job_dir = _unit_job(tmp_path)
    _many_links(job_dir, 40)
    result = build_translated_pdf(job_dir, "ko")
    with fitz.open(job_dir / "source.pdf") as before, fitz.open(result.path) as after:
        def links(doc):
            return sorted(
                (tuple(round(v) for v in link["from"]), link["kind"], link.get("uri"),
                 link.get("page"), str(link.get("to")))
                for link in doc[0].get_links()
            )

        assert len(links(after)) == 40 and links(after) == links(before)
        assert after.get_toc() == [[1, "Intro", 1], [2, "Detail", 1]]
        fields = {w.field_name: w for w in after[0].widgets()}
        assert sorted(fields) == ["name", "open"]
        assert fields["name"].field_value == "typed value"
        # 웹 주소를 여는 단추는 링크가 아니다 — 모양이 남아야 보인다
        assert after.xref_get_key(fields["open"].xref, "AP/N")[0] == "xref"
        assert "Open site" in after[0].get_text().replace("\xa0", " ")
        borders = {
            kind: {after.xref_get_key(link["xref"], "Border")[1]
                   for link in after[0].get_links() if link["kind"] == kind}
            for kind in (fitz.LINK_URI, fitz.LINK_GOTO)
        }
        assert borders == {fitz.LINK_URI: {"[0 0 0]"}, fitz.LINK_GOTO: {"[0 0 1]"}}
    # 객체를 묶어 압축한다 — 같은 객체를 합치지 않아 커지는 만큼을 되찾는다
    assert b"/ObjStm" in result.path.read_bytes()


def test_layers_with_the_same_name_keep_their_own_state(tmp_path):
    """내용이 같은 레이어 사전 둘을 저장이 하나로 합치면 켜진 레이어의 글까지 숨는다."""
    job_dir = _unit_job(tmp_path)
    src = job_dir / "source.pdf"
    with fitz.open(src) as doc:
        for y, text, on in ((600, "Shown layer", True), (640, "Hidden layer", False)):
            doc[0].insert_text((60, y), text, fontsize=12, oc=doc.add_ocg("Layer 1", on=on))
        doc.saveIncr()
    result = build_translated_pdf(job_dir, "ko")
    with fitz.open(result.path) as doc:
        text = doc[0].get_text()
        assert "Shown layer" in text and "Hidden layer" not in text
