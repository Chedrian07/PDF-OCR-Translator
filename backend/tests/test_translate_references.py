"""References·Reference·Acknowledgments 제목 아래 — 서지 항목은 원문을 지키고 본문은 번역한다.

제목만 보고 다음 제목까지 원문으로 두면 `Reference` 장이 있는 설명서의 본문이 result.ko.md에서만
영어로 남았다(layout.ko.json·PDF는 한국어). 서지 구분(ref_text)이 없는 layout으로 확인한다.
"""

import json

import pytest

from app.translate.engine import run_translation
from app.translate.masking import is_citation
from app.translate.segment import split_markdown
from test_translate_engine import EchoClient, SEP, _marker, cfg, koreanize  # noqa: F401 — cfg는 픽스처

INTRO = "The controller moves containers between the ship and the yard."
OPTIONS = "Each option changes how the controller reads the harbor map."
VARIABLES = "The service reads these variables once when it starts."
THANKS = "We thank the harbor crew for their patience during the tests."

MANUAL = [[("#", "Harbor Crane Controller Manual"), ("##", "1 Getting Started"), ("", INTRO)],
          [("##", "Reference"), ("###", "Command Line Options"), ("", OPTIONS),
           ("###", "Environment Variables"), ("", VARIABLES)]]
REPORT = [[("#", "Harbor Logistics"), ("##", "Acknowledgments"), ("", THANKS),
           ("###", "1 Background"), ("", INTRO)]]

BIBLIOGRAPHIES = {
    "author-year": [
        "Smith, J., & Doe, A. (2020). A study of harbor cranes. Journal of Cranes, 12(3), 1-10.",
        "Ashish Vaswani, Noam Shazeer, and Niki Parmar. 2017. Attention is all you need. In NeurIPS.",
        "Brown, T. Language models of the harbor. In press.",
        "Müller, K. (2011). Robust control of the moving load. Springer, Berlin.",
    ],
    "numbered": [
        "1. J. Devlin, M. Chang, and K. Lee. Pre-training of deep networks. In NAACL, pages 41-86, 2019.",
        "2. Vaswani A, Shazeer N, Parmar N. Attention is all you need. NeurIPS 2017;30:5998-6008.",
        "3. OpenAI. GPT-4 technical report. arXiv preprint arXiv:2303.08774, 2023.",
    ],
    "bracketed": [
        "[1] Gersho, A. On the structure of vector quantizers. IEEE Trans., 28(2):157-166, 1982.",
        "[2] Kim, J. A paper title about cranes. arXiv:2401.00001.",
    ],
}


def _write(job, pages, *, layout=True) -> None:
    md = SEP.join("\n\n".join(f"{mark} {text}".strip() for mark, text in page) for page in pages)
    (job / "result.md").write_text(md + "\n", encoding="utf-8")
    if layout:
        (job / "layout.json").write_text(json.dumps([
            {"page": number, "width": 1000, "height": 1400, "blocks": [
                {"type": "title" if mark else "text", "bbox": [0, i * 60, 999, i * 60 + 50], "content": text}
                for i, (mark, text) in enumerate(page)
            ]} for number, page in enumerate(pages, 1)
        ], ensure_ascii=False), encoding="utf-8")


def _run(job, cfg, client=None):  # noqa: F811
    client = client or EchoClient()
    assert run_translation(job, "ko", cfg, client=client).status == "done"
    markdown = (job / "result.ko.md").read_text(encoding="utf-8")
    translated = job / "layout.ko.json"
    layout = json.loads(translated.read_text(encoding="utf-8")) if translated.is_file() else []
    report = json.loads((job / "translations/ko/report.json").read_text(encoding="utf-8"))
    return markdown, [b["content"] for page in layout for b in page["blocks"]], report, client


@pytest.mark.parametrize("pages", [MANUAL, REPORT])
@pytest.mark.parametrize("layout", [True, False])
def test_body_text_below_such_a_heading_is_translated_everywhere(tmp_path, cfg, pages, layout):  # noqa: F811
    _write(tmp_path, pages, layout=layout)
    markdown, blocks, report, client = _run(tmp_path, cfg)
    texts = [text for page in pages for _mark, text in page]
    assert [text for text in texts if text in markdown] == []
    assert all(koreanize(text) in markdown for text in texts)
    assert blocks == ([koreanize(text) for text in texts] if layout else [])
    assert "references" not in report["skip_reasons"]
    assert report["reference_rule"]["md_only"] == 0
    # 새로 번역되는 Markdown 문단은 layout 번역을 그대로 쓴다 — 요청은 블록당 하나다
    assert client.unit_calls == len(texts)


@pytest.mark.parametrize("entries", BIBLIOGRAPHIES.values(), ids=BIBLIOGRAPHIES)
@pytest.mark.parametrize("layout", [True, False])
def test_a_real_bibliography_keeps_the_source_everywhere(tmp_path, cfg, entries, layout):  # noqa: F811
    appendix = "The appendix lists every measured value of the harbor crane."
    pages = [[("#", "Harbor Logistics"), ("", INTRO)],
             [("##", "References"), *(("", e) for e in entries[:2])],
             [*(("", e) for e in entries[2:]), ("###", "A Measured Values"), ("", appendix)]]
    _write(tmp_path, pages, layout=layout)
    markdown, blocks, report, client = _run(tmp_path, cfg)
    assert all(entry in markdown for entry in entries)
    assert all(entry in blocks for entry in entries) or not layout
    # 서지보다 깊은 제목의 부록은 본문이다
    assert appendix not in markdown and koreanize(appendix) in markdown
    assert report["reference_rule"]["md_only"] == report["reference_rule"]["layout_only"] == 0
    assert client.unit_calls == (5 if layout else 4)            # layout은 References 제목도 옮긴다


def test_prose_after_the_last_entry_is_translated(tmp_path, cfg):  # noqa: F811
    closing = "The authors declare that they have no competing interests."
    entries = BIBLIOGRAPHIES["author-year"]
    _write(tmp_path, [[("", INTRO), ("##", "References"), *(("", e) for e in entries), ("", closing)]])
    markdown, _blocks, _report, _client = _run(tmp_path, cfg)
    assert koreanize(closing) in markdown and all(entry in markdown for entry in entries)


def test_units_translated_before_are_not_sent_again(tmp_path, cfg):  # noqa: F811
    """본문으로 풀린 문단에 용어가 먼저 나와도, 이미 번역한 문단의 첫 등장 병기는 옮기지 않는다."""
    term = "Zebra pooling keeps the strongest harbor signal."
    late = "Later runs combine zebra pooling with a second map."
    _write(tmp_path, [[("##", "Acknowledgments"), ("", term), ("##", "Method"), ("", late)]], layout=False)
    _run(tmp_path, cfg)
    folder = tmp_path / "translations/ko"
    glossary = json.loads((folder / "glossary.json").read_text(encoding="utf-8"))
    units = split_markdown((tmp_path / "result.md").read_text(encoding="utf-8"), SEP)
    glossary.append({"src": "zebra pooling", "ko": "제브라 풀링", "policy": "D",
                     "first_unit": units[3].id, "first_unit_lay": ""})
    (folder / "glossary.json").write_text(json.dumps(glossary, ensure_ascii=False), encoding="utf-8")
    (folder / "units.json").unlink()

    class Prompts(EchoClient):
        annotated: list = []

        def complete(self, system, user, *, max_tokens):
            if "[첫 등장 병기" in user:
                self.annotated.append(_marker(user))
            return super().complete(system, user, max_tokens=max_tokens)

    client = Prompts()
    _run(tmp_path, cfg, client)
    assert client.annotated == [late]


@pytest.mark.parametrize("text", [
    "In 2019 we installed the new crane at the harbor.",
    "1. In 2019, the harbor installed the new crane.",
    "We thank John Smith, Jane Doe, and the Harbor Authority for their support in 2020.",
    "New York and San Francisco installed cranes in 2019.",
    "Release Notes. The 2021 version adds a new mode.",
    "--port N. Sets the port. Default 2020.",
    "Command Line Options",
])
def test_sentences_with_names_or_years_are_not_citations(text):
    assert not is_citation(text)
