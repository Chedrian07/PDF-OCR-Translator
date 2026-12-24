"""References·Reference·Acknowledgments 제목 아래 — 서지 항목은 원문을 지키고 본문은 번역한다.

제목만 보고 다음 제목까지 원문으로 두면 `Reference` 장이 있는 설명서의 본문이 result.ko.md에서만
영어로 남았다(layout.ko.json·PDF는 한국어). 서지 구분(ref_text)이 없는 layout으로 확인한다.
"""

import json
import textwrap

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


LISTS = {
    "abbreviated-names": [
        "Halpern SD, Ubel PA, Caplan AL. Organ transplantation in infected patients. N Engl J Med. 2002;347(4):284-7.",
        "Rose ME, Huerbin MB. Regulation of brain amino acids: what is known. Brain Res. 2002;935(1-2):40-6.",
        "Capocasale E, Berardinelli L. Are two kidneys better than one? Transplant Proc. 2003;35(3):991-3.",
        "Jun Y, Park S. Why it matters how we load a crane. J Harbor Med. 2011;12(1):1-9.",
        "Allen G. Is early surgery safe in the elderly? Lancet. 2015;386(2):100-8.",
        "Barton CA, McMillian WD. Management of bleeding: it is time to act. Pharmacotherapy. 2014;34(9):958-73.",
        "Kim JH, Lee SY. Can patients be treated at home? BMJ. 2016;352:157.",
        "Norris J, Smith T. Outcomes that are important to patients. JAMA. 2010;303(1):47-53.",
        "Ortega R, Diaz P. How we have changed the ward. Ann Surg. 2009;250(2):187-96.",
        "World Health Organization. Hand hygiene in health care. https://www.who.int/hand-hygiene",
    ],
    "full-names": [
        "Ashish Vaswani, Noam Shazeer, and Niki Parmar. Attention is all you need. In NeurIPS, 2017.",
        "Tom Brown, Benjamin Mann, and Nick Ryder. Language models are few-shot learners. In NeurIPS, 2020.",
        "Jason Wei, Xuezhi Wang, and Dale Schuurmans. What it means to reason. In ICLR, 2022.",
        "Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization. In ICLR, 2015.",
        "Long Ouyang, Jeff Wu, and Xu Jiang. Models that can follow instructions. arXiv:2203.02155, 2022.",
        "Percy Liang, Rishi Bommasani, and Tony Lee. How should we evaluate models? TMLR, 2023.",
        "Dan Hendrycks and Collin Burns. Are we measuring understanding? In ICLR, 2021.",
        "Mark Chen, Jerry Tworek, and Heewoo Jun. Why code is hard. arXiv:2107.03374, 2021.",
    ],
    "may-issues": [
        f'J. {name} et al., "{title}," IEEE Access, vol. 4, pp. {n}1-{n}9, May 2015.'
        for n, (name, title) in enumerate([
            ("Smith", "Harbor maps"), ("Lee", "Rope wear"), ("Doe", "Yard planning"),
            ("Roe", "Crane control"), ("Poe", "Wind loads"),
        ], 1)
    ],
    "titles-first": [
        "Harbor crane safety: what is known. J. Smith. Journal of Cranes, 12(3), 2019.",
        "Loads that are heavy. A. Doe. Journal of Cranes, 13(1), 2020.",
        "Crane control in strong wind. K. Lee. Journal of Cranes, 13(2), 2020.",
        "Rope wear. M. Poe. Journal of Cranes, 14(2), 2021.",
        "Crane use in small ports. R. Roe. Journal of Cranes, 15(2), 2022.",
    ],
}
MARKS = {"numbered": "{n}. {entry}", "bracketed": "- [{n}] {entry}", "one paragraph": "{entry}"}


def _write_list(job, heading, lines, *, layout) -> None:
    """OCR 후처리처럼 이어진 항목 블록을 빈 줄 없이 잇는다 — Markdown에서는 유닛 하나다."""
    _write(job, [[("#", "Harbor Logistics"), ("", INTRO), ("##", heading), *(("", line) for line in lines)]],
           layout=layout)
    path = job / "result.md"
    path.write_text(
        path.read_text(encoding="utf-8").replace("\n\n".join(lines), "\n".join(lines)), encoding="utf-8",
    )


@pytest.mark.parametrize("mark", MARKS.values(), ids=MARKS)
@pytest.mark.parametrize("entries", LISTS.values(), ids=LISTS)
@pytest.mark.parametrize("layout", [True, False])
def test_a_bibliography_in_one_list_keeps_the_source(tmp_path, cfg, entries, mark, layout):  # noqa: F811
    lines = [mark.format(n=n, entry=entry) for n, entry in enumerate(entries, 1)]
    _write_list(tmp_path, "References", lines, layout=layout)
    markdown, blocks, report, client = _run(tmp_path, cfg)
    assert "\n".join(lines) in markdown
    assert blocks[3:] == (lines if layout else [])
    assert report["reference_rule"]["md_only"] == report["reference_rule"]["layout_only"] == 0
    assert client.unit_calls == (3 if layout else 2)            # 문서 제목·본문, layout은 References 제목도


@pytest.mark.parametrize("lines", [
    [f"{n}. Version {n} was released in March {2010 + n}, and it can lift {n}0 tons in weak wind."
     for n in range(1, 10)],
    [f"{n + 1}. Version 1.{n}. Released {2019 + n}." for n in range(4)],
    [f"{n + 1}. Version 1.{n}, March {2019 + n}." for n in range(4)],
    [f"{n + 1}. {name} crane. Released {2019 + n}." for n, name in enumerate(["Small", "Tall", "Fast", "Wide"])],
    ["J. Smith and A. Doe contributed equally to this work, 2021."],
    ["T. Brown acknowledges support from the Harbor Trust (2019)."],
    ["He et al. (2016) introduced deeper maps. Huang et al. (2017) connected every map to all later maps."],
    ["The station complies with the Water Act, 2014.", "Inspections follow the River Act, 2018.",
     "Spare parts appear in the Pump Catalog, 2021."],
], ids=["dated prose", "release words", "release dates", "product releases", "author sentence",
        "funding sentence", "cited authors", "dated statements"])
@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize("layout", [True, False])
def test_dated_body_text_is_translated_everywhere(tmp_path, cfg, lines, separate, layout):  # noqa: F811
    if separate:
        lines = [line.split(". ", 1)[1] if line[0].isdigit() else line for line in lines]
        _write(tmp_path, [[("##", "Reference"), *(("", line) for line in lines)]], layout=layout)
    else:
        _write_list(tmp_path, "Reference", lines, layout=layout)
    markdown, blocks, report, client = _run(tmp_path, cfg)
    assert [line for line in lines if line in markdown or line in blocks] == []
    # 이어진 목록은 Markdown에서 유닛 하나, layout에서 블록마다 하나다
    assert client.unit_calls == (1 if separate else 3) + (len(lines) if separate or layout else 1)
    assert "references" not in report["skip_reasons"]


WRAPPED = {
    "funding": "This research received funding from the River Trust (2019), the Basin Fund (2020), and the Upper"
               " Valley Council (2021). Field campaigns took place in March 2019, June 2020, and May 2021. The"
               " authors thank the crews of both stations for their help.",
    "related work": "Harbor planning has been dominated by fixed rules (Sutter et al., 2014; Bahr et al., 2015; Cho"
                    " et al., 2014). Learned planners (Gehring et al., 2017; Kalbach et al., 2016) reduce the work"
                    " by hand, while map attention (Vaswani et al., 2017) dispenses with rules entirely. Early"
                    " training (Devlin et al., 2019; Radford et al., 2018) further improved results across ports"
                    " (Wang et al., 2019).",
    "cited authors": "Several groups studied the wear of ropes. Smith and Jones (2019) showed that small loads"
                     " matter most. Lee et al. (2020) repeated the tests with wet ropes and found the same trend."
                     " Hamburg, Rotterdam, and Antwerp followed in 2021.",
    "standards": "The controller conforms to EN 60204-32 (2008), EN 13001-1 (2015), and ISO 12100 (2010)."
                 " Electromagnetic compatibility follows EN 61000-6-2 (2019) and EN 61000-6-4 (2019). Functional"
                 " safety follows ISO 13849-1 (2015), performance level d.",
    # 폭 70에서는 이니셜 `J.`에서 줄이 바뀌고, 나머지 줄은 문장과 함께 끝난다
    "grants": "T. Brown acknowledges support from the Harbor Trust, Leeds (2019). J. Smith acknowledges a"
              " fellowship of the Royal Harbor Society (2020). Computing time came from the Basin Center,"
              " Lyon (2021).",
}


@pytest.mark.parametrize("width", [42, 45, 48, 70])
@pytest.mark.parametrize("layout", [True, False])
def test_line_breaks_do_not_turn_body_text_into_entries(tmp_path, cfg, width, layout):  # noqa: F811
    """OCR이 지면의 줄바꿈을 남긴 문단 — 연도와 인용이 있는 줄이 저마다 서지 항목으로 읽히면 안 된다."""
    texts = {name: "\n".join(textwrap.wrap(text, width)) for name, text in WRAPPED.items()}
    entries = BIBLIOGRAPHIES["author-year"]
    _write(tmp_path, [
        [("#", "Harbor Logistics"), ("", INTRO), ("##", "Acknowledgments"), ("", texts["funding"])],
        [("##", "References"), *(("", entry) for entry in entries),
         ("###", "A Related Work"), ("", texts["related work"]), ("", texts["cited authors"]),
         ("###", "B Conformity"), ("", texts["standards"]), ("###", "C Funding"), ("", texts["grants"])],
    ], layout=layout)
    markdown, blocks, report, client = _run(tmp_path, cfg)
    assert [name for name, text in texts.items() if text in markdown or text in blocks] == []
    assert all(entry in markdown for entry in entries)
    assert all(entry in blocks for entry in entries) or not layout
    assert report["reference_rule"]["md_only"] == report["reference_rule"]["layout_only"] == 0
    # 제목 다섯·본문 여섯, layout은 References 제목도 옮긴다
    assert client.unit_calls == (12 if layout else 11)


@pytest.mark.parametrize("lines", [
    ["The station complies with the Water Act, 2014.",
     "Inspections follow the schedule set by the River Authority, 2018.",
     "Spare parts appear in the Pump Catalog, 2021."],
    ["First crane delivered (2002).", "North quay opened (2004).", "Remote control introduced (2015)."],
], ids=["statements", "milestones"])
@pytest.mark.parametrize("mark", ["{line}", "- {line}", "{n}. {line}"], ids=["one paragraph", "bullets", "numbers"])
@pytest.mark.parametrize("layout", [True, False])
def test_one_dated_sentence_per_line_is_translated(tmp_path, cfg, lines, mark, layout):  # noqa: F811
    _write_list(tmp_path, "Reference", [mark.format(n=n, line=line) for n, line in enumerate(lines, 1)], layout=layout)
    markdown, blocks, report, client = _run(tmp_path, cfg)
    assert [line for line in lines if line in markdown or line in "\n".join(blocks)] == []
    assert "references" not in report["skip_reasons"]
    # 문서 제목·본문·장 제목, 이어진 줄은 Markdown에서 유닛 하나, layout에서 블록마다 하나다
    assert client.unit_calls == 3 + (len(lines) if layout else 1)


def test_undated_entries_between_others_keep_the_source(tmp_path, cfg):  # noqa: F811
    undated = ["ISO 4301-1:2016. Cranes: Classification. International Organization for Standardization.",
               "OpenAI. ChatGPT. https://chat.openai.com."]
    note = "Introduces the harbor model and compares ropes in detail."
    first, second, _, last = BIBLIOGRAPHIES["author-year"]
    entries = (first, second, *undated, note, last)
    _write(tmp_path, [[("", INTRO), ("##", "References"), *(("", e) for e in entries)]])
    markdown, blocks, _report, client = _run(tmp_path, cfg)
    assert all(entry in markdown and entry in blocks for entry in undated)
    assert client.unit_calls == 3                               # 본문·References 제목·note
    assert koreanize(note) in markdown and koreanize(note) in blocks


def test_short_lists_and_wrapped_entries_keep_the_source(tmp_path, cfg):  # noqa: F811
    entries = [
        "1. Kim JH, Lee SY. Is it safe? BMJ. 2016;352:157.\n2. Zhou L, Wu Q. What it was. Lancet. 2018;101:12-20.",
        "OpenAI. A technical\nreport about large\nmodels. arXiv preprint, 2023.",
        "Rope wear in small\nand large ports. M. Poe. Journal\nof Cranes, 14(2), 2021.",
        "Yard planning for small\nand large ports. R. Roe. Journal\nof Cranes, 15(2), 2022.",
        # 문단 하나에 이은 항목들 — 주소로 끝나도 항목의 끝이다
        "Kim JH, Lee SY. Is it safe\nto lift? 2016. https://harbor.org/safe\nZhou L, Wu Q. What it was. 2017."
        " https://harbor.org/wear\nPark S, Choi M. How we have\nchanged the yard. Lancet. 2018;101:12-20.",
    ]
    for n, listed in enumerate([entries[:1], entries[1:2], entries[1:4], entries[4:]]):
        job = tmp_path / str(n)
        job.mkdir()
        _write(job, [[("", INTRO), ("##", "References"), *(("", e) for e in listed)]])
        markdown, blocks, _report, client = _run(job, cfg)
        assert [e for e in listed if e not in markdown or e not in blocks] == []
        assert client.unit_calls == 2                           # 본문·References 제목


@pytest.mark.parametrize("closing", [
    "The authors declare that they have no competing interests.",
    "Data Availability. Contact the harbor office for the full set of measured values.",
])
def test_prose_after_the_last_entry_is_translated(tmp_path, cfg, closing):  # noqa: F811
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
    "World Health Organization. Hand hygiene in health care. May 2009.",
    "Müller K. Robust control of the moving load. Springer 2011.",
    "John Smith and Jane Doe. Harbor cranes under load. 2020.",
    "John Smith and Jan Peter van der Berg. Harbor cranes under load. 2020.",
    "John Smith and Jane Doe arXiv:2101.00001, 2021.",
    "J. Smith and A. Doe unpublished manuscript, 2020.",
    "World Health Organization. Hand hygiene in health care. Updated 2021.",
    "Zhang Y, Li X (2010) Is it time to rethink crane care. Water Res 20:10-19",
    "Smith J. Harbor maps. 2020.",
])
def test_entries_are_citations(text):
    assert is_citation(text)


@pytest.mark.parametrize("text", [
    "In 2019 we installed the new crane at the harbor.",
    "1. In 2019, the harbor installed the new crane.",
    "We thank John Smith, Jane Doe, and the Harbor Authority for their support in 2020.",
    "New York and San Francisco installed cranes in 2019.",
    "Release Notes. The 2021 version adds a new mode.",
    "--port N. Sets the port. Default 2020.",
    "Command Line Options",
    "J. Smith, A. Doe, and K. Lee designed the study, 2021.",
    "Hamburg, Rotterdam, and Antwerp followed in 2020.",
    "Smith and Jones (2019) showed that small loads matter most.",
    "K. Marsh received a travel grant from the Harbor Fund (2020).",
    "Lemma A.2 extends a result of Erdős and Rényi (1960).",
])
def test_sentences_with_names_or_years_are_not_citations(text):
    assert not is_citation(text)
