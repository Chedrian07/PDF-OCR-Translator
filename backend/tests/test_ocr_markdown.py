"""블록 라벨 → result.md 구조(제목·문단 경계), 본문 속 `<…>` 보존, 오버레이 저장 실패."""

import io
import json
import re
import zipfile
from html import unescape
from pathlib import Path

import pytest
from conftest import make_pdf_bytes, wait_done
from PIL import Image

from app.engine.base import NullSink
from app.engine.postprocess import BlockStream, save_results_multi, save_results_single
from app.pipeline.layout import parse_page_blocks
from app.pipeline.merge import ChunkResult, IncrementalMerger
from app.translate.segment import split_markdown

RECORDED = Path(__file__).resolve().parents[2] / "benchmark_docs/unlimited2/results/2026-10-31"
SEP = "\n\n---\n\n"
HEADING = re.compile(r"^(#{1,6}) (.+)$", re.MULTILINE)


def block(label: str, text: str = "", box: str = "10, 10, 900, 60") -> str:
    return f"<BLOCK>{label}[{box}]<FORK>{text}\n"


def page_markdown(tmp_path, raw: str) -> str:
    image = Image.new("RGB", (300, 400), "white")
    single = save_results_single(raw, image, str(tmp_path / "single"))
    multi = save_results_multi("<PAGE>" + raw, [image], str(tmp_path / "multi"))
    assert multi == "<PAGE>\n" + single.replace("(images/", "(images/page_0_")
    return single


def run_job(client, monkeypatch, pages: list[str], mode: str = "multi") -> str:
    """모델 원출력 pages를 실제 후처리로 저장하는 엔진으로 잡 하나를 끝까지 돌린다."""
    image = Image.new("RGB", (300, 400), "white")
    engine = client.app.state.engine
    monkeypatch.setattr(engine, "run_multi", lambda paths, out, *_: save_results_multi(
        "".join("<PAGE>" + page for page in pages), [image] * len(paths), out,
    ))
    monkeypatch.setattr(
        engine, "run_single", lambda path, out, *_: save_results_single(pages[0], image, out),
    )
    created = client.post(
        "/api/jobs", files={"file": ("paper.pdf", make_pdf_bytes(len(pages)), "application/pdf")},
        data={"mode": mode},
    )
    job_id = created.json()["job_id"]
    assert wait_done(client, job_id)["status"] == "done"
    return job_id


# ── 제목과 문단 경계 ──


def test_title_levels_reach_markdown_html_outline_and_archive(client, monkeypatch):
    job_id = run_job(client, monkeypatch, [
        block("title<LEVEL1>", "A Paper") + block("text", "Jane Doe\nSome University")
        + block("title<LEVEL2>", "1 Introduction") + block("text", "First paragraph.")
        + block("text", "Second paragraph."),
        block("title<LEVEL3>", "1.1 Details") + block("title", "No level")
        + block("header", "Running head") + block("text", "**Bold line**")
        + block("page_number", "- 2 -"),
    ])
    markdown = client.get(f"/api/jobs/{job_id}/markdown").text
    assert markdown == (
        "# A Paper\n\nJane Doe\nSome University\n\n## 1 Introduction\n\nFirst paragraph.\n\n"
        "Second paragraph." + SEP
        + "### 1.1 Details\n\n## No level\n\nRunning head\n\n**Bold line**\n\n- 2 -\n"
    )
    html = client.get(f"/api/jobs/{job_id}/html").text
    assert "<h1>A Paper</h1>" in html and "<h3>1.1 Details</h3>" in html
    assert "<p>First paragraph.</p>\n<p>Second paragraph.</p>" in html
    with zipfile.ZipFile(io.BytesIO(client.get(f"/api/jobs/{job_id}/archive").content)) as archive:
        assert archive.read("result.md").decode() == markdown
    # 좌표 쪽 산출물은 라벨·본문 그대로다
    outline = client.get(f"/api/jobs/{job_id}/outline").json()["items"]
    assert [item["text"] for item in outline] == [
        "A Paper", "1 Introduction", "1.1 Details", "No level",
    ]
    layout = json.loads((client.app.state.store.get(job_id).dir / "layout.json").read_text())
    assert [b["type"] for page in layout for b in page["blocks"]] == [
        "title", "text", "title", "text", "text", "title", "title", "header", "text", "page_number",
    ]


@pytest.mark.parametrize("mode", ["multi", "per_page"])
def test_outline_uses_the_same_levels_as_the_markdown(client, monkeypatch, mode):
    job_id = run_job(client, monkeypatch, ["".join([
        block("title<LEVEL1>", "Part one"), block("title<LEVEL2>", "Section"),
        block("figure", box="100, 100, 300, 400"), block("title", "No level"),
        block("title<LEVEL3>", "Detail"), block("title<LEVEL1>", "Part two"),
    ])], mode)
    markdown = client.get(f"/api/jobs/{job_id}/markdown").text
    expected = [(len(marks), text) for marks, text in HEADING.findall(markdown)]
    assert [level for level, _ in expected] == [1, 2, 2, 3, 1]
    outline = client.get(f"/api/jobs/{job_id}/outline").json()["items"]
    assert [(item["level"], item["text"]) for item in outline] == expected


def test_a_title_with_its_own_marks_keeps_the_level_of_the_marks(client, monkeypatch):
    """본문이 이미 `#`으로 시작하는 제목은 본문 그대로 나간다 — 개요도 그 `#` 수를 따른다."""
    job_id = run_job(client, monkeypatch, ["".join([
        block("title<LEVEL1>", "Part one"), block("title<LEVEL1>", "### Own marks"),
        block("title<LEVEL3>", "#hashtag"),
    ])])
    markdown = client.get(f"/api/jobs/{job_id}/markdown").text
    assert [len(marks) for marks, _ in HEADING.findall(markdown)] == [1, 3, 3]
    outline = client.get(f"/api/jobs/{job_id}/outline").json()["items"]
    assert [item["level"] for item in outline] == [1, 3, 3]


def test_outline_shows_deep_titles_at_the_deepest_level_of_the_reader(client, monkeypatch):
    """리더의 목차는 세 단계로 들여 쓴다 — 더 깊은 제목이 맨 왼쪽에 서지 않는다."""
    job_id = run_job(client, monkeypatch, ["".join(
        block(f"title<LEVEL{n}>", f"Depth {n}") for n in range(1, 7)
    )])
    outline = client.get(f"/api/jobs/{job_id}/outline").json()["items"]
    assert [item["level"] for item in outline] == [1, 2, 3, 3, 3, 3]
    layout = json.loads((client.app.state.store.get(job_id).dir / "layout.json").read_text())
    assert [b["level"] for b in layout[0]["blocks"]] == [1, 2, 3, 4, 5, 6]


def test_outline_of_a_job_without_levels_goes_by_font_size(client, monkeypatch):
    """깊이가 없는 옛 결과 — 첫 제목은 1단계, 나머지는 글자 크기로 가른다."""
    job_id = run_job(client, monkeypatch, ["\n".join(
        f"<|det|>title [10, 10, 900, 60]<|/det|>{text}" for text in ("First", "Large", "Small")
    )])
    path = client.app.state.store.get(job_id).dir / "layout.json"
    layout = json.loads(path.read_text())
    assert not any("level" in b for page in layout for b in page["blocks"])
    for b, size in zip(layout[0]["blocks"], (1.0, 2.5, 1.5), strict=True):
        b["fs"] = size
    path.write_text(json.dumps(layout))
    outline = client.get(f"/api/jobs/{job_id}/outline").json()["items"]
    assert [item["level"] for item in outline] == [1, 2, 3]


def test_a_page_read_again_brings_its_own_levels(tmp_path):
    """한 쪽을 새 결과로 바꾸면 그 쪽의 깊이만 바뀌고, 제목 수가 안 맞는 기록은 쓰지 않는다."""
    image = Image.new("RGB", (10, 10))
    merger = IncrementalMerger(tmp_path / "job", SEP)
    pages = [block("title<LEVEL1>", "One"), block("title<LEVEL3>", "Two") + block("title", "Bare")]
    merger.add_chunk(ChunkResult(tmp_path / "multi", 1, 2, save_results_multi(
        "".join("<PAGE>" + page for page in pages), [image] * 2, str(tmp_path / "multi"),
    )))

    def levels() -> list[list]:
        return [[b.get("level") for b in page["blocks"]] for page in merger.layout_pages]

    def read_again(raw: str) -> ChunkResult:
        out = tmp_path / "again"
        return ChunkResult(out, 1, 1, save_results_single(raw, image, str(out)), single=True)

    assert levels() == [[1], [3, 2]]
    merger.replace_page(1, read_again(block("title<LEVEL4>", "One")))
    assert levels() == [[4], [3, 2]]
    again = read_again(block("title<LEVEL5>", "One"))
    (tmp_path / "again" / "title_levels.json").write_text("[[1, 2]]")
    merger.replace_page(1, again)
    assert levels() == [[None], [3, 2]]
    merger.replace_page(1, read_again("<|det|>title [10, 10, 900, 60]<|/det|>One"))
    assert levels() == [[None], [3, 2]]
    assert not (tmp_path / "again" / "title_levels.json").exists()


def test_level_stays_out_of_raw_pages_and_the_live_stream(tmp_path):
    raw = block("title<LEVEL3>", "Deep") + block("text", "body")
    save_results_multi("<PAGE>" + raw, [Image.new("RGB", (10, 10))], str(tmp_path))
    expected = (
        "<|ref|>title<|/ref|><|det|>[10, 10, 900, 60]<|/det|>Deep\n"
        "<|ref|>text<|/ref|><|det|>[10, 10, 900, 60]<|/det|>body"
    )
    assert json.loads((tmp_path / "raw_pages.json").read_text()) == {"pages": [expected]}

    class Sink(NullSink):
        text = ""

        def on_text(self, text):
            self.text += text

    sink = Sink()
    stream = BlockStream(sink)
    stream.on_text(raw)
    stream.end()
    assert sink.text.strip() == expected


@pytest.mark.parametrize("raw,expected", [
    ("Wrapped title\nsecond line", "# Wrapped title second line"),
    ("## Already marked", "## Already marked"),
    ("#1 Choice", "# #1 Choice"),
    ("Title\n\nStray paragraph.\nMore.", "# Title\n\nStray paragraph.\nMore."),
    ("The law E = mc^2", "# The law \\(E = mc^2\\)"),
    ("Programming in C #", "# Programming in C \\#"),
    ("Invoice ##\n\nBody #", "# Invoice \\##\n\nBody #"),
    ("Programming in C#", "# Programming in C#"),
    ("$$\nx = 1\n$$", "$$\nx = 1\n$$"),
    ("\\[\nx = 1\n\\]", "\\[\nx = 1\n\\]"),
    ("<table><tr><td>a</td></tr></table>", "<table><tr><td>a</td></tr></table>"),
    ("```\ncode\n```", "```\ncode\n```"),
    ("", ""),
])
def test_title_text(tmp_path, raw, expected):
    assert page_markdown(tmp_path, block("title<LEVEL1>", raw)) == expected


@pytest.mark.parametrize("title", ["Programming in C #", "Invoice ##"])
def test_title_ending_in_hashes_is_shown_in_full(client, monkeypatch, title):
    job_id = run_job(client, monkeypatch, [block("title<LEVEL2>", title)])
    assert f"<h2>{title}</h2>" in client.get(f"/api/jobs/{job_id}/html").text
    outline = client.get(f"/api/jobs/{job_id}/outline").json()["items"]
    assert [item["text"] for item in outline] == [title]


def test_only_items_of_one_list_stay_together(tmp_path):
    raw = (
        block("text", "Intro") + block("text", "- one") + block("text", "- two\ncontinued")
        + block("other") + block("text", "- three") + block("text", "1. first")
        + block("text", "2. second") + block("text", "Outro") + block("page_number", "- 7 -")
    )
    assert page_markdown(tmp_path, raw) == (
        "Intro\n\n- one\n- two\ncontinued\n- three\n\n1. first\n2. second\n\nOutro\n\n- 7 -"
    )


def test_block_bodies_are_kept_as_written(tmp_path):
    table = "<table><tr><td>a</td><td>b</td></tr></table>"
    code = "    if x:\n        # note\n\n        return 1"
    raw = (
        block("table_caption", "Table 1. T") + block("table", table) + block("equation", "$$\ny\n$$")
        + block("code", code) + block("figure", box="100, 100, 300, 400")
        + block("image_caption", "Figure 1. F") + block("page_footnote", "* note")
    )
    assert page_markdown(tmp_path, raw) == "\n\n".join([
        "Table 1. T", table, "$$\ny\n$$", code, "![](images/0.jpg)", "Figure 1. F", "* note",
    ])


def test_rule_line_block_cannot_become_a_page_break(tmp_path):
    raw = block("text", "above") + block("text", "---") + block("text", "below")
    markdown = page_markdown(tmp_path, raw)
    merger = IncrementalMerger(tmp_path / "job", SEP)
    merger.add_chunk(ChunkResult(tmp_path / "single", 1, 1, markdown, single=True))
    merged = merger.finalize()
    assert len(merged.split(SEP)) == 1
    assert "above\n\n***\n\nbelow" in merged


def test_extra_model_page_is_markdown_too(tmp_path):
    """모델이 페이지를 하나 더 쪼개 내도 라벨·좌표가 본문에 남지 않는다."""
    raw = "<PAGE>" + block("text", "one") + "<PAGE>" + block("title<LEVEL2>", "Two") + block("text", "x")
    out = tmp_path / "chunk"
    markdown = save_results_multi(raw, [Image.new("RGB", (300, 400), "white")], str(out))
    merger = IncrementalMerger(tmp_path / "job", SEP)
    merger.add_chunk(ChunkResult(out, 1, 1, markdown))
    assert merger.finalize() == "one\n\n## Two\n\nx\n"


def recorded_chunks() -> list[Path]:
    return sorted(RECORDED.glob("*/candidate/**/raw_pages.json"))


@pytest.mark.parametrize("path", recorded_chunks(), ids=lambda p: "-".join(p.parts[-4:-1]))
def test_recorded_pages_get_headings_and_paragraphs(tmp_path, path):
    raws = json.loads(path.read_text(encoding="utf-8"))["pages"]
    image = Image.new("RGB", (300, 400), "white")
    markdown = save_results_multi(
        "".join("<PAGE>" + raw for raw in raws), [image] * len(raws), str(tmp_path),
    )
    assert json.loads((tmp_path / "raw_pages.json").read_text(encoding="utf-8"))["pages"] == raws
    pages = markdown.split("<PAGE>\n")[1:]
    for raw, page in zip(raws, pages, strict=True):
        blocks = [b for b in parse_page_blocks(raw) if b["type"] == "image" or b["content"]]
        titles = [b["content"] for b in blocks if b["type"] == "title"]
        assert titles and [m[1] for m in HEADING.findall(page)] == titles
        # 이어지는 목록 항목만 한 유닛이고 나머지는 블록마다 문단 하나다
        items = [b["content"].startswith("- ") and b["type"] == "text" for b in blocks]
        joined = sum(a and b for a, b in zip(items, items[1:]))
        assert len(split_markdown(page, SEP)) == len(blocks) - joined


# ── 본문 속 <…> ──

TAG_LIKE = [
    "<|im_start|>user hi<|im_end|>", "ends with <|endoftext|>.", "std::vector<vector<T>> v",
    "Map<K, V> and a < b > c", "<think> then </think> and <eos>", "Jane <jane@example.com>",
    "<|User|> <script>alert(1)</script>",
]


@pytest.mark.parametrize("mode", ["multi", "per_page"])
def test_tag_like_text_survives_everywhere_and_stays_escaped(client, monkeypatch, mode):
    job_id = run_job(
        client, monkeypatch, ["".join(block("text", text) for text in TAG_LIKE)], mode,
    )
    markdown = client.get(f"/api/jobs/{job_id}/markdown").text
    layout = json.loads((client.app.state.store.get(job_id).dir / "layout.json").read_text())
    assert markdown.strip().split("\n\n") == TAG_LIKE
    assert [b["content"] for b in layout[0]["blocks"]] == TAG_LIKE
    html = client.get(f"/api/jobs/{job_id}/html").text
    reader = client.get(f"/api/jobs/{job_id}/layout").text
    for text in TAG_LIKE:
        assert text in unescape(reader)
        # 메일 주소의 <…>는 CommonMark 자동 링크가 된다 — 주소는 그대로 보인다
        assert text in unescape(re.sub(r"</?a\b[^>]*>", "", html)) or (
            "@" in text and ">jane@example.com</a>" in html
        )
    for rendered in (html, reader):
        assert "<script" not in rendered and "<vector" not in rendered and "<think" not in rendered


def test_control_tags_are_still_removed_and_do_not_swallow_text(tmp_path):
    raw = (
        block("text", "The tag <|ref|> opens a label.") + block("text", "Next block.<|grounding|>")
        + "<|det|>broken"
    )
    markdown = page_markdown(tmp_path, raw)
    merger = IncrementalMerger(tmp_path / "job", SEP)
    merger.add_chunk(ChunkResult(tmp_path / "single", 1, 1, markdown, single=True))
    assert merger.finalize() == "The tag  opens a label.\n\nNext block.\nbroken\n"


# ── 오버레이 ──


@pytest.mark.parametrize("mode", ["multi", "per_page"])
def test_failed_overlay_write_keeps_the_text(client, monkeypatch, caplog, mode):
    real_save = Image.Image.save

    def save(self, fp, *args, **kwargs):
        if "result_with_boxes" in str(fp):
            Path(fp).write_bytes(b"\xff\xd8 cut")
            raise OSError(28, "No space left on device")
        return real_save(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", save)
    job_id = run_job(client, monkeypatch, [block("text", "Decoded text.")], mode)
    assert client.get(f"/api/jobs/{job_id}/markdown").text == "Decoded text.\n"
    assert client.get(f"/api/jobs/{job_id}").json()["warnings"] == []
    assert "박스 오버레이 저장 실패" in caplog.text
    assert not list((client.app.state.store.get(job_id).dir / "layout").iterdir())
