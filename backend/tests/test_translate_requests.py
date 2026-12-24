"""같은 글을 두 번 보내지 않기 — layout 블록과 Markdown 문단이 짝이면 요청은 하나다."""

import json
from dataclasses import replace

import pytest

from app.translate.engine import run_translation
from test_translate_engine import EchoClient, SEP, _marker, cfg, koreanize  # noqa: F401 — cfg는 픽스처

BODY = [
    "The controller moves containers between the ship and the yard.",
    "Each option changes how the controller reads the harbor map.",
    "The service reads these variables once when it starts.",
]
NOTICE = "The experiments were repeated several times with the same crane."


class Counting(EchoClient):
    """받은 원문을 적고, 같은 원문이라도 요청마다 다른 번역을 준다 — 문맥이 다르면 실제로도 그렇다."""

    def __init__(self):
        super().__init__()
        self.sources: list[str] = []

    def complete(self, system, user, *, max_tokens):
        src = _marker(user)
        if src is None:
            return ""
        with self._count_lock:
            self.sources.append(src)
            turn = chr(0xAC00 + 28 * len(self.sources))
        return "\n".join(f"{koreanize(line)}{turn}" if line else line for line in src.split("\n"))


def _write(job, md_pages, layout_pages) -> None:
    (job / "result.md").write_text(SEP.join(md_pages) + "\n", encoding="utf-8")
    (job / "layout.json").write_text(json.dumps([
        {"page": number, "width": 1000, "height": 1400, "blocks": [
            {"type": kind, "bbox": [0, i * 60, 999, i * 60 + 50], "content": text}
            for i, (kind, text) in enumerate(blocks)
        ]} for number, blocks in enumerate(layout_pages, 1)
    ], ensure_ascii=False), encoding="utf-8")


def _read(job) -> tuple[list[str], list[list[str]], dict]:
    layout = json.loads((job / "layout.ko.json").read_text(encoding="utf-8"))
    return (
        (job / "result.ko.md").read_text(encoding="utf-8").removesuffix("\n").split(SEP),
        [[b["content"] for b in page["blocks"]] for page in layout],
        json.loads((job / "translations/ko/report.json").read_text(encoding="utf-8")),
    )


@pytest.mark.parametrize("context", [True, False])
def test_a_repeated_paragraph_takes_the_translation_of_its_own_page(tmp_path, cfg, context):  # noqa: F811
    pages = [[body, NOTICE] for body in BODY]
    _write(tmp_path, ["\n\n".join(page) for page in pages], [[("text", t) for t in page] for page in pages])
    client = Counting()
    res = run_translation(tmp_path, "ko", replace(cfg, context=context, concurrency=1), client=client)
    markdown, layout, _report = _read(tmp_path)
    assert res.kept_original == []
    # 문맥을 싣지 않으면 세 쪽의 요청이 같아 하나로 끝난다. 전에는 6·4건이 아니라 9·5건이었다.
    assert len(client.sources) == (6 if context else 4)
    assert markdown == ["\n\n".join(page) for page in layout]
    assert len({page[1] for page in layout}) == (3 if context else 1)


def test_a_paragraph_repeated_on_one_page_is_not_sent_again_for_markdown(tmp_path, cfg):  # noqa: F811
    page = [NOTICE, BODY[0], NOTICE]
    _write(tmp_path, ["\n\n".join(page)], [[("text", t) for t in page]])
    client = Counting()
    run_translation(tmp_path, "ko", replace(cfg, context=True), client=client)
    [markdown], [layout], _report = _read(tmp_path)
    assert len(client.sources) == 3
    assert set(markdown.split("\n\n")) <= set(layout)


def test_a_failed_repetition_falls_back_to_its_own_request(tmp_path, cfg):  # noqa: F811
    """그 쪽의 블록이 번역에 실패했고 다른 쪽 번역이 서로 다르면 Markdown 문단을 따로 보낸다."""
    pages = [[body, NOTICE] for body in BODY]
    _write(tmp_path, ["\n\n".join(page) for page in pages], [[("text", t) for t in page] for page in pages])

    class SecondFails(Counting):
        def complete(self, system, user, *, max_tokens):
            if _marker(user) == NOTICE and BODY[1] in user and self.sources.count("failed") == 0:
                self.sources.append("failed")
                return NOTICE
            return super().complete(system, user, max_tokens=max_tokens)

    res = run_translation(tmp_path, "ko", replace(cfg, context=True, concurrency=1), client=SecondFails())
    markdown, layout, _report = _read(tmp_path)
    assert res.kept_original == ["lay:2:1"] and layout[1][1] == NOTICE
    assert NOTICE not in markdown[1]


@pytest.mark.parametrize(("block", "written", "expected"), [
    # OCR 후처리가 제목 블록을 Markdown으로 쓰는 세 꼴
    ("A Long Title That\nContinues Here", "# A Long Title That Continues Here", "# {0} {1}"),
    ("Energy and Mass\n\nAn Overview", "# Energy and Mass\n\nAn Overview", "# {0}\n\n{2}"),
    ("1.1 Programming in C #", "# 1.1 Programming in C \\#", "# {0}"),
])
def test_a_title_is_sent_once(tmp_path, cfg, block, written, expected):  # noqa: F811
    _write(tmp_path, [f"{written}\n\n{BODY[0]}"], [[("title", block), ("text", BODY[0])]])
    client = Counting()
    res = run_translation(tmp_path, "ko", cfg, client=client)
    [markdown], [layout], report = _read(tmp_path)
    assert sorted(client.sources) == sorted([block, BODY[0]]) and res.kept_original == []
    assert markdown == "\n\n".join([expected.format(*layout[0].split("\n")), layout[1]])
    assert report["total"] == 2


def test_a_translated_title_that_ends_with_a_hash_keeps_it(tmp_path, cfg):  # noqa: F811
    """제목 끝의 `#`은 Markdown에서 닫는 표시로 읽혀 사라진다."""
    _write(tmp_path, ["# The Language C \\#\n\n" + BODY[0]],
           [[("title", "The Language C #"), ("text", BODY[0])]])

    class Hash(EchoClient):
        def complete(self, system, user, *, max_tokens):
            src = _marker(user)
            return "언어 C #" if src and "Language" in src else super().complete(system, user, max_tokens=max_tokens)

    run_translation(tmp_path, "ko", cfg, client=Hash())
    [markdown], [layout], _report = _read(tmp_path)
    assert layout[0] == "언어 C #" and markdown.startswith("# 언어 C \\#\n\n")


def test_a_subtitle_the_model_merged_is_translated_separately(tmp_path, cfg):  # noqa: F811
    """빈 줄을 잃은 제목 번역은 제목과 부제로 가를 수 없다 — Markdown 쪽을 따로 보낸다."""
    _write(tmp_path, ["# Energy and Mass\n\nAn Overview\n\n" + BODY[0]],
           [[("title", "Energy and Mass\n\nAn Overview"), ("text", BODY[0])]])

    class Merged(EchoClient):
        def complete(self, system, user, *, max_tokens):
            return super().complete(system, user, max_tokens=max_tokens).replace("\n\n", " ")

    run_translation(tmp_path, "ko", cfg, client=Merged())
    [markdown], _layout, _report = _read(tmp_path)
    assert markdown.split("\n\n")[:2] == [f"# {koreanize('Energy and Mass')}", koreanize("An Overview")]
