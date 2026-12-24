"""같은 글을 두 번 보내지 않기 — layout 블록과 Markdown 문단이 짝이면 요청은 하나다."""

import json
import time
from dataclasses import replace

import pytest

from app.translate.engine import run_translation
from app.translate.types import TranslateAPIError, TranslateTimeout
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


# ── 응답이 없는 문단 하나 ────────────────────────────────────────────────────

STUCK = "This document describes every movement of the crane in detail."


class Hanging(Counting):
    """stuck이 든 요청은 모두 시간 초과로 끝난다. asked는 받은 모든 요청의 원문이다."""

    def __init__(self, *stuck):
        super().__init__()
        self.stuck, self.asked = stuck, []

    def complete(self, system, user, *, max_tokens):
        src = _marker(user)
        if src is not None:
            with self._count_lock:
                self.asked.append(src)
            if any(part in src for part in self.stuck):
                time.sleep(0.05)  # 기다린 끝의 시간 초과 — 메인 스레드가 멈출 틈
                raise TranslateTimeout("번역 API 응답 시간 초과 — 5초 동안 응답이 없었습니다")
        return super().complete(system, user, max_tokens=max_tokens)


@pytest.mark.parametrize("concurrency", [1, 2])
@pytest.mark.parametrize("separator", ["\n\n", "\n"], ids=["paragraphs", "one-paragraph-per-page"])
def test_one_hanging_paragraph_only_keeps_its_source(tmp_path, cfg, concurrency, separator):  # noqa: F811
    """같은 문단이 layout 블록과 Markdown 문단으로 이어서 나가 '연속 2개'로 세이고 작업이 실패했다."""
    page = [*BODY, STUCK]
    _write(tmp_path, [separator.join(page)], [[("text", t) for t in page]])
    client = Hanging(STUCK)
    res = run_translation(tmp_path, "ko", replace(cfg, concurrency=concurrency), client=client)
    [markdown], [layout], report = _read(tmp_path)
    assert res.status == "done" and report["kept_reasons"] == {"timeout": 1}
    assert res.kept_original == ["lay:1:3"] and res.total == 4
    # 응답이 없던 글을 Markdown 쪽으로 다시 보내지 않는다
    assert [src for src in client.asked if STUCK in src] == [STUCK]
    assert layout[3] == STUCK and markdown == separator.join(layout)

    # 다시 시도하면 그 문단만 보내고 두 산출물이 함께 채워진다
    healthy = Counting()
    again = run_translation(
        tmp_path, "ko", replace(cfg, concurrency=concurrency), client=healthy, retry_failed=True,
    )
    [markdown], [layout], _report = _read(tmp_path)
    assert healthy.sources == [STUCK] and again.kept_original == []
    assert markdown == separator.join(layout) and STUCK not in markdown


def test_a_hanging_paragraph_without_layout_counts_once(tmp_path, cfg):  # noqa: F811
    """문맥만 다른 같은 문단은 요청이 따로 나가도 한 문단이다."""
    (tmp_path / "result.md").write_text("\n\n".join([BODY[0], STUCK, "7", STUCK]) + "\n", encoding="utf-8")
    client = Hanging(STUCK)
    res = run_translation(tmp_path, "ko", replace(cfg, concurrency=1, context=True), client=client)
    assert res.status == "done" and len(res.kept_original) == 2
    assert client.asked.count(STUCK) == 2


@pytest.mark.parametrize("concurrency", [1, 2, 4])
def test_a_dead_provider_still_stops_the_run_early(tmp_path, cfg, concurrency):  # noqa: F811
    page = [BODY[0], *(f"Paragraph {word} explains one more part of the harbor." for word in (
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"))]
    _write(tmp_path, ["\n\n".join(page)], [[("text", t) for t in page]])
    client = Hanging("Paragraph")
    with pytest.raises(TranslateAPIError, match="응답하지 않습니다"):
        run_translation(tmp_path, "ko", replace(cfg, concurrency=concurrency), client=client)
    assert len(client.asked) < len(page)
    assert not (tmp_path / "result.ko.md").exists()


def test_a_cached_markdown_translation_replaces_a_hanging_block(tmp_path, cfg):  # noqa: F811
    """layout 없이 번역했던 문단은 짝 블록이 응답이 없어도 캐시된 번역을 쓴다 — 요청은 없다."""
    page = [BODY[0], STUCK]
    _write(tmp_path, ["\n\n".join(page)], [[("text", t) for t in page]])
    layout = (tmp_path / "layout.json").read_bytes()
    (tmp_path / "layout.json").unlink()
    run_translation(tmp_path, "ko", replace(cfg, concurrency=1), client=Counting())
    (tmp_path / "layout.json").write_bytes(layout)
    client = Hanging(STUCK)
    run_translation(tmp_path, "ko", replace(cfg, concurrency=1), client=client)
    [markdown], [blocks], _report = _read(tmp_path)
    assert client.asked.count(STUCK) == 1
    assert blocks[1] == STUCK and STUCK not in markdown


class Refusing(Counting):
    """layout 블록 하나만 원문을 되풀이한다 — 같은 글이 든 Markdown 유닛은 바르게 옮긴다."""

    def complete(self, system, user, *, max_tokens):
        reply = super().complete(system, user, max_tokens=max_tokens)
        return STUCK if _marker(user) == STUCK else reply


@pytest.mark.parametrize("hanging", [False, True])
def test_a_block_kept_for_another_reason_still_gets_its_markdown_request(tmp_path, cfg, hanging):  # noqa: F811
    """보내지 않는 것은 응답이 없던 블록의 유닛뿐이다 — 게이트가 거부한 블록은 2차로 번역한다."""
    page = [*BODY, STUCK]
    other = "The operator checks the schedule before every shift."
    units = ["\n".join(page), *([other] if hanging else [])]
    _write(tmp_path, ["\n\n".join(units)], [[("text", t) for t in (*page, *units[1:])]])
    client = Refusing()
    if hanging:
        client = type("Both", (Refusing, Hanging), {})(other)
    run_translation(tmp_path, "ko", replace(cfg, concurrency=1), client=client)
    [markdown], _layout, report = _read(tmp_path)
    assert client.sources.count("\n".join(page)) == 1
    assert STUCK not in markdown and report["kept_reasons"].get("timeout", 0) == int(hanging)
