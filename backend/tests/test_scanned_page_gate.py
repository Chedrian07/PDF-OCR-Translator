"""대조할 원본 글자가 없는 페이지의 충실도 게이트 — 스캔본과 보이지 않는 OCR 레이어.

페이지는 글자를 이미지로 그린 스캔이다. 가짜 엔진은 multi에서 지정한 페이지의 본문을 통째로
또는 일부 잃고, single에서는 (기본적으로) 제대로 읽는다 — 청크 안에서 놓치는 모델의 결함이다.
"""

import io
import json
import random
import threading

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import app.pipeline.runner as runner_mod
from app.config import Settings
from app.engine.base import RepetitiveOutputError
from app.engine.fake import FakeEngine
from app.engine.region_rescue import RescueResult
from app.jobs import EventBroker, JobStore
from app.pipeline.fidelity import ink_coverage, page_fidelity_blocks
from app.pipeline.runner import execute_job

from test_fidelity_gate import PAGE_MARKER, client_view, run_job as run_text_job
from test_fidelity_gate import PageDroppingEngine

FAILED_MARK = "변환에 실패했습니다"
WIDTH, HEIGHT = 1240, 1754  # A4 150 DPI
LINES = 24
_WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november "
    "oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu"
).split()


def _line(page: int, index: int) -> str:
    rng = random.Random(page * 100 + index)
    return f"p{page} l{index} " + " ".join(rng.choice(_WORDS) for _ in range(9))


def _top(index: int) -> int:
    return 150 + index * 60


def _box(index: int) -> list[int]:
    return [
        int(110 / WIDTH * 999), int((_top(index) - 4) / HEIGHT * 999),
        int(1130 / WIDTH * 999), int((_top(index) + 34) / HEIGHT * 999),
    ]


def _page_image(page: int, *, dark: bool = False) -> Image.Image:
    ink, paper = ("white", "#202830") if dark else ("black", "white")
    image = Image.new("RGB", (WIDTH, HEIGHT), paper)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(24)
    draw.text((120, 60), f"Running header {page}", fill=ink, font=font)
    for i in range(LINES):
        draw.text((120, _top(i)), _line(page, i), fill=ink, font=font)
    draw.text((610, 1690), str(page), fill=ink, font=font)
    return image


def _scan_pdf(pages: int, *, layer=None, blank=(), under=False) -> bytes:
    """layer(page, index)는 그 줄에 얹을 숨은 글자 — under면 투명 글자 대신 이미지 아래에 깐다."""
    doc = pymupdf.open()
    for number in range(1, pages + 1):
        page = doc.new_page(width=595, height=842)

        def put(mode, number=number, page=page):
            for i in range(LINES):
                page.insert_text(
                    (120 * 595 / WIDTH, (_top(i) + 22) * 842 / HEIGHT), layer(number, i),
                    fontsize=9, render_mode=mode,
                )

        if layer is not None and under:
            put(0)
        image = Image.new("RGB", (WIDTH, HEIGHT), "white") if number in blank else _page_image(number)
        data = io.BytesIO()
        image.save(data, "PNG")
        page.insert_image(page.rect, stream=data.getvalue())
        if layer is not None and not under:
            put(3)
    out = doc.tobytes()
    doc.close()
    return out


def _garbage(page: int, index: int) -> str:
    rng = random.Random(page * 1000 + index)
    return "".join(rng.choice("bcdfghjklmnpqrstvwxz ") for _ in range(70))


class ScanEngine(FakeEngine):
    """keep[page]줄만 multi에 남긴다. single_keep은 단독 재처리의 줄 수(없으면 전부)."""

    def __init__(self, keep=None, *, single_keep=None, single_raises=(), loops=()):
        super().__init__(delay=0.0)
        self.keep, self.single_keep = dict(keep or {}), dict(single_keep or {})
        self.single_raises, self.loops = set(single_raises), set(loops)
        self.single_calls: list[int] = []

    @staticmethod
    def _page_of(path) -> int:
        return int(path.stem.rsplit("_", 1)[-1])

    def _output(self, page, lines):
        texts = [_line(page, i) for i in range(lines)]
        raw = "\n".join(
            f"<|det|>text {_box(i)}<|/det|>{text}" for i, text in enumerate(texts)
        )
        return "\n\n".join(texts), raw

    def run_multi(self, image_paths, out_dir, sink, cancel):
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        if self.loops:
            raise RepetitiveOutputError("모의 의미 반복")
        parts, raws = [], []
        for path in image_paths:
            page = self._page_of(path)
            md, raw = self._output(page, self.keep.get(page, LINES))
            sink.on_text(PAGE_MARKER + "\n" + raw)
            parts.append(md)
            raws.append(raw)
        self._write_raw_pages(out_dir, raws)
        return PAGE_MARKER + "\n" + f"\n{PAGE_MARKER}\n".join(parts)

    def run_single(self, image_path, out_dir, sink, cancel):
        page = self._page_of(image_path)
        self.single_calls.append(page)
        if page in self.single_raises:
            raise RuntimeError("모의 단독 재처리 실패")
        if page in self.loops:
            raise RepetitiveOutputError("모의 의미 반복")
        return self._write_single(page, self.single_keep.get(page, LINES), out_dir, sink)

    def _write_single(self, page, lines, out_dir, sink):
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        md, raw = self._output(page, lines)
        self._write_raw_pages(out_dir, [raw])
        sink.on_text(raw)
        return md


class RescuingScanEngine(ScanEngine):
    supports_region_rescue = True

    def run_single_rescue(
        self, model_image, page_image, out_dir, sink, cancel, on_region=None, line_text=None,
    ):
        md = self._write_single(self._page_of(page_image), LINES, out_dir, sink)
        return RescueResult(raw="", calls=3, markdown=md)


def _run(tmp_path, engine, pdf, *, pages_per_chunk=8, **overrides):
    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    job = store.create("scan.pdf", "multi", dpi=100)
    (job.dir / "source.pdf").write_bytes(pdf)
    events = []
    publish = broker.publish

    def record(job_id, event, data):
        events.append((event, dict(data)))
        publish(job_id, event, data)

    broker.publish = record
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data", preload_model=False,
        fake_delay=0.0, pages_per_chunk=pages_per_chunk, **overrides,
    )
    engine.load()
    execute_job(job, store, broker, engine, settings, threading.Event())
    assert job.status == "done", job.error
    assert not any("게이트가 실패" in w for w in job.warnings), job.warnings
    return job, events


def _pages(job) -> list[str]:
    return (job.dir / "result.md").read_text(encoding="utf-8").strip("\n").split("\n\n---\n\n")


def _complete(text: str, page: int) -> bool:
    return all(_line(page, i) in text for i in range(LINES))


def _scan_notice(pages: str) -> str:
    return (
        f"{pages}: 스캔처럼 이미지로 된 페이지라 원본 글자와 대조하지 못했습니다 — 빠진 글자 "
        "줄이 있는지만 이미지로 확인했습니다"
    )


def _assert_live_view_has_every_page(events, pages, complete):
    segments = client_view(events).split(PAGE_MARKER)
    assert len(segments) == pages + 1
    assert [_complete(s, n) for n, s in enumerate(segments[1:], 1)] == complete


# ── 글자 레이어가 없는 스캔 ──────────────────────────────────────────────────


def test_empty_and_half_lost_scan_pages_are_read_again(tmp_path):
    engine = ScanEngine({3: 0, 5: 6})
    job, events = _run(tmp_path, engine, _scan_pdf(8))

    assert engine.single_calls == [3, 5]
    assert all(_complete(text, n) for n, text in enumerate(_pages(job), 1))
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    assert [len(p["blocks"]) for p in layout] == [LINES] * 8
    assert job.warnings == []
    assert len(job.notices) == 3, job.notices
    assert job.notices[0] == "3페이지: 비어 있던 결과가 개선되어 단독 재처리 결과를 채택"
    assert job.notices[1].startswith("5페이지: 원본 이미지의 글자 줄이 결과에 들어간 비율이 ")
    assert job.notices[2] == _scan_notice("1–8페이지")
    _assert_live_view_has_every_page(events, 8, [True] * 8)


def test_complete_scan_pages_are_not_read_again(tmp_path):
    """모델이 머리글·쪽번호를 빼는 것은 유실이 아니다. 스캔 안내는 문서에 한 번만 남는다."""
    engine = ScanEngine()
    job, _events = _run(tmp_path, engine, _scan_pdf(6), pages_per_chunk=2)

    assert engine.single_calls == []
    assert job.warnings == [] and job.notices == [_scan_notice("1–6페이지")]


def test_a_scan_page_that_stays_incomplete_is_a_warning(tmp_path):
    engine = ScanEngine({2: 6, 3: 4}, single_keep={2: 6, 3: 10})
    job, events = _run(tmp_path, engine, _scan_pdf(4))

    assert engine.single_calls == [2, 3]
    assert len(job.warnings) == 2, job.warnings
    assert job.warnings[0].startswith("2페이지: 원본 이미지의 글자 줄 약 ")
    assert "개선되지 않아 원래 결과 유지" in job.warnings[0]
    assert job.warnings[1].startswith("3페이지: 단독 재처리 결과로 바꿨지만 원본 이미지의 글자 줄 약 ")
    assert _line(3, 9) in _pages(job)[2]  # 여전히 모자라도 나아진 쪽을 쓴다
    _assert_live_view_has_every_page(events, 4, [True, False, False, True])


def test_a_worse_reread_is_not_adopted(tmp_path):
    engine = ScanEngine({2: 8}, single_keep={2: 2})
    job, _events = _run(tmp_path, engine, _scan_pdf(3))

    assert engine.single_calls == [2]
    assert _line(2, 7) in _pages(job)[1]


def test_a_page_that_stays_empty_is_reported_once(tmp_path):
    engine = ScanEngine({2: 0}, single_keep={2: 0})
    job, events = _run(tmp_path, engine, _scan_pdf(3))

    assert engine.single_calls == [2]
    assert len(job.warnings) == 1 and "비어 있습니다" in job.warnings[0], job.warnings
    _assert_live_view_has_every_page(events, 3, [True, False, True])


def test_blank_scan_pages_cost_no_rereads(tmp_path):
    engine = ScanEngine({2: 0, 4: 0})
    job, _events = _run(tmp_path, engine, _scan_pdf(4, blank={2, 4}))

    assert engine.single_calls == []
    assert job.warnings == []


def test_scan_rereads_share_the_retry_budget(tmp_path):
    engine = ScanEngine({1: 8, 2: 8, 3: 4, 4: 0})  # 예산 2쪽: 빈 쪽, 그다음 많이 잃은 쪽
    job, _events = _run(tmp_path, engine, _scan_pdf(6))

    assert engine.single_calls == [3, 4]
    assert len(job.warnings) == 1, job.warnings
    assert job.warnings[0].startswith(
        "충실도 미달이지만 재처리 예산이 모자라 건너뛴 페이지: 1, 2 (차례로 글자 줄의 "
    )


def test_scan_rereads_of_every_chunk_share_one_budget(tmp_path):
    engine = ScanEngine(dict.fromkeys((1, 3, 5, 7), 8))  # 예산 2쪽, 청크마다 한 쪽
    job, _events = _run(tmp_path, engine, _scan_pdf(8), pages_per_chunk=2)

    assert engine.single_calls == [1, 3]
    assert len(job.warnings) == 1 and "건너뛴 페이지: 5, 7 (차례로 " in job.warnings[0], job.warnings


def test_more_text_without_the_missing_lines_is_not_adopted(tmp_path):
    """글자 수만 늘고 빠진 줄은 그대로인 결과로 바꾸지 않는다."""

    class Longer(ScanEngine):
        def _write_single(self, page, lines, out_dir, sink):
            text = _line(page, 0) + " made up words" * 80
            raw = f"<|det|>text {_box(0)}<|/det|>{text}"
            out_dir.mkdir(parents=True, exist_ok=True)
            self._write_raw_pages(out_dir, [raw])
            sink.on_text(raw)
            return text

    engine = Longer({2: 6})
    job, _events = _run(tmp_path, engine, _scan_pdf(3))

    assert engine.single_calls == [2]
    assert _line(2, 5) in _pages(job)[1] and "made up" not in _pages(job)[1]
    assert len(job.warnings) == 1 and "개선되지 않아 원래 결과 유지" in job.warnings[0]


def test_failed_scan_rereads_keep_the_page_and_the_live_view(tmp_path):
    engine = ScanEngine({2: 6}, single_raises={2})
    job, events = _run(tmp_path, engine, _scan_pdf(3))

    assert job.warnings == ["2페이지: 재처리 실패(RuntimeError) — 원래 결과 유지"]
    assert _line(2, 5) in _pages(job)[1]
    _assert_live_view_has_every_page(events, 3, [True, False, True])


def test_rereads_stop_when_three_scan_pages_do_not_improve(tmp_path):
    lost = {n: 6 for n in range(1, 7)}
    engine = ScanEngine(lost, single_keep=lost)
    job, _events = _run(
        tmp_path, engine, _scan_pdf(6), pages_per_chunk=3, ocr_fidelity_max_retry_ratio=1.0,
    )

    assert engine.single_calls == [1, 2, 3]
    assert len(job.warnings) == 4, job.warnings
    skipped = job.warnings[3]
    assert "다시 읽지 않은 페이지: 4, 5, 6 (차례로 글자 줄의 " in skipped
    assert not any("측정 한계" in m for m in job.warnings + job.notices)


def test_a_reread_with_unreadable_coordinates_is_not_adopted(tmp_path, monkeypatch):
    def broken(raw):
        raise ValueError("기형 grounding")

    monkeypatch.setattr(runner_mod, "parse_page_blocks", broken)
    engine = ScanEngine({2: 6})
    job, events = _run(tmp_path, engine, _scan_pdf(4))

    assert engine.single_calls == [2]
    assert len(job.warnings) == 1 and "개선되지 않아 원래 결과 유지" in job.warnings[0]
    _assert_live_view_has_every_page(events, 4, [True, False, True, True])


def test_a_disabled_gate_leaves_scans_alone(tmp_path):
    engine = ScanEngine({2: 6})
    job, _events = _run(tmp_path, engine, _scan_pdf(3), ocr_fidelity_threshold=0.0)
    assert engine.single_calls == [] and job.notices == []


def test_an_unreadable_page_image_is_not_judged(tmp_path, monkeypatch):
    def broken(path, blocks):
        path.write_bytes(b"broken")
        return ink_coverage(path, blocks)

    monkeypatch.setattr(runner_mod, "ink_coverage", broken)
    engine = ScanEngine({2: 6})
    job, _events = _run(tmp_path, engine, _scan_pdf(3))
    assert engine.single_calls == [] and job.warnings == []


# ── 보이지 않는 OCR 레이어 ───────────────────────────────────────────────────


@pytest.mark.parametrize("under", [False, True])
def test_a_wrong_hidden_layer_does_not_flag_correct_pages(tmp_path, under):
    engine = ScanEngine()
    job, _events = _run(tmp_path, engine, _scan_pdf(8, layer=_garbage, under=under))

    assert engine.single_calls == []
    assert job.warnings == [] and job.notices == [_scan_notice("1–8페이지")]


def test_a_wrong_hidden_layer_does_not_veto_a_rescued_page(tmp_path):
    engine = RescuingScanEngine(loops={2})
    job, _events = _run(tmp_path, engine, _scan_pdf(3, layer=_garbage))

    pages = _pages(job)
    assert FAILED_MARK not in "".join(pages) and _complete(pages[1], 2)
    assert job.warnings == []
    rescued = [n for n in job.notices if "영역을 나눠 다시 읽어 복구" in n]
    assert len(rescued) == 1 and "충실도" not in rescued[0]


@pytest.mark.parametrize("layer", [_garbage, _line])
def test_a_hidden_layer_still_helps_to_find_lost_pages(tmp_path, layer):
    """페이지 전체를 덮는 상자에 머리글만 남기면 이미지의 줄로는 유실이 보이지 않는다."""

    class HeaderOnly(ScanEngine):
        def _output(self, page, lines):
            if lines:
                return super()._output(page, lines)
            text = f"header {page}"
            return text, f"<|det|>text [10, 10, 990, 990]<|/det|>{text}"

    engine = HeaderOnly({3: 0})
    job, events = _run(tmp_path, engine, _scan_pdf(5, layer=layer))

    assert engine.single_calls == [3]
    assert _complete(_pages(job)[2], 3)
    assert job.warnings == []
    _assert_live_view_has_every_page(events, 5, [True] * 5)

    stuck = HeaderOnly({2: 0, 3: 0, 4: 0}, single_keep={2: 0, 3: 0, 4: 0})
    job, _events = _run(tmp_path / "stuck", stuck, _scan_pdf(5, layer=layer))
    assert len(stuck.single_calls) == 2 and job.warnings == []  # 품질을 모르는 근거로 경고하지 않는다


def _judged(doc, content):
    blocks = [{"type": "text", "content": content}]
    return page_fidelity_blocks(pymupdf, doc[0], blocks, 1)


def test_visible_text_layers_are_still_compared():
    text = " ".join(_line(1, i) for i in range(LINES))
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # 배경 이미지 위에 쓴 글자는 보이는 글자다
    data = io.BytesIO()
    Image.new("RGB", (60, 84), "#eeeedd").save(data, "PNG")
    page.insert_image(page.rect, stream=data.getvalue())
    page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=9)
    page.insert_text((50, 810), "short hidden note", fontsize=9, render_mode=3)
    doc = pymupdf.open("pdf", doc.tobytes())

    assert _judged(doc, text).score > 0.95
    assert _judged(doc, text[: len(text) // 3]).score < 0.5
    assert not _judged(doc, text).scanned


def _background_page(text, *, mode=0):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    data = io.BytesIO()
    _page_image(1).save(data, "PNG")
    page.insert_image(page.rect, stream=data.getvalue())
    page.insert_textbox(pymupdf.Rect(50, 50, 545, 200), text, fontsize=14, render_mode=mode)
    return pymupdf.open("pdf", doc.tobytes())


def test_slides_with_a_background_image_are_not_scans():
    """글자가 적어 대조하지 못해도 보이는 글자가 있으면 스캔이 아니다."""
    slide = "Quarterly review\nRevenue grew in every region\nCosts stayed flat"
    judged = _judged(_background_page(slide), slide)
    assert not judged.measurable and not judged.scanned
    # 짧은 숨은 글자나 스캔에 찍힌 꼬리말만 있으면 스캔이다
    assert _judged(_background_page(slide, mode=3), slide).scanned
    assert _judged(_background_page("Scanned page 12"), slide).scanned


# ── 글자 줄 검사 ─────────────────────────────────────────────────────────────


def _coverage(tmp_path, image, boxes):
    path = tmp_path / "page.png"
    image.save(path)
    return ink_coverage(path, [{"type": "text", "bbox": b, "content": "x"} for b in boxes])


@pytest.mark.parametrize("variant", ["plain", "dark", "skewed", "small"])
def test_lines_outside_the_blocks_are_found_on_any_paper(tmp_path, variant):
    image = _page_image(1, dark=variant == "dark")
    if variant == "skewed":
        image = image.rotate(1.0, Image.BICUBIC, fillcolor="white").filter(ImageFilter.GaussianBlur(1))
    if variant == "small":
        image = image.resize((WIDTH // 2, HEIGHT // 2), Image.LANCZOS)
    boxes = [[90, 70, 930, 960]]
    full = _coverage(tmp_path, image, boxes)
    assert full.has_ink and full.pieces > 150 and not full.poor

    half = _coverage(tmp_path, image, [[90, 70, 930, 500]])
    assert half.poor and 0.4 < half.covered < 0.6
    # 오른쪽 단만 잃어도 보인다
    assert _coverage(tmp_path, image, [[90, 70, 500, 960]]).poor


def test_missing_headers_and_footers_do_not_make_a_short_page_incomplete(tmp_path):
    """모델은 머리글·바닥글을 흔히 뺀다 — 본문이 몇 줄뿐인 페이지에서도 유실이 아니다."""
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(24)
    for y in (60, 1690, *(_top(i) for i in range(3))):
        draw.text((120, y), _line(1, y), fill="black", font=font)

    assert not _coverage(tmp_path, image, [_box(i) for i in range(3)]).poor
    assert _coverage(tmp_path, image, [_box(0)]).poor


def test_a_block_without_content_covers_nothing(tmp_path):
    path = tmp_path / "page.png"
    _page_image(1).save(path)
    whole = {"type": "text", "bbox": [0, 0, 999, 999]}
    assert ink_coverage(path, [{**whole, "content": ""}]).covered == 0.0
    assert ink_coverage(path, [{**whole, "type": "image"}]).covered == 1.0


def test_photos_rules_and_dirt_are_not_text_lines(tmp_path):
    rng = random.Random(7)
    photo = Image.effect_noise((WIDTH, HEIGHT), 90).filter(ImageFilter.GaussianBlur(6))
    photo = photo.point(lambda v: max(0, min(255, (v - 128) * 9 + 128)))
    grid = Image.new("L", (WIDTH, HEIGHT), 255)
    draw = ImageDraw.Draw(grid)
    for offset in range(100, HEIGHT, 45):
        draw.line((80, offset, WIDTH - 80, offset), fill=90, width=3)
        draw.line((offset, 80, offset, HEIGHT - 80), fill=90, width=3)
    dirty = Image.new("L", (WIDTH, HEIGHT), 250)
    draw = ImageDraw.Draw(dirty)
    draw.rectangle((0, 0, 40, HEIGHT), fill=30)  # 가장자리 그림자
    for _ in range(60):
        x, y = rng.randrange(WIDTH), rng.randrange(HEIGHT)
        draw.rectangle((x, y, x + 2, y + 2), fill=60)

    for image in (photo, grid, dirty):
        assert not _coverage(tmp_path, image, []).poor
    assert not _coverage(tmp_path, dirty, []).has_ink


def test_text_layer_documents_get_no_scan_notice(tmp_path):
    job, _events = run_text_job(tmp_path, PageDroppingEngine(), pages=3, pages_per_chunk=3)
    assert job.warnings == [] and job.notices == []
