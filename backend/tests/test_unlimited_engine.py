"""Torch v2 adapter: streaming, artifact contract, cancellation and output limits."""

import contextlib
import threading
from pathlib import Path

import pytest
from PIL import Image

from app.config import Settings
from app.engine.base import JobCanceled, NullSink, OutputLimitError
from app.engine.unlimited import UnlimitedEngine


class Tokenizer:
    eos_token_id = 1

    def decode(self, ids, **kwargs):
        return "Hello"


class Model:
    def __init__(self, finish="stop", cancel=None):
        self.finish = finish
        self.cancel = cancel
        self.kwargs = None

    def infer(self, tokenizer, **kwargs):
        self.kwargs = kwargs
        if self.cancel:
            self.cancel.set()
        if kwargs["should_stop"]():
            raise InterruptedError()
        kwargs["streamer"].on_finalized_text(
            "<PAGE><BLOCK>text[1,2,500,400]<FORK>Hello"
        )
        return {
            "text": "<PAGE><BLOCK>text[1,2,500,400]<FORK>Hello",
            "finish_reason": self.finish,
        }


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("device", ["cpu", "metal"])
def test_artifacts_and_device_pool(tmp_path, monkeypatch, single, device):
    import app.engine.unlimited as mod

    pools = []

    @contextlib.contextmanager
    def pool(enabled):
        pools.append(enabled)
        yield

    monkeypatch.setattr(mod, "autorelease_pool", pool)
    e = UnlimitedEngine(Settings(device=device))
    e._model = Model()
    e._tokenizer = Tokenizer()
    monkeypatch.setattr(e, "_release_device_cache", lambda: None)
    p = tmp_path / "p.png"
    Image.new("RGB", (100, 100)).save(p)
    out = tmp_path / "out"
    fn = e.run_single if single else e.run_multi
    text = fn(p if single else [p], out, NullSink(), threading.Event())
    assert "Hello" in text and "<BLOCK>" not in text
    assert (out / "raw_pages.json").is_file()
    assert "<|det|>" in (out / "raw_pages.json").read_text()
    assert pools == [device == "metal"]
    assert e._model.kwargs["prompt"] == "Multi page parsing."
    assert e._model.kwargs["crop_mode"] is single
    assert e.capabilities().runtime == "torch"


def test_length_cap_keeps_recoverable_multi_prefix(tmp_path, monkeypatch):
    e = UnlimitedEngine(Settings())
    e._model = Model("length")
    e._tokenizer = Tokenizer()
    monkeypatch.setattr(e, "_release_device_cache", lambda: None)
    p = tmp_path / "p.png"
    Image.new("RGB", (100, 100)).save(p)
    with pytest.raises(OutputLimitError) as err:
        e.run_multi([p], tmp_path / "out", NullSink(), threading.Event())
    assert "Hello" in err.value.partial_output


def test_cancel_is_never_returned_as_success(tmp_path, monkeypatch):
    cancel = threading.Event()
    e = UnlimitedEngine(Settings())
    e._model = Model(cancel=cancel)
    e._tokenizer = Tokenizer()
    released = []
    monkeypatch.setattr(e, "_release_device_cache", lambda: released.append(True))
    with pytest.raises(JobCanceled):
        e.run_multi([Path("unused.png")], tmp_path, NullSink(), cancel)
    assert released


@pytest.mark.parametrize("page", [1, 2, 3, None])
def test_forced_page_boundary_uses_generated_tokens_not_streamer_latency(tmp_path, page):
    from app.engine.page_budget import PageOutputLimit
    from app.vendor.unlimited_ocr2.modeling_unlimitedocr import _uocr_page_count_guard
    import torch

    guard = {"marker_cum": 0, "scanned": 0, "page_len": 0}
    ids = []
    for number in range(1, 4):
        ids.extend([7] + [3] * (4 if number == page else 3))
        _uocr_page_count_guard(torch.zeros(10), ids, 3, 7, 1, 4, guard)
    assert guard.get("capped_pages", []) == ([page] if page else [])

    class BufferedModel:
        def infer(self, tokenizer, **kwargs):
            # One late decoded frame for all pages, including any forced boundary.
            raw = "<PAGE>first<PAGE>second<PAGE>last"
            kwargs["streamer"].on_finalized_text(raw, stream_end=True)
            return {"text": raw, "finish_reason": "stop",
                    "token_ids": [128827 if t == 7 else t for t in ids]}

    engine = UnlimitedEngine(Settings(device="cpu", max_page_output_tokens=4))
    engine._tokenizer = Tokenizer()
    engine._model = BufferedModel()
    image = tmp_path / "test.png"
    Image.new("RGB", (40, 40)).save(image)
    args = ([image] * 3, tmp_path / "out", NullSink(), threading.Event())
    if page:
        with pytest.raises(PageOutputLimit) as error:
            engine.run_multi(*args)
        assert error.value.page == page
        assert error.value.partial_output.count("<PAGE>") == page
    else:
        assert "last" in engine.run_multi(*args)

# ── 영역 재처리(run_single_rescue) ───────────────────────────────────────────────
class CropModel:
    """answer(요청 번호)의 조각을 하나씩 내는 가짜 모델. 조각마다 가짜 시계가 step초 간다."""

    def __init__(self, clock, answer, step=1.0):
        self.clock, self.answer, self.step = clock, answer, step
        self.caps = []

    def infer(self, tokenizer, *, streamer, should_stop, max_page_tokens, **_):
        self.caps.append(max_page_tokens)
        pieces, finish = self.answer(len(self.caps))
        text = ""
        for piece in pieces:
            if should_stop():
                raise InterruptedError("OCR generation canceled")
            self.clock[0] += self.step
            text += piece
            streamer.on_finalized_text(piece)
        return {"text": text, "finish_reason": finish, "token_ids": [5]}


@pytest.fixture
def rescue(tmp_path, monkeypatch):
    """줄 20개짜리 페이지에서 run_single_rescue를 부르는 함수와 엔진·시계."""
    import app.engine.unlimited as mod
    from PIL import ImageDraw

    clock = [1000.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])
    page = Image.new("RGB", (1000, 1400), "white")
    draw = ImageDraw.Draw(page)
    for i in range(20):
        for x in range(80, 920, 12):
            draw.rectangle((x, 100 + i * 60, x + 6, 120 + i * 60), fill="black")
    path = tmp_path / "page.png"
    page.save(path)
    engine = UnlimitedEngine(Settings(device="cpu"))
    engine._tokenizer = Tokenizer()

    def run(answer, *, step=1.0, cancel=None, on_region=None):
        engine._model = CropModel(clock, answer, step)
        return engine.run_single_rescue(
            path, path, tmp_path / "out", NullSink(), cancel or threading.Event(),
            on_region=on_region,
        )

    run.engine, run.clock, run.out = engine, clock, tmp_path / "out"
    return run


def _lines(first, last):
    """페이지 전체 크롭에서 first~last번째 줄의 블록들."""
    def y(px):
        return int(px / 1400 * 999)
    return [
        f"<BLOCK>text[79, {y(100 + i * 60)}, 919, {y(120 + i * 60)}]<FORK>line{i}\n"
        for i in range(first, last)
    ]


def test_a_looping_page_keeps_its_finished_blocks_and_reads_on(rescue):
    def answer(call):
        if call == 1:
            return ["<PAGE>", *_lines(0, 6), *["and $X$ "] * 700], "stop"
        return [f"<PAGE><BLOCK>text[50, 100, 950, 900]<FORK>region {call}"], "stop"

    result = rescue(answer)
    assert result.calls == 3 and result.unreadable == 0
    for text in ("line0", "line4", "region 2", "region 3"):
        assert text in result.markdown
    assert (rescue.out / "raw_pages.json").is_file() and not (rescue.out / "regions").exists()
    page_cap = rescue.engine._settings.max_page_output_tokens
    assert rescue.engine._model.caps[0] == page_cap and rescue.engine._model.caps[1] == 768


@pytest.mark.parametrize("finish", ["page_limit", "length"])
def test_a_region_cut_at_its_limit_is_not_taken_as_complete(rescue, finish):
    def answer(call):
        if call == 1:
            return ["<PAGE><BLOCK>text[79, 70, 919, 900]<FORK>cut in the mid"], finish
        return [f"<PAGE><BLOCK>text[50, 100, 950, 900]<FORK>half {call}"], "stop"

    result = rescue(answer)
    assert "cut in the mid" not in result.markdown
    assert "half 2" in result.markdown and "half 3" in result.markdown


def test_the_time_budget_stops_inside_a_crop_and_keeps_what_was_read(rescue):
    from app.engine.region_rescue import UNREADABLE_REGION_TEXT

    # 줄 하나에 20초 — 240초 예산으로 다 읽지 못한다
    started = rescue.clock[0]
    result = rescue(lambda call: (["<PAGE>", *_lines(0, 20)], "stop"), step=20)
    assert "line0" in result.markdown and "line3" in result.markdown
    assert UNREADABLE_REGION_TEXT in result.markdown and result.unreadable > 0
    assert rescue.clock[0] - started <= 240 + 20


@pytest.mark.parametrize("page_seconds, budget", [(10, 240), (100, 500), (4000, 900)])
def test_the_rescue_budget_follows_the_time_of_the_failed_read(rescue, page_seconds, budget):
    rescue.engine._single_seconds = page_seconds
    started = rescue.clock[0]
    # 끝나지 않는 크롭 — 첫 크롭은 예산의 절반에서 멈춘다
    stops = []

    def answer(call):
        stops.append(rescue.clock[0] - started)
        return ["<PAGE>", *_lines(0, 2), *(f"word{i} " for i in range(5000))], "stop"

    rescue(answer)
    assert stops[1] == pytest.approx(budget / 2, abs=2)
    assert rescue.clock[0] - started == pytest.approx(budget, abs=5)


def test_the_failed_read_is_timed(rescue, tmp_path):
    from app.engine.base import RepetitiveOutputError

    rescue.engine._model = CropModel(rescue.clock, lambda _: (["and $X$ "] * 700, "stop"))
    with pytest.raises(RepetitiveOutputError):
        rescue.engine.run_single(tmp_path / "page.png", tmp_path / "x", NullSink(), threading.Event())
    assert rescue.engine._single_seconds > 300


def test_progress_is_reported_while_one_crop_is_being_read(rescue):
    seen = []
    rescue(
        lambda call: (["<PAGE><BLOCK>text[79, 70, 919, 900]<FORK>", *["word "] * 60], "stop"),
        on_region=lambda calls: seen.append((calls, rescue.clock[0])),
    )
    times = [1000.0] + [at for _, at in seen]
    assert {calls for calls, _ in seen} == {1}
    assert max(b - a for a, b in zip(times, times[1:])) <= 6


def test_cancel_stops_inside_a_crop(rescue):
    cancel = threading.Event()

    def on_region(_calls):
        cancel.set()

    with pytest.raises(JobCanceled):
        rescue(lambda call: (["word "] * 100, "stop"), cancel=cancel, on_region=on_region)
    assert rescue.clock[0] < 1010
    assert not (rescue.out / "regions").exists() and not (rescue.out / "result.md").exists()
