"""영역 재처리를 잡 전체 경로로 확인한다 — 실제 엔진 + 가짜 모델 응답 + 텍스트 레이어 없는 스캔 PDF.

첫 쪽의 위 여섯 줄은 검정, 아래 여섯 줄은 파랑이라 가짜 모델이 받은 크롭의 색으로 위치를 안다.
둘째 쪽은 모두 파랑이다.
"""

import base64
import json
import threading
from io import BytesIO

import fitz
import httpx
import numpy as np
import pytest
from PIL import Image

from app.config import Settings
from app.engine.base import EngineError
from app.engine.sglang import SGLangEngine
from app.engine.unlimited import UnlimitedEngine
from app.jobs import EventBroker, JobStore
from app.pipeline.runner import execute_job

LOOP = "<PAGE><BLOCK>text[10, 10, 900, 100]<FORK>" + "and $X$ " * 700
RUNAWAY_HEADER = "<PAGE><BLOCK>text[" + "12, " * 2000
EMPTY = "<PAGE>"
RECOVERED = "영역을 나눠 다시 읽어 복구했습니다"
FAILED = "이 페이지는 변환에 실패했습니다"


def _block(text):
    return f"<PAGE><BLOCK>text[80, 80, 900, 900]<FORK>{text}"


def _colors(image):
    """크롭에 든 글자 색 — {"upper"}, {"lower"} 또는 둘 다."""
    pixels = np.asarray(image.convert("RGB").resize((200, 200))).astype(int)
    ink = pixels[pixels[..., 0] < 150]
    return {"lower" if blue else "upper" for blue in ink[:, 2] - ink[:, 0] > 40}


def _scan_pdf(pages, fontsize):
    out = fitz.open()
    for number in range(pages):
        source = fitz.open()
        page = source.new_page(width=595, height=842)
        for i in range(12):
            page.insert_text(
                (70, 90 + i * 56), f"Line {i} of the scanned page keeps its own words",
                fontsize=fontsize, color=(0, 0, 0) if i < 6 and number == 0 else (0, 0, 0.9),
            )
        scan = page.get_pixmap(dpi=150).tobytes("png")
        out.new_page(width=595, height=842).insert_image(fitz.Rect(0, 0, 595, 842), stream=scan)
    return out.tobytes()


def _run_scan_job(tmp_path, engine, settings, pages=1, fontsize=12):
    store = JobStore(tmp_path / "jobs")
    job = store.create("scan.pdf", "multi", dpi=100)
    (job.dir / "source.pdf").write_bytes(_scan_pdf(pages, fontsize))
    execute_job(job, store, EventBroker(), engine, settings, threading.Event())
    return job, (job.dir / "result.md").read_text(encoding="utf-8")


def _settings(tmp_path, **kwargs):
    return Settings(data_dir=tmp_path / "data", preload_model=False, **kwargs)


def _sglang(tmp_path, monkeypatch, answer):
    """HTTP 스트림으로 answer(크롭 색, 요청 번호)를 돌려주는 SGLang 엔진."""
    requests = []

    class Stream(httpx.AsyncByteStream):
        def __init__(self, text):
            self.text = text

        async def __aiter__(self):
            events = [
                {"choices": [{"delta": {"content": self.text[i:i + 9]}}]}
                for i in range(0, len(self.text), 9)
            ]
            events.append({"choices": [{"delta": {}, "finish_reason": "stop"}],
                           "sglext": {"output_ids": [[5] * 9]}})
            for event in events:
                yield b"data: " + json.dumps(event).encode() + b"\n\n"
            yield b"data: [DONE]\n\n"

    def handle(request):
        if request.url.path == "/abort_request":
            return httpx.Response(200)
        content = json.loads(request.content)["messages"][0]["content"]
        data = content[0]["image_url"]["url"].split(",", 1)[1]
        with Image.open(BytesIO(base64.b64decode(data))) as image:
            requests.append(_colors(image))
        return httpx.Response(200, stream=Stream(answer(requests[-1], len(requests))))

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(handle), **kw),
    )
    settings = _settings(tmp_path)
    engine = SGLangEngine(settings)
    monkeypatch.setattr(engine, "load", lambda: None)
    return engine, settings, requests


def test_an_upper_half_that_stays_empty_is_a_warning_with_its_original_image(tmp_path, monkeypatch):
    def answer(colors, _number):
        if len(colors) == 2:
            return LOOP
        return EMPTY if colors == {"upper"} else _block("LOWER HALF")

    engine, settings, _ = _sglang(tmp_path, monkeypatch, answer)
    job, markdown = _run_scan_job(tmp_path, engine, settings)
    assert job.status == "done"
    assert "LOWER HALF" in markdown and FAILED not in markdown
    assert "이 부분은 인식하지 못해 원본 이미지로 넣었습니다" in markdown
    assert markdown.index("![](") < markdown.index("LOWER HALF")
    assert any("1페이지" in w and "읽지 못한 6줄" in w for w in job.warnings)
    assert not any(RECOVERED in n for n in job.notices)


def test_a_failed_page_is_read_again_with_the_region_rescue(tmp_path, monkeypatch):
    """완료된 잡의 실패한 페이지만 다시 읽을 때도 반복 생성이면 영역 재처리까지 간다."""
    def answer(colors, _number):
        return LOOP if len(colors) == 2 else _block("UPPER" if colors == {"upper"} else "LOWER")

    engine, settings, requests = _sglang(tmp_path, monkeypatch, answer)
    store = JobStore(tmp_path / "jobs")
    job = store.create("scan.pdf", "per_page", dpi=100)
    (job.dir / "source.pdf").write_bytes(_scan_pdf(2, 12))
    run_single = engine.run_single

    def _broken(image, *args):
        if image.stem == "page_0001":
            raise EngineError("모의 추론 실패")
        return run_single(image, *args)

    with monkeypatch.context() as patch:
        patch.setattr(engine, "run_single", _broken)
        execute_job(job, store, EventBroker(), engine, settings, threading.Event())
    assert (job.status, job.failed_pages) == ("done", [1])
    second = (job.dir / "result.md").read_text(encoding="utf-8").split(settings.page_separator)[1]

    requests.clear()
    store.mark_resubmitted(job)
    execute_job(job, store, EventBroker(), engine, settings, threading.Event())
    pages = (job.dir / "result.md").read_text(encoding="utf-8").split(settings.page_separator)
    assert (job.status, job.failed_pages, job.warnings) == ("done", [], [])
    assert "UPPER" in pages[0] and "LOWER" in pages[0] and FAILED not in pages[0]
    assert pages[1] == second and len(requests) > 1
    assert [n for n in job.notices if n.startswith("1페이지") and RECOVERED in n]


def test_a_half_read_page_keeps_its_text_whatever_the_font_size(tmp_path, monkeypatch):
    """글자가 커서 못 읽은 줄이 높아도 읽은 절반을 버리지 않는다 — 복구됐다고 하지도 않는다."""
    def answer(colors, _number):
        if len(colors) == 2:
            return LOOP
        return EMPTY if colors == {"upper"} else _block("BLUE TEXT")

    engine, settings, _ = _sglang(tmp_path, monkeypatch, answer)
    job, markdown = _run_scan_job(tmp_path, engine, settings, pages=2, fontsize=16)
    assert job.status == "done" and FAILED not in markdown and markdown.count("BLUE TEXT") == 2
    assert markdown.index("![](") < markdown.index("BLUE TEXT")
    assert any(
        w.startswith("1페이지") and "일부만 복구했습니다 — 끝내 읽지 못한 6줄은" in w for w in job.warnings
    )
    assert not any(RECOVERED in text for text in [*job.notices, *job.warnings])


def test_an_upper_half_that_is_read_on_the_second_cut_is_complete(tmp_path, monkeypatch):
    uppers = []

    def answer(colors, _number):
        if len(colors) == 2:
            return LOOP
        if colors == {"lower"}:
            return _block("LOWER HALF")
        uppers.append(1)
        return EMPTY if len(uppers) == 1 else _block(f"UPPER PART {len(uppers) - 1}")

    engine, settings, _ = _sglang(tmp_path, monkeypatch, answer)
    job, markdown = _run_scan_job(tmp_path, engine, settings)
    order = [markdown.index(t) for t in ("UPPER PART 1", "UPPER PART 2", "LOWER HALF")]
    assert order == sorted(order) and job.warnings == []


def test_header_less_text_of_a_region_is_kept(tmp_path, monkeypatch):
    def answer(colors, _number):
        if len(colors) == 2:
            return LOOP
        return "<PAGE>UPPER WITHOUT HEADER" if colors == {"upper"} else _block("LOWER HALF")

    engine, settings, _ = _sglang(tmp_path, monkeypatch, answer)
    job, markdown = _run_scan_job(tmp_path, engine, settings)
    assert "UPPER WITHOUT HEADER" in markdown and "LOWER HALF" in markdown
    assert job.warnings == []


def test_a_loop_inside_a_block_header_reaches_the_region_rescue(tmp_path, monkeypatch):
    def answer(colors, _number):
        return RUNAWAY_HEADER if len(colors) == 2 else _block(f"{min(colors)} half")

    engine, settings, _ = _sglang(tmp_path, monkeypatch, answer)
    job, markdown = _run_scan_job(tmp_path, engine, settings)
    assert "upper half" in markdown and "lower half" in markdown and FAILED not in markdown
    assert not any("SGLang" in w for w in job.warnings)
    assert any(RECOVERED in n for n in job.notices)


class TorchModel:
    """vendor infer()와 같은 규약의 가짜 모델 — 조각마다 스트리머에 내고 중단 신호를 본다."""

    def __init__(self, answer):
        self.answer = answer
        self.requests = []

    def infer(self, tokenizer, *, image_file, streamer, should_stop, max_page_tokens, **_):
        with Image.open(image_file[0]) as image:
            colors = _colors(image)
        self.requests.append((colors, max_page_tokens))
        text = self.answer(colors, len(self.requests))
        for i in range(0, len(text), 9):
            if should_stop():
                raise InterruptedError("OCR generation canceled")
            streamer.on_finalized_text(text[i:i + 9])
        streamer.on_finalized_text("", stream_end=True)
        return {"text": text, "finish_reason": "stop", "token_ids": [5] * 9}


class Tokenizer:
    eos_token_id = 1


@pytest.mark.parametrize("looping", [LOOP, RUNAWAY_HEADER], ids=["text", "header"])
def test_the_cpu_engine_rescues_a_looping_page(tmp_path, looping):
    settings = _settings(tmp_path, device="cpu")
    engine = UnlimitedEngine(settings)
    engine._tokenizer = Tokenizer()
    engine._model = TorchModel(
        lambda colors, _: looping if len(colors) == 2 else _block(f"{min(colors)} half")
    )
    job, markdown = _run_scan_job(tmp_path, engine, settings)
    assert job.status == "done" and FAILED not in markdown
    assert markdown.index("upper half") < markdown.index("lower half")
    assert job.warnings == [] and any(RECOVERED in n for n in job.notices)
    # 영역마다 높이에 비례한 상한 — 전체 페이지는 페이지 상한
    page_cap = settings.max_page_output_tokens
    assert [cap for colors, cap in engine._model.requests if len(colors) == 2] == [page_cap] * 3
    assert all(cap < page_cap for colors, cap in engine._model.requests if len(colors) == 1)
