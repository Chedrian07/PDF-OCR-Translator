"""잡 도중·잡 시작 전에 모델 서비스(SGLang)가 내려가는 경우 — 실제 HTTP로 검증한다.

가짜 SGLang 서버는 요청에 실린 페이지를 렌더 폭으로 알아보고 `page <n> body`로 답한다.
그래서 결과 문서에서 어느 페이지가 어디에 들어갔는지 그대로 대조할 수 있다.
"""

import base64
import hashlib
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

import pytest
from PIL import Image

import app.engine.sglang as sglang_mod
import app.pipeline.runner as runner_mod
from app.config import Settings
from app.engine.sglang import SGLangEngine
from app.jobs import EventBroker, JobStore, Worker
from app.pipeline.runner import execute_job

from test_fidelity_gate import client_view

FAILED_MARK = "이 페이지는 변환에 실패했습니다"
SEPARATOR = "\n\n---\n\n"
_BASE_WIDTH, _STEP = 200, 8


def _pdf(pages: int, text: str | None = None) -> bytes:
    """페이지마다 폭이 다른 PDF — 72 DPI 렌더의 폭으로 페이지 번호를 되찾는다."""
    import fitz

    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page(width=_BASE_WIDTH + _STEP * (i + 1), height=300)
        if text:
            page.insert_textbox(fitz.Rect(10, 10, 190, 290), text.format(n=i + 1), fontsize=8)
    data = doc.tobytes()
    doc.close()
    return data


def _page_text(page: int) -> str:
    return f"<PAGE><BLOCK>text[10, 10, 900, 200]<FORK>page {page} body"


class FakeSGLang:
    """behave(pages, single, handler)는 텍스트 델타 목록을 주거나, 직접 답했으면 None을 준다."""

    def __init__(self, behave=None):
        self.behave = behave or (lambda pages, single, handler: [_page_text(p) for p in pages])
        self.requests: list[list[int]] = []
        self.probes = 0
        self.down = threading.Event()        # 세워져 있으면 모든 요청에 503
        self.recover_after: int | None = None  # 이만큼 503으로 답한 뒤 스스로 돌아온다
        self.port = 0
        self.server = None
        fake = self
        revision = Settings().model_revision

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, body):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/ready":
                    fake.probes += 1
                    if fake.down.is_set() and fake.recover_after is not None:
                        fake.recover_after -= 1
                        if fake.recover_after < 0:
                            fake.recover_after = None
                            fake.down.clear()
                if fake.down.is_set():
                    return self.reply(503, {})
                self.reply(200, {
                    "/ready": {},
                    "/model_info": {
                        "model_path": "/x/models--baidu--Unlimited-OCR-2/snapshots/" + revision,
                    },
                    "/server_info": {
                        "version": "0.5.20.dev13+g75b9b06b02",
                        "grammar_backend": "none",
                        "disable_outlines_disk_cache": True,
                    },
                }[self.path])

            def event(self, payload):
                self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path != "/v1/chat/completions":
                    return self.reply(200, {})
                if fake.down.is_set():
                    return self.reply(503, {})
                pages = []
                for part in body["messages"][0]["content"]:
                    if part["type"] == "image_url":
                        data = part["image_url"]["url"].split(",", 1)[1]
                        with Image.open(BytesIO(base64.b64decode(data))) as image:
                            pages.append((image.width - _BASE_WIDTH) // _STEP)
                fake.requests.append(pages)
                deltas = fake.behave(pages, body["images_config"]["crop_mode"], self)
                if deltas is None:
                    return
                self.send_response(200)
                self.end_headers()
                try:
                    for text in deltas:
                        self.event({"choices": [{"index": 0, "delta": {"content": text}}]})
                    self.event({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                    self.event({"choices": [], "sglext": {"output_ids": [[128827, 5] * len(pages)]}})
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass  # 클라이언트가 스트림을 끊었다

        self.handler = Handler

    def crash(self, probes: int | None = None):
        """지금 요청을 답 없이 끊고 내려간다 — probes번 503으로 답한 뒤 돌아온다(None=안 돌아옴)."""
        self.recover_after = probes
        self.down.set()

    def start(self):
        class Server(ThreadingHTTPServer):
            daemon_threads = True

        self.server = Server(("127.0.0.1", self.port), self.handler)
        self.port = self.server.server_port
        threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True,
        ).start()

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


@pytest.fixture
def fake_service(monkeypatch):
    monkeypatch.setattr(sglang_mod, "MODEL_WAIT_POLL_S", 0.02, raising=False)
    monkeypatch.setattr(runner_mod, "_OUTAGE_SETTLE_S", 0.0, raising=False)
    started = []

    def make(behave=None):
        fake = FakeSGLang(behave)
        fake.start()
        started.append(fake)
        return fake

    yield make
    for fake in started:
        fake.stop()


def _settings(tmp_path, fake, **overrides):
    values = dict(
        engine="unlimited2", device="cuda", data_dir=tmp_path / "data", preload_model=False,
        sidecar_url=f"http://127.0.0.1:{fake.port}", pages_per_chunk=8,
        ocr_fidelity_threshold=0.0, sidecar_model_wait_s=20.0,
    )
    values.update(overrides)
    return Settings(**values)


def _run(tmp_path, fake, *, pages=40, text=None, pdf=None, cancel=None, on_event=None, mode="multi",
         **overrides):
    settings = _settings(tmp_path, fake, **overrides)
    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    publish = broker.publish
    events = []

    def record(job_id, event, data):
        events.append((event, dict(data)))
        if on_event is not None:
            on_event(event, data)
        publish(job_id, event, data)

    broker.publish = record
    job = store.create("doc.pdf", mode, dpi=72)
    (job.dir / "source.pdf").write_bytes(pdf or _pdf(pages, text))
    engine = SGLangEngine(settings)
    engine.load()
    execute_job(job, store, broker, engine, settings, cancel or threading.Event())
    return job, engine, events


def _segments(job) -> list[str]:
    return (job.dir / "result.md").read_text(encoding="utf-8").strip("\n").split(SEPARATOR)


def _notes(events) -> list[str]:
    return [d["note"] for e, d in events if e == "progress" and d.get("note")]


# ── 잡 도중의 중단 ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("mid_stream", [False, True])
def test_a_restart_during_a_job_loses_no_page(tmp_path, fake_service, mid_stream):
    """둘째 요청에서 끊기고 한동안 503 — 예전에는 남은 32쪽이 전부 자리표시자가 되고 done이었다."""
    def behave(pages, single, handler):
        if len(fake.requests) == 2:
            if mid_stream:
                handler.send_response(200)
                handler.send_header("Content-Length", "100000")
                handler.end_headers()
                for page in pages[:3]:
                    handler.event({"choices": [
                        {"index": 0, "delta": {"content": _page_text(page) + " partial"}},
                    ]})
            return fake.crash(probes=5)
        return [_page_text(p) for p in pages]

    fake = fake_service(behave)
    job, _engine, events = _run(tmp_path, fake)

    assert job.status == "done", job.error
    assert _segments(job) == [f"page {n} body" for n in range(1, 41)]
    assert job.warnings == []
    # 끊긴 청크만 한 번 더 보냈다
    assert [r[0] for r in fake.requests] == [1, 9, 9, 17, 25, 33]
    # 대기는 진행 문구로 보이고, 끝나면 사라진다
    assert any("모델 서비스" in note for note in _notes(events))
    assert "note" not in job.progress
    assert len([n for n in job.notices if "모델 서비스" in n]) == 1, job.notices
    # 끊긴 시도가 흘려보낸 출력은 라이브 뷰에도 남지 않는다
    live = client_view(events).split("<PAGE>")
    assert len(live) == 41 and "partial" not in "".join(live)


def test_a_service_that_never_returns_ends_the_job_and_keeps_the_finished_pages(
    tmp_path, fake_service,
):
    """상한 안에 못 돌아오면 남은 쪽을 자리표시자로 채우지 않고 오류로 끝낸다."""
    def behave(pages, single, handler):
        if len(fake.requests) == 2:
            return fake.crash()
        return [_page_text(p) for p in pages]

    fake = fake_service(behave)
    job, _engine, events = _run(tmp_path, fake, sidecar_model_wait_s=0.3)

    assert job.status == "error"
    assert "모델 서비스" in job.error and "8페이지까지" in job.error
    assert _segments(job) == [f"page {n} body" for n in range(1, 9)]
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    assert [p["page"] for p in layout] == list(range(1, 9))
    assert not any(FAILED_MARK in w for w in job.warnings)
    assert len(fake.requests) == 2  # 남은 쪽마다 상한을 다시 쓰지 않는다
    assert "note" not in job.progress
    assert events[-1] == ("error", {"message": job.error})


def test_a_page_that_always_takes_the_service_down_is_the_only_one_lost(tmp_path, fake_service):
    def behave(pages, single, handler):
        if 11 in pages:
            return fake.crash(probes=2)
        return [_page_text(p) for p in pages]

    fake = fake_service(behave)
    job, _engine, _events = _run(tmp_path, fake, pages=24)

    assert job.status == "done", job.error
    segments = _segments(job)
    assert FAILED_MARK in segments[10]
    assert [s for i, s in enumerate(segments) if i != 10] == [
        f"page {n} body" for n in range(1, 25) if n != 11
    ]
    # 청크 두 번, 그 페이지 단독 두 번 — 그 뒤로는 보내지 않는다
    assert [r for r in fake.requests if 11 in r] == [list(range(9, 17))] * 2 + [[11]] * 2
    assert len(job.warnings) == 1
    assert job.warnings[0].startswith("11페이지: 모델 서비스 장애로 플레이스홀더 삽입")


def test_neighbouring_pages_that_take_the_service_down_are_both_isolated(tmp_path, fake_service):
    """청크의 첫 두 쪽이 원인이면 청크·두 쪽이 연달아 실패한다 — 그래도 나머지는 변환한다.
    그 뒤의 한 쪽은 사이에 성공한 쪽이 있어 이어진 실패로 세지 않는다."""
    def behave(pages, single, handler):
        if {9, 10, 12} & set(pages):
            return fake.crash(probes=1)
        return [_page_text(p) for p in pages]

    fake = fake_service(behave)
    job, _engine, _events = _run(tmp_path, fake, pages=24)

    assert job.status == "done", job.error
    assert [FAILED_MARK in s for s in _segments(job)] == [n in (9, 10, 12) for n in range(1, 25)]


@pytest.mark.parametrize("mode, sent", [
    # 청크 두 번, 이어지는 세 쪽을 두 번씩
    ("multi", [1] + [9] * 4 + [10] * 2 + [11] * 2),
    ("per_page", list(range(1, 9)) + [9] * 2 + [10] * 2 + [11] * 2),
])
def test_a_service_that_dies_on_every_request_ends_the_job(tmp_path, fake_service, mode, sent):
    """요청마다 죽었다 살아나는 서비스 — 남은 쪽을 모두 자리표시자로 채우고 done이 되면 안 된다."""
    def behave(pages, single, handler):
        if pages[0] >= 9:
            return fake.crash(probes=1)
        return [_page_text(p) for p in pages]

    fake = fake_service(behave)
    job, _engine, events = _run(tmp_path, fake, mode=mode)

    assert job.status == "error"
    assert "요청을 처리할 때마다 중단돼" in job.error and "8페이지까지" in job.error
    assert [r[0] for r in fake.requests] == sent
    segments = _segments(job)
    assert segments[:8] == [f"page {n} body" for n in range(1, 9)]
    assert len(segments) == 10 and all(FAILED_MARK in s for s in segments[8:])
    assert not any("이어서 변환했습니다" in n for n in job.notices)
    assert events[-1] == ("error", {"message": job.error})


def test_a_service_that_says_ready_but_refuses_requests_does_not_cost_pages(
    tmp_path, fake_service, monkeypatch,
):
    """/ready는 200인데 생성만 503 — 페이지 탓이 아니므로 자리표시자로 넘기지 않는다."""
    monkeypatch.setattr(runner_mod, "_OUTAGE_SETTLE_S", 0.01)
    settles = []

    class Cancel(threading.Event):
        def wait(self, timeout=None):
            settles.append(timeout)
            return super().wait(timeout)

    def behave(pages, single, handler):
        if len(fake.requests) >= 2:
            return handler.reply(503, {})
        return [_page_text(p) for p in pages]

    fake = fake_service(behave)
    job, _engine, _events = _run(tmp_path, fake, cancel=Cancel())

    assert job.status == "error" and "모델 서비스" in job.error
    assert _segments(job) == [f"page {n} body" for n in range(1, 9)]
    # 다시 보내기 전에만 기다린다 — 마지막 시도 뒤에는 바로 끝낸다
    assert len(fake.requests) == 7
    assert settles == [0.01 * 2**i for i in range(5)]
    # 이어서 변환한 적이 없으니 그렇게 적지 않는다
    assert job.notices == []


@pytest.mark.parametrize("stuck", [False, True])
def test_cancel_during_the_wait_works_at_once(tmp_path, fake_service, monkeypatch, stuck):
    """stuck은 정지된 컨테이너의 이름 조회처럼 준비 확인 자체가 멈춘 경우다."""
    release = threading.Event()
    real_load = SGLangEngine.load

    def load(engine):
        if stuck and fake.down.is_set():
            release.wait(30)
        return real_load(engine)

    def behave(pages, single, handler):
        if len(fake.requests) == 2:
            return fake.crash()
        return [_page_text(p) for p in pages]

    monkeypatch.setattr(SGLangEngine, "load", load)
    fake = fake_service(behave)
    cancel, asked = threading.Event(), []

    def on_event(event, data):
        if event == "progress" and data.get("note") and not asked:
            asked.append(time.monotonic())
            threading.Timer(0.3, cancel.set).start()

    try:
        job, _engine, _events = _run(tmp_path, fake, cancel=cancel, on_event=on_event)
        assert time.monotonic() - asked[0] < 10  # 멈춘 확인(30초)도 대기 상한(20초)도 기다리지 않는다
    finally:
        release.set()
    assert job.status == "canceled"
    assert _segments(job) == [f"page {n} body" for n in range(1, 9)]
    assert "note" not in job.progress


def test_an_outage_in_the_last_fidelity_check_does_not_fail_a_converted_document(
    tmp_path, fake_service,
):
    """모든 쪽을 읽은 뒤의 재처리에서 서비스가 사라졌다 — 이미 병합한 결과로 정상 완료한다."""
    def behave(pages, single, handler):
        if single:
            return fake.crash()
        return [_page_text(p) for p in pages]

    fake = fake_service(behave)
    text = "\n".join(f"Sentence {{n}} number {i} of the source document." for i in range(12))
    job, _engine, _events = _run(
        tmp_path, fake, pages=4, text=text, ocr_fidelity_threshold=0.6, sidecar_model_wait_s=0.2,
    )

    assert job.status == "done", job.error
    assert _segments(job) == [f"page {n} body" for n in range(1, 5)]
    assert any("모델 서비스가 중단돼 다시 읽지 못했습니다" in w for w in job.warnings), job.warnings


def test_an_outage_inside_a_region_rescue_is_waited_out(tmp_path, fake_service):
    """영역 재처리 중에 끊기면 복구 뒤 그 페이지의 재처리를 처음부터 한 번 더 한다."""
    state = {"crashed": False}

    def behave(pages, single, handler):
        if len(fake.requests) <= 2:  # 청크와 그 페이지의 단독 읽기는 반복에 빠진다
            return [_page_text(pages[0])] + ["loop loop "] * 2000
        if not state["crashed"]:
            state["crashed"] = True
            return fake.crash(probes=2)
        return ["<PAGE><BLOCK>text[10, 10, 900, 990]<FORK>rescued body"]

    fake = fake_service(behave)
    job, _engine, _events = _run(tmp_path, fake, pages=1)

    assert job.status == "done", job.error
    assert _segments(job) == ["rescued body"]
    assert state["crashed"] and job.warnings == []


# ── 서버가 알린 오류 ─────────────────────────────────────────────────────────


def test_a_rejected_request_keeps_the_reason_and_does_not_look_like_an_outage(
    tmp_path, fake_service, caplog,
):
    """400은 그 요청의 실패다 — 사유를 남기고, 되돌아온 요청 내용은 남기지 않는다."""
    reason = "Input length 40000 exceeds the maximum allowed length"
    echoed = "QUJD" * 100

    def behave(pages, single, handler):
        if 3 in pages:
            return handler.reply(400, {"object": "error", "code": 400, "message": (
                f"{reason}\n[{{'type': 'x', 'input': 'data:image/png;base64,{echoed}'}}]"
            )})
        return [_page_text(p) for p in pages]

    fake = fake_service(behave)
    with caplog.at_level(logging.INFO):
        job, engine, events = _run(tmp_path, fake, pages=8, pages_per_chunk=4)

    assert job.status == "done", job.error
    assert [FAILED_MARK in s for s in _segments(job)] == [n == 3 for n in range(1, 9)]
    # 거부된 요청은 다시 보내지 않는다
    assert [r for r in fake.requests if 3 in r] == [[1, 2, 3, 4], [3]]
    assert engine.loaded and _notes(events) == []
    warning = next(w for w in job.warnings if w.startswith("3페이지"))
    assert "HTTP 400" in warning and reason in warning
    assert f"(HTTP 400): {reason}" in caplog.text
    assert "QUJD" not in caplog.text + "".join(job.warnings + job.notices)


def test_an_error_inside_the_stream_keeps_its_message(tmp_path, fake_service, caplog):
    def behave(pages, single, handler):
        handler.send_response(200)
        handler.end_headers()
        handler.event({"error": {"message": "CUDA out of memory in scheduler", "code": 500}})

    fake = fake_service(behave)
    job, engine, _events = _run(tmp_path, fake, pages=1)

    assert job.status == "error" and "CUDA out of memory in scheduler" in job.error
    assert "SGLang 오류 응답 (HTTP 500): CUDA out of memory in scheduler" in caplog.text
    assert engine.loaded


@pytest.mark.parametrize("body, expected", [
    (b"", ""),
    (b"plain\x00 text\nsecond line", "plain text second line"),
    (b'{"detail": "not allowed"}', "not allowed"),
    (b'{"error": "bare"}', "bare"),
    (b'{"message": "saw <PAGE><BLOCK>text[1,2,3,4]<FORK>secret"}', "saw"),
    (b"x " * 1000, ("x " * 150).strip()),
])
def test_server_messages_are_bounded_and_carry_no_document_text(body, expected):
    assert sglang_mod._server_message(body).strip() == expected


# ── 반복으로 끊긴 청크의 앞 페이지 ───────────────────────────────────────────

_LOOP = "and again and again, " * 20
_WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]


def _source(page: int, lines=range(20)) -> str:
    word = _WORDS[page - 1]
    return "\n".join(f"{word} sentence {i} about {word}{i}" for i in lines)


def _spoken(page: int, lines=range(20)) -> str:
    return "<PAGE><BLOCK>text[10, 10, 900, 900]<FORK>" + _source(page, lines)


def _worded_pdf(pages: int, text_layer: bool = True) -> bytes:
    """쪽마다 낱말이 다른 PDF. text_layer=False면 같은 문서의 스캔본이다."""
    import fitz

    if not text_layer:
        return _pdf(pages)
    doc = fitz.open()
    for page in range(1, pages + 1):
        doc.new_page(width=_BASE_WIDTH + _STEP * page, height=300).insert_textbox(
            fitz.Rect(10, 10, 200, 290), _source(page), fontsize=7,
        )
    data = doc.tobytes()
    doc.close()
    return data


def _looping(before, tail=(_LOOP,) * 200):
    """여러 쪽 요청은 before를 낸 뒤 반복에 빠지고, 한 쪽 요청은 제대로 읽는다."""
    def behave(pages, single, handler):
        return [_spoken(p) for p in pages] if single else [*before, *tail]

    return behave


def _assert_every_page_in_place(job, pages: int) -> None:
    """모든 쪽의 본문이 result.md와 layout.json의 제자리에 한 번씩만 있다."""
    assert job.status == "done", job.error
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    assert [p["page"] for p in layout] == list(range(1, pages + 1))
    segments = _segments(job)
    assert len(segments) == pages
    for index, word in enumerate(_WORDS[:pages]):
        for text in (segments[index], json.dumps(layout[index])):
            assert [text.count(f"about {word}{i}") >= 1 for i in range(20)] == [True] * 20, index
            assert not any(f"{other} sentence" in text for other in _WORDS if other != word), index
        assert segments[index].count(f"about {word}7") == 1


def test_a_loop_keeps_the_pages_that_were_already_complete(tmp_path, fake_service):
    figure = (
        "<PAGE><BLOCK>image[100, 100, 800, 800]<FORK>\n<BLOCK>text[10, 810, 900, 900]<FORK>"
        + _source(1)
    )
    fake = fake_service(_looping([figure] + [_spoken(p) for p in range(2, 9)]))
    job, _engine, events = _run(tmp_path, fake, pdf=_worded_pdf(8))

    assert fake.requests == [list(range(1, 9)), [8]]  # 예전에는 8쪽을 모두 다시 읽었다
    _assert_every_page_in_place(job, 8)
    # 남긴 페이지의 그림 크롭도 함께 남는다
    crop = _segments(job)[0].split("](", 1)[1].split(")", 1)[0]
    assert (job.dir / crop).is_file()
    assert any("앞 7쪽은 유지" in n for n in job.notices)
    assert job.warnings == []

    live = client_view(events).split("<PAGE>")
    assert len(live) == 9
    assert all(f"{word} sentence" in live[n] for n, word in enumerate(_WORDS, 1))


@pytest.mark.parametrize("before, first_reread", [
    pytest.param(
        [_spoken(1), _spoken(2), _spoken(3, range(10)), _spoken(3, range(10, 20)),
         *map(_spoken, (4, 5, 6))], 3, id="split-page",
    ),
    pytest.param(
        [_spoken(1), _spoken(2), _spoken(3) + "\n" + _source(4), *map(_spoken, (5, 6, 7, 8))],
        3, id="merged-pages",
    ),
    # 건너뛴 쪽의 본문이 바로 앞 쪽에 섞였을 수 있어 그 앞 쪽부터 읽는다
    pytest.param([*map(_spoken, (1, 2, 4, 5, 6))], 2, id="skipped-page"),
    # 뒤에서 쪼갠 쪽이 건너뛴 쪽의 자리를 메워 쪽 번호가 다시 맞는다
    pytest.param(
        [_spoken(1), _spoken(3), _spoken(4, range(10)), _spoken(4, range(10, 20)),
         _spoken(5), _spoken(6)], 1, id="skipped-then-split",
    ),
    pytest.param([_spoken(1), _spoken(2), _spoken(2), _spoken(3)], 2, id="repeated-page"),
    pytest.param([_spoken(1), "<PAGE>", _spoken(2), _spoken(3)], 1, id="empty-page"),
    pytest.param([_spoken(1).removeprefix("<PAGE>"), _spoken(2), _spoken(3)], 1,
                 id="no-first-marker"),
    pytest.param([_spoken(1), _spoken(2) + "1234567890 " * 600, _spoken(3)], 2,
                 id="may-be-capped"),
    pytest.param([_spoken(1), _spoken(2), _spoken(3) + _LOOP * 10 + _spoken(4)], 3,
                 id="next-page-in-the-same-delta"),
])
@pytest.mark.parametrize("text_layer", [True, False])
def test_a_loop_never_loses_or_moves_a_page(
    tmp_path, fake_service, before, first_reread, text_layer,
):
    """원본 본문과 제자리가 확인된 앞 쪽만 남긴다. 스캔본은 확인할 수 없어 모두 다시 읽는다."""
    fake = fake_service(_looping(before))
    job, _engine, _events = _run(tmp_path, fake, pdf=_worded_pdf(8, text_layer))

    _assert_every_page_in_place(job, 8)
    assert "1234567890" not in "".join(_segments(job))
    first = first_reread if text_layer else 1
    assert fake.requests == [list(range(1, 9))] + [[p] for p in range(first, 9)]


@pytest.mark.parametrize("text_layer, first_reread", [(True, 3), (False, 1)])
def test_a_character_limit_after_a_split_page_never_loses_or_moves_a_page(
    tmp_path, fake_service, text_layer, first_reread,
):
    """반복 없이 글자 수 상한에서 멈춘 출력도 같은 기준으로 앞 쪽을 남긴다."""
    before = [_spoken(1), _spoken(2), _spoken(3, range(10)), _spoken(3, range(10, 20)), _spoken(4)]
    varied = [hashlib.sha256(str(i).encode()).hexdigest() + "\n" for i in range(100)]
    fake = fake_service(_looping(before, varied))
    job, _engine, _events = _run(
        tmp_path, fake, pdf=_worded_pdf(8, text_layer), max_page_output_chars=3000,
    )

    assert any("문자 상한(3,000)" in n for n in job.notices), job.notices
    _assert_every_page_in_place(job, 8)
    assert fake.requests == [list(range(1, 9))] + [[p] for p in range(first_reread, 9)]


# ── 잡 시작 전 대기 ──────────────────────────────────────────────────────────


class _Queue:
    """실제 워커 스레드에 잡을 맡긴다."""

    def __init__(self, tmp_path, fake, **overrides):
        self.settings = _settings(tmp_path, fake, **overrides)
        self.store = JobStore(tmp_path / "jobs")
        self.engine = SGLangEngine(self.settings)
        self.load_state = {"error": None}
        self.cancel_events = {}
        self.worker = Worker(
            self.store, EventBroker(), self.engine, self.settings, self.cancel_events,
            load_state=self.load_state,
        )

    def submit(self, count):
        jobs = []
        for _ in range(count):
            job = self.store.create("doc.pdf", "multi", dpi=72)
            (job.dir / "source.pdf").write_bytes(_pdf(1))
            self.worker.submit(job)
            jobs.append(job)
        return jobs

    def close(self):
        self.worker.stop()
        for event in list(self.cancel_events.values()):
            event.set()
        self.worker.join(10)


@pytest.fixture
def worker_queue(tmp_path, monkeypatch):
    monkeypatch.setattr("app.jobs._FIRST_START_POLL_S", 0.02, raising=False)
    made = []

    def make(fake, **overrides):
        made.append(_Queue(tmp_path, fake, **overrides))
        return made[-1]

    yield make
    for item in made:
        item.close()


def _wait_for(predicate, what, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, what
        time.sleep(0.01)


def test_jobs_wait_past_the_limit_for_a_service_that_was_never_ready(
    fake_service, worker_queue,
):
    """첫 모델 다운로드는 상한보다 길 수 있다 — 잡은 대기열에 남고 health만 오류를 보인다."""
    fake = fake_service()
    fake.stop()
    q = worker_queue(fake, sidecar_model_wait_s=0.2)
    jobs = q.submit(3)
    q.worker.start()
    _wait_for(lambda: q.load_state["error"], "상한을 넘긴 미준비가 health에 드러나지 않는다")
    time.sleep(0.3)
    assert [j.status for j in jobs] == ["queued"] * 3
    assert jobs[0].progress["phase"] == "loading" and "계속 기다리는 중" in jobs[0].progress["note"]
    assert json.loads((jobs[0].dir / "meta.json").read_text(encoding="utf-8"))["status"] == "queued"

    fake.start()
    _wait_for(lambda: all(j.status == "done" for j in jobs), "준비된 뒤에도 잡이 돌지 않는다")
    assert q.load_state["error"] is None


def test_a_job_waiting_for_the_first_start_can_be_canceled(fake_service, worker_queue):
    fake = fake_service()
    fake.stop()
    q = worker_queue(fake, sidecar_model_wait_s=0.1)
    first, second = q.submit(2)
    q.worker.start()
    _wait_for(lambda: q.load_state["error"], "대기 상한을 넘기지 않았다")
    q.cancel_events[first.id].set()
    _wait_for(lambda: first.status == "canceled", "대기 중 취소가 듣지 않는다")
    assert second.status == "queued"


def test_queued_jobs_share_one_wait_when_the_service_went_away(fake_service, worker_queue):
    """준비된 적 있는 서비스가 상한 안에 안 돌아오면 밀린 잡은 상한 하나로 함께 끝난다."""
    fake = fake_service()
    q = worker_queue(fake, sidecar_model_wait_s=0.5)
    q.engine.load()
    fake.down.set()
    q.engine._mark_unavailable()
    jobs = q.submit(3)
    ended = {}
    finish = q.store.finish

    def record(job, *args, **kwargs):
        finish(job, *args, **kwargs)
        ended[job.id] = fake.probes

    q.store.finish = record
    q.worker.start()
    _wait_for(lambda: len(ended) == 3, "밀린 잡이 끝나지 않는다")
    assert [j.status for j in jobs] == ["error"] * 3
    assert all("모델 서비스가 돌아오지 않아" in j.error for j in jobs)
    # 첫 잡이 상한을 쓴 뒤의 잡은 한 번씩만 확인한다 — 예전에는 잡마다 상한을 다시 썼다
    first, second, third = (ended[j.id] for j in jobs)
    assert first > 1 and (second - first, third - second) == (1, 1)

    # 대기열이 빈 뒤에 올린 잡은 새 상한을 쓴다 — 돌아오는 중인 서비스를 기다릴 수 있다
    fake.recover_after = 5
    late, = q.submit(1)
    _wait_for(lambda: late.status in ("done", "error"), "나중에 올린 잡이 끝나지 않는다")
    assert late.status == "done", late.error
