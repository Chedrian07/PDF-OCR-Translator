"""정상 종료(SIGTERM·Ctrl+C·리로드)와 사용자 취소를 구분한다.

종료는 실행 중인 일을 멈추려고 사용자 취소와 같은 이벤트를 세운다. 그래도 사용자가 취소하지
않은 작업이 '사용자에 의해 취소되었습니다'로 남거나, 모델을 기다리느라 아직 시작하지 않은
작업이 대기열에서 사라지면 안 된다. 앞부분은 실제 uvicorn 프로세스에 신호를 보내 확인한다.
"""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from conftest import make_pdf_bytes, wait_done
from fastapi.testclient import TestClient

from app.engine.base import JobCanceled
from app.engine.fake import FakeEngine
from app.main import create_app

USER_CANCELED = "사용자에 의해 취소되었습니다"
INTERRUPTED = "서버 재시작으로 중단되었습니다"
TRANSLATION_INTERRUPTED = "서버가 재시작되어 번역이 중단되었습니다 — 다시 실행하세요"
_TIMEOUT_S = 90.0

_SERVER = r'''
import sys, time
from pathlib import Path

import uvicorn

from app.config import Settings
from app.engine.base import JobCanceled
from app.engine.fake import FakeEngine
from app.main import create_app

data_dir, port, mode = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]


def _wait_for_model(self, cancel, on_wait=None):
    """SGLang 엔진의 준비 대기와 같은 계약 — 취소될 때까지 기다린다."""
    on_wait("모델 준비 대기")
    cancel.wait()
    time.sleep(0.5)  # 취소를 알아차리기 전에 종료 절차가 겹치게 한다
    raise JobCanceled()


if mode == "loading":
    FakeEngine.wait_until_ready = _wait_for_model
uvicorn.run(create_app(Settings(
    engine="fake", device="cpu", data_dir=data_dir, preload_model=False,
    fake_delay=0.3 if mode == "slow" else 0.0, frontend_dir=data_dir / "no-frontend",
)), host="127.0.0.1", port=port, log_level="warning")
'''


@contextmanager
def _server(data_dir: Path, mode: str):
    """실제 서버 프로세스 — 블록이 끝나면(그 안에서 끝내지 않았다면) 강제로 정리한다."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {**os.environ, "DISABLE_DOTENV": "1", "PDF_WORKER_MODE": "inline"}
    log = data_dir.parent / f"server-{port}.log"
    with log.open("wb") as output:
        proc = subprocess.Popen(
            [sys.executable, "-c", _SERVER, str(data_dir), str(port), mode],
            cwd=Path(__file__).resolve().parents[1], env=env, stdout=output, stderr=output,
        )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
            def _up():
                assert proc.poll() is None, log.read_text(errors="replace")[-3000:]
                try:
                    return client.get("/api/health").status_code == 200
                except httpx.TransportError:
                    return False

            _until(_up)
            yield client, proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(30)


def _until(check):
    deadline = time.monotonic() + _TIMEOUT_S
    while time.monotonic() < deadline:
        if value := check():
            return value
        time.sleep(0.05)
    raise AssertionError("시간 안에 조건이 채워지지 않았다")


def _stop(client: httpx.Client, proc: subprocess.Popen, signum: int = signal.SIGTERM) -> None:
    client.close()  # 열린 연결이 종료를 기다리게 하지 않는다
    proc.send_signal(signum)
    proc.wait(_TIMEOUT_S)


def _upload(client, name: str = "a.pdf", pages: int = 1) -> str:
    response = client.post("/api/jobs", files={
        "file": (name, make_pdf_bytes(pages=pages, with_image=False), "application/pdf"),
    })
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def _job(client, jid: str) -> dict:
    return client.get(f"/api/jobs/{jid}").json()


def _finished(client, jid: str) -> dict:
    return _until(lambda: (body := _job(client, jid))["status"] in ("done", "error", "canceled") and body)


@pytest.mark.skipif(os.name != "posix", reason="POSIX 신호")
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_job_waiting_for_the_model_runs_after_a_graceful_restart(tmp_path, signum):
    data = tmp_path / "data"
    with _server(data, "loading") as (client, proc):
        first = _upload(client, "first.pdf")
        _until(lambda: _job(client, first)["progress"]["phase"] == "loading")
        second = _upload(client, "second.pdf")
        metas = [data / "jobs" / jid / "meta.json" for jid in (first, second)]
        before = [meta.read_bytes() for meta in metas]
        _stop(client, proc, signum)
    assert [meta.read_bytes() for meta in metas] == before

    with _server(data, "fast") as (client, _proc):
        bodies = [_finished(client, jid) for jid in (first, second)]
    assert [(body["status"], body["error"]) for body in bodies] == [("done", None)] * 2


@pytest.mark.skipif(os.name != "posix", reason="POSIX 신호")
def test_sigterm_during_a_run_is_recorded_as_interrupted_by_the_restart(tmp_path):
    data = tmp_path / "data"
    with _server(data, "slow") as (client, proc):
        jid = _upload(client, pages=40)
        _until(lambda: _job(client, jid)["status"] == "running")
        _stop(client, proc)
    with _server(data, "fast") as (client, _proc):
        body = _finished(client, jid)
    assert (body["status"], body["error"]) == ("error", INTERRUPTED)


@pytest.mark.skipif(os.name != "posix", reason="POSIX 신호")
def test_user_cancel_stays_a_user_cancel_when_the_server_stops_right_after(tmp_path):
    data = tmp_path / "data"
    with _server(data, "loading") as (client, proc):
        jid = _upload(client)
        _until(lambda: _job(client, jid)["progress"]["phase"] == "loading")
        assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "canceling"
        _stop(client, proc)
    with _server(data, "fast") as (client, _proc):
        body = _job(client, jid)
    assert (body["status"], body["error"]) == ("canceled", USER_CANCELED)


# ── 종료가 끝난 자리의 기록 ────────────────────────────────────────────────


def _meta(settings, jid: str) -> dict:
    return json.loads((settings.jobs_dir / jid / "meta.json").read_text(encoding="utf-8"))


def test_running_job_stores_the_restart_reason_and_tells_its_subscribers(settings):
    settings.fake_delay = 0.2
    app = create_app(settings)
    with TestClient(app) as client:
        jid = _upload(client, pages=40)
        _until(lambda: _job(client, jid)["status"] == "running")
        events = app.state.broker.subscribe(jid)
    meta = _meta(settings, jid)
    assert (meta["status"], meta["error"]) == ("error", INTERRUPTED)
    assert meta["finished_at"]
    last = [events.get_nowait() for _ in range(events.qsize())][-1]
    assert last == ("error", {"message": INTERRUPTED, "canceled": False})


def test_failure_caused_by_the_shutdown_is_not_blamed_on_the_document(settings, monkeypatch):
    """Ctrl+C나 systemd는 PDF 워커 프로세스에도 신호를 보낸다. 앱이 취소를 전하기 전에 워커가
    먼저 죽으면 작업이 '손상된 PDF' 오류로 남았다."""
    import app.pipeline.runner as runner

    entered, release = threading.Event(), threading.Event()

    def _killed(*_args, **_kwargs):
        entered.set()
        assert release.wait(_TIMEOUT_S)
        raise RuntimeError("PDF를 열 수 없습니다")

    monkeypatch.setattr(runner, "render_pdf_pages", _killed)
    app = create_app(settings)
    with TestClient(app) as client:
        jid = _upload(client)
        assert entered.wait(_TIMEOUT_S)
        app.state.shutdown.requested = True  # 신호 처리기가 세운다 — lifespan 종료는 아직이다
        release.set()
        body = _finished(client, jid)
    assert (body["status"], body["error"]) == ("error", INTERRUPTED)


def _hold_model_wait(app, monkeypatch, finish):
    """모델 대기를 붙잡아 두고, 취소 신호 뒤 finish()의 결과로 끝낸다."""
    entered, release = threading.Event(), threading.Event()

    def _wait(cancel, on_wait=None):
        entered.set()
        assert cancel.wait(_TIMEOUT_S)
        assert release.wait(_TIMEOUT_S)
        finish()

    monkeypatch.setattr(app.state.engine, "wait_until_ready", _wait)
    return entered, release


def _stop_worker(app) -> None:
    """lifespan 종료가 워커를 멈추는 순서 그대로."""
    app.state.worker.stop()
    app.state.worker.interrupt()


def _raise(exc):
    raise exc


@pytest.mark.parametrize("finish", [
    lambda: _raise(JobCanceled()),
    lambda: _raise(RuntimeError("종료 중 연결이 끊겼습니다")),
    lambda: None,
], ids=["canceled", "failed", "ready"])
def test_shutdown_keeps_a_waiting_job_queued_however_the_wait_ends(settings, monkeypatch, finish):
    """종료와 겹쳐 준비가 끝나거나 실패해도 시작하지 않은 작업은 대기열에 남는다."""
    app = create_app(settings)
    entered, release = _hold_model_wait(app, monkeypatch, finish)
    release.set()
    with TestClient(app) as client:
        jid = _upload(client)
        assert entered.wait(_TIMEOUT_S)
        before = _meta(settings, jid)
    assert _meta(settings, jid) == before
    assert before["status"] == "queued"
    with TestClient(create_app(settings)) as client:
        assert wait_done(client, jid, timeout=_TIMEOUT_S)["status"] == "done"


def test_user_cancel_during_shutdown_wins_over_the_restart_reason(settings, monkeypatch):
    app = create_app(settings)
    entered, release = _hold_model_wait(app, monkeypatch, lambda: _raise(JobCanceled()))
    with TestClient(app) as client:
        jid = _upload(client)
        assert entered.wait(_TIMEOUT_S)
        _stop_worker(app)
        assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "canceling"
        release.set()
    meta = _meta(settings, jid)
    assert (meta["status"], meta["error"]) == ("canceled", USER_CANCELED)


def test_user_cancel_is_kept_when_the_model_gets_ready_at_the_same_moment(settings, monkeypatch):
    """취소 요청이 사유를 남기고 이벤트를 세우기 직전에 워커가 종료를 확인해도 취소가 이긴다."""
    settings.fake_delay = 0.2
    app = create_app(settings)
    store = app.state.store
    entered, ready = threading.Event(), threading.Event()

    def _wait(cancel, on_wait=None):
        entered.set()
        assert ready.wait(_TIMEOUT_S)

    try_cancel_queued = store.try_cancel_queued

    def _overtaken(job, message):
        canceled = try_cancel_queued(job, message)
        ready.set()
        _until(lambda: job.status == "running" or not job.claimed)
        return canceled

    monkeypatch.setattr(app.state.engine, "wait_until_ready", _wait)
    monkeypatch.setattr(store, "try_cancel_queued", _overtaken)
    with TestClient(app) as client:
        jid = _upload(client, pages=40)
        assert entered.wait(_TIMEOUT_S)
        app.state.shutdown.requested = True  # 신호를 받았고 남은 요청을 처리하는 중이다
        assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "canceling"
    meta = _meta(settings, jid)
    assert (meta["status"], meta["error"]) == ("canceled", USER_CANCELED)


def test_job_picked_up_at_the_moment_of_the_shutdown_stays_queued(settings, monkeypatch):
    app = create_app(settings)
    store, claimed = app.state.store, threading.Event()
    claim, before = store.claim, []

    def _claim(job):
        result = claim(job)
        before.append(_meta(settings, job.id))
        _stop_worker(app)
        claimed.set()
        return result

    monkeypatch.setattr(store, "claim", _claim)
    with TestClient(app) as client:
        jid = _upload(client)
        assert claimed.wait(_TIMEOUT_S)
    assert [_meta(settings, jid)] == before
    assert before[0]["status"] == "queued"
    with TestClient(create_app(settings)) as client:
        assert wait_done(client, jid, timeout=_TIMEOUT_S)["status"] == "done"


def test_job_that_completes_while_the_server_stops_stays_done(settings, monkeypatch):
    app = create_app(settings)
    store = app.state.store
    finish = store.finish

    def _finish(job, status, error=None):
        _stop_worker(app)
        finish(job, status, error)

    monkeypatch.setattr(store, "finish", _finish)
    with TestClient(app) as client:
        jid = _upload(client)
        body = _finished(client, jid)
    assert (body["status"], body["error"]) == ("done", None)
    assert _meta(settings, jid)["status"] == "done"


def test_user_cancel_after_the_worker_let_go_is_stored(settings, monkeypatch):
    """종료로 워커가 놓은 대기 작업도 남은 요청의 취소를 받아 다음 시작에서 돌지 않는다."""
    app = create_app(settings)
    entered, release = _hold_model_wait(app, monkeypatch, lambda: _raise(JobCanceled()))
    release.set()
    with TestClient(app) as client:
        jid = _upload(client)
        assert entered.wait(_TIMEOUT_S)
        _stop_worker(app)
        app.state.worker.join(_TIMEOUT_S)
        assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "canceled"
    meta = _meta(settings, jid)
    assert (meta["status"], meta["error"]) == ("canceled", USER_CANCELED)


# ── 번역 ───────────────────────────────────────────────────────────────


class _StalledClient:
    """취소될 때까지 응답하지 않는 번역 서버 — 실제 번역 엔진이 이 클라이언트를 쓴다."""

    api_mode_used = "chat"
    entered: threading.Event
    release: threading.Event

    def __init__(self, cfg, **_kwargs):
        self.cfg = cfg
        self.halted = lambda: False

    def set_cancel_check(self, check):
        self.halted = check

    def complete(self, *_args, **_kwargs):
        from app.translate import TranslateError

        self.entered.set()
        _until(self.halted)
        assert self.release.wait(_TIMEOUT_S)
        raise TranslateError("중단")

    def close(self):
        pass


@pytest.mark.parametrize(("user_cancel", "expected"), [
    (None, ("error", TRANSLATION_INTERRUPTED)),
    ("before", ("canceled", None)),
    ("during", ("canceled", None)),
])
def test_running_translation_keeps_the_reason_it_stopped(
    settings, monkeypatch, user_cancel, expected,
):
    """user_cancel은 종료가 번역을 멈추기 전이나 멈추는 사이에 들어온 사용자 취소다."""
    import app.api as api

    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    english = "This paragraph describes the experiment in enough detail to be translated."
    fake_page = FakeEngine._fake_page
    monkeypatch.setattr(FakeEngine, "_fake_page", lambda *args: tuple(
        text.replace("본문 텍스트 예시입니다.", english) for text in fake_page(*args)
    ))
    _StalledClient.entered, _StalledClient.release = threading.Event(), threading.Event()
    monkeypatch.setattr(api, "OpenAICompatClient", _StalledClient)
    app = create_app(settings)
    with TestClient(app) as client:
        jid = _upload(client)
        assert wait_done(client, jid, timeout=_TIMEOUT_S)["status"] == "done"
        events = app.state.broker.subscribe(f"{jid}:translate:ko")
        assert client.post(f"/api/jobs/{jid}/translate").status_code == 202
        assert _StalledClient.entered.wait(_TIMEOUT_S)
        if user_cancel == "during":  # lifespan 종료가 남기는 표시 그대로
            task = app.state.translate_tasks[(jid, "ko")]
            task["interrupted"] = True
            task["cancel"].set()
        if user_cancel:
            assert client.post(f"/api/jobs/{jid}/translate/cancel").status_code == 202
        _StalledClient.release.set()
    state = json.loads(
        (settings.jobs_dir / jid / "translations" / "ko" / "state.json").read_text(encoding="utf-8")
    )
    assert (state["status"], state["error"]) == expected
    assert state["finished_at"]
    event, data = [events.get_nowait() for _ in range(events.qsize())][-1]
    assert event == "error" and data["canceled"] is bool(user_cancel)
    with TestClient(create_app(settings)) as client:
        body = client.get(f"/api/jobs/{jid}/translate/state").json()
        assert (body["status"], body["error"]) == expected
