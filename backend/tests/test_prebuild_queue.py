"""자리를 얻지 못한 PDF 예열은 버려지지 않고 줄을 섰다가 자리가 나면 돈다.

기본 설정에서 예열 자리는 하나다. 두 번역이 잇달아 끝나면 두 번째 예열은 조용히 포기했고, 그 문서의
첫 다운로드가 빌드 전체(긴 문서면 브라우저 상한을 넘는 시간)를 기다렸다.
"""

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.pipeline import derived, publication
from app.pipeline.pdf_export import PDF_EXPORT_FORMAT_VERSION
from app.translate.client import OpenAICompatClient
from conftest import wait_done
from test_translate_engine import EchoClient


def _wait(condition, message: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, message
        time.sleep(0.01)


def _idle() -> bool:
    with derived._WARM_GUARD:
        return not derived._WARM_INFLIGHT and not derived._WARM_QUEUE


@pytest.fixture
def builds(monkeypatch):
    """빌더 대역 — 누구의 어떤 실행을 만들었는지 적고, `hold`에 든 잡은 풀어 줄 때까지 붙잡는다."""
    record = SimpleNamespace(calls=[], hold={})

    def _build(job_dir, lang, *, fontfile="", output_dir=None):
        folder = Path(output_dir or job_dir)
        record.calls.append((Path(job_dir).name, folder.name))
        gate = record.hold.get(Path(job_dir).name)
        assert gate is None or gate.wait(30)
        out = folder / f"export.{lang}.pdf"
        out.write_bytes(b"%PDF-1.4 " + folder.name.encode())
        report = {"format_version": PDF_EXPORT_FORMAT_VERSION}
        (folder / f"export.{lang}.report.json").write_text(json.dumps(report), encoding="utf-8")
        return SimpleNamespace(path=out, report=lambda: dict(report))

    record.build = _build
    monkeypatch.setattr("app.api.build_translated_pdf", _build)
    monkeypatch.setenv("PDF_EXPORT_MAX_CONCURRENT", "2")
    monkeypatch.setenv("PDF_EXPORT_QUEUE_TIMEOUT_S", "10")
    yield record
    for gate in record.hold.values():
        gate.set()


# ── 앱 전체 경로 ─────────────────────────────────────────────────────────────
@pytest.fixture
def translate(client, sample_pdf, builds, monkeypatch):
    """새 문서를 번역한다(또는 준 문서를 전부 다시) — 번역 실행이 끝나면 (잡 ID, 실행 번호).

    예열은 번역과 다른 스레드라 번역이 끝난 뒤에야 돌기 시작할 수 있다. 자리를 정할 때까지 기다린다:
    붙잡을 잡(hold)은 빌드에 들어갈 때까지, 나머지는 줄을 서거나 끝날 때까지.
    """
    for name in ("OPENAI_MODEL", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "mock")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setattr(OpenAICompatClient, "complete",
                        lambda _self, *a, **k: EchoClient().complete(*a, **k))

    def _run(jid: str | None = None, *, hold: bool = False) -> tuple[str, str]:
        force = jid is not None
        if jid is None:
            jid = client.post("/api/jobs", files={"file": ("a.pdf", sample_pdf)}).json()["job_id"]
            wait_done(client, jid)
            path = client.app.state.store.get(jid).dir / "layout.json"
            layout = json.loads(path.read_bytes())
            for page in layout:
                page["blocks"][0]["content"] = "The model reads a long sentence in this document."
            path.write_text(json.dumps(layout), encoding="utf-8")
        if hold:
            builds.hold[jid] = threading.Event()
        started = client.post(f"/api/jobs/{jid}/translate", json={"force": force})
        assert started.status_code == 202, started.text
        _wait(lambda: (jid, "ko") not in client.app.state.translate_tasks, "번역이 끝나지 않음")
        if hold:
            _wait(lambda: jid in [name for name, _folder in builds.calls], "예열이 시작되지 않음")
        else:
            _wait(lambda: (jid, "ko") not in derived._WARM_INFLIGHT, "예열이 자리를 정하지 않음")
        return jid, started.json()["run_id"]

    return _run


def _built(client, jid: str, run_id: str) -> bool:
    folder = publication.run_dir(client.app.state.store.get(jid).dir, "ko", run_id)
    return (folder / "export.ko.pdf").is_file()


def test_second_translation_gets_its_pdf_after_the_first_build(client, translate, builds):
    first, first_run = translate(hold=True)
    others = [translate() for _ in range(2)]
    assert builds.calls == [(first, first_run)]
    builds.hold[first].set()
    _wait(_idle, "줄 선 예열이 끝나지 않음")
    # 누가 다운로드를 누르지 않아도 기다린 순서대로 한 번씩 만들어진다
    assert builds.calls == [(first, first_run), *others]
    for jid, run_id in others:
        response = client.get(f"/api/jobs/{jid}/pdf?lang=ko")
        assert response.status_code == 200 and response.content.endswith(run_id.encode())
    assert len(builds.calls) == 3


def test_waiting_prebuild_follows_the_newest_translation(client, translate, builds):
    first, first_run = translate(hold=True)
    second, old_run = translate()
    _same, new_run = translate(second)
    builds.hold[first].set()
    _wait(_idle, "줄 선 예열이 끝나지 않음")
    assert builds.calls == [(first, first_run), (second, new_run)]
    assert _built(client, second, new_run) and not _built(client, second, old_run)


def test_deleted_job_leaves_the_queue(client, translate, builds):
    first, first_run = translate(hold=True)
    deleted, _run = translate()
    expired, _run = translate()
    last, last_run = translate()
    assert client.delete(f"/api/jobs/{deleted}").status_code == 204
    assert (deleted, "ko") not in derived._WARM_QUEUE
    store = client.app.state.store
    store.delete_dir(store.get(expired))  # 보존 기한이 지난 잡의 정리 — 라우트를 거치지 않는다
    builds.hold[first].set()
    _wait(_idle, "줄 선 예열이 끝나지 않음")
    assert builds.calls == [(first, first_run), (last, last_run)]
    assert not (client.app.state.settings.jobs_dir / expired).exists()


def test_shutdown_does_not_start_waiting_prebuilds(client, translate, builds):
    first, first_run = translate(hold=True)
    translate()
    client.app.state.shutdown.requested = True
    builds.hold[first].set()
    _wait(_idle, "종료 중에 예열이 남음")
    assert builds.calls == [(first, first_run)]


# ── 자리를 잃는 까닭마다 ──────────────────────────────────────────────────────
@pytest.fixture
def make_job(tmp_path):
    def _make(name: str):
        folder = tmp_path / name
        folder.mkdir()
        for file_name in ("source.pdf", "layout.json", "layout.ko.json"):
            (folder / file_name).write_text("[]", encoding="utf-8")
        return SimpleNamespace(id=name, dir=folder)

    return _make


_SETTINGS = SimpleNamespace(pdf_export_font="")


def _prewarm(job, builds) -> None:
    assert derived.warm_translated_pdf_async(job, "ko", _SETTINGS, build=builds.build)
    _wait(lambda: (job.id, "ko") not in derived._WARM_INFLIGHT, "예열이 포기하지 않음")


def _click(job, builds) -> threading.Thread:
    thread = threading.Thread(
        target=derived._ensure_translated_pdf, args=(job, "ko", _SETTINGS),
        kwargs={"build": builds.build}, daemon=True)
    thread.start()
    return thread


def test_prebuild_runs_after_downloads_free_their_slots(make_job, builds):
    clicked = [make_job(name) for name in ("click-a", "click-b")]
    for job in clicked:
        builds.hold[job.id] = threading.Event()
    threads = [_click(job, builds) for job in clicked]
    _wait(lambda: len(builds.calls) == 2, "클릭 빌드가 시작되지 않음")
    waiting = make_job("waiting")
    _prewarm(waiting, builds)
    assert len(builds.calls) == 2
    builds.hold["click-a"].set()
    _wait(lambda: (waiting.dir / "export.ko.pdf").is_file(), "빈 자리가 났는데 예열이 돌지 않음")
    builds.hold["click-b"].set()
    for thread in threads:
        thread.join(10)


def test_a_waiting_download_goes_before_a_waiting_prebuild(make_job, builds):
    names = ("click-a", "click-b", "click-c")
    jobs = {name: make_job(name) for name in names}
    for name in names:
        builds.hold[name] = threading.Event()
    threads = [_click(jobs[name], builds) for name in names[:2]]
    _wait(lambda: len(builds.calls) == 2, "클릭 빌드가 시작되지 않음")
    waiting = make_job("waiting")
    _prewarm(waiting, builds)
    threads.append(_click(jobs["click-c"], builds))
    _wait(lambda: derived._EXPORT_REQUESTS == 3, "세 번째 클릭이 줄을 서지 않음")
    builds.hold["click-a"].set()
    _wait(lambda: len(builds.calls) == 3, "빈 자리를 아무도 쓰지 않음")
    assert builds.calls[2][0] == "click-c"
    builds.hold["click-c"].set()
    _wait(lambda: (waiting.dir / "export.ko.pdf").is_file(), "클릭 뒤에 예열이 돌지 않음")
    builds.hold["click-b"].set()
    for thread in threads:
        thread.join(10)


def test_prebuild_runs_after_a_request_releases_the_job(make_job, builds):
    """같은 문서의 다른 요청(원문 페이지 다시 그리기 등)이 잡 락을 쥔 동안 온 예열."""
    job = make_job("locked")
    held, release = threading.Event(), threading.Event()

    def _request():
        with derived._job_render_guard(job.id):
            held.set()
            assert release.wait(30)

    thread = threading.Thread(target=_request, daemon=True)
    thread.start()
    assert held.wait(10)
    _prewarm(job, builds)
    assert builds.calls == []
    release.set()
    _wait(lambda: (job.dir / "export.ko.pdf").is_file(), "락이 풀렸는데 예열이 돌지 않음")
    thread.join(10)
    assert len(builds.calls) == 1


def test_queue_goes_on_after_a_pdf_that_a_download_already_built(make_job, builds):
    first, clicked, last = (make_job(name) for name in ("first", "clicked", "last"))
    builds.hold["first"] = threading.Event()
    assert derived.warm_translated_pdf_async(first, "ko", _SETTINGS, build=builds.build)
    _wait(lambda: builds.calls, "첫 예열이 시작되지 않음")
    for job in (clicked, last, clicked):
        _prewarm(job, builds)
    _click(clicked, builds).join(10)
    assert (clicked.dir / "export.ko.pdf").is_file()
    builds.hold["first"].set()
    _wait(_idle, "줄 선 예열이 끝나지 않음")
    assert [name for name, _folder in builds.calls] == ["first", "clicked", "last"]


def test_failed_build_is_not_queued_again(make_job, builds, monkeypatch):
    job = make_job("broken")
    calls = []

    def _broken(*args, **kwargs):
        calls.append(1)
        raise derived.PdfExportError("입력이 손상되었습니다")

    assert derived.warm_translated_pdf_async(job, "ko", _SETTINGS, build=_broken)
    _wait(_idle, "실패한 예열이 남음")
    assert calls == [1]


def test_deployment_without_a_prebuild_slot_queues_nothing(make_job, builds, monkeypatch):
    monkeypatch.setenv("PDF_EXPORT_MAX_CONCURRENT", "1")
    _prewarm(make_job("single"), builds)
    assert _idle() and builds.calls == []
