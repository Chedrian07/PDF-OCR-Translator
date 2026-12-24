"""실패한 페이지를 다시 읽는 동안에도 완료된 결과를 그대로 내주고, 새 결과로 바뀌는 순간을 섞지 않는다."""

import errno
import io
import json
import os
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import wait_done
from fastapi.testclient import TestClient

import app.pipeline.rerun as rerun
from app.engine.base import EngineError
from app.engine.fake import FakeEngine
from app.main import create_app
from test_api_qa import FakeRouter
from test_job_retry import (  # noqa: F401 — reader·client는 픽스처
    _ENGLISH,
    _TIMEOUT_S,
    FAILED_MARK,
    _dir,
    _done_with_failures,
    _get,
    _retried,
    _retry,
    _translated,
    _until,
    _upload,
    client,
    reader,
)
from test_translate_retry_failed import provider  # noqa: F401 — 가짜 번역 서버 픽스처


@pytest.fixture(autouse=True)
def _let_go(request, reader):  # noqa: F811
    """실패한 테스트가 붙든 워커와 요청을 앱이 닫히기 전에 놓아준다."""
    if "client" in request.fixturenames:
        request.getfixturevalue("client")  # 이 픽스처보다 늦게 정리된다
    yield
    reader.release.set()
    for gate in _Gate.made:
        gate.go.set()
    _Gate.made.clear()


def _row(client, jid: str) -> dict:  # noqa: F811
    return next(job for job in client.get("/api/jobs").json()["jobs"] if job["job_id"] == jid)


def _members(response) -> dict[str, bytes]:
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.testzip() is None
        return {name: archive.read(name) for name in archive.namelist()}


def _start_reread(client, reader, jid: str, state: str) -> None:  # noqa: F811
    """jid의 다시 읽기를 앞 작업 뒤에 줄 세우거나(queued) 3쪽을 읽는 중에 붙든다(running)."""
    reader.hold(1 if state == "queued" else 3)
    if state == "queued":
        _upload(client, 1)
        assert reader.entered.wait(_TIMEOUT_S)
    assert _retry(client, jid).status_code == 202
    assert reader.entered.wait(_TIMEOUT_S)
    assert _get(client, jid)["status"] == state


@pytest.mark.parametrize("state", ["queued", "running"])
def test_the_finished_result_stays_available_during_a_page_retry(
    client, reader, provider, monkeypatch, state,  # noqa: F811
):
    monkeypatch.setattr(FakeEngine, "page_template", _ENGLISH)
    client.app.state.llm_router = router = FakeRouter()
    jid = _done_with_failures(client, reader, 3, total=4)
    url = f"/api/jobs/{jid}"
    assert _translated(client, jid)["status"] == "done"
    texts = (
        "/markdown", "/html", "/document.html", "/layout", "/outline", "/alignment?page=1",
        "/markdown?lang=ko", "/html?lang=ko", "/alignment?page=1&lang=ko", "/translate/report",
    )
    before = {path: client.get(url + path) for path in texts}
    zips = {scope: _members(client.get(f"{url}/archive?scope={scope}")) for scope in ("all", "original")}
    result, row = _get(client, jid)["result"], _row(client, jid)["result"]
    assert "rereading" not in _get(client, jid)

    _start_reread(client, reader, jid, state)
    body = _get(client, jid)
    assert (body["status"], body["rereading"], body["result"]) == (state, True, result)
    assert (_row(client, jid)["rereading"], _row(client, jid)["result"]) == (True, row)
    for path, old in before.items():
        now = client.get(url + path)
        assert (now.status_code, now.text) == (200, old.text), path
        assert "X-Partial" not in now.headers, path
    for scope, old in zips.items():
        now = _members(client.get(f"{url}/archive?scope={scope}"))
        assert now.keys() == old.keys()
        assert [name for name in now if now[name] != old[name] and name != "meta.json"] == []
        if scope == "all":  # 묶음은 완료된 결과의 것이다 — 다시 읽는 중이라는 사정은 담지 않는다
            ours, theirs = json.loads(now["meta.json"]), json.loads(old["meta.json"])
            for field in ("status", "progress", "started_at", "finished_at", "failed_pages", "retry"):
                assert ours.get(field) == theirs.get(field), field
    for view in ("single", "dual"):
        pdf = client.get(f"{url}/pdf?lang=ko&view={view}")
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF-")
    assert client.get(f"{url}/pdf/report").status_code == 200
    assert client.get(f"{url}/page/2").status_code == client.get(f"{url}/page/2?lang=ko").status_code == 200
    manifest = client.get(f"{url}/viewer-manifest").json()
    assert (manifest["status"], manifest["partial"]) == ("done", False)
    assert manifest["document"]["page_count"] == 4
    # 진행 기록이 meta.json을 다시 써도 뷰어가 다시 받을 이유는 없다
    client.app.state.store.save_progress(client.app.state.store.get(jid))
    assert client.get(f"{url}/viewer-manifest").json()["artifact_revision"] == manifest["artifact_revision"]
    assert client.get(f"{url}/viewer/pages").json()["total"] == 4
    answer = client.post(f"{url}/qa", json={"question": "무엇인가?", "page": 2})
    assert answer.status_code == 200, answer.text
    assert "page_0002" in router.ask_calls[-1]["context"]
    refused = client.post(f"{url}/translate", json={"force": True})
    assert refused.status_code == 409 and "다시 읽는 중" in refused.json()["detail"]

    reader.release.set()
    body = wait_done(client, jid, _TIMEOUT_S)
    assert (body["status"], body["failed_pages"]) == ("done", [])
    assert "rereading" not in body and "rereading" not in _row(client, jid)
    assert FAILED_MARK not in client.get(f"{url}/document.html").text
    new = _members(client.get(f"{url}/archive"))
    assert FAILED_MARK.encode() not in new["result.md"] and "result.ko.md" not in new
    assert json.loads(new["meta.json"])["failed_pages"] == []


def test_a_new_conversion_still_has_no_result_until_it_is_done(client, reader):  # noqa: F811
    reader.hold(2)
    jid = _upload(client, 3)
    assert reader.entered.wait(_TIMEOUT_S)
    url = f"/api/jobs/{jid}"
    _until(lambda: client.get(f"{url}/markdown").status_code == 200)
    body = _get(client, jid)
    assert body["result"] is None and "rereading" not in body
    assert client.get(f"{url}/markdown").headers["X-Partial"] == "true"
    assert client.get(f"{url}/archive").status_code == 409
    assert client.post(f"{url}/qa", json={"question": "?"}).status_code == 409
    refused = client.post(f"{url}/translate", json={})
    assert refused.status_code == 409 and "완료된" in refused.json()["detail"]


def test_a_result_that_is_half_replaced_is_not_served(client, reader, monkeypatch):  # noqa: F811
    """옮기다 멈춘 결과는 옛것과 새것이 섞여 있다 — 다시 접수해도 완료된 결과로 내주지 않는다."""
    jid = _done_with_failures(client, reader, 3, total=4)
    replace = os.replace

    def _stuck(source, target):
        if str(source).endswith(".retry/layout.json"):
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        replace(source, target)

    monkeypatch.setattr(rerun.os, "replace", _stuck)
    assert _retried(client, jid)["status"] == "error"
    monkeypatch.setattr(rerun.os, "replace", replace)
    reader.hold(1)
    _upload(client, 1)
    assert reader.entered.wait(_TIMEOUT_S)
    assert _retry(client, jid).status_code == 202
    body = _get(client, jid)
    assert (body["status"], body["result"]) == ("queued", None) and "rereading" not in body
    assert client.get(f"/api/jobs/{jid}/archive").status_code == 409
    reader.release.set()
    assert wait_done(client, jid, _TIMEOUT_S)["status"] == "done"
    assert client.get(f"/api/jobs/{jid}/archive").status_code == 200


class _Gate:
    """한 번만 붙드는 지점."""

    made: "list[_Gate]" = []

    def __init__(self) -> None:
        self.reached, self.go = threading.Event(), threading.Event()
        self.made.append(self)

    def stop(self) -> None:
        if not self.reached.is_set():
            self.reached.set()
            assert self.go.wait(_TIMEOUT_S)


_WHOLE = ["/document.html", "/layout", "/archive", "/viewer/pages", "/alignment?page=3", "/outline"]


@pytest.mark.parametrize("path", _WHOLE)
def test_a_request_during_the_replacement_gets_the_new_result(client, reader, monkeypatch, path):  # noqa: F811
    """그림은 새것, 본문과 좌표는 옛것인 순간에 들어온 요청."""
    monkeypatch.setattr(FakeEngine, "page_template", _ENGLISH)
    jid = _done_with_failures(client, reader, 3, total=4)
    gate, replace = _Gate(), os.replace

    def _slow(source, target):
        if str(source).endswith(".retry/layout.json"):
            gate.stop()
        replace(source, target)

    monkeypatch.setattr(rerun.os, "replace", _slow)
    assert _retry(client, jid).status_code == 202
    assert gate.reached.wait(_TIMEOUT_S)
    early = ThreadPoolExecutor(1).submit(client.get, f"/api/jobs/{jid}{path}")
    assert not gate.go.wait(0.3) and not early.done()
    gate.go.set()
    early = early.result(_TIMEOUT_S)
    assert wait_done(client, jid, _TIMEOUT_S)["failed_pages"] == []
    later = client.get(f"/api/jobs/{jid}{path}")
    assert early.status_code == later.status_code == 200
    if path == "/archive":
        assert _members(early) == _members(later)
    else:
        assert early.text == later.text
    if path == "/viewer/pages":
        assert early.headers["etag"] == later.headers["etag"]


@pytest.mark.parametrize("path", _WHOLE)
def test_a_request_that_read_the_old_files_starts_again(client, reader, monkeypatch, path):  # noqa: F811
    """옛 파일을 읽기 시작한 요청은 결과가 바뀐 뒤 새 파일로 다시 만든다."""
    monkeypatch.setattr(FakeEngine, "page_template", _ENGLISH)
    jid = _done_with_failures(client, reader, 3, total=4)
    gate = _Gate()
    held = "_archive_stamp" if path == "/archive" else (
        "_read_markdown" if path == "/document.html" else "_load_layout_pages")
    import app.api as api

    original = getattr(api, held)

    def _after(*args, **kwargs):
        value = original(*args, **kwargs)
        gate.stop()
        return value

    monkeypatch.setattr(api, held, _after)
    early = ThreadPoolExecutor(1).submit(client.get, f"/api/jobs/{jid}{path}")
    assert gate.reached.wait(_TIMEOUT_S)
    assert _retried(client, jid)["failed_pages"] == []
    gate.go.set()
    early = early.result(_TIMEOUT_S)
    later = client.get(f"/api/jobs/{jid}{path}")
    assert early.status_code == later.status_code == 200
    if path == "/archive":
        assert _members(early) == _members(later)
        assert FAILED_MARK.encode() not in _members(early)["result.md"]
    else:
        assert early.text == later.text and FAILED_MARK not in early.text
    if path == "/viewer/pages":
        assert early.headers["etag"] == later.headers["etag"]


def test_a_pdf_of_the_old_text_is_not_handed_out_after_the_replacement(
    client, reader, provider, monkeypatch,  # noqa: F811
):
    import app.api as api

    monkeypatch.setattr(FakeEngine, "page_template", _ENGLISH)
    jid = _done_with_failures(client, reader, 3, total=4)
    assert _translated(client, jid)["status"] == "done"
    gate, build = _Gate(), api._ensure_dual_pdf

    def _slow(*args):
        out = build(*args)
        gate.stop()
        return out

    monkeypatch.setattr(api, "_ensure_dual_pdf", _slow)
    url = f"/api/jobs/{jid}/pdf?lang=ko&view=dual"
    early = ThreadPoolExecutor(1).submit(client.get, url)
    assert gate.reached.wait(_TIMEOUT_S)
    assert _retried(client, jid)["failed_pages"] == []
    gate.go.set()
    early, later = early.result(_TIMEOUT_S), client.get(url)
    assert early.status_code == later.status_code == 404
    assert _translated(client, jid)["status"] == "done"
    assert client.get(url).status_code == 200


def test_a_replacement_that_does_not_end_answers_retry_later(client, reader, monkeypatch):  # noqa: F811
    monkeypatch.setattr("app.api._RESULT_SWITCH_WAIT_S", 0.05)
    jid = _done_with_failures(client, reader, 3, total=4)
    gate, replace = _Gate(), os.replace

    def _slow(source, target):
        if str(source).endswith(".retry/layout.json"):
            gate.stop()
        replace(source, target)

    monkeypatch.setattr(rerun.os, "replace", _slow)
    assert _retry(client, jid).status_code == 202
    assert gate.reached.wait(_TIMEOUT_S)
    try:
        for path in ("/html", "/archive"):
            busy = client.get(f"/api/jobs/{jid}{path}")
            assert busy.status_code == 503 and int(busy.headers["Retry-After"]) > 0
        client.app.state.llm_router = FakeRouter()
        assert client.post(f"/api/jobs/{jid}/qa", json={"question": "?"}).status_code == 503
        assert _get(client, jid)["rereading"] is True  # 상태 조회는 기다리지 않는다
    finally:
        gate.go.set()
    assert wait_done(client, jid, _TIMEOUT_S)["status"] == "done"
    assert client.get(f"/api/jobs/{jid}/html").status_code == 200


def test_a_font_measurement_never_writes_over_the_new_pages(client, reader, monkeypatch):  # noqa: F811
    """측정은 옛 좌표를 읽고 시작했다 — 그 사이 새 페이지가 들어왔으면 버린다."""
    import app.pipeline.pdf_fonts as pdf_fonts

    monkeypatch.setattr(FakeEngine, "page_template", _ENGLISH)
    jid = _done_with_failures(client, reader, 3, total=4)
    layout = _dir(client, jid) / "layout.json"
    pages = json.loads(layout.read_bytes())
    for page in pages:
        page["fonts_v"] = 0
    layout.write_text(json.dumps(pages), encoding="utf-8")
    enrich, gate = pdf_fonts.enrich_layout_fonts, _Gate()

    def _slow(source, pages, *args, **kwargs):
        value = enrich(source, pages, *args, **kwargs)
        gate.stop()
        return value

    monkeypatch.setattr(pdf_fonts, "enrich_layout_fonts", _slow)
    monkeypatch.setattr("app.api._FONT_BACKFILL_GRACE_S", 0.0)
    _start_reread(client, reader, jid, "running")
    assert client.get(f"/api/jobs/{jid}/layout").status_code == 200
    assert gate.reached.wait(_TIMEOUT_S)
    reader.release.set()
    assert wait_done(client, jid, _TIMEOUT_S)["failed_pages"] == []
    new = layout.read_bytes()
    assert b"page_0003" in new
    gate.go.set()
    import app.api as api

    _until(lambda: not api._FONT_BACKFILLS)
    assert b"page_0003" in layout.read_bytes()
    assert client.get(f"/api/jobs/{jid}/viewer/pages").status_code == 200


@pytest.mark.parametrize("whole", [True, False])
def test_a_restored_page_retry_serves_only_a_whole_result(settings, reader, whole):  # noqa: F811
    """대기 중이던 다시 읽기를 재시작이 되살린 뒤에도 같다 — 섞인 결과면 아직 내주지 않는다."""
    settings.pages_per_chunk = 1
    with TestClient(create_app(settings)) as client:  # noqa: F811
        jid = _done_with_failures(client, reader, 3, total=4)
        root = _dir(client, jid)
        reader.failing = {3: EngineError("또 실패")}
        _start_reread(client, reader, jid, "queued")
        queued = (root / "meta.json").read_bytes()
        reader.release.set()
        wait_done(client, jid, _TIMEOUT_S)
    (root / "meta.json").write_bytes(queued)
    if not whole:
        (root / ".retry").mkdir()
        (root / ".retry" / "layout.json").write_bytes((root / "layout.json").read_bytes())
        (root / ".retry" / "commit.json").write_text(json.dumps({
            "pages": [], "files": ["layout.json"],
            "fields": {"failed_pages": [3], "warnings": [], "notices": []},
        }), encoding="utf-8")
    reader.failing = {}
    app = create_app(settings)
    app.state.engine.wait_until_ready = lambda cancel, on_wait=None: reader.release.wait(_TIMEOUT_S)
    app.state.engine._loaded = False
    reader.release.clear()
    with TestClient(app) as client:
        body = _get(client, jid)
        assert body["status"] == "queued" and body.get("rereading", False) is whole
        assert client.get(f"/api/jobs/{jid}/archive").status_code == (200 if whole else 409)
        reader.release.set()
        app.state.engine._loaded = True
        assert wait_done(client, jid, _TIMEOUT_S)["failed_pages"] == []
