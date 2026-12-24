"""A failed/cancelled translation must not mix two versions in any HTTP output."""

import io
import json
import os
import threading
import time
import zipfile
from pathlib import Path

import pytest

from app.pipeline import publication
from app.translate.client import OpenAICompatClient
from conftest import wait_done
from test_translate_engine import EchoClient, MarkerClient


@pytest.fixture
def translated(client, sample_pdf, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_MODEL", "mock")
    monkeypatch.setenv("OPENAI_API_KEY", "mock")
    monkeypatch.setenv("TRANSLATE_CONTEXT", "0")
    monkeypatch.setattr("app.api._warm_export_pdf", lambda *args: False)
    monkeypatch.setattr(OpenAICompatClient, "complete", lambda _self, *a, **k: EchoClient().complete(*a, **k))
    # Exercise both the Markdown and layout translations. The default fake
    # Markdown only contains Korean prose, so a rerun would produce identical files.
    engine = client.app.state.engine
    sentence = "The model recognizes a long sentence in this document."
    monkeypatch.setattr(engine, "page_template", engine.page_template + "\n\n" + sentence)
    jid = client.post("/api/jobs", files={"file": ("input.pdf", sample_pdf)}).json()["job_id"]
    wait_done(client, jid)
    job = client.app.state.store.get(jid)
    layout = json.loads((job.dir / "layout.json").read_bytes())
    for page in layout:
        page["blocks"][0]["content"] = sentence
    (job.dir / "layout.json").write_text(json.dumps(layout))
    url = f"/api/jobs/{jid}"
    first = client.post(url + "/translate")
    assert first.status_code == 202
    state = finish(client, jid)
    assert state["status"] == "done", state
    assert state["run_id"] == first.json()["run_id"] == state["last_success"]["run_id"]
    return jid, url, job, state


def finish(client, jid):
    st = client.app.state
    deadline = time.monotonic() + 15
    while (jid, "ko") in st.translate_tasks:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return client.get(f"/api/jobs/{jid}/translate/state").json()


def outputs(client, url):
    data = {}
    for route in ["/markdown?lang=ko", "/html?lang=ko", "/alignment?page=1&lang=ko", "/translate/report"]:
        response = client.get(url + route)
        assert response.status_code == 200, response.text
        data[route] = response.content
    with zipfile.ZipFile(io.BytesIO(client.get(url + "/archive").content)) as archive:
        assert archive.read("result.ko.md") == data["/markdown?lang=ko"]
    return data


@pytest.mark.parametrize("file", [
    "result.ko.md", "result.ko.pages.json", "layout.ko.json", "report.json", "published.json", "state.json",
])
def test_partial_write_retains_previous_success(translated, client, monkeypatch, file):
    jid, url, job, first = translated
    before = outputs(client, url)
    previous = publication.pin(job, "ko")
    replace = os.replace

    def reject(src, dst):
        if Path(dst).name == file and (file != "state.json" or json.loads(Path(src).read_bytes())["status"] == "done"):
            raise OSError("injected")
        return replace(src, dst)

    monkeypatch.setattr(OpenAICompatClient, "complete", lambda _self, *a, **k: MarkerClient().complete(*a, **k))
    monkeypatch.setattr(os, "replace", reject)
    attempt = client.post(url + "/translate", json={"force": True})
    assert attempt.status_code == 202
    state = finish(client, jid)
    assert state["status"] == "error" and state["run_id"] != first["run_id"]
    assert state["last_success"] == first["last_success"] and "skip_reasons" not in state
    assert publication.pin(job, "ko").published == previous.published
    assert outputs(client, url) == before
    reused = client.post(url + "/translate", json={"force": False})
    assert reused.status_code == 200 and reused.json()["run_id"] == first["run_id"]


def test_late_cancel_at_publication_keeps_previous_run(translated, client, monkeypatch):
    jid, url, job, first = translated
    before = outputs(client, url)
    entered, resume = threading.Event(), threading.Event()
    validate = publication.validate_run

    def held(*args, **kwargs):
        result = validate(*args, **kwargs)
        entered.set()
        assert resume.wait(10)
        return result

    monkeypatch.setattr(publication, "validate_run", held)
    attempt = client.post(url + "/translate", json={"force": True})
    assert attempt.status_code == 202
    run_id = attempt.json()["run_id"]
    assert entered.wait(10)
    image = url + "/files/rendered/ko/page_0001.png?run_id=" + run_id
    try:
        rendered = publication.run_dir(job.dir, "ko", run_id) / "rendered/ko"
        rendered.mkdir(parents=True)
        (rendered / "page_0001.png").write_bytes(b"must not be served")
        assert client.get(image).status_code == 404
        assert client.post(url + "/translate/cancel").status_code == 202
    finally:
        resume.set()
    state = finish(client, jid)
    assert state["status"] == "canceled" and state["last_success"] == first["last_success"]
    assert client.get(image).status_code == 404
    assert outputs(client, url) == before


def test_missing_output_rebuilds_from_cache(translated, client):
    jid, url, job, first = translated
    directory = publication.pin(job, "ko").published
    (directory / "result.ko.md").unlink()
    assert client.get(url + "/translate/state").json()["status"] == "error"
    assert client.post(url + "/translate").status_code == 202
    second = finish(client, jid)
    assert second["status"] == "done" and second["run_id"] != first["run_id"]
    assert second["cached"] > 0 and second["translated"] == 0
    outputs(client, url)


def test_layout_content_corruption_is_not_a_usable_success(translated, client):
    jid, url, job, _first = translated
    layout = publication.pin(job, "ko").published / "layout.ko.json"
    pages = json.loads(layout.read_bytes())
    pages[0]["blocks"][0]["content"] = "unpublished content"
    layout.write_text(json.dumps(pages))
    assert client.get(url + "/alignment?page=1&lang=ko").status_code == 409
    assert client.get(url + "/archive").status_code == 409
    assert client.get(url + "/translate/state").json()["needs_repair"]
    assert client.post(url + "/translate").status_code == 202
    repaired = finish(client, jid)
    assert repaired["status"] == "done" and repaired["translated"] == 0
    assert "unpublished content" not in client.get(url + "/alignment?page=1&lang=ko").text


def test_exports_change_together_only_after_publication(translated, client, monkeypatch):
    """A reader may fetch both PDFs and the rasterized HTML while a new run is validating."""
    jid, url, job, first = translated

    def export_set(run_id):
        directory = publication.run_dir(job.dir, "ko", run_id)
        data = outputs(client, url)
        assert json.loads(data["/translate/report"])["run_id"] == run_id
        for view, name in (("single", "export.ko.pdf"), ("dual", "export.ko.dual.pdf")):
            response = client.get(url + "/pdf?lang=ko&view=" + view)
            assert response.status_code == 200
            assert response.headers["X-UOCR-Run-ID"] == run_id
            assert response.content == (directory / name).read_bytes()
            data[view] = response.content
        report = client.get(url + "/pdf/report?lang=ko").json()
        assert report["run_id"] == run_id
        standalone = client.get(url + "/document.html?lang=ko")
        assert standalone.status_code == 200 and "/api/jobs/" not in standalone.text
        assert standalone.text.count("data:image/png;base64,") == first["last_success"]["page_count"]
        data["standalone"] = standalone.content
        png = client.get(url + "/page/1?lang=ko")
        assert png.status_code == 200 and png.content == (directory / "rendered/ko/page_0001.png").read_bytes()
        return data

    initial = export_set(first["run_id"])
    replaced = publication.run_dir(job.dir, "ko", first["run_id"])
    image = (replaced / "rendered/ko/page_0001.png").read_bytes()
    validate = publication.validate_run
    entered, resume = threading.Event(), threading.Event()

    def held(*args, **kwargs):
        success = validate(*args, **kwargs)
        entered.set()
        assert resume.wait(30)
        return success

    monkeypatch.setattr(publication, "validate_run", held)
    monkeypatch.setattr(OpenAICompatClient, "complete", lambda _self, *a, **k: MarkerClient().complete(*a, **k))
    next_run = client.post(url + "/translate", json={"force": True}).json()["run_id"]
    assert next_run != first["run_id"]
    try:
        assert entered.wait(15)
        state = client.get(url + "/translate/state").json()
        assert state["status"] == "running" and state["last_success"]["run_id"] == first["run_id"]
        assert export_set(first["run_id"]) == initial
    finally:
        resume.set()
    assert finish(client, jid)["last_success"]["run_id"] == next_run
    current = export_set(next_run)
    assert current["/alignment?page=1&lang=ko"] != initial["/alignment?page=1&lang=ko"]
    assert current["/markdown?lang=ko"] != initial["/markdown?lang=ko"]
    # Only the PDFs of the replaced run go away; its page images stay addressable.
    assert not list(replaced.glob("*.pdf"))
    assert (replaced / "rendered/ko/page_0001.png").read_bytes() == image


def test_layout_images_require_a_published_run(translated, client, monkeypatch, tmp_path):
    import re
    import shutil
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from app.main import create_app

    jid, url, job, first = translated
    image = url + "/files/rendered/ko/page_0001.png"

    def layout_src(run_id):
        layout = client.get(url + "/layout?lang=ko")
        src = re.search(r'src="([^"]*page_0001\.png[^"]*)"', layout.text).group(1)
        assert src == f"{image}?run_id={run_id}"
        return src

    old = layout_src(first["run_id"])
    original = client.get(old)
    assert original.status_code == 200 and original.content == client.get(image).content
    # Even a complete set of files, e.g. a late cancellation, is not proof of publication.
    unpublished = "f" * 32
    shutil.copytree(publication.pin(job, "ko").published, publication.run_dir(job.dir, "ko", unpublished))
    for invalid in (unpublished, "", "..", "abc"):
        assert client.get(image, params={"run_id": invalid}).status_code == 404
    monkeypatch.setattr(OpenAICompatClient, "complete", lambda _self, *a, **k: MarkerClient().complete(*a, **k))
    assert client.post(url + "/translate", json={"force": True}).status_code == 202
    second = finish(client, jid)
    new = layout_src(second["run_id"])
    assert client.get(new).content == client.get(image).content != original.content
    assert client.get(old).content == original.content
    # The previous run stays addressable after more than one replacement.
    assert client.post(url + "/translate", json={"force": True}).status_code == 202
    assert finish(client, jid)["status"] == "done"
    assert client.get(old).content == original.content
    assert client.get(image, params={"run_id": unpublished}).status_code == 404
    settings = replace(client.app.state.settings, data_dir=tmp_path / "restart")
    shutil.copytree(job.dir, settings.jobs_dir / jid)
    with TestClient(create_app(settings)) as restarted:
        assert restarted.get(old).content == original.content
        assert restarted.get(image, params={"run_id": unpublished}).status_code == 404
        assert restarted.get(image.replace("page_0001.png", ".source.json"),
                             params={"run_id": first["run_id"]}).status_code == 404


def test_invalid_success_pointer_cannot_publish_the_failed_attempt(translated, client):
    jid, url, job, state = translated
    path = job.dir / "translations/ko/state.json"
    image = url + "/files/rendered/ko/page_0001.png?run_id=" + state["run_id"]
    assert client.get(url + "/layout?lang=ko").status_code == 200
    assert client.get(image).status_code == 200
    # A failed attempt cannot be its own previous successful publication.
    path.write_text(json.dumps({**state, "status": "canceled"}))
    assert client.get(image).status_code == 404
    assert client.get(url + "/translate/state").json()["needs_repair"]
    assert client.post(url + "/translate").status_code == 202
    assert finish(client, jid)["status"] == "done"
    assert client.get(image).status_code == 404


@pytest.mark.parametrize("damage", [
    "status", "missing-state", "blank", "page-count", "layout", "missing-report", "report-count", "bad-report",
])
def test_incomplete_legacy_result_rebuilds_from_cache(translated, client, damage):
    import shutil

    jid, url, job, state = translated
    folder = publication.pin(job, "ko").published
    tdir = folder.parent.parent
    for name in ("result.ko.md", "layout.ko.json"):
        shutil.copyfile(folder / name, job.dir / name)
    legacy = {k: v for k, v in state.items() if k not in ("last_success", "run_id")}
    report = json.loads((folder / "report.json").read_bytes())
    report.pop("run_id")
    (tdir / "report.json").write_text(json.dumps(report))
    (tdir / "state.json").write_text(json.dumps(legacy))
    assert client.post(url + "/translate").status_code == 200
    if damage == "status":
        (tdir / "state.json").write_text(json.dumps({**legacy, "status": "canceled"}))
    elif damage == "missing-state":
        (tdir / "state.json").unlink()
    elif damage in ("blank", "page-count"):
        (job.dir / "result.ko.md").write_text("   \n" if damage == "blank" else "한 쪽뿐")
    elif damage == "layout":
        path = job.dir / "layout.ko.json"
        pages = json.loads(path.read_bytes())
        pages[0]["blocks"][0]["bbox"] = [0, 1, 2, 3]
        path.write_text(json.dumps(pages))
    elif damage == "missing-report":
        (tdir / "report.json").unlink()
    elif damage == "report-count":
        (tdir / "report.json").write_text(json.dumps({**report, "translated": 999}))
    else:
        (tdir / "report.json").write_bytes(b"{")
    # Older flat downloads remain readable even when unsuitable for reuse.
    assert client.get(url + "/markdown?lang=ko").status_code == 200
    assert client.get(url + "/translate/state").json()["status"] != "done"
    if damage not in ("missing-state", "status"):
        assert "event: done" not in client.get(url + "/translate/events").text
    assert client.post(url + "/translate").status_code == 202
    new = finish(client, jid)
    assert new["status"] == "done" and new["run_id"] != state["run_id"]
    assert new["cached"] > 0 and new["translated"] == 0


def test_failed_repair_is_not_a_verified_success(translated, client, monkeypatch):
    from app.translate.types import TranslateError

    jid, url, job, first = translated
    (publication.pin(job, "ko").published / "report.json").unlink()

    def broken(*args, **kwargs):
        raise TranslateError("provider failed")

    monkeypatch.setattr("app.api.run_translation", broken)
    assert client.post(url + "/translate").status_code == 202
    final = finish(client, jid)
    assert final["status"] == "error" and final["needs_repair"]
    assert client.get(url + "/markdown?lang=ko").status_code == 409
    assert "event: done" not in client.get(url + "/translate/events").text


def test_deleted_job_between_sse_headers_and_snapshot_ends_with_cancellation(translated, client):
    import asyncio

    from starlette.requests import Request

    from app.api import translate_events

    jid, _url, job, _state = translated

    async def exercise():
        stream = await translate_events(Request({"type": "http", "app": client.app}), jid)
        try:
            assert await anext(stream.body_iterator) == "retry: 3000\n\n"
            client.app.state.store.delete_dir(job)
            event = await anext(stream.body_iterator)
            assert event.startswith("event: error\n")
            assert json.loads(event.split("data: ")[1])["canceled"]
            with pytest.raises(StopAsyncIteration):
                await anext(stream.body_iterator)
        finally:
            await stream.body_iterator.aclose()

    asyncio.run(exercise())
