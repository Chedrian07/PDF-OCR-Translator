"""다시 번역하면 지난 번역의 내보내기 PDF를 지운다 — 남은 산출물로 언제든 다시 만들 수 있다.

예전에는 다시 번역할 때마다 PDF 두 벌이 남아, 작업을 통째로 지우기 전에는 공간을 되찾을 수 없었다.
지난 번역의 쪽 이미지는 실행 번호로 계속 내주기로 한 계약이라 지우지 않는다.
"""

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest

from app.pipeline import artifacts, derived, publication
from app.pipeline.pdf_export import PDF_EXPORT_FORMAT_VERSION
from app.translate.client import OpenAICompatClient
from conftest import wait_done
from test_prebuild_queue import _idle, _wait
from test_translate_engine import EchoClient


@pytest.fixture
def job(client, sample_pdf, monkeypatch):
    """번역 전의 문서. 빌더 대역은 어느 실행의 PDF인지 내용에 적고, `gate`가 있으면 기다린다."""
    for name in ("OPENAI_MODEL", "OPENAI_API_KEY"):
        monkeypatch.setenv(name, "mock")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setattr(OpenAICompatClient, "complete",
                        lambda _self, *a, **k: EchoClient().complete(*a, **k))
    jid = client.post("/api/jobs", files={"file": ("a.pdf", sample_pdf)}).json()["job_id"]
    wait_done(client, jid)
    root = client.app.state.store.get(jid).dir
    layout = json.loads((root / "layout.json").read_bytes())
    for page in layout:
        page["blocks"][0]["content"] = "The model reads a long sentence in this document."
    (root / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
    handle = SimpleNamespace(url=f"/api/jobs/{jid}", id=jid, dir=root, gate=None, builds=[])

    def _build(job_dir, lang, *, fontfile="", output_dir=None):
        folder = Path(output_dir or job_dir)
        handle.builds.append(folder.name)
        if handle.gate is not None:
            assert handle.gate.wait(30)
        out = artifacts.export_pdf(folder, lang)
        out.write_bytes(b"%PDF-1.4 " + folder.name.encode())
        report = {"format_version": PDF_EXPORT_FORMAT_VERSION}
        artifacts.export_report(folder, lang).write_text(json.dumps(report), encoding="utf-8")
        return SimpleNamespace(path=out, report=lambda: dict(report))

    def _build_dual(source, translated, out):
        out.write_bytes(translated.read_bytes() + b" dual")
        return out

    monkeypatch.setattr("app.api.build_translated_pdf", _build)
    monkeypatch.setattr("app.api.build_dual_pdf", _build_dual)
    yield handle
    if handle.gate is not None:
        handle.gate.set()


def _translate(client, job) -> str:
    started = client.post(f"{job.url}/translate", json={"force": True})
    assert started.status_code == 202, started.text
    _wait(lambda: (job.id, "ko") not in client.app.state.translate_tasks, "번역이 끝나지 않음")
    assert client.get(f"{job.url}/translate/state").json()["status"] == "done"
    return started.json()["run_id"]


def _run(job, run_id: str) -> Path:
    return publication.run_dir(job.dir, "ko", run_id)


def _pdfs(job) -> set[str]:
    return {str(p.relative_to(job.dir)) for p in job.dir.rglob("export.ko*.pdf")}


def _names(run_id: str, *views: str) -> set[str]:
    return {f"translations/ko/runs/{run_id}/export.ko{view}.pdf" for view in views}


def test_new_translation_drops_only_the_pdfs_of_the_old_one(client, job):
    first = _translate(client, job)
    _wait(_idle, "예열이 끝나지 않음")
    assert client.get(f"{job.url}/pdf?lang=ko&view=dual").status_code == 200
    images = _run(job, first) / "rendered" / "ko"
    images.mkdir(parents=True)
    (images / "page_0001.png").write_bytes(b"first page")
    before = {p: p.read_bytes() for p in _run(job, first).rglob("*") if p.is_file()}
    assert _pdfs(job) == _names(first, "", ".dual")

    second = _translate(client, job)
    _wait(_idle, "예열이 끝나지 않음")
    assert _pdfs(job) == _names(second, "")
    kept = {p: data for p, data in before.items() if p.suffix != ".pdf"}
    after = {p: p.read_bytes() for p in _run(job, first).rglob("*") if p.is_file()}
    assert after.pop(_run(job, first) / "published.json") and after == kept
    old_image = client.get(f"{job.url}/files/rendered/ko/page_0001.png?run_id={first}")
    assert (old_image.status_code, old_image.content) == (200, b"first page")
    for view in ("single", "dual"):
        answer = client.get(f"{job.url}/pdf?lang=ko&view={view}")
        assert answer.status_code == 200 and second.encode() in answer.content


def test_failed_translation_keeps_the_current_pdf(client, job, monkeypatch):
    first = _translate(client, job)
    _wait(_idle, "예열이 끝나지 않음")

    def _broken(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr("app.translate.engine.publication.validate_run", _broken)
    assert client.post(f"{job.url}/translate", json={"force": True}).status_code == 202
    _wait(lambda: (job.id, "ko") not in client.app.state.translate_tasks, "번역이 끝나지 않음")
    publication.prune_exports(job.dir, "ko")
    assert _pdfs(job) == _names(first, "")


def test_pdf_of_an_earlier_flat_translation_is_dropped_too(client, job):
    """실행 폴더가 생기기 전의 번역은 작업 폴더에 바로 PDF를 두었다."""
    for name in ("export.ko.pdf", "export.ko.dual.pdf"):
        (job.dir / name).write_bytes(b"%PDF-1.4 flat")
    run_id = _translate(client, job)
    _wait(_idle, "예열이 끝나지 않음")
    assert _pdfs(job) == _names(run_id, "")


def test_download_gets_its_pdf_although_a_new_translation_is_published(client, job, monkeypatch):
    """경로 확인과 파일 열기 사이에 새 번역이 공개된다 — 고른 번역본의 PDF가 그대로 나가야 한다."""
    import app.api as api_mod

    first = _translate(client, job)
    _wait(_idle, "예열이 끝나지 않음")
    published = []
    send = api_mod._JobFileResponse.__call__

    async def _late(self, scope, receive, answer):
        if not published:
            published.append(await anyio.to_thread.run_sync(_translate, client, job))
            await anyio.to_thread.run_sync(_wait, _idle, "예열이 끝나지 않음")
        await send(self, scope, receive, answer)

    monkeypatch.setattr(api_mod._JobFileResponse, "__call__", _late)
    download = client.get(f"{job.url}/pdf?lang=ko")
    assert download.status_code == 200 and download.content.endswith(first.encode())
    assert published and published[0] != first

    # 다 보낸 뒤에는 다음 정리가 치운다
    third = _translate(client, job)
    _wait(_idle, "예열이 끝나지 않음")
    assert _pdfs(job) == _names(third, "")


def test_pdf_finished_after_its_translation_was_replaced_is_dropped(client, job):
    """예열이 옛 번역의 PDF를 만드는 동안 새 번역이 공개된다 — 짧은 재시도에서 흔하다."""
    job.gate = threading.Event()
    first = _translate(client, job)
    _wait(lambda: job.builds, "예열이 시작되지 않음")
    second = _translate(client, job)
    assert _pdfs(job) == set()
    job.gate.set()
    _wait(_idle, "예열이 끝나지 않음")
    assert job.builds == [first, second]
    _wait(lambda: _pdfs(job) == _names(second, ""), "옛 번역의 PDF가 남음")


def test_pin_and_prune_never_leave_a_reader_without_its_file(client, job):
    """고정한 요청은 파일을 보았으면 끝까지 읽을 수 있고, 못 보았으면 다시 만든다."""
    first = _translate(client, job)
    _wait(_idle, "예열이 끝나지 않음")
    pinned = publication.pin(client.app.state.store.get(job.id), "ko")
    assert pinned.run_id == first
    second = _translate(client, job)
    _wait(_idle, "예열이 끝나지 않음")
    assert _pdfs(job) == _names(first, "") | _names(second, "")
    del pinned
    publication.prune_exports(job.dir, "ko")
    assert _pdfs(job) == _names(second, "")


def test_prune_problems_do_not_fail_the_translation(client, job, monkeypatch):
    first = _translate(client, job)
    _wait(_idle, "예열이 끝나지 않음")
    unlink = Path.unlink

    def _refused(path, *args, **kwargs):
        if path.name == "export.ko.pdf":
            raise PermissionError("injected")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _refused)
    second = _translate(client, job)
    _wait(_idle, "예열이 끝나지 않음")
    assert _pdfs(job) == _names(first, "") | _names(second, "")
    assert derived._WARM_QUEUE == {}


def test_translation_published_during_the_cleanup_keeps_its_pdf(client, job, monkeypatch):
    """정리가 현재 번역을 읽은 직후 더 새 번역이 공개되고 그 PDF까지 만들어진다."""
    _translate(client, job)
    _wait(_idle, "예열이 끝나지 않음")
    read, newer = publication.state_for, []

    def _then_publish(directory, lang):
        state = read(directory, lang)
        monkeypatch.setattr(publication, "state_for", read)
        newer.append(_translate(client, job))
        _wait(_idle, "예열이 끝나지 않음")
        return state

    monkeypatch.setattr(publication, "state_for", _then_publish)
    publication.prune_exports(job.dir, "ko")
    assert newer and _pdfs(job) == _names(newer[0], "")
