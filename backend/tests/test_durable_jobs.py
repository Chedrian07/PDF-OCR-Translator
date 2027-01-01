"""Exercise the publication and deletion boundaries with real files and worker threads."""

import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.jobs import DeleteUncertainError, JobStore
from app.main import create_app
from conftest import wait_done


def upload(client, data):
    return client.post("/api/jobs", files={"file": ("input.pdf", data, "application/pdf")})


def test_upload_is_private_until_probe_and_commit(client, sample_pdf, monkeypatch):
    import app.api as api

    probe = api.probe_pdf
    entered = threading.Event()
    release = threading.Event()

    def held(path, max_pages):
        entered.set()
        assert release.wait(10)
        return probe(path, max_pages)

    monkeypatch.setattr(api, "probe_pdf", held)
    with ThreadPoolExecutor(1) as pool:
        response = pool.submit(upload, client, sample_pdf)
        assert entered.wait(10)
        try:
            assert client.get("/api/jobs").json()["total"] == 0
            folder = next(client.app.state.store.jobs_dir.glob(".incoming-*"))
            jid = folder.name.removeprefix(".incoming-")
            assert client.delete(f"/api/jobs/{jid}").status_code == 404
        finally:
            release.set()
        assert response.result().json()["job_id"] == jid
    assert wait_done(client, jid)["status"] == "done"


@pytest.mark.parametrize("phase", ["queued", "running", "done"])
def test_unwritable_metadata_never_reports_success(client, sample_pdf, monkeypatch, phase):
    st = client.app.state
    replace = os.replace

    def fail(src, dest):
        if Path(dest).name == "meta.json" and json.loads(Path(src).read_bytes())["status"] == phase:
            raise OSError(28, "disk full")
        return replace(src, dest)

    monkeypatch.setattr(os, "replace", fail)
    response = upload(client, sample_pdf)
    if phase == "queued":
        assert response.status_code == 507
        assert st.store.list() == [] and not st.cancel_events
        assert not list(st.store.jobs_dir.glob(".incoming-*"))
    else:
        assert response.status_code == 202
        jid = response.json()["job_id"]
        failed = wait_done(client, jid)
        assert failed["status"] == "error" and "저장" in failed["error"] and failed["result"] is None
        assert json.loads((st.store.get(jid).dir / "meta.json").read_bytes())["status"] == "error"
        assert "event: done" not in client.get(f"/api/jobs/{jid}/events").text
    monkeypatch.undo()
    next_job = upload(client, sample_pdf).json()["job_id"]
    assert wait_done(client, next_job)["status"] == "done"


@pytest.mark.parametrize("data", [None, "{", "[]", '{"id":"bad","filename":"x"}'])
def test_quarantine_keeps_source_and_result(tmp_path, data):
    folder = tmp_path / "j_0123456789ab"
    folder.mkdir()
    if data is not None:
        (folder / "meta.json").write_text(data)
    (folder / "source.pdf").write_bytes(b"%PDF")
    (folder / "result.md").write_text("retained")
    store = JobStore(tmp_path)
    assert not store.load_existing()
    assert not store.list()
    for name in ["source.pdf", "result.md"]:
        assert (tmp_path / ".recovery" / folder.name / name).stat().st_size


def test_delete_before_worker_returns_and_restart(client, sample_pdf, tmp_path, monkeypatch):
    st = client.app.state
    entered = threading.Event()
    release = threading.Event()
    original = st.engine.run_multi

    def held(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(st.engine, "run_multi", held)
    jid = upload(client, sample_pdf).json()["job_id"]
    assert entered.wait(10)
    try:
        st.store.request_delete(st.store.get(jid))
        st.cancel_events[jid].set()
        assert client.get(f"/api/jobs/{jid}").status_code == 404
        assert client.get("/api/jobs").json()["total"] == 0
        restart = JobStore(shutil.copytree(st.store.jobs_dir, tmp_path / "snapshot"))
        assert restart.load_existing() == []
        assert restart.get(jid) is None and not (restart.jobs_dir / jid).exists()
    finally:
        release.set()


def test_delete_marker_required(client, sample_pdf, monkeypatch):
    jid = upload(client, sample_pdf).json()["job_id"]
    wait_done(client, jid)
    replace = os.replace

    def fail(src, target):
        if Path(target).name.startswith(".deleted-"):
            raise OSError("full")
        return replace(src, target)

    monkeypatch.setattr(os, "replace", fail)
    store = client.app.state.store
    with pytest.raises(OSError):
        store.delete_dir(store.get(jid))
    assert client.get(f"/api/jobs/{jid}").json()["status"] == "done"


def test_loading_and_manifest_progress_are_observable(client, sample_pdf, monkeypatch):
    st = client.app.state
    entered = threading.Event()
    release = threading.Event()

    def held(cancel, on_wait):
        on_wait("device loading")
        entered.set()
        assert release.wait(10)
        st.engine.load()

    monkeypatch.setattr(st.engine, "wait_until_ready", held)
    jid = upload(client, sample_pdf).json()["job_id"]
    assert entered.wait(10)
    try:
        path = f"/api/jobs/{jid}"
        progress = client.get(path).json()["progress"]
        assert progress["phase"] == "loading" and progress["note"] == "device loading"
        first = client.get(path + "/viewer-manifest")
        pages = st.store.get(jid).dir / "pages"
        pages.mkdir()
        (pages / "page_0001.png").touch()
        updated = client.get(path + "/viewer-manifest", headers={"If-None-Match": first.headers["etag"]})
        assert updated.status_code == 200 and updated.json()["document"]["ready_page_count"] == 1
    finally:
        release.set()
    assert "note" not in wait_done(client, jid)["progress"]


def test_shutdown_cancels_and_joins_app_writers(settings):
    app = create_app(settings)
    closed = threading.Event()
    cancel = threading.Event()

    def writer():
        assert cancel.wait(10)
        assert app.state.owner_lock.held or os.name != "posix"
        closed.set()

    with TestClient(app):
        thread = threading.Thread(target=writer)
        app.state.translate_tasks[("j_0123456789ab", "ko")] = {"thread": thread, "cancel": cancel}
        app.state.writers.start(thread)
    assert closed.is_set() and not thread.is_alive()
    assert not app.state.owner_lock.held
    with pytest.raises(RuntimeError):
        app.state.writers.start(threading.Thread())
    with TestClient(create_app(settings)):
        pass


def test_restart_preserves_submission_and_isolates_unwritable_job(settings, sample_pdf, monkeypatch):
    store = JobStore(settings.jobs_dir)
    jobs = [store.create(f"{i}.pdf", "multi", 72, page_separator="\n--\n") for i in range(3)]
    for job in jobs:
        (job.dir / "source.pdf").write_bytes(sample_pdf)
        store.mark_submitted(job)
    before = [(job.dir / "meta.json").read_bytes() for job in jobs]
    replace = os.replace

    def fail_one(src, dest):
        if Path(dest) == jobs[1].dir / "meta.json":
            raise PermissionError("read-only metadata")
        return replace(src, dest)

    monkeypatch.setattr(os, "replace", fail_one)
    app = create_app(settings)
    restored = app.state.store
    assert restored.queue_positions() == {job.id: i for i, job in enumerate(jobs, 1)}
    assert [(job.dir / "meta.json").read_bytes() for job in jobs] == before
    with TestClient(app) as client:
        assert wait_done(client, jobs[2].id)["status"] == "done"
        assert restored.get(jobs[0].id).status == "done"
        failed = restored.get(jobs[1].id)
        assert failed.status == "error" and "저장" in failed.error
        assert (failed.dir / "source.pdf").read_bytes() == sample_pdf
        assert [restored.get(job.id).submit_order for job in jobs] == [job.submit_order for job in jobs]
        jid = upload(client, sample_pdf).json()["job_id"]
        assert wait_done(client, jid)["status"] == "done"
        assert restored.get(jid).submit_order > jobs[-1].submit_order


@pytest.mark.parametrize("failures", [1, 2])
@pytest.mark.parametrize("phase", ["guard", "marker"])
def test_delete_sync_retry_or_durable_rollback(client, sample_pdf, monkeypatch, failures, phase):
    from app import storage

    jid = upload(client, sample_pdf).json()["job_id"]
    wait_done(client, jid)
    store = client.app.state.store
    marker = store.jobs_dir / f".deleted-{jid}"
    sync = storage.sync_directory
    attempts = 0

    def fail(path):
        nonlocal attempts
        if path == store.jobs_dir and (phase == "guard" or marker.exists() or attempts):
            attempts += 1
            if attempts <= failures:
                raise OSError("directory sync failed")
        sync(path)

    monkeypatch.setattr(storage, "sync_directory", fail)
    deleted = failures == 1
    if deleted:
        store.delete_dir(store.get(jid))
    else:
        with pytest.raises(OSError):
            store.delete_dir(store.get(jid))
    assert attempts > failures and not marker.exists()
    assert client.get(f"/api/jobs/{jid}").status_code == (404 if deleted else 200)
    restart = JobStore(store.jobs_dir)
    restart.load_existing()
    assert (restart.get(jid) is None) == deleted
    if not deleted:
        assert (restart.get(jid).dir / "source.pdf").read_bytes() == sample_pdf


@pytest.mark.parametrize("rollback", ["unlink", "sync"])
def test_uncertain_delete_is_quarantined_and_preserved(client, sample_pdf, monkeypatch, rollback):
    from app import storage

    jid = upload(client, sample_pdf).json()["job_id"]
    wait_done(client, jid)
    store = client.app.state.store
    job = store.get(jid)
    sync = storage.sync_directory
    unlink = Path.unlink
    marker = store.jobs_dir / f".deleted-{jid}"
    confirming = False

    def fail_sync(path):
        nonlocal confirming
        if path == store.jobs_dir and (confirming or marker.exists()):
            confirming = True
            raise OSError("no directory sync")
        sync(path)

    def fail_unlink(path, **kwargs):
        if rollback == "unlink" and path == marker:
            raise OSError("no rollback")
        unlink(path, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(storage, "sync_directory", fail_sync)
        m.setattr(Path, "unlink", fail_unlink)
        with pytest.raises(DeleteUncertainError):
            store.delete_dir(store.get(jid))
        assert marker.exists() == (rollback == "unlink")
        assert store.get(jid) is None
    # A worker that held this job before the failure must never purge its data.
    store.delete_dir(job)
    restart = JobStore(store.jobs_dir)
    restart.load_existing()
    assert restart.get(jid) is None
    recovered = store.jobs_dir / ".recovery" / jid
    assert (recovered / "source.pdf").read_bytes() == sample_pdf
    assert (recovered / "result.md").stat().st_size > 0


@pytest.mark.parametrize("contents", [b"", b"{", b'{"id":"other-job"}'])
def test_restart_preserves_files_when_delete_intent_cannot_be_verified(tmp_path, contents):
    store = JobStore(tmp_path)
    job = store.create("doc.pdf", "multi", 72)
    (job.dir / "source.pdf").write_bytes(b"%PDF-original")
    (store.jobs_dir / f".deleted-{job.id}").write_bytes(contents)
    restarted = JobStore(tmp_path)
    restarted.load_existing()
    assert restarted.get(job.id) is None
    assert (tmp_path / ".recovery" / job.id / "source.pdf").read_bytes() == b"%PDF-original"


def test_failed_quarantine_move_has_priority_over_a_stale_tombstone(client, sample_pdf, monkeypatch):
    from app import storage

    jid = upload(client, sample_pdf).json()["job_id"]
    wait_done(client, jid)
    store = client.app.state.store
    directory = store.jobs_dir / jid
    marker = store.jobs_dir / f".deleted-{jid}"
    sync, unlink, rename = storage.sync_directory, Path.unlink, Path.rename

    def fail_sync(path):
        if path == store.jobs_dir and marker.exists():
            raise OSError("directory sync unavailable")
        sync(path)

    def fail_unlink(path, **kwargs):
        if path == marker:
            raise OSError("rollback unavailable")
        unlink(path, **kwargs)

    def fail_rename(path, target):
        if path == directory:
            raise OSError("quarantine unavailable")
        return rename(path, target)

    with monkeypatch.context() as m:
        m.setattr(storage, "sync_directory", fail_sync)
        m.setattr(Path, "unlink", fail_unlink)
        m.setattr(Path, "rename", fail_rename)
        with pytest.raises(DeleteUncertainError):
            store.delete_dir(store.get(jid))
        assert marker.exists()
        assert (directory / "source.pdf").read_bytes() == sample_pdf
        assert client.get(f"/api/jobs/{jid}").status_code == 404

    restarted = JobStore(store.jobs_dir)
    restarted.load_existing()
    assert restarted.get(jid) is None
    assert (store.jobs_dir / ".recovery" / jid / "source.pdf").read_bytes() == sample_pdf


@pytest.mark.parametrize("when", [1, 2])
def test_storage_becomes_read_only_after_delete_marker_replacement(client, sample_pdf, monkeypatch, when):
    """An I/O fault can prevent *all* fallback writes until after a restart."""
    from app import storage

    jid = upload(client, sample_pdf).json()["job_id"]
    wait_done(client, jid)
    store = client.app.state.store
    readonly = False
    root_syncs = 0
    sync, unlink, rename, replace = storage.sync_directory, Path.unlink, Path.rename, os.replace

    def fail_after_replace(path):
        nonlocal readonly, root_syncs
        if path == store.jobs_dir:
            root_syncs += 1
            if root_syncs >= when:
                readonly = True
                raise OSError("filesystem became read-only")
        sync(path)

    def if_writable(action):
        def guarded(*args, **kwargs):
            if readonly:
                raise PermissionError("read-only filesystem")
            return action(*args, **kwargs)
        return guarded

    with monkeypatch.context() as m:
        m.setattr(storage, "sync_directory", fail_after_replace)
        m.setattr(Path, "unlink", if_writable(unlink))
        m.setattr(Path, "rename", if_writable(rename))
        m.setattr(os, "replace", if_writable(replace))
        with pytest.raises(DeleteUncertainError):
            store.delete_dir(store.get(jid))
        assert (store.jobs_dir / jid / "source.pdf").read_bytes() == sample_pdf
    restarted = JobStore(store.jobs_dir)
    restarted.load_existing()
    assert restarted.get(jid) is None
    assert (store.jobs_dir / ".recovery" / jid / "source.pdf").read_bytes() == sample_pdf


@pytest.mark.parametrize("phase", ["replace", "sync"])
def test_delete_confirmation_failure_rolls_back_the_prepared_marker(client, sample_pdf, monkeypatch, phase):
    from app import storage

    jid = upload(client, sample_pdf).json()["job_id"]
    wait_done(client, jid)
    store = client.app.state.store
    marker = store.jobs_dir / f".deleted-{jid}"
    guard = store.jobs_dir / f".delete-pending-{jid}"
    sync, replace = storage.sync_directory, os.replace

    def fail_confirmation(src, dst):
        if phase == "replace" and dst == marker:
            assert guard.is_file()
            raise OSError("cannot confirm")
        return replace(src, dst)

    def fail_confirmation_sync(path):
        if phase == "sync" and path == store.jobs_dir and marker.exists():
            assert guard.is_file()
            raise OSError("cannot sync confirmation")
        sync(path)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", fail_confirmation)
        m.setattr(storage, "sync_directory", fail_confirmation_sync)
        with pytest.raises(OSError):
            store.delete_dir(store.get(jid))
    assert not marker.exists() and not guard.exists()
    assert client.get(f"/api/jobs/{jid}").status_code == 200
    restarted = JobStore(store.jobs_dir)
    restarted.load_existing()
    assert (restarted.get(jid).dir / "source.pdf").read_bytes() == sample_pdf


def test_files_of_interrupted_writes_are_removed_at_the_next_start(client, sample_pdf):
    """프로세스가 죽으면 쓰다 만 임시 파일이 남는다 — 이 프로그램이 짓는 이름과 정확히 같은 것만 치운다."""
    jid = upload(client, sample_pdf).json()["job_id"]
    wait_done(client, jid)
    store = client.app.state.store
    root = store.jobs_dir / jid
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    activity = (root / "meta.json").stat().st_mtime_ns
    unique = "0123456789abcdef" * 2
    run = root / "translations" / "ko" / "runs" / unique
    leftovers = [
        *(root / f".{name}.{unique}.tmp" for name in (
            "meta.json", "resume.json", "result.pages.json", "archive", "archive.original", "layout",
            "export.ko", "export.ko.dual")),
        root / ".result.md.tmp", root / ".layout.json.tmp", root / "images" / ".boxes.json.tmp",
        root / "pages" / f".render_failures.json.{unique}.tmp",
        root / "translations" / "ko" / f".state.json.{unique}.tmp",
        run / f".published.json.{unique}.tmp",
        run / "rendered" / f".ko.{unique}.tmp" / "page_0001.png",
        root / ".page-retry-a1b2_c3d" / "page_0001.png",
        root / "resume.json", root / "work" / "chunk_00" / "result.md",
    ]
    kept = [
        root / "note.tmp", root / ".note.tmp", root / f"meta.json.{unique}.tmp",
        root / f".meta.json.{unique[:-1]}.tmp", root / f".meta.json.{unique}.tmp.txt",
        root / ".page-retry", run / "result.ko.md",
    ]
    outside = store.jobs_dir / f".meta.json.{unique}.tmp"
    for path in [*leftovers, *kept, outside]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"left")
    linked = store.jobs_dir.parent / "linked"
    linked.mkdir()
    (linked / f".x.{unique}.tmp").write_bytes(b"not ours")
    (root / "elsewhere").symlink_to(linked, target_is_directory=True)

    restarted = JobStore(store.jobs_dir)
    assert restarted.load_existing() == []
    assert restarted.get(jid).status == "done"
    assert [path for path in leftovers if path.exists()] == []
    assert all(path.read_bytes() == b"left" for path in [*kept, outside])
    assert (linked / f".x.{unique}.tmp").exists()
    assert not (root / "work").exists() and not (root / ".page-retry-a1b2_c3d").exists()
    assert {path: path.read_bytes() for path in before} == before
    assert (root / "meta.json").stat().st_mtime_ns == activity


def test_a_canceled_job_keeps_the_point_to_continue_from(tmp_path):
    store = JobStore(tmp_path)
    job = store.create("a.pdf", "multi", 72)
    (job.dir / "source.pdf").write_bytes(b"%PDF-1.4")
    (job.dir / "resume.json").write_text("{}", encoding="utf-8")
    (job.dir / "work").mkdir()
    store.finish(job, "canceled", "취소")
    restarted = JobStore(tmp_path)
    restarted.load_existing()
    assert restarted.get(job.id).retryable()
    assert (job.dir / "resume.json").is_file() and not (job.dir / "work").exists()
