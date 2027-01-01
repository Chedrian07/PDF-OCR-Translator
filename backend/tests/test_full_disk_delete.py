"""빈 공간이 없어도 작업을 지울 수 있어야 한다 — 삭제가 공간을 되찾는 유일한 방법이다.

삭제 표식을 새로 쓰려면 공간이 필요하다. 디스크가 꽉 차면 DELETE와 TTL 정리가 모두 실패해
서버 안에서는 복구할 수 없었다. 새 파일을 쓰지 않는 기록으로도 재시작 뒤 되살아나지 않고,
늦게 끝나는 워커의 파일을 먼저 지우지 않아야 한다.
"""

import errno
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import wait_done

from app import storage
from app.jobs import DeleteUncertainError, JobStore


def _upload(client, data) -> str:
    response = client.post("/api/jobs", files={"file": ("a.pdf", data, "application/pdf")})
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def _done(client, data) -> str:
    jid = _upload(client, data)
    assert wait_done(client, jid)["status"] == "done"
    return jid


@pytest.fixture
def full_disk(monkeypatch):
    """새 파일에 한 바이트도 쓸 수 없는 디스크. fill()을 부른 뒤부터 적용된다."""
    path_open = Path.open

    def no_space(path, mode="r", *args, **kwargs):
        if any(flag in mode for flag in "wxa"):
            raise OSError(code, os.strerror(code), str(path))
        return path_open(path, mode, *args, **kwargs)

    code = errno.ENOSPC

    def fill(error=errno.ENOSPC):
        nonlocal code
        code = error
        monkeypatch.setattr(Path, "open", no_space)

    return fill


@pytest.mark.parametrize("error", [errno.ENOSPC, errno.EDQUOT])
def test_delete_and_ttl_cleanup_work_without_free_space(client, sample_pdf, full_disk, error):
    store = client.app.state.store
    deleted, expired = _done(client, sample_pdf), _done(client, sample_pdf)
    old = time.time() - 9 * 86400
    os.utime(store.get(expired).dir / "meta.json", (old, old))
    full_disk(error)

    store.delete_dir(store.get(deleted))
    store.library = None  # Legacy store TTL still uses the durable purge path.
    assert store.gc_expired(7) == 1
    for jid in (deleted, expired):
        assert client.get(f"/api/jobs/{jid}").status_code == 404
        assert not (store.jobs_dir / jid).exists()
    assert JobStore(store.jobs_dir).load_existing() == []
    assert not (store.jobs_dir / ".recovery").exists()


def test_running_job_is_deleted_on_a_full_disk_only_after_the_worker_let_go(
    client, sample_pdf, tmp_path, monkeypatch, full_disk,
):
    st = client.app.state
    entered, release = threading.Event(), threading.Event()
    run = st.engine.run_multi

    def held(*args, **kwargs):
        entered.set()
        assert release.wait(30)
        return run(*args, **kwargs)

    monkeypatch.setattr(st.engine, "run_multi", held)
    jid = _upload(client, sample_pdf)
    assert entered.wait(30)
    directory = st.store.get(jid).dir
    full_disk()
    try:
        st.store.request_delete(st.store.get(jid))
        st.cancel_events[jid].set()
        assert client.get("/api/jobs").json()["total"] == 0
        assert (directory / "source.pdf").read_bytes() == sample_pdf   # 워커가 아직 쓴다
        # 이 순간 서버가 죽어도 다음 시작은 작업을 되살리지 않고 마저 지운다
        snapshot = JobStore(shutil.copytree(st.store.jobs_dir, tmp_path / "snapshot",
                                            copy_function=os.link))
        assert snapshot.load_existing() == [] and snapshot.list() == []
        assert not (snapshot.jobs_dir / jid).exists()
    finally:
        release.set()
    deadline = time.monotonic() + 30
    while directory.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not directory.exists()
    assert st.worker.is_alive()


@pytest.mark.parametrize("removed", [0, 2])
def test_interrupted_removal_is_finished_at_the_next_start(
    client, sample_pdf, monkeypatch, full_disk, removed,
):
    """파일을 몇 개 지우다 죽어도 남은 디렉터리를 새 작업이나 복구 대상으로 보지 않는다."""
    jid = _done(client, sample_pdf)
    store = client.app.state.store
    full_disk()
    left = removed
    unlink, rmtree = Path.unlink, shutil.rmtree

    def dying(action):
        def run(path, *args, **kwargs):
            nonlocal left
            # 삭제가 확정된 뒤의 파일 정리만 멈춘다
            if store.get(jid) is None and Path(path).is_relative_to(store.jobs_dir / jid):
                if left == 0:
                    raise OSError(errno.EIO, "stopped")
                left -= 1
            return action(path, *args, **kwargs)
        return run

    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", dying(unlink))
        m.setattr(shutil, "rmtree", dying(rmtree))
        store.delete_dir(store.get(jid))
        assert (store.jobs_dir / jid).exists()
    restarted = JobStore(store.jobs_dir)
    restarted.load_existing()
    assert restarted.list() == []
    assert not (store.jobs_dir / jid).exists()
    assert not (store.jobs_dir / ".recovery").exists()


def test_removal_that_loses_its_record_last_is_still_finished(tmp_path, monkeypatch):
    """비운 디렉터리에서 안쪽 표식까지 지운 뒤 멈춰도 복구할 작업으로 옮기지 않는다."""
    job = JobStore(tmp_path).create("a.pdf", "multi", 72)
    (job.dir / "source.pdf").write_bytes(b"%PDF-1.4 original")
    (job.dir / "meta.json").rename(job.dir / ".deleted")

    def dying(path, *_args, **_kwargs):
        assert [p.name for p in Path(path).iterdir()] == [".deleted"]
        (Path(path) / ".deleted").unlink()
        raise OSError(errno.EIO, "stopped")

    with monkeypatch.context() as m:
        m.setattr(shutil, "rmtree", dying)
        JobStore(tmp_path).load_existing()
    assert list(job.dir.iterdir()) == []
    store = JobStore(tmp_path)
    assert store.load_existing() == [] and store.list() == []
    assert store.quarantined_jobs == 0
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("rollback", [True, False])
def test_unconfirmed_delete_on_a_full_disk_keeps_the_job(
    client, sample_pdf, monkeypatch, full_disk, rollback,
):
    """기록의 동기화를 확인하지 못하면 204를 주지 않고 파일을 보존한다."""
    jid = _done(client, sample_pdf)
    store = client.app.state.store
    directory = store.jobs_dir / jid
    full_disk()
    failures = 0

    def fail_sync(path):
        nonlocal failures
        if path == directory and (failures or (directory / ".deleted").exists()):
            failures += 1
            if failures == 1 or not rollback:
                raise OSError(errno.EIO, "directory sync failed")

    with monkeypatch.context() as m:
        m.setattr(storage, "sync_directory", fail_sync)
        with pytest.raises(OSError):
            store.delete_dir(store.get(jid))
    assert client.get(f"/api/jobs/{jid}").status_code == (200 if rollback else 404)
    restarted = JobStore(store.jobs_dir)
    restarted.load_existing()
    assert (restarted.get(jid) is not None) == rollback
    kept = directory if rollback else store.jobs_dir / ".recovery" / jid
    assert (kept / "source.pdf").read_bytes() == sample_pdf
    assert json.loads((kept / "meta.json").read_bytes())["status"] == "done"


def test_full_disk_turning_read_only_never_purges_an_unconfirmed_delete(
    client, sample_pdf, monkeypatch, full_disk,
):
    """삭제 기록 직후 읽기 전용이 되면 되돌리지도 격리하지도 못한다. 실패로 답한 삭제를
    다음 시작이 확정된 것으로 보고 파일을 지우면 안 된다."""
    jid = _done(client, sample_pdf)
    store = client.app.state.store
    directory = store.jobs_dir / jid
    full_disk()
    readonly = False

    def fail_sync(path):
        nonlocal readonly
        if (directory / ".deleted").exists():
            readonly = True
            raise OSError(errno.EIO, "filesystem became read-only")

    def if_writable(action):
        def guarded(*args, **kwargs):
            if readonly:
                raise OSError(errno.EROFS, os.strerror(errno.EROFS))
            return action(*args, **kwargs)
        return guarded

    with monkeypatch.context() as m:
        m.setattr(storage, "sync_directory", fail_sync)
        for name in ("rename", "unlink", "mkdir"):
            m.setattr(Path, name, if_writable(getattr(Path, name)))
        with pytest.raises(DeleteUncertainError):
            store.delete_dir(store.get(jid))
        assert (directory / "source.pdf").read_bytes() == sample_pdf
    restarted = JobStore(store.jobs_dir)
    restarted.load_existing()
    assert restarted.get(jid) is None
    assert (store.jobs_dir / ".recovery" / jid / "source.pdf").read_bytes() == sample_pdf


def test_full_disk_without_hard_links_can_still_delete(client, sample_pdf, monkeypatch, full_disk):
    jid = _done(client, sample_pdf)
    full_disk()

    def unsupported(*_args, **_kwargs):
        raise OSError(errno.EPERM, os.strerror(errno.EPERM))

    monkeypatch.setattr(os, "link", unsupported)
    store = client.app.state.store
    store.delete_dir(store.get(jid))
    assert not (client.app.state.store.jobs_dir / jid).exists()


def test_delete_that_cannot_be_recorded_explains_what_to_check(client, sample_pdf, monkeypatch):
    jid = _done(client, sample_pdf)

    def read_only(*_args):
        raise OSError(errno.EROFS, os.strerror(errno.EROFS))

    with monkeypatch.context() as m:
        m.setattr(client.app.state.library, "transition", read_only)
        response = client.delete(f"/api/jobs/{jid}")
    assert response.status_code == 507
    assert "기록" in response.json()["detail"]
    assert client.get(f"/api/jobs/{jid}").json()["status"] == "done"


_FULL_TMPFS = r'''
import os, sys, time
from pathlib import Path

sys.path.insert(0, "tests")
from conftest import make_pdf_bytes, wait_done
from fastapi.testclient import TestClient

from app.config import Settings
from app.jobs import JobStore
from app.main import create_app

root = Path(sys.argv[1])


def free():
    stat = os.statvfs(root)
    return stat.f_bavail * stat.f_frsize


app = create_app(Settings(
    engine="fake", device="cpu", data_dir=root, preload_model=False, fake_delay=0.0,
    min_free_disk_mb=0,  # 8MB 디스크라 업로드의 빈 공간 하한을 끈다
))
with TestClient(app) as client:
    jobs = []
    for _ in range(4):
        r = client.post("/api/jobs", files={"file": ("a.pdf", make_pdf_bytes(), "application/pdf")})
        assert r.status_code == 202, r.text
        jobs.append(r.json()["job_id"])
        assert wait_done(client, jobs[-1])["status"] == "done"
    store = app.state.store
    old = time.time() - 9 * 86400
    os.utime(store.get(jobs[0]).dir / "meta.json", (old, old))

    def fill(name):
        with open(root / name, "wb", buffering=0) as filler:
            for size in (4096, 1):
                try:
                    while filler.write(b"x" * size):
                        pass
                except OSError:
                    pass
        assert free() == 0

    store.library = None  # Simulate a pre-library store for the legacy TTL test.
    fill("filler-1")
    assert store.gc_expired(7) == 1
    assert free() > 0
    fill("filler-2")
    for n, jid in enumerate(jobs[1:3]):
        store.delete_dir(store.get(jid))
        assert free() > 0
        fill(f"filler-{n + 3}")
    left = sorted(p.name for p in store.jobs_dir.glob("j_*"))
    assert left == [jobs[3]], left
app.state.owner_lock.release()
restarted = JobStore(root / "jobs")
restarted.load_existing()
assert [job.id for job in restarted.list()] == [jobs[3]]
print("ok")
'''


def test_delete_frees_a_really_full_filesystem(tmp_path):
    """크기를 제한한 tmpfs를 실제로 채운다 — 사용자 네임스페이스를 쓸 수 있을 때만 돈다."""
    unshare = shutil.which("unshare")
    mount = ["sh", "-c", 'mount -t tmpfs -o size=8m tmpfs "$0" && exec "$@"', str(tmp_path)]
    if unshare is None or subprocess.run(
        [unshare, "-Urm", *mount, "true"], capture_output=True, timeout=30,
    ).returncode:
        pytest.skip("권한 없이 tmpfs를 마운트할 수 없는 환경")
    result = subprocess.run(
        [unshare, "-Urm", *mount, sys.executable, "-c", _FULL_TMPFS, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-3000:]
