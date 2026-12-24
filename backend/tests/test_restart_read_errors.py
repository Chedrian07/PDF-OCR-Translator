"""시작할 때 잠깐 읽지 못한 작업을 손상된 작업처럼 옮기지 않는다.

jobs/.recovery로 옮긴 작업은 서버가 다시 읽지 않는다. 손상·누락이 확인된 작업만 옮기고,
권한·입출력 오류로 읽지 못한 작업은 제자리에 두어 다음 시작에서 다시 나타나게 한다.
"""

import errno
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.jobs import JobStore
from app.main import create_app


def _job(store: JobStore, status: str = "done"):
    job = store.create("문서.pdf", "multi", 72)
    (job.dir / "source.pdf").write_bytes(b"%PDF-1.4 original")
    if status == "queued":
        store.mark_submitted(job)
    else:
        store.finish(job, status)
    return job


def _files(root: Path) -> dict:
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def read_error(monkeypatch):
    """이 이름의 파일을 여는 순간 error를 낸다."""
    def install(name: str, error: int):
        path_open = Path.open

        def broken(path, *args, **kwargs):
            if path.name == name:
                raise OSError(error, os.strerror(error), str(path))
            return path_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", broken)
    return install


@pytest.mark.parametrize("error", [errno.EIO, errno.EACCES, errno.ESTALE])
def test_unreadable_metadata_is_left_for_the_next_start(settings, monkeypatch, read_error, error):
    store = JobStore(settings.jobs_dir)
    jobs = [_job(store) for _ in range(3)]
    before = _files(store.jobs_dir)
    read_error("meta.json", error)
    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/api/jobs").json()["total"] == 0
    unread = app.state.store
    monkeypatch.undo()
    assert _files(store.jobs_dir).items() >= before.items()

    app = create_app(settings)
    with TestClient(app) as client:
        listed = {job["job_id"] for job in client.get("/api/jobs").json()["jobs"]}
        assert listed == {job.id for job in jobs}
        assert app.state.store.skipped_jobs == 0
    assert (unread.skipped_jobs, unread.quarantined_jobs) == (3, 0)


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root는 권한을 무시한다")
@pytest.mark.parametrize("target", ["meta.json", "."])
def test_job_restored_with_wrong_permissions_comes_back_once_they_are_fixed(tmp_path, target):
    job = _job(JobStore(tmp_path))
    healthy = _job(JobStore(tmp_path))
    path = job.dir / target
    mode = path.stat().st_mode
    path.chmod(0)
    try:
        store = JobStore(tmp_path)
        store.load_existing()
        assert [j.id for j in store.list()] == [healthy.id]
        assert job.dir.is_dir()
        assert (store.skipped_jobs, store.quarantined_jobs) == (1, 0)
    finally:
        if job.dir.is_dir():
            path.chmod(mode)
    store = JobStore(tmp_path)
    store.load_existing()
    assert {j.id for j in store.list()} == {job.id, healthy.id}


def test_unreadable_source_does_not_fail_a_queued_job(tmp_path, monkeypatch, read_error):
    job = _job(JobStore(tmp_path), "queued")
    before = _files(tmp_path)
    read_error("source.pdf", errno.EIO)
    store = JobStore(tmp_path)
    assert store.load_existing() == [] and store.list() == []
    assert store.skipped_jobs == 1
    monkeypatch.undo()
    assert _files(tmp_path) == before
    assert [j.id for j in JobStore(tmp_path).load_existing()] == [job.id]


@pytest.mark.parametrize("marker", [".deleted-{}", "{}/.deleted"])
def test_unreadable_delete_record_neither_revives_nor_moves_the_job(
    tmp_path, monkeypatch, read_error, marker,
):
    """삭제 기록을 읽지 못하면 판단을 미룬다. 읽히는 시작에서 삭제를 마친다."""
    job = _job(JobStore(tmp_path))
    record = tmp_path / marker.format(job.id)
    if record.parent == job.dir:
        (job.dir / "meta.json").rename(record)
    else:
        record.write_text(f'{{"id": "{job.id}"}}')
    read_error(record.name, errno.EIO)
    store = JobStore(tmp_path)
    store.load_existing()
    assert store.list() == [] and store.skipped_jobs == 1
    assert (job.dir / "source.pdf").is_file() and record.exists()
    monkeypatch.undo()
    store = JobStore(tmp_path)
    store.load_existing()
    assert store.list() == [] and (store.skipped_jobs, store.quarantined_jobs) == (0, 0)
    assert not job.dir.exists() and not record.exists()


@pytest.mark.parametrize("content", [None, "{", '"\\ud800', "[" * 100_000, "directory"])
def test_invalid_metadata_is_still_quarantined_and_counted(tmp_path, content):
    healthy = _job(JobStore(tmp_path))
    broken = _job(JobStore(tmp_path))
    meta = broken.dir / "meta.json"
    meta.unlink()
    if content == "directory":
        meta.mkdir()
    elif content is not None:
        meta.write_text(content)
    for _ in range(2):  # 격리된 작업 수는 다음 시작에서도 보인다
        store = JobStore(tmp_path)
        store.load_existing()
        assert [j.id for j in store.list()] == [healthy.id]
        assert (store.skipped_jobs, store.quarantined_jobs) == (0, 1)
    assert (tmp_path / ".recovery" / broken.id / "source.pdf").is_file()


@pytest.mark.parametrize("record", ["{", "[]", '{"id": "j_000000000000"}'])
def test_job_with_an_invalid_delete_record_is_kept(tmp_path, record):
    """삭제가 확정됐다고 볼 수 없는 표식으로 원본을 지우지 않는다."""
    job = _job(JobStore(tmp_path))
    (job.dir / "meta.json").unlink()
    (job.dir / ".deleted").write_text(record)
    store = JobStore(tmp_path)
    store.load_existing()
    assert store.list() == [] and store.quarantined_jobs == 1
    assert (tmp_path / ".recovery" / job.id / "source.pdf").read_bytes() == b"%PDF-1.4 original"
