"""/api/health의 저장 공간·격리 작업 — 디스크가 차서 업로드가 막히기 전에, 목록에서 사라진 작업이 있을 때 알린다."""

import dataclasses
import errno
import shutil
import threading
import time
from collections import namedtuple

from fastapi.testclient import TestClient

from app.jobs import JobStore
from app.main import create_app

_Usage = namedtuple("usage", "total used free")
_MB = 1024 * 1024


def _health(client) -> dict:
    response = client.get("/api/health")
    assert response.status_code == 200
    return response.json()


def test_health_reports_the_free_space_of_the_job_directory(settings, monkeypatch):
    real = shutil.disk_usage(settings.data_dir.parent)
    with TestClient(create_app(dataclasses.replace(settings, min_free_disk_mb=100))) as client:
        storage = _health(client)["storage"]
        assert storage["total_bytes"] == real.total and 0 < storage["free_bytes"] <= real.total
        assert storage["min_free_bytes"] == 100 * _MB

        asked = []
        monkeypatch.setattr(
            shutil, "disk_usage", lambda path: asked.append(path) or _Usage(500 * _MB, 0, 100 * _MB - 1))
        assert _health(client)["storage"] == {
            "free_bytes": 100 * _MB - 1, "total_bytes": 500 * _MB,
            "min_free_bytes": 100 * _MB, "low": True,
        }
        assert asked == [settings.jobs_dir]
        monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(500 * _MB, 0, 100 * _MB))
        assert _health(client)["storage"]["low"] is False


def test_a_switched_off_floor_is_never_low(settings, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(500, 500, 0))
    with TestClient(create_app(dataclasses.replace(settings, min_free_disk_mb=0))) as client:
        storage = _health(client)["storage"]
        assert (storage["min_free_bytes"], storage["low"]) == (0, False)


def test_health_survives_unreadable_storage(client, monkeypatch):
    def broken(path):
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(shutil, "disk_usage", broken)
    body = _health(client)
    assert body["status"] == "ok" and body["storage"] is None


def test_health_answers_while_the_storage_does_not(client, monkeypatch):
    """끊긴 네트워크 공유에서는 statvfs가 돌아오지 않는다 — 폴링마다 스레드가 하나씩 묶이면 안 된다."""
    release, calls = threading.Event(), []

    def hung(path):
        calls.append(path)
        release.wait(30)
        return _Usage(500 * _MB, 0, 400 * _MB)

    monkeypatch.setattr(shutil, "disk_usage", hung)
    try:
        started = time.monotonic()
        assert [_health(client)["storage"] for _ in range(3)] == [None] * 3
        assert time.monotonic() - started < 15
        assert len(calls) == 1
    finally:
        release.set()
    deadline = time.monotonic() + 10
    while (storage := _health(client)["storage"]) is None:
        assert time.monotonic() < deadline
    assert storage["free_bytes"] == 400 * _MB


def test_health_counts_jobs_missing_from_the_list(settings, monkeypatch):
    with TestClient(create_app(settings)) as client:
        body = _health(client)
        assert (body["quarantined_jobs"], body["skipped_jobs"]) == (0, 0)

    store = JobStore(settings.jobs_dir)
    damaged, unreadable, fine = (store.create(f"{name}.pdf", "multi", 72) for name in "abc")
    for job in (damaged, unreadable, fine):
        store.finish(job, "done")
    (damaged.dir / "meta.json").write_text("{", encoding="utf-8")
    read = type(fine.dir).read_text

    def broken(path, *args, **kwargs):
        if path == unreadable.dir / "meta.json":
            raise OSError(errno.EIO, "injected")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(type(fine.dir), "read_text", broken)
    with TestClient(create_app(settings)) as client:
        body = _health(client)
        assert (body["quarantined_jobs"], body["skipped_jobs"]) == (1, 1)
        assert client.get("/api/jobs").json()["total"] == 1

    # 저장소가 돌아오면 건너뛴 작업은 다시 보이고, 격리한 작업은 다음 시작에도 센다
    monkeypatch.undo()
    with TestClient(create_app(settings)) as client:
        body = _health(client)
        assert (body["quarantined_jobs"], body["skipped_jobs"]) == (1, 0)
        assert client.get("/api/jobs").json()["total"] == 2


def test_health_does_not_wait_for_the_job_list(client):
    """작업 삭제가 느린 저장소를 기다리는 동안에도 답한다."""
    answered = threading.Event()
    with client.app.state.store._lock:
        thread = threading.Thread(target=lambda: (client.get("/api/health"), answered.set()), daemon=True)
        thread.start()
        assert answered.wait(10)
    thread.join(10)
