"""업로드 접수 상한 — 클라이언트별 횟수, 대기열 길이, 디스크의 빈 공간.

크기 상한만 있을 때는 한 클라이언트가 분당 수백 건을 올려 모든 사용자의 대기열을 몇 시간씩 채우고,
디스크가 바닥날 때까지 쌓을 수 있었다.
"""

import dataclasses
import shutil
import threading
import time
from collections import namedtuple
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from conftest import wait_done

_Usage = namedtuple("usage", "total used free")
_MB = 1024 * 1024


@contextmanager
def _app(settings, **overrides):
    from app.main import create_app

    with TestClient(create_app(dataclasses.replace(settings, **overrides))) as client:
        yield client


def _upload(client, pdf: bytes, **kwargs):
    return client.post("/api/jobs", files={"file": ("a.pdf", pdf, "application/pdf")}, **kwargs)


def _hold_worker(monkeypatch) -> threading.Event:
    """첫 잡이 끝나지 않게 붙잡는다 — 그 뒤의 잡은 모두 대기열에 남는다."""
    from app.engine.fake import FakeEngine

    release = threading.Event()
    real = FakeEngine.run_multi

    def _held(self, *args, **kwargs):
        release.wait(30)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(FakeEngine, "run_multi", _held)
    return release


def _wait_running(client, jid: str) -> None:
    deadline = time.monotonic() + 15
    while client.get(f"/api/jobs/{jid}").json()["status"] == "queued":
        assert time.monotonic() < deadline
        time.sleep(0.02)


def test_one_client_cannot_keep_uploading(settings, sample_pdf, monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    with _app(settings, upload_rate_limit_per_min=2) as client:
        assert [_upload(client, sample_pdf).status_code for _ in range(2)] == [202, 202]
        refused = _upload(client, sample_pdf)
        assert refused.status_code == 429
        assert 1 <= int(refused.headers["Retry-After"]) <= 60
        assert "다시 시도" in refused.json()["detail"]
        assert len(client.get("/api/jobs").json()["jobs"]) == 2
        # 다른 사용자는 막지 않는다 — 프록시 뒤에서도 사람마다 센다
        assert _upload(client, sample_pdf, headers={"X-Forwarded-For": "10.0.0.7"}).status_code == 202


def test_full_queue_defers_uploads_and_opens_again(settings, sample_pdf, monkeypatch):
    release = _hold_worker(monkeypatch)
    try:
        with _app(settings, max_queued_jobs=2, upload_rate_limit_per_min=4) as client:
            running = _upload(client, sample_pdf).json()["job_id"]
            _wait_running(client, running)               # 실행 중인 잡은 대기열이 아니다
            queued = [_upload(client, sample_pdf).json()["job_id"] for _ in range(2)]
            for _ in range(5):
                full = _upload(client, sample_pdf)
                assert full.status_code == 503 and int(full.headers["Retry-After"]) >= 1
                assert "대기 중인 작업" in full.json()["detail"]
            assert not list(settings.jobs_dir.glob(".incoming-*"))
            assert client.delete(f"/api/jobs/{queued[0]}").status_code in (200, 202, 204)
            # 거절된 다섯 번은 분당 횟수에 들지 않는다 — 네 번째 접수다
            assert _upload(client, sample_pdf).status_code == 202
            release.set()
            assert wait_done(client, queued[1])["status"] == "done"
    finally:
        release.set()


def test_parallel_uploads_do_not_pass_the_queue_limit_together(settings, sample_pdf, monkeypatch):
    """검증 중인 업로드는 아직 대기열에 없다 — 동시에 온 것들이 모두 빈자리를 보면 안 된다."""
    import app.api as api_mod

    release = _hold_worker(monkeypatch)
    real_probe, together = api_mod.probe_pdf, threading.Event()

    def _slow_probe(*args, **kwargs):
        together.wait(1.0)
        return real_probe(*args, **kwargs)

    try:
        with _app(settings, max_queued_jobs=3) as client:
            _wait_running(client, _upload(client, sample_pdf).json()["job_id"])
            monkeypatch.setattr(api_mod, "probe_pdf", _slow_probe)
            codes: list[int] = []
            threads = [
                threading.Thread(target=lambda: codes.append(_upload(client, sample_pdf).status_code))
                for _ in range(8)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
            assert sorted(codes) == [202] * 3 + [503] * 5
            release.set()
    finally:
        release.set()


def test_refused_file_gives_its_place_back(settings, sample_pdf, monkeypatch):
    with _app(settings, max_queued_jobs=1) as client:
        for _ in range(3):
            assert _upload(client, b"not a pdf").status_code == 400
        assert _upload(client, sample_pdf).status_code == 202


def test_low_disk_refuses_before_anything_is_stored(settings, sample_pdf, monkeypatch):
    with _app(settings) as client:
        first = _upload(client, sample_pdf).json()["job_id"]
        wait_done(client, first)
        before = sorted(p.name for p in settings.jobs_dir.iterdir())
        free = 1023 * _MB
        monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(10_000 * _MB, 0, free))
        low = _upload(client, sample_pdf)
        assert low.status_code == 507
        detail = low.json()["detail"]
        assert "저장 공간" in detail and "JOB_TTL_DAYS" in detail and "1023MB" in detail
        assert sorted(p.name for p in settings.jobs_dir.iterdir()) == before
        assert client.get(f"/api/jobs/{first}/markdown").status_code == 200

        free = 1024 * _MB
        assert _upload(client, sample_pdf).status_code == 202


def test_unreadable_free_space_does_not_stop_uploads(settings, sample_pdf, monkeypatch):
    def _broken(path):
        raise OSError("statvfs를 지원하지 않는 저장소")

    with _app(settings) as client:
        monkeypatch.setattr(shutil, "disk_usage", _broken)
        assert _upload(client, sample_pdf).status_code == 202


def test_zero_turns_each_limit_off(settings, sample_pdf, monkeypatch):
    release = _hold_worker(monkeypatch)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(100, 100, 0))
    try:
        with _app(
            settings, upload_rate_limit_per_min=0, max_queued_jobs=0, min_free_disk_mb=0,
        ) as client:
            assert [_upload(client, sample_pdf).status_code for _ in range(5)] == [202] * 5
            release.set()
    finally:
        release.set()


@pytest.mark.parametrize("raw, expected", [(None, (60, 100, 1024)), ("0", (0, 0, 0)), ("7", (7, 7, 7))])
def test_limits_come_from_the_environment(monkeypatch, raw, expected):
    from app.config import Settings

    for name in ("UPLOAD_RATE_LIMIT_PER_MIN", "MAX_QUEUED_JOBS", "MIN_FREE_DISK_MB"):
        monkeypatch.delenv(name, raising=False)
        if raw is not None:
            monkeypatch.setenv(name, raw)
    loaded = Settings.from_env()
    assert (
        loaded.upload_rate_limit_per_min, loaded.max_queued_jobs, loaded.min_free_disk_mb,
    ) == expected
