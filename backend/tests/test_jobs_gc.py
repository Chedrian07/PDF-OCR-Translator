"""리소스 상한 라운드 검증 — 잡 TTL GC(JobStore.gc_expired)·work/ 터미널 정리
및 워커 루프 내구성(JobStore.save 실패·잡 예외에도 워커가 죽지 않는다).

디스크 시계 조작: meta.json mtime을 os.utime으로 과거로 밀어 TTL 경과를 흉내낸다.
"""

import logging
import os
import threading
import time

import pytest

from app.config import Settings
from app.engine.fake import FakeEngine
from app.jobs import EventBroker, JobStore, Worker
from app.main import create_app
from app.pipeline.runner import execute_job

from conftest import make_pdf_bytes


def _make_job(store: JobStore, status: str = "done", age_days: float = 0.0):
    job = store.create("doc.pdf", "multi", dpi=72)
    job.status = status
    store.save(job)
    if age_days:
        past = time.time() - age_days * 86400
        os.utime(job.dir / "meta.json", (past, past))
    return job


# ── JobStore.gc_expired ─────────────────────────────────────────


def test_gc_removes_expired_terminal_jobs(tmp_path):
    store = JobStore(tmp_path / "jobs")
    old_done = _make_job(store, "done", age_days=10)
    old_error = _make_job(store, "error", age_days=10)
    assert store.gc_expired(7) == 2
    for job in (old_done, old_error):
        assert store.get(job.id) is None
        assert not job.dir.exists()


def test_gc_keeps_fresh_jobs(tmp_path):
    store = JobStore(tmp_path / "jobs")
    fresh = _make_job(store, "done", age_days=1)
    assert store.gc_expired(7) == 0
    assert store.get(fresh.id) is not None
    assert fresh.dir.exists()


def test_gc_never_deletes_active_jobs(tmp_path):
    """queued/running·보호(번역 스레드 활성) 잡은 아무리 오래돼도 삭제 금지.

    보호 검사는 삭제 직전 잡별 콜백 — GC 패스 도중 시작된 번역도 잡히도록."""
    store = JobStore(tmp_path / "jobs")
    running = _make_job(store, "running", age_days=100)
    queued = _make_job(store, "queued", age_days=100)
    translating = _make_job(store, "done", age_days=100)
    checked: list[str] = []

    def _is_protected(job_id: str) -> bool:
        checked.append(job_id)
        return job_id == translating.id

    assert store.gc_expired(7, is_protected=_is_protected) == 0
    assert translating.id in checked  # 콜백이 실제로 잡별 호출됨
    for job in (running, queued, translating):
        assert store.get(job.id) is not None
        assert job.dir.exists()


def test_gc_translation_activity_counts_as_activity(tmp_path):
    """OCR meta가 TTL을 넘겨도 최근 번역(state.json)이 있으면 보존한다."""
    store = JobStore(tmp_path / "jobs")
    job = _make_job(store, "done", age_days=100)
    tdir = job.dir / "translations" / "ko"
    tdir.mkdir(parents=True)
    (tdir / "state.json").write_text("{}", encoding="utf-8")  # 지금 = 신선한 번역 활동
    assert store.gc_expired(7) == 0
    assert job.dir.exists()

    # 번역 활동까지 오래되면 삭제된다
    past = time.time() - 100 * 86400
    os.utime(tdir / "state.json", (past, past))
    assert store.gc_expired(7) == 1
    assert not job.dir.exists()


def test_gc_disabled_when_ttl_zero(tmp_path):
    store = JobStore(tmp_path / "jobs")
    old = _make_job(store, "done", age_days=1000)
    assert store.gc_expired(0) == 0
    assert store.gc_expired(-1) == 0
    assert store.get(old.id) is not None
    assert old.dir.exists()


# ── work/ 터미널 정리 (runner.execute_job finally) ───────────────


def _run_fake_job(tmp_path, engine=None, pdf_bytes=None):
    store = JobStore(tmp_path / "jobs")
    job = store.create("doc.pdf", "multi", dpi=72)
    if pdf_bytes is None:
        pdf_bytes = make_pdf_bytes(pages=2, with_image=False)
    (job.dir / "source.pdf").write_bytes(pdf_bytes)
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=1,
    )
    engine = engine or FakeEngine(delay=0.0)
    engine.load()
    execute_job(job, store, EventBroker(), engine, settings, threading.Event())
    return job


def test_work_dir_removed_on_done(tmp_path):
    job = _run_fake_job(tmp_path)
    assert job.status == "done"
    assert not (job.dir / "work").exists()
    # 필요 산출물은 병합 시 이미 잡 루트로 이동돼 보존된다
    assert (job.dir / "result.md").is_file()
    assert list((job.dir / "images").glob("*.jpg"))
    assert list((job.dir / "layout").glob("*.jpg"))


def _textless_pdf_bytes(pages: int) -> bytes:
    """텍스트 레이어가 없는 PDF."""
    import pymupdf

    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=595, height=842)
    data = doc.tobytes()
    doc.close()
    return data


def test_work_dir_removed_on_error(tmp_path):
    """전 청크 실패(status=error)여도 실패 청크의 work/ 잔여물이 남지 않는다."""

    class FailingEngine(FakeEngine):
        def run_multi(self, image_paths, out_dir, sink, cancel):
            out_dir.mkdir(parents=True, exist_ok=True)  # 실패 전 부분 산출물 흉내
            raise RuntimeError("모의 실패")

    job = _run_fake_job(
        tmp_path, engine=FailingEngine(delay=0.0), pdf_bytes=_textless_pdf_bytes(2)
    )
    assert job.status == "error"
    assert not (job.dir / "work").exists()


def test_재시작_중단_잡의_work_잔여물_정리(tmp_path):
    """재시작으로 error 강등된 잡은 다시 실행되지 않아 runner의 finally가 못 돈다 —
    복원 시점에 work/를 치운다. 완료를 기록한 뒤 work/를 지우기 전에 죽은 잡도 마찬가지다."""
    store = JobStore(tmp_path / "jobs")
    interrupted = _make_job(store, "running")
    (interrupted.dir / "work" / "chunk_00").mkdir(parents=True)
    (interrupted.dir / "work" / "chunk_00" / "boxes.json").write_text("[]", encoding="utf-8")
    finished = _make_job(store, "done")
    (finished.dir / "work").mkdir()

    revived = JobStore(store.jobs_dir)
    revived.load_existing()
    assert revived.get(interrupted.id).status == "error"
    assert not (interrupted.dir / "work").exists()
    assert revived.get(finished.id).status == "done"
    assert not (finished.dir / "work").exists()


# ── 워커 루프 내구성 (Worker.run 예외 방벽) ──────────────────────


class _SaveFailingStore(JobStore):
    """지정한 잡의 save를 OSError로 실패시켜 마감 경로 붕괴(디스크 만원)를 흉내낸다."""

    def __init__(self, jobs_dir):
        super().__init__(jobs_dir)
        self.fail_ids: set[str] = set()

    def save(self, job):
        if job.id in self.fail_ids:
            raise OSError(28, "No space left on device")
        super().save(job)


def test_잡_예외에도_워커가_살아남아_다음_잡을_처리한다(tmp_path):
    """execute_job이 예외를 관통시켜도 워커 스레드가 죽으면 안 된다.

    죽으면 이후 제출된 잡이 전부 영구 queued로 남고 재시작 외에 복구 수단이 없다."""
    store = _SaveFailingStore(tmp_path / "jobs")
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=1,
    )
    engine = FakeEngine(delay=0.0)
    engine.load()
    cancel_events: dict[str, threading.Event] = {}
    worker = Worker(store, EventBroker(), engine, settings, cancel_events)

    bad = store.create("bad.pdf", "multi", dpi=72)
    (bad.dir / "source.pdf").write_bytes(make_pdf_bytes(pages=1, with_image=False))
    good = store.create("good.pdf", "multi", dpi=72)
    (good.dir / "source.pdf").write_bytes(make_pdf_bytes(pages=1, with_image=False))

    worker.submit(bad)
    store.fail_ids.add(bad.id)  # 접수 이후 실행 기록부터 실패한다
    worker.start()
    try:
        worker.submit(good)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and good.status not in ("done", "error"):
            time.sleep(0.02)
        assert good.status == "done"  # 워커가 살아남아 다음 잡을 처리했다
        assert worker.is_alive()
        assert bad.status == "error"  # 실패한 잡은 터미널로 마감(running 고착 없음)
    finally:
        worker.stop()
        worker.join(timeout=5.0)
    # finally에서 모든 경로의 Event가 정리된다 — 워커가 끝난 뒤에 본다. 잡 상태가 done이 된
    # 순간과 워커 finally의 정리 사이에 틈이 있어, 바로 보면 느린 러너(x86_64 에뮬레이션 +
    # 커버리지)에서 간헐 실패했다(P4 Linux 재현).
    assert not worker.is_alive()
    assert cancel_events == {}


def test_queued_cancellation_publishes_terminal_sse_event(tmp_path):
    """대기열에서 취소된 잡도 연결된 SSE를 종료하고 재연결 토큰을 정리한다."""
    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    engine = FakeEngine(delay=0.0)
    settings = Settings(engine="fake", device="cpu", data_dir=tmp_path / "data")
    cancel_events: dict[str, threading.Event] = {}
    worker = Worker(store, broker, engine, settings, cancel_events)
    job = store.create("canceled.pdf", "multi", dpi=72)
    broker.publish(job.id, "token", {"text": "previous output"})
    subscriber = broker.subscribe(job.id)

    # 시작 전에 큐와 취소를 준비해 타이밍에 의존하지 않고 dequeue 전 취소를 재현한다.
    # (stop()을 start() 전에 부르지 않는다 — 종료 요청 뒤 워커는 남은 대기 잡을 맡지 않는다.)
    worker.submit(job)
    cancel_events[job.id].set()
    worker.start()
    try:
        deadline = time.monotonic() + 5.0
        while job.status != "canceled" and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        worker.stop()
        worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert job.status == "canceled"
    assert not engine.loaded
    assert cancel_events == {}
    event, data = subscriber.get_nowait()
    assert event == "error"
    assert data == {"message": job.error, "canceled": True}
    broker.unsubscribe(job.id, subscriber)
    reconnected, replay, _truncated = broker.subscribe_with_replay(job.id)
    assert replay == ""
    broker.unsubscribe(job.id, reconnected)


def test_진행률_기록_실패는_잡_흐름을_깨지_않는다(tmp_path, monkeypatch, caplog):
    """save_progress는 best-effort — FileNotFoundError(삭제 경합)는 조용히, 그 외 OSError는
    경고만 남기고 삼킨다(호출자·워커로 전파 금지)."""
    store = JobStore(tmp_path / "jobs")
    job = store.create("doc.pdf", "multi", dpi=72)

    def _no_space(*_a, **_k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("app.jobs.os.replace", _no_space)
    with caplog.at_level(logging.WARNING, logger="app.jobs"):
        store.save_progress(job)  # 진행률만 예외를 흡수한다
        with pytest.raises(OSError):
            store.save(job)
    assert "잡 메타 기록 실패" in caplog.text

    monkeypatch.undo()
    caplog.clear()
    store.delete_dir(job)  # 디렉터리가 사라진 뒤의 save = 정상 경합 경로
    with caplog.at_level(logging.WARNING, logger="app.jobs"):
        store.save(job)
    assert caplog.text == ""


# ── queue_position (제출 순서) ──────────────────────────────────


def test_queue_position은_생성_순서가_아니라_제출_순서를_따른다(tmp_path):
    """create()는 업로드 시작 시점, submit()은 업로드 완료 시점이라 순서가 어긋난다.
    실제 처리 순서는 워커 큐 제출 순서이므로 위치도 그 기준이어야 한다."""
    store = JobStore(tmp_path / "jobs")
    slow = store.create("slow.pdf", "multi", dpi=72)  # 먼저 생성(대용량 업로드 중)
    fast = store.create("fast.pdf", "multi", dpi=72)
    # 아직 아무도 제출 전 — 생성 순서로 안정 정렬
    assert (store.queue_position(slow), store.queue_position(fast)) == (1, 2)

    store.mark_submitted(fast)  # 작은 파일이 먼저 업로드를 끝내 먼저 큐에 들어간다
    assert (store.queue_position(fast), store.queue_position(slow)) == (1, 2)
    store.mark_submitted(slow)
    assert (store.queue_position(fast), store.queue_position(slow)) == (1, 2)

    fast.status = "running"
    assert store.queue_position(fast) is None
    assert store.queue_position(slow) == 1


# ── 목록 응답 경량화 (Job.to_dict include_files) ─────────────────


def test_목록용_result_블록은_파일_URL을_생략한다(tmp_path):
    """include_files=False면 pages/layouts/images 디렉터리 스캔을 건너뛴다.
    키 자체는 유지 → 기존 클라이언트 계약 불변."""
    job = _run_fake_job(tmp_path)
    full = job.to_dict()["result"]
    listed = job.to_dict(include_files=False)["result"]

    assert full["pages"] and full["images"] and full["layouts"]
    assert listed["pages"] == [] and listed["images"] == [] and listed["layouts"] == []
    assert listed.keys() == full.keys()
    assert listed["markdown_url"] == full["markdown_url"]
    assert listed["has_layout"] == full["has_layout"]


# ── lifespan 배선 (main.create_app) ─────────────────────────────


def test_startup_gc_task_wired(settings):
    """Only expired trash is eligible for collection at startup."""
    from fastapi.testclient import TestClient

    settings.job_ttl_days = 7
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    old = _make_job(JobStore(settings.jobs_dir), "done", age_days=10)

    app = create_app(settings)
    other = app.state.store.create("second.pdf", "multi", 200)
    app.state.store.move_document(other.id)
    with app.state.library.connect(True) as db:
        db.execute("UPDATE documents SET purge_after=0 WHERE job_id=?", (other.id,))
    with TestClient(app) as client:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and other.dir.exists():
            time.sleep(0.02)
        assert not other.dir.exists()
        assert old.dir.exists()
        assert client.get(f"/api/jobs/{old.id}").status_code == 200


def test_startup_gc_disabled_by_default(settings):
    """기본값(JOB_TTL_DAYS=0)이면 GC 태스크가 아예 뜨지 않아 오래된 잡도 보존."""
    from fastapi.testclient import TestClient

    assert settings.job_ttl_days == 0
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    old = _make_job(JobStore(settings.jobs_dir), "done", age_days=1000)

    app = create_app(settings)
    with TestClient(app) as client:
        time.sleep(0.3)
        assert old.dir.exists()
        assert client.get(f"/api/jobs/{old.id}").status_code == 200


# ── 삭제·GC와 겹친 빌더가 되살린 고아 (concurrency-8) ────────────────────────


def test_delete_dir_marks_the_job_for_inflight_builders(tmp_path):
    """DELETE뿐 아니라 TTL GC도 delete_dir를 지난다 — 진행 중 내보내기 빌더가 끝난 뒤
    되살린 디렉터리를 스스로 치우는 근거(delete_requested)가 여기서 생긴다."""
    store = JobStore(tmp_path / "jobs")
    job = _make_job(store, "done", age_days=10)
    assert job.delete_requested is False
    assert store.gc_expired(7) == 1
    assert job.delete_requested is True


def test_restart_sweeps_orphan_job_dirs_without_meta(tmp_path):
    """meta.json 없는 잡 디렉터리(삭제 직후 끝난 빌더가 되살린 것)는 목록·GC 어디에도
    없어 영구히 남았다 — 재시작 때 잡 ID 형식인 것만 정리한다."""
    store = JobStore(tmp_path / "jobs")
    kept = _make_job(store, "done")
    orphan = store.jobs_dir / "j_0123456789ab"
    orphan.mkdir()
    (orphan / "export.ko.dual.pdf").write_bytes(b"%PDF-1.4 dual")
    foreign = store.jobs_dir / "lost+found"          # 잡이 아닌 디렉터리는 건드리지 않는다
    foreign.mkdir()

    revived = JobStore(store.jobs_dir)
    revived.load_existing()
    assert not orphan.exists()
    assert foreign.is_dir()
    assert revived.get(kept.id) is not None and kept.dir.is_dir()


# ── 재시작 시 대기 잡 복원 (pipeline-ocr-11·concurrency-12) ─────────────────────


def test_restart_keeps_submitted_queued_jobs_and_errors_the_rest(tmp_path):
    """시작도 안 한 대기 잡까지 '서버 재시작으로 중단' 오류가 돼 다시 올려야 했다.
    업로드·검증을 마치고 제출된 잡만 대기 상태로 돌려주고(원래 큐 = 제출 순서), 업로드 도중
    죽은 잡(제출 표식 없음)·원본이 사라진 잡·실행 중이던 잡은 예전처럼 오류로 마감한다."""
    store = JobStore(tmp_path / "jobs")
    pdf = make_pdf_bytes(pages=1, with_image=False)

    def _queued(name: str, created_at: str, *, submit: bool, source: bytes | None):
        job = store.create(name, "multi", dpi=72)
        job.created_at = created_at
        if source is not None:
            (job.dir / "source.pdf").write_bytes(source)
        if submit:
            store.mark_submitted(job)
        store.save(job)
        return job

    second = _queued("b.pdf", "2026-10-01T00:00:02+00:00", submit=True, source=pdf)
    first = _queued("a.pdf", "2026-10-01T00:00:01+00:00", submit=True, source=pdf)
    uploading = _queued("c.pdf", "2026-10-01T00:00:03+00:00", submit=False, source=b"%PDF-1.4")
    vanished = _queued("d.pdf", "2026-10-01T00:00:04+00:00", submit=True, source=None)
    running = _make_job(store, "running")

    revived = JobStore(store.jobs_dir)
    restored = revived.load_existing()
    # 큐 순서 = 제출 순서 — b.pdf가 생성은 늦어도(큰 파일을 먼저 올리기 시작한 경우 등) 먼저
    # 제출됐다. 예전에는 생성 순서로 돌려 재시작 뒤 대기열 위치가 뒤바뀌었다.
    assert [job.id for job in restored] == [second.id, first.id]
    for job in (first, second):
        restored_job = revived.get(job.id)
        assert restored_job.status == "queued" and restored_job.submitted
    for job in (uploading, vanished, running):
        assert revived.get(job.id).status == "error"
        assert revived.get(job.id).error == "서버 재시작으로 중단되었습니다"


def test_restart_keeps_the_queue_order_of_jobs_uploaded_in_the_same_second(tmp_path):
    """created_at은 초 단위라 같은 초에 올린 잡은 무작위 잡 ID로 순서가 갈렸다 — 재시작 전
    대기열 위치 C=1·D=2가 재시작 뒤 D=1·C=2가 되고 D가 먼저 돌았다(P4 Docker 재현)."""
    store = JobStore(tmp_path / "jobs")
    pdf = make_pdf_bytes(pages=1, with_image=False)
    jobs = [store.create(f"{n}.pdf", "multi", dpi=72) for n in range(4)]
    for job in jobs:
        job.created_at = "2026-10-02T05:34:48+00:00"
        (job.dir / "source.pdf").write_bytes(pdf)
    # 잡 ID 역순으로 제출한다 — (created_at, id) 정렬이면 정확히 거꾸로 복원된다
    submitted = sorted(jobs, key=lambda job: job.id, reverse=True)
    for job in submitted:
        store.mark_submitted(job)
    positions = [store.queue_position(job) for job in submitted]
    assert positions == [1, 2, 3, 4]

    revived = JobStore(store.jobs_dir)
    restored = revived.load_existing()
    assert [job.id for job in restored] == [job.id for job in submitted]

    # 다시 제출해도(재시작 직후 앱 조립) 같은 순서가 다음 재시작까지 이어진다
    for job in restored:
        revived.mark_submitted(job)
    assert [revived.queue_position(job) for job in restored] == [1, 2, 3, 4]
    again = JobStore(store.jobs_dir).load_existing()
    assert [job.id for job in again] == [job.id for job in submitted]


def test_restart_orders_jobs_without_a_submit_order_by_creation_time(tmp_path):
    """구버전 meta(submit_order 없음)는 예전처럼 created_at으로 복원한다 — 손상 값도 같다."""
    import json

    store = JobStore(tmp_path / "jobs")
    pdf = make_pdf_bytes(pages=1, with_image=False)
    later, earlier, broken = (store.create(f"{n}.pdf", "multi", dpi=72) for n in range(3))
    for job, created in (
        (later, "2026-10-01T00:00:09+00:00"),
        (earlier, "2026-10-01T00:00:01+00:00"),
        (broken, "2026-10-01T00:00:05+00:00"),
    ):
        job.created_at = created
        (job.dir / "source.pdf").write_bytes(pdf)
        store.mark_submitted(job)
        meta_path = job.dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if job is broken:
            meta["submit_order"] = "not-a-number"
        else:
            meta.pop("submit_order", None)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    restored = JobStore(store.jobs_dir).load_existing()
    assert [job.id for job in restored] == [earlier.id, broken.id, later.id]


def test_submit_requires_a_durable_marker(tmp_path):
    """필수 저장 실패 시 제출 순번과 제출 상태 모두 공개하지 않는다."""
    store = _SaveFailingStore(tmp_path / "jobs")
    job = store.create("doc.pdf", "multi", dpi=72)
    store.fail_ids.add(job.id)
    with pytest.raises(OSError):
        store.mark_submitted(job)
    assert not job.submitted and job.submit_seq is None


# ── 잡별 페이지 구분자 (api-jobs-6) ──────────────────────────────────────────


def test_legacy_jobs_get_the_current_separator_pinned_without_touching_ttl(tmp_path):
    """구분자 기록 전에 만든 잡에 기동 시점 값을 한 번 고정한다 — meta.json mtime(TTL GC의
    '마지막 활동' 시계)은 그대로다."""
    import json

    store = JobStore(tmp_path / "jobs")
    legacy = _make_job(store, "done", age_days=30)
    meta_path = legacy.dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("page_separator", None)                    # 구버전 meta
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    past = time.time() - 30 * 86400
    os.utime(meta_path, (past, past))
    before = meta_path.stat().st_mtime_ns

    revived = JobStore(store.jobs_dir)
    revived.load_existing(default_page_separator="\n\n***\n\n")
    assert revived.get(legacy.id).page_separator == "\n\n***\n\n"
    assert json.loads(meta_path.read_text(encoding="utf-8"))["page_separator"] == "\n\n***\n\n"
    assert meta_path.stat().st_mtime_ns == before
    assert revived.gc_expired(7) == 1                   # 보존 기한이 늘지 않았다

    pinned = JobStore(tmp_path / "jobs2")
    job = pinned.create("doc.pdf", "multi", dpi=72, page_separator="\n\n===\n\n")
    again = JobStore(pinned.jobs_dir)
    again.load_existing(default_page_separator="\n\n---\n\n")
    assert again.get(job.id).page_separator == "\n\n===\n\n"   # 기록된 값이 이긴다


def test_worker_assembles_result_md_with_the_jobs_separator(tmp_path):
    """재시작으로 다시 제출된 대기 잡이 바뀐 PAGE_SEPARATOR로 조립되면 meta와 result.md가
    어긋난다 — 워커는 잡에 고정된 값으로 조립한다."""
    store = JobStore(tmp_path / "jobs")
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=1,
    )
    engine = FakeEngine(delay=0.0)
    engine.load()
    worker = Worker(store, EventBroker(), engine, settings, {})
    job = store.create("doc.pdf", "multi", dpi=72, page_separator="\n\n=====\n\n")
    (job.dir / "source.pdf").write_bytes(make_pdf_bytes(pages=3, with_image=False))
    worker.start()
    try:
        worker.submit(job)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and job.status not in ("done", "error"):
            time.sleep(0.02)
    finally:
        worker.stop()
        worker.join(timeout=5.0)
    assert job.status == "done"
    text = (job.dir / "result.md").read_text(encoding="utf-8")
    assert text.count("\n\n=====\n\n") == 2
    assert "\n\n---\n\n" not in text
