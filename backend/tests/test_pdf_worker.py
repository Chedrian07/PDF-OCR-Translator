"""PDF 워커 풀 계약 — 별도 프로세스 실행·시간 상한·비정상 종료 격리·취소·종료.

MuPDF 작업을 서버 프로세스 밖으로 옮긴 이유(감사 A11: security-2·concurrency-2/3·
pdf-export-9·gap1-metal-real-e2e-2)가 실제로 성립하는지 실제 spawn 워커로 확인한다.
보조 작업은 tests/pdf_worker_tasks.py에 있다(워커가 'pdf_worker_tasks:함수'로 임포트).
"""

from __future__ import annotations

import multiprocessing
import os
import pickle
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from app.pipeline import pdf_worker
from app.pipeline.pdf_worker import (
    PdfPageQuarantined,
    PdfWorkerBusy,
    PdfWorkerCanceled,
    PdfWorkerCrashed,
    PdfWorkerRemoteError,
    PdfWorkerTimeout,
)


@dataclass(frozen=True)
class _Payload:
    name: str
    path: Path
    data: bytes


def _pdf_children() -> list:
    return [p for p in multiprocessing.active_children() if p.name.startswith("pdf-")]


def _wait_no_children(timeout: float = 5.0) -> list:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        left = _pdf_children()
        if not left:
            return []
        time.sleep(0.05)
    return _pdf_children()


# ── inline 모드(테스트 세션 기본) ─────────────────────────────────────────


def test_inline_mode_runs_in_the_calling_process():
    assert pdf_worker.mode() == pdf_worker.MODE_INLINE
    assert pdf_worker.run("pdf_worker_tasks:pid", timeout=5) == os.getpid()
    assert pdf_worker.run("pdf_worker_tasks:in_worker", timeout=5) is False
    # 작업이 자기 루프에서 취소를 확인하도록 콜백을 키워드로 넘긴다(프로세스 모드에서는
    # 부모가 워커를 끝내 같은 효과를 낸다)
    assert pdf_worker.run(
        "pdf_worker_tasks:sees_cancel", timeout=5, cancel=lambda: True,
        cancel_kwarg="should_cancel",
    ) is True
    assert pdf_worker.pool_stats()["pools"] == {}  # 프로세스를 하나도 띄우지 않았다


def test_mode_env_typo_falls_back_to_process(monkeypatch, caplog):
    monkeypatch.setenv("PDF_WORKER_MODE", "inlnie")
    assert pdf_worker.mode() == pdf_worker.MODE_PROCESS


def test_timeouts_and_limits_follow_env(monkeypatch):
    monkeypatch.setenv("PDF_PAGE_TIMEOUT_S", "12.5")
    monkeypatch.setenv("PDF_EXPORT_BUILD_TIMEOUT_S", "0")
    monkeypatch.setenv("PDF_MAX_PAGE_CONTENT_MB", "8")
    monkeypatch.setenv("PDF_MAX_PAGE_XOBJECT_CALLS", "abc")
    assert pdf_worker.page_timeout() == 12.5
    assert pdf_worker.export_build_timeout() is None  # 0 이하 = 상한 없음
    assert pdf_worker.max_page_content_bytes() == 8 * 1024 * 1024
    assert pdf_worker.max_page_xobject_calls() == 2_000_000  # 오타는 기본값으로


# ── process 모드 ──────────────────────────────────────────────────────────


def test_tasks_run_in_a_persistent_child_process(pdf_worker_processes):
    first = pdf_worker.run("pdf_worker_tasks:pid", timeout=30)
    second = pdf_worker.run("pdf_worker_tasks:pid", timeout=30)
    assert first == second != os.getpid()  # 같은 상주 워커를 재사용한다
    assert pdf_worker.run("pdf_worker_tasks:in_worker", timeout=30) is True
    stats = pdf_worker.pool_stats()
    assert stats["mode"] == "process"
    ocr = stats["pools"]["ocr"]
    assert ocr["spawned"] == 1 and ocr["tasks"] == 3 and ocr["workers"] == 1


def test_arguments_results_and_exceptions_round_trip(pdf_worker_processes, tmp_path):
    payload = _Payload("한글", tmp_path / "a.pdf", b"\x00\xff" * 10)
    assert pdf_worker.run("pdf_worker_tasks:echo", (payload,), timeout=30) == payload

    with pytest.raises(ValueError, match="사용자 메시지") as info:
        pdf_worker.run("pdf_worker_tasks:raise_value_error", ("사용자 메시지",), timeout=30)
    # 워커 쪽 traceback이 원인 사슬로 붙는다(서버 로그에서 추적 가능)
    assert "raise_value_error" in str(info.value.__cause__)

    with pytest.raises(PdfWorkerRemoteError, match="_NeedsTwoArgs: left/right"):
        pdf_worker.run("pdf_worker_tasks:raise_unpicklable", timeout=30)
    with pytest.raises(PdfWorkerRemoteError, match="부모 프로세스로 보낼 수 없습니다"):
        pdf_worker.run("pdf_worker_tasks:return_unpicklable", timeout=30)

    # 작업 예외는 워커를 죽이지 않는다 — 같은 워커가 계속 쓰인다
    ocr = pdf_worker.pool_stats()["pools"]["ocr"]
    assert ocr["spawned"] == 1 and ocr["crashes"] == 0


def test_timeout_kills_the_worker_and_the_next_call_respawns(pdf_worker_processes):
    before = pdf_worker.run("pdf_worker_tasks:pid", timeout=30)
    started = time.monotonic()
    with pytest.raises(PdfWorkerTimeout):
        pdf_worker.run("pdf_worker_tasks:sleep", (30,), timeout=0.5)
    assert time.monotonic() - started < 5  # 30초 작업을 끝까지 기다리지 않는다
    after = pdf_worker.run("pdf_worker_tasks:pid", timeout=30)
    assert after != before
    ocr = pdf_worker.pool_stats()["pools"]["ocr"]
    assert ocr["timeouts"] == 1 and ocr["spawned"] == 2


@pytest.mark.parametrize(
    ("target", "args", "exitcode"),
    [
        ("pdf_worker_tasks:exit_now", (3,), 3), ("pdf_worker_tasks:segfault", (), -11),
        # 바쁜 장비에서는 신호가 온 뒤에도 늦게 끝난다
        ("pdf_worker_tasks:close_then_exit", ("pipe", 3, 1.5), 3),
        ("pdf_worker_tasks:close_then_exit", ("sentinel", 3, 0.3), 3),
    ],
)
def test_crash_is_isolated_to_the_worker(pdf_worker_processes, target, args, exitcode):
    with pytest.raises(PdfWorkerCrashed) as info:
        pdf_worker.run(target, args, timeout=30)
    assert info.value.exitcode == exitcode
    # 서버(이 프로세스)는 멀쩡하고 다음 작업은 새 워커가 처리한다
    assert pdf_worker.run("pdf_worker_tasks:echo", ("ok",), timeout=30) == "ok"
    assert pdf_worker.pool_stats()["pools"]["ocr"]["crashes"] == 1


@pytest.mark.parametrize("what", ["pipe", "sentinel"])
def test_a_worker_that_starts_to_exit_but_hangs_is_killed(pdf_worker_processes, monkeypatch, what):
    monkeypatch.setattr(pdf_worker, "_EXIT_GRACE_S", 0.3)
    started = time.monotonic()
    with pytest.raises(PdfWorkerCrashed) as info:
        pdf_worker.run("pdf_worker_tasks:close_then_exit", (what, 3, 60), timeout=30)
    assert info.value.exitcode == -15 and time.monotonic() - started < 10
    assert pdf_worker.run("pdf_worker_tasks:echo", ("ok",), timeout=30) == "ok"


def test_cancel_stops_a_running_task_promptly(pdf_worker_processes):
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(PdfWorkerCanceled):
        pdf_worker.run("pdf_worker_tasks:sleep", (30,), timeout=60, cancel=cancel.is_set)
    assert time.monotonic() - started < 3
    assert pdf_worker.run("pdf_worker_tasks:echo", (1,), timeout=30) == 1


def test_pools_are_separate_and_run_in_parallel(pdf_worker_processes, monkeypatch):
    monkeypatch.setenv("PDF_EXPORT_MAX_CONCURRENT", "2")
    pdf_worker.run("pdf_worker_tasks:pid", pool="export", timeout=30)  # 워커 기동 비용 제외
    pdf_worker.run("pdf_worker_tasks:pid", pool="ocr", timeout=30)
    results: list[int] = []

    def _job(pool: str) -> None:
        results.append(pdf_worker.run("pdf_worker_tasks:sleep", (1.0,), pool=pool, timeout=30))

    threads = [threading.Thread(target=_job, args=(p,)) for p in ("export", "export", "ocr")]
    started = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.monotonic() - started
    assert len(set(results)) == 3  # 세 작업이 세 프로세스에서
    assert elapsed < 2.5, elapsed  # 직렬이면 3초 — 서로 기다리지 않았다
    pools = pdf_worker.pool_stats()["pools"]
    assert pools["export"]["workers"] == 2 and pools["ocr"]["workers"] == 1


def test_a_full_pool_makes_callers_wait_or_reports_busy(pdf_worker_processes):
    holder = threading.Thread(
        target=pdf_worker.run, args=("pdf_worker_tasks:sleep", (1.5,)),
        kwargs={"pool": "ocr", "timeout": 30},
    )
    holder.start()
    time.sleep(0.3)
    with pytest.raises(PdfWorkerBusy):
        pdf_worker.run("pdf_worker_tasks:pid", pool="ocr", timeout=30, wait=0.2)
    # 기다리면(대기 상한 없음) 앞 작업이 끝난 뒤 같은 워커로 처리된다
    assert pdf_worker.run("pdf_worker_tasks:echo", (7,), pool="ocr", timeout=30) == 7
    holder.join()
    stats = pdf_worker.pool_stats()["pools"]["ocr"]
    assert stats["in_use"] == 0 and stats["rejected_busy"] == 1


@pytest.mark.parametrize("settle", [0.5, 0.05, 0.2])
def test_shutdown_stops_idle_and_busy_workers(pdf_worker_processes, settle):
    """작업 중인 워커를 다른 스레드가 종료해도 호출자는 PdfWorkerCrashed만 본다 — 정리가 두
    스레드에서 겹쳐도(Process.close 이중 호출 → AttributeError) 새지 않는다. 시점을 바꿔 반복."""
    pdf_worker.run("pdf_worker_tasks:pid", pool="probe", timeout=30)
    errors: list[BaseException] = []

    def _long() -> None:
        try:
            pdf_worker.run("pdf_worker_tasks:sleep", (30,), pool="ocr", timeout=60)
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    thread = threading.Thread(target=_long)
    thread.start()
    time.sleep(settle)
    started = time.monotonic()
    pdf_worker.shutdown_pools()
    thread.join(10)
    assert not thread.is_alive()
    assert time.monotonic() - started < 5
    assert len(errors) == 1 and isinstance(errors[0], (PdfWorkerCrashed, pdf_worker.PdfWorkerError))
    assert _wait_no_children() == []
    # 닫은 뒤 다시 쓰면 새 풀이 lazily 만들어진다
    assert pdf_worker.run("pdf_worker_tasks:echo", ("again",), timeout=30) == "again"


def test_workers_are_recycled_after_many_tasks(pdf_worker_processes, monkeypatch):
    monkeypatch.setattr(pdf_worker, "_MAX_TASKS_PER_WORKER", 2)
    pids = [pdf_worker.run("pdf_worker_tasks:pid", timeout=30) for _ in range(4)]
    assert pids[0] == pids[1] != pids[2] == pids[3]
    assert pdf_worker.pool_stats()["pools"]["ocr"]["recycled"] == 2


def test_peak_rss_is_the_workers_own_high_water_mark(monkeypatch, tmp_path):
    """Linux의 ru_maxrss는 fork·exec를 넘어 부모의 최댓값을 물려받는다 — 모델을 올린 서버(수 GB)가
    띄운 워커가 첫 작업부터 1.5GB 상한을 넘은 것으로 보여 작업마다 폐기·재생성됐다(감사
    infra-docs-1). 워커 자신의 VmHWM을 읽어야 한다."""
    import resource
    from types import SimpleNamespace

    status = tmp_path / "status"
    status.write_text(
        "Name:\tpython3\nVmPeak:\t  999999 kB\nVmHWM:\t   14336 kB\nVmRSS:\t   12000 kB\n",
        encoding="ascii",
    )
    inherited = 13 * 1024 * 1024  # 13GB(Linux ru_maxrss 단위 KB) — 부모에게서 물려받은 값
    monkeypatch.setattr(resource, "getrusage", lambda _who: SimpleNamespace(ru_maxrss=inherited))
    monkeypatch.setattr(pdf_worker, "_PROC_STATUS", str(status))
    assert pdf_worker._peak_rss_bytes() == 14336 * 1024
    # procfs가 없으면 ru_maxrss — 기동 시점 값(물려받은 몫)을 넘지 않았으면 이 워커의 값이 아니다
    monkeypatch.setattr(pdf_worker, "_PROC_STATUS", str(tmp_path / "missing"))
    monkeypatch.setattr(pdf_worker, "_START_MAXRSS", pdf_worker._ru_maxrss_bytes())
    assert pdf_worker._peak_rss_bytes() == 0
    monkeypatch.setattr(pdf_worker, "_START_MAXRSS", 1024)
    assert pdf_worker._peak_rss_bytes() == pdf_worker._ru_maxrss_bytes() > 1024


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="ru_maxrss 상속은 Linux 커널 동작")
def test_workers_spawned_by_a_big_parent_are_reused(pdf_worker_processes, monkeypatch):
    """부모의 최대 RSS가 교체 기준을 넘어도 워커가 작업마다 교체되지 않는다(1.5GB를 할당하지
    않고 기준을 부모 최댓값 바로 아래로 내려 같은 상황을 만든다)."""
    import resource

    blob = b"\x01" * (256 << 20)  # 부모 최댓값을 워커의 실제 사용량보다 확실히 크게
    del blob
    parent_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    monkeypatch.setattr(pdf_worker, "_RECYCLE_RSS_BYTES", parent_peak - (16 << 20))
    pids = [pdf_worker.run("pdf_worker_tasks:pid", timeout=30) for _ in range(3)]
    assert len(set(pids)) == 1
    ocr = pdf_worker.pool_stats()["pools"]["ocr"]
    assert ocr["spawned"] == 1 and ocr["recycled"] == 0


def test_each_task_arms_a_self_destruct_alarm(pdf_worker_processes):
    """부모가 SIGKILL로 사라져도 적대적 작업이 영원히 돌지 않게 — 커널이 끝내는 SIGALRM."""
    remaining = pdf_worker.run("pdf_worker_tasks:alarm_remaining", timeout=5)
    assert 5 < remaining <= 5 + pdf_worker._ALARM_GRACE_S
    # 작업이 끝나면 해제된다(쉬는 워커가 자폭하지 않는다)
    assert pdf_worker.run("pdf_worker_tasks:alarm_remaining", timeout=None) == 0


def test_linux_only_memory_guards(pdf_worker_processes, monkeypatch):
    monkeypatch.setenv("PDF_WORKER_MEM_LIMIT_MB", "3072")
    soft, _hard = pdf_worker.run("pdf_worker_tasks:rlimit_as", timeout=30)
    adj = pdf_worker.run("pdf_worker_tasks:oom_score_adj", timeout=30)
    if sys.platform.startswith("linux"):
        assert soft == 3072 * 1024 * 1024
        assert adj == "1000"  # 메모리 압박 시 서버보다 워커가 먼저 정리된다
    else:  # macOS는 RLIMIT_AS를 강제하지 않는다 — 걸지 않는다
        import resource

        assert soft == resource.RLIM_INFINITY
        assert adj is None


def test_worker_reuses_the_open_document_between_page_tasks(pdf_worker_processes, tmp_path):
    from conftest import make_pdf_bytes

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(make_pdf_bytes(pages=2, with_image=False))
    first = pdf_worker.run("pdf_worker_tasks:cached_document_identity", (pdf,), timeout=30)
    second = pdf_worker.run("pdf_worker_tasks:cached_document_identity", (pdf,), timeout=30)
    assert first == second and first[1] == 2
    # 파일이 바뀌면(새 inode·크기) 캐시를 버리고 다시 연다
    replacement = tmp_path / "new.pdf"
    replacement.write_bytes(make_pdf_bytes(pages=3, with_image=False))
    os.replace(replacement, pdf)
    _doc_id, pages = pdf_worker.run(
        "pdf_worker_tasks:cached_document_identity", (pdf,), timeout=30,
    )
    assert pages == 3


def test_a_page_that_timed_out_is_not_retried(pdf_worker_processes, tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    with pytest.raises(PdfWorkerTimeout):
        pdf_worker.run_page("pdf_worker_tasks:sleep_page", pdf, 2, timeout=0.3)
    spawned = pdf_worker.pool_stats()["pools"]["ocr"]["spawned"]
    started = time.monotonic()
    with pytest.raises(PdfPageQuarantined) as info:
        pdf_worker.run_page("pdf_worker_tasks:sleep_page", pdf, 2, timeout=30)
    assert time.monotonic() - started < 0.5
    assert isinstance(info.value, PdfWorkerTimeout)  # 호출부는 시간 초과와 같게 다룬다
    assert pdf_worker.pool_stats()["pools"]["ocr"]["spawned"] == spawned  # 새로 띄우지 않았다
    # 다른 페이지·바뀐 파일은 영향이 없다
    assert pdf_worker.is_quarantined(pdf, 2)
    assert not pdf_worker.is_quarantined(pdf, 1)
    pdf.write_bytes(b"%PDF-1.4\n% changed\n")
    assert not pdf_worker.is_quarantined(pdf, 2)


def test_child_import_graph_stays_light(pdf_worker_processes, tmp_path):
    """워커는 PDF 작업 모듈만 싣는다 — torch·mlx·앱 진입점·설정/LLM 계층은 없어야 한다."""
    from conftest import make_pdf_bytes

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(make_pdf_bytes(pages=1))
    pdf_worker.run("pdf_worker_tasks:cached_document_identity", (pdf,), timeout=30)
    modules = set(pdf_worker.run("pdf_worker_tasks:import_task_modules", timeout=60))
    assert "pymupdf" in modules  # 실제로 MuPDF를 실었다
    forbidden = {
        "torch", "mlx", "transformers", "fastapi", "starlette", "httpx", "anyio",
        "app.main", "app.api", "app.jobs", "app.config", "app.llm", "app.engine.registry",
        "app.translate",
    }
    assert not forbidden & modules, sorted(forbidden & modules)


def test_exceptions_carry_no_unpicklable_state():
    """부모로 돌아오는 상한·종료 예외 자체도 피클 가능해야 한다(다른 계층이 다시 옮길 수 있게)."""
    for error in (
        PdfWorkerTimeout(3.0), PdfPageQuarantined(4), PdfWorkerCrashed(-11),
        PdfWorkerCanceled(), PdfWorkerBusy("export", 1.0), PdfWorkerRemoteError("X", "y"),
    ):
        assert str(pickle.loads(pickle.dumps(error)))


def test_temp_files_of_a_killed_worker_are_removed(pdf_worker_processes, tmp_path):
    """상한 초과로 종료된 워커는 finally를 못 돌린다 — 워커 전용 임시 디렉터리를 부모가 지운다."""
    report = tmp_path / "made.txt"
    with pytest.raises(PdfWorkerTimeout):
        pdf_worker.run("pdf_worker_tasks:temp_dir_then_sleep", (report,), timeout=1.0)
    made = Path(report.read_text(encoding="utf-8"))
    assert made.name.startswith("uocr-font-")
    assert made.parent.name.startswith("pdfocr-worker-ocr-")  # 워커 전용 디렉터리 안
    assert not made.parent.exists()


def test_orphan_worker_temp_dirs_are_swept_once(monkeypatch, tmp_path):
    import subprocess
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(pdf_worker, "_SWEPT_SCRATCH", False)
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        orphan = tmp_path / f"pdfocr-worker-export-{finished.pid}"
        alive = tmp_path / f"pdfocr-worker-export-{other.pid}-0badc0de-abc123"
        for path in (orphan, alive):
            (path / "font").mkdir(parents=True)
        pdf_worker._sweep_orphan_scratch()
        assert not orphan.exists()  # 주인이 없는(이전 서버가 SIGKILL로 남긴) 디렉터리
        assert alive.exists()  # 살아 있는 다른 프로세스(다른 서버)의 것은 건드리지 않는다
    finally:
        other.kill()
        other.wait()


def test_previous_boot_with_the_same_pid_leaves_no_orphans(monkeypatch, tmp_path):
    """컨테이너의 서버는 exec 형식 CMD라 기동마다 pid 1이다. 이름에 pid만 있으면 이전 기동이
    SIGKILL로 남긴 디렉터리를 '살아 있는 프로세스(=자기 자신) 것'으로 보고 영원히 남겼다 — 강제
    종료할 때마다 쌓였다(delta-core-3). 기동 토큰이 다르면 같은 pid라도 고아다."""
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(pdf_worker, "_SWEPT_SCRATCH", False)
    pid = os.getpid()
    mine = pdf_worker._make_scratch_dir("export")       # 이번 기동이 만든 디렉터리
    assert mine is not None and mine.parent == tmp_path
    (mine / "font").mkdir()
    previous = tmp_path / f"pdfocr-worker-export-{pid}-0badc0de-abc123"   # 이전 기동(다른 토큰)
    legacy = tmp_path / f"pdfocr-worker-ocr-{pid}-xyz789"                 # 토큰 없는 예전 형식
    oldest = tmp_path / f"pdfocr-worker-probe-{pid}"                      # 그보다 오래된 형식
    for path in (previous, legacy, oldest):
        (path / "font").mkdir(parents=True)
    pdf_worker._sweep_orphan_scratch()
    assert not previous.exists() and not legacy.exists() and not oldest.exists()
    assert (mine / "font").is_dir()  # 이번 기동의 것은 그대로


def test_worker_scratch_dir_is_fresh_private_and_unpredictable(pdf_worker_processes):
    """예전에는 워커가 `pdfocr-worker-<풀>-<pid>`를 mkdir(exist_ok=True)로 만들어, 공유 /tmp에서
    다른 사용자가 그 이름으로 미리 심어 둔 심볼릭 링크를 검사 없이 tempfile 경로로 채택했다
    (감사 security-4). 부모가 워커마다 mkdtemp로 새로 만들어 넘긴다."""
    import stat
    import tempfile

    first = Path(pdf_worker.run("tempfile:gettempdir", timeout=30))
    prefix = f"pdfocr-worker-ocr-{os.getpid()}-"
    assert first.parent == Path(tempfile.gettempdir())
    assert first.name.startswith(prefix) and len(first.name) > len(prefix)  # 임의 꼬리
    info = first.lstat()
    assert stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
    assert stat.S_IMODE(info.st_mode) == 0o700

    pdf_worker.shutdown_pools()  # 다음 워커는 새 디렉터리를 받는다 — 이전 것은 지워진다
    second = Path(pdf_worker.run("tempfile:gettempdir", timeout=30))
    assert second != first and second.name.startswith(prefix)
    assert not first.exists()


def test_a_planted_or_shared_scratch_path_is_never_adopted(monkeypatch, tmp_path):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    loot = tmp_path / "attacker-loot"
    loot.mkdir()
    link = tmp_path / "pdfocr-worker-export-1-planted"
    link.symlink_to(loot, target_is_directory=True)
    shared = tmp_path / "pdfocr-worker-export-1-shared"
    shared.mkdir(mode=0o755)
    shared.chmod(0o755)
    assert pdf_worker._use_scratch_dir(str(link)) is None
    assert pdf_worker._use_scratch_dir(str(shared)) is None
    assert tempfile.tempdir == str(tmp_path)  # 그대로다
    mine = pdf_worker._make_scratch_dir("export")
    assert mine is not None and mine.parent == tmp_path
    assert pdf_worker._use_scratch_dir(str(mine)) == mine
    assert tempfile.tempdir == str(mine)


def test_orphan_sweep_leaves_planted_links_alone(monkeypatch, tmp_path):
    import subprocess
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(pdf_worker, "_SWEPT_SCRATCH", False)
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    target = tmp_path / "victim"
    (target / "keep").mkdir(parents=True)
    (tmp_path / f"pdfocr-worker-ocr-{finished.pid}-planted").symlink_to(
        target, target_is_directory=True,
    )
    orphan = tmp_path / f"pdfocr-worker-ocr-{finished.pid}-abc123"
    (orphan / "font").mkdir(parents=True)
    pdf_worker._sweep_orphan_scratch()
    assert not orphan.exists()           # 새 형식(서버 pid-임의)의 고아도 지운다
    assert (target / "keep").is_dir()    # 심볼릭 링크를 따라가지 않는다


def test_workers_do_not_rerun_the_parents_main_script(tmp_path):
    """spawn은 기본적으로 자식에서 부모의 메인 스크립트를 다시 실행한다 — uvicorn 콘솔 스크립트면
    워커마다 uvicorn·click·watchfiles·anyio를 싣고, 가드 없는 스크립트면 자식이 부팅 중 다시
    워커를 띄우려다 죽는다. 워커는 메인 모듈을 건드리지 않아야 한다."""
    import subprocess

    backend = Path(__file__).resolve().parents[1]
    marker = tmp_path / "main-runs.txt"
    script = tmp_path / "no_guard.py"
    script.write_text(
        "import os, sys\n"
        f"sys.path.insert(0, {str(backend)!r})\n"
        f"open({str(marker)!r}, 'a').write(f'{{os.getpid()}}\\n')\n"
        "from app.pipeline import pdf_worker\n"
        "print(pdf_worker.run('os:getpid', timeout=30) != os.getpid())\n"
        "pdf_worker.shutdown_pools()\n",
        encoding="utf-8",
    )
    env = {**os.environ, "PDF_WORKER_MODE": "process"}
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120, env=env,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "True"
    assert len(marker.read_text().split()) == 1  # 메인 스크립트는 부모에서 한 번만 돌았다


def test_workers_do_not_see_credentials(pdf_worker_processes, monkeypatch):
    """워커는 비밀이 필요 없다 — MuPDF 결함으로 워커가 장악돼도 API 키·토큰을 읽지 못하게 지운다."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-for-workers")
    monkeypatch.setenv("LLM_OPENAI_API_KEY", "sk-test-not-for-workers")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("SOME_DB_PASSWORD", "x")
    monkeypatch.setenv("PDF_PAGE_TIMEOUT_S", "45")
    names = set(pdf_worker.run("pdf_worker_tasks:env_names", timeout=30))
    assert not {"OPENAI_API_KEY", "LLM_OPENAI_API_KEY", "HF_TOKEN", "SOME_DB_PASSWORD"} & names
    assert {"PDF_PAGE_TIMEOUT_S", "PATH"} <= names  # 실행 환경과 노브는 그대로


def test_workers_do_not_see_credentials_carried_in_values(pdf_worker_processes, monkeypatch):
    """이름은 자격 증명이 아니어도 값에 키가 실리는 변수 — base URL 쿼리·userinfo, 프록시
    user:pass, 번역 요청 본문 덧붙임 — 도 워커에서 지운다. PDF 작업은 네트워크를 쓰지 않는다."""
    carried = {
        "OPENAI_BASE_URL": "https://gw.invalid/v1?api-key=sk-test-not-for-workers",
        "LLM_LOCAL_OPENAI_BASE_URL": "http://user:pw@127.0.0.1:19999/v1",
        "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
        "HTTPS_PROXY": "http://user:pw@proxy.invalid:3128",
        "http_proxy": "http://user:pw@proxy.invalid:3128",
        "TRANSLATE_EXTRA_BODY": '{"provider": {"order": ["x"]}}',
    }
    for name, value in carried.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("PDF_PAGE_TIMEOUT_S", "45")
    names = set(pdf_worker.run("pdf_worker_tasks:env_names", timeout=30))
    assert not set(carried) & names
    assert {"PDF_PAGE_TIMEOUT_S", "PATH"} <= names  # 실행 환경과 노브는 그대로


def test_worker_children_do_not_inherit_credentials(pdf_worker_processes, monkeypatch):
    """지우는 범위는 파이썬 os.environ과 워커가 띄우는 자식 프로세스다(Tesseract는 워커가 아니라
    서버가 띄운다) — 커널의 초기 환경 블록(/proc/self/environ)에는 남는다는 것이 문서화된
    한계다(감사 security-3)."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-for-workers")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    script = "import os; print(' '.join(sorted(os.environ)))"
    output = pdf_worker.run(
        "subprocess:check_output", ([sys.executable, "-c", script],), timeout=30,
    ).decode()
    names = set(output.split())
    assert not {"OPENAI_API_KEY", "HF_TOKEN"} & names
    assert "PATH" in names


# ── 자체 점검: 워커가 죽은 원인이 입력인지 환경인지 가른다 (P4 Rosetta + RLIMIT_AS) ──


def _break_worker_environment(monkeypatch, tmp_path) -> None:
    """새로 뜨는 워커만 PyMuPDF 임포트에서 죽게 한다 — spawn 워커는 부모의 sys.path를 물려받고,
    이 프로세스는 진짜 pymupdf를 이미 올려 두어 영향이 없다(에뮬레이션에서 메모리 상한 때문에
    워커가 기동 직후 죽던 환경의 대역)."""
    import fitz  # noqa: F401 — 이 프로세스는 진짜 PyMuPDF를 먼저 올려 둔다
    import pymupdf  # noqa: F401

    fake = tmp_path / "broken-env"
    fake.mkdir()
    (fake / "pymupdf.py").write_text("import os\nos._exit(3)\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(fake))
    pdf_worker.shutdown_pools()  # 이미 뜬(멀쩡한) 워커를 버린다


def test_selftest_passes_on_a_healthy_worker_and_fails_where_every_worker_dies(
    pdf_worker_processes, monkeypatch, tmp_path,
):
    assert pdf_worker.workers_can_start(pdf_worker.POOL_PROBE) is True
    # 입력 탓 크래시(작업이 워커를 죽임)는 환경 문제가 아니다 — 다음 자체 점검은 통과한다
    with pytest.raises(PdfWorkerCrashed):
        pdf_worker.run("pdf_worker_tasks:exit_now", (3,), pool=pdf_worker.POOL_PROBE, timeout=30)
    assert pdf_worker.workers_can_start(pdf_worker.POOL_PROBE) is True

    _break_worker_environment(monkeypatch, tmp_path)
    assert pdf_worker.workers_can_start(pdf_worker.POOL_PROBE) is False


def test_worker_unavailable_error_pickles_and_names_the_server_side():
    error = pickle.loads(pickle.dumps(pdf_worker.PdfWorkerUnavailable()))
    assert isinstance(error, pdf_worker.PdfWorkerError)
    assert "서버 설정 문제" in str(error) and "PDF_WORKER_MEM_LIMIT_MB" in str(error)
