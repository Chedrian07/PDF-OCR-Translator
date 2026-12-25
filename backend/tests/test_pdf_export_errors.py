"""PDF 빌더의 실패 계약 — 사용자에게 보여 줄 PdfExportError로만 실패하고, 잡 디렉터리를
되살리지 않는다.

build_translated_pdf는 예전에 fitz.open만 감싸, 페이지 조판·저장 중의 MuPDF·조판 예외가
그대로 새어 /pdf·/page가 문구 없는 500을 내고 예열 스레드가 traceback을 남겼다.
build_dual_pdf는 out.parent.mkdir(parents=True)로 삭제와 겹친 빌드에서 meta.json 없는 잡
디렉터리를 되살렸다(감사 concurrency-6/8).
"""

import sys

import pytest

from app.pipeline import pdf_worker
from app.pipeline.pdf_export import PdfExportError, build_dual_pdf, build_translated_pdf
from app.pipeline.pdf_export import build as build_mod

from tests.test_pdf_export import _unit_job


def _leftovers(job_dir):
    return sorted(p.name for p in job_dir.iterdir() if p.name.endswith(".tmp"))


def test_page_failures_become_a_page_numbered_export_error(tmp_path, monkeypatch):
    job_dir = _unit_job(tmp_path)

    def _boom(*args, **kwargs):
        raise RuntimeError("MuPDF 내부 오류 흉내")

    monkeypatch.setattr(build_mod, "_process_page", _boom)
    with pytest.raises(PdfExportError, match="1페이지를 번역 PDF로 조판하지 못했습니다") as info:
        build_translated_pdf(job_dir, "ko")
    assert isinstance(info.value.__cause__, RuntimeError)  # 원인은 사슬에 남는다
    assert not (job_dir / "export.ko.pdf").exists()
    assert _leftovers(job_dir) == []


def test_save_failures_become_an_export_error(tmp_path, monkeypatch):
    job_dir = _unit_job(tmp_path)

    def _boom(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(build_mod, "_restore_space_tounicode", _boom)
    with pytest.raises(PdfExportError, match="번역 PDF를 저장하지 못했습니다"):
        build_translated_pdf(job_dir, "ko")
    assert not (job_dir / "export.ko.pdf").exists()
    assert _leftovers(job_dir) == []


def test_other_unexpected_failures_are_normalized_too(tmp_path, monkeypatch):
    job_dir = _unit_job(tmp_path)

    def _boom(*args, **kwargs):
        raise KeyError("bbox")

    monkeypatch.setattr(build_mod, "_unregistered_layout_pages", _boom)
    with pytest.raises(PdfExportError, match="PDF 처리 중 오류가 났습니다 \\(KeyError\\)"):
        build_translated_pdf(job_dir, "ko")


def test_export_errors_pass_through_unchanged(tmp_path):
    """이미 사용자용 문구인 PdfExportError는 감싸지 않는다(문구가 그대로 409 본문이 된다)."""
    job_dir = _unit_job(tmp_path)
    (job_dir / "layout.ko.json").unlink()
    with pytest.raises(PdfExportError) as info:
        build_translated_pdf(job_dir, "ko")
    assert str(info.value) == "번역 레이아웃이 없습니다 — 먼저 번역을 실행하세요"
    assert info.value.__cause__ is None


def test_dual_build_never_creates_the_output_directory(tmp_path):
    job_dir = _unit_job(tmp_path)
    translated = build_translated_pdf(job_dir, "ko")
    gone = tmp_path / "deleted-job"
    with pytest.raises(PdfExportError, match="삭제된 작업"):
        build_dual_pdf(job_dir / "source.pdf", translated.path, gone / "export.ko.dual.pdf")
    assert not gone.exists()

    # 출력 디렉터리가 있으면 그대로 만든다(대조군)
    out = build_dual_pdf(job_dir / "source.pdf", translated.path, job_dir / "export.ko.dual.pdf")
    assert out.is_file()


# ── 메모리 부족: 손상된 PDF라고 하지 않는다 ─────────────────────────────────


class _MupdfError(Exception):
    """pymupdf.mupdf.FzErrorSystem 흉내 — MuPDF는 할당 실패를 MemoryError로 올리지 않는다."""


def _assert_memory_message(text: str) -> None:
    assert "메모리가 부족" in text and "다시 시도" in text and "PDF_WORKER_MEM_LIMIT_MB" in text
    assert "손상" not in text


def _raise(error, cause=None):
    def _boom(*args, **kwargs):
        raise error from cause
    return _boom


@pytest.mark.parametrize("error", [
    MemoryError(), _MupdfError("code=2: malloc (243000000 bytes) failed"),
    _MupdfError("code=3: exception in callback: MemoryError()"),
    _MupdfError("code=3: deflateInit failed: -4"),
    ImportError("numpy.so: failed to map segment from shared object"),
], ids=["python", "mupdf", "callback", "zlib", "import"])
@pytest.mark.parametrize("stage", ["_process_page", "_unregistered_layout_pages", "_restore_space_tounicode"])
def test_memory_failures_of_the_translated_build_name_the_limit(tmp_path, monkeypatch, stage, error):
    job_dir = _unit_job(tmp_path)
    monkeypatch.setattr(build_mod, stage, _raise(error))
    with pytest.raises(PdfExportError) as info:
        build_translated_pdf(job_dir, "ko")
    _assert_memory_message(str(info.value))
    assert _leftovers(job_dir) == []


def test_memory_failure_behind_another_error_is_recognised(tmp_path, monkeypatch):
    job_dir = _unit_job(tmp_path)
    monkeypatch.setattr(
        build_mod, "_process_page",
        _raise(ModuleNotFoundError("No module named 'mupdf'"), MemoryError()))
    with pytest.raises(PdfExportError) as info:
        build_translated_pdf(job_dir, "ko")
    _assert_memory_message(str(info.value))


@pytest.mark.parametrize("stage", ["quiet_fitz", "strip_active_content", "_settle_annots", "_page_jumps"])
def test_memory_failures_of_the_dual_build_name_the_limit(tmp_path, monkeypatch, stage):
    job_dir = _unit_job(tmp_path)
    translated = build_translated_pdf(job_dir, "ko")
    monkeypatch.setattr(build_mod, stage, _raise(MemoryError()))
    with pytest.raises(PdfExportError) as info:
        build_dual_pdf(job_dir / "source.pdf", translated.path, job_dir / "export.ko.dual.pdf")
    _assert_memory_message(str(info.value))
    assert not (job_dir / "export.ko.dual.pdf").exists() and _leftovers(job_dir) == []


def _run_instead(monkeypatch, target: str, *args) -> None:
    """빌드 작업 대신 워커에서 다른 작업을 돌린다 — 나머지 경로는 실제 그대로다."""
    real = pdf_worker.run
    monkeypatch.setattr(
        pdf_worker, "run", lambda _target, _args, **options: real(target, args, **options))


@pytest.mark.parametrize(("target", "args", "limit", "memory"), [
    ("pdf_worker_tasks:kill_hard", (), "0", True),
    # OpenBLAS는 메모리를 못 얻으면 exit(1)로 끝낸다 — 상한을 건 워커에서만 그렇게 읽는다
    ("pdf_worker_tasks:exit_now", (1,), "4096", True),
    ("pdf_worker_tasks:exit_now", (1,), "0", False),
    # SIGABRT도 같다 — 메모리를 못 얻은 C++ 런타임이 끝낸다
    ("pdf_worker_tasks:abort", (), "4096", True),
    ("pdf_worker_tasks:abort", (), "0", False),
    ("pdf_worker_tasks:segfault", (), "4096", False),
], ids=["sigkill", "exit-1-limited", "exit-1", "abort-limited", "abort", "segfault"])
def test_a_killed_worker_is_not_reported_as_a_damaged_pdf(
    pdf_worker_processes, tmp_path, monkeypatch, target, args, limit, memory,
):
    job_dir = _unit_job(tmp_path)
    monkeypatch.setenv("PDF_WORKER_MEM_LIMIT_MB", limit)
    _run_instead(monkeypatch, target, *args)
    with pytest.raises(PdfExportError) as info:
        build_translated_pdf(job_dir, "ko")
    if memory:
        _assert_memory_message(str(info.value))
    else:
        assert "손상되었거나 처리할 수 없는 PDF" in str(info.value)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS는 Linux만 강제한다")
def test_a_real_memory_limit_is_a_409_and_a_later_try_works(
    pdf_worker_processes, client, tmp_path, monkeypatch,
):
    from tests.test_pdf_export import _add_translation, _job_dir, _make_done_job

    job_id = _make_done_job(client, pages=1)
    _add_translation(_job_dir(client, job_id))
    url = f"/api/jobs/{job_id}/pdf?lang=ko"
    pdf_worker.shutdown_pools()
    monkeypatch.setenv("PDF_WORKER_MEM_LIMIT_MB", "100")  # PyMuPDF를 싣기에도 모자란다
    failed = client.get(url)
    assert failed.status_code == 409, failed.text
    _assert_memory_message(failed.json()["detail"])

    pdf_worker.shutdown_pools()
    monkeypatch.setenv("PDF_WORKER_MEM_LIMIT_MB", "0")
    assert client.get(url).status_code == 200
    pdf_worker.shutdown_pools()
    monkeypatch.setenv("PDF_WORKER_MEM_LIMIT_MB", "100")
    failed = client.get(f"{url}&view=dual")
    assert failed.status_code == 409, failed.text
    _assert_memory_message(failed.json()["detail"])
