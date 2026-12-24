"""변환 도중 저장 장치가 가득 차거나 쓸 수 없게 된 경우 — 남은 쪽을 자리표시자로 바꾸지 않는다."""

import errno
import json
import os

import pytest

import app.pipeline.merge as merge_mod
import app.pipeline.pdf as pdf_mod
import app.pipeline.runner as runner_mod
from app.config import Settings
from app.engine.base import RepetitiveOutputError
from app.pipeline.page_index import read_markdown_text, read_pages

from test_fidelity_gate import PageDroppingEngine, client_view, page_truth, run_job

FAILED_MARK = "변환에 실패했습니다"


def _os_error(code):
    return OSError(code, os.strerror(code))


class FullDiskEngine(PageDroppingEngine):
    """fail_from쪽부터 산출물을 쓰지 못하는 엔진. 요청마다 첫 쪽을 기록한다."""

    def __init__(self, fail_from, code=errno.ENOSPC, *, multi_error=None, wrap=False, **kw):
        super().__init__(**kw)
        self.fail_from, self.code = fail_from, code
        self.multi_error, self.wrap = multi_error, wrap
        self.requests: list[tuple[str, int]] = []

    def _fail(self):
        error = _os_error(self.code)
        if self.wrap:
            raise RepetitiveOutputError("모의 의미 반복") from error
        raise error

    def run_multi(self, image_paths, out_dir, sink, cancel):
        pages = [self._page_of(p) for p in image_paths]
        self.requests.append(("multi", pages[0]))
        if self.fail_from <= pages[-1]:
            if self.multi_error is not None:
                raise self.multi_error
            self._fail()
        return super().run_multi(image_paths, out_dir, sink, cancel)

    def run_single(self, image_path, out_dir, sink, cancel):
        page = self._page_of(image_path)
        self.requests.append(("single", page))
        if page >= self.fail_from:
            self._fail()
        return super().run_single(image_path, out_dir, sink, cancel)


def _saved(job) -> list[str]:
    markdown = job.dir / "result.md"
    separator = Settings().page_separator
    return read_pages(markdown, read_markdown_text(markdown), separator, strict=True)


def _assert_stopped(job, events, *, pages, phrase="저장 공간이 부족해"):
    assert job.status == "error"
    assert phrase in job.error and "변환을 중단했습니다" in job.error, job.error
    assert events[-1] == ("error", {"message": job.error})
    assert not any("플레이스홀더" in w for w in job.warnings), job.warnings
    if not pages:
        assert "변환된 페이지가 없습니다" in job.error
        return
    assert f"{pages}페이지까지의 결과는 보존했습니다" in job.error
    saved = _saved(job)
    assert len(saved) == pages
    assert all(page_truth(n) in text for n, text in enumerate(saved, 1))
    assert FAILED_MARK not in "".join(saved)
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    assert [p["page"] for p in layout] == list(range(1, pages + 1))


@pytest.mark.parametrize("code, phrase", [
    (errno.ENOSPC, "저장 공간이 부족해"),
    (errno.EDQUOT, "저장 공간이 부족해"),
    (errno.EROFS, "저장 장치에 쓸 수 없어"),
    (errno.EIO, "저장 장치에 쓸 수 없어"),
])
def test_a_storage_error_ends_the_job_and_keeps_the_finished_pages(tmp_path, code, phrase):
    engine = FullDiskEngine(5, code)
    job, events = run_job(tmp_path, engine, pages=12, pages_per_chunk=4)

    _assert_stopped(job, events, pages=4, phrase=phrase)
    # 같은 청크·남은 쪽을 다시 읽지 않는다
    assert engine.requests == [("multi", 1), ("multi", 5)]


def test_a_storage_error_in_the_page_fallback_ends_the_job(tmp_path):
    engine = FullDiskEngine(6, multi_error=RuntimeError("모의 청크 실패"))
    job, events = run_job(tmp_path, engine, pages=12, pages_per_chunk=4)

    _assert_stopped(job, events, pages=5)
    assert engine.requests == [
        ("multi", 1), ("multi", 5), ("multi", 5), ("single", 5), ("single", 6),
    ]


def test_a_storage_error_behind_an_engine_error_is_recognised(tmp_path):
    """산출물을 못 남긴 엔진이 원래의 반복 오류를 올려도 원인은 저장 공간이다."""
    engine = FullDiskEngine(5, wrap=True)
    job, events = run_job(tmp_path, engine, pages=8, pages_per_chunk=4)

    _assert_stopped(job, events, pages=4)
    assert engine.requests == [("multi", 1), ("multi", 5)]


def test_per_page_mode_stops_at_the_first_storage_error(tmp_path):
    engine = FullDiskEngine(1)
    job, events = run_job(tmp_path, engine, pages=3, pages_per_chunk=1)

    _assert_stopped(job, events, pages=0)
    assert engine.requests == [("multi", 1)]


def test_a_failed_merge_write_leaves_a_readable_result(tmp_path, monkeypatch):
    """본문만 바뀌고 페이지 정보를 못 쓰면 결과 전체를 읽을 수 없다 — 작업 파일을 비우고 다시 쓴다."""
    write_index = merge_mod.write_index
    writes = []

    def full_once(markdown, pages, *args, **kwargs):
        writes.append(len(pages))
        if len(writes) == 2:
            raise _os_error(errno.ENOSPC)
        assert not (markdown.parent / "work").exists() or len(writes) < 2
        return write_index(markdown, pages, *args, **kwargs)

    monkeypatch.setattr(merge_mod, "write_index", full_once)
    job, events = run_job(tmp_path, PageDroppingEngine(), pages=12, pages_per_chunk=4)

    _assert_stopped(job, events, pages=8)


def test_the_error_counts_the_pages_that_reached_the_disk(tmp_path, monkeypatch):
    """마지막 병합을 끝내 쓰지 못했으면 메모리에만 있는 쪽을 보존했다고 하지 않는다."""
    write = merge_mod.IncrementalMerger._write_partial

    def full(self, **kwargs):
        if len(self.pages_md) > 8:
            raise _os_error(errno.ENOSPC)
        return write(self, **kwargs)

    monkeypatch.setattr(merge_mod.IncrementalMerger, "_write_partial", full)
    job, _events = run_job(tmp_path, PageDroppingEngine(), pages=12, pages_per_chunk=4)

    assert job.status == "error"
    assert "8페이지까지의 결과는 보존했습니다" in job.error, job.error
    assert len(_saved(job)) == 8


def test_a_failed_final_write_reports_each_empty_page_once(tmp_path, monkeypatch):
    write = merge_mod.IncrementalMerger._write_partial
    failed = []

    def full_once(self, *, final=False):
        if final and not failed:
            failed.append(True)
            raise _os_error(errno.ENOSPC)
        return write(self, final=final)

    monkeypatch.setattr(merge_mod.IncrementalMerger, "_write_partial", full_once)

    class Empty(PageDroppingEngine):
        def _raw(self, page, *, degraded):
            return ("", "") if page == 2 else super()._raw(page, degraded=degraded)

    job, _events = run_job(tmp_path, Empty(), pages=3, pages_per_chunk=3)

    assert job.status == "error" and failed
    assert len([w for w in job.warnings if w.startswith("2페이지에 내용이 있지만")]) == 1, job.warnings


def test_skipped_pages_are_still_listed_when_the_disk_fills_up(tmp_path):
    engine = FullDiskEngine(7, drop_pages={1, 2, 3, 4}, single_also_bad={1, 2})
    run_single = PageDroppingEngine.run_single
    engine.run_single = lambda *args: run_single(engine, *args)
    job, _events = run_job(tmp_path, engine, pages=12, pages_per_chunk=6)

    assert job.status == "error" and "6페이지까지의 결과는 보존했습니다" in job.error
    assert any("건너뛴 페이지: 3, 4 (차례로 0.0" in w for w in job.warnings), job.warnings


def test_a_full_disk_while_rendering_does_not_turn_pages_blank(tmp_path, monkeypatch):
    blanks = []
    monkeypatch.setattr(pdf_mod, "_write_blank_page", lambda path, *_a: blanks.append(path.name))
    write_bytes = pdf_mod.Path.write_bytes

    def full(path, data):
        if path.name == "page_0002.png":
            raise _os_error(errno.ENOSPC)
        return write_bytes(path, data)

    monkeypatch.setattr(pdf_mod.Path, "write_bytes", full)
    engine = FullDiskEngine(99)
    job, events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)

    _assert_stopped(job, events, pages=0)
    assert blanks == [] and engine.requests == []


def test_a_storage_error_while_repairing_keeps_the_merged_chunk(tmp_path):
    """청크는 이미 병합됐다 — 품질 재처리만 끝내고, 남은 청크가 있으면 거기서 멈춘다."""
    engine = FullDiskEngine(99, drop_pages={2, 3})

    def full(image_path, out_dir, sink, cancel):
        engine.requests.append(("single", engine._page_of(image_path)))
        sink.on_text("partial")
        engine._fail()

    engine.run_single = full
    job, events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)

    assert engine.requests == [("multi", 1), ("single", 2)]
    assert job.status == "done", job.error
    assert len(job.warnings) == 1 and job.warnings[0].startswith("2, 3페이지: "), job.warnings
    assert "저장 공간" in job.warnings[0]
    assert page_truth(4) in _saved(job)[3]
    live = client_view(events).split("<PAGE>")
    assert len(live) == 5 and "partial" not in "".join(live)


def test_a_storage_error_while_replacing_a_page_ends_the_job(tmp_path, monkeypatch):
    def full(self, page_number, chunk):
        raise _os_error(errno.ENOSPC)

    monkeypatch.setattr(runner_mod.IncrementalMerger, "replace_page", full)
    engine = PageDroppingEngine(drop_pages={2})
    job, _events = run_job(tmp_path, engine, pages=8, pages_per_chunk=4)

    assert job.status == "error" and "저장 공간이 부족해" in job.error
    assert engine.multi_calls == 1


def test_cancel_wins_over_a_storage_error(tmp_path):
    engine = FullDiskEngine(1)
    fail = engine._fail
    cancels = []

    def cancel_and_fail():
        cancels[0].set()
        fail()

    run_multi = engine.run_multi
    engine._fail = cancel_and_fail
    engine.run_multi = lambda pages, out, sink, cancel: (
        cancels.append(cancel), run_multi(pages, out, sink, cancel)
    )
    job, _events = run_job(tmp_path, engine, pages=2, pages_per_chunk=2)

    assert job.status == "canceled"


def test_other_os_errors_still_cost_only_their_page(tmp_path):
    engine = FullDiskEngine(4, errno.ENOENT)
    job, _events = run_job(tmp_path, engine, pages=4, pages_per_chunk=4)

    assert job.status == "done", job.error
    assert [FAILED_MARK in text for text in _saved(job)] == [False, False, False, True]
