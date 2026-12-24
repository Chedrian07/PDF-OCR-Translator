"""청크 실패 격리(runner.py) 검증 — 한 청크가 죽어도 잡 전체가 죽지 않는다.

FlakyEngine: FakeEngine을 상속해 지정한 호출 번호(1-based)에서만 예외를 던진다.
호출 카운트로 재시도 횟수까지 검증한다.
"""

import json
import threading
from pathlib import Path

from app.config import Settings
from app.engine.base import JobCanceled, RepetitiveOutputError
from app.engine.fake import FakeEngine
from app.jobs import EventBroker, JobStore
from app.pipeline.runner import execute_job

from conftest import make_pdf_bytes

FAILED_MARK = "이 페이지는 변환에 실패했습니다"


class FlakyEngine(FakeEngine):
    """지정한 호출(1-based)에서 예외를 던지는 가짜 엔진 — 청크 격리/재시도 검증용."""

    def __init__(self, fail_calls=(), fail_all=False, exc=RuntimeError):
        super().__init__(delay=0.0)
        self.calls = 0
        self.fail_calls = set(fail_calls)
        self.fail_all = fail_all
        self.exc = exc

    def _maybe_fail(self):
        self.calls += 1
        if self.fail_all or self.calls in self.fail_calls:
            raise self.exc(f"모의 실패 (call {self.calls})")

    def run_multi(self, image_paths, out_dir, sink, cancel):
        self._maybe_fail()
        return super().run_multi(image_paths, out_dir, sink, cancel)

    def run_single(self, image_path, out_dir, sink, cancel):
        self._maybe_fail()
        return super().run_single(image_path, out_dir, sink, cancel)


class LoopFallbackEngine(FakeEngine):
    """첫 multi 호출을 반복 오류로 만들고 single 폴백 호출을 기록한다."""

    def __init__(
        self,
        *,
        fail_single_pages=(),
        fail_single_once_pages=(),
        loop_single_pages=(),
        cancel_on_multi_loop=False,
    ):
        super().__init__(delay=0.0)
        self.multi_calls = 0
        self.single_calls: dict[int, int] = {}
        self.fail_single_pages = set(fail_single_pages)
        self.fail_single_once_pages = set(fail_single_once_pages)
        self.loop_single_pages = set(loop_single_pages)
        self.cancel_on_multi_loop = cancel_on_multi_loop

    @staticmethod
    def _page_number(image_path) -> int:
        return int(Path(image_path).stem.rsplit("_", 1)[-1])

    @staticmethod
    def _write_single_poison(out_dir) -> None:
        images = out_dir / "images"
        images.mkdir(parents=True, exist_ok=True)
        (images / "99.jpg").write_bytes(b"partial single output")
        (out_dir / "result_with_boxes.jpg").write_bytes(b"partial layout")
        (out_dir / "raw_pages.json").write_text(
            json.dumps({"pages": ["partial repeated layout"]}), encoding="utf-8"
        )

    def run_multi(self, image_paths, out_dir, sink, cancel):
        self.multi_calls += 1
        if self.multi_calls == 1:
            poison = out_dir / "images" / "page_0_99.jpg"
            poison.parent.mkdir(parents=True, exist_ok=True)
            poison.write_bytes(b"partial multi output")
            if self.cancel_on_multi_loop:
                cancel.set()
            raise RepetitiveOutputError("모의 의미 반복")
        return super().run_multi(image_paths, out_dir, sink, cancel)

    def run_single(self, image_path, out_dir, sink, cancel):
        page = self._page_number(image_path)
        self.single_calls[page] = self.single_calls.get(page, 0) + 1
        if page in self.loop_single_pages:
            self._write_single_poison(out_dir)
            raise RepetitiveOutputError(f"{page}페이지 모의 의미 반복")
        if page in self.fail_single_pages or (
            page in self.fail_single_once_pages and self.single_calls[page] == 1
        ):
            self._write_single_poison(out_dir)
            raise RuntimeError(f"{page}페이지 모의 실패")
        return super().run_single(image_path, out_dir, sink, cancel)


def _run_job(
    tmp_path,
    engine,
    pages=4,
    mode="multi",
    pages_per_chunk=2,
    *,
    embedded_text=True,
):
    """execute_job을 워커 없이 직접 구동 (4페이지 × 청크 2 → 청크 2개 구성)."""
    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    job = store.create("doc.pdf", mode, dpi=72)
    if embedded_text:
        pdf_bytes = make_pdf_bytes(pages=pages, with_image=False)
    else:
        import fitz

        doc = fitz.open()
        for _ in range(pages):
            doc.new_page()
        pdf_bytes = doc.tobytes()
        doc.close()
    (job.dir / "source.pdf").write_bytes(pdf_bytes)
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=pages_per_chunk,
    )
    engine.load()
    execute_job(job, store, broker, engine, settings, threading.Event())
    return job


def test_failed_multi_chunk_is_reprocessed_page_by_page(tmp_path):
    """청크1의 multi가 재시도까지 실패해도 청크 전체를 플레이스홀더로 확정하지 않는다
    — 페이지별 single로 다시 처리한다(8쪽 prefill OOM은 1쪽씩이면 대개 통과한다).

    예전 기대값(1–2쪽 플레이스홀더)은 감사에서 결함으로 확인된 동작이었다: 같은
    실패가 per_page 모드에서는 복구되는데 multi(업로드 기본값)에서만 내용이 사라졌다."""
    engine = FlakyEngine(fail_calls={1, 2})  # 청크1: 최초 + 재시도 모두 실패
    job = _run_job(tmp_path, engine)

    assert job.status == "done"
    assert engine.calls == 5  # 청크1 multi ×2 + single ×2(1·2쪽) + 청크2 multi ×1
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK not in md
    for page in range(1, 5):
        assert f"![](images/p{page:04d}_0.jpg)" in md
    assert len(md.split("\n\n---\n\n")) == 4  # 글로벌 페이지 수 정합 유지
    # 페이지별 single로 전부 살렸다 — 품질 저하가 아니라 처리 경위라 참고(notices)다
    assert job.warnings == []
    assert len(job.notices) == 1
    assert "1–2페이지" in job.notices[0] and "페이지별 재처리" in job.notices[0]
    meta = json.loads((job.dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "done"
    assert meta["warnings"] == [] and meta["notices"] == job.notices


class PageFailingEngine(FakeEngine):
    """multi는 늘 실패하고, single은 지정 페이지에서만 결정적으로 실패하는 엔진."""

    def __init__(self, fail_single_pages=()):
        super().__init__(delay=0.0)
        self.fail_single_pages = set(fail_single_pages)
        self.multi_calls = 0
        self.single_calls: dict[int, int] = {}

    def run_multi(self, image_paths, out_dir, sink, cancel):
        self.multi_calls += 1
        raise RuntimeError("MPS backend out of memory (모의 8쪽 prefill)")

    def run_single(self, image_path, out_dir, sink, cancel):
        page = int(Path(image_path).stem.rsplit("_", 1)[-1])
        self.single_calls[page] = self.single_calls.get(page, 0) + 1
        if page in self.fail_single_pages:
            raise RuntimeError(f"{page}페이지 모의 벤더 예외")
        return super().run_single(image_path, out_dir, sink, cancel)


def test_one_deterministically_failing_page_does_not_take_its_chunk_down(tmp_path):
    """한 페이지만 결정적으로 실패하면 그 페이지만 플레이스홀더가 되고 나머지는
    OCR 결과를 지킨다 — 4쪽 단일 청크 문서가 잡 전체 error로 끝나던 회귀 방지."""
    engine = PageFailingEngine(fail_single_pages={3})
    job = _run_job(tmp_path, engine, pages=4, pages_per_chunk=4)

    assert job.status == "done"
    assert engine.multi_calls == 2
    assert engine.single_calls == {1: 1, 2: 1, 3: 2, 4: 1}
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK in md
    for page in (1, 2, 4):
        assert f"![](images/p{page:04d}_0.jpg)" in md
    assert "Sample page 3" not in md
    assert any("플레이스홀더" in w for w in job.warnings)


def test_failed_single_page_chunk_becomes_a_placeholder(tmp_path):
    """1쪽 청크(sidecar 엔진의 기본 구성)는 재시도까지 실패하면 그 쪽만 플레이스홀더가
    된다 — OCR을 못 한 자리를 PDF의 글자로 조용히 메우지 않는다."""
    engine = FlakyEngine(fail_calls={1, 2})
    job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=1)

    assert job.status == "done"
    assert FAILED_MARK in (job.dir / "result.md").read_text()
    assert "Sample page 1" not in (job.dir / "result.md").read_text()


def test_retry_recovers_without_placeholder(tmp_path):
    """최초 실패 후 재시도가 성공하면 플레이스홀더/warnings 없이 정상 완료.
    호출 카운트로 재시도 1회가 실제 일어났음을 확인한다."""
    engine = FlakyEngine(fail_calls={1})
    job = _run_job(tmp_path, engine)

    assert job.status == "done"
    assert engine.calls == 3  # 청크1 실패 1 + 재시도 1 + 청크2 1
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK not in md
    for name in ("p0001_0.jpg", "p0002_0.jpg", "p0003_0.jpg", "p0004_0.jpg"):
        assert f"![](images/{name})" in md
    assert job.warnings == []


def test_all_chunks_failed_is_error(tmp_path):
    """복구할 길이 하나도 없으면(페이지별 single도 실패) 부분
    성공이 없으므로 기존대로 status=error."""
    engine = FlakyEngine(fail_all=True)
    job = _run_job(tmp_path, engine, embedded_text=False)

    assert job.status == "error"
    assert "모든 청크" in job.error
    # 청크 2개 × (multi 최초 + 재시도 + 페이지 2쪽 × single 최초·재시도)
    assert engine.calls == 12


def test_job_canceled_is_not_swallowed(tmp_path):
    """JobCanceled는 청크 격리에 삼켜지지 않고 그대로 전파 — 재시도도 없다."""
    engine = FlakyEngine(fail_calls={1}, exc=JobCanceled)
    job = _run_job(tmp_path, engine)

    assert job.status == "canceled"
    assert engine.calls == 1  # 재시도 없이 즉시 취소 처리


def test_per_page_mode_failed_page_is_not_filled_with_embedded_text(tmp_path):
    """per_page single이 끝내 실패하면 텍스트 레이어가 있어도 플레이스홀더를 남긴다."""
    engine = FlakyEngine(fail_calls={1, 2})
    job = _run_job(tmp_path, engine, pages=2, mode="per_page")

    assert job.status == "done"
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK in md
    assert "Sample page 1" not in md
    assert "![](images/p0002_0.jpg)" in md
    assert job.warnings and all("텍스트 레이어로 복구" not in w for w in job.warnings)


def test_per_page_mode_without_text_layer_uses_a_placeholder(tmp_path):
    engine = FlakyEngine(fail_calls={1, 2})
    job = _run_job(
        tmp_path,
        engine,
        pages=2,
        mode="per_page",
        embedded_text=False,
    )

    assert job.status == "done"
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert md.count(FAILED_MARK) == 1
    assert len(job.warnings) == 1 and "플레이스홀더" in job.warnings[0]


def test_repetitive_multi_chunk_falls_back_to_single_pages(tmp_path):
    engine = LoopFallbackEngine()
    job = _run_job(tmp_path, engine, pages=4, pages_per_chunk=2)

    assert job.status == "done"
    assert engine.multi_calls == 2  # 반복 난 청크는 같은 multi로 재시도하지 않음
    assert engine.single_calls == {1: 1, 2: 1}
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert len(md.split("\n\n---\n\n")) == 4
    for page in range(1, 5):
        assert f"![](images/p{page:04d}_0.jpg)" in md
    assert not (job.dir / "images" / "p0001_99.jpg").exists()
    assert any("반복/출력 상한 감지로 페이지별 재처리" in note for note in job.notices)
    assert job.warnings == []  # 페이지별 single로 모두 복구 — 남은 품질 저하 없음


def test_single_fallback_failure_replaces_only_that_page(tmp_path):
    engine = LoopFallbackEngine(fail_single_pages={2})
    job = _run_job(tmp_path, engine, pages=4, pages_per_chunk=2)

    assert job.status == "done"
    assert engine.single_calls == {1: 1, 2: 2}
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK in md
    assert "![](images/p0001_0.jpg)" in md
    assert "![](images/p0003_0.jpg)" in md
    assert "![](images/p0004_0.jpg)" in md
    assert "![](images/p0002_0.jpg)" not in md
    assert "Sample page 2" not in md
    assert not (job.dir / "images" / "p0002_99.jpg").exists()
    assert not (job.dir / "layout" / "page_0002.jpg").exists()
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    # 실패한 페이지도 layout.json에 자리를 유지한다(좌표는 없으므로 blocks는 비운다).
    # 통째로 빠지면 facsimile 내보내기에서 페이지가 사라지고 /page/2가 404가 되며
    # pdf_export의 원문↔번역 페이지 정렬 불변식이 깨진다.
    assert {page["page"] for page in layout} == {1, 2, 3, 4}
    assert layout[1]["blocks"] == []


def test_single_fallback_repetition_is_not_retried(tmp_path):
    engine = LoopFallbackEngine(loop_single_pages={2})
    job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=2)

    assert job.status == "done"
    assert engine.multi_calls == 1
    assert engine.single_calls == {1: 1, 2: 1}
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK in md
    assert "Sample page 2" not in md
    assert not (job.dir / "images" / "p0002_99.jpg").exists()
    assert any("RepetitiveOutputError" in warning for warning in job.warnings)


def test_single_fallback_retry_discards_first_attempt_artifacts(tmp_path):
    engine = LoopFallbackEngine(fail_single_once_pages={2})
    job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=2)

    assert job.status == "done"
    assert engine.single_calls == {1: 1, 2: 2}
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK not in md
    assert "![](images/p0002_0.jpg)" in md
    assert not (job.dir / "images" / "p0002_99.jpg").exists()


def test_all_single_fallback_pages_failing_is_an_error_despite_a_text_layer(tmp_path):
    engine = LoopFallbackEngine(fail_single_pages={1, 2})
    job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=2)

    assert job.status == "error"
    assert "모든 청크" in job.error


def test_all_single_fallback_pages_without_text_keep_all_failed_contract(tmp_path):
    engine = LoopFallbackEngine(fail_single_pages={1, 2})
    job = _run_job(
        tmp_path,
        engine,
        pages=2,
        pages_per_chunk=2,
        embedded_text=False,
    )

    assert job.status == "error"
    assert "모든 청크" in job.error
    assert engine.multi_calls == 1
    assert engine.single_calls == {1: 2, 2: 2}


def test_per_page_repetition_is_not_retried(tmp_path):
    engine = LoopFallbackEngine(loop_single_pages={1})
    job = _run_job(tmp_path, engine, pages=2, mode="per_page")

    assert job.status == "done"
    assert engine.multi_calls == 0
    assert engine.single_calls == {1: 1, 2: 1}
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK in md
    assert "Sample page 1" not in md
    assert not (job.dir / "images" / "p0001_99.jpg").exists()
    assert not (job.dir / "layout" / "page_0001.jpg").exists()


def test_cancel_wins_over_multi_repetition_fallback(tmp_path):
    engine = LoopFallbackEngine(cancel_on_multi_loop=True)
    job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=2)

    assert job.status == "canceled"
    assert engine.multi_calls == 1
    assert engine.single_calls == {}


def test_canceled_job_keeps_the_warnings_it_accumulated(tmp_path):
    """취소로 끝나도 그때까지의 경고는 남는다 — 부분 결과만 있고 이유가 없으면
    사용자는 정상 변환된 부분과 구분할 수 없다."""

    class FailThenCancelEngine(FakeEngine):
        def __init__(self):
            super().__init__(delay=0.0)
            self.calls = 0

        def run_multi(self, image_paths, out_dir, sink, cancel):
            self.calls += 1
            if self.calls <= 2:  # 청크1: 최초 + 재시도 실패 → 페이지별 재처리(참고)
                raise RuntimeError("모의 실패")
            cancel.set()  # 청크2 진입 시 취소
            raise JobCanceled()

        def run_single(self, image_path, out_dir, sink, cancel):
            if Path(image_path).stem.endswith("_0002"):  # 2쪽은 플레이스홀더(경고)
                raise RuntimeError("모의 페이지 실패")
            return super().run_single(image_path, out_dir, sink, cancel)

    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    job = store.create("doc.pdf", "multi", dpi=72)
    (job.dir / "source.pdf").write_bytes(make_pdf_bytes(pages=4, with_image=False))
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=2,
    )
    engine = FailThenCancelEngine()
    engine.load()
    execute_job(job, store, broker, engine, settings, threading.Event())

    assert job.status == "canceled"
    assert job.warnings, "취소 전에 쌓인 경고가 사라졌다"
    assert any("2페이지" in w and "플레이스홀더" in w for w in job.warnings)
    assert any("페이지별 재처리" in n for n in job.notices), "취소 전에 쌓인 참고가 사라졌다"
    meta = json.loads((job.dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["warnings"] == job.warnings and meta["notices"] == job.notices


class _DeviceTensor:
    """실패 시도의 KV·활성화 텐서 대역 — 살아 있는지 weakref로 본다."""


class TensorPinningEngine(FakeEngine):
    """run_multi 프레임 지역 변수에 '텐서'를 쥔 채 실패하는 엔진.

    retry_alive[k]: k번째 호출 시점에 그 이전 실패 시도들의 텐서가 살아 있었는가.
    """

    def __init__(self, fail_calls):
        super().__init__(delay=0.0)
        self.fail_calls = set(fail_calls)
        self.calls = 0
        self.refs: list = []
        self.retry_alive: list[bool] = []

    def _attempt(self):
        import weakref

        self.calls += 1
        self.retry_alive.append(any(r() is not None for r in self.refs))
        tensor = _DeviceTensor()  # noqa: F841 — 프레임 지역 변수로 붙잡히는 것이 핵심
        self.refs.append(weakref.ref(tensor))
        if self.calls in self.fail_calls:
            raise RuntimeError("MPS backend out of memory (모의)")

    def run_multi(self, image_paths, out_dir, sink, cancel):
        self._attempt()
        return super().run_multi(image_paths, out_dir, sink, cancel)

    def run_single(self, image_path, out_dir, sink, cancel):
        self._attempt()
        return super().run_single(image_path, out_dir, sink, cancel)


def test_failed_attempt_tensors_are_released_before_the_retry(tmp_path):
    """예외 객체를 보관하면 traceback → 실패 프레임 → 텐서가 살아 있어, 재시도 직전의
    캐시 해제가 아무것도 돌려받지 못하고 같은 OOM이 재발한다(순환 GC 전까지 유지)."""
    import gc

    engine = TensorPinningEngine(fail_calls={1})
    gc.disable()  # 순환 GC에 기대지 않는다 — 참조를 직접 끊어야 한다
    try:
        job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=2)
    finally:
        gc.enable()

    assert job.status == "done"
    assert engine.calls == 2
    assert engine.retry_alive == [False, False], "재시도 시점에 실패 시도의 텐서가 살아 있다"


def test_failed_chunk_tensors_are_released_before_per_page_recovery(tmp_path):
    """multi가 재시도까지 실패하면(8쪽 prefill OOM) 페이지별 single로 내리는데, 그 전에 실패 시도의
    텐서를 놓아야 한다. 예외를 쥔 채 복구를 돌리면 traceback이 붙잡은 KV·활성화가 단독 재처리 내내
    살아 있어 '1쪽씩이면 통과'해야 할 OOM이 재발한다(감사 pipeline-2)."""
    import gc

    engine = TensorPinningEngine(fail_calls={1, 2})  # multi 최초·재시도 실패 → single 1·2쪽
    gc.disable()
    try:
        job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=2)
    finally:
        gc.enable()

    assert job.status == "done"
    assert engine.calls == 4
    assert engine.retry_alive == [False] * 4, "단독 재처리 시점에 실패한 multi 시도의 텐서가 살아 있다"


def test_final_chunk_errors_do_not_pin_tensors_after_the_job(tmp_path):
    import gc

    engine = TensorPinningEngine(fail_calls=set(range(1, 7)))  # multi ×2 + single 2쪽 ×2
    gc.disable()
    try:
        job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=2, embedded_text=False)
        alive = [r() is not None for r in engine.refs]
    finally:
        gc.enable()

    assert job.status == "error" and "모든 청크" in job.error
    assert not any(alive), alive


# ── MAX_LENGTH 도달(OutputLimitError) ────────────────────────────────────


class OutputLimitEngine(FakeEngine):
    """첫 multi 호출이 MAX_LENGTH에서 잘리는 엔진.

    complete_pages쪽까지는 끝까지 생성하고 그다음 페이지 중간에서 잘린다. 산출물
    (크롭·오버레이·raw_pages.json)은 잘린 페이지 것까지 out_dir에 남긴다 — 벤더가
    생성이 끝난 뒤 save_results를 하는 것과 같다. attach_partial이면 엔진 계약대로
    OutputLimitError.partial_output에 run_multi 형식의 잘린 출력을 싣는다.
    """

    def __init__(self, complete_pages: int, *, attach_partial: bool = True):
        super().__init__(delay=0.0)
        self.complete_pages = complete_pages
        self.attach_partial = attach_partial
        self.multi_calls = 0
        self.single_calls: dict[int, int] = {}

    def run_multi(self, image_paths, out_dir, sink, cancel):
        from app.engine.base import OutputLimitError
        from app.pipeline.merge import split_pages

        self.multi_calls += 1
        if self.multi_calls > 1:
            return super().run_multi(image_paths, out_dir, sink, cancel)
        full = super().run_multi(image_paths[: self.complete_pages + 1], out_dir, sink, cancel)
        pages = split_pages(full)
        pages[-1] = pages[-1][: len(pages[-1]) // 3]  # 마지막 페이지는 중간에서 잘렸다
        partial = "<PAGE>\n" + "\n<PAGE>\n".join(pages) if self.attach_partial else None
        raise OutputLimitError(
            "생성이 총 길이 상한(MAX_LENGTH=32768)에 도달해 출력이 잘림", partial_output=partial,
        )

    def run_single(self, image_path, out_dir, sink, cancel):
        page = int(Path(image_path).stem.rsplit("_", 1)[-1])
        self.single_calls[page] = self.single_calls.get(page, 0) + 1
        return super().run_single(image_path, out_dir, sink, cancel) + "\n\nSINGLE-RUN"


def _run_job_events(tmp_path, engine, *, pages, pages_per_chunk, mode="multi"):
    import queue

    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    job = store.create("doc.pdf", mode, dpi=72)
    (job.dir / "source.pdf").write_bytes(make_pdf_bytes(pages=pages, with_image=False))
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=pages_per_chunk,
    )
    q = broker.subscribe(job.id)
    engine.load()
    execute_job(job, store, broker, engine, settings, threading.Event())
    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break
    return job, events


def test_output_limit_keeps_completed_pages_and_reprocesses_the_rest(tmp_path):
    """MAX_LENGTH에서 잘린 8쪽 청크를 통째로 다시 돌리지 않는다 — 끝까지 생성된 앞
    페이지는 multi 결과를 지키고, 잘린 페이지부터만 페이지별로 다시 처리한다."""
    from tests.test_fidelity_gate import client_view

    engine = OutputLimitEngine(complete_pages=2)
    job, events = _run_job_events(tmp_path, engine, pages=4, pages_per_chunk=4)

    assert job.status == "done"
    assert engine.multi_calls == 1           # 잘린 청크를 같은 multi로 다시 돌리지 않는다
    assert engine.single_calls == {3: 1, 4: 1}
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    segments = md.split("\n\n---\n\n")
    assert len(segments) == 4
    assert "SINGLE-RUN" not in segments[0] and "SINGLE-RUN" not in segments[1]
    assert "SINGLE-RUN" in segments[2] and "SINGLE-RUN" in segments[3]
    for page in range(1, 5):
        assert f"![](images/p{page:04d}_0.jpg)" in segments[page - 1]
    # 잘린 페이지의 multi 크롭이 마지막 보존 페이지로 접혀 들어가지 않는다
    assert not list((job.dir / "images").glob("p0002_x*"))
    layout = json.loads((job.dir / "layout.json").read_text(encoding="utf-8"))
    assert [p["page"] for p in layout] == [1, 2, 3, 4]
    assert any("MAX_LENGTH 도달" in n and "앞 2쪽은 유지" in n for n in job.notices), job.notices
    assert job.warnings == []  # 잘린 쪽부터 단독 재처리로 모두 살렸다
    # 라이브 스트림도 페이지당 세그먼트 하나 — 잘린 페이지 출력은 물려졌다
    assert client_view(events).count("<PAGE>") == 4


def test_output_limit_without_partial_output_reprocesses_every_page(tmp_path):
    engine = OutputLimitEngine(complete_pages=2, attach_partial=False)
    job, _events = _run_job_events(tmp_path, engine, pages=4, pages_per_chunk=4)

    assert job.status == "done"
    assert engine.single_calls == {1: 1, 2: 1, 3: 1, 4: 1}
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert md.count("SINGLE-RUN") == 4
    assert any("MAX_LENGTH 도달" in n for n in job.notices), job.notices


def test_output_limit_in_per_page_mode_names_the_cause(tmp_path):
    """single 호출이 MAX_LENGTH에 닿아도 잘린 출력을 채택하지 않고 실패로
    남기며, 경고에 원인(MAX_LENGTH 도달)을 밝힌다."""
    from app.engine.base import OutputLimitError

    class SingleLimitEngine(FakeEngine):
        def run_single(self, image_path, out_dir, sink, cancel):
            raise OutputLimitError("생성이 MAX_LENGTH에 도달해 출력이 잘림")

    job = _run_job(tmp_path, SingleLimitEngine(delay=0.0), pages=1, mode="per_page")

    assert job.status == "error"
    assert any("MAX_LENGTH" in w for w in job.warnings)


class _UnlimitedNamedEngine(FakeEngine):
    """MAX_LENGTH를 쓰는 생성 엔진(unlimited)과 같은 이름·능력 — 기동 안내 판정용."""

    name = "unlimited2"


def _budget_settings(tmp_path, **overrides) -> Settings:
    base = dict(
        engine="fake", device="cpu", data_dir=tmp_path / "data", preload_model=False,
        fake_delay=0.0, pages_per_chunk=8, max_length=32768, max_page_output_tokens=6144,
    )
    base.update(overrides)
    return Settings(**base)


def test_chunk_budget_note_uses_the_full_prompt_formula(tmp_path):
    """배포 기본값(MAX_LENGTH 32,768 < 8쪽 × (6,144 + 이미지 273) + 5 = 51,341)이면 안내한다.
    안내는 경고가 아니라 정보다 — 잘려도 앞 페이지는 지키고 잘린 쪽부터 다시 처리한다."""
    from app.pipeline.runner import chunk_length_budget_note

    engine = _UnlimitedNamedEngine(delay=0.0)
    note = chunk_length_budget_note(_budget_settings(tmp_path), engine)
    assert note is not None
    assert "MAX_LENGTH=32,768" in note and "51,341토큰" in note and "8쪽" in note
    assert "잘린 페이지부터 페이지별로 다시 처리" in note and "PAGES_PER_CHUNK" in note
    # 텍스트 레이어가 없는 스캔은 원본과 대조할 수 없다 — 무손실을 단정하지 않는다
    assert "원본 본문과 대조" in note and "빠지지 않" not in note

    # 최악 길이 = 8 × (6,144 + 273) + 5 — 프롬프트(이미지 토큰)까지 넣어야 경계가 맞다
    assert chunk_length_budget_note(_budget_settings(tmp_path, max_length=51_341), engine) is None
    assert chunk_length_budget_note(_budget_settings(tmp_path, max_length=51_340), engine)
    # 1쪽 청크·페이지 토큰 상한 없음은 판단할 예산이 없다
    assert chunk_length_budget_note(_budget_settings(tmp_path, pages_per_chunk=1), engine) is None
    assert chunk_length_budget_note(
        _budget_settings(tmp_path, max_page_output_tokens=None), engine,
    ) is None


def test_chunk_budget_note_only_applies_to_max_length_engines(tmp_path):
    """MAX_LENGTH를 읽지 않는 엔진(fake·textlayer·sidecar)이나 페이지 단위 엔진에는 안내하지 않는다."""
    from app.engine.base import EngineCapabilities
    from app.pipeline.runner import chunk_length_budget_note

    settings = _budget_settings(tmp_path)
    assert chunk_length_budget_note(settings, FakeEngine(delay=0.0)) is None

    class _PageUnit(_UnlimitedNamedEngine):
        def capabilities(self):
            return EngineCapabilities(supports_multi_page=False, preferred_chunk_size=4)

    class _PageStream(_UnlimitedNamedEngine):
        def capabilities(self):
            return EngineCapabilities(stream_granularity="page")

    assert chunk_length_budget_note(settings, _PageUnit(delay=0.0)) is None
    assert chunk_length_budget_note(settings, _PageStream(delay=0.0)) is None


def test_jobs_no_longer_warn_about_the_chunk_budget(tmp_path, caplog):
    """예전에는 기본값에서 모든 multi 잡이 'MAX_LENGTH가 청크의 최악 생성 예산보다 작습니다'
    WARNING으로 시작했다 — 설정의 성질이라 기동 시 1회 안내로 옮겼다."""
    import logging

    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    job = store.create("doc.pdf", "multi", dpi=72)
    (job.dir / "source.pdf").write_bytes(make_pdf_bytes(pages=2, with_image=False))
    engine = _UnlimitedNamedEngine(delay=0.0)
    engine.load()
    with caplog.at_level(logging.INFO, logger="app.pipeline.runner"):
        execute_job(job, store, broker, engine, _budget_settings(tmp_path), threading.Event())
    assert job.status == "done"
    assert not any("MAX_LENGTH" in r.getMessage() for r in caplog.records)


def test_app_logs_the_chunk_budget_note_once_at_startup(tmp_path, monkeypatch, caplog):
    import logging

    from fastapi.testclient import TestClient

    import app.main as main_module
    from conftest import wait_done

    monkeypatch.setattr(main_module, "build_engine", lambda s: _UnlimitedNamedEngine(delay=0.0))
    settings = _budget_settings(tmp_path, frontend_dir=tmp_path / "no-frontend")
    with caplog.at_level(logging.INFO):
        app = main_module.create_app(settings)
        with TestClient(app) as client:
            for _ in range(2):
                jid = client.post(
                    "/api/jobs",
                    files={"file": ("a.pdf", make_pdf_bytes(pages=2, with_image=False),
                                    "application/pdf")},
                ).json()["job_id"]
                assert wait_done(client, jid)["status"] == "done"
    notes = [r for r in caplog.records if "MAX_LENGTH=32,768" in r.getMessage()]
    assert len(notes) == 1, [r.getMessage() for r in notes]
    assert notes[0].levelno == logging.INFO and notes[0].name == "app.main"
    assert not any(
        "MAX_LENGTH" in r.getMessage() and r.levelno >= logging.WARNING for r in caplog.records
    )


def test_device_cache_release_drains_the_objc_pool_on_mps(monkeypatch):
    """재시도 전 MPS 캐시 반환도 엔진처럼 오토릴리스 풀 안에서 한다 — 잡 워커 스레드에는
    런루프 풀이 없어, 풀 밖에서 autorelease된 객체는 프로세스 수명 내내 남는다."""
    import contextlib
    import sys
    from types import SimpleNamespace

    import app.pipeline.runner as runner_mod

    depth = {"now": 0, "seen": []}

    @contextlib.contextmanager
    def pool(enabled=True):
        depth["now"] += 1 if enabled else 0
        try:
            yield
        finally:
            depth["now"] -= 1 if enabled else 0

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=SimpleNamespace(empty_cache=lambda: depth["seen"].append(depth["now"])),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(runner_mod, "autorelease_pool", pool)
    runner_mod._empty_device_cache()
    assert depth["seen"] == [1]


# ── 취소 ─────────────────────────────────────────────────────────────────


class CancelMidChunkEngine(FakeEngine):
    """multi 도중 취소가 들어오면(엔진은 부분 출력을 정상 반환한다) 앞 두 쪽만 낸다."""

    def __init__(self, cancel_event):
        super().__init__(delay=0.0)
        self.cancel_event = cancel_event
        self.single_calls = 0

    def run_multi(self, image_paths, out_dir, sink, cancel):
        md = super().run_multi(image_paths[:2], out_dir, sink, cancel)
        self.cancel_event.set()
        return md

    def run_single(self, image_path, out_dir, sink, cancel):
        self.single_calls += 1
        return super().run_single(image_path, out_dir, sink, cancel)


def test_canceled_chunk_skips_marker_correction_and_the_fidelity_gate(tmp_path):
    """취소한 잡에 '페이지 마커 2개(기대 8)'·'충실도 미달·예산 부족' 같은 품질 경고가
    영구 기록되고, 진행률이 청크 끝(8쪽)으로 뛰고, 게이트가 되감기·재처리를 하던 문제."""
    import queue

    from tests.test_fidelity_gate import make_texty_pdf

    cancel = threading.Event()
    engine = CancelMidChunkEngine(cancel)
    store = JobStore(tmp_path / "jobs")
    broker = EventBroker()
    job = store.create("doc.pdf", "multi", dpi=72)
    (job.dir / "source.pdf").write_bytes(make_texty_pdf(8))  # 게이트가 판정할 수 있는 문서
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=8,
    )
    q = broker.subscribe(job.id)
    engine.load()
    execute_job(job, store, broker, engine, settings, cancel)
    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    assert job.status == "canceled"
    assert engine.single_calls == 0                  # 게이트 재처리 없음
    assert [e for e, _ in events if e == "reset"] == []
    assert job.warnings == ["1–8페이지: 취소로 중단된 청크 — 생성된 부분까지만 병합했습니다"]
    assert job.notices == []
    assert job.progress["current_page"] <= 2         # 실제로 처리한 페이지까지만
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert "페이지 1" in md and "페이지 2" in md     # 부분 결과는 보존된다


class CancelDuringFallbackEngine(FakeEngine):
    """multi는 실패하고, 페이지별 single의 2쪽 생성 도중 취소가 들어온다 — torch·MLX처럼
    예외 대신 그때까지의 부분 출력을 정상 반환한다."""

    def __init__(self):
        super().__init__(delay=0.0)
        self.single_calls: list[int] = []

    def run_multi(self, image_paths, out_dir, sink, cancel):
        raise RuntimeError("8쪽 prefill OOM (모의)")

    def run_single(self, image_path, out_dir, sink, cancel):
        page = int(Path(image_path).stem.rsplit("_", 1)[-1])
        self.single_calls.append(page)
        md = super().run_single(image_path, out_dir, sink, cancel)
        if page == 2:
            cancel.set()
            return md[: len(md) // 4] + " PARTIAL-CUT"
        return md


def test_cancel_during_per_page_recovery_marks_the_partial_page(tmp_path):
    """페이지별 복구 중 취소된 페이지가 잘린 채 경고 없이 병합돼 부분 결과에서 정상 페이지와
    구분할 수 없었다(감사 pipeline-5) — 메인 경로처럼 '취소로 중단' 경고를 남기고 멈춘다."""
    engine = CancelDuringFallbackEngine()
    job = _run_job(tmp_path, engine, pages=4, pages_per_chunk=4)

    assert job.status == "canceled"
    assert engine.single_calls == [1, 2]  # 취소 뒤 3·4쪽은 처리하지 않는다
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert "PARTIAL-CUT" in md  # 생성된 부분까지는 보존한다
    assert any("2페이지" in w and "취소로 중단된 페이지" in w for w in job.warnings), job.warnings
    meta = json.loads((job.dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["warnings"] == job.warnings


# ── 페이지 단위 엔진·타임아웃 재시도 정책 ──────────────────────────────────


class _NoSamePageRetry(RuntimeError):
    """sidecar 읽기 타임아웃 대역 — 같은 페이지 즉시 재요청은 무의미하다."""

    retry_same_page = False


class PageUnitEngine(FakeEngine):
    """sidecar처럼 페이지 단위로 도는 엔진(동시성 2 → 청크 2쪽). bad_pages는 늘 실패."""

    def __init__(self, bad_pages=(), exc=RuntimeError, chunk=2):
        super().__init__(delay=0.0)
        self.bad_pages = set(bad_pages)
        self.exc = exc
        self.chunk = chunk
        self.multi_calls = 0
        self.single_calls: dict[int, int] = {}

    def capabilities(self):
        from app.engine.base import EngineCapabilities

        return EngineCapabilities(
            model_id="page-unit", supports_multi_page=False,
            preferred_chunk_size=self.chunk, stream_granularity="page",
        )

    @staticmethod
    def _page(image_path) -> int:
        return int(Path(image_path).stem.rsplit("_", 1)[-1])

    def run_multi(self, image_paths, out_dir, sink, cancel):
        self.multi_calls += 1
        bad = [self._page(p) for p in image_paths if self._page(p) in self.bad_pages]
        if bad:
            raise self.exc(f"{bad[0]}페이지 sidecar 추론 실패 (HTTP 502)")
        return super().run_multi(image_paths, out_dir, sink, cancel)

    def run_single(self, image_path, out_dir, sink, cancel):
        page = self._page(image_path)
        self.single_calls[page] = self.single_calls.get(page, 0) + 1
        if page in self.bad_pages:
            raise self.exc(f"{page}페이지 sidecar 추론 실패 (HTTP 502)")
        return super().run_single(image_path, out_dir, sink, cancel)


def test_page_unit_engine_isolates_a_bad_page_without_rerunning_the_chunk(tmp_path):
    """동시성>1에서 한 페이지의 실패가 같은 청크의 정상 페이지를 GPU에서 다시 추론시키고
    전부 플레이스홀더로 만들던 문제 — 청크 재시도 없이 페이지별로 내린다."""
    engine = PageUnitEngine(bad_pages={1})
    job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=8)

    assert job.status == "done"
    assert engine.multi_calls == 1                 # 청크 통째 재시도 없음
    assert engine.single_calls == {1: 2, 2: 1}     # 정상 페이지는 한 번, 실패 페이지만 재시도
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK in md
    assert "Sample page 1" not in md
    assert "![](images/p0002_0.jpg)" in md


def test_no_same_page_retry_errors_go_straight_to_page_isolation(tmp_path):
    """읽기 타임아웃처럼 같은 페이지 즉시 재요청이 무의미한 실패는 재시도하지 않는다 —
    재요청은 버려진 추론 뒤에 줄을 서 다시 타임아웃이 나고 시간만 2배가 된다."""
    engine = PageUnitEngine(bad_pages={1}, exc=_NoSamePageRetry, chunk=1)
    job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=8)

    assert job.status == "done"
    assert engine.multi_calls == 2                 # 1쪽(실패, 재시도 없음) + 2쪽
    assert engine.single_calls == {}               # 1쪽 청크는 바로 플레이스홀더가 된다
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert "Sample page 1" not in md


def test_no_same_page_retry_also_applies_to_per_page_fallbacks(tmp_path):
    engine = PageUnitEngine(bad_pages={1}, exc=_NoSamePageRetry, chunk=2)
    job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=8)

    assert job.status == "done"
    assert engine.single_calls == {1: 1, 2: 1}     # 실패 페이지도 한 번만


def test_retry_and_rerun_policies_are_declared_on_the_base_contracts(tmp_path):
    """덕 타이핑이던 runner 계약을 base.py가 선언한다 — EngineError.retry_same_page(기본
    True), OCREngine.deterministic_rerun(기본 False). 선언된 속성만으로 정책이 바뀐다."""
    from app.engine.base import EngineError, OCREngine

    assert EngineError("x").retry_same_page is True
    assert OCREngine.deterministic_rerun is False
    assert FakeEngine.deterministic_rerun is False

    class _TimeoutLike(EngineError):
        retry_same_page = False

    engine = PageUnitEngine(bad_pages={1}, exc=_TimeoutLike, chunk=1)
    job = _run_job(tmp_path, engine, pages=2, pages_per_chunk=8)

    assert job.status == "done"
    assert engine.multi_calls == 2                 # 1쪽(실패, 재시도 없음) + 2쪽
    assert engine.single_calls == {}


# ── 영역 재처리: 페이지별 single까지 반복 생성인 페이지 (engine.run_single_rescue) ──────────
_PARAGRAPH = "The quick brown fox jumps over the lazy dog while counting rescued regions. " * 6


def _page_truth(page: int) -> str:
    return f"Rescue page {page}. {_PARAGRAPH}"


class RescueEngine(LoopFallbackEngine):
    """single에서 반복 생성인 페이지를 영역 재처리로 살리거나(텍스트) 못 살리는(예외) 가짜 엔진."""

    supports_region_rescue = True

    # 인식 불가로 남긴 줄의 상자(페이지 대비 0~999) — _run_text_job 텍스트 레이어의 첫 줄을 덮는다
    UNREADABLE_BOX = (90, 72, 900, 88)

    def __init__(self, *, rescue=None, **kwargs):
        super().__init__(**kwargs)
        self.rescue = rescue or (lambda page: (_page_truth(page), 0, 0.0))
        self.rescue_calls: list[tuple[int, tuple[int, int]]] = []
        self.line_texts: list[str] | None = None

    def run_single_rescue(
        self, model_image, page_image, out_dir, sink, cancel, on_region=None, line_text=None,
    ):
        from PIL import Image

        from app.engine.region_rescue import RescueResult

        page = self._page_number(page_image)
        with Image.open(model_image) as image:
            self.rescue_calls.append((page, image.size))
        outcome = self.rescue(page)
        if isinstance(outcome, Exception):
            raise outcome
        text, unreadable, share = outcome
        if on_region is not None:
            on_region(1)
        filled = 0
        if unreadable and line_text is not None:
            self.line_texts = line_text([self.UNREADABLE_BOX] * unreadable)
            filled = sum(1 for t in self.line_texts if t)
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        raw = f"<|ref|>text<|/ref|><|det|>[[80, 80, 920, 400]]<|/det|>\n{text}"
        self._write_raw_pages(out_dir, [raw])
        sink.on_text(raw)
        return RescueResult(
            raw=raw, unreadable=unreadable, calls=2, markdown=text, unreadable_share=share,
            filled=filled,
        )


def _run_text_job(tmp_path, engine, *, pages=2, mode="multi", pages_per_chunk=2, text_layer=True):
    """페이지마다 충실도 판정에 충분한(200자 이상) 텍스트 레이어가 있는 PDF로 잡을 돌린다."""
    import fitz

    store = JobStore(tmp_path / "jobs")
    job = store.create("doc.pdf", mode, dpi=72)
    doc = fitz.open()
    for page in range(1, pages + 1):
        pdf_page = doc.new_page(width=595, height=842)
        if text_layer:
            pdf_page.insert_textbox(fitz.Rect(60, 60, 535, 780), _page_truth(page), fontsize=11)
    (job.dir / "source.pdf").write_bytes(doc.tobytes())
    doc.close()
    settings = Settings(
        engine="fake", device="cpu", data_dir=tmp_path / "data",
        preload_model=False, fake_delay=0.0, pages_per_chunk=pages_per_chunk,
    )
    engine.load()
    execute_job(job, store, EventBroker(), engine, settings, threading.Event())
    return job


def test_a_looping_page_is_rescued_by_regions_instead_of_a_placeholder(tmp_path):
    engine = RescueEngine(loop_single_pages={2})
    job = _run_text_job(tmp_path, engine)

    assert job.status == "done"
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK not in md
    assert "Rescue page 2." in md
    # 영역 재처리는 공식 README의 300 DPI 렌더로 읽는다(잡 렌더는 72 DPI)
    assert [page for page, _ in engine.rescue_calls] == [2]
    assert engine.rescue_calls[0][1][0] >= 2400
    assert job.warnings == []  # 충실도 기준을 넘긴 복구 — 남은 품질 저하 없음
    assert any("2페이지: 반복 생성으로 실패해 영역을 나눠 다시 읽어 복구" in n for n in job.notices)


def test_a_rescue_below_the_fidelity_threshold_keeps_the_placeholder(tmp_path):
    # 루프는 없지만 내용이 틀린 결과(실측 repetition_penalty 0.22)를 살렸다고 하지 않는다
    engine = RescueEngine(loop_single_pages={2}, rescue=lambda page: ("zzz qqq www", 0, 0.0))
    job = _run_text_job(tmp_path, engine)

    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK in md and "zzz qqq" not in md
    assert any("플레이스홀더 삽입" in w and "영역 재처리 충실도" in w for w in job.warnings)


def test_unreadable_lines_filled_from_the_source_text_are_a_notice(tmp_path):
    from app.engine.region_rescue import UNREADABLE_TEXT

    engine = RescueEngine(
        loop_single_pages={2},
        rescue=lambda page: (_page_truth(page) + "\n" + UNREADABLE_TEXT, 1, 0.01),
    )
    job = _run_text_job(tmp_path, engine)

    # 그 줄 상자 안의 원본 텍스트 레이어 줄만(PDF 워커) — 다음 줄은 섞이지 않는다
    assert engine.line_texts == [
        "Rescue page 2. The quick brown fox jumps over the lazy dog while counting rescued regions."
    ]
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert "Rescue page 2." in md and FAILED_MARK not in md
    assert job.warnings == []  # 원본 줄 이미지 + 텍스트로 채워 잃은 내용이 없다
    assert any(
        "끝내 읽지 못한 1줄은 원본 줄 이미지와 원본 PDF 텍스트로 채웠습니다" in n
        for n in job.notices
    )


def test_unreadable_lines_without_source_text_are_a_quality_warning(tmp_path):
    from app.engine.region_rescue import UNREADABLE_TEXT

    engine = RescueEngine(
        loop_single_pages={2}, rescue=lambda page: ("scan text\n" + UNREADABLE_TEXT, 1, 0.01),
    )
    job = _run_text_job(tmp_path, engine, text_layer=False)

    assert engine.line_texts == [""]  # 텍스트 레이어가 없다 — 원본 줄 이미지만 남는다
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert UNREADABLE_TEXT in md and FAILED_MARK not in md
    assert any(
        "끝내 읽지 못한 1줄은 원본 줄 이미지로 넣었습니다(텍스트 없음 1줄)" in w
        for w in job.warnings
    )


def test_without_a_text_layer_a_page_is_dropped_only_when_most_of_it_is_unreadable(tmp_path):
    part = RescueEngine(loop_single_pages={2}, rescue=lambda page: ("scan text", 6, 0.45))
    job = _run_text_job(tmp_path / "part", part, text_layer=False)
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert "scan text" in md and FAILED_MARK not in md
    assert any("2페이지" in w and "일부만 복구했습니다" in w for w in job.warnings)

    most = RescueEngine(loop_single_pages={2}, rescue=lambda page: ("scan text", 9, 0.55))
    job = _run_text_job(tmp_path / "most", most, text_layer=False)
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK in md and "scan text" not in md
    assert any("인식하지 못한 줄이 많음" in w for w in job.warnings)


def test_a_failed_rescue_is_named_in_the_placeholder_warning(tmp_path):
    from app.engine.region_rescue import RescueFailed

    engine = RescueEngine(
        loop_single_pages={2}, rescue=lambda page: RescueFailed("영역 재처리 예산 초과"),
    )
    job = _run_text_job(tmp_path, engine)

    assert FAILED_MARK in (job.dir / "result.md").read_text(encoding="utf-8")
    assert any("영역 재처리 실패: 영역 재처리 예산 초과" in w for w in job.warnings)


def test_non_repetition_failures_are_not_rescued(tmp_path):
    engine = RescueEngine(fail_single_pages={2})
    job = _run_text_job(tmp_path, engine)

    assert engine.rescue_calls == []
    assert FAILED_MARK in (job.dir / "result.md").read_text(encoding="utf-8")


def test_the_rescue_budget_is_bounded_per_job(tmp_path):
    # 6쪽 전부 반복 생성(per_page라 모든 쪽이 single) — 예산은 max(4, 6×0.2)=4쪽,
    # 나머지는 사유가 붙은 자리표시자
    engine = RescueEngine(loop_single_pages=set(range(1, 7)))
    job = _run_text_job(tmp_path, engine, pages=6, mode="per_page", pages_per_chunk=1)

    assert len(engine.rescue_calls) == 4
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert md.count(FAILED_MARK) == 2
    assert sum("영역 재처리 예산 소진" in w for w in job.warnings) == 2


def test_per_page_mode_loops_are_rescued_too(tmp_path):
    engine = RescueEngine(loop_single_pages={1})
    job = _run_text_job(tmp_path, engine, mode="per_page", pages_per_chunk=1)

    assert [page for page, _ in engine.rescue_calls] == [1]
    md = (job.dir / "result.md").read_text(encoding="utf-8")
    assert FAILED_MARK not in md and "Rescue page 1." in md


def test_cancel_during_a_rescue_is_not_swallowed(tmp_path):
    from app.engine.base import JobCanceled as Canceled

    class CancelingRescue(RescueEngine):
        def run_single_rescue(self, model_image, page_image, out_dir, sink, cancel, **_):
            self.rescue_calls.append((self._page_number(page_image), (0, 0)))
            self.seen_hires = Path(model_image).parent
            cancel.set()
            raise Canceled()

    engine = CancelingRescue(loop_single_pages={2})
    job = _run_text_job(tmp_path, engine)

    assert job.status == "canceled"
    assert [page for page, _ in engine.rescue_calls] == [2]
    assert not engine.seen_hires.exists()  # 300 DPI 렌더 임시 디렉터리도 치운다
    assert not any("영역을 나눠 다시 읽어 복구" in n for n in job.notices)
