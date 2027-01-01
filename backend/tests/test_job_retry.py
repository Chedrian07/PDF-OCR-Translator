"""POST /api/jobs/{id}/retry — 실패·취소한 변환은 멈춘 곳부터, 완료된 변환은 실패한 페이지만.

다시 시도한 결과가 한 번에 끝낸 결과와 같은지는 잡 디렉터리의 산출물을 통째로 견준다.
"""

import errno
import json
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import make_pdf_bytes, wait_done
from fastapi.testclient import TestClient

import app.pipeline.rerun as rerun
from app.engine.base import EngineError, EngineUnavailable
from app.engine.fake import FakeEngine
from app.main import create_app
from app.pipeline.merge import IncrementalMerger
from test_fidelity_gate import PageDroppingEngine, make_texty_pdf
from test_translate_engine import koreanize
from test_translate_retry_failed import provider  # noqa: F401 — 가짜 번역 서버 픽스처

FAILED_MARK = "변환에 실패했습니다"
STOPPED = "실패한 페이지를 다시 읽다가 멈췄습니다"
_TIMEOUT_S = 60.0


class _Reader:
    """엔진이 읽은 페이지를 기록하고, 정한 페이지에서 실패하거나 멈춘다."""

    def __init__(self) -> None:
        self.pages: list[int] = []
        self.failing: dict[int, BaseException] = {}
        self.held: int | None = None
        self.entered, self.release = threading.Event(), threading.Event()

    def hold(self, page: int) -> None:
        self.held = page
        self.entered, self.release = threading.Event(), threading.Event()

    def take(self) -> list[int]:
        taken, self.pages = self.pages, []
        return taken

    def visit(self, page: int) -> None:
        self.pages.append(page)
        if page == self.held:
            self.held = None
            self.entered.set()
            assert self.release.wait(_TIMEOUT_S)
        if page in self.failing:
            raise self.failing[page]


@pytest.fixture
def reader(monkeypatch):
    script = _Reader()
    fake_page = FakeEngine._fake_page

    def _page(self, image_path, *args):
        script.visit(int(image_path.stem[5:]))
        return fake_page(self, image_path, *args)

    monkeypatch.setattr(FakeEngine, "_fake_page", _page)
    yield script
    script.release.set()


@pytest.fixture
def client(settings, reader):
    settings.pages_per_chunk = 1
    with TestClient(create_app(settings)) as opened:
        yield opened
        reader.release.set()  # 종료는 읽던 페이지를 기다린다 — 붙잡아 둔 채 끝난 테스트를 풀어 준다


def _upload(client, pages: int = 10, **form) -> str:
    response = client.post(
        "/api/jobs",
        files={"file": ("a.pdf", make_pdf_bytes(pages, with_image=False))},
        data={"dpi": "72", **form})
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def _get(client, jid: str) -> dict:
    return client.get(f"/api/jobs/{jid}").json()


def _retry(client, jid: str):
    return client.post(f"/api/jobs/{jid}/retry")


def _retried(client, jid: str) -> dict:
    response = _retry(client, jid)
    assert response.status_code == 202, response.text
    return wait_done(client, jid, _TIMEOUT_S)


def _until(check):
    deadline = time.monotonic() + _TIMEOUT_S
    while not (value := check()):
        assert time.monotonic() < deadline, "시간 안에 조건이 채워지지 않았다"
        time.sleep(0.01)
    return value


def _dir(client, jid: str):
    return client.app.state.settings.jobs_dir / jid


def _meta(client, jid: str) -> dict:
    return json.loads((_dir(client, jid) / "meta.json").read_text(encoding="utf-8"))


def _outputs(client, jid: str) -> dict[str, bytes]:
    """meta.json을 뺀 모든 산출물 — 남은 임시 파일도 차이로 드러난다."""
    _until(lambda: client.app.state.worker.current_job_id != jid)  # 작업 파일까지 치운 뒤
    root = _dir(client, jid)
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in ("meta.json", "source.pdf")
    }


def _pages(client, jid: str) -> list[str]:
    settings = client.app.state.settings
    text = (_dir(client, jid) / "result.md").read_text(encoding="utf-8")
    return text.split(settings.page_separator)


def _assert_same_result(client, jid: str, other: str) -> None:
    ours, straight = _outputs(client, jid), _outputs(client, other)
    assert sorted(ours) == sorted(straight)
    assert [name for name in ours if ours[name] != straight[name]] == []
    ours, straight = _get(client, jid), _get(client, other)
    for field in ("status", "error", "warnings", "notices", "failed_pages", "retryable"):
        assert ours[field] == straight[field], field
    assert ours["progress"]["total_pages"] == straight["progress"]["total_pages"]


def _cancel_at(client, reader, page: int, pages: int = 10, **form) -> str:
    """page를 읽는 동안 취소한다 — 그 앞 페이지까지는 끝났다."""
    reader.hold(page)
    jid = _upload(client, pages, **form)
    assert reader.entered.wait(_TIMEOUT_S)
    assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "canceling"
    reader.release.set()
    assert wait_done(client, jid, _TIMEOUT_S)["status"] == "canceled"
    return jid


def _done_with_failures(client, reader, *pages: int, total: int = 10) -> str:
    """pages만 끝내 읽지 못하고 완료된 잡."""
    reader.failing = {page: EngineError("모의 추론 실패") for page in pages}
    jid = _upload(client, total)
    body = wait_done(client, jid, _TIMEOUT_S)
    assert (body["status"], body["failed_pages"], body["retryable"]) == ("done", list(pages), True)
    reader.failing = {}
    reader.take()
    return jid


# ── 이어서 하기 ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("chunk, form", [
    (1, {}), (5, {}), (8, {"mode": "per_page"}),
])
def test_a_canceled_job_continues_and_equals_a_straight_run(client, reader, chunk, form):
    client.app.state.settings.pages_per_chunk = chunk
    jid = _cancel_at(client, reader, 6, **form)
    before = _get(client, jid)
    assert before["retryable"] is True and before["failed_pages"] == []
    reader.take()

    response = _retry(client, jid)
    assert response.status_code == 202
    body = response.json()
    assert (body["job_id"], body["status"], body["error"]) == (jid, "queued", None)
    assert body["queue_position"] == 1 and body["retryable"] is False
    assert body["progress"]["current_page"] == 0
    assert (body["started_at"], body["finished_at"]) == (None, None)
    assert body["created_at"] == before["created_at"]
    assert wait_done(client, jid, _TIMEOUT_S)["status"] == "done"
    assert reader.take() == [6, 7, 8, 9, 10]

    straight = _upload(client, **form)
    wait_done(client, straight, _TIMEOUT_S)
    _assert_same_result(client, jid, straight)


def test_a_partial_page_of_an_engine_that_returns_on_cancel_is_read_again(client, reader, monkeypatch):
    """torch·MLX는 취소되면 그때까지의 부분 출력을 정상 반환하고, 러너는 그것을 병합한다."""
    run_multi = FakeEngine.run_multi

    def _cut(self, paths, out_dir, sink, cancel):
        text = run_multi(self, paths, out_dir, sink, cancel)
        return text[:60] if cancel.is_set() else text

    monkeypatch.setattr(FakeEngine, "run_multi", _cut)
    jid = _cancel_at(client, reader, 4)
    assert any("취소로 중단된 청크" in w for w in _get(client, jid)["warnings"])
    assert len(_pages(client, jid)) == 4
    reader.take()
    assert _retried(client, jid)["status"] == "done"
    assert reader.take() == list(range(4, 11))
    straight = _upload(client)
    wait_done(client, straight, _TIMEOUT_S)
    _assert_same_result(client, jid, straight)


def test_a_job_can_be_canceled_and_continued_more_than_once(client, reader):
    jid = _cancel_at(client, reader, 3)
    reader.hold(7)
    assert _retry(client, jid).status_code == 202
    assert reader.entered.wait(_TIMEOUT_S)
    client.post(f"/api/jobs/{jid}/cancel")
    reader.release.set()
    assert wait_done(client, jid, _TIMEOUT_S)["status"] == "canceled"
    reader.take()
    assert _retried(client, jid)["status"] == "done"
    assert reader.take() == [7, 8, 9, 10]
    straight = _upload(client)
    wait_done(client, straight, _TIMEOUT_S)
    _assert_same_result(client, jid, straight)


def test_canceling_a_queued_retry_keeps_the_finished_pages(client, reader):
    jid = _cancel_at(client, reader, 6)
    before = _outputs(client, jid)
    reader.hold(1)
    _upload(client, 1)
    assert reader.entered.wait(_TIMEOUT_S)
    assert _retry(client, jid).json()["queue_position"] == 1
    assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "canceled"
    body = _get(client, jid)
    assert body["progress"]["total_pages"] == 10 and body["retryable"] is True
    assert _outputs(client, jid) == before
    # 앞선 접수의 큐 항목이 남아 있어도 새로 접수한 차례에 한 번만 돈다
    _upload(client, 2)
    assert _retry(client, jid).json()["queue_position"] == 2
    reader.release.set()
    assert wait_done(client, jid, _TIMEOUT_S)["status"] == "done"
    assert reader.take() == [*range(1, 7), 1, 1, 2, *range(6, 11)]
    assert client.app.state.worker._queue.empty()


@pytest.mark.parametrize("change", ["model", "markdown", "layout", "image", "record"])
def test_a_job_starts_over_when_the_kept_pages_cannot_be_trusted(client, reader, monkeypatch, change):
    jid = _cancel_at(client, reader, 6)
    root = _dir(client, jid)
    if change == "model":
        from dataclasses import replace
        caps = FakeEngine.capabilities
        monkeypatch.setattr(
            FakeEngine, "capabilities", lambda self: replace(caps(self), model_revision="next"))
    elif change == "markdown":
        path = root / "result.md"
        path.write_text(path.read_text(encoding="utf-8").replace("데모", "대모", 1), encoding="utf-8")
    elif change == "layout":
        path = root / "layout.json"
        pages = json.loads(path.read_bytes())
        pages[2]["blocks"].pop()
        path.write_text(json.dumps(pages), encoding="utf-8")
    elif change == "image":
        next((root / "images").glob("p0002_*")).unlink()
    else:
        (root / "resume.json").write_text("{", encoding="utf-8")
    reader.take()
    assert _retried(client, jid)["status"] == "done"
    assert reader.take() == list(range(1, 11))
    straight = _upload(client)
    wait_done(client, straight, _TIMEOUT_S)
    _assert_same_result(client, jid, straight)


def test_images_left_behind_the_finished_pages_are_removed(client, reader):
    """끊긴 페이지를 다시 읽으면 그림이 달라질 수 있다 — 옛 그림이 결과와 ZIP에 남지 않아야 한다."""
    jid = _cancel_at(client, reader, 6)
    root = _dir(client, jid)
    for name in ("images/p0006_9.jpg", "layout/page_0007.jpg"):
        (root / name).write_bytes(b"left over")
    reader.take()
    assert _retried(client, jid)["status"] == "done"
    assert reader.take() == [6, 7, 8, 9, 10]
    straight = _upload(client)
    wait_done(client, straight, _TIMEOUT_S)
    _assert_same_result(client, jid, straight)


def test_a_changed_page_separator_applies_to_new_jobs_only(client, reader):
    """결과를 읽는 쪽은 모두 잡에 고정된 구분자를 쓴다 — 이어 붙이는 쪽도 같아야 한다."""
    straight = _upload(client)
    wait_done(client, straight, _TIMEOUT_S)
    jid = _cancel_at(client, reader, 6)
    client.app.state.worker.settings.page_separator = "\n\n***\n\n"
    reader.take()
    assert _retried(client, jid)["status"] == "done"
    assert reader.take() == [6, 7, 8, 9, 10]
    _assert_same_result(client, jid, straight)


def test_a_job_stopped_by_a_lost_service_continues_before_the_first_placeholder(
    client, reader, monkeypatch,
):
    monkeypatch.setattr("app.pipeline.runner._OUTAGE_SETTLE_S", 0.0)
    down = EngineUnavailable("모의 연결 끊김", during_request=True)
    reader.failing = {page: down for page in range(4, 11)}
    jid = _upload(client)
    body = wait_done(client, jid, _TIMEOUT_S)
    assert body["status"] == "error" and body["retryable"] is True
    assert sum(FAILED_MARK in page for page in _pages(client, jid)) == 2
    reader.failing = {}
    reader.take()
    assert _retried(client, jid)["failed_pages"] == []
    assert reader.take() == list(range(4, 11))
    straight = _upload(client)
    wait_done(client, straight, _TIMEOUT_S)
    _assert_same_result(client, jid, straight)


def test_a_disk_that_is_still_full_keeps_the_finished_pages(client, reader, monkeypatch):
    jid = _cancel_at(client, reader, 6)
    before = _outputs(client, jid)
    write = IncrementalMerger._write_partial
    calls = []

    def _full(self, **kwargs):
        calls.append(self)
        if len(calls) == 1:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        write(self, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(IncrementalMerger, "_write_partial", _full)
        body = _retried(client, jid)
    assert body["status"] == "error" and "페이지까지의 결과는 보존했습니다" in body["error"]
    assert _outputs(client, jid)["result.md"] == before["result.md"]
    reader.take()
    assert _retried(client, jid)["status"] == "done"
    assert reader.take() == [6, 7, 8, 9, 10]


class _CutEngine(PageDroppingEngine):
    """cut_at쪽이 든 청크를 읽다가 취소된 것처럼 끝나는 엔진."""

    cut_at = 0

    def run_multi(self, image_paths, out_dir, sink, cancel):
        if self.cut_at in map(self._page_of, image_paths):
            cancel.set()
        return super().run_multi(image_paths, out_dir, sink, cancel)


@pytest.mark.parametrize("bad", [(), (2, 3, 6)])
def test_the_page_checks_continue_with_their_budget_and_notes(client, bad):
    """충실도 검사의 예산·집계·메시지도 이어진다 — 끝난 결과에 한 번에 끝낸 것과 같은 안내가 남는다."""
    st = client.app.state
    st.settings.pages_per_chunk = 4
    engine = _CutEngine({2, 3, 6, 10, 11}, single_also_bad=bad)
    engine.load()
    st.worker.engine = engine
    pdf = make_texty_pdf(12)

    def _start() -> str:
        return client.post(
            "/api/jobs", files={"file": ("a.pdf", pdf)}, data={"dpi": "72"}).json()["job_id"]

    straight = _start()
    assert wait_done(client, straight, _TIMEOUT_S)["status"] == "done"
    alone, engine.single_calls = engine.single_calls, []
    engine.cut_at = 9
    jid = _start()
    assert wait_done(client, jid, _TIMEOUT_S)["status"] == "canceled"
    engine.cut_at = 0
    assert _retried(client, jid)["status"] == "done"
    assert engine.single_calls == alone
    _assert_same_result(client, jid, straight)


class _LostEngine(PageDroppingEngine):
    """lost_at쪽을 단독으로 다시 읽는 순간 내려가 돌아오지 않는 엔진."""

    lost_at = 0
    down = False

    def _answer(self) -> None:
        if self.down:
            raise EngineUnavailable("모의 연결 끊김", during_request=True)

    def wait_until_ready(self, cancel, on_wait=None):
        self._answer()

    def run_multi(self, image_paths, out_dir, sink, cancel):
        self._answer()
        return super().run_multi(image_paths, out_dir, sink, cancel)

    def run_single(self, image_path, out_dir, sink, cancel):
        self.down = self.down or self._page_of(image_path) == self.lost_at
        self._answer()
        return super().run_single(image_path, out_dir, sink, cancel)


def test_a_chunk_whose_page_check_was_interrupted_is_read_again(client, monkeypatch):
    """본문은 다 읽었어도 검사를 못 끝낸 청크를 넘기면 빠진 본문이 완료된 결과에 그대로 남는다."""
    monkeypatch.setattr("app.pipeline.runner._OUTAGE_SETTLE_S", 0.0)
    st = client.app.state
    st.settings.pages_per_chunk = 4
    engine = _LostEngine({2, 6})
    engine.load()
    st.worker.engine = engine
    pdf = make_texty_pdf(12)

    def _start() -> str:
        return client.post(
            "/api/jobs", files={"file": ("a.pdf", pdf)}, data={"dpi": "72"}).json()["job_id"]

    straight = _start()
    assert wait_done(client, straight, _TIMEOUT_S)["status"] == "done"
    assert engine.single_calls == [2, 6]
    engine.lost_at = 6
    jid = _start()
    body = wait_done(client, jid, _TIMEOUT_S)
    assert body["status"] == "error" and body["retryable"] is True
    assert len(_pages(client, jid)) == 8  # 둘째 청크의 본문은 병합된 뒤에 멈췄다
    engine.lost_at, engine.down = 0, False
    engine.single_calls, engine.multi_calls = [], 0
    assert _retried(client, jid)["status"] == "done"
    assert (engine.single_calls, engine.multi_calls) == ([6], 2)
    _assert_same_result(client, jid, straight)


class _FigureEngine(FakeEngine):
    """텍스트 좌표를 주지 않는 엔진 — 결과에 layout.json이 없다."""

    def _write_raw_pages(self, out_dir, raw_pages):
        pass


@pytest.mark.parametrize("finished", [False, True])
def test_a_result_without_coordinates_is_retried_as_well(client, reader, finished):
    engine = _FigureEngine(delay=0.0)
    engine.load()
    client.app.state.worker.engine = engine
    if finished:
        jid = _done_with_failures(client, reader, 3, total=5)
    else:
        jid = _cancel_at(client, reader, 3, pages=5)
    assert not (_dir(client, jid) / "layout.json").exists()
    reader.take()
    assert _retried(client, jid)["status"] == "done"
    assert reader.take() == ([3] if finished else [3, 4, 5])
    straight = _upload(client, 5)
    wait_done(client, straight, _TIMEOUT_S)
    if finished:
        ours, theirs = _outputs(client, jid), _outputs(client, straight)
        assert sorted(ours) == sorted(theirs)
        boxes = [json.loads(files["images/boxes.json"]) for files in (ours, theirs)]
        assert sorted(boxes[0]) == sorted(boxes[1])
    else:
        _assert_same_result(client, jid, straight)


def test_a_job_stopped_by_a_full_disk_continues(client, reader):
    reader.failing = {6: OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))}
    jid = _upload(client)
    body = wait_done(client, jid, _TIMEOUT_S)
    assert body["status"] == "error" and "저장 공간이 부족해" in body["error"]
    reader.failing = {}
    reader.take()
    assert _retried(client, jid)["status"] == "done"
    assert reader.take() == [6, 7, 8, 9, 10]
    straight = _upload(client)
    wait_done(client, straight, _TIMEOUT_S)
    _assert_same_result(client, jid, straight)


# ── 실패한 페이지만 ────────────────────────────────────────────────────────
def test_only_the_failed_pages_are_read_again(client, reader):
    jid = _done_with_failures(client, reader, 3, 7)
    row = next(job for job in client.get("/api/jobs").json()["jobs"] if job["job_id"] == jid)
    assert (row["failed_pages"], row["retryable"]) == ([3, 7], True)
    old = _pages(client, jid)
    files = _outputs(client, jid)

    body = _retried(client, jid)
    assert (body["status"], body["failed_pages"], body["retryable"]) == ("done", [], False)
    assert body["warnings"] == [] and not any(STOPPED in n for n in body["notices"])
    assert reader.take() == [3, 7]
    new = _pages(client, jid)
    assert [n for n in range(1, 11) if new[n - 1] != old[n - 1]] == [3, 7]
    assert FAILED_MARK not in "".join(new)
    changed = {name for name, data in _outputs(client, jid).items() if files.get(name) != data}
    assert {name for name in changed if "/" in name and "p0003" not in name and "0007" not in name} == {
        "images/boxes.json", "layout/page_0003.jpg"}
    layout = json.loads((_dir(client, jid) / "layout.json").read_bytes())
    assert [page["page"] for page in layout] == list(range(1, 11))
    assert all(page["blocks"] for page in layout)

    straight = _upload(client)
    wait_done(client, straight, _TIMEOUT_S)
    ours, theirs = _outputs(client, jid), _outputs(client, straight)
    assert sorted(ours) == sorted(theirs)
    assert ours["result.pages.json"] == theirs["result.pages.json"]
    assert _retry(client, jid).status_code == 409


def test_a_page_that_fails_again_keeps_its_placeholder_and_gets_a_new_warning(client, reader):
    jid = _done_with_failures(client, reader, 3, 7)
    old = _pages(client, jid)
    reader.failing = {7: EngineError("다른 사유")}
    body = _retried(client, jid)
    assert (body["status"], body["failed_pages"], body["retryable"]) == ("done", [7], True)
    assert len(body["warnings"]) == 1
    assert body["warnings"][0].startswith("7페이지: ") and "다른 사유" in body["warnings"][0]
    new = _pages(client, jid)
    assert FAILED_MARK in new[6] and new[6] == old[6] and FAILED_MARK not in new[2]


def test_when_every_page_fails_again_nothing_changes(client, reader):
    jid = _done_with_failures(client, reader, 1, 2, total=3)
    before = _outputs(client, jid)
    reader.failing = {1: EngineError("또 실패"), 2: EngineError("또 실패")}
    body = _retried(client, jid)
    assert (body["status"], body["failed_pages"]) == ("done", [1, 2])
    assert _outputs(client, jid) == before


def test_an_unavailable_engine_returns_the_job_to_its_old_result(client, reader, monkeypatch):
    jid = _done_with_failures(client, reader, 3)
    before, old = _outputs(client, jid), _get(client, jid)
    engine = client.app.state.engine

    def _down(*_args, **_kwargs):
        raise EngineError("모델 서비스에 연결할 수 없습니다")

    events = client.app.state.broker.subscribe(jid)
    engine._loaded = False
    with monkeypatch.context() as patch:
        patch.setattr(engine, "wait_until_ready", _down)
        body = _retried(client, jid)
    assert (body["status"], body["error"], body["failed_pages"]) == ("done", None, [3])
    assert body["progress"] == old["progress"] and body["finished_at"] == old["finished_at"]
    assert body["warnings"] == old["warnings"]
    assert [n for n in body["notices"] if STOPPED in n and "연결할 수 없습니다" in n]
    assert _outputs(client, jid) == before
    # 구독자는 실패를 듣고 상세를 다시 읽는다
    _until(lambda: events.qsize() and events.queue[-1][0] == "error")
    assert "연결할 수 없습니다" in events.queue[-1][1]["message"]
    # 다시 시도에 성공하면 지난번에 멈췄다는 안내도 사라진다
    assert _retried(client, jid)["failed_pages"] == []
    assert not any(STOPPED in n for n in _get(client, jid)["notices"])


def test_a_canceled_page_retry_keeps_the_pages_read_so_far(client, reader):
    jid = _done_with_failures(client, reader, 3, 7)
    old = _pages(client, jid)
    events = client.app.state.broker.subscribe(jid)
    reader.hold(7)
    assert _retry(client, jid).status_code == 202
    assert reader.entered.wait(_TIMEOUT_S)
    # 바꾸기 전까지는 옛 결과를 그대로 읽을 수 있다
    assert client.get(f"/api/jobs/{jid}/markdown").text.count(FAILED_MARK) == 2
    assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "canceling"
    reader.release.set()
    body = wait_done(client, jid, _TIMEOUT_S)
    assert (body["status"], body["error"], body["failed_pages"]) == ("done", None, [7])
    assert [w.split(":")[0] for w in body["warnings"]] == ["7페이지"]
    assert not any(STOPPED in n for n in body["notices"])
    new = _pages(client, jid)
    assert FAILED_MARK not in new[2] and new[6] == old[6]
    _until(lambda: events.qsize() and events.queue[-1][0] == "error")
    assert events.queue[-1][1]["canceled"] is True
    assert not (_dir(client, jid) / ".retry").exists()


def test_canceling_a_queued_page_retry_returns_to_done(client, reader):
    jid = _done_with_failures(client, reader, 3)
    before = _get(client, jid)
    reader.hold(1)
    _upload(client, 1)
    assert reader.entered.wait(_TIMEOUT_S)
    assert _retry(client, jid).status_code == 202
    assert client.post(f"/api/jobs/{jid}/cancel").json()["status"] == "done"
    reader.release.set()
    after = _get(client, jid)
    assert after == before


@pytest.mark.parametrize("broken_at", ["page", "staging", "publish"])
def test_a_full_disk_during_a_page_retry_leaves_a_whole_result(client, reader, monkeypatch, broken_at):
    jid = _done_with_failures(client, reader, 3, 7)
    before = _outputs(client, jid)
    full = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    def _fail(*_args, **_kwargs):
        raise full

    if broken_at == "page":
        reader.failing = {7: full}
    elif broken_at == "staging":
        monkeypatch.setattr(rerun.FailedPagesMerger, "_write_partial", _fail)
    else:
        monkeypatch.setattr(rerun, "atomic_json", _fail)
    body = _retried(client, jid)
    assert body["status"] == "done"
    assert [n for n in body["notices"] if STOPPED in n]
    if broken_at == "page":  # 다 읽은 페이지는 반영했다
        assert body["failed_pages"] == [7] and FAILED_MARK not in _pages(client, jid)[2]
    else:
        assert body["failed_pages"] == [3, 7] and _outputs(client, jid) == before


def test_a_result_that_could_not_be_moved_completely_is_not_complete(client, reader, monkeypatch):
    """확정한 새 결과를 옮기다 디스크가 막히면 섞인 채 완료로 두지 않는다."""
    jid = _done_with_failures(client, reader, 3)
    replace = os.replace

    def _stuck(source, target):
        if str(source).endswith(".retry/layout.json"):
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        replace(source, target)

    monkeypatch.setattr(rerun.os, "replace", _stuck)
    body = _retried(client, jid)
    assert body["status"] == "error" and body["retryable"] is True
    assert client.get(f"/api/jobs/{jid}/archive").status_code == 409
    monkeypatch.setattr(rerun.os, "replace", replace)
    reader.take()
    body = _retried(client, jid)
    assert (body["status"], body["failed_pages"], body["warnings"]) == ("done", [], [])
    assert reader.take() == []
    assert not (_dir(client, jid) / ".retry").exists()


def test_a_page_retry_with_another_model_says_so(client, reader, monkeypatch):
    from dataclasses import replace

    jid = _done_with_failures(client, reader, 3)
    caps = FakeEngine.capabilities
    monkeypatch.setattr(
        FakeEngine, "capabilities", lambda self: replace(caps(self), model_id="other-model"))
    body = _retried(client, jid)
    assert body["status"] == "done" and body["failed_pages"] == []
    assert body["model_id"] == "fake-engine"
    assert [n for n in body["notices"] if n.startswith("3페이지") and "other-model" in n]


# ── 접수 ───────────────────────────────────────────────────────────────────
def test_two_clicks_start_one_run(client, reader):
    jid = _cancel_at(client, reader, 6)
    reader.take()
    reader.hold(6)
    with ThreadPoolExecutor(2) as pool:
        answers = list(pool.map(lambda _n: _retry(client, jid), range(2)))
    assert sorted(answer.status_code for answer in answers) == [202, 409]
    assert isinstance(next(a for a in answers if a.status_code == 409).json()["detail"], str)
    reader.release.set()
    assert wait_done(client, jid, _TIMEOUT_S)["status"] == "done"
    assert reader.take() == [6, 7, 8, 9, 10]


def test_jobs_that_cannot_be_retried(client, reader):
    assert _retry(client, "j_000000000000").status_code == 404
    jid = _upload(client, 2)
    done = wait_done(client, jid, _TIMEOUT_S)
    assert (done["failed_pages"], done["retryable"]) == ([], False)
    assert _retry(client, jid).status_code == 409
    canceled = _cancel_at(client, reader, 2)
    (_dir(client, canceled) / "source.pdf").unlink()
    assert _get(client, canceled)["retryable"] is False
    assert _retry(client, canceled).status_code == 409


def test_a_retry_passes_the_same_limits_as_an_upload(client, reader, monkeypatch):
    st = client.app.state
    jid = _cancel_at(client, reader, 6)
    with monkeypatch.context() as patch:
        patch.setattr("app.api._storage_status", lambda _st: {"low": True, "free_bytes": 0})
        assert _retry(client, jid).status_code == 507
    st.settings.max_queued_jobs = 1
    reader.hold(1)
    _upload(client, 1)
    assert reader.entered.wait(_TIMEOUT_S)
    waiting = _upload(client, 1)
    full = _retry(client, jid)
    assert full.status_code == 503 and int(full.headers["Retry-After"]) > 0
    assert _get(client, jid)["status"] == "canceled"
    client.delete(f"/api/jobs/{waiting}")
    monkeypatch.setattr("app.api._AbuseGuard.check_rate", _too_many)
    limited = _retry(client, jid)
    assert limited.status_code == 429 and limited.headers["Retry-After"] == "7"
    assert st.arriving_jobs == 0


def _too_many(_self, _keys, cost=1):
    from fastapi import HTTPException

    raise HTTPException(429, "잠시 후 다시 시도하세요", headers={"Retry-After": "7"})


def test_a_retry_that_cannot_be_recorded_is_not_queued(client, reader, monkeypatch):
    jid = _cancel_at(client, reader, 6)
    before = _meta(client, jid)
    store = client.app.state.store
    save = store.save
    calls = []

    def _once(job):
        calls.append(job)
        if len(calls) == 1:
            raise OSError(errno.ENOSPC, "가득 참")
        save(job)

    monkeypatch.setattr(store, "save", _once)
    assert _retry(client, jid).status_code == 507
    assert _get(client, jid)["status"] == "canceled"
    assert _meta(client, jid) == before


def test_a_retried_job_heads_the_history(client, reader):
    first = _cancel_at(client, reader, 6)
    second = _upload(client, 1)
    wait_done(client, second, _TIMEOUT_S)
    created = "2026-01-01T00:00:00+00:00"
    client.app.state.store.get(first).created_at = created
    client.app.state.store.get(second).created_at = "2026-01-01T00:00:09+00:00"
    assert [job["job_id"] for job in client.get("/api/jobs").json()["jobs"]] == [second, first]
    assert _retried(client, first)["created_at"] == created
    assert [job["job_id"] for job in client.get("/api/jobs").json()["jobs"]] == [first, second]
    page = client.get(f"/api/jobs?limit=1&before={first}").json()
    assert [job["job_id"] for job in page["jobs"]] == [second]


def test_subscribers_get_the_events_of_the_new_run_only(client, reader):
    jid = _cancel_at(client, reader, 6)
    reader.hold(6)
    assert _retry(client, jid).status_code == 202
    assert reader.entered.wait(_TIMEOUT_S)
    events, replay, _ = client.app.state.broker.subscribe_with_replay(jid)
    # 다시 읽지 않는 페이지도 마커와 함께 나온다 — 화면은 k번째 마커를 k페이지로 센다
    live = replay + "".join(
        data["text"] for kind, data in list(events.queue) if kind == "token")
    assert live.count("<PAGE>") in (5, 6)
    assert [live.index(f"page_{page:04d}") for page in range(1, 6)] == sorted(
        live.index(f"page_{page:04d}") for page in range(1, 6))
    reader.release.set()
    wait_done(client, jid, _TIMEOUT_S)
    kinds = []
    while not kinds or kinds[-1] not in ("done", "error"):
        kinds.append(events.get(timeout=_TIMEOUT_S)[0])
    assert kinds[-1] == "done"
    with pytest.raises(queue.Empty):
        events.get_nowait()


def test_the_live_view_counts_the_pages_a_page_retry_skips(client, reader):
    jid = _done_with_failures(client, reader, 3, 7)
    reader.hold(7)
    assert _retry(client, jid).status_code == 202
    assert reader.entered.wait(_TIMEOUT_S)
    _, replay, _ = client.app.state.broker.subscribe_with_replay(jid)
    segments = replay.split("<PAGE>")[1:]
    assert len(segments) in (6, 7)
    assert all(f"page_{n:04d}" in text for n, text in enumerate(segments[:6], 1))
    reader.release.set()
    wait_done(client, jid, _TIMEOUT_S)


def test_a_retry_waits_until_the_last_run_has_let_go(client, reader, monkeypatch):
    """상태는 뒷정리보다 먼저 끝난 것으로 보인다 — 그 사이의 접수는 새 실행을 잃지 않는다."""
    store = client.app.state.store
    finish, held, go = store.finish, threading.Event(), threading.Event()

    def _slow(job, *args):
        result = finish(job, *args)
        held.set()
        assert go.wait(_TIMEOUT_S)
        return result

    monkeypatch.setattr(store, "finish", _slow)
    monkeypatch.setattr("app.api._RETRY_RELEASE_WAIT_S", 0.05)
    reader.failing = {2: EngineError("모의 추론 실패")}
    jid = _upload(client, 3)
    assert held.wait(_TIMEOUT_S)
    early = _retry(client, jid)
    assert early.status_code == 503 and "Retry-After" in early.headers
    monkeypatch.setattr(store, "finish", finish)
    go.set()
    monkeypatch.setattr("app.api._RETRY_RELEASE_WAIT_S", _TIMEOUT_S)
    reader.failing = {}
    assert _retried(client, jid)["failed_pages"] == []


# ── 삭제·재시작 ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("finished", [False, True])
def test_trashing_a_job_during_its_retry_keeps_the_source(client, reader, finished):
    if finished:
        jid = _done_with_failures(client, reader, 6)
    else:
        jid = _cancel_at(client, reader, 6)
    reader.hold(6)
    assert _retry(client, jid).status_code == 202
    assert reader.entered.wait(_TIMEOUT_S)
    assert client.delete(f"/api/jobs/{jid}").status_code == 204
    assert _retry(client, jid).status_code == 404
    reader.release.set()
    _until(lambda: client.app.state.worker.current_job_id is None)
    assert (_dir(client, jid) / "source.pdf").is_file()
    assert client.app.state.cancel_events == {}


def _snapshot(client, jid: str) -> dict[str, bytes]:
    root = _dir(client, jid)
    return {
        str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()
    }


def _restore(settings, jid: str, files: dict[str, bytes]) -> None:
    """프로세스가 죽은 순간의 디스크로 되돌린다."""
    root = settings.jobs_dir / jid
    for path in root.rglob("*"):
        if path.is_file():
            path.unlink()
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)


@pytest.mark.parametrize("finished", [False, True])
def test_a_queued_retry_survives_a_restart(settings, reader, finished):
    settings.pages_per_chunk = 1
    with TestClient(create_app(settings)) as client:
        jid = _done_with_failures(client, reader, 6) if finished else _cancel_at(client, reader, 6)
        reader.hold(1)
        _upload(client, 1)
        assert reader.entered.wait(_TIMEOUT_S)
        assert _retry(client, jid).status_code == 202
        files = _snapshot(client, jid)
        reader.release.set()
    _restore(settings, jid, files)
    reader.take()
    with TestClient(create_app(settings)) as client:
        body = wait_done(client, jid, _TIMEOUT_S)
        assert (body["status"], body["failed_pages"], body["warnings"]) == ("done", [], [])
        assert reader.take() == ([6] if finished else [6, 7, 8, 9, 10])


def test_a_retry_that_waits_for_the_model_stays_queued_at_shutdown(settings, reader, monkeypatch):
    from app.engine.base import JobCanceled

    settings.pages_per_chunk = 1
    app = create_app(settings)
    with TestClient(app) as client:
        jid = _done_with_failures(client, reader, 6)
        entered = threading.Event()

        def _wait(cancel, on_wait=None):
            entered.set()
            cancel.wait(_TIMEOUT_S)
            raise JobCanceled()

        monkeypatch.setattr(app.state.engine, "wait_until_ready", _wait)
        app.state.engine._loaded = False
        assert _retry(client, jid).status_code == 202
        assert entered.wait(_TIMEOUT_S)
    with TestClient(create_app(settings)) as client:
        body = wait_done(client, jid, _TIMEOUT_S)
        assert (body["status"], body["failed_pages"]) == ("done", [])
    assert reader.take() == [6]


def test_a_crash_during_a_resumed_run_is_an_error_that_can_be_retried(settings, reader):
    settings.pages_per_chunk = 1
    with TestClient(create_app(settings)) as client:
        jid = _cancel_at(client, reader, 4)
        reader.hold(8)
        assert _retry(client, jid).status_code == 202
        assert reader.entered.wait(_TIMEOUT_S)
        files = _snapshot(client, jid)
        reader.release.set()
    _restore(settings, jid, files)
    reader.take()
    with TestClient(create_app(settings)) as client:
        body = _get(client, jid)
        assert (body["status"], body["retryable"]) == ("error", True)
        assert reader.take() == []  # 재시작이 저절로 다시 시작하지 않는다
        assert _retried(client, jid)["status"] == "done"
        assert reader.take() == [8, 9, 10]
        straight = _upload(client)
        wait_done(client, straight, _TIMEOUT_S)
        _assert_same_result(client, jid, straight)


def test_a_crash_during_a_page_retry_returns_to_the_old_result(settings, reader):
    settings.pages_per_chunk = 1
    with TestClient(create_app(settings)) as client:
        jid = _done_with_failures(client, reader, 3, 7)
        before, old = _outputs(client, jid), _get(client, jid)
        reader.hold(7)
        assert _retry(client, jid).status_code == 202
        assert reader.entered.wait(_TIMEOUT_S)
        files = _snapshot(client, jid)
        assert any(name.startswith(".retry/") for name in files)
        reader.release.set()
    _restore(settings, jid, files)
    with TestClient(create_app(settings)) as client:
        body = _get(client, jid)
        assert (body["status"], body["failed_pages"], body["retryable"]) == ("done", [3, 7], True)
        assert body["progress"] == old["progress"] and body["finished_at"] == old["finished_at"]
        assert _outputs(client, jid) == before
        assert _retried(client, jid)["failed_pages"] == []


@pytest.mark.parametrize("moved", range(6))
def test_a_crash_while_the_new_pages_are_moved_is_completed_by_the_restart(
    settings, reader, monkeypatch, moved,
):
    """moved개를 옮긴 순간의 디스크로 다시 시작한다 — 어디서 죽어도 새 결과로 끝난다."""
    settings.pages_per_chunk = 1
    seen: list[dict[str, bytes]] = []
    replace = os.replace
    with TestClient(create_app(settings)) as client:
        jid = _done_with_failures(client, reader, 3)

        def _watch(source, target):
            if "/.retry/" in str(source) and not str(target).endswith("commit.json") \
                    and "/.retry/" not in str(target):
                seen.append(_snapshot(client, jid))
            replace(source, target)

        monkeypatch.setattr(rerun.os, "replace", _watch)
        assert _retried(client, jid)["failed_pages"] == []
        monkeypatch.setattr(rerun.os, "replace", replace)
        after = _outputs(client, jid)
    assert len(seen) == 6, [sorted(files) for files in seen]
    _restore(settings, jid, seen[moved])
    with TestClient(create_app(settings)) as client:
        body = _get(client, jid)
        assert (body["status"], body["failed_pages"], body["warnings"]) == ("done", [], [])
        assert not any(STOPPED in n for n in body["notices"])
        assert _outputs(client, jid) == after


# ── 번역·내보내기 ──────────────────────────────────────────────────────────
_ENGLISH = (
    "The alpha experiment on {stem} describes every step in detail.\n\n"
    "The beta experiment on {stem} reports the measured accuracy values.\n"
)


def _translated(client, jid: str, **body) -> dict:
    started = client.post(f"/api/jobs/{jid}/translate", json=body)
    assert started.status_code == 202, started.text
    _until(lambda: (jid, "ko") not in client.app.state.translate_tasks)
    return client.get(f"/api/jobs/{jid}/translate/state").json()


def test_a_translation_of_the_old_text_is_withdrawn_but_its_units_are_reused(
    client, reader, provider, monkeypatch,  # noqa: F811
):
    monkeypatch.setattr(FakeEngine, "page_template", _ENGLISH)
    jid = _done_with_failures(client, reader, 2, total=3)
    url = f"/api/jobs/{jid}"
    assert _translated(client, jid)["status"] == "done"
    provider.take()
    old_zip = client.get(f"{url}/archive").content
    old_html = client.get(f"{url}/document.html").text

    assert _retried(client, jid)["failed_pages"] == []
    state = client.get(f"{url}/translate/state").json()
    assert state["status"] == "error" and state.get("last_success") is None
    assert "다시 번역" in state["error"]
    assert client.get(f"{url}/markdown?lang=ko").status_code == 404
    assert client.get(f"{url}/pdf?lang=ko").status_code in (404, 409)
    archive = client.get(f"{url}/archive").content
    assert archive != old_zip
    assert client.get(f"{url}/document.html").text != old_html

    state = _translated(client, jid)
    assert state["status"] == "done", state
    # 새로 읽은 문단과, 문맥으로 함께 보내는 앞 문단이 바뀐 바로 다음 문단만 보낸다
    sent = provider.take()
    assert [text for text in sent if "page_0002" not in text] == [
        "The alpha experiment on page_0003 describes every step in detail."], sent
    korean = client.get(f"{url}/markdown?lang=ko").text
    assert koreanize("The alpha experiment on page_0001 describes every step in detail.") in korean
    assert FAILED_MARK not in korean


def test_a_page_retry_that_changes_nothing_keeps_the_translation(
    client, reader, provider, monkeypatch,  # noqa: F811
):
    monkeypatch.setattr(FakeEngine, "page_template", _ENGLISH)
    jid = _done_with_failures(client, reader, 2, total=3)
    run_id = _translated(client, jid)["run_id"]
    reader.failing = {2: EngineError("또 실패")}
    assert _retried(client, jid)["failed_pages"] == [2]
    state = client.get(f"/api/jobs/{jid}/translate/state").json()
    assert (state["status"], state["run_id"]) == ("done", run_id)


@pytest.mark.parametrize("restarted", [False, True])
def test_a_finished_replacement_is_never_repeated(
    settings, reader, provider, monkeypatch, restarted,  # noqa: F811
):
    """다시 읽기를 끝낸 직후 죽으면 옮긴 기록이 남는다 — 다음 다시 읽기가 그것을 되풀이해 새 번역을
    거두면 안 된다."""
    monkeypatch.setattr(FakeEngine, "page_template", _ENGLISH)
    settings.pages_per_chunk = 1

    def _again(client, jid: str) -> None:
        run_id = _translated(client, jid)["run_id"]
        assert _retried(client, jid)["failed_pages"] == [2]
        state = client.get(f"/api/jobs/{jid}/translate/state").json()
        assert (state["status"], state["run_id"]) == ("done", run_id)
        assert client.get(f"/api/jobs/{jid}/markdown?lang=ko").status_code == 200

    with TestClient(create_app(settings)) as client:
        jid = _done_with_failures(client, reader, 1, 2, total=3)
        root = _dir(client, jid)
        reader.failing = {2: EngineError("또 실패")}
        with monkeypatch.context() as patch:
            patch.setattr("app.jobs.rerun.discard", lambda _dir: None)
            assert _retried(client, jid)["failed_pages"] == [2]
            assert (root / ".retry" / "commit.json").is_file()
        if not restarted:
            _again(client, jid)
    if restarted:
        (root / "work" / "chunk_00").mkdir(parents=True)
        activity = (root / "meta.json").stat().st_mtime_ns
        with TestClient(create_app(settings)) as client:
            assert _get(client, jid)["status"] == "done"
            assert not (root / ".retry").exists() and not (root / "work").exists()
            assert (root / "meta.json").stat().st_mtime_ns == activity  # 보존 기한을 늘리지 않는다
            _again(client, jid)


def test_a_job_is_not_retried_while_it_is_translated(
    client, reader, provider, monkeypatch,  # noqa: F811
):
    monkeypatch.setattr(FakeEngine, "page_template", _ENGLISH)
    jid = _done_with_failures(client, reader, 2, total=3)
    provider.gate = threading.Event()
    assert client.post(f"/api/jobs/{jid}/translate", json={}).status_code == 202
    assert _get(client, jid)["retryable"] is False
    assert client.get("/api/jobs").json()["jobs"][0]["retryable"] is False
    refused = _retry(client, jid)
    assert refused.status_code == 409 and "번역" in refused.json()["detail"]
    provider.gate.set()
    _until(lambda: (jid, "ko") not in client.app.state.translate_tasks)
    assert _get(client, jid)["retryable"] is True
    # 거꾸로, 다시 읽는 동안에는 번역을 시작하지 않는다
    reader.hold(2)
    assert _retry(client, jid).status_code == 202
    assert reader.entered.wait(_TIMEOUT_S)
    assert client.post(f"/api/jobs/{jid}/translate", json={}).status_code == 409
    reader.release.set()
    wait_done(client, jid, _TIMEOUT_S)
