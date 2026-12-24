"""프로세스가 파일 하나를 바꾸는 순간 죽어도(SIGKILL) 다음 시작이 온전한 상태로 돌아오는가."""

import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from app.jobs import JobStore

# 정한 경로를 바꾸기 직전(before)이나 직후(after)에 스스로 죽는 프로세스에서 script를 돌린다.
_KILLER = """
import os, signal, sys
from pathlib import Path

jobs_dir, operation, wanted, moment = Path(sys.argv[1]), *sys.argv[2:5]

def _dying(action, path_of):
    def run(*args, **kwargs):
        hit = Path(path_of(*args)).name.startswith(wanted)
        if hit and moment == "before":
            os.kill(os.getpid(), signal.SIGKILL)
        value = action(*args, **kwargs)
        if hit:
            os.kill(os.getpid(), signal.SIGKILL)
        return value
    return run

if operation == "replace":
    os.replace = _dying(os.replace, lambda source, target: target)
elif operation == "rename":
    Path.rename = _dying(Path.rename, lambda source, target: source)
else:
    Path.unlink = _dying(Path.unlink, lambda path, *args: path)

from app.jobs import JobStore
store = JobStore(jobs_dir)
"""


def _killed(jobs_dir: Path, operation: str, wanted: str, moment: str, script: str) -> None:
    done = subprocess.run(
        [sys.executable, "-c", _KILLER + textwrap.dedent(script), str(jobs_dir), operation, wanted, moment],
        cwd=Path(__file__).resolve().parents[1], env={**os.environ, "PYTHONPATH": "."},
        capture_output=True, text=True, timeout=120,
    )
    assert done.returncode == -signal.SIGKILL, done.stderr


def _restart(jobs_dir: Path) -> JobStore:
    store = JobStore(jobs_dir)
    store.load_existing()
    return store


_FINISHED = """
job = store.create("a.pdf", "multi", 72)
(job.dir / "source.pdf").write_bytes(b"%PDF-1.4 kept")
store.finish(job, "done")
"""


@pytest.mark.parametrize("operation, wanted, moment, kept", [
    ("replace", ".delete-pending-", "before", True),  # 아무 기록도 남지 않았다
    ("replace", ".deleted-", "before", True),  # 삭제했다고 답하지 않았고 지운 것도 없다
    ("unlink", ".delete-pending-", "before", False),  # 삭제가 확정된 뒤다
    ("unlink", ".delete-pending-", "after", False),
    ("unlink", ".deleted-", "before", False),
])
def test_a_delete_that_was_cut_off_leaves_no_unreadable_job(tmp_path, operation, wanted, moment, kept):
    _killed(tmp_path, operation, wanted, moment, _FINISHED + "store.delete_dir(job)")
    for _start in range(2):
        store = _restart(tmp_path)
        assert (len(store.list()), store.quarantined_jobs, store.skipped_jobs) == (kept, 0, 0)
        assert not list(tmp_path.glob(".delete*")) and not (tmp_path / ".recovery").exists()
        assert len(list(tmp_path.glob("j_*"))) == kept
    if kept:
        job = store.list()[0]
        assert (job.dir / "source.pdf").read_bytes() == b"%PDF-1.4 kept"
        store.delete_dir(job)
        assert not list(tmp_path.glob("j_*")) and not list(tmp_path.glob(".delete*"))


@pytest.mark.parametrize("wanted", [".delete-pending-", ".deleted-"])
def test_a_delete_whose_record_may_be_lost_keeps_the_files(tmp_path, wanted):
    """표식은 보이지만 디렉터리에 확정되기 전이다 — 저장 장치 오류로 쓰기가 모두 막혀 격리됐다고
    답한 경우와 디스크의 모습이 같아, 지우지도 목록에 되돌리지도 않는다."""
    _killed(tmp_path, "replace", wanted, "after", _FINISHED + "store.delete_dir(job)")
    store = _restart(tmp_path)
    assert store.list() == [] and store.quarantined_jobs == 1
    assert next((tmp_path / ".recovery").glob("j_*/source.pdf")).read_bytes() == b"%PDF-1.4 kept"


def test_an_upload_that_was_cut_off_is_kept_but_is_not_an_unreadable_job(tmp_path):
    _killed(tmp_path, "rename", ".incoming-", "before", """
        job = store.create("a.pdf", "multi", 72, staged=True)
        (job.dir / "source.pdf").write_bytes(b"%PDF-1.4 sent")
        store.mark_submitted(job)
    """)
    for _start in range(2):
        store = _restart(tmp_path)
        assert (store.list(), store.quarantined_jobs) == ([], 0)
    recovered = tmp_path / ".recovery"
    assert next(recovered.glob(".incoming-j_*/source.pdf")).read_bytes() == b"%PDF-1.4 sent"
    # 정말로 읽을 수 없는 작업은 그대로 센다
    (tmp_path / "j_0123456789ab").mkdir()
    (tmp_path / "j_0123456789ab" / "meta.json").write_text("{", encoding="utf-8")
    assert _restart(tmp_path).quarantined_jobs == 1
    assert _restart(tmp_path).quarantined_jobs == 1


def test_a_cut_off_meta_write_leaves_no_temporary_file(tmp_path):
    _killed(tmp_path, "replace", "meta.json", "before", """
        job = store.create("a.pdf", "multi", 72)
    """)
    folder = next(tmp_path.glob("j_*"))
    assert [path.suffix for path in folder.iterdir()] == [".tmp"]
    (folder / "meta.json").write_text(json.dumps({
        "id": folder.name, "filename": "a.pdf", "status": "error",
    }), encoding="utf-8")
    assert len(_restart(tmp_path).list()) == 1
    assert [path.name for path in folder.iterdir()] == ["meta.json"]


# 3쪽 가운데 2쪽을 읽지 못한 완료된 잡을 만들고, 그 쪽을 다시 읽는 동안의 n번째 파일 조작 직전에 죽는
# 자식을 n마다 하나씩 띄운다. 자식마다 자기 사본(case-n)에서 돈다. 끝까지 산 자식이 마지막이다.
_REREAD_SWEEP = """
import os, shutil, signal, sys, threading
from pathlib import Path

import pymupdf

from app.config import Settings
from app.engine.base import EngineError
from app.engine.fake import FakeEngine
from app.jobs import EventBroker, JobStore
from app.pipeline.runner import execute_job

root = Path(sys.argv[1])
failing, fake_page = {2}, FakeEngine._fake_page

def _page(self, image_path, *args):
    if int(image_path.stem[5:]) in failing:
        raise EngineError("모의 추론 실패")
    return fake_page(self, image_path, *args)

FakeEngine._fake_page = _page
engine = FakeEngine(delay=0.0)
engine.load()
settings = Settings(engine="fake", device="cpu", data_dir=root, pages_per_chunk=1)

def convert(store, job):
    execute_job(job, store, EventBroker(), engine, settings, threading.Event())

store = JobStore(root / "base")
job = store.create("a.pdf", "multi", 72)
with pymupdf.open() as doc:
    for _ in range(3):
        doc.new_page().insert_text((72, 80), "sample")
    doc.save(job.dir / "source.pdf")
convert(store, job)
assert (job.status, job.failed_pages) == ("done", [2]), job.error
failing.clear()

def arm(n):
    left = [n]
    def dying(action):
        def run(*args, **kwargs):
            left[0] -= 1
            if not left[0]:
                os.kill(os.getpid(), signal.SIGKILL)
            return action(*args, **kwargs)
        return run
    os.replace, os.unlink, Path.unlink = dying(os.replace), dying(os.unlink), dying(Path.unlink)
    shutil.rmtree = dying(shutil.rmtree)

for n in range(1, 500):
    case = root / f"case-{n}"
    shutil.copytree(root / "base", case)
    pid = os.fork()
    if not pid:
        code = 1
        try:
            store = JobStore(case)
            store.load_existing()
            job = store.get(job.id)
            store.mark_resubmitted(job)
            arm(n)
            convert(store, job)
            code = 0 if job.failed_pages == [] else 1
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    if not os.WIFSIGNALED(status):
        sys.exit(os.waitstatus_to_exitcode(status))
"""


def _result(folder: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in folder.rglob("*") if path.is_file() and path.name != "meta.json"
    }


def test_a_page_retry_that_is_cut_off_anywhere_leaves_one_whole_result(tmp_path):
    done = subprocess.run(
        [sys.executable, "-c", _REREAD_SWEEP, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYTHONPATH": ".", "PDF_WORKER_MODE": "inline"},
        capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0, done.stderr
    cases = sorted(tmp_path.glob("case-*"), key=lambda path: int(path.name[5:]))
    old, new = _result(next((tmp_path / "base").glob("j_*"))), _result(next(cases[-1].glob("j_*")))
    assert len(cases) > 20 and old["layout.json"] != new["layout.json"]
    ended = []
    for case in cases:
        for _start in range(2):  # 한 번 더 시작해도 달라지지 않는다
            store = _restart(case)
            assert (store.quarantined_jobs, store.skipped_jobs) == (0, 0), case.name
            job, = store.list()
            if job.status == "queued":  # 시작을 기록하기 전에 죽었다 — 원래 순서대로 다시 실행된다
                assert _result(job.dir) == old and job.rereading, case.name
                continue
            assert job.status == "done" and job.retry is None, case.name
            assert _result(job.dir) == (old if job.failed_pages else new), case.name
            assert bool(job.warnings) == bool(job.failed_pages), case.name
        ended.append(job.failed_pages)
    # 확정하기 전에는 옛 결과, 확정한 뒤에는 새 결과다 — 되돌아가지 않는다
    assert ended == sorted(ended, reverse=True) and {len(pages) for pages in ended} == {0, 1}
