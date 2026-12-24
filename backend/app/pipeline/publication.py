"""Publish translations through the last_success pointer in state.json.

Every request pins a directory. A rerun can change the pointer while a reader,
PDF builder or download is active without changing any of their input files.
Versioned images retain the prior publication record across reruns.
Legacy jobs without a run ID continue to use the original flat paths.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import re
import threading
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from ..storage import atomic_json
from . import artifacts
from .page_index import index_path, read_markdown_text, read_pages

logger = logging.getLogger(__name__)

# Only small metadata writes and the last cancellation check use this lock.
# Model calls, validation and rendering happen outside it.
commit_lock = threading.RLock()
_RUN_ID = re.compile("[a-f0-9]{32}")


def state_for(directory: Path, lang: str) -> dict:
    try:
        state = json.loads(artifacts.translate_state(directory, lang).read_bytes())
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def last_success(root: Path, lang: str, state: dict) -> dict | None:
    previous = state.get("last_success")
    if isinstance(previous, dict):
        # A completed attempt is its own publication. A pending, canceled or
        # failed attempt can only refer back to a different run.
        active = state.get("run_id")
        same_run = previous.get("run_id") == active
        if active and same_run != (state.get("status") == "done"):
            return None
        return previous
    if (state.get("status") == "done" and not state.get("run_id")
            and artifacts.markdown(root, lang).is_file()):
        # Keep the completion counters when a new attempt replaces the old state.
        return {
            "legacy": True, "run_id": None, "finished_at": state.get("finished_at"),
            "total": state.get("total"), "current": state.get("current"),
        }
    return None


def run_dir(root: Path, lang: str, run_id: str) -> Path:
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid translation run identifier")
    return artifacts.translate_dir(root, lang) / "runs" / run_id


def published_dir(root: Path, lang: str, state: dict) -> Path:
    success = last_success(root, lang, state)
    if not success and state.get("last_success"):
        raise ValueError("번역 성공본의 실행 번호를 확인할 수 없습니다.")
    if not success or success.get("legacy"):
        return root
    folder = run_dir(root, lang, success.get("run_id"))
    if not _files_match(folder, lang, success):
        raise ValueError("번역 성공본이 손상되었습니다. 다시 생성하세요.")
    return folder


def remember_publication(root: Path, lang: str, previous: dict | None) -> None:
    """Archive the outgoing pointer before replacing it. Never mark a candidate run."""
    if not previous or previous.get("legacy"):
        return
    try:
        folder = run_dir(root, lang, previous.get("run_id"))
    except ValueError:
        return  # Malformed prior state must not prevent a repair.
    if _files_match(folder, lang, previous):
        atomic_json(folder / "published.json", previous)


SOURCE_CHANGED = (
    "원문의 일부 페이지를 다시 읽어 내용이 바뀌었습니다 — 다시 번역하세요 "
    "(바뀌지 않은 문단은 저장된 번역을 그대로 씁니다)"
)


def withdraw_translations(root: Path) -> None:
    """The source text changed: no published translation is a translation of it any more.

    Every reader and export follows last_success, so clearing the pointer retires all of them
    at once. The unit cache stays: a new run sends only the changed paragraphs. Safe to repeat.
    """
    for path in sorted((root / "translations").glob("*/state.json")):
        lang = path.parent.name
        with commit_lock:
            state = state_for(root, lang)
            if not state.get("last_success"):
                continue
            # Open tabs may still load the page images of the retired run by its ID.
            remember_publication(root, lang, last_success(root, lang, state))
            atomic_json(path, {
                **state, "status": "error", "error": SOURCE_CHANGED, "last_success": None,
            })


class ResultReplacing(Exception):
    """The files of the result are still being replaced."""


class ResultSwitch:
    """Tells readers that the files of a finished result are being replaced.

    Pages that were read again change several files. A reader that opened some of them before
    the change and some after it would mix two results, so it starts again.
    """

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._replacing = False
        self._version = 0

    @contextlib.contextmanager
    def replacing(self) -> Iterator[None]:
        with self._changed:
            self._replacing = True
        try:
            yield
        finally:
            with self._changed:
                self._replacing = False
                self._version += 1
                self._changed.notify_all()

    @contextlib.contextmanager
    def steady(self) -> Iterator[None]:
        """No replacement starts inside this block. Only for a short write to the result."""
        with self._changed:
            self._changed.wait_for(lambda: not self._replacing)
            yield

    def read(self, load: Callable, timeout: float):
        """What load() returns when no replacement touched the files it read.

        ResultReplacing if a replacement goes on for longer than timeout seconds."""
        while True:
            with self._changed:
                if not self._changed.wait_for(lambda: not self._replacing, timeout):
                    raise ResultReplacing
                version = self._version
            try:
                value = load()
            except Exception:
                if self._is_at(version):
                    raise
            else:
                if self._is_at(version):
                    return value

    def _is_at(self, version: int) -> bool:
        with self._changed:
            return not self._replacing and self._version == version


class Served:
    """A job with a finished result, as the readers of that result see it.

    It stays finished while the job waits or runs again to read its failed pages."""

    status = "done"

    def __init__(self, job) -> None:
        self._job = job
        progress = job.progress  # read before retry: a new attempt saves it there, then clears it
        self.progress = (job.retry or {}).get("progress") or progress

    def __getattr__(self, key):
        return getattr(self._job, key)


def published_image_dir(root: Path, lang: str, run_id: str) -> Path:
    """A run directory, even one that passed validation, is not proof of publication."""
    folder = run_dir(root, lang, run_id)
    success = last_success(root, lang, state_for(root, lang))
    if not success or success.get("run_id") != run_id:
        success = json.loads((folder / "published.json").read_bytes())
    if (not isinstance(success, dict) or success.get("run_id") != run_id
            or not success.get("has_layout") or not _files_match(folder, lang, success)):
        raise ValueError("공개된 번역 이미지가 아닙니다")
    return folder


# eq=False: compared and hashed by identity, so each pinned use counts on its own.
@dataclass(frozen=True, eq=False)
class Snapshot:
    job: object
    lang: str
    published: Path
    run_id: str | None
    writers: object | None = None

    def __getattr__(self, key):
        # In particular, forward the live deletion flag to background writers.
        return getattr(self.job, key)


# Every live Snapshot is a reader of its directory. prune_exports decides and
# deletes under the same lock, so a request that pinned a run either finds its
# PDF for as long as it holds the Snapshot, or finds none and builds it again.
_readers: weakref.WeakSet[Snapshot] = weakref.WeakSet()
_readers_lock = threading.Lock()


def pin(job, lang: str | None, writers=None, *, state=None):
    if not lang or isinstance(job, Snapshot):
        return job
    if state is None:
        state = state_for(job.dir, lang)
    folder = published_dir(job.dir, lang, state)
    snapshot = Snapshot(job, lang, folder, folder.name if folder != job.dir else None, writers)
    with _readers_lock:
        _readers.add(snapshot)
    return snapshot


def prune_exports(root: Path, lang: str) -> None:
    """Delete the exported PDFs of superseded translations; they can be rebuilt.

    Everything else of an old run stays: its page images remain addressable by
    run ID (published_image_dir). A run that is still being read is left for the
    next call.
    """
    try:
        runs = artifacts.translate_dir(root, lang) / "runs"
        exports = {}
        for folder in [root, *(p for p in runs.iterdir() if _RUN_ID.fullmatch(p.name))]:
            files = [f for f in (artifacts.export_pdf(folder, lang), artifacts.export_dual_pdf(folder, lang))
                     if f.is_file()]
            if files:
                exports[folder] = files
        # Read the pointer after the listing: only published runs have exports,
        # so a listed run that is not current now has been superseded for good.
        success = last_success(root, lang, state_for(root, lang))
        if not success:
            return
        exports.pop(root if success.get("legacy") else run_dir(root, lang, success.get("run_id")), None)
        for folder, files in exports.items():
            with _readers_lock:
                if any(s.published == folder and s.lang == lang for s in _readers):
                    continue
                for file in files:
                    file.unlink(missing_ok=True)
    except FileNotFoundError:
        return  # The job was deleted, or it has no run directories yet.
    except (OSError, ValueError):
        logger.warning("지난 번역의 내보내기 PDF를 정리하지 못했습니다: %s", root.name, exc_info=True)


def output_dir(job, lang: str | None) -> Path:
    if isinstance(job, Snapshot) and lang == job.lang:
        return job.published
    return job.dir


def report_path(job, lang: str) -> Path:
    folder = output_dir(job, lang)
    if folder == job.dir:
        return artifacts.translate_report(job.dir, lang)
    return folder / "report.json"


def _digest(file: Path) -> str:
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _layout_digest(pages: list) -> str:
    # Font enrichment may change the same layout after publication. Bind the
    # immutable text and geometry while allowing newly measured font metadata.
    digest = hashlib.sha256()
    for page in pages:
        digest.update(json.dumps([
            page.get("page"), page.get("width"), page.get("height"),
            [[b.get(key) for key in ("type", "bbox", "content", "image", "preserved")]
             for b in page.get("blocks", [])],
        ], ensure_ascii=False, separators=(",", ":")).encode())
    return digest.hexdigest()


@functools.lru_cache(maxsize=256)
def _file_hash(file: Path, identity: tuple, layout: bool) -> str:
    # identity changes when a file is replaced or edited. Avoid reparsing a
    # long translated document on every page-image GET.
    if layout:
        return _layout_digest(json.loads(file.read_bytes()))
    return _digest(file)


def _files_match(folder: Path, lang: str, success: dict) -> bool:
    md = artifacts.markdown(folder, lang)
    layout = artifacts.layout(folder, lang)
    paths = [md, index_path(md), folder / "report.json"]
    if success.get("has_layout"):
        paths.append(layout)
    try:
        for file in paths:
            stat = file.stat()
            identity = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if _file_hash(file, identity, file == layout) != success["sha256"][file.name]:
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def _check_report(report: dict, total: int, run_id: str | None) -> None:
    # Reports predating run directories used state.total, without their own total.
    if not isinstance(report, dict) or report.get("run_id") != run_id:
        raise ValueError("번역 리포트의 실행 번호가 맞지 않습니다")
    kept = report.get("kept_original")
    if (not isinstance(kept, list) or not all(isinstance(uid, str) for uid in kept)
            or not all(type(n) is int and n >= 0 for n in (
                total, report.get("total", total), report.get("translated"), report.get("cached"),
            ))
            or report.get("total", total) != total
            or report["translated"] + report["cached"] + len(kept) != total):
        raise ValueError("번역 리포트의 집계가 맞지 않습니다")


def _checked_layout(root: Path, folder: Path, lang: str) -> list:
    layout = json.loads(artifacts.layout(folder, lang).read_bytes())
    source = json.loads(artifacts.layout(root).read_bytes())
    if not isinstance(layout, list) or not isinstance(source, list) or len(source) != len(layout):
        raise ValueError("번역 레이아웃의 페이지 수가 맞지 않습니다")
    for original, translated in zip(source, layout, strict=True):
        blocks = original.get("blocks", [])
        targets = translated.get("blocks", [])
        if (any(original.get(k) != translated.get(k) for k in ("page", "width", "height"))
                or not isinstance(targets, list) or len(blocks) != len(targets)):
            raise ValueError("번역 레이아웃의 페이지 또는 블록 대응이 맞지 않습니다")
        for a, b in zip(blocks, targets, strict=True):
            if any(a.get(k) != b.get(k) for k in ("type", "bbox", "image")):
                raise ValueError("번역 레이아웃의 블록 좌표가 맞지 않습니다")
            if (not a.get("image") and str(a.get("content") or "").strip()
                    and (not isinstance(b.get("content"), str) or not b["content"].strip())):
                raise ValueError("번역 레이아웃의 본문이 비어 있습니다")
    return layout


def validate_run(root: Path, lang: str, run_id: str, separator: str, *,
                 page_count: int, has_layout: bool) -> dict:
    folder = run_dir(root, lang, run_id)
    md = artifacts.markdown(folder, lang)
    text = read_markdown_text(md)
    pages = read_pages(md, text, separator, strict=True)
    if len(pages) != page_count:
        raise ValueError("번역본의 페이지 수가 맞지 않습니다")
    report = json.loads((folder / "report.json").read_bytes())
    _check_report(report, report["total"], run_id)
    hashes = {f.name: _digest(f) for f in (md, index_path(md), folder / "report.json")}
    if has_layout:
        layout = _checked_layout(root, folder, lang)
        hashes[artifacts.layout(folder, lang).name] = _layout_digest(layout)
    # A new job has a physical page index. Older standalone translations may
    # have Markdown only, without a source PDF or a local copy of every image.
    if index_path(artifacts.markdown(root)).is_file():
        images = artifacts.images_dir(root)
        members = [(md, "result.md")] + [
            (image, f"images/{image.name}") for image in images.glob("*") if image.is_file()
        ]
        artifacts.validate_archive(members, page_separator=separator)
    return {
        "run_id": run_id, "page_count": page_count, "has_layout": has_layout,
        "sha256": hashes, "no_target_reason": report.get("no_target_reason", ""),
        "total": report["total"], "no_targets": report["total"] == 0,
    }


def _legacy_reusable(root: Path, lang: str, success: dict, separator: str) -> bool:
    total = success.get("total")
    if type(success.get("current")) is not int or success["current"] != total:
        return False
    report = json.loads(artifacts.translate_report(root, lang).read_bytes())
    _check_report(report, total, None)
    source = artifacts.markdown(root)
    md = artifacts.markdown(root, lang)
    text = read_markdown_text(md)
    original = read_pages(source, read_markdown_text(source), separator, strict=index_path(source).is_file())
    pages = read_pages(md, text, separator, strict=index_path(md).is_file())
    if (not text.strip() or len(pages) != len(original)
            or any(src.strip() and not dst.strip() for src, dst in zip(original, pages, strict=True))):
        return False
    if artifacts.has_usable_layout(root) or artifacts.layout(root, lang).exists():
        _checked_layout(root, root, lang)
    return True


def reusable(root: Path, lang: str, state: dict, separator: str) -> bool:
    """A missing or damaged file triggers cache-backed reconstruction on POST."""
    success = last_success(root, lang, state)
    if not success:
        return False
    try:
        if success.get("legacy"):
            return _legacy_reusable(root, lang, success, separator)
        verified = validate_run(
            root, lang, success["run_id"], separator,
            page_count=success["page_count"], has_layout=success["has_layout"],
        )
        return verified["sha256"] == success["sha256"]
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
