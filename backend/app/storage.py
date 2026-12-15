"""Small, durable commit points for jobs and published artifacts."""

from __future__ import annotations

import json
import os
import threading
import uuid
import weakref
from pathlib import Path


class DirectorySyncError(OSError):
    """The new file is visible, but its directory entry may not be durable."""


def sync_directory(path: Path) -> None:
    if os.name != "posix":
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path: Path, value, *, durable: bool = True) -> None:
    """Replace a manifest only after flushing its complete contents."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=1)
            if durable:
                handle.flush()
                os.fsync(handle)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if durable:
        try:
            sync_directory(path.parent)
        except OSError as exc:
            raise DirectorySyncError(str(exc)) from exc


class BackgroundWriters:
    """Own the threads allowed to write into one app's jobs directory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._threads: weakref.WeakSet[threading.Thread] = weakref.WeakSet()
        self._closed = False

    def start(self, thread: threading.Thread) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("서버가 종료 중입니다")
            thread.start()
            self._threads.add(thread)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            active = list(self._threads)
        for thread in active:
            thread.join()
