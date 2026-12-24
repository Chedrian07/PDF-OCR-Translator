"""파생 산출물 보장(ensure) 계층.

라우트는 "이 잡·이 언어의 번역 PDF/대조 PDF/facsimile PNG가 최신 상태로 존재함"만
요구한다. 그 요구를 만족시키는 캐시 세대 판정·잠금·원자적 교체·정리는 전부 여기가
소유한다. HTTP를 모르며(HTTPException을 던지지 않는다) 실패는 파이프라인 예외
(PdfExportError) 또는 PdfExportBusyError로만 표현한다.

빌더(build_translated_pdf·build_dual_pdf·render_pdf_pages)는 호출 시 주입할 수 있다 —
기본값은 파이프라인 구현이고, 라우트 계층은 자기 모듈 전역을 넘겨 테스트가 그
지점을 교체할 수 있게 한다.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import typing
from pathlib import Path

from . import artifacts, pdf_worker, publication
from .publication import output_dir
from ..storage import atomic_json
from .pdf import render_pdf_pages
from .pdf_export import (
    PDF_EXPORT_FORMAT_VERSION,
    PdfExportError,
    build_dual_pdf,
    build_translated_pdf,
)

logger = logging.getLogger(__name__)

# facsimile 래스터는 잡 단위로 직렬화한다. 전역 락이면 200페이지 잡 하나의 첫
# 렌더가 **다른 잡의** /layout·/page까지 수 분간 막았다. 락 범위에는 export PDF
# 빌드도 포함해, 같은 잡의 동시 첫 진입이 같은 PDF를 두 번 만들지 않게 한다.
_FACSIMILE_LOCKS: dict[str, threading.RLock] = {}
_FACSIMILE_LOCKS_GUARD = threading.Lock()
# 사용 중인 락은 절대 버리지 않는다 — 쓰는 도중 항목이 사라지면 새 락이 생겨
# 상호배제가 깨진다(같은 PDF 중복 빌드). job_id → 현재 진입 수.
_JOB_LOCK_REFS: dict[str, int] = {}
_FACSIMILE_LOCKS_MAX = 512
# (job_id, lang) → 마지막으로 검증에 성공한 (signature, marker 지문, 검증 시각).
# 페이지 이미지 요청마다 전 페이지를 stat하지 않기 위한 프로세스 내 메모 — marker가
# 바뀌거나 사라지면 곧바로 전체 검증으로 되돌아간다(디스크가 진실의 원천).
# TTL을 두어 marker는 그대로인데 PNG만 사라진 경우(외부 정리·부분 유실)에도
# 프로세스 수명 내내 굳지 않고 스스로 재검증·재생성한다.
_FACSIMILE_VERIFIED: dict[tuple[str, str], tuple] = {}
_FACSIMILE_VERIFIED_GUARD = threading.Lock()
_FACSIMILE_VERIFIED_MAX = 512
_FACSIMILE_MEMO_TTL_S = 60.0
# 강제 종료로 남은 staging 임시 디렉터리를 다음 렌더 때 청소한다 — 어느 경로에서도
# 지워지지 않아 영구 잔존하던 것. 진행 중인 렌더와 겹치지 않게 충분히 오래된 것만.
_STAGING_STALE_S = 3600.0


# ── 내보내기 빌드 전역 동시성 상한 ────────────────────────────────────────
# 잡 단위 락은 **같은 잡**의 중복 빌드만 막는다. 서로 다른 잡 N개가 동시에 요청되면
# N개 빌드가 함께 돈다(실측 ~11s/17p — 폰트 서브셋·리댁션 청킹 전에는 같은 문서가
# ~43s였다). PDF_EXPORT_FORMAT_VERSION이 오르면 기존 배포의 전 캐시가 한꺼번에
# 무효화되므로 업그레이드 직후 이 폭주가 실제로 일어난다 — 전역 상한을 두고 대기가
# 길어지면 매달리는 대신 거절한다.
PDF_EXPORT_MAX_CONCURRENT_ENV = "PDF_EXPORT_MAX_CONCURRENT"
PDF_EXPORT_QUEUE_TIMEOUT_ENV = "PDF_EXPORT_QUEUE_TIMEOUT_S"
# 기본값 2. 빌드·facsimile 래스터는 export 풀의 **워커 프로세스**에서 돈다(pdf_worker —
# 풀 크기가 이 값이다). 예전에는 같은 프로세스의 스레드라 MuPDF가 GIL을 쥐어 N개 빌드가
# 코어 하나를 나눠 쓸 뿐이었고(2스레드 가속비 1.00 — 감사 concurrency-3·pdf-export-9),
# 같은 프로세스의 OCR 디코드까지 굶겼다. 이제 N은 실제로 병렬인 프로세스 수이고 서버
# 프로세스의 GIL과 무관하다 — 코어가 넉넉하면 올리고, OCR과 CPU를 나눠 쓰려면 내린다.
# 0 이하로 두면 슬롯 상한 비활성(예전 동작) — 그래도 동시 빌드는 export 풀 크기
# (min(8, CPU))를 넘지 않는다.
_PDF_EXPORT_MAX_CONCURRENT_DEFAULT = 2
# 한 건이 ~11s(17페이지 실측)이므로 30s면 앞선 두어 건은 기다려 주고, 그보다
# 길면 재시도가 낫다. 캐시 적중은 이제 락을 기다리지 않으므로(_ensure_translated_pdf)
# 이 예산에 걸리는 것은 진짜로 빌드를 기다리는 요청뿐이다.
_PDF_EXPORT_QUEUE_TIMEOUT_DEFAULT = 30.0
# 같은 (job, lang) 예열이 도는 동안 들어온 **사용자 클릭**의 대기 상한. 일반
# 대기열 상한(30s)과 분리한다: 예열은 사용자가 원하는 바로 그 PDF를 만드는
# 중이므로 기다림이 곧 진행이고, 끝나면 캐시 적중이다. 30s로 묶으면 46쪽
# 문서(실측 75s)에서 번역 직후 다운로드가 항상 503이 된다 — 실제로 그랬다.
PDF_EXPORT_WARM_WAIT_ENV = "PDF_EXPORT_WARM_WAIT_S"
_PDF_EXPORT_WARM_WAIT_DEFAULT = 180.0

_PDF_EXPORT_SLOTS: threading.BoundedSemaphore | None = None
_PDF_EXPORT_SLOTS_SIZE = 0
_PDF_EXPORT_SLOTS_GUARD = threading.Lock()
# 예열 전용 슬롯(전역 상한 N 중 N-1개) — _warm_build_slots 참조.
_WARM_SLOTS: threading.BoundedSemaphore | None = None
_WARM_SLOTS_SIZE = 0


class PdfExportBusyError(Exception):
    """내보내기 빌드 슬롯을 제한 시간 안에 얻지 못했다.

    PdfExportError(입력 누락·손상 = 잡 상태 문제)와 **구분되는** 일시적 과부하다.
    라우트는 이것을 503 + Retry-After로 옮긴다 — 재시도하면 성공할 수 있다.
    """

    def __init__(self, retry_after: int) -> None:
        super().__init__(
            "PDF 내보내기 대기열이 가득 찼습니다 — 잠시 후 다시 시도하세요"
        )
        self.retry_after = retry_after


def _env_int(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("%s 값이 정수가 아닙니다 (%r) — 기본값 %d 사용", name, raw, default)
        return default


def _env_float(name: str, default: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("%s 값이 숫자가 아닙니다 (%r) — 기본값 %s 사용", name, raw, default)
        return default


# ── 요청 단위 대기 예산 ───────────────────────────────────────────────────
# 전역 슬롯에만 타임아웃이 있고 **잡 락에는 없어서**, 같은 잡에 동시 K건이 들어오면
# 각 요청이 앞 요청의 타임아웃을 차례로 기다렸다(실측: 상한 0.5s에 6건 →
# 0.51/1.02/…/3.06s로 정확히 N배 누적, 전부 503). 그 동안 sync 라우트용 스레드풀
# 토큰을 물고 있어 다른 라우트까지 굶는다. 잡 락과 슬롯을 **하나의 예산**으로 묶어
# 총 대기가 요청당 상한을 넘지 않게 한다. 예산은 실제 '대기'에서만 깎이고 빌드·렌더
# 시간은 깎지 않는다 — 느린 빌드가 뒤따르는 획득을 굶기지 않게.
_EXPORT_WAIT = threading.local()


def _export_queue_timeout() -> float:
    return _env_float(PDF_EXPORT_QUEUE_TIMEOUT_ENV, _PDF_EXPORT_QUEUE_TIMEOUT_DEFAULT)


def _warm_wait_timeout() -> float:
    return _env_float(PDF_EXPORT_WARM_WAIT_ENV, _PDF_EXPORT_WARM_WAIT_DEFAULT)


def _warm_inflight(job_id: str, lang: str) -> bool:
    with _WARM_GUARD:
        return (job_id, lang) in _WARM_INFLIGHT


def _busy_error() -> PdfExportBusyError:
    return PdfExportBusyError(retry_after=max(1, int(_export_queue_timeout())))


# ── 내보내기를 기다리는 요청 수 ───────────────────────────────────────────
# 예산은 한 요청이 **얼마나** 기다리는지만 묶는다. 동기 라우트는 기다리는 동안 공용 스레드풀
# (기본 40)의 스레드를 쥐므로, 한 PDF를 기다리는 요청이 40건이면 첫 화면·/api/health·업로드까지
# 빌드가 끝날 때까지 멈췄다(클라이언트가 끊어도 스레드는 남는다). 빌드 중이거나 기다리는 요청의
# 수에도 상한을 두고, 넘치면 기다리지 않고 바로 PdfExportBusyError(503 + Retry-After)를 낸다.
_EXPORT_WAITING_MAX = 8
_EXPORT_REQUESTS = 0
_EXPORT_REQUESTS_GUARD = threading.Lock()


def _export_request_limit() -> int:
    """설정한 동시 빌드 수 + 대기 몫. 동시 빌드는 export 풀 크기(최대 8)를 넘지 않는다."""
    builds = _env_int(PDF_EXPORT_MAX_CONCURRENT_ENV, _PDF_EXPORT_MAX_CONCURRENT_DEFAULT)
    return _EXPORT_WAITING_MAX + (min(builds, 8) if builds > 0 else 8)


def hold_request_place() -> None:
    """이 요청의 자리를 잡는다 — `export_wait_budget` 안에서 부르고, 그 바깥 예산이 돌려준다.

    요청마다 한 자리다: 잡 락이 겹치거나(facsimile → 번역 PDF) 두 빌드를 잇는(view=dual) 요청도
    처음 한 번만 센다. 예열 스레드는 요청이 아니라 세지 않는다. 캐시 적중은 여기까지 오지 않는다.
    """
    global _EXPORT_REQUESTS
    if getattr(_EXPORT_WAIT, "warm", False) or getattr(_EXPORT_WAIT, "place", False):
        return
    limit = _export_request_limit()
    with _EXPORT_REQUESTS_GUARD:
        if _EXPORT_REQUESTS >= limit:
            raise _busy_error()
        _EXPORT_REQUESTS += 1
    _EXPORT_WAIT.place = True


def _release_request_place() -> None:
    global _EXPORT_REQUESTS
    if getattr(_EXPORT_WAIT, "place", False):
        _EXPORT_WAIT.place = False
        with _EXPORT_REQUESTS_GUARD:
            _EXPORT_REQUESTS -= 1


@contextlib.contextmanager
def export_wait_budget(seconds: float | None = None):
    """이 스레드의 대기 예산을 연다 — 이미 열려 있으면 그대로 공유한다(중첩 안전).

    라우트 하나가 여러 ensure를 연달아 호출할 때(예: /pdf?view=dual은 단일 PDF +
    대조 PDF) 바깥에서 한 번 열어 두면 그 요청 전체의 대기 상한이 하나로 묶인다.

    이미 열린 예산 안에서 **더 큰** 예산(예열 대기 상한)을 요청하면 남은 예산을
    늘린다 — 줄이지는 않는다. 예전에는 중첩이면 인자를 버려서, /pdf가 먼저 연
    30s 예산 때문에 예열 대기 상한(180s)이 실제 라우트에서 한 번도 적용되지 않았다
    (번역 직후 다운로드가 30.1s 뒤 503, 실경로 2회 재현). 연장 폭은 이 요청이 이미
    기다린 시간을 빼서 잡으므로 요청 전체의 대기 합은 큰 쪽 상한을 넘지 않는다.
    예열 스레드의 예산 0은 고정(pinned)이라 연장되지 않는다(_warm_budget).
    """
    owner = getattr(_EXPORT_WAIT, "remaining", None) is None
    if owner:
        _EXPORT_WAIT.remaining = max(
            0.0, _export_queue_timeout() if seconds is None else seconds,
        )
        _EXPORT_WAIT.waited = 0.0
    elif seconds is not None and not getattr(_EXPORT_WAIT, "pinned", False):
        _EXPORT_WAIT.remaining = max(
            _EXPORT_WAIT.remaining, seconds - getattr(_EXPORT_WAIT, "waited", 0.0),
        )
    try:
        yield
    finally:
        if owner:
            _EXPORT_WAIT.remaining = None
            _EXPORT_WAIT.waited = 0.0
            _release_request_place()
            _start_queued_warm()


@contextlib.contextmanager
def _warm_budget():
    """예열 스레드 전용 예산 — 대기 0, 연장 불가(pinned), 예열 표식(warm).

    예열은 사용자 요청을 밀어내면 안 되므로 어떤 락·슬롯도 기다리지 않는다.
    예열 스레드 자신도 `_warm_inflight`가 참이라 그대로 두면 `_ensure_translated_pdf`
    의 예열 대기 연장이 자기 예산을 0 → 180s로 늘려 버린다 — pinned가 그것을 막는다.
    """
    saved = (
        getattr(_EXPORT_WAIT, "remaining", None),
        getattr(_EXPORT_WAIT, "waited", 0.0),
        getattr(_EXPORT_WAIT, "pinned", False),
        getattr(_EXPORT_WAIT, "warm", False),
    )
    _EXPORT_WAIT.remaining = 0.0
    _EXPORT_WAIT.waited = 0.0
    _EXPORT_WAIT.pinned = True
    _EXPORT_WAIT.warm = True
    try:
        yield
    finally:
        (
            _EXPORT_WAIT.remaining,
            _EXPORT_WAIT.waited,
            _EXPORT_WAIT.pinned,
            _EXPORT_WAIT.warm,
        ) = saved


def _acquire_within_budget(acquire) -> bool:
    """남은 예산만큼만 기다리고, 실제로 기다린 시간을 예산에서 뺀다.

    예산 밖에서 호출되면(다른 모듈이 직접 쓰는 경우) 예전처럼 무한 대기한다.
    """
    remaining = getattr(_EXPORT_WAIT, "remaining", None)
    if remaining is None:
        return bool(acquire())
    started = time.monotonic()
    try:
        return bool(acquire(timeout=remaining))
    finally:
        elapsed = time.monotonic() - started
        _EXPORT_WAIT.remaining = max(0.0, remaining - elapsed)
        _EXPORT_WAIT.waited = getattr(_EXPORT_WAIT, "waited", 0.0) + elapsed


def _pdf_export_slots() -> threading.BoundedSemaphore | None:
    """전역 빌드 슬롯. 상한 설정이 바뀌면 새 세마포어로 갈아끼운다(운영 중 조정·테스트).

    상한이 0 이하면 None — 상한 없이 예전처럼 동작한다.
    """
    global _PDF_EXPORT_SLOTS, _PDF_EXPORT_SLOTS_SIZE
    size = _env_int(PDF_EXPORT_MAX_CONCURRENT_ENV, _PDF_EXPORT_MAX_CONCURRENT_DEFAULT)
    with _PDF_EXPORT_SLOTS_GUARD:
        if size <= 0:
            _PDF_EXPORT_SLOTS = None
            _PDF_EXPORT_SLOTS_SIZE = 0
            return None
        if _PDF_EXPORT_SLOTS is None or _PDF_EXPORT_SLOTS_SIZE != size:
            _PDF_EXPORT_SLOTS = threading.BoundedSemaphore(size)
            _PDF_EXPORT_SLOTS_SIZE = size
        return _PDF_EXPORT_SLOTS


def _warm_build_slots() -> threading.BoundedSemaphore | None:
    """예열 전용 슬롯 — 전역 상한 N 중 N-1개까지만. None이면 예열이 빌드할 여유가 없다.

    전역 상한이 0 이하(비활성)일 때는 불리지 않는다(export_build_slot이 먼저 빠진다).
    """
    global _WARM_SLOTS, _WARM_SLOTS_SIZE
    size = _env_int(PDF_EXPORT_MAX_CONCURRENT_ENV, _PDF_EXPORT_MAX_CONCURRENT_DEFAULT) - 1
    with _PDF_EXPORT_SLOTS_GUARD:
        if size <= 0:
            _WARM_SLOTS = None
            _WARM_SLOTS_SIZE = 0
            return None
        if _WARM_SLOTS is None or _WARM_SLOTS_SIZE != size:
            _WARM_SLOTS = threading.BoundedSemaphore(size)
            _WARM_SLOTS_SIZE = size
        return _WARM_SLOTS


@contextlib.contextmanager
def _warm_slot_reservation():
    """예열 스레드면 예열 전용 슬롯을 먼저(대기 없이) 잡는다 — 사용자 요청 몫 예약.

    예열의 예산 0은 슬롯 **획득**에만 적용되고, 한 번 잡은 슬롯은 빌드가 끝날 때까지
    쥔다. 그래서 예열 둘이 상한(기본 2)을 다 채우면 아무도 누르지 않은 백그라운드
    작업 때문에 다른 잡의 진짜 클릭이 30s 뒤 503을 받았다(재현). 예열은 N-1개까지만
    쓰게 해 최소 1개는 항상 클릭 몫으로 남긴다. N=1이면 남길 여유가 없으므로 예열은
    빌드하지 않는다 — 첫 클릭이 직접 만든다.
    """
    if not getattr(_EXPORT_WAIT, "warm", False):
        yield
        return
    warm_slots = _warm_build_slots()
    if warm_slots is None or not warm_slots.acquire(blocking=False):
        raise _busy_error()
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            warm_slots.release()


@contextlib.contextmanager
def export_build_slot():
    """빌드 한 건 분량의 전역 슬롯을 잡는다 (캐시 적중 경로에서는 잡지 않는다).

    잡 단위 락을 **쥔 채로만** 슬롯을 기다린다. 슬롯 보유자는 자기 잡 락만 쥐고
    있고 다른 잡 락을 기다리지 않으므로 순환 대기가 생기지 않는다. 예열 스레드는
    그 전에 예열 전용 슬롯부터 잡는다(_warm_slot_reservation — 예열끼리만 경합).
    """
    slots = _pdf_export_slots()
    if slots is None:
        yield
        return
    # 예산을 body 전체에 걸쳐 열어 둔다 — 중첩된 획득(래스터 슬롯 등)이 같은 상한을 쓴다.
    with export_wait_budget(), _warm_slot_reservation():
        if not _acquire_within_budget(slots.acquire):
            raise _busy_error()
        try:
            yield
        finally:
            with contextlib.suppress(ValueError):
                # 상한 설정이 도중에 바뀌어 세마포어가 교체되면 release가 초과일 수 있다.
                slots.release()


# ── 잡 단위 렌더 락 ───────────────────────────────────────────────────────
def _job_render_lock(job_id: str) -> threading.RLock:
    """잡 단위 렌더 락 — 다른 잡의 레이아웃/페이지 요청을 막지 않는다."""
    with _FACSIMILE_LOCKS_GUARD:
        return _FACSIMILE_LOCKS.setdefault(job_id, threading.RLock())


# 이 스레드가 쥔 잡 락의 중첩 깊이와, 가장 바깥 락을 놓은 뒤에 할 일(재예열).
# facsimile 경로는 잡 락을 쥔 채 `_ensure_translated_pdf`를 부른다(RLock 중첩) — 그 안에서
# 시작한 예열은 대기 0이라 아직 쥐고 있는 바깥 락을 얻지 못하고 즉시 포기했다(감사 pdf-7).
_HELD_JOB_LOCKS = threading.local()


def _held_job_locks() -> dict[str, int]:
    held = getattr(_HELD_JOB_LOCKS, "depth", None)
    if held is None:
        held = _HELD_JOB_LOCKS.depth = {}
    return held


def _after_job_lock(job_id: str, callback) -> None:
    """이 스레드가 그 잡 락을 쥐고 있으면 가장 바깥 락을 놓은 뒤에, 아니면 바로 `callback`."""
    if _held_job_locks().get(job_id):
        pending = getattr(_HELD_JOB_LOCKS, "after", None)
        if pending is None:
            pending = _HELD_JOB_LOCKS.after = {}
        pending.setdefault(job_id, []).append(callback)
        return
    callback()


@contextlib.contextmanager
def _job_render_guard(job_id: str, *, request: bool = True):
    """잡 단위 렌더 락 진입 + 사용 수 추적.

    락 dict은 잡이 늘어날수록 무한히 커진다(TTL GC로 사라진 잡은 DELETE 훅도
    타지 않는다). 상한을 넘으면 **아무도 쓰고 있지 않은** 항목만 버린다 —
    사용 중 항목을 버리면 같은 잡에 락이 둘 생겨 중복 빌드가 되살아난다.

    획득 순서는 잡 락 → 전역 슬롯을 유지하고(순환 대기 없음), 잡 락 대기도 슬롯과
    같은 예산 아래 둔다 — 예전에는 무한 대기라 동시 K건의 대기가 K배로 누적됐다.

    request=False는 서버 자신의 백그라운드 작업이다 — 요청 자리(hold_request_place)를 쓰지 않는다.

    가장 바깥 락을 놓은 뒤에는 그 안에서 미뤄 둔 일(`_after_job_lock` — 재예열)을 한다."""
    with _FACSIMILE_LOCKS_GUARD:
        lock = _FACSIMILE_LOCKS.setdefault(job_id, threading.RLock())
        _JOB_LOCK_REFS[job_id] = _JOB_LOCK_REFS.get(job_id, 0) + 1
    deferred: list = []
    try:
        with export_wait_budget():
            if request:
                hold_request_place()
            if not _acquire_within_budget(lock.acquire):
                raise _busy_error()
            held = _held_job_locks()
            held[job_id] = held.get(job_id, 0) + 1
            try:
                yield
            finally:
                lock.release()
                held[job_id] -= 1
                if not held[job_id]:
                    del held[job_id]
                    deferred = getattr(_HELD_JOB_LOCKS, "after", {}).pop(job_id, [])
    finally:
        try:
            # 본문이 실패해도(래스터 오류 등) 입력이 바뀐 캐시의 재예열은 한다 — 락은 이미 놓았다.
            for callback in deferred:
                callback()
        finally:
            with _FACSIMILE_LOCKS_GUARD:
                remaining = _JOB_LOCK_REFS.get(job_id, 1) - 1
                if remaining > 0:
                    _JOB_LOCK_REFS[job_id] = remaining
                else:
                    _JOB_LOCK_REFS.pop(job_id, None)
                _evict_idle_job_locks()
            _start_queued_warm()


def _evict_idle_job_locks() -> None:
    """_FACSIMILE_LOCKS_GUARD를 쥔 채로만 호출한다."""
    if len(_FACSIMILE_LOCKS) <= _FACSIMILE_LOCKS_MAX:
        return
    for old in list(_FACSIMILE_LOCKS):
        if len(_FACSIMILE_LOCKS) <= _FACSIMILE_LOCKS_MAX:
            return
        if not _JOB_LOCK_REFS.get(old):
            _FACSIMILE_LOCKS.pop(old, None)


# ── facsimile 검증 메모 ───────────────────────────────────────────────────
def _forget_job_caches(job_id: str) -> None:
    """잡 삭제 시 프로세스 내 파생 캐시(락·검증 메모)와 줄 선 예열을 함께 버린다."""
    with _WARM_GUARD:
        for key in [k for k in _WARM_QUEUE if k[0] == job_id]:
            del _WARM_QUEUE[key]
    with _FACSIMILE_LOCKS_GUARD:
        if not _JOB_LOCK_REFS.get(job_id):
            _FACSIMILE_LOCKS.pop(job_id, None)
    # 락 없이 순회하면 다른 잡의 facsimile 준비가 같은 dict에 키를 넣는 순간
    # "dictionary changed size during iteration"으로 DELETE가 500이 된다.
    with _FACSIMILE_VERIFIED_GUARD:
        for key in [k for k in _FACSIMILE_VERIFIED if k[0] == job_id]:
            _FACSIMILE_VERIFIED.pop(key, None)


def _forget_facsimile_memo(job_id: str, lang: str | None) -> None:
    """한 (잡, 언어)의 검증 메모만 버린다 — 디스크가 메모와 어긋난 것을 확인했을 때."""
    if lang is None:
        return
    with _FACSIMILE_VERIFIED_GUARD:
        _FACSIMILE_VERIFIED.pop((job_id, lang), None)


def _facsimile_memo_get(key: tuple[str, str]) -> tuple | None:
    """TTL 안의 메모만 돌려준다(만료면 None → 전체 재검증)."""
    with _FACSIMILE_VERIFIED_GUARD:
        entry = _FACSIMILE_VERIFIED.get(key)
    if entry is None or len(entry) != 3:
        return None
    signature, marker_id, verified_at = entry
    if time.monotonic() - verified_at >= _FACSIMILE_MEMO_TTL_S:
        return None
    return signature, marker_id


def _facsimile_memo_set(key: tuple[str, str], signature: dict, marker_id: tuple) -> None:
    """메모 갱신 + 상한 유지 — 잡 삭제 훅만으로는 GC로 사라진 잡의 항목이 남는다."""
    with _FACSIMILE_VERIFIED_GUARD:
        if key not in _FACSIMILE_VERIFIED and len(_FACSIMILE_VERIFIED) >= _FACSIMILE_VERIFIED_MAX:
            # 삽입 순서 = dict 순서 — 가장 오래된 항목부터 버린다.
            for old in list(_FACSIMILE_VERIFIED)[
                : len(_FACSIMILE_VERIFIED) - _FACSIMILE_VERIFIED_MAX + 1
            ]:
                _FACSIMILE_VERIFIED.pop(old, None)
        _FACSIMILE_VERIFIED[key] = (signature, marker_id, time.monotonic())


# ── 폰트 설정 정체성 ──────────────────────────────────────────────────────
def _read_text_or_none(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None


def _load_pdf_export_report(job, lang: str) -> dict:
    try:
        loaded = json.loads(
            artifacts.export_report(output_dir(job, lang), lang).read_text(encoding="utf-8")
        )
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError):
        return {}


def _font_file_identity(path: str) -> str:
    """폰트 파일의 정체성 — 경로뿐 아니라 크기·mtime까지 넣어, 같은 경로에 다른
    폰트를 덮어써도 바뀐다."""
    try:
        stat = Path(path).stat()
    except OSError:
        return f"{path}:missing"
    return f"{path}:{stat.st_size}:{stat.st_mtime_ns}"


def _fonttools_available() -> bool:
    try:
        return importlib.util.find_spec("fontTools") is not None
    except (ImportError, ValueError):
        return False


def _system_font_digest() -> str:
    """자동 폰트 해석(PDF_EXPORT_FONT 미지정·무효)이 고를 수 있는 시스템 한글 폰트의 지문.

    빌더(pdf_export.fonts._resolve_font)와 같은 순서로 본다: 정적 후보가 하나라도
    있으면 그것들, 전멸이면 fc-list 탐색 결과. 폰트를 열어 검증하지는 않는다(빌드당
    몇 번이면 되는 그 비용을 요청마다 낼 수 없다) — 설치·삭제·교체만 잡으면 된다.
    """
    from .pdf_export.fonts import (
        _SYSTEM_FONT_CANDIDATES,
        _SYSTEM_SANS_FONT_CANDIDATES,
        _fontconfig_candidates,
    )

    static = dict.fromkeys(_SYSTEM_FONT_CANDIDATES + _SYSTEM_SANS_FONT_CANDIDATES)
    present = [path for path in static if Path(path).is_file()]
    candidates = present or list(_fontconfig_candidates())
    joined = "|".join(_font_file_identity(path) for path in candidates)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


# 폰트 환경(시스템 폰트 지문·fontTools 가용) 메모. 캐시 판정은 /page?lang 요청마다
# 돌므로 매번 후보 전부를 stat(경우에 따라 fc-list 실행)할 수 없다. 짧은 TTL이라
# 프로세스를 재시작하지 않아도 폰트·fontTools 설치가 곧 반영된다.
_FONT_ENV_TTL_S = 30.0
_FONT_ENV: tuple[float, str, bool] | None = None
_FONT_ENV_GUARD = threading.Lock()


def _font_environment() -> tuple[str, bool]:
    global _FONT_ENV
    now = time.monotonic()
    with _FONT_ENV_GUARD:
        cached = _FONT_ENV
    if cached is not None and now - cached[0] < _FONT_ENV_TTL_S:
        return cached[1], cached[2]
    digest, fonttools = _system_font_digest(), _fonttools_available()
    with _FONT_ENV_GUARD:
        _FONT_ENV = (now, digest, fonttools)
    return digest, fonttools


def _pdf_export_font_id(settings) -> str:
    """내보내기 폰트 구성의 정체성 — 빌드 표식에 들어가 캐시 판정에 쓰인다.

    예전에는 PDF_EXPORT_FONT가 비면 'auto' 고정이라, 폰트 없는 환경에서 내장 CJK
    (1em 전각 자간)로 만든 PDF가 경고 안내대로 fonts-noto-cjk를 설치한 뒤에도,
    fontTools를 설치해 서브셋이 가능해진 뒤에도 캐시로 계속 나갔다. 그래서 자동
    해석이 볼 시스템 폰트 지문과 서브셋 가능 여부를 함께 넣는다. 명시 폰트가 없거나
    깨졌으면 빌더가 시스템 폰트로 폴백하므로 지문은 두 경우 모두에 넣는다.
    """
    raw = (settings.pdf_export_font or "").strip()
    system, fonttools = _font_environment()
    explicit = _font_file_identity(raw) if raw else "auto"
    return f"{explicit}|system:{system}|{'subset' if fonttools else 'full'}"


def _font_marker_path(job, lang: str) -> Path:
    return artifacts.export_font_marker(output_dir(job, lang), lang)


# ── 빌드 표식(build stamp): 이 PDF를 무엇으로 만들었는가 ─────────────────────
# 예전 캐시 판정은 '출력 mtime ≥ 입력 mtime'이었다. 빌더는 입력을 먼저 읽고 출력을
# 마지막에 쓰므로, 빌드 **도중** 바뀐 번역(재번역·ENRICH 백필)은 출력보다 오래된
# mtime을 갖게 되고 옛 번역으로 만든 PDF가 '최신'으로 영구히 굳었다(결정적 재현).
# 그래서 빌드 직전에 입력 지문(inode·크기·mtime_ns)을 떠 두고, 그 지문과 폰트
# 정체성을 표식으로 남긴 뒤 **현재 지문과의 일치**로만 최신을 판정한다. 표식에는
# 빌드 전 지문을 적으므로, 빌드 중 입력이 바뀌었으면 표식이 현재와 어긋나 그 결과는
# 캐시로 확정되지 않는다(다음 요청·재예열이 다시 만든다).
# 번역 진행 상태(state.json)는 넣지 않는다 — 빌드 입력이 아니고 진행 중 매 틱
# 바뀌어, 재번역이 도는 내내 멀쩡한 이전 PDF 캐시를 무효로 만든다. 완료된 번역은
# layout.{lang}.json 교체(새 inode)로 지문에 그대로 드러난다.
# 표식 파일은 예전 폰트 표식(export.{lang}.font.txt — derived 소유)을 그대로 쓴다.
# 리포트(export.{lang}.report.json)는 파이프라인이 쓰는 파일이라 건드리지 않는다.
_BUILD_STAMP_VERSION = 2


def _file_signature(path: Path) -> list[int]:
    """원자적 교체(os.replace)마다 바뀌는 지문 — 새 inode라 mtime 해상도가 거칠어도
    (같은 틱 안의 교체) 놓치지 않는다."""
    stat = path.stat()
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns]


def _translated_pdf_inputs(job, lang: str) -> dict | None:
    """번역 PDF 빌드 입력의 지문. 하나라도 없으면 None(빌더가 사용자용 오류로 바꾼다)."""
    inputs: dict[str, list[int]] = {}
    for path in (
        artifacts.source_pdf(job.dir),
        artifacts.layout(job.dir),
        artifacts.layout(output_dir(job, lang), lang),
    ):
        try:
            inputs[path.name] = _file_signature(path)
        except OSError:
            return None
    return inputs


def _build_stamp(font_id: str, inputs: dict) -> dict:
    return {"v": _BUILD_STAMP_VERSION, "font": font_id, "inputs": inputs}


def _read_build_stamp(job, lang: str) -> dict | None:
    raw = _read_text_or_none(_font_marker_path(job, lang))
    if raw is None:
        return None
    try:
        stamp = json.loads(raw)
    except ValueError:
        return None  # 예전 형식(폰트 정체성 문자열) — 한 번 재빌드로 새 형식이 된다
    return stamp if isinstance(stamp, dict) else None


def _write_build_stamp(job, lang: str, font_id: str, inputs: dict) -> None:
    """빌드 표식을 원자적으로 남긴다. 기록 실패는 다음 요청의 재빌드로만 이어진다."""
    marker = _font_marker_path(job, lang)
    tmp = artifacts.export_font_marker_tmp(output_dir(job, lang), lang)
    try:
        tmp.write_text(
            json.dumps(_build_stamp(font_id, inputs), sort_keys=True), encoding="utf-8",
        )
        os.replace(tmp, marker)
    except OSError:
        logger.warning("PDF 빌드 표식 저장 실패: %s", marker.name)
    finally:
        tmp.unlink(missing_ok=True)


# ── 빌더 호출 경계: 예외 정규화 · 삭제된 잡 보호 ─────────────────────────────
@functools.lru_cache(maxsize=1)
def _mupdf_error_types(fitz) -> tuple[type[BaseException], ...]:
    try:
        return (fitz.mupdf.FzErrorBase, fitz.FileDataError)
    except AttributeError:  # pragma: no cover — PyMuPDF API 변화
        return ()


def _mupdf_errors() -> tuple[type[BaseException], ...]:
    """MuPDF가 던지는 예외 타입 — 이 프로세스가 PyMuPDF를 이미 실었을 때만.

    pymupdf.mupdf.FzErrorBase(디스크 만원·사라진 디렉터리에 저장·리댁션 실패 등)는
    Exception의 직계라 OSError·ValueError·RuntimeError 어디에도 걸리지 않는다. 빌드·
    렌더가 PDF 워커에서 도는 동안 서버 프로세스는 PyMuPDF를 싣지 않는다 — 실리지 않았으면
    여기서 MuPDF 예외가 날 수도 없으므로 정규화 대상을 비우고 임포트하지 않는다.
    """
    fitz = sys.modules.get("pymupdf")
    return () if fitz is None else _mupdf_error_types(fitz)


def _call_builder(builder, *args, message: str, **kwargs):
    """빌더 호출 — MuPDF 예외·PDF 워커 실패를 사용자용 PdfExportError로 정규화한다.

    지금은 두 빌더(build_translated_pdf·build_dual_pdf)가 스스로 모든 예외를
    PdfExportError로 정규화한다(워커 상한 초과·비정상 종료 포함). 예전 build_translated_pdf는
    fitz.open만 감싸 MuPDF 예외가 그대로 새어 /pdf·/page가 메시지 없는 500을, /layout이
    문서화된 '좌표 텍스트 폴백' 대신 500을 내고 예열 스레드가 traceback을 남기고 죽었다.
    이 경계는 빌더를 바꿔 끼우는 이음매(테스트·api의 build= 인자)와 facsimile 렌더러(워커
    상한 초과·비정상 종료)에도 같은 계약을 지키는 마지막 방어선이다.
    """
    try:
        return builder(*args, **kwargs)
    except (PdfExportError, PdfExportBusyError):
        raise
    except pdf_worker.PdfWorkerError as error:
        raise PdfExportError(f"{message} ({error})") from error
    except _mupdf_errors() as error:
        raise PdfExportError(message) from error


def _require_job_dir(job) -> None:
    """잡 디렉터리가 사라졌으면(DELETE·TTL GC) 빌드·렌더를 시작하지 않는다."""
    if not Path(job.dir).is_dir():
        raise PdfExportError("삭제된 작업입니다")


def _discard_if_deleted(job) -> None:
    """빌드·렌더 **도중** 잡이 삭제됐으면 빌더가 되살린 디렉터리를 치운다.

    예전 빌더·렌더러는 출력 디렉터리를 parents=True로 만들었다 — 삭제 직후 끝난 대조
    PDF 빌드가 meta.json 없는 잡 디렉터리를 되살려(export.ko.dual.pdf만 든 채) 목록·GC·
    재시작 정리 어디에도 걸리지 않는 영구 고아가 됐다. 대조 PDF 빌더는 이제 잡
    디렉터리를 만들지 않지만, 렌더러(render_pdf_pages)와 바꿔 끼운 빌더에 대한 방어로
    남긴다. 삭제 경로(DELETE·GC 모두 JobStore.delete_dir)가 세우는 delete_requested로
    판정한다.
    """
    if getattr(job, "delete_requested", False):
        if not getattr(job, "delete_uncertain", False):
            shutil.rmtree(job.dir, ignore_errors=True)
        raise PdfExportError("삭제된 작업입니다")


# ── 파생 산출물 보장 ──────────────────────────────────────────────────────
def _translated_pdf_cache(job, lang: str, font_id: str) -> tuple[bool, Path, dict]:
    """(캐시가 최신인가, 산출물 경로, 리포트).

    최신 = 산출물이 있고, 리포트 포맷이 현행이며, 빌드 표식의 입력 지문·폰트
    정체성이 **지금**의 값과 같다. 모든 입력은 원자적 교체(os.replace)로만 갱신되므로
    락 없이 읽어도 반쪽짜리 파일을 보지 않는다. 최악의 경우 빌드 직후 리포트·표식이
    아직 안 써진 찰나를 봐서 '낡음'으로 판정하는데, 그러면 락을 잡고 다시 확인하게
    되므로 안전한 방향의 오판이다.
    """
    out = artifacts.export_pdf(output_dir(job, lang), lang)
    report = _load_pdf_export_report(job, lang)
    inputs = _translated_pdf_inputs(job, lang)
    current = (
        inputs is not None
        and out.is_file()
        and report.get("format_version") == PDF_EXPORT_FORMAT_VERSION
        # 폰트는 입력 파일이 아니라 설정이다 — 정체성을 표식에 함께 넣어
        # PDF_EXPORT_FONT를 바꾸면 예전 폰트로 조판된 캐시가 나가지 않게 한다.
        and _read_build_stamp(job, lang) == _build_stamp(font_id, inputs)
    )
    return current, out, report


def _ensure_translated_pdf(job, lang: str, settings, *, build=build_translated_pdf):
    """번역 레이아웃과 같은 세대의 PDF를 만들거나 캐시에서 돌려준다.

    빌드는 잡 단위 락 안에서 한다 — /pdf·/layout·/page가 동시에 첫 진입하면 같은
    export.{lang}.pdf를 여러 번 만들게 된다(수십 초짜리 작업).

    **캐시 적중 판정은 락 밖에서 먼저** 한다. 예전에는 락을 잡은 뒤에 판정해서,
    이미 만들어져 있는 PDF를 받으러 온 요청이 진행 중인 빌드 뒤에 줄을 섰다 —
    대기 예산(기본 30s)을 다 쓰면 **웜 캐시인데도 503**이 나갔다(재현: 리더가
    연 빌드가 락을 40초 쥔 사이 들어온 다운로드 클릭이 30.1초 뒤 503). 락을
    잡은 뒤 한 번 더 확인해 중복 빌드는 그대로 막는다(double-checked).
    """
    font_id = _pdf_export_font_id(settings)
    current, out, report = _translated_pdf_cache(job, lang, font_id)
    if current:
        return out, report
    # 캐시가 없고 같은 잡의 예열이 돌고 있으면, 그 예열이 곧 이 요청의 답이다.
    # 일반 대기열 상한 대신 예열 대기 상한을 연다 — 라우트가 이미 연 예산 안이면
    # 그 예산을 늘린다(export_wait_budget). 예열 스레드 자신은 예산이 0으로 고정돼
    # 있어(_warm_budget) 늘어나지 않는다.
    budget = _warm_wait_timeout() if _warm_inflight(job.id, lang) else None
    with export_wait_budget(budget), _job_render_guard(job.id):
        # 락을 기다리는 사이 다른 스레드가 같은 PDF를 완성했을 수 있다.
        current, out, report = _translated_pdf_cache(job, lang, font_id)
        if current:
            return out, report
        _require_job_dir(job)
        # 빌더가 입력을 읽기 **전에** 지문을 뜬다 — 이후의 변경은 전부 표식과
        # 어긋나 이 빌드를 캐시로 확정하지 못하게 만든다(안전한 방향).
        before = _translated_pdf_inputs(job, lang)
        with export_build_slot():
            built = _call_builder(
                build, job.dir, lang, fontfile=settings.pdf_export_font,
                **({"output_dir": out.parent} if out.parent != job.dir else {}),
                message="번역 PDF를 만들 수 없습니다 — PDF 처리 중 오류가 났습니다",
            )
        _discard_if_deleted(job)
        if before is not None:
            _write_build_stamp(job, lang, font_id, before)
        changed = _translated_pdf_inputs(job, lang) != before
        result = (built.path, built.report())
    if changed:
        # 빌드 도중 번역·레이아웃이 바뀌었다 — 이 요청에는 방금 만든(요청 시점
        # 입력의) PDF를 주되, 캐시는 '낡음'으로 남기고 새 입력으로 다시 예열한다.
        # 잡 락을 놓은 뒤에 부른다: 예열은 대기 0이라 락을 쥔 채 부르면 즉시 포기한다.
        # 바깥에서 같은 잡 락을 아직 쥐고 있으면(facsimile 경로) 그 락을 놓을 때까지 미룬다.
        logger.info("PDF 빌드 도중 입력이 바뀌어 캐시로 확정하지 않음 — 재예열: %s/%s",
                    job.id, lang)

        def _rewarm() -> None:
            try:
                warm_translated_pdf_async(
                    job, lang, settings, build=build, writers=getattr(job, "writers", None),
                )
            except Exception:  # noqa: BLE001 — 재예열 실패가 이미 만든 결과를 깨지 않는다
                logger.warning("PDF 재예열 시작 실패: %s/%s", job.id, lang, exc_info=True)

        _after_job_lock(job.id, _rewarm)
    return result


def _dual_pdf_cache_current(source_pdf: Path, translated_pdf: Path, out: Path) -> bool:
    """대조 PDF가 두 입력보다 새것인가. 판정 불가(입력 누락)면 '낡음'."""
    try:
        latest_input = max(
            source_pdf.stat().st_mtime_ns,
            translated_pdf.stat().st_mtime_ns,
        )
    except OSError:
        # build_dual_pdf가 누락 파일을 사용자에게 읽을 수 있는 PdfExportError로 바꾼다.
        return False
    return out.is_file() and out.stat().st_mtime_ns >= latest_input


def _ensure_dual_pdf(job, lang: str, translated_pdf: Path, *, build=build_dual_pdf) -> Path:
    """원본·번역 대조 PDF 캐시를 번역 단일 PDF와 같은 세대로 유지한다.

    빌드는 단일 PDF와 같은 잡 단위 락 안에서 한다 — 락 밖이면 프런트 기본
    다운로드 경로(view=dual)의 동시 첫 요청이 같은 대조 PDF를 중복으로 만든다.
    캐시 적중 판정은 `_ensure_translated_pdf`와 같은 이유로 락 밖에서 먼저 한다.
    """
    source_pdf = artifacts.source_pdf(job.dir)
    out = artifacts.export_dual_pdf(output_dir(job, lang), lang)
    if _dual_pdf_cache_current(source_pdf, translated_pdf, out):
        return out
    with _job_render_guard(job.id):
        if _dual_pdf_cache_current(source_pdf, translated_pdf, out):
            return out
        _require_job_dir(job)
        with export_build_slot():
            built = _call_builder(
                build, source_pdf, translated_pdf, out,
                message="원문·번역 대조 PDF를 만들 수 없습니다",
            )
        _discard_if_deleted(job)
        return built


def _page_numbers(pages: list) -> list[int]:
    """layout 페이지 목록 → 렌더 파일명에 쓰는 페이지 번호(누락 시 순서 폴백)."""
    return [
        int(page.get("page", index)) if isinstance(page, dict) else index
        for index, page in enumerate(pages, start=1)
    ]


def _sweep_stale_staging(rendered_dir: Path, lang: str) -> int:
    """강제 종료(SIGKILL·정전)로 남은 staging 임시 디렉터리를 청소한다.

    정상 경로는 finally에서 지우므로 여기 걸리는 것은 프로세스가 죽어 주인이 없는
    잔해뿐이다. 잡 단위 락 안에서 호출하지만, 데이터 디렉터리를 공유하는 다른
    프로세스가 렌더 중일 가능성까지 감안해 충분히 오래된 것만 지운다. 삭제 수 반환."""
    now = time.time()
    removed = 0
    try:
        entries = list(rendered_dir.glob(artifacts.facsimile_staging_glob(lang)))
    except OSError:
        return 0
    for entry in entries:
        try:
            if not entry.is_dir() or now - entry.stat().st_mtime < _STAGING_STALE_S:
                continue
        except OSError:
            continue
        shutil.rmtree(entry, ignore_errors=True)
        removed += 1
    if removed:
        logger.info("고아 facsimile staging %d개 정리: %s", removed, rendered_dir)
    return removed


def retry_source_page(job, number: int, settings, *, render=render_pdf_pages) -> Path:
    """Re-render one failed or lost source PNG without running OCR again."""
    directory = artifacts.pages_dir(job.dir)
    path = artifacts.page_image(directory, number)
    with _job_render_guard(job.id):
        _require_job_dir(job)
        failed = artifacts.render_failures(directory)
        if path.is_file() and number not in failed:
            return path
        if not 1 <= number <= int(job.progress.get("total_pages") or 0):
            raise PdfExportError("페이지 번호를 확인하세요")
        directory.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=job.dir, prefix=".page-retry-") as tmp:
            staging = Path(tmp)
            with export_build_slot():
                _render_pages(
                    render, artifacts.source_pdf(job.dir), staging, dpi=int(job.dpi),
                    max_pages=settings.max_pages, only_pages={number}, retry_page=number,
                )
            _discard_if_deleted(job)
            fresh = artifacts.page_image(staging, number)
            if artifacts.render_failures(staging) or not fresh.is_file():
                raise PdfExportError(f"{number}페이지 이미지를 만들지 못했습니다")
            os.replace(fresh, path)
            failed.discard(number)
            marker = directory / "render_failures.json"
            if failed:
                atomic_json(marker, sorted(failed), durable=False)
            else:
                marker.unlink(missing_ok=True)
    return path


def _ensure_facsimile_pages(
    job, page_numbers: list[int], lang: str | None, settings,
    *, render=render_pdf_pages, build=build_translated_pdf, retry_page: int | None = None,
) -> Path:
    """HTML의 시각 기준면이 될 페이지 PNG 디렉터리를 보장한다.

    원문은 OCR 입력에 쓰인 pages/를 그대로 재사용한다. 번역본은 동일한
    export.{lang}.pdf를 job.dpi로 렌더해, HTML과 다운로드 PDF가 픽셀 수준에서
    같은 결과를 보게 한다. marker는 PDF 크기·mtime·DPI·페이지 수를 포함한다.
    """
    if lang is None:
        pages_dir = artifacts.pages_dir(job.dir)
        if not pages_dir.is_dir():
            raise PdfExportError("원본 페이지 이미지가 없습니다")
        return pages_dir

    target = artifacts.rendered_dir(output_dir(job, lang), lang)
    marker = artifacts.facsimile_marker(output_dir(job, lang), lang)
    memo_key = (job.id, lang)
    # 캐시 적중 판정은 락 밖에서 먼저 한다(_ensure_translated_pdf와 같은 이유) —
    # 이미 렌더해 둔 페이지를 받으러 온 요청이 같은 잡의 다른 빌드(대조 PDF 등)가
    # 쥔 잡 락 뒤에 줄을 서서 30s 뒤 503을 받지 않게 한다.
    if _facsimile_hit(job, lang, settings, target, marker, page_numbers):
        return target
    # 같은 잡의 예열이 돌고 있으면 그 예열이 바로 이 요청이 기다리는 PDF를 만드는
    # 중이다 — 잡 락을 잡기 **전에** 예열 대기 상한을 연다. 예전에는 기본 예산
    # (30s)으로 락부터 기다려 /page·/layout·document.html?lang=ko가 예열 중에 503이
    # 됐다(ENRICH 백필이 띄운 자기 예열 뒤에 줄을 서는 /layout?lang=ko 포함).
    budget = _warm_wait_timeout() if _warm_inflight(job.id, lang) else None
    # PDF 빌드까지 락 안에서 수행한다 — 락 밖이면 같은 잡의 동시 첫 진입이 같은
    # export.{lang}.pdf를 중복으로 만든다.
    with export_wait_budget(budget), _job_render_guard(job.id):
        pdf_path, _report = _ensure_translated_pdf(job, lang, settings, build=build)
        signature = _facsimile_signature(job, pdf_path, page_numbers)
        if _facsimile_valid(memo_key, marker, target, signature, page_numbers):
            return target
        _require_job_dir(job)
        root = artifacts.rendered_root(output_dir(job, lang))
        # 재생성은 파일 단위로 원자적이어야 한다. 예전에는 기존 PNG를 먼저 지우고
        # 같은 자리에 다시 렌더해, 그 사이 /files 요청이 404나 반쯤 쓰인 이미지를
        # 받았다. 임시 디렉터리에 렌더한 뒤 os.replace로 갈아끼운다.
        staging = artifacts.facsimile_staging(output_dir(job, lang), lang)
        try:
            # parents=False — 그 사이 삭제된 잡 디렉터리를 되살리지 않는다.
            root.mkdir(exist_ok=True)
            target.mkdir(exist_ok=True)
            _sweep_stale_staging(root, lang)
            staging.mkdir()
        except FileNotFoundError as error:
            raise PdfExportError("삭제된 작업입니다") from error
        pending = target / ".pending.json"
        wanted = set(page_numbers)
        # A failed page is absent from the partial cache. Only reuse successful
        # pages if the signature belongs to exactly the same PDF generation.
        retry = wanted
        for info in (pending, marker):
            try:
                if json.loads(info.read_bytes()) == signature:
                    retry = {n for n in wanted if not artifacts.page_image(target, n).is_file()}
                    break
            except (OSError, ValueError):
                continue
        try:
            if retry:
                with export_build_slot():
                    _render_pages(
                        render, pdf_path, staging, dpi=int(job.dpi), max_pages=settings.max_pages,
                        only_pages=retry if retry != wanted else None,
                        retry_page=retry_page if retry_page in retry else None,
                    )
            _discard_if_deleted(job)
            failures = artifacts.render_failures(staging)
            if (staging / "render_warnings.json").exists() and not failures:
                raise PdfExportError("페이지 렌더 상태가 불명확합니다. 다시 시도하세요.")
            ready = {n for n in retry - failures if artifacts.page_image(staging, n).is_file()}
            missing = retry - ready
            # A crash while replacing individual PNGs must not leave an old
            # marker qualifying a mixed set.
            marker.unlink(missing_ok=True)
            pending.unlink(missing_ok=True)
            for n in ready:
                os.replace(artifacts.page_image(staging, n), artifacts.page_image(target, n))
            keep = {artifacts.page_image(target, n).name for n in wanted - missing}
            for old in target.glob("page_*.png"):
                if old.name not in keep:
                    old.unlink(missing_ok=True)
            if missing:
                atomic_json(pending, signature, durable=False)
                _forget_facsimile_memo(job.id, lang)
                logger.warning("번역 페이지 재렌더 필요: %s %s", job.id, sorted(missing))
                return target
            atomic_json(marker, signature, durable=False)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        _facsimile_memo_set(memo_key, signature, _marker_id(marker))
    return target


def _render_pages(render, pdf_path: Path, out_dir: Path, *, dpi: int, max_pages: int,
                  only_pages: set[int] | None = None, retry_page: int | None = None) -> None:
    """번역 PDF 래스터 — 렌더러의 실패(전 페이지 실패·암호화·페이지 상한·시간 상한 누적은
    ValueError, 손상 PDF는 MuPDF 예외)를 사용자용 PdfExportError로 정규화한다.
    예전에는 /page?lang=ko가 이 경우 409 안내 대신 500이었다.

    래스터는 export 풀의 워커에서 페이지마다 돈다(pool_scope — 렌더러 시그니처는 그대로라
    주입된 대역도 그대로 쓸 수 있다). OCR 입력 렌더(ocr 풀)와 서로 기다리지 않는다."""
    try:
        with pdf_worker.pool_scope(pdf_worker.POOL_EXPORT):
            options = {"only_pages": only_pages} if only_pages is not None else {}
            if retry_page is not None and pdf_worker.is_quarantined(pdf_path, retry_page - 1):
                options["retry_page"] = retry_page
            _call_builder(
                render, pdf_path, out_dir, dpi=dpi, max_pages=max_pages, **options,
                message="번역 페이지 이미지를 만들 수 없습니다 — PDF 처리 중 오류가 났습니다",
            )
    except ValueError as error:
        raise PdfExportError(str(error) or "번역 페이지 이미지를 만들 수 없습니다") from error


def _facsimile_signature(job, pdf_path: Path, page_numbers: list[int]) -> dict:
    """facsimile 세대 — 원천 PDF의 크기·mtime과 렌더 조건(DPI·페이지 수)."""
    pdf_stat = pdf_path.stat()
    return {
        "version": 2, "pdf_inode": pdf_stat.st_ino,
        "pdf_size": pdf_stat.st_size,
        "pdf_mtime_ns": pdf_stat.st_mtime_ns,
        "dpi": int(job.dpi),
        "pages": len(page_numbers),
    }


def _marker_id(marker: Path) -> tuple:
    try:
        stat = marker.stat()
    except OSError:
        return ()
    return (stat.st_size, stat.st_mtime_ns)


def _facsimile_valid(
    memo_key: tuple[str, str], marker: Path, target: Path,
    signature: dict, page_numbers: list[int],
) -> bool:
    """디스크의 facsimile 세대가 signature와 같고 페이지 PNG가 전부 있는가.

    같은 세대를 이 프로세스에서 이미 검증했으면 전 페이지 stat을 건너뛴다.
    marker 지문까지 함께 비교하므로, 캐시 무효화(marker 삭제/재기록)는 메모리
    메모를 우회하지 못한다 — 디스크가 여전히 진실의 원천이다. 다만 marker는
    그대로인데 PNG만 사라지는 경우가 있어 메모에는 TTL이 있다(자가 복구).
    """
    marker_id = _marker_id(marker)
    if marker_id and _facsimile_memo_get(memo_key) == (signature, marker_id):
        return True
    try:
        saved = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if saved != signature:
        return False
    expected = [artifacts.page_image(target, number) for number in page_numbers]
    if not expected or not all(path.is_file() for path in expected):
        return False
    _facsimile_memo_set(memo_key, signature, _marker_id(marker))
    return True


def _facsimile_hit(
    job, lang: str, settings, target: Path, marker: Path, page_numbers: list[int],
) -> bool:
    """락 없이 보는 캐시 적중 — 번역 PDF와 페이지 PNG가 모두 최신일 때만 참.

    모든 산출물이 원자적 교체(os.replace)로만 갱신되므로 락 없이 읽어도 반쪽짜리
    상태를 '최신'으로 오판하지 않는다. 재렌더 중이면 marker가 아직 옛 세대라
    불일치로 떨어지고, 그때는 락을 잡는 정규 경로가 마저 처리한다.
    """
    current, pdf_path, _report = _translated_pdf_cache(
        job, lang, _pdf_export_font_id(settings),
    )
    if not current:
        return False
    try:
        signature = _facsimile_signature(job, pdf_path, page_numbers)
    except OSError:
        return False
    return _facsimile_valid((job.id, lang), marker, target, signature, page_numbers)


def _try_facsimile_pages(
    job, pages: list, lang: str | None, settings,
    *, render=render_pdf_pages, build=build_translated_pdf,
) -> Path | None:
    """레이아웃 HTML은 PDF export 결함 때문에 완전히 사라지지 않도록 폴백한다.

    과부하(PdfExportBusyError)는 여기서 삼키지 않는다 — 조용히 저품질 렌더로
    떨어지는 대신 라우트가 503으로 알리고 재시도하게 한다. 그 밖의 실패는 종류를
    가리지 않고 기록한 뒤 폴백한다 — 예외 하나가 새어 /layout·document.html이
    문서화된 '좌표 텍스트 렌더' 대신 500이 되던 경로(MuPDF 예외)를 막는다.
    """
    try:
        return _ensure_facsimile_pages(
            job, _page_numbers(pages), lang, settings, render=render, build=build,
        )
    except PdfExportBusyError:
        raise
    except Exception:  # noqa: BLE001 — 폴백 렌더가 이 경로의 계약이다
        logger.exception(
            "facsimile 페이지 준비 실패 — 좌표 텍스트 렌더로 폴백: %s (%s)",
            job.id,
            lang or "orig",
        )
        return None


# ── 백그라운드 캐시 예열 ──────────────────────────────────────────────────
# 번역이 끝나면 export.{lang}.pdf 캐시가 무효화된다(api._run_translate_thread).
# 그런데 사용자가 다운로드 버튼을 누르는 것은 바로 그 직후다 — 버튼이 보이는
# 순간이 캐시가 가장 확실히 비어 있는 순간이라, 첫 클릭이 빌드 전체를 요청
# 안에서 기다린다(실측 ~11–16s, 패치 전 ~43s). 번역 완료 시점에 미리 만들어
# 두면 그 대기가 클릭에서 사라진다.
#
# 예열은 **사용자 요청을 밀어내면 안 된다**. 그래서
#  - 슬롯·락을 즉시 얻지 못하면 그 자리에서 기다리지 않고 물러난다(대기 예산 0).
#    예열이 큐를 잡고 있다가 진짜 클릭을 503으로 만들지 않는다. 물러난 예열은
#    _WARM_QUEUE에 남았다가, 기다리는 요청이 없고 자리가 비었을 때 다시 돈다. 예전에는
#    버려서, 두 번역이 잇달아 끝나면 두 번째 문서는 첫 클릭이 빌드 전체를 기다렸다.
#  - (job, lang)마다 하나만 돈다. 번역 완료와 폰트 백필이 연달아 예열을
#    부탁해도 빌드는 한 번이다.
#  - 다만 예열이 **도는 중에** 들어온 부탁은 버리지 않는다(dirty). 그 부탁은 진행
#    중 빌드가 이미 읽은 입력보다 새 입력(방금 끝난 재번역 등) 때문에 왔을 수 있다 —
#    예전에는 조용히 버려져 옛 번역 PDF가 다음 무효화 전까지 캐시로 남았다. 진행 중
#    예열이 끝나면 한 번 더 돈다(캐시가 이미 최신이면 그 회차는 즉시 끝난다).
class _WarmRequest(typing.NamedTuple):
    job: object
    lang: str
    settings: object
    build: object
    writers: object | None
    stopping: typing.Callable[[], bool] | None


_WARM_INFLIGHT: set[tuple[str, str]] = set()
# A second request may refer to a newer published run. Coalesce requests
# while remembering which immutable output directory must be warmed next.
_WARM_DIRTY: dict[tuple[str, str], _WarmRequest] = {}
# 자리를 얻지 못하고 물러난 예열(온 순서). 잡·언어마다 마지막 부탁 하나뿐이고, 여기 있는 동안은
# _WARM_INFLIGHT에 없다 — 그 문서를 누른 클릭은 예열을 기다리지 않고 직접 만든다.
_WARM_QUEUE: dict[tuple[str, str], _WarmRequest] = {}
_WARM_GUARD = threading.Lock()
# 같은 예열 스레드가 dirty로 다시 도는 최대 회차 — 입력이 계속 바뀌는 병적인
# 경우에도 스레드가 끝나게 한다(남은 부탁은 다음 요청이 직접 만든다).
_WARM_MAX_ROUNDS = 4


def warm_translated_pdf(
    job, lang: str, settings, *, build=build_translated_pdf,
    on_busy: typing.Callable[[], None] | None = None,
) -> bool:
    """export.{lang}.pdf를 지금 만들어 둔다 — 이미 최신이면 아무 일도 하지 않는다.

    호출 스레드에서 동기로 돈다. 백그라운드 실행은 `warm_translated_pdf_async`.
    실제로 빌드를 돌렸는지 여부와 무관하게, 끝났을 때 캐시가 최신이면 True.
    on_busy는 빌드가 실패한 것이 아니라 자리를 얻지 못했을 때 부른다.
    """
    # 예산 0 고정 — 어떤 대기도 하지 않고, 예열 대기 연장도 받지 않는다. 경합하면 포기한다.
    with _warm_budget():
        try:
            _ensure_translated_pdf(job, lang, settings, build=build)
        except PdfExportBusyError:
            logger.debug("PDF 예열 보류(경합): %s/%s", job.id, lang)
            if on_busy is not None:
                on_busy()
            return False
        except Exception:  # noqa: BLE001 — 예열 스레드가 traceback을 남기고 죽지 않게
            # 예열 실패는 사용자에게 알리지 않는다 — 클릭 시 같은 경로가 다시
            # 시도하고, 그때는 진짜 오류로 보고된다.
            logger.warning("PDF 예열 실패: %s/%s", job.id, lang, exc_info=True)
            return False
    return True


def warm_translated_pdf_async(
    job, lang: str, settings, *, build=build_translated_pdf, writers=None,
    stopping: typing.Callable[[], bool] | None = None,
) -> bool:
    """`warm_translated_pdf`를 데몬 스레드에서 돌린다. 새로 시작했으면 True.

    같은 (job, lang) 예열이 이미 돌고 있으면 새로 띄우지 않고 dirty로 표시한다 —
    진행 중 예열이 끝나면 같은 스레드가 한 번 더 돈다. 자리를 얻지 못하면 줄을 섰다가
    나중에 돈다. stopping은 서버가 종료 중인지 알려 준다 — 줄 선 예열을 그때는 시작하지 않는다.
    """
    key = (job.id, lang)
    request = _WarmRequest(job, lang, settings, build, writers, stopping)
    with _WARM_GUARD:
        _WARM_QUEUE.pop(key, None)  # 이 부탁이 줄 서 있던 옛 부탁을 대신한다
        if key in _WARM_INFLIGHT:
            _WARM_DIRTY[key] = request
            return False
        _WARM_INFLIGHT.add(key)
    _launch_warm(request)
    return True


def _warm_wanted(request: _WarmRequest) -> bool:
    """줄을 서 있는 사이 잡이 지워졌거나, 더 새 번역이 공개됐거나, 서버가 종료 중이면 만들지 않는다."""
    job = request.job
    if getattr(job, "delete_requested", False) or (request.stopping is not None and request.stopping()):
        return False
    if not isinstance(job, publication.Snapshot):
        return True
    current = publication.last_success(
        job.dir, request.lang, publication.state_for(job.dir, request.lang))
    return current is None or current.get("run_id") == job.run_id


def _launch_warm(request: _WarmRequest) -> None:
    """예열 스레드를 띄운다 — 호출자가 _WARM_INFLIGHT에 표시한 뒤에 부른다."""
    key = (request.job.id, request.lang)
    # 스레드가 꺼내 간다 — 여기 남겨 두면 다음 회차까지 옛 번역본을 '읽는 중'으로 붙잡아
    # 그 PDF가 정리되지 않는다(publication.prune_exports).
    handoff = [request]

    def _finish() -> None:
        with _WARM_GUARD:
            _WARM_DIRTY.pop(key, None)
            _WARM_INFLIGHT.discard(key)

    def _rounds(current: _WarmRequest) -> None:
        rounds = 0
        while True:
            rounds += 1
            lost = threading.Event()
            if _warm_wanted(current):
                warm_translated_pdf(
                    current.job, current.lang, current.settings, build=current.build,
                    on_busy=lost.set,
                )
            # dirty 확인과 inflight 해제를 같은 락에서 한다 — 그 사이에 온 부탁은
            # dirty로 남아 다음 회차가 되거나, 해제 뒤라면 새 스레드를 띄운다.
            with _WARM_GUARD:
                if key not in _WARM_DIRTY:
                    _WARM_INFLIGHT.discard(key)
                    if lost.is_set() and _prewarm_allowed():
                        _WARM_QUEUE[key] = current
                    break
                current = _WARM_DIRTY.pop(key)
                if rounds >= _WARM_MAX_ROUNDS:
                    _WARM_INFLIGHT.discard(key)
                    logger.warning("PDF 예열 재요청이 계속돼 %d회에서 멈춤: %s/%s", rounds, *key)
                    break
        if isinstance(current.job, publication.Snapshot):
            # 옛 번역본의 PDF를 만들던 중에 새 번역이 공개됐으면 그 PDF는 이제야 지울 수 있다.
            publication.prune_exports(current.job.dir, current.lang)

    def _run() -> None:
        try:
            _rounds(handoff.pop())
        except BaseException:
            _finish()
            raise
        finally:
            _start_queued_warm()

    try:
        thread = threading.Thread(target=_run, name=f"pdf-warm-{key[0]}-{key[1]}", daemon=True)
        if request.writers is None:
            thread.start()
        else:
            request.writers.start(thread)
    except BaseException:
        # 스레드를 못 띄우면 inflight 표식이 영구히 남아 이후 예열이 전부 '진행 중'으로
        # 건너뛰어지고 클릭이 헛되이 예열 대기 상한을 받는다 — 표식을 거둔다.
        _finish()
        raise


def _prewarm_allowed() -> bool:
    """예열 몫의 슬롯이 있는 설정인가 — 상한 1이면 예열은 빌드하지 않으므로 줄도 서지 않는다."""
    return _pdf_export_slots() is None or _warm_build_slots() is not None


def _warm_slot_free() -> bool:
    """줄 선 예열을 지금 시작해도 되는가 (_WARM_GUARD를 쥔 채로만 부른다).

    자리를 쥐었거나 기다리는 요청의 몫을 먼저 뺀다 — 막 빈 슬롯을 기다리던 클릭보다 예열이 먼저
    가져가지 않게. 세마포어도 직접 확인해, 바로 다시 밀려날 예열을 되풀이해 띄우지 않는다."""
    slots, warm_slots = _pdf_export_slots(), _warm_build_slots()
    if slots is None:
        return True
    running = len(_WARM_INFLIGHT)  # 막 띄워 아직 슬롯을 잡지 않은 예열도 센다
    if warm_slots is None or running >= _WARM_SLOTS_SIZE:
        return False
    if _EXPORT_REQUESTS + running >= _PDF_EXPORT_SLOTS_SIZE:
        return False
    if not warm_slots.acquire(blocking=False):
        return False
    try:
        if not slots.acquire(blocking=False):
            return False
        slots.release()
        return True
    finally:
        warm_slots.release()


def _start_queued_warm() -> None:
    """자리가 났으면 줄 선 예열 하나를 시작한다 — 요청이 자리나 잡 락을 놓을 때, 예열이 끝날 때 부른다.

    줄에 넣은 쪽도 넣은 **뒤에** 부른다. 넣기 직전에 난 자리를 아무도 알려 주지 않아 줄에 영영
    남는 일이 없게. 잡 락을 누가 쓰고 있는 문서는 건너뛴다(그 락을 놓을 때 다시 불린다)."""
    if not _WARM_QUEUE:
        return
    try:
        with _WARM_GUARD:
            key = next((k for k in _WARM_QUEUE if not _JOB_LOCK_REFS.get(k[0])), None)
            if key is None or not _warm_slot_free():
                return
            request = _WARM_QUEUE.pop(key)
            _WARM_INFLIGHT.add(key)
        _launch_warm(request)
    except Exception:  # noqa: BLE001 — 예열을 못 띄워도(종료 중 등) 자리를 놓던 요청은 깨지 않는다
        logger.debug("줄 선 PDF 예열 시작 실패", exc_info=True)
