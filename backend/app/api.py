"""REST + SSE 라우트. 계약: docs/ARCHITECTURE.md §5"""

from __future__ import annotations

import asyncio
import errno
import functools
import hashlib
import ipaddress
import json
import logging
import math
import os
import queue
import re
import shutil
import threading
import time
import typing
import unicodedata
import uuid
import zipfile
from datetime import datetime, timezone
from http import HTTPMethod
from pathlib import Path

import anyio
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.routing import APIRoute
from pydantic import BaseModel, StrictBool, StrictStr, ValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)

from . import native_ops
from .config import RENDER_DPI_MAX, RENDER_DPI_MIN
from .jobs import SubscriberLimitError
from .research import policy
from .pipeline import artifacts, derived, pdf_worker, publication
from .pipeline.publication import output_dir
from .storage import atomic_json
from .pipeline.derived import PdfExportBusyError
from .pipeline.pdf import probe_pdf, render_pdf_pages
from .pipeline.page_index import PageIndexError, read_markdown_text, read_pages
from .pipeline.pdf_export import (
    PdfExportError,
    build_dual_pdf,
    build_translated_pdf,
)
from .pipeline.layout import (
    page_images_fit,
    render_document_standalone,
    render_layout_html,
    render_layout_standalone,
)
from .pipeline.render import render_document_html, render_markdown_html
# 번역 API 스레드는 완성된 코어를 호출한다. API 레이어 테스트는 상태·SSE 계약을
# 고립시키기 위해 이 심(run_translation)을 페이크로 교체한다.
from .translate import SUPPORTED_LANGS, TranslateConfig, TranslateError, run_translation
from .translate.client import OpenAICompatClient
from .translate.types import PROMPT_V
from .llm import QA_PROVIDER_IDS, LlmError
from .qa import AskRequest, get_page_context

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

_ALLOWED_FILE_DIRS = ("pages", "images", "layout", "rendered")
_UPLOAD_CHUNK = 1024 * 1024
# /render-preview 본문 상한. 라이브 미리보기는 확정 페이지 하나·미확정 꼬리 하나씩
# 보낸다(페이지당 decoded 상한 16,384자 — 한글이어도 48KiB). 그 두 배로 잡아 표 태그가
# 붙은 페이지까지 들어간다. 더 크게 열면
# 인증 없는 요청 한 건이 렌더 스레드를 오래 쥔다 — 일반 마크다운은 96KiB에 0.1초지만
# `![`만 반복한 본문은 96KiB 1.4초, 256KiB 4.4초다. main.py의 미들웨어 상한과 같은 값이어야 한다.
_PREVIEW_MAX_BYTES = 96 * 1024
# 미리보기 남용 방어 — 요청 수가 아니라 **크기에 비례**해 매긴다. 라이브 미리보기는
# 600ms마다 작은 꼬리를, 재연결 때는 확정 페이지 전부를 연달아 보내 정상 사용도 요청
# 수가 많다. 16KiB(페이지 하나 분량)마다 1단위, 잡·IP 키마다 분당 600단위(≈9.4MiB):
# 실사용 최악(꼬리 48KiB × 100회/분 ≈ 300단위)은 통과하고, 상한 크기 본문을
# 쏟아붓는 클라이언트는 분당 37건에서 막힌다. 동시 렌더 수도 묶어 스레드풀·GIL을
# 한 클라이언트가 독점하지 못하게 한다. 초과분은 429 + Retry-After.
_PREVIEW_COST_UNIT = 16 * 1024
_PREVIEW_UNITS_PER_MIN = 600
_PREVIEW_MAX_CONCURRENT = 4
# 업로드 검증(probe) 워커가 모두 바쁠 때 재시도를 권하는 간격(초)
_PROBE_BUSY_RETRY_AFTER_S = 5

# 파생 산출물 보장 로직(잡 단위 락·facsimile 검증 메모·내보내기 빌드)은
# pipeline/derived.py가 소유한다. 아래는 라우트와 회귀 테스트가 예전 이름으로
# 계속 참조하는 재노출이다 — dict/함수는 같은 객체라 상태가 갈라지지 않는다.
_FACSIMILE_LOCKS = derived._FACSIMILE_LOCKS
_JOB_LOCK_REFS = derived._JOB_LOCK_REFS
_FACSIMILE_VERIFIED = derived._FACSIMILE_VERIFIED
_STAGING_STALE_S = derived._STAGING_STALE_S
_job_render_lock = derived._job_render_lock
_job_render_guard = derived._job_render_guard
_forget_job_caches = derived._forget_job_caches
_forget_facsimile_memo = derived._forget_facsimile_memo
_facsimile_memo_get = derived._facsimile_memo_get
_facsimile_memo_set = derived._facsimile_memo_set
_sweep_stale_staging = derived._sweep_stale_staging
_page_numbers = derived._page_numbers

# layout.json 페이지 번호 캐시 — /page/{n}은 유효성 검사만 필요한데 매 요청 전체
# JSON을 재파싱했다. 키에 크기·mtime을 넣어 갱신 시 자동 무효화된다.
_LAYOUT_PAGE_NUMBERS: dict[tuple[str, int, int], tuple[int, ...]] = {}
_LAYOUT_PAGE_NUMBERS_GUARD = threading.Lock()
_LAYOUT_PAGE_NUMBERS_MAX = 256

# SSE 구독 루프 전용 스레드 예산 — 각 연결이 blocking 폴(_sse_poll, 최대 1초)로
# 스레드 하나를 상시 점유하므로, 공용 AnyIO 풀(기본 40 토큰 — sync 라우트·업로드
# probe·프리뷰 렌더가 공유)과 분리해 SSE 다중 접속이 나머지 요청을 굶기지 않게
# 한다. 64 = 로컬 단일 사용자 도구 기준 동시 스트림(잡+번역 탭) 상한으로 충분히
# 크고, 초과 연결은 끊기지 않고 다음 폴 차례만 대기한다.
_SSE_LIMITER = anyio.CapacityLimiter(64)

# ── 남용 방어 (인증 없는 서비스의 비용 상한) ──────────────────────────────
# 이 서비스는 인증·토큰이 없고 기본 바인딩이 0.0.0.0이다. 같은 네트워크의 누구나
# POST /qa로 운영자의 유료 LLM 키를 무제한 소비하거나 200페이지 번역을 반복
# 트리거할 수 있다(전역 세마포어는 동시 HTTP 슬롯만 제한한다). 인증을 새로 만드는
# 대신 잡·IP 단위 슬라이딩 윈도우와 동시 실행 상한을 두고, 초과분은 429 +
# Retry-After로 거절한다. 기본값은 1인 로컬 사용을 방해하지 않게 넉넉히 잡는다.
_RATE_WINDOW_S = 60.0
_RATE_KEYS_MAX = 4096  # 키 dict 상한 — 초과 시 만료 키를 정리한다
_GUARD_INIT_LOCK = threading.Lock()


class _SlidingWindowLimiter:
    """프로세스 내 슬라이딩 윈도우 레이트리밋 (limit<=0이면 비활성)."""

    def __init__(self, limit: int, window: float = _RATE_WINDOW_S) -> None:
        self.limit = limit
        self.window = window
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> float | None:
        """허용되면 None, 상한 초과면 Retry-After(초)를 돌려준다."""
        return self.hit_many((key,))

    def hit_many(self, keys, cost: int = 1) -> float | None:
        """여러 키를 **원자적으로** 판정한다 — 하나라도 넘치면 어느 키에도 기록하지 않는다.

        예전에는 키마다 차례로 hit()해서, IP 키에서 거절된 요청도 앞서 통과한 잡 키에
        이미 기록됐다. 자기 IP 한도를 다 쓴 클라이언트 하나가 429를 받으면서도 모든
        잡의 버킷을 매분 채워, 다른 사용자의 번역·Q&A까지 429로 막을 수 있었다.
        cost는 이 요청이 차지하는 몫(기본 1) — 크기에 비례해 매기는 라우트가 쓴다.
        허용되면 None, 넘치면 가장 긴 Retry-After(초).
        """
        if self.limit <= 0:
            return None
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > _RATE_KEYS_MAX:
                self._prune(now)
            current = {
                key: [t for t in self._hits.get(key, ()) if now - t < self.window]
                for key in dict.fromkeys(keys)
            }
            retry = 0.0
            for key, hits in current.items():
                self._hits[key] = hits
                over = len(hits) + cost - self.limit
                if over > 0:
                    # cost가 상한보다 크면 창을 다 비워도 못 들어온다 — 창 길이를 알린다
                    wait = (
                        self.window - (now - hits[over - 1])
                        if over <= len(hits) else self.window
                    )
                    retry = max(retry, wait)
            if retry > 0:
                return max(1.0, retry)
            for key, hits in current.items():
                hits.extend([now] * cost)
            return None

    def _prune(self, now: float) -> None:
        for key in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window]:
            self._hits.pop(key, None)


class _AbuseGuard:
    """잡·IP 단위 레이트리밋 + 동시 실행 상한 묶음."""

    def __init__(self, limit_per_min: int, max_concurrent: int) -> None:
        self.limiter = _SlidingWindowLimiter(limit_per_min)
        self.max_concurrent = max_concurrent
        self._slots = (
            threading.BoundedSemaphore(max_concurrent) if max_concurrent > 0 else None
        )

    def check_rate(self, keys, cost: int = 1) -> None:
        retry = self.limiter.hit_many(keys, cost)
        if retry is not None:
            # 올림한다 — 버림(int)이면 안내받은 초만큼 쉬고 다시 보낸 클라이언트(라이브
            # 미리보기 자동 재시도 등)가 창이 1초 미만 남은 시점에 닿아 429를 한 번 더 받았다.
            raise HTTPException(
                429,
                "요청이 너무 잦습니다 — 잠시 후 다시 시도하세요",
                headers={"Retry-After": str(max(1, math.ceil(retry)))},
            )

    def acquire(self) -> bool:
        return True if self._slots is None else self._slots.acquire(blocking=False)

    def release(self) -> None:
        if self._slots is not None:
            self._slots.release()


# 리버스 프록시 뒤에서는 request.client.host가 **프록시 IP**라 모든 사용자가 한
# 버킷으로 붕괴한다(문서가 권장하는 배포 형태). 반대로 X-Forwarded-For를 무조건
# 믿으면 헤더 위조로 레이트리밋을 우회할 수 있다. 그래서 **옵트인**으로만 신뢰한다:
# TRUSTED_PROXY_HOPS = 앱 앞단에 있는 신뢰 프록시 수(각 홉이 XFF에 한 항목을 덧붙인다).
# 미설정(0)이면 헤더를 완전히 무시하는 현행 동작 그대로 — 기본값이 안전한 쪽이다.
_TRUSTED_PROXY_HOPS_ENV = "TRUSTED_PROXY_HOPS"
# 홉 수만으로는 '그 헤더를 정말 프록시가 붙였는가'를 알 수 없다. 프록시를 두고도
# 백엔드 포트(compose 기본 0.0.0.0)가 LAN에 열려 있으면, 직접 붙은 클라이언트가
# 요청마다 X-Forwarded-For를 위조해 IP 레이트리밋을 무력화하고 리미터 키를 무한히
# 늘릴 수 있었다. 그래서 XFF는 **직접 연결한 피어가 신뢰 프록시 주소일 때만** 읽는다
# (uvicorn forwarded_allow_ips와 같은 모델). TRUSTED_PROXY_IPS = 주소·CIDR 콤마 목록,
# 비우면 루프백만(같은 호스트의 nginx/Caddy — 가장 흔한 배치). 컨테이너 앞 프록시는
# 피어가 브리지 주소(예: 172.17.0.1)로 보이므로 그 주소를 넣어야 한다.
# uvicorn은 기본(proxy_headers 켜짐, FORWARDED_ALLOW_IPS 기본 127.0.0.1)으로 그 목록의
# 피어가 보낸 요청에서 client를 XFF의 오른쪽 첫 비신뢰 항목으로 **이미 바꿔** 넘긴다(헤더는
# 그대로). 그 client를 직접 피어로 보면 루프백 프록시 홉을 두 번 센다 — 아래
# _peer_rewritten_by_server가 그 요청을 알아보고 홉 수를 헤더 체인 전체에 적용한다.
_TRUSTED_PROXY_IPS_ENV = "TRUSTED_PROXY_IPS"
_DEFAULT_TRUSTED_PROXIES = ("127.0.0.0/8", "::1/128")
_XFF_KEY_MAX = 64
_trusted_proxy_warned: set[str] = set()


@functools.lru_cache(maxsize=8)
def _trusted_proxy_networks(raw: str) -> tuple:
    """TRUSTED_PROXY_IPS 값 → 네트워크 목록(잘못된 항목은 경고 후 건너뛴다)."""
    entries = [part.strip() for part in raw.split(",") if part.strip()]
    networks = []
    for entry in entries or _DEFAULT_TRUSTED_PROXIES:
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
        except ValueError:
            logger.warning("%s 항목이 IP·CIDR이 아닙니다 (%r) — 건너뜁니다",
                           _TRUSTED_PROXY_IPS_ENV, entry)
    return tuple(networks)


def _is_trusted_proxy(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # IP가 아닌 피어 = 로컬 전송(유닉스 소켓 — uvicorn --uds는 client가 없다)이나
        # 프로세스 내 하네스다. 원격 네트워크 클라이언트는 언제나 IP로 보이므로, 이
        # 피어를 믿어도 LAN에서 헤더를 위조할 길은 열리지 않는다(소켓 앞 프록시는 정상).
        return True
    if address.version == 6 and address.ipv4_mapped is not None:
        address = address.ipv4_mapped  # 듀얼 스택 소켓의 ::ffff:127.0.0.1
    networks = _trusted_proxy_networks(os.environ.get(_TRUSTED_PROXY_IPS_ENV) or "")
    return any(address in network for network in networks)


def _trusted_proxy_hops() -> int:
    raw = (os.environ.get(_TRUSTED_PROXY_HOPS_ENV) or "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        if raw not in _trusted_proxy_warned:
            _trusted_proxy_warned.add(raw)
            logger.warning("%s 값이 정수가 아닙니다 (%r) — 프록시 헤더를 무시합니다",
                           _TRUSTED_PROXY_HOPS_ENV, raw)
        return 0


def _forwarded_chain(request: Request) -> list[str]:
    """X-Forwarded-For 항목(왼쪽이 가장 먼 홉). 필드 줄이 여럿이면 순서대로 잇는다(RFC 9110
    §5.3 — uvicorn도 같다). 첫 줄만 읽으면 기존 헤더 뒤에 새 줄을 덧붙이는 프록시(HAProxy
    option forwardfor) 뒤에서 클라이언트가 보낸 첫 줄이 체인 전부로 보였다."""
    lines = request.headers.getlist("x-forwarded-for")
    return [part for part in (item.strip() for line in lines for item in line.split(",")) if part]


def _peer_rewritten_by_server(client, chain: list[str]) -> bool:
    """ASGI 서버가 프록시 헤더로 client를 이미 바꿔 놓은 요청인가(감사 api-2).

    uvicorn ProxyHeadersMiddleware는 자기 허용 목록(FORWARDED_ALLOW_IPS, 기본 127.0.0.1)에 든
    피어의 요청에서 client를 XFF의 오른쪽 첫 비신뢰 항목으로 바꾸고, 항목에 포트가 없으면 포트를
    0으로 둔다. 실제 TCP 피어의 포트는 0일 수 없으므로 포트 0 + XFF는 '서버가 이미 믿고 소비한
    프록시 홉'이다. 그 client를 직접 피어로 보면 같은 호스트 nginx + HOPS=1이 실제 클라이언트를
    '목록 밖 피어'로 경고했고, CDN + nginx(HOPS=2)는 모든 사용자를 CDN 엣지 하나로 묶었다.
    서버의 판정 뒤에서 헤더 체인 전체(원래 피어가 붙인 항목 포함)에 홉 수를 다시 적용한다 —
    서버가 이미 헤더 값을 client로 쓴 요청이라 믿는 범위는 넓어지지 않는다."""
    return client is not None and getattr(client, "port", None) == 0 and bool(chain)


def _client_key(request: Request) -> str:
    client = request.client
    direct = client.host if client is not None else "unknown"
    hops = _trusted_proxy_hops()
    if hops <= 0:
        return direct
    chain = _forwarded_chain(request)
    if not (_peer_rewritten_by_server(client, chain) or _is_trusted_proxy(direct)):
        # 프록시를 거치지 않은 직접 연결 — 헤더는 클라이언트가 쓴 값이라 믿지 않는다.
        if "untrusted-peer" not in _trusted_proxy_warned:
            _trusted_proxy_warned.add("untrusted-peer")
            logger.warning(
                "%s=%d이지만 직접 연결 피어 %s가 %s(기본: 루프백)에 없어 X-Forwarded-For를 "
                "무시합니다 — 리버스 프록시 주소를 %s에 넣거나 백엔드 포트를 닫으세요"
                "(BIND_HOST=127.0.0.1)",
                _TRUSTED_PROXY_HOPS_ENV, hops, direct, _TRUSTED_PROXY_IPS_ENV,
                _TRUSTED_PROXY_IPS_ENV,
            )
        return direct
    # 홉 수보다 짧은 체인 = 신뢰 프록시가 붙이지 않은 헤더(또는 위조 시도) — 무시한다.
    if len(chain) < hops:
        return direct
    return chain[-hops][:_XFF_KEY_MAX] or direct


def _abuse_guard(st, name: str) -> _AbuseGuard:
    """앱 상태에 가드를 지연 생성한다 — 라우트 계층이 소유하므로 앱 팩토리는 불변.
    상한은 Settings(QA_RATE_LIMIT_PER_MIN·QA_MAX_CONCURRENT·
    TRANSLATE_RATE_LIMIT_PER_MIN·TRANSLATE_MAX_ACTIVE·UPLOAD_RATE_LIMIT_PER_MIN, 0 이하면 해당 상한 비활성).
    미리보기(preview)는 운영 노브가 아니라 모듈 상수다(크기 비례 단위 — 위 설명)."""
    guards = getattr(st, "abuse_guards", None)
    if guards is None:
        with _GUARD_INIT_LOCK:
            guards = getattr(st, "abuse_guards", None)
            if guards is None:
                cfg = st.settings
                guards = {
                    "qa": _AbuseGuard(cfg.qa_rate_limit_per_min, cfg.qa_max_concurrent),
                    "translate": _AbuseGuard(
                        cfg.translate_rate_limit_per_min, cfg.translate_max_active
                    ),
                    "preview": _AbuseGuard(_PREVIEW_UNITS_PER_MIN, _PREVIEW_MAX_CONCURRENT),
                    "upload": _AbuseGuard(cfg.upload_rate_limit_per_min, 0),
                }
                st.abuse_guards = guards
    return guards[name]


def _state(request: Request):
    return request.app.state


def _get_job(request: Request, job_id: str):
    job = _state(request).store.get(job_id)
    if job is None:
        raise HTTPException(404, "잡을 찾을 수 없습니다")
    return job


def _get_result(request: Request, job_id: str, lang: str | None = None):
    """결과를 읽는 라우트의 잡 — 실패한 페이지를 다시 읽는 동안에도 완료된 모습 그대로다."""
    job = _get_job(request, job_id)
    if job.has_result:
        job = publication.Served(job)
    if lang is not None:
        _check_lang(lang)
        try:
            return publication.pin(job, lang, _state(request).writers)
        except ValueError as exc:
            raise HTTPException(409, "번역 성공본 정보를 확인할 수 없습니다") from exc
    return job


# 다시 읽은 페이지로 결과를 바꾸는 동안(보통 1초 안) 읽는 요청이 기다리는 상한(초)
_RESULT_SWITCH_WAIT_S = 10.0


def _read_steady(job, load):
    """load()의 결과 — 그 사이 결과 파일이 바뀌었으면 다시 읽는다. 옛 페이지와 새 페이지가 섞이지 않는다."""
    try:
        return job.result_switch.read(load, _RESULT_SWITCH_WAIT_S)
    except publication.ResultReplacing as exc:
        raise HTTPException(
            503, "다시 읽은 페이지를 결과에 옮기는 중입니다 — 잠시 후 다시 시도하세요",
            headers={"Retry-After": "5"},
        ) from exc


def _steady_result(route):
    """결과 파일을 여러 개 읽는 라우트 — 처음부터 끝까지 같은 결과만 읽는다(_read_steady)."""
    @functools.wraps(route)
    def read(request: Request, job_id: str, *args, **kwargs):
        return _read_steady(
            _get_job(request, job_id), lambda: route(request, job_id, *args, **kwargs),
        )
    return read


class _JobFileResponse(FileResponse):
    """존재 확인과 전송 사이에 파일이 사라져도 500이 아니라 404를 준다.

    라우트의 is_file() 검사 이후 실제 전송까지는 스레드풀 반납·이벤트 루프 복귀가
    끼어든다. 그 사이 잡이 삭제(DELETE·TTL GC)되면 Starlette FileResponse가
    RuntimeError를 던져 500 + 스택트레이스가 된다 — 이 경합의 올바른 답은 404다.
    아직 아무 바이트도 보내기 전이라 상태 코드를 바꿀 수 있다."""

    async def __call__(self, scope, receive, send) -> None:
        import stat as stat_module

        if self.stat_result is None:
            try:
                stat_result = await anyio.to_thread.run_sync(os.stat, self.path)
                regular = stat_module.S_ISREG(stat_result.st_mode)
            except OSError:
                regular = False
            if not regular:
                await PlainTextResponse(
                    "파일을 찾을 수 없습니다", status_code=404,
                )(scope, receive, send)
                return
            self.stat_result = stat_result
            self.set_stat_headers(stat_result)
        await super().__call__(scope, receive, send)


# ── 번역(한국어) 공용 헬퍼 ────────────────────────────────────────────────
def _check_lang(lang: str) -> None:
    """구체 lang 값 검증 (쿼리에서는 None(원본)을 먼저 걸러낸 뒤 호출)."""
    if lang not in SUPPORTED_LANGS:
        raise HTTPException(400, "지원하지 않는 언어")


def _translate_dir(job, lang: str) -> Path:
    return artifacts.translate_dir(job.dir, lang)


def _translate_channel(job_id: str, lang: str) -> str:
    """번역 SSE 브로커 채널 키 — OCR 잡 이벤트(job_id)와 네임스페이스를 분리한다."""
    return f"{job_id}:translate:{lang}"


def _translated_markdown_or_404(job, lang: str) -> str:
    p = artifacts.markdown(output_dir(job, lang), lang)
    if not p.is_file():
        raise HTTPException(404, "한국어 번역본이 없습니다 — 먼저 번역을 실행하세요")
    return read_markdown_text(p)


def _read_translate_state(job, lang: str) -> dict | None:
    """translations/{lang}/state.json 로드 (없거나 손상되면 None)."""
    p = artifacts.translate_state(job.dir, lang)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _read_translate_report(job, lang: str) -> dict | None:
    """translations/{lang}/report.json 로드 (없거나 손상되면 None)."""
    p = publication.report_path(job, lang)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


# state 응답에 덧붙이는 관측 필드 — "왜 이 문단이 원문 그대로인가"의 사유별 집계.
_TRANSLATE_REASON_KEYS = ("skip_reasons", "kept_reasons", "reference_rule")
# state 응답에 덧붙이는 번역 경고(report.json "warnings") 상한 — 항목 수·항목 길이.
_TRANSLATE_STATE_WARNINGS_MAX = 50
_TRANSLATE_STATE_WARNING_CHARS = 1000


def _write_translate_state(job, lang: str, state: dict) -> None:
    d = _translate_dir(job, lang)
    # parents=False — 삭제(DELETE·GC)와 겹쳐도 잡 디렉터리를 되살려 state.json만 든
    # 고아를 만들지 않는다. 잡 디렉터리가 없으면 FileNotFoundError(OSError)다.
    d.parent.mkdir(exist_ok=True)
    d.mkdir(exist_ok=True)
    with publication.commit_lock:
        atomic_json(artifacts.translate_state(job.dir, lang), state)


# 재시작이 진행 중이던 번역을 마감하는 사유 — 정상 종료와 다음 기동의 조회가 함께 쓴다.
_TRANSLATE_INTERRUPTED = "서버가 재시작되어 번역이 중단되었습니다 — 다시 실행하세요"


def _stale_adjusted_state(request: Request, job, lang: str) -> dict | None:
    """state.json을 읽되 stale-running을 조정한다: status=="running"인데 레지스트리에
    태스크가 없으면(서버 재시작 등) error로 원자적 재기록 후 반환. 파일이 없으면 None.

    순서 불변식: 레지스트리 확인 → state 읽기 (락 안에서 함께). 스레드는 최종 state를
    기록한 뒤에야 레지스트리에서 빠지므로(_run_translate_thread finally), "없음"을
    관찰한 뒤 읽은 state는 최종본이 보장된다 — read→check 순서면 그 사이 완료된
    번역을 stale로 오판해 done을 error로 덮어쓴다. 락은 새 실행 등록(translate_start)
    과도 직렬화해 "없음 관찰 직후 등록된 새 running"을 error로 덮는 창도 막는다."""
    st = _state(request)
    with st.translate_lock:
        alive = (job.id, lang) in st.translate_tasks
        state = _read_translate_state(job, lang)
        if state is None:
            return None
        if not alive and state.get("status") == "running":
            state["status"] = "error"
            state["error"] = _TRANSLATE_INTERRUPTED
            try:
                _write_translate_state(job, lang, state)
            except OSError:
                state["error"] = "번역 상태를 저장하지 못했습니다. 저장 공간과 권한을 확인하세요."
    return state


def _record_translate_failure(st, job, lang: str, run_id: str, message: str) -> None:
    """엔진이 상태를 마감하지 못한 채 끝난 번역을 실제 사유로 마감한다.

    run_translation은 run.execute() 안에서 난 실패만 state.json에 기록한다. 그 밖
    (OpenAICompatClient 생성 — 예: OPENAI_BASE_URL='http://[::1/v1' 형식 오류)에서 난
    실패는 접수 때 쓴 'running'이 그대로 남아, 다음 조회가 '서버가 재시작되어 번역이
    중단되었습니다'로 오보했다(실제 원인은 서버 로그에만). 엔진이 이미 마감한 상태
    (error·canceled)는 덮지 않는다. 레지스트리 정리(finally)보다 먼저 불려
    _stale_adjusted_state의 '최종 state 기록 → 레지스트리 이탈' 순서를 지킨다."""
    with st.translate_lock:
        state = _read_translate_state(job, lang)
        if not state or state.get("status") != "running" or state.get("run_id") != run_id:
            return
        try:
            _write_translate_state(job, lang, {
                **state, "status": "error", "error": message[:500],
                "finished_at": datetime.now(timezone.utc).isoformat(),
            })
        except FileNotFoundError:
            pass  # 삭제 경합 — 마감할 잡이 없다
        except OSError:
            logger.warning("번역 실패 상태 기록 실패: %s (lang=%s)", job.id, lang, exc_info=True)


def _record_translate_interruption(st, job, lang: str, run_id: str) -> bool:
    """서버 종료로 멈춘 번역의 '취소' 상태를 재시작 중단으로 바꾼다. 종료로 멈췄으면 True.

    번역 엔진은 취소 이벤트만 보므로 사용자 취소와 종료를 구분하지 못한다."""
    with st.translate_lock:
        task = st.translate_tasks.get((job.id, lang)) or {}
        if task.get("run_id") != run_id or not task.get("interrupted"):
            return False
        state = _read_translate_state(job, lang)
        if state and state.get("run_id") == run_id and state.get("status") == "canceled":
            try:
                _write_translate_state(job, lang, {
                    **state, "status": "error", "error": _TRANSLATE_INTERRUPTED,
                })
            except OSError:
                logger.warning("번역 중단 상태 기록 실패: %s (lang=%s)", job.id, lang, exc_info=True)
        return True


def _run_translate_thread(
    st, job, lang: str, cfg: TranslateConfig,
    cancel: threading.Event, force: bool, page_separator: str, run_id: str,
    retry_failed: bool = False, outbound=None,
) -> None:
    """번역 워커 스레드 본문. 진행/완료/오류를 브로커 채널로 중계하고 레지스트리를 정리한다.
    state.json은 run_translation(엔진)이 직접 기록한다 — 엔진 밖에서 난 실패로 'running'이
    남은 경우에만 여기서 실제 사유로 마감한다(_record_translate_failure)."""
    broker = st.broker
    channel = _translate_channel(job.id, lang)

    def _progress(current: int, total: int) -> None:
        broker.publish(channel, "progress", {
            "phase": "translate", "lang": lang,
            "current": current, "total": total, "status": "running", "run_id": run_id,
        })

    try:
        client = OpenAICompatClient(
            cfg, request_semaphore=st.translate_api_slots, transport_group=st.writers,
        )
        if outbound is not None:
            def check(url):
                try:
                    outbound(url)
                except HTTPException as exc:
                    cancel.set()
                    raise TranslateError(str(exc.detail)) from exc
            client.before_send = check
            if policy.local(cfg.base_url) and hasattr(client, "session"):
                client.session.trust_env = False
        result = run_translation(
            job.dir, lang, cfg,
            page_separator=page_separator,
            progress=_progress,
            cancel=cancel,
            force=force, retry_failed=retry_failed,
            client=client, run_id=run_id,
        )
        if getattr(result, "status", None) == "canceled":
            interrupted = _record_translate_interruption(st, job, lang, run_id)
            broker.publish(channel, "error", {
                "message": _TRANSLATE_INTERRUPTED if interrupted else "번역이 취소되었습니다",
                "canceled": not interrupted, "run_id": run_id,
            })
        else:
            # New output directories have their own PDF and page caches.
            published = publication.pin(job, lang, st.writers)
            if published.run_id is None:
                artifacts.invalidate_language_artifacts(job.dir, lang)
            if (not job.delete_requested and not st.shutdown.requested
                    and getattr(result, "total", 0)):
                _warm_export_pdf(st, published, lang)
            publication.prune_exports(job.dir, lang)
            broker.publish(channel, "done", {
                "phase": "translate", "lang": lang, "run_id": run_id,
                "no_targets": not getattr(result, "total", 0),
                "no_target_reason": getattr(result, "no_target_reason", ""),
                "markdown_url": f"/api/jobs/{job.id}/markdown?lang={lang}",
                "html_url": f"/api/jobs/{job.id}/html?lang={lang}",
                "layout_url": f"/api/jobs/{job.id}/layout?lang={lang}",
                "counts": {
                    "total": getattr(result, "total", 0),
                    "translated": getattr(result, "translated", 0),
                    "cached": getattr(result, "cached", 0),
                    "skipped": getattr(result, "skipped", 0),
                    "kept_original": len(getattr(result, "kept_original", []) or []),
                },
            })
    except TranslateError as e:
        # SSE는 구독자가 없으면 이벤트를 버린다 — 서버 로그에도 반드시 남긴다
        logger.exception("번역 실패: %s (lang=%s)", job.id, lang)
        _record_translate_failure(st, job, lang, run_id, str(e))
        broker.publish(channel, "error", {"message": str(e), "canceled": False, "run_id": run_id})
    except Exception as e:  # noqa: BLE001 — 스레드가 조용히 죽지 않도록 SSE로 중계
        logger.exception("번역 실패: %s (lang=%s)", job.id, lang)
        _record_translate_failure(st, job, lang, run_id, str(e) or e.__class__.__name__)
        broker.publish(channel, "error", {"message": str(e), "canceled": False, "run_id": run_id})
    finally:
        with st.translate_lock:
            task = st.translate_tasks.get((job.id, lang))
            if task and task.get("run_id") == run_id:
                st.translate_tasks.pop((job.id, lang), None)


def _translate_available() -> bool:
    """POST /translate의 503 판정과 동일 경로(TranslateConfig.from_env) 재사용.
    env 딕셔너리 조회 + 문자열 파싱뿐이라 주기 폴링(health)에도 충분히 가볍다."""
    try:
        TranslateConfig.from_env()
        return True
    except (TranslateError, ValueError):
        # ValueError: 숫자형 env 오타(예: TRANSLATE_CONCURRENCY=abc)로 int()/float() 파싱 실패.
        # health가 500으로 죽지 않도록 '번역 불가'로만 강등한다.
        return False


def _qa_available(st) -> bool:
    """Q&A가 실제로 가능한지 — 기본 프로바이더의 구성 여부로 판정한다.

    openai-*는 LLM_OPENAI_API_KEY 유무(OpenAIClient.configured), local-openai는
    LLM_LOCAL_OPENAI_BASE_URL·MODEL 구성 여부로 네트워크 호출 없이 알 수 있다
    (LlmRouter.configured). ollama는 로컬 데몬 기동 여부를 동기 조회할 수 없어(health는
    폴링 대상) True로 두고 실시간 가용성은 /api/providers가 알려준다."""
    provider = st.settings.llm_provider
    configured = getattr(st.llm_router, "configured", None)
    if callable(configured):
        return bool(configured(provider))
    if provider.startswith("openai-"):
        return bool(getattr(getattr(st.llm_router, "openai", None), "configured", False))
    return True


def _note_worker_liveness(st, alive: bool) -> None:
    """워커 스레드 생존 여부의 **변화**를 서버 로그에 남긴다.

    health의 worker_alive 필드는 아무도 폴링하지 않으면 무성이다 — 방벽이 못 잡는
    워커 사망(BaseException)은 잡이 영원히 queued로 남는 치명적 상태이므로 로그에도
    반드시 남긴다. 폴링마다 찍지 않도록 상태 전이에서만 기록한다."""
    last = getattr(st, "worker_alive_last", None)
    if last == alive:
        return
    st.worker_alive_last = alive
    if not alive:
        logger.error("OCR 워커 스레드가 살아 있지 않습니다 — 새 잡이 queued로 남습니다")
    elif last is False:
        logger.info("OCR 워커 스레드가 다시 살아났습니다")


def _utc_iso(timestamp: float | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="seconds")


def _worker_progress(worker) -> tuple[str | None, float | None]:
    snapshot = getattr(worker, "progress_snapshot", None)
    if not callable(snapshot):
        return None, None
    try:
        return snapshot()
    except Exception:  # noqa: BLE001 — health가 500으로 죽지 않게
        return None, None


@router.get("/health")
def health(request: Request) -> dict:
    st = _state(request)
    engine = st.engine
    caps = engine.capabilities()
    # provider_health는 sidecar 엔진만 non-None. sidecar가 죽어 있어도 메인 앱
    # health는 200이어야 한다 — provider 상태는 provider_health.status로 구분.
    try:
        provider = engine.provider_health()
    except Exception as e:  # noqa: BLE001 — health가 500으로 죽지 않게
        provider = {"status": "error", "error": str(e)[:300]}
    worker_alive = st.worker.is_alive()
    _note_worker_liveness(st, worker_alive)
    worker_job, last_progress = _worker_progress(st.worker)
    return {
        "status": "ok",
        "engine": engine.name,
        "device": engine.device,
        "dtype": engine.dtype_name or st.settings.dtype,
        "model_id": caps.model_id or st.settings.model_id,
        "model_loaded": engine.loaded,
        "preload_model": st.settings.preload_model,
        # 프리로드 실패 후 워커 재시도가 성공하면 과거 오류는 더 이상 유효하지 않다
        "model_load_error": None if engine.loaded else st.load_state.get("error"),
        "gpu_name": engine.gpu_name(),
        "native_ops": native_ops.HAVE_NATIVE,
        # 워커 스레드 생존 여부 — 죽으면 잡이 영원히 queued로 남으므로 운영 가시성 필수
        "worker_alive": worker_alive,
        # 워커가 살아 있어도 진행하지 않는 상태(웨지)를 보이게 — 실행 중 잡과 그 잡의 마지막
        # 진행(페이지·토큰·대기 알림) 시각·경과 초. 잡이 있는데 경과가 계속 늘면 멈춘 것이다.
        "worker_job_id": worker_job,
        "worker_last_progress_at": _utc_iso(last_progress),
        "worker_progress_age_s": (
            None if last_progress is None else round(max(0.0, time.time() - last_progress), 1)
        ),
        # PyMuPDF 격리 워커 풀(모드·풀별 워커 수·작업·시간 상한 초과·비정상 종료 횟수)
        "pdf_workers": pdf_worker.pool_stats(),
        "max_upload_mb": st.settings.max_upload_mb,
        "translate_available": _translate_available(),
        # ── 신규 필드 (추가만 — 기존 필드 의미 불변) ──
        "model_revision": caps.model_revision or None,
        "provider": caps.provider,
        "runtime": caps.runtime,
        "capabilities": {
            "multi_page_context": caps.supports_multi_page,
            "stream_granularity": caps.stream_granularity,
            "layout": caps.layout_capability,
            "figures": caps.figure_capability,
        },
        "provider_health": provider,
        # ── Localight Q&A 통합 필드 (추가만) ──
        "qa_available": _qa_available(st),
        "llm_default_provider": st.settings.llm_provider,
        # .env에 있지만 이 앱이 읽지 않는 키의 짧은 안내(키 이름·오타 후보만, 값 없음) —
        # 예: REASONING_EFFORT(번역은 TRANSLATE_REASONING). 뒤에 엔진 안내(MLX → torch MPS
        # 폴백 등)를 잇는다. 없으면 빈 목록.
        "config_warnings": [
            *(getattr(st.settings, "config_warnings", ()) or ()), *engine.config_warnings,
        ],
        # 데이터 디스크의 빈 공간(free·total·하한·low). 읽지 못하면 null
        "storage": _storage_for_health(st),
        # 목록에 보이지 않는 작업 — 손상돼 jobs/.recovery로 옮긴 수와, 이번 시작에서 읽지 못해
        # 제자리에 두고 건너뛴 수(다음 시작에 다시 읽는다)
        "quarantined_jobs": st.store.quarantined_jobs,
        "skipped_jobs": st.store.skipped_jobs,
    }


# ── 새 작업 접수 ────────────────────────────────────────────────────────
# 업로드에는 크기 상한만 있었다. 한 클라이언트가 분당 수백 건을 올려 모든 사용자의 대기열을
# 몇 시간씩 채우고, 저장 공간이 바닥날 때까지 원본·페이지 이미지를 쌓을 수 있었다.
_QUEUE_FULL_RETRY_AFTER_S = 30


def _storage_status(st) -> dict | None:
    """잡 디렉터리가 있는 디스크의 상태. 읽을 수 없으면 None — 모른다고 접수를 막지는 않는다."""
    try:
        usage = shutil.disk_usage(st.store.jobs_dir)
    except OSError:
        return None
    floor = max(0, st.settings.min_free_disk_mb) * 1024 * 1024
    return {
        "free_bytes": usage.free,
        "total_bytes": usage.total,
        "min_free_bytes": floor,
        "low": usage.free < floor,
    }


# 끊긴 네트워크 공유에서는 빈 공간 조회가 돌아오지 않는다. health는 이만큼만 기다리고 null로
# 답한다. 조회는 앱마다 하나만 돌고, 늦은 조회에 붙는 요청은 기다리지 않는다.
_STORAGE_PROBE_WAIT_S = 1.0
_STORAGE_PROBE_GUARD = threading.Lock()


class _StorageProbe:
    __slots__ = ("done", "result", "started")

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.done = threading.Event()
        self.result: dict | None = None


def _storage_for_health(st) -> dict | None:
    def _run(probe: _StorageProbe) -> None:
        try:
            probe.result = _storage_status(st)
        finally:
            st.storage_probe = None
            probe.done.set()

    with _STORAGE_PROBE_GUARD:
        probe = getattr(st, "storage_probe", None)
        if probe is None:
            probe = st.storage_probe = _StorageProbe()
            try:
                threading.Thread(target=_run, args=(probe,), name="storage-probe", daemon=True).start()
            except RuntimeError:  # 스레드를 더 만들 수 없다
                st.storage_probe = None
                return None
    probe.done.wait(max(0.0, probe.started + _STORAGE_PROBE_WAIT_S - time.monotonic()))
    return probe.result


class _JobAdmission:
    """새 작업 하나의 접수 — 저장 공간, 대기열, 클라이언트별 횟수 순으로 본다.

    거절된 요청은 횟수에 넣지 않는다: 안내대로 기다렸다 다시 보낸 클라이언트가 그 재시도 때문에
    막히면 안 된다. 접수된 요청은 대기열에 나타날 때까지 자리를 쥔다 — 동시에 올린 여러 건이
    모두 '아직 자리 있음'을 보고 상한을 넘지 않는다. release()는 언제 몇 번 불러도 된다.
    """

    _lock = threading.Lock()

    def __init__(self, st) -> None:
        self.st = st
        self.held = False

    def acquire(self, client: str) -> None:
        settings = self.st.settings
        storage = _storage_status(self.st)
        if storage is not None and storage["low"]:
            raise HTTPException(
                507,
                f"저장 공간이 부족해 새 작업을 받을 수 없습니다(남은 공간 "
                f"{storage['free_bytes'] // (1024 * 1024)}MB). 휴지통은 30일간 보관되며 "
                "JOB_TTL_DAYS는 연구 자료에 적용되지 않습니다. 서버 공간을 확보하세요",
            )
        with self._lock:
            arriving = getattr(self.st, "arriving_jobs", 0)
            limit = settings.max_queued_jobs
            if limit > 0 and len(self.st.store.queue_positions()) + arriving >= limit:
                raise HTTPException(
                    503,
                    f"대기 중인 작업이 많습니다(최대 {limit}개) — 앞선 작업이 시작된 뒤 다시 "
                    "시도하세요",
                    headers={"Retry-After": str(_QUEUE_FULL_RETRY_AFTER_S)},
                )
            _abuse_guard(self.st, "upload").check_rate((f"upload:ip:{client}",))
            self.st.arriving_jobs = arriving + 1
            self.held = True

    def release(self) -> None:
        with self._lock:
            if self.held:
                self.held = False
                self.st.arriving_jobs -= 1


@router.post("/jobs", status_code=202)
async def create_job(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Form("multi"),
    workflow: str = Form("reader"),
    dpi: int | None = Form(None),
    external_allowed: bool = Form(True),
) -> dict:
    st = _state(request)
    settings = st.settings

    if workflow not in ("reader", "markdown_zip"):
        raise HTTPException(400, "workflow는 reader 또는 markdown_zip이어야 합니다")
    if mode not in ("multi", "per_page"):
        raise HTTPException(400, "mode는 multi 또는 per_page 여야 합니다")
    dpi = dpi if dpi is not None else settings.render_dpi
    if not (RENDER_DPI_MIN <= dpi <= RENDER_DPI_MAX):
        raise HTTPException(400, f"dpi는 {RENDER_DPI_MIN}–{RENDER_DPI_MAX} 범위여야 합니다")
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(400, "PDF 파일만 업로드할 수 있습니다")

    admission = _JobAdmission(st)
    try:
        # 디스크·저장소 락을 만지므로 이벤트 루프 밖에서 — 취소돼도 finally가 자리를 돌려준다
        await anyio.to_thread.run_sync(admission.acquire, _client_key(request))
        return await _receive_upload(request, file, filename, mode, dpi, workflow, external_allowed)
    finally:
        admission.release()


async def _receive_upload(
    request: Request, file: UploadFile, filename: str, mode: str, dpi: int, workflow: str,
    external_allowed: bool,
) -> dict:
    """접수한 업로드를 저장·검증하고 대기열에 넣는다."""
    st = _state(request)
    settings = st.settings
    caps = st.engine.capabilities()
    if _sse_should_stop(request):
        raise HTTPException(503, "서버가 종료 중입니다")
    try:
        job = st.store.create(
            filename=filename, mode=mode, dpi=dpi, workflow=workflow, staged=True,
            external_allowed=external_allowed,
            engine_info={
                "engine": st.engine.name,
                "model_id": caps.model_id or settings.model_id,
                "model_revision": caps.model_revision or None,
                "provider": caps.provider,
                "runtime": caps.runtime,
            },
            page_separator=settings.page_separator,
        )
    except OSError as exc:
        raise HTTPException(507, "업로드 저장 공간을 준비하지 못했습니다") from exc
    dest = artifacts.source_pdf(job.dir)
    size = 0
    try:
        # 디스크 쓰기·probe는 async 핸들러 안의 동기 blocking — 워커 스레드로 오프로드
        # (특히 손상 PDF는 MuPDF repair 스캔으로 수 초 걸려 이벤트 루프가 멎는다).
        async with await anyio.open_file(dest, "wb") as out:
            while chunk := await file.read(_UPLOAD_CHUNK):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(413, f"업로드 상한({settings.max_upload_mb}MB)을 초과했습니다")
                await out.write(chunk)
            await out.flush()
            await anyio.to_thread.run_sync(os.fsync, out.fileno())
        if size == 0:
            raise HTTPException(400, "빈 파일입니다")
        with dest.open("rb") as f:
            if f.read(5) != b"%PDF-":
                raise HTTPException(400, "PDF 형식이 아닙니다")
        try:
            await anyio.to_thread.run_sync(probe_pdf, dest, settings.max_pages)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except pdf_worker.PdfWorkerBusy as e:
            # 검증 워커가 모두 다른 업로드를 검사 중 — 파일 문제가 아니라 일시적 과부하다
            raise HTTPException(
                503, str(e), headers={"Retry-After": str(_PROBE_BUSY_RETRY_AFTER_S)},
            ) from e
        except pdf_worker.PdfWorkerUnavailable as e:
            # 워커가 빈 작업도 못 끝낸다 — 서버 설정 문제(재시도로 낫지 않는다, Retry-After 없음)
            raise HTTPException(500, str(e)) from e
        try:
            # submit이 기록하고 공개한 작업을 연결 종료 때문에 다시 지우지 않는다.
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(st.worker.submit, job)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(503, "작업을 접수할 수 없습니다") from exc
    except OSError as exc:
        raise HTTPException(507, "PDF 또는 작업 정보를 저장하지 못했습니다") from exc
    finally:
        if not job.submitted and not job.registration_pending:
            shutil.rmtree(job.dir, ignore_errors=True)

    return {"job_id": job.id, "status": job.status}


_JOB_LIST_LIMIT_MAX = 500
_JOB_SEARCH_MAX_CHARS = 200


@router.get("/jobs")
def list_jobs(
    request: Request, limit: int = 50, before: str | None = None, q: str = "",
) -> dict:
    """최신순 잡 목록. 기본은 예전과 같은 최신 50건이다.

    선택 쿼리: limit(1–500), before=<잡 ID>(그 잡 다음부터 — '더 보기' 커서), q(파일 이름에
    든 글자 — 대소문자·한글 조합 방식 무시, 공백뿐이면 없는 것과 같다).
    추가 필드: has_more(뒤에 더 있는가), total(전체 잡 수, q가 있으면 맞는 잡 수). 커서 잡이
    없으면 422."""
    if not 1 <= limit <= _JOB_LIST_LIMIT_MAX:
        raise HTTPException(422, f"limit은 1–{_JOB_LIST_LIMIT_MAX} 범위여야 합니다")
    q = unicodedata.normalize("NFC", q).strip()
    if len(q) > _JOB_SEARCH_MAX_CHARS:
        raise HTTPException(422, f"검색어는 {_JOB_SEARCH_MAX_CHARS}자까지 입력할 수 있습니다")
    # 목록은 잡별 페이지/이미지 URL 전수 스캔이 필요 없다(프런트는 단건 조회에서 쓴다).
    # 폴링마다 잡×디렉터리 전체를 훑던 비용을 없앤다 — 응답 키는 그대로 유지된다.
    store = _state(request).store
    try:
        jobs, has_more, total = store.page(limit, before, q)
    except KeyError:
        raise HTTPException(
            422, "before에 해당하는 잡이 없습니다 — 목록을 처음부터 다시 조회하세요",
        ) from None
    positions = store.queue_positions() if any(j.status == "queued" for j in jobs) else {}
    translating = _translating_jobs(_state(request))
    return {
        "jobs": [
            j.to_dict(queue_position=positions.get(j.id), include_files=False,
                      translating=j.id in translating)
            for j in jobs
        ],
        "has_more": has_more,
        "total": total,
    }


@router.get("/jobs/{job_id}")
def get_job(request: Request, job_id: str) -> dict:
    st = _state(request)
    job = _get_job(request, job_id)
    return job.to_dict(
        queue_position=st.store.queue_position(job), translating=job_id in _translating_jobs(st),
    )


def _translating_jobs(st) -> set[str]:
    """지금 번역이 도는 잡들 — 번역이 읽는 원문을 다시 시도가 바꾸지 않게 한다."""
    with st.translate_lock:
        return {job_id for job_id, _lang in st.translate_tasks}


# 앞선 실행의 뒷정리는 보통 1초 안에 끝난다. 멈춘 채 응답을 붙들지 않게 상한을 둔다.
_RETRY_RELEASE_WAIT_S = 10.0


@router.post("/jobs/{job_id}/retry", status_code=202)
def retry_job(request: Request, job_id: str) -> dict:
    """실패·취소한 변환은 멈춘 곳부터, 완료된 변환은 실패한 페이지만 다시 시도한다.

    업로드와 같은 접수 제한을 거쳐 대기열 맨 뒤에 넣고 GET과 같은 JSON을 돌려준다. 다시 시도할
    수 없는 상태(대기·실행 중, 실패한 페이지 없음, 번역 중)면 409다."""
    st = _state(request)
    job = _get_job(request, job_id)

    def _require_retryable() -> None:
        if job.id in {jid for jid, _lang in st.translate_tasks}:
            raise HTTPException(409, "번역이 끝난 뒤 다시 시도할 수 있습니다")
        if not job.retryable():
            raise HTTPException(409, "지금은 다시 시도할 수 없는 작업입니다")

    with st.translate_lock:
        _require_retryable()
    admission = _JobAdmission(st)
    try:
        admission.acquire(_client_key(request))
        busy = HTTPException(
            503, "앞선 실행을 정리하는 중입니다 — 잠시 후 다시 시도하세요",
            headers={"Retry-After": "5"},
        )
        if not st.worker.wait_released(job_id, _RETRY_RELEASE_WAIT_S):
            raise busy
        # 번역 시작도 이 락 안에서 잡의 상태를 본다 — 둘 중 하나만 접수된다
        with st.translate_lock:
            if _sse_should_stop(request):
                raise HTTPException(503, "서버가 종료 중입니다")
            _require_retryable()
            try:
                return st.worker.resubmit(job)
            except KeyError as exc:
                raise HTTPException(404, "잡을 찾을 수 없습니다") from exc
            except ValueError as exc:
                raise HTTPException(409, "지금은 다시 시도할 수 없는 작업입니다") from exc
            except RuntimeError as exc:
                raise busy from exc
            except OSError as exc:
                raise HTTPException(507, "작업 정보를 저장하지 못했습니다") from exc
    finally:
        admission.release()


def _sse_format(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _sse_poll(q: queue.Queue):
    try:
        return q.get(timeout=1.0)
    except queue.Empty:
        return None


# 구독자 상한(jobs.EventBroker)에 닿았을 때 — 재시도 대상(503 + Retry-After)이다.
# EventSource는 200이 아닌 응답이면 재연결하지 않으므로 프런트는 폴링으로 넘어간다.
_SSE_BUSY_RETRY_AFTER_S = 5
_SSE_BUSY_RETRY = f"retry: {_SSE_BUSY_RETRY_AFTER_S * 1000}\n\n"


def _require_sse_room(broker, channel: str) -> None:
    if not broker.has_room(channel):
        raise HTTPException(
            503,
            "실시간 스트림 연결이 너무 많습니다 — 잠시 후 다시 시도하세요",
            headers={"Retry-After": str(_SSE_BUSY_RETRY_AFTER_S)},
        )


def _sse_should_stop(request: Request) -> bool:
    """SSE 루프를 끝낼 때인가 — 서버 정상 종료가 시작됐으면 참(main.ShutdownSignal).

    uvicorn은 열린 연결이 모두 닫힐 때까지 종료를 기다리므로 스트림이 스스로 끝나야
    한다. 폴(≤1s)마다 확인하니 종료 신호 뒤 1초 안에 닫힌다. 클라이언트는 retry로
    재연결한다."""
    flag = getattr(request.app.state, "shutdown", None)
    return bool(getattr(flag, "requested", False))


@router.get("/jobs/{job_id}/events")
async def job_events(request: Request, job_id: str) -> StreamingResponse:
    job = _get_job(request, job_id)
    broker = _state(request).broker
    store = _state(request).store
    _require_sse_room(broker, job_id)

    async def gen():
        # 구독 등록과 이전 토큰 스냅샷을 원자적으로 수행 — 업로드 응답과
        # EventSource 연결 사이, 또는 자동 재연결 동안 생성된 출력도 복구한다.
        try:
            q, replay, replay_truncated = broker.subscribe_with_replay(job_id)
        except SubscriberLimitError:
            # 위 판정 뒤 경합으로 상한에 닿았다 — 이벤트 없이 닫고 재연결을 늦춘다.
            yield _SSE_BUSY_RETRY
            return
        try:
            yield "retry: 3000\n\n"
            if job.hidden:
                yield _sse_format("error", {"message": "삭제된 작업입니다", "deleted": True})
                return
            # 접속 시 스냅샷
            if job.status == "done":
                yield _sse_format("done", {
                    "markdown_url": f"/api/jobs/{job_id}/markdown",
                    "archive_url": f"/api/jobs/{job_id}/archive",
                    "original_archive_url": f"/api/jobs/{job_id}/archive?scope=original",
                })
                return
            if job.status in ("error", "canceled"):
                yield _sse_format("error", {
                    "message": job.error or "오류",
                    "canceled": job.status == "canceled",
                })
                return
            yield _sse_format("progress", {**job.progress, "status": job.status})
            if replay:
                yield _sse_format("replay", {
                    "text": replay,
                    "truncated": replay_truncated,
                    "current_page": job.progress.get("current_page", 0),
                    "total_pages": job.progress.get("total_pages", 0),
                })

            idle = 0
            while True:
                if _sse_should_stop(request) or await request.is_disconnected():
                    return
                item = await anyio.to_thread.run_sync(
                    functools.partial(_sse_poll, q), limiter=_SSE_LIMITER,
                )
                if job.hidden:
                    yield _sse_format("error", {"message": "삭제된 작업입니다", "deleted": True})
                    return
                # 이 연결이 느려 브로커가 token을 버렸다면 누적 원문으로 되살린다.
                # 조용히 넘기면 <PAGE> 마커나 <|det|> 절반이 사라져 라이브 뷰의
                # 페이지 귀속이 이후 내내 어긋난다.
                if getattr(q, "token_dropped", False):
                    text, truncated = broker.resync(job_id, q)
                    if text:
                        yield _sse_format("replay", {
                            "text": text,
                            "truncated": truncated,
                            "current_page": job.progress.get("current_page", 0),
                            "total_pages": job.progress.get("total_pages", 0),
                        })
                    # 방금 꺼낸 token은 히스토리에 이미 들어 있다(publish가 같은
                    # 락에서 히스토리 먼저 갱신) — 다시 보내면 replay와 중복된다.
                    # reset도 마찬가지다(resync가 큐 안의 reset을 버리는 규칙과 같다):
                    # truncate가 publish보다 먼저 같은 락에서 일어나 replay는 이미 절단된
                    # 상태다. 늦게 보내면 방금 받은 재처리 페이지 마커를 클라이언트가
                    # 다시 잘라, 잡이 끝날 때까지 라이브 뷰 페이지 귀속이 한 칸씩 밀린다.
                    if item is not None and item[0] in ("token", "reset"):
                        continue
                if item is None:
                    # 방어: 종료 이벤트 없이 잡이 사라졌으면(삭제 경합) 스트림을 닫는다 —
                    # ping만 계속 받는 고아 구독이 폴 스레드를 점유하지 않게.
                    if store.get(job_id) is None:
                        return
                    idle += 1
                    if idle >= 15:
                        idle = 0
                        yield ": ping\n\n"
                    continue
                idle = 0
                event, data = item
                yield _sse_format(event, data)
                if event in ("done", "error"):
                    return
        finally:
            broker.unsubscribe(job_id, q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


def _job_page_separator(job, settings) -> str:
    """이 잡의 result.md를 조립한 페이지 구분자 — 잡에 고정된 값, 없으면 현재 설정.

    예전에는 모든 읽기 경로가 현재 PAGE_SEPARATOR를 써서, 값을 바꾸면 기존 잡의
    /html이 문서 전체를 한 페이지로 렌더하고 Q&A가 '페이지 3은 1-1 범위를 벗어났습니다'
    또는 엉뚱한 페이지를 근거로 답했다."""
    return getattr(job, "page_separator", None) or settings.page_separator


def _read_markdown(job) -> tuple[str, bool]:
    md_path = artifacts.markdown(job.dir)
    text = read_markdown_text(md_path) if md_path.is_file() else ""
    return text, job.status != "done"


def _load_figure_boxes(job) -> dict | None:
    """벤더 P13 → merge가 통합한 images/boxes.json (없으면 풀폭 폴백)."""
    p = artifacts.figure_boxes(job.dir)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


@router.get("/jobs/{job_id}/markdown")
@_steady_result
def job_markdown(request: Request, job_id: str, lang: str | None = None) -> PlainTextResponse:
    job = _get_result(request, job_id, lang)
    if lang is not None:
        _check_lang(lang)
        text = _translated_markdown_or_404(job, lang)
        return PlainTextResponse(text, media_type="text/markdown; charset=utf-8")
    text, partial = _read_markdown(job)
    headers = {"X-Partial": "true"} if partial else {}
    return PlainTextResponse(text, media_type="text/markdown; charset=utf-8", headers=headers)


def _render_pages(job, lang, text, separator):
    try:
        return read_pages(artifacts.markdown(output_dir(job, lang), lang), text, separator)
    except PageIndexError as exc:
        if job.status != "done":
            return [text]  # a newer partial chunk can be published between reads
        raise HTTPException(409, str(exc)) from exc


def _page_failures(directory: Path) -> set[int]:
    try:
        return artifacts.render_failures(directory)
    except artifacts.RenderFailureRecordError as exc:
        raise HTTPException(409, str(exc)) from exc


_RENDER_RECORD_WARNING = "페이지 렌더 기록을 확인할 수 없어 본문만 표시합니다."


@router.get("/jobs/{job_id}/html")
@_steady_result
def job_html(request: Request, job_id: str, lang: str | None = None) -> HTMLResponse:
    job = _get_result(request, job_id, lang)
    base = f"/api/jobs/{job_id}/files"
    sep = _job_page_separator(job, _state(request).settings)
    text, partial = (_translated_markdown_or_404(job, lang), False) if lang else _read_markdown(job)
    html = render_document_html(
        text, base, figure_boxes=_load_figure_boxes(job), page_separator=sep,
        pages=_render_pages(job, lang, text, sep),
    )
    if artifacts.display_failures(artifacts.pages_dir(job.dir)) is None:
        html = f'<p role="status">{_RENDER_RECORD_WARNING}</p>' + html
    headers = {"X-Partial": "true"} if partial else {}
    return HTMLResponse(html, headers=headers)


# ── 폰트 메타 지연 백필 ─────────────────────────────────────────────────────
# 실측은 export 풀의 PDF 워커에서 돈다(pdf_fonts.enrich_layout_fonts → pdf_worker.run_page).
# 그 풀은 번역·대조 PDF 빌드가 빌드 내내(상한 PDF_EXPORT_BUILD_TIMEOUT_S, 기본 900초) 워커를
# 쥐고, 빈 워커를 기다리는 쪽에는 상한이 없다. 요청 스레드가 직접 백필하면 빌드가 도는 동안
# 아직 백필하지 않은 잡의 /viewer/pages·/alignment·/outline·/layout·/page/{n}·document.html이
# 그 빌드가 끝날 때까지 멈췄고, 같은 잡의 동시 요청은 저마다 전 문서 백필을 따로 돌았다(감사
# api-1). 그래서 백필은 산출물(layout[.lang].json)마다 하나뿐인 백그라운드 스레드가 맡고,
# 요청은 그 백필이 **시작된 뒤** 아래 유예 안에서만 결과를 기다린다. 빈 풀이면 보통 문서는
# 그 안에 끝나(M4 Max process 모드 실측: 25쪽 0.25초) 지금처럼 실측 메타로 답하고, 풀이 막혀
# 있으면 지금 layout(폴백 휴리스틱)으로 답한다. 유예가 지난 백필에 붙는 요청은 기다리지
# 않는다. 백필이 끝나 파일이 바뀌면 다음 요청(ETag 재검증 포함)이 새 값을 읽는다.
_FONT_BACKFILL_GRACE_S = 2.0
# 유예를 기다리는 요청 수. 동기 라우트는 기다리는 동안 공용 스레드풀(기본 40)의 스레드를 쥐므로,
# 옛 잡 하나에 요청이 몰리면 유예 내내 /api/health까지 멈췄다. 넘친 요청은 유예 없이 지금
# layout으로 답한다. 내보내기 자리(derived.hold_request_place)와 나눠 쓰지 않는다 — 리더를 연
# 것만으로 내보내기가 503을 받지 않게.
_FONT_GRACE_WAITERS = 8
_FONT_GRACE_SLOTS = threading.BoundedSemaphore(_FONT_GRACE_WAITERS)


class _FontBackfill:
    """산출물 하나의 진행 중 백필 — 같은 산출물을 읽은 요청들이 함께 기다린다."""

    __slots__ = ("done", "started")

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.done = threading.Event()


_FONT_BACKFILLS: dict[str, _FontBackfill] = {}
_FONT_BACKFILL_GUARD = threading.Lock()


def _has_stale_font_pages(pages: list, version: int) -> bool:
    """fonts_v 스탬프가 version보다 낮은 페이지가 있는가 — 없거나 숫자가 아닌 스탬프도
    낮다고 본다(예전에는 int()가 던져 레이아웃 라우트가 500이 됐다)."""
    for page in pages:
        if not isinstance(page, dict):
            continue
        try:
            stamp = int(page.get("fonts_v") or 0)
        except (TypeError, ValueError):
            stamp = 0
        if stamp < version:
            return True
    return False


def _backfill_layout_fonts(
    job, pages: list, lang: str | None = None, st=None, *, wait: bool = True,
) -> None:
    """기존 잡 지연 백필: 페이지의 fonts_v 스탬프가 ENRICH_VERSION보다 낮고 source.pdf가
    있으면, 텍스트 레이어의 실측 폰트 메타(fs·굵기·글꼴 계열·정렬·세로쓰기)를 주입해
    원자적으로 저장한다. 재변환 없이 이미 변환된 잡도 개선된다. 실패는 절대 500을 내지 않는다.

    lang을 주면 파생 산출물 layout.{lang}.json에 같은 백필을 적용하고 그 경로에 쓴다 —
    번역본 블록은 원본을 깊은 복사해 bbox가 동일하므로 주입 값도 동일하다. 이 경로가
    없으면 ENRICH_VERSION 상향 시 원본 뷰만 갱신되고 번역 뷰는 구버전 폰트 메타로
    고정된다(원문/번역 화면이 서로 다른 조판을 보게 된다).

    백필은 백그라운드에서 돈다(위 설명). 유예 안에 끝나면 pages를 저장된 내용으로 제자리
    교체하고, 아니거나 이미 여러 요청이 기다리는 중이면 그대로 둔다. wait=False면 백필만
    시작하고 기다리지 않는다(폰트 메타가 필요 없는 호출부 — /page/{n}의 페이지 번호)."""
    if not artifacts.source_pdf(job.dir).exists():
        return
    try:
        from .pipeline.pdf_fonts import ENRICH_VERSION
    except Exception:  # noqa: BLE001 — 실측을 못 쓰면 폴백 휴리스틱으로 표시한다
        return
    # 버전 스탬프 기반: enrichment 스키마가 갱신되면(예: 세로쓰기 감지 추가)
    # 기존 잡도 1회 재백필된다. 스탬프가 최신이면 매 요청 재스캔하지 않는다.
    if not _has_stale_font_pages(pages, ENRICH_VERSION):
        return
    target = artifacts.layout(output_dir(job, lang), lang)
    task = _start_font_backfill(job, lang, st, target)
    if task is None or not wait:
        return
    remaining = task.started + _FONT_BACKFILL_GRACE_S - time.monotonic()
    if remaining <= 0 or not _FONT_GRACE_SLOTS.acquire(blocking=False):
        return  # 백필은 뒤에서 계속된다 — 이번 응답은 지금 layout(폴백 휴리스틱)
    try:
        if not task.done.wait(remaining):
            return
    finally:
        _FONT_GRACE_SLOTS.release()
    try:
        fresh = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(fresh, list) and artifacts.layout_has_text_blocks(fresh):
        pages[:] = fresh


def _start_font_backfill(job, lang: str | None, st, target: Path) -> _FontBackfill | None:
    """target의 백필을 시작하거나, 이미 도는 백필을 돌려준다(산출물마다 하나)."""
    key = str(target)
    with _FONT_BACKFILL_GUARD:
        task = _FONT_BACKFILLS.get(key)
        if task is not None:
            return task
        task = _FONT_BACKFILLS[key] = _FontBackfill()
    try:
        thread = threading.Thread(
            target=_run_font_backfill, args=(task, key, job, lang, st, target),
            name=f"font-backfill-{job.id}-{lang or 'src'}", daemon=True,
        )
        if st is None:
            thread.start()
        else:
            st.writers.start(thread)
    except Exception:  # noqa: BLE001 — 스레드를 못 띄우면 이번 응답은 백필 없이 낸다
        logger.warning("폰트 백필 시작 실패: %s", target, exc_info=True)
        _finish_font_backfill(task, key)
        return None
    return task


def _finish_font_backfill(task: _FontBackfill, key: str) -> None:
    with _FONT_BACKFILL_GUARD:
        if _FONT_BACKFILLS.get(key) is task:
            del _FONT_BACKFILLS[key]
    task.done.set()


def _run_font_backfill(
    task: _FontBackfill, key: str, job, lang: str | None, st, target: Path,
) -> None:
    try:
        _font_backfill_once(job, lang, st, target)
    except Exception:  # noqa: BLE001 — 백필 실패는 렌더를 막지 않는다(폴백 휴리스틱으로 표시)
        logger.debug("폰트 백필 실패: %s", target, exc_info=True)
    finally:
        _finish_font_backfill(task, key)


def _font_backfill_once(job, lang: str | None, st, target: Path) -> None:
    """(백그라운드) target을 다시 읽어 실측 폰트 메타를 주입하고, 그 사이 아무도 파일을
    바꾸지 않았을 때만 원자적으로 교체한다."""
    from .pipeline.pdf_fonts import ENRICH_VERSION, enrich_layout_fonts

    try:
        with target.open("rb") as handle:
            seen = os.fstat(handle.fileno())
            pages = json.loads(handle.read().decode("utf-8"))
    except (OSError, ValueError):
        return
    # 요청은 낡은 사본을 읽었을 수 있다 — 앞선 백필이 이미 끝냈으면 할 일이 없다. 같은 결과를
    # 다시 쓰면 inode·mtime만 바뀌어 내보내기 PDF 캐시를 또 무효화하고 예열을 띄운다.
    if not isinstance(pages, list) or not _has_stale_font_pages(pages, ENRICH_VERSION):
        return
    # 텍스트 실측은 PDF 워커에서 돈다 — OCR 풀이 아니라 export 풀(OCR 잡의 렌더·분석이 이
    # 백필 뒤에 줄서지 않게). 빈 워커가 날 때까지는 요청 밖인 여기서 기다린다.
    with pdf_worker.pool_scope(pdf_worker.POOL_EXPORT):
        if not enrich_layout_fonts(artifacts.source_pdf(job.dir), pages):
            return
    # 종료 중에는 쓰지 않는다 — 풀이 닫히거나 워커가 죽으면 enrich_layout_fonts는 남은
    # 페이지를 실측 없이 스탬프만 해 돌려준다. 그것을 저장하면 그 잡은 다음 ENRICH_VERSION
    # 상향 전까지 실측 메타를 얻지 못한다(main.py lifespan은 풀을 닫기 전에 표식을 세운다).
    if getattr(getattr(st, "shutdown", None), "requested", False):
        return
    # 요청별 고유 tmp — 병합 워커의 .layout.json.tmp와도 이름이 겹치지 않는다.
    tmp = artifacts.layout_tmp(target.parent)
    try:
        tmp.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
        # 기다리는 사이 다른 쓰기(재번역·재병합)가 산출물을 바꿨으면 낡은 입력의 결과로 덮지
        # 않는다 — 새 산출물은 그것을 읽는 다음 요청이 다시 백필한다.
        with _job_render_guard(job.id, request=False):
            if job.delete_requested or getattr(getattr(st, "shutdown", None), "requested", False):
                return
            if not job.has_result:
                return  # 다시 변환하는 중이다 — 새 결과를 옛 사본으로 덮지 않는다
            with job.result_switch.steady():  # 확인과 교체 사이에 새 페이지가 들어오지 않게
                current = target.stat()
                if (current.st_ino, current.st_size, current.st_mtime_ns) != (
                    seen.st_ino, seen.st_size, seen.st_mtime_ns
                ):
                    return
                os.replace(tmp, target)
    except OSError:
        return  # 잡이 지워졌다 — 쓸 곳이 없다
    finally:
        tmp.unlink(missing_ok=True)
    # 방금 layout[.lang].json의 mtime이 올라가 export.{lang}.pdf 캐시가
    # 무효해졌다. 그 무효화 자체는 옳다(내보내기의 입력이 실제로 바뀌었다)
    # — 다만 다음 다운로드 클릭이 그 빌드를 통째로 기다리게 두지 않는다.
    # 예열은 빌드의 두 입력(layout.json·layout.{lang}.json)이 **모두** 최신일 때만 한다:
    # 한쪽이 낡은 채 만든 PDF는 그쪽 백필이 곧 무효화해 같은 PDF를 두 번 만들었다. 그래서
    # 원본 백필이 끝난 때도(lang=None) 번역된 언어마다 예열한다(migration-1).
    if st is not None:
        langs = [lang] if lang is not None else [
            code for code in SUPPORTED_LANGS if artifacts.layout(
                output_dir(publication.pin(job, code), code), code,
            ).is_file()
        ]
        for code in langs:
            published = publication.pin(job, code, st.writers)
            if _layout_fonts_stale(job, None) is False and _layout_fonts_stale(published, code) is False:
                _warm_export_pdf(st, published, code)


def _layout_fonts_stale(job, lang: str | None) -> bool | None:
    """layout[.lang].json의 폰트 메타가 ENRICH_VERSION보다 낮은가 — 읽을 수 없으면 None."""
    from .pipeline.pdf_fonts import ENRICH_VERSION

    try:
        pages = json.loads(artifacts.layout(output_dir(job, lang), lang).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(pages, list):
        return None
    return _has_stale_font_pages(pages, ENRICH_VERSION)


def _await_export_layout_fonts(job, lang: str | None, st, settings) -> None:
    """번역 PDF를 만들기 전에 두 입력(layout.json·layout.{lang}.json)의 폰트 백필을 끝낸다.

    빌드는 입력 지문(inode·크기·mtime)을 빌드 표식에 남긴다. 낡은 레이아웃으로 빌드한 뒤
    리더의 지연 백필이 layout을 교체하면 표식이 어긋나 번역 PDF 전체를 다시 만들었다 —
    업그레이드 직후 옛 잡마다 첫 내보내기가 두 번 빌드됐다(migration-1). 캐시가 이미 최신이면
    아무것도 하지 않고(파일을 파싱하지 않는다), 아니면 낡은 레이아웃의 백필을 시작해(이미 도는
    백필에는 붙는다) 내보내기 대기 상한(PDF_EXPORT_QUEUE_TIMEOUT_S) 안에서 기다린다. 그 안에
    못 끝나면 예전처럼 지금 layout으로 빌드한다(백필이 끝나면 다시 예열된다)."""
    if lang is None or not artifacts.source_pdf(job.dir).exists():
        return
    try:
        font_id = derived._pdf_export_font_id(settings)
        if derived._translated_pdf_cache(job, lang, font_id)[0]:
            return
    except Exception:  # noqa: BLE001 — 판정 실패는 백필 대기만 건너뛴다(빌드가 다시 판정)
        return
    deadline = time.monotonic() + derived._export_queue_timeout()
    tasks = [
        task
        for which in (None, lang)
        if _layout_fonts_stale(job, which)
        and (task := _start_font_backfill(job, which, st, artifacts.layout(output_dir(job, which), which)))
    ]
    if not tasks:
        return
    with derived.export_wait_budget():
        derived.hold_request_place()
        for task in tasks:
            task.done.wait(max(0.0, deadline - time.monotonic()))


# 좌표 텍스트 블록이 하나도 없는 layout(그림 전용 엔진의 옛 잡·전면 스캔)의 404 문구
_NO_TEXT_LAYOUT = (
    "이 잡에는 좌표 텍스트 레이아웃이 없습니다 (그림 전용 엔진·스캔 문서) — "
    "텍스트 보기(/html)를 사용하세요"
)


def _load_layout_pages(
    job, lang: str | None = None, st=None, *, wait_fonts: bool = True,
) -> list:
    """lang=None이면 원본 layout.json, lang이면 번역본 layout.{lang}.json을 로드.

    텍스트 블록이 없는 layout(image 블록뿐 — figure_only 엔진의 옛 잡, 전면 스캔)은
    파일이 없는 것과 같게 404다(artifacts.layout_has_text_blocks — has_layout·내보내기와
    같은 기준). 그대로 쓰면 /layout·/alignment·/outline이 OCR 텍스트 없는 캔버스를 낸다.
    st(앱 상태)는 폰트 백필의 종료 확인·내보내기 예열에 쓴다. wait_fonts=False면 백필을
    시작만 하고 기다리지 않는다(_backfill_layout_fonts)."""
    if lang is not None:
        p = artifacts.layout(output_dir(job, lang), lang)
        missing = "한국어 번역본이 없습니다 — 먼저 번역을 실행하세요"
    else:
        p = artifacts.layout(job.dir)
        missing = "레이아웃 데이터가 없습니다"
    if not p.is_file():
        raise HTTPException(404, missing)
    try:
        pages = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(pages, list)
    except Exception as e:
        raise HTTPException(500, "레이아웃 데이터를 읽을 수 없습니다") from e
    if not artifacts.layout_has_text_blocks(pages):
        raise HTTPException(404, _NO_TEXT_LAYOUT)
    # 번역본 페이지는 번역 시점의 fonts_v 스탬프를 복사해 온다 — 보통은 최신이라
    # no-op이지만, 번역 뒤 ENRICH_VERSION이 오르면 번역본만 구버전으로 남는다.
    # 각 산출물을 자기 경로에 백필해 원문/번역 뷰가 같은 폰트 메타를 쓰게 한다.
    _backfill_layout_fonts(job, pages, lang, st, wait=wait_fonts)
    return pages


# ── 파생 산출물 보장(derived) 어댑터 ──────────────────────────────────────
# 빌더를 이 모듈 전역에서 읽어 넘긴다 — 라우트 계층이 어떤 구현으로 내보내는지의
# 단일 진입점이자, 회귀 테스트가 느린 빌드를 가로채는 이음매(seam)다.
def _ensure_translated_pdf(job, lang: str, settings, st=None) -> tuple[Path, dict]:
    _await_export_layout_fonts(job, lang, st, settings)
    return derived._ensure_translated_pdf(job, lang, settings, build=build_translated_pdf)


def _ensure_dual_pdf(job, lang: str, translated_pdf: Path) -> Path:
    return derived._ensure_dual_pdf(job, lang, translated_pdf, build=build_dual_pdf)


def _ensure_facsimile_pages(
    job, page_numbers: list[int], lang: str | None, settings, st=None, *, retry_page: int | None = None,
) -> Path:
    _await_export_layout_fonts(job, lang, st, settings)
    return derived._ensure_facsimile_pages(
        job, page_numbers, lang, settings,
        render=render_pdf_pages, build=build_translated_pdf, retry_page=retry_page,
    )


def _try_facsimile_pages(
    job, pages: list, lang: str | None, settings, st=None,
) -> Path | None:
    _await_export_layout_fonts(job, lang, st, settings)
    return derived._try_facsimile_pages(
        job, pages, lang, settings,
        render=render_pdf_pages, build=build_translated_pdf,
    )


def _warm_export_pdf(st, job, lang: str) -> bool:
    """내보내기 PDF 캐시를 백그라운드에서 미리 만들어 둔다.

    캐시가 비는 순간(번역 완료·폰트 백필로 레이아웃 mtime 상승)마다 부른다.
    실패는 조용히 넘어간다 — 사용자의 클릭이 같은 경로로 다시 시도한다. 빌드 자리가 없으면
    줄을 섰다가 자리가 나면 돈다.
    좌표 텍스트 레이아웃이 없는 잡(/pdf가 409)은 예열하지 않는다 — 빌더가 매번 실패해
    번역이 끝날 때마다 'PDF 예열 실패' 경고와 traceback만 남겼다.
    """
    if not (
        artifacts.has_usable_layout(job.dir) and artifacts.has_usable_layout(output_dir(job, lang), lang)
    ):
        return False
    if job.delete_requested or st.shutdown.requested:
        return False
    # The last completed backfill will request the warmup. Starting a build
    # with either stale input would immediately invalidate the resulting PDF.
    stale = [which for which in (None, lang) if _layout_fonts_stale(job, which)]
    if stale:
        for which in stale:
            _start_font_backfill(job, which, st, artifacts.layout(output_dir(job, which), which))
        return False
    try:
        return derived.warm_translated_pdf_async(
            job, lang, st.settings, build=build_translated_pdf, writers=st.writers,
            stopping=lambda: st.shutdown.requested,
        )
    except Exception:  # noqa: BLE001 — 예열은 어떤 경우에도 본 요청을 깨지 않는다
        logger.warning("PDF 예열 시작 실패: %s/%s", job.id, lang, exc_info=True)
        return False


def _busy_as_503(e: PdfExportBusyError) -> HTTPException:
    """내보내기 대기열 포화는 잡 상태 문제(4xx)도 서버 결함(500)도 아니다 —
    재시도하면 성공할 수 있는 일시적 과부하이므로 503 + Retry-After로 알린다."""
    return HTTPException(503, str(e), headers={"Retry-After": str(e.retry_after)})


def _cached_page_numbers(job, lang: str | None, st=None) -> list[int]:
    """페이지 번호만 필요한 호출부(/page/{n})용 캐시.

    예전에는 페이지 이미지 요청마다 layout.json 전체를 재파싱했다. 파일 크기·mtime을
    키에 넣어 산출물이 갱신되면 자동으로 다시 읽는다. 페이지 번호는 폰트 메타와 무관하다 —
    낡은 산출물이면 폰트 백필만 시작하고 기다리지 않는다."""
    path = artifacts.layout(output_dir(job, lang), lang)
    try:
        stat = path.stat()
    except OSError:
        raise HTTPException(404, "레이아웃 데이터가 없습니다") from None
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _LAYOUT_PAGE_NUMBERS_GUARD:
        cached = _LAYOUT_PAGE_NUMBERS.get(key)
    if cached is not None:
        return list(cached)
    numbers = tuple(_page_numbers(_load_layout_pages(job, lang, st, wait_fonts=False)))
    with _LAYOUT_PAGE_NUMBERS_GUARD:
        if len(_LAYOUT_PAGE_NUMBERS) >= _LAYOUT_PAGE_NUMBERS_MAX:
            _LAYOUT_PAGE_NUMBERS.clear()
        _LAYOUT_PAGE_NUMBERS[key] = numbers
    return list(numbers)


@router.get("/jobs/{job_id}/layout.html")
def job_layout_download(
    request: Request,
    job_id: str,
    lang: str | None = None,
) -> RedirectResponse:
    """구버전 레이아웃 HTML URL을 정식 document.html 내보내기로 통합한다."""
    _get_job(request, job_id)
    suffix = ""
    if lang is not None:
        _check_lang(lang)
        suffix = f"?lang={lang}"
    return RedirectResponse(
        url=f"/api/jobs/{job_id}/document.html{suffix}",
        status_code=307,
    )


# 내려받은 HTML에 원래 있어야 할 이미지가 빠졌다는 표시 — 파일 맨 위의 안내와 함께 나간다.
_HTML_FALLBACK = {"X-Html-Fallback": "1"}


@router.get("/jobs/{job_id}/document.html")
@_steady_result
def job_document_download(request: Request, job_id: str, lang: str | None = None) -> HTMLResponse:
    """주 HTML 내보내기.

    완료된 좌표 레이아웃 잡은 PDF와 동일한 facsimile HTML을 내보낸다. 레이아웃이
    없는 잡(텍스트 좌표가 없는 옛 잡 포함)이나 부분 결과만 기존 읽기용 semantic HTML로 폴백한다.
    크기 상한이나 렌더 실패로 이미지를 뺐으면 X-Html-Fallback: 1을 붙인다.
    """
    from urllib.parse import quote

    job = _get_result(request, job_id, lang)
    st = _state(request)
    if lang is not None:
        _check_lang(lang)
        text = _translated_markdown_or_404(job, lang)
    else:
        text, _partial = _read_markdown(job)  # 미완료 잡도 부분 결과 내보내기 허용(/markdown과 동일)
    # 파일 존재가 아니라 '텍스트 블록이 있는가'로 고른다 — image 블록뿐인 옛 figure_only
    # 잡이 OCR 텍스트 없는 facsimile로 나가지 않고 읽기용 semantic HTML로 폴백한다.
    layout_available = job.status == "done" and artifacts.has_usable_layout(output_dir(job, lang), lang)
    if layout_available:
        pages = _load_layout_pages(job, lang, _state(request))
        try:
            pages_dir = _try_facsimile_pages(job, pages, lang, st.settings, st)
        except PdfExportBusyError as e:
            raise _busy_as_503(e) from e
        if pages_dir is not None:
            stem = Path(job.filename).stem or "document"
            notices: list[str] = []
            try:
                with derived.export_wait_budget():
                    if not page_images_fit(pages_dir, pages):
                        # 수십~수백 쪽을 다시 인코딩한다 — PDF 빌드처럼 동시 요청 수를 묶는다
                        derived.hold_request_place()
                    html = render_layout_standalone(
                        pages,
                        job.dir,
                        stem,
                        st.settings.resolve_frontend_dir(),
                        lang=lang,
                        pages_dir=pages_dir,
                        facsimile=True,
                        notices=notices,
                    )
            except PdfExportBusyError as e:
                raise _busy_as_503(e) from e
            suffix = f".{lang}" if lang else ""
            fname = f"{stem}{suffix}.html"
            return HTMLResponse(html, headers={
                "Content-Disposition":
                    f"attachment; filename=\"document{suffix}.html\"; "
                    f"filename*=UTF-8''{quote(fname)}",
                **(_HTML_FALLBACK if notices else {}),
            })
    inner = render_document_html(
        text, f"/api/jobs/{job_id}/files",
        figure_boxes=_load_figure_boxes(job),
        page_separator=_job_page_separator(job, st.settings),
        pages=_render_pages(job, lang, text, _job_page_separator(job, st.settings)),
    )
    stem = Path(job.filename).stem or "document"
    notices = []
    if layout_available:
        inner = '<p role="status">페이지 이미지를 만들 수 없어 본문을 표시합니다.</p>' + inner
    elif artifacts.display_failures(artifacts.pages_dir(job.dir)) is None:
        inner = f'<p role="status">{_RENDER_RECORD_WARNING}</p>' + inner
    html = render_document_standalone(
        inner, job.dir, stem, st.settings.resolve_frontend_dir(), lang=lang, notices=notices,
    )
    suffix = f".{lang}" if lang else ""
    fname = f"{stem}{suffix}.html"
    return HTMLResponse(html, headers={
        "Content-Disposition":
            f"attachment; filename=\"document{suffix}.html\"; filename*=UTF-8''{quote(fname)}",
        **(_HTML_FALLBACK if layout_available or notices else {}),
    })


@router.get("/jobs/{job_id}/layout")
@_steady_result
def job_layout(request: Request, job_id: str, lang: str | None = None) -> HTMLResponse:
    """PDF facsimile 레이아웃 뷰 — 페이지 기준면 + 검색 가능한 OCR 텍스트 레이어."""
    job = _get_result(request, job_id, lang)
    if lang is not None:
        _check_lang(lang)
    pages = _load_layout_pages(job, lang, _state(request))
    st = _state(request)
    try:
        pages_dir = _try_facsimile_pages(job, pages, lang, st.settings, st)
    except PdfExportBusyError as e:
        raise _busy_as_503(e) from e
    page_src = None
    if pages_dir is not None:
        rel = pages_dir.relative_to(output_dir(job, lang)).as_posix()

        failed = artifacts.display_failures(pages_dir)

        def page_src(page_number):
            path = artifacts.page_image(pages_dir, page_number)
            if failed is None or page_number in failed or not path.is_file():
                return None
            name = path.name
            version = f"?run_id={job.run_id}" if lang and job.run_id else ""
            return f"/api/jobs/{job_id}/files/{rel}/{name}{version}"
    return HTMLResponse(render_layout_html(
        pages,
        f"/api/jobs/{job_id}/files",
        lang=lang,
        page_src=page_src,
        facsimile=page_src is not None,
    ))


@router.get("/jobs/{job_id}/page/{page_number}")
@_steady_result
def job_page_image(
    request: Request,
    job_id: str,
    page_number: int,
    lang: str | None = None,
) -> FileResponse:
    """리더용 최종 페이지 이미지.

    원문은 source 렌더, lang=ko는 번역 PDF 렌더를 반환한다. 프런트가 언어를
    바꿔도 왼쪽 페이지가 계속 영문으로 남던 기존 경로를 대체한다.
    """
    job = _get_result(request, job_id, lang)
    if lang is not None:
        _check_lang(lang)
        _translated_markdown_or_404(job, lang)
    source_pages = artifacts.pages_dir(job.dir)
    has_layout = artifacts.has_usable_layout(output_dir(job, lang), lang)
    failed = _page_failures(source_pages) if lang is None or not has_layout else set()
    if (job.status == "done" and lang is None
            and 1 <= page_number <= int(job.progress.get("total_pages") or 0)
            and (not artifacts.page_image(source_pages, page_number).is_file()
                 or page_number in failed)):
        try:
            retried = derived.retry_source_page(
                job, page_number, _state(request).settings, render=render_pdf_pages,
            )
        except PdfExportBusyError as exc:
            raise _busy_as_503(exc) from exc
        except (OSError, PdfExportError, artifacts.RenderFailureRecordError) as exc:
            raise HTTPException(409, "원본 페이지를 다시 만들지 못했습니다") from exc
        return _JobFileResponse(retried, media_type="image/png")
    if page_number in failed:
        raise HTTPException(409, "원본 페이지 이미지 렌더에 실패했습니다")
    if not has_layout:
        # figure_only 엔진은 번역 텍스트 좌표가 없어 최종 페이지 합성이 불가능하다
        # (옛 잡의 image 블록뿐인 layout도 같다). 기존 원본 페이지를 유지하고 오른쪽
        # semantic 번역문을 계속 제공한다.
        path = artifacts.page_image(artifacts.pages_dir(job.dir), page_number)
        if page_number < 1 or not path.is_file():
            raise HTTPException(404, "페이지 이미지를 찾을 수 없습니다")
        return _JobFileResponse(path, media_type="image/png")
    page_numbers = _cached_page_numbers(job, lang, _state(request))
    if page_number not in set(page_numbers):
        raise HTTPException(404, "페이지를 찾을 수 없습니다")
    settings = _state(request).settings

    def _prepare() -> Path:
        try:
            return _ensure_facsimile_pages(
                job, page_numbers, lang, settings, _state(request), retry_page=page_number,
            )
        except PdfExportBusyError as e:
            raise _busy_as_503(e) from e
        except (PdfExportError, artifacts.RenderFailureRecordError) as e:
            # 내보내기 불가는 서버 결함이 아니라 잡 상태(입력 누락·손상) 문제다 —
            # 500 대신 사용자에게 그대로 보여줄 수 있는 409로 알린다.
            raise HTTPException(409, str(e)) from e

    pages_dir = _prepare()
    path = artifacts.page_image(pages_dir, page_number)
    if page_number in _page_failures(pages_dir) or (
        not path.is_file() and (pages_dir / ".pending.json").is_file()
    ):
        raise HTTPException(409, "페이지 이미지를 렌더하지 못했습니다. 다시 시도해주세요.")
    if not path.is_file() and lang is not None:
        # marker는 그대로인데 PNG만 사라진 상태(외부 정리·부분 유실)에서는 프로세스
        # 내 메모가 "검증됨"으로 굳어 재렌더를 막는다 — 메모를 버리고 한 번만 다시
        # 준비해 즉시 자가 복구한다.
        _forget_facsimile_memo(job.id, lang)
        pages_dir = _prepare()
        path = artifacts.page_image(pages_dir, page_number)
    if not path.is_file():
        raise HTTPException(404, "페이지 이미지를 찾을 수 없습니다")
    return _JobFileResponse(path, media_type="image/png")


def _alignment_bbox(value) -> list[float] | None:
    """Unlimited-OCR의 0..999 bbox를 안전한 클라이언트 좌표로 정규화한다."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        coords = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if not all(v == v and abs(v) != float("inf") for v in coords):
        return None
    x1, y1, x2, y2 = (min(1000.0, max(0.0, v)) for v in coords)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _layout_page(pages: list, page_number: int) -> dict | None:
    for page in pages:
        if isinstance(page, dict) and page.get("page") == page_number:
            return page
    return None


def _alignment_payload(
    source_page: dict,
    target_page: dict,
    page: int,
    lang: str | None,
) -> dict:
    """이미 한 번 로드한 페이지 쌍을 viewer alignment 계약으로 변환한다."""
    source_blocks = source_page.get("blocks")
    target_blocks = target_page.get("blocks")
    if not isinstance(source_blocks, list) or not isinstance(target_blocks, list):
        raise HTTPException(500, "레이아웃 블록 데이터가 올바르지 않습니다")
    if len(source_blocks) != len(target_blocks):
        raise HTTPException(409, "원문과 번역 레이아웃의 블록 대응이 올바르지 않습니다")

    aligned = []
    for index, (source, target) in enumerate(zip(source_blocks, target_blocks)):
        if not isinstance(source, dict) or not isinstance(target, dict):
            continue
        bbox = _alignment_bbox(source.get("bbox"))
        if bbox is None:
            continue
        source_type = str(source.get("type") or "text")
        target_type = str(target.get("type") or "text")
        if source_type != target_type or target.get("bbox") != source.get("bbox"):
            if lang is not None:
                raise HTTPException(
                    409,
                    "원문과 번역 레이아웃의 좌표 대응이 올바르지 않습니다",
                )
            continue
        source_text = str(source.get("content") or "").strip()
        target_text = str(target.get("content") or "").strip()
        if not source_text and not target_text:
            continue
        visibly_translated = (
            lang is not None
            and " ".join(target_text.split()) != " ".join(source_text.split())
        )
        aligned.append({
            "id": f"p{page}-b{index}",
            "index": index,
            "type": source_type,
            "bbox": bbox,
            "source": source_text,
            "target": target_text or source_text,
            "translated": visibly_translated,
        })

    return {
        "page": page,
        "width": source_page.get("width"),
        "height": source_page.get("height"),
        "bbox_space": 1000,
        "lang": lang or "orig",
        "blocks": aligned,
    }


@router.get("/jobs/{job_id}/alignment")
@_steady_result
def job_alignment(
    request: Request,
    job_id: str,
    page: int = 1,
    lang: str | None = None,
) -> dict:
    """원문 PDF bbox와 같은 인덱스의 번역 블록을 리더용으로 연결한다.

    번역 파이프라인은 layout.json을 깊은 복사한 뒤 content만 교체한다. 이 계약을
    요청 시 다시 검증해, 순서가 어긋난 번역을 잘못된 원문 위치에 표시하지 않는다.
    """
    if page < 1:
        raise HTTPException(422, "페이지 번호는 1 이상이어야 합니다")
    job = _get_result(request, job_id, lang)
    if lang is not None:
        _check_lang(lang)

    source_pages = _load_layout_pages(job, st=_state(request))
    source_page = _layout_page(source_pages, page)
    if source_page is None:
        raise HTTPException(404, "페이지를 찾을 수 없습니다")

    target_page = source_page
    if lang is not None:
        target_pages = _load_layout_pages(job, lang, _state(request))
        target_page = _layout_page(target_pages, page)
        if target_page is None:
            raise HTTPException(409, "번역 레이아웃의 페이지 대응이 올바르지 않습니다")

    return _alignment_payload(source_page, target_page, page, lang)


def _viewer_artifact_revision(job, lang: str | None) -> str:
    """뷰어 계약 캐시 키. 내용 전체를 재해시하지 않고 원자적으로 교체되는 산출물의
    파일명·크기·mtime을 묶는다. 강제 재번역/재병합 시 URL 계약이 즉시 바뀐다."""
    paths = [
        # 다시 읽는 동안의 meta는 진행 기록일 뿐이다 — 지금 내주는 결과와 무관하게 계속 바뀐다
        *([] if job.rereading else [artifacts.meta(job.dir)]),
        artifacts.pages_dir(job.dir) / "render_failures.json",
        artifacts.layout(job.dir),
        artifacts.markdown(job.dir),
    ]
    if lang is not None:
        paths.extend([
            artifacts.layout(output_dir(job, lang), lang),
            artifacts.markdown(output_dir(job, lang), lang),
            artifacts.translate_state(job.dir, lang),
            # facsimile marker는 capabilities.translated_page_image의 유일한 근거다.
            # 빠뜨리면 false→true로 바뀌어도 ETag가 그대로라 조건부 요청이 영구히
            # 304(옛 false 본문)를 받아 뷰어가 "번역 이미지 준비 안 됨"에 고착됐다.
            artifacts.facsimile_marker(output_dir(job, lang), lang),
        ])
    parts = [job.status, str(job.progress.get("total_pages"))]
    parts.extend(sorted(p.name for p in artifacts.pages_dir(job.dir).glob("page_*.png")))
    for path in paths:
        # 해시 입력에는 경로가 아니라 잡 디렉터리 기준 상대 이름을 넣는다 —
        # 잡 디렉터리를 옮겨도(데이터 볼륨 마이그레이션) ETag가 흔들리지 않는다.
        name = path.relative_to(job.dir).as_posix()
        try:
            stat = path.stat()
        except OSError:
            parts.append(f"{name}:missing")
        else:
            parts.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]


def _viewer_cache_headers(revision: str) -> dict[str, str]:
    return {
        "Cache-Control": "private, no-cache",
        "ETag": f'"viewer-{revision}"',
        "Vary": "Authorization",
    }


def _etag_matches(request: Request, etag: str) -> bool:
    """If-None-Match 판정 — 콤마 목록·약한 비교(W/)·'*'를 처리한다(RFC 9110 §13.1.2).

    정확한 문자열 비교만 하면 gzip을 거는 리버스 프록시(nginx 등)가 강한 ETag를
    W/로 바꿔 돌려보낼 때 304가 한 번도 나오지 않는다."""
    header = request.headers.get("if-none-match")
    if not header:
        return False
    if header.strip() == "*":
        return True
    target = etag.removeprefix("W/")
    return any(
        candidate.strip().removeprefix("W/") == target for candidate in header.split(",")
    )


@router.get("/jobs/{job_id}/viewer-manifest")
@_steady_result
def job_viewer_manifest(
    request: Request,
    job_id: str,
    lang: str | None = None,
) -> Response:
    """전체 화면 reader의 작고 명시적인 부트스트랩 계약.

    페이지 GET에서 번역 PDF 전체를 지연 생성하지 않도록 source 이미지 URL과
    번역/좌표 capability를 분리한다. 변경 가능한 로컬 산출물이므로 조건부 재검증을
    강제하고, ETag가 일치하면 본문 없이 304를 반환한다.
    """
    job = _get_result(request, job_id, lang)
    if lang is not None:
        _check_lang(lang)
    revision = _viewer_artifact_revision(job, lang)
    headers = _viewer_cache_headers(revision)
    if _etag_matches(request, headers["ETag"]):
        return Response(status_code=304, headers=headers)

    # 좌표 기능은 파일 존재가 아니라 텍스트 블록이 있는 layout일 때만 켠다(has_layout과
    # 같은 기준) — image 블록뿐인 옛 figure_only 잡에 빈 정렬·개요를 약속하지 않는다.
    source_layout_ok = artifacts.has_usable_layout(job.dir)
    target_layout_ok = artifacts.has_usable_layout(output_dir(job, lang), lang) if lang else source_layout_ok
    failed_source = artifacts.display_failures(artifacts.pages_dir(job.dir))
    source_images = sorted(artifacts.pages_dir(job.dir).glob("page_*.png"))
    ready_count = 0 if failed_source is None else sum(
        int(path.stem[5:]) not in failed_source for path in source_images if path.stem[5:].isdecimal()
    )
    page_count = 0
    try:
        page_count = int(job.progress.get("total_pages") or 0)
    except (TypeError, ValueError):
        page_count = 0
    page_count = max(page_count, len(source_images))

    translate_state = _read_translate_state(job, lang) if lang else None
    language_status = (
        str((translate_state or {}).get("status") or "missing")
        if lang else "ready"
    )
    warnings = list(job.warnings)
    if failed_source is None:
        warnings.append(_RENDER_RECORD_WARNING)
    body = {
        "schema_version": 1,
        "artifact_revision": revision,
        "job_id": job.id,
        "status": job.status,
        "partial": job.status != "done",
        "document": {
            "filename": job.filename,
            "page_count": page_count,
            "ready_page_count": ready_count,
        },
        "language": {
            "requested": lang or "orig",
            "status": language_status,
        },
        "capabilities": {
            "source_page_image": ready_count > 0,
            # 뷰어 좌측 기준면은 항상 source다. 번역 PDF raster 준비 여부는 별도 표기해
            # 원문 이미지를 한국어 이미지로 잘못 라벨링하는 200 fallback을 막는다.
            "translated_page_image": bool(
                lang
                and target_layout_ok
                and artifacts.facsimile_marker(output_dir(job, lang), lang).is_file()
            ),
            "alignment": source_layout_ok and target_layout_ok,
            "outline": target_layout_ok,
        },
        # 품질 상태는 실제 품질 저하(warnings)로만 정한다. 처리 경위·안내(notices —
        # 페이지별 재처리로 복구됨, 충실도 재처리 채택·측정 한계 등)까지 세면 복구에 성공한
        # 잡도 'degraded'가 된다.
        "quality": {
            "state": "degraded" if warnings else "ok",
            "warning_count": len(warnings),
            "warnings": warnings[:20],
            "notice_count": len(job.notices),
        },
        "links": {
            "source_page_template": f"/api/jobs/{job.id}/page/{{page}}?revision={revision}",
            "pages": f"/api/jobs/{job.id}/viewer/pages",
            "alignment_template": f"/api/jobs/{job.id}/alignment?page={{page}}",
            "outline": f"/api/jobs/{job.id}/outline",
            "html": f"/api/jobs/{job.id}/html",
            "events": f"/api/jobs/{job.id}/events",
        },
        "limits": {"max_page_batch": 16},
    }
    return JSONResponse(body, headers=headers)


@router.get("/jobs/{job_id}/viewer/pages")
@_steady_result
def job_viewer_pages(
    request: Request,
    job_id: str,
    start: int = 1,
    limit: int = 4,
    lang: str | None = None,
    include: str = "alignment",
) -> Response:
    """인접 페이지 메타/좌표를 한 번의 layout 파싱으로 돌려주는 제한된 배치."""
    if start < 1:
        raise HTTPException(422, "시작 페이지는 1 이상이어야 합니다")
    if limit < 1 or limit > 16:
        raise HTTPException(422, "페이지 배치 크기는 1에서 16 사이여야 합니다")
    if include not in ("none", "alignment"):
        raise HTTPException(422, "include는 none 또는 alignment여야 합니다")
    job = _get_result(request, job_id, lang)
    if lang is not None:
        _check_lang(lang)
    # ETag를 보내면서 If-None-Match를 보지 않아, 재검증 때마다 레이아웃 JSON 두 개를
    # 전부 파싱·대응 검증한 뒤 같은 본문을 200으로 다시 보냈다. 판정은 파일 지문
    # (_viewer_artifact_revision)만으로 되므로 파싱 **전에** 304를 고른다.
    revision = _viewer_artifact_revision(job, lang)
    cache_headers = _viewer_cache_headers(revision)
    if _etag_matches(request, cache_headers["ETag"]):
        return Response(status_code=304, headers=cache_headers)

    source_pages = _load_layout_pages(job, st=_state(request))
    target_pages = _load_layout_pages(job, lang, _state(request)) if lang else source_pages
    source_by_number = {
        page.get("page"): page
        for page in source_pages
        if isinstance(page, dict) and isinstance(page.get("page"), int)
    }
    target_by_number = {
        page.get("page"): page
        for page in target_pages
        if isinstance(page, dict) and isinstance(page.get("page"), int)
    }
    page_numbers = sorted(number for number in source_by_number if number >= start)
    selected = page_numbers[:limit]
    items = []
    # 레이아웃 백필(폰트 메타)이 방금 파일을 바꿨을 수 있다 — 본문과 같은 세대로 다시 잰다.
    revision = _viewer_artifact_revision(job, lang)
    for page_number in selected:
        source_page = source_by_number[page_number]
        target_page = target_by_number.get(page_number)
        if target_page is None:
            raise HTTPException(409, "번역 레이아웃의 페이지 대응이 올바르지 않습니다")
        item = {
            "page": page_number,
            "width": source_page.get("width"),
            "height": source_page.get("height"),
            "source_image_url":
                f"/api/jobs/{job.id}/page/{page_number}?revision={revision}",
        }
        if include == "alignment":
            item["alignment"] = _alignment_payload(
                source_page, target_page, page_number, lang,
            )
        items.append(item)
    next_start = selected[-1] + 1 if selected and len(page_numbers) > len(selected) else None
    return JSONResponse({
        "schema_version": 1,
        "artifact_revision": revision,
        "total": len(source_by_number),
        "next_start": next_start,
        "items": items,
    }, headers=_viewer_cache_headers(revision))


_OUTLINE_MAX_LEVEL = 3  # 리더의 목차가 들여 쓰는 단계 수(frontend/styles.css .reader-outline)


@router.get("/jobs/{job_id}/outline")
@_steady_result
def job_outline(request: Request, job_id: str, lang: str | None = None) -> dict:
    """OCR title 블록으로 문서 목차를 만든다 — reader 연구 도구의 탐색 기준."""
    job = _get_result(request, job_id, lang)
    if lang is not None:
        _check_lang(lang)
    pages = _load_layout_pages(job, lang, _state(request))
    items = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        page_number = page.get("page")
        if not isinstance(page_number, int):
            continue
        for block in page.get("blocks", ()):
            if not isinstance(block, dict) or block.get("type") != "title":
                continue
            text = str(block.get("content") or "").strip()
            if not text:
                continue
            level = block.get("level")  # 본문의 `#` 수와 같다
            if level is not None:
                level = min(level, _OUTLINE_MAX_LEVEL)
            else:
                # 깊이를 남기지 않은 옛 결과 — 글자 크기로 짐작한다
                fs = block.get("fs")
                level = 1 if not items else (2 if isinstance(fs, (int, float)) and fs >= 2.2 else 3)
            items.append({
                "page": page_number,
                "level": level,
                "text": text[:500],
            })
    return {"items": items}


@router.get("/jobs/{job_id}/files/{file_path:path}")
def job_file(request: Request, job_id: str, file_path: str, run_id: str | None = None) -> FileResponse:
    job = _get_job(request, job_id)
    # 정규화(상위참조 해석 + 심볼릭 링크 추적)를 **먼저** 하고, 그 결과가 허용
    # 디렉터리 하위인지 검사한다. 첫 경로 세그먼트만 allowlist와 비교하면
    # `pages/../source.pdf`처럼 잡 디렉터리 안의 임의 파일(원본 업로드 PDF,
    # meta.json, translations/**)이 그대로 서빙된다.
    try:
        root = job.dir
        parts = Path(file_path).parts
        if len(parts) == 3 and parts[0] == "rendered" and parts[1] in SUPPORTED_LANGS:
            if run_id is None:
                root = publication.published_dir(job.dir, parts[1], publication.state_for(job.dir, parts[1]))
            elif re.fullmatch(r"page_[0-9]{4,}\.png", parts[2]):
                root = publication.published_image_dir(job.dir, parts[1], run_id)
            else:
                raise ValueError
        elif run_id is not None:
            raise ValueError
        full = (root / file_path).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(404, "파일을 찾을 수 없습니다") from None
    roots = [(root / name).resolve() for name in _ALLOWED_FILE_DIRS]
    if not any(full.is_relative_to(root) for root in roots) or not full.is_file():
        raise HTTPException(404, "파일을 찾을 수 없습니다")
    page = re.fullmatch(r"page_([0-9]+)\.png", full.name)
    if page and int(page[1]) in _page_failures(full.parent):
        raise HTTPException(409, "페이지 이미지 렌더에 실패했습니다")
    # is_file() → 실제 전송 사이에 잡이 삭제되면 500이 아니라 404여야 한다.
    return _JobFileResponse(full)


def _original_archive_members(job) -> list[tuple[Path, str]]:
    """원문 Markdown, 본문 그림, 모든 페이지 PNG. 누락된 결과는 내보내지 않는다."""
    if not job.dir.is_dir():
        raise HTTPException(404, "잡을 찾을 수 없습니다")
    md = artifacts.markdown(job.dir)
    total = job.progress.get("total_pages", 0)
    if not isinstance(total, int) or total < 1 or not md.is_file():
        raise HTTPException(409, "원문 아카이브에 필요한 결과가 없습니다")
    if _page_failures(artifacts.pages_dir(job.dir)):
        raise HTTPException(409, "원문 페이지 이미지 렌더에 실패했습니다")
    members = [(md, "result.md")]
    images = artifacts.images_dir(job.dir)
    if images.is_dir():
        members.extend(
            (image, f"images/{image.name}")
            for image in sorted(images.iterdir())
            if image.is_file() and image.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".gif")
        )
    for number in range(1, total + 1):
        name = f"page_{number:04d}.png"
        page = job.dir / "pages" / name
        if not page.is_file():
            raise HTTPException(409, f"원문 페이지 이미지가 없습니다: {name}")
        members.append((page, f"pages/{name}"))
    return members


def _archive_members(job) -> list[tuple[Path, str]]:
    """archive.zip에 담을 (파일, zip 안 이름) — 순서가 곧 zip 순서다."""
    _page_failures(artifacts.pages_dir(job.dir))  # A corrupt render record invalidates both ZIP scopes.
    members: list[tuple[Path, str]] = []
    md = artifacts.markdown(job.dir)
    if not md.is_file():
        raise HTTPException(409, "아카이브에 필요한 원문 Markdown이 없습니다")
    members.append((md, "result.md"))
    # 변환 메타(엔진/모델/경고)도 동봉 — 어떤 모델로 변환했는지 아카이브만으로 확인 가능
    meta = artifacts.meta(job.dir)
    if not meta.is_file():
        raise HTTPException(409, "작업 메타데이터가 없습니다")
    members.append((meta, "meta.json"))
    # 번역본(result.ko.md 등)도 포함 (glob은 result.md 자신은 제외)
    translated = {p.name: p for p in job.dir.glob("result.*.md")}
    for lang in SUPPORTED_LANGS:
        try:
            published = publication.pin(job, lang)
        except ValueError as exc:
            raise HTTPException(409, "번역 아카이브에 필요한 결과가 없습니다") from exc
        if published.run_id:
            md_path = artifacts.markdown(published.published, lang)
            translated[md_path.name] = md_path
    members.extend((path, name) for name, path in sorted(translated.items()))
    images = artifacts.images_dir(job.dir)
    if images.is_dir():
        for f in sorted(images.iterdir()):
            if f.is_file():
                members.append((f, f"images/{f.name}"))
    return members


# archive.zip 세대 표식 — zip 주석(comment)에 담는다. 내용물의 지문이라 새 파일 이름이
# 필요 없고, 받은 사람에게는 의미 없는 짧은 해시로만 보인다.
_ARCHIVE_STAMP_PREFIX = b"uocr-archive:v1:"


def _served_meta(job) -> bytes | None:
    """묶음에 담을 meta.json — 파일 그대로면 None. 다시 읽는 동안의 파일은 진행 기록이라 쓰지 않는다."""
    if not job.rereading:
        return None
    return json.dumps(job.finished_meta(), ensure_ascii=False, indent=1).encode("utf-8")


def _archive_stamp(members: list[tuple[Path, str]], meta: bytes | None = None) -> bytes:
    """담을 파일들의 지문(이름·inode·크기·mtime_ns) — 원자적 교체마다 바뀐다."""
    parts = []
    for path, name in members:
        if name == "meta.json" and meta is not None:
            parts.append(f"{name}:{hashlib.sha256(meta).hexdigest()}")
            continue
        try:
            stat = path.stat()
        except OSError:
            parts.append(f"{name}:missing")
            continue
        parts.append(f"{name}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}")
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:32]
    return _ARCHIVE_STAMP_PREFIX + digest.encode("ascii")


def _archive_current(zip_path: Path, stamp: bytes) -> bool:
    try:
        with zipfile.ZipFile(zip_path) as zf:
            return zf.comment == stamp
    except (OSError, zipfile.BadZipFile):
        return False


@router.get("/jobs/{job_id}/archive")
@_steady_result
def job_archive(request: Request, job_id: str, scope: str = "all") -> FileResponse:
    """결과 마크다운·메타·번역본·그림 묶음(zip).

    캐시는 존재 여부가 아니라 **내용 지문**으로 판정한다. 예전에는 파일이 있으면
    그대로 내보내, 번역이 끝나기 직전에 시작된 빌드가 무효화(unlink) 뒤에 옛
    번역(또는 번역 없는) zip을 다시 써 넣으면 다음 번역 전까지 그 zip이 계속
    나갔다(결정적 재현). 빌드 전 지문을 zip 주석에 남기고, 빌드 도중 입력이
    바뀌었으면 같은 요청에서 다시 만든다."""
    job = _get_result(request, job_id)
    if job.status != "done":
        raise HTTPException(409, "아직 변환이 완료되지 않았습니다")
    if scope not in ("all", "original"):
        raise HTTPException(400, "scope는 all 또는 original이어야 합니다")
    members_for_job = _original_archive_members if scope == "original" else _archive_members
    zip_path = artifacts.archive(job.dir, scope)
    for _attempt in range(3):
        members = members_for_job(job)
        try:
            artifacts.validate_archive(members, page_separator=_job_page_separator(job, _state(request).settings))
        except (OSError, ValueError) as exc:
            raise HTTPException(409, "필수 파일이나 Markdown에서 참조하는 이미지가 없습니다") from exc
        meta = _served_meta(job)
        stamp = _archive_stamp(members, meta)
        if _archive_current(zip_path, stamp):
            break
        # 요청별 고유 tmp — 동시 요청 둘이 같은 tmp에 겹쳐 써 손상 zip이 캐시되는
        # 레이스 차단(sync 핸들러는 스레드풀 병렬). 둘 다 완주하면 마지막 replace가 승자.
        tmp = artifacts.archive_tmp(job.dir, scope)
        try:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.comment = stamp
                for path, name in members:
                    if name == "meta.json" and meta is not None:
                        zf.writestr(name, meta, zipfile.ZIP_DEFLATED)
                        continue
                    try:
                        zf.write(path, name)
                    except FileNotFoundError:
                        if not job.dir.is_dir():
                            raise HTTPException(404, "잡을 찾을 수 없습니다") from None
                        raise HTTPException(409, "아카이브 파일이 변경되었습니다. 다시 시도해주세요") from None
            if _archive_stamp(members_for_job(job), _served_meta(job)) != stamp:
                continue
            tmp.replace(zip_path)
        except FileNotFoundError:
            raise HTTPException(404, "잡을 찾을 수 없습니다") from None  # 삭제 경합
        except OSError as exc:
            logger.warning("ZIP을 만들지 못했습니다: %s", job_id, exc_info=True)
            full = exc.errno in (errno.ENOSPC, errno.EDQUOT)
            raise HTTPException(507, (
                "저장 공간이 부족해 ZIP을 만들지 못했습니다 — 서버의 공간을 확보한 뒤 다시 받으세요" if full
                else "저장 장치 오류로 ZIP을 만들지 못했습니다 — 서버의 저장 장치를 확인하세요"
            )) from exc
        finally:
            tmp.unlink(missing_ok=True)
        if _archive_stamp(members_for_job(job), _served_meta(job)) == stamp:
            break  # 빌드 중 입력이 그대로였다 — 방금 만든 zip이 최신이다
    else:
        raise HTTPException(409, "아카이브 파일이 변경 중입니다. 다시 시도해주세요")
    stem = Path(job.filename).stem or "result"
    # 확인과 전송 사이에 무효화(번역 완료)·삭제가 끼면 500이 아니라 404다.
    return _JobFileResponse(
        zip_path,
        media_type="application/zip",
        filename=f"{stem}.markdown.zip",
    )


@router.get("/jobs/{job_id}/pdf")
@_steady_result
def job_pdf(
    request: Request,
    job_id: str,
    lang: str = "ko",
    view: str = "single",
) -> FileResponse:
    """레이아웃 보존 번역 PDF 내보내기 — layout.json/layout.{lang}.json 기반으로
    번역된 텍스트 블록만 원본 PDF에서 교체한다(수식·그림·표는 원본 유지).
    ``view=dual``이면 원본과 번역 페이지를 좌우로 붙인 대조 PDF를 반환한다.
    캐시는 번역 완료 시(_run_translate_thread) 무효화된다."""
    job = _get_result(request, job_id, lang)
    _check_lang(lang)
    if view not in ("single", "dual"):
        raise HTTPException(400, "지원하지 않는 PDF 보기 형식")
    if job.status != "done":
        raise HTTPException(409, "아직 변환이 완료되지 않았습니다")
    _translated_markdown_or_404(job, lang)
    # 파일 존재가 아니라 텍스트 블록으로 판정한다 — image 블록뿐인 옛 figure_only 잡이
    # 409 대신 번역되지 않은 원문 PDF를 내던 경로다.
    if not artifacts.has_usable_layout(job.dir) or not artifacts.has_usable_layout(output_dir(job, lang), lang):
        raise HTTPException(
            409,
            "이 잡에는 좌표 레이아웃이 없어 PDF 내보내기를 지원하지 않습니다"
            " — HTML 내보내기(document.html)를 사용하세요",
        )
    try:
        # 두 단계(단일 PDF → 대조 PDF)의 대기를 하나의 예산으로 묶는다 — 따로 두면
        # 이 요청 하나가 상한의 2배까지 스레드풀 토큰을 물고 매달릴 수 있다.
        with derived.export_wait_budget():
            translated_pdf, report = _ensure_translated_pdf(
                job, lang, _state(request).settings, _state(request),
            )
            out = (
                _ensure_dual_pdf(job, lang, translated_pdf)
                if view == "dual" else translated_pdf
            )
    except PdfExportBusyError as e:
        raise _busy_as_503(e) from e
    except PdfExportError as e:
        # 내보내기 불가(입력 누락·손상·레이아웃 불일치·삭제된 잡)는 서버 결함이 아니라
        # 잡 상태 문제다 — /page와 같은 409로 알린다(프런트 계약: 200|400|404|409,
        # 재시도 대상은 503 + Retry-After뿐). 500이면 프록시가 본문을 가로채 사용자가
        # 원인 문구를 잃는다.
        raise HTTPException(409, str(e)) from e
    # 헤더는 숫자만 사용해 비ASCII 경고문·원문이 HTTP 메타데이터로 새지 않게 한다.
    specialist = report.get("specialist_kept")
    if not isinstance(specialist, dict):
        specialist = {}
    headers = {
        **({"X-UOCR-Run-ID": job.run_id} if job.run_id else {}),
        "X-UOCR-PDF-Replaced": str(int(report.get("replaced") or 0)),
        "X-UOCR-PDF-Preserved": str(int(report.get("kept") or 0)),
        "X-UOCR-PDF-Relocated": str(int(report.get("relocated") or 0)),
        "X-UOCR-PDF-Table-Cells": str(int(report.get("table_cells_replaced") or 0)),
        "X-UOCR-PDF-Warnings": str(int(report.get("warning_count") or 0)),
        "X-UOCR-PDF-Specialist-Preserved": str(sum(
            int(value or 0)
            for value in specialist.values()
            if isinstance(value, (int, float))
        )),
    }
    stem = Path(job.filename).stem or "document"
    # 확인과 전송 사이에 무효화(번역 완료)·삭제가 끼면 500이 아니라 404다.
    response = _JobFileResponse(
        out, media_type="application/pdf", filename=f"{stem}.{lang}.pdf", headers=headers)
    # 전송이 끝날 때까지 이 번역본을 읽는 중으로 둔다 — 그 사이 새 번역이 공개돼도 PDF를 지우지 않는다.
    response.reading = job
    return response


@router.get("/jobs/{job_id}/pdf/report")
@_steady_result
def job_pdf_report(request: Request, job_id: str, lang: str = "ko") -> dict:
    """마지막 번역 PDF 빌드의 생성 리포트(export.{lang}.report.json). 없으면 404.

    /pdf 응답 헤더(X-UOCR-PDF-*)에는 숫자만 싣는다 — 원문 보존 사유(kept_reasons)·스캔
    픽셀 지움(raster_blocks_erased)·주의 문장(warnings, 앞 50건)은 이 JSON으로만 나간다
    (프런트 reader.js가 다운로드 뒤 상세 목록을 그린다). 리포트는 PdfExportResult.report()
    그대로라 경로·본문이 없다. 단일·대조 PDF는 같은 번역 PDF 빌드에서 나오므로 리포트도 하나다.

    지금 /pdf가 내줄 빌드의 리포트만 낸다 — 캐시가 최신(포맷 버전·입력·폰트 스탬프가 지금과
    같음)이 아니면 404다. 예전에는 파일만 읽어, 업그레이드 직후 아직 다시 받지 않은 잡에 0.1.0
    빌드의 리포트(포맷 버전 없음 — 치환·보존 수와 주의 문장이 다음 /pdf와 다르다)를 냈다
    (migration-2). 번역 완료 무효화는 리포트 파일도 지운다.
    """
    st = _state(request)
    job = _get_result(request, job_id, lang)
    _check_lang(lang)
    current, _out, report = derived._translated_pdf_cache(
        job, lang, derived._pdf_export_font_id(st.settings),
    )
    if not report or not current:
        raise HTTPException(404, "PDF 생성 리포트가 없습니다 — 번역 PDF를 먼저 내보내세요")
    return {"job_id": job_id, "lang": lang, "run_id": job.run_id, **report}


@router.post("/jobs/{job_id}/cancel", status_code=202)
def cancel_job(request: Request, job_id: str) -> dict:
    """삭제 없이 중단 — 부분 결과(result.md, 완료된 청크의 이미지)는 보존된다.

    아직 워커가 맡지 않은 대기 잡은 즉시 canceled로 마감하고 종료 SSE를 발행한다
    ({"status":"canceled"}, 완료된 결과의 실패한 페이지만 다시 읽으려던 잡은 완료로 돌아가
    {"status":"done"}). 실행 중(또는 모델 로딩 대기 중) 잡은 취소 이벤트만 세우고
    {"status":"canceling"} — 워커가 다음 확인 지점에서 마감한다."""
    st = _state(request)
    job = _get_job(request, job_id)
    if job.status in ("done", "error", "canceled"):
        return {"job_id": job_id, "status": job.status}
    message = "사용자에 의해 취소되었습니다"
    # 이 실행의 이벤트를 먼저 잡아 둔다 — 마감한 직후 다시 시도한 실행을 취소하지 않게
    event = st.cancel_events.setdefault(job_id, threading.Event())
    try:
        canceled = st.store.try_cancel_queued(job, message)
    except OSError as exc:
        raise HTTPException(507, "취소 상태를 저장하지 못했습니다") from exc
    event.set()
    if canceled:
        status = job.status
        st.broker.publish(job_id, "error", {"message": message, "canceled": True})
        return {"job_id": job_id, "status": status}
    return {"job_id": job_id, "status": "canceling"}


# ── 번역(한국어) 라우트 ───────────────────────────────────────────────────
class TranslateRequest(BaseModel):
    lang: StrictStr = "ko"
    force: StrictBool = False
    retry_failed: StrictBool = False


@router.post("/jobs/{job_id}/translate")
async def translate_start(request: Request, job_id: str) -> JSONResponse:
    """번역 시작. body JSON {"lang":"ko","force":false,"retry_failed":false} (기본 lang="ko").

    반환: 이미 실행 중이면 200 {"status":"running"}, 쓸 수 있는 번역이 있으면 200
    {"status":"done"}, 그 외에는 데몬 스레드를 띄우고 202 {"status":"running"}.
    retry_failed는 번역이 끝났어도 원문으로 남은 문단이 있으면 다시 실행한다 — 유닛 캐시를
    그대로 써서 그 문단만 보낸다. force는 캐시까지 무시하고 전부 다시 보낸다(함께 주면 force).
    """
    job = _get_job(request, job_id)
    raw = await request.body()
    try:
        body = TranslateRequest.model_validate_json(raw) if raw else TranslateRequest()
    except ValidationError as exc:
        raise HTTPException(422, "JSON 객체에 언어 문자열과 force·retry_failed 불리언을 지정하세요") from exc
    return await anyio.to_thread.run_sync(_start_translation, request, job, body)


def _published_counts(job, lang: str, state: dict, report: dict | None) -> dict | None:
    """지금 읽을 수 있는 번역본의 집계 — SSE done의 counts와 같은 모양. 모르면 None."""
    if not isinstance(report, dict) or not isinstance(report.get("kept_original"), list):
        return None
    # 옛 리포트에는 total이 없다
    total = report.get("total", (publication.last_success(job.dir, lang, state) or {}).get("total"))
    return {
        "total": total or 0,
        **{key: report.get(key) or 0 for key in ("translated", "cached", "skipped")},
        "kept_original": len(report["kept_original"]),
    }


def _require_same_cache_settings(report: dict, cfg: TranslateConfig) -> None:
    """실패한 문단만 다시 보낼 수 있는가 — 유닛 캐시는 모델·프롬프트·샘플링마다 따로다.

    설정이 바뀐 뒤에는 캐시가 하나도 맞지 않아 '실패한 문단만'이 문서 전체를 다시 과금한다.
    기록이 없는 옛 번역본은 막지 않는다."""
    used = report.get("cache_config")
    current = {"prompt_v": PROMPT_V}
    if isinstance(used, dict) and any(
        value != current.get(key, getattr(cfg, key, value)) for key, value in used.items()
    ):
        raise HTTPException(
            409,
            "번역 설정(모델 등)이 이 번역을 만들 때와 달라 실패한 문단만 다시 보낼 수 없습니다 — "
            "전체를 다시 번역하거나 설정을 되돌리세요",
        )


def _require_translatable(job) -> None:
    if job.rereading:
        raise HTTPException(
            409, "실패한 페이지를 다시 읽는 중입니다 — 끝나면 바뀐 원문으로 번역할 수 있습니다",
        )
    if job.status != "done":
        raise HTTPException(409, "변환이 완료된 잡만 번역할 수 있습니다")


def _start_translation(request: Request, job, body: TranslateRequest) -> JSONResponse:
    # Validating a completed document can read megabytes of Markdown and
    # layout data. Keep this work off the async request loop.
    st = _state(request)
    job_id, lang, force = job.id, body.lang, body.force
    _check_lang(lang)
    _require_translatable(job)
    # 무인증 서비스의 비용 상한: 잡·IP 단위 레이트리밋(초과 시 429 + Retry-After).
    guard = _abuse_guard(st, "translate")
    guard.check_rate((f"translate:job:{job_id}", f"translate:ip:{_client_key(request)}"))
    separator = _job_page_separator(job, st.settings)
    observed = _read_translate_state(job, lang) or {}
    reusable = not force and publication.reusable(job.dir, lang, observed, separator)
    with st.translate_lock:
        if _sse_should_stop(request):
            raise HTTPException(503, "서버가 종료 중입니다")
        if job.delete_requested:
            raise HTTPException(404, "삭제된 작업입니다")
        _require_translatable(job)  # 위 확인 뒤에 다시 변환을 시작했을 수 있다
        if (job_id, lang) in st.translate_tasks:
            task = st.translate_tasks[(job_id, lang)]
            return JSONResponse(
                {"job_id": job_id, "lang": lang, "status": "running", "run_id": task.get("run_id")},
                status_code=200,
            )
        state = _read_translate_state(job, lang) or {}
        previous = publication.last_success(job.dir, lang, state)
        if not force and state != observed:
            reusable = publication.reusable(job.dir, lang, state, separator)
        retried = None
        if previous and reusable and body.retry_failed:
            try:
                published = publication.pin(job, lang, state=state)
            except ValueError:
                reusable = False  # 판정 직후 손상됐다 — 캐시로 다시 만든다
            else:
                report = _read_translate_report(published, lang)
                counts = _published_counts(job, lang, state, report)
                retried = report if counts and counts["kept_original"] else None
        if previous and reusable and retried is None:
            return JSONResponse({
                "job_id": job_id, "lang": lang, "status": "done",
                "run_id": previous.get("run_id"), "last_success": previous,
                "no_targets": previous.get("no_targets", False),
                "no_target_reason": previous.get("no_target_reason", ""),
            })
        # 번역 스레드는 잡마다 병렬로 뜬다 — 동시에 도는 번역 수 자체에도 상한을
        # 둬야 유료 API 호출과 스레드가 무한히 늘지 않는다.
        if 0 < guard.max_concurrent <= len(st.translate_tasks):
            raise HTTPException(
                429,
                "동시에 실행 중인 번역이 너무 많습니다 — 잠시 후 다시 시도하세요",
                headers={"Retry-After": "30"},
            )
        try:
            cfg = TranslateConfig.from_env()
        except TranslateError as e:
            raise HTTPException(503, str(e)) from e
        if retried is not None:
            _require_same_cache_settings(retried, cfg)

        remote = not policy.local(cfg.base_url)
        doc = policy.guard(st.library, job.document_id, remote)()
        outbound = policy.pinned(st.library, doc, remote)
        run_id = uuid.uuid4().hex
        cancel = threading.Event()
        thread = threading.Thread(
            target=_run_translate_thread,
            args=(st, job, lang, cfg, cancel, force, separator, run_id, body.retry_failed and not force, outbound),
            name=f"translate-{job_id}-{lang}", daemon=True,
        )
        st.translate_tasks[(job_id, lang)] = {"thread": thread, "cancel": cancel, "run_id": run_id, "remote": remote}
        # 재실행의 접수와 초기 상태 게시를 같은 락으로 묶는다. 워커가 초기 상태를
        # 쓰기 전까지 이전 done/error가 남으면 202 직후의 SSE가 즉시 종료된다.
        initial_state = {
            "run_id": run_id, "last_success": previous,
            "lang": lang, "status": "running", "current": 0, "total": 0,
            "error": None, "model": cfg.model,
            "api_mode": cfg.api_mode if cfg.api_mode != "auto" else "",
            "prompt_v": PROMPT_V, "context": cfg.context,
            "temperature": cfg.temperature, "reasoning": cfg.reasoning,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
        }
        try:
            _write_translate_state(job, lang, initial_state)
            st.writers.start(thread)
        except (OSError, RuntimeError) as e:
            # 디스크/스레드 자원 부족으로 시작하지 못한 태스크는 슬롯을 점유하면
            # 안 된다. 실패를 상태에도 남겨 재시작 중단으로 오판하지 않게 한다.
            st.translate_tasks.pop((job_id, lang), None)
            message = "번역 작업을 시작할 수 없습니다 — 잠시 후 다시 시도하세요"
            logger.exception("번역 시작 실패: %s (lang=%s)", job_id, lang)
            try:
                _write_translate_state(job, lang, {
                    **initial_state, "status": "error", "error": message,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                })
            except OSError:
                logger.warning("번역 시작 오류 상태 기록 실패: %s", job_id, exc_info=True)
            # 일시적 자원 부족 — 재시도 대상이므로 Retry-After를 붙인다(503 + Retry-After =
            # 재시도, Retry-After 없는 503 = 미구성 등 기다려도 안 되는 상태).
            raise HTTPException(503, message, headers={"Retry-After": "5"}) from e
    return JSONResponse({
        "job_id": job_id, "lang": lang, "status": "running",
        "run_id": run_id, "last_success": previous,
    }, status_code=202)


@router.get("/jobs/{job_id}/translate/state")
@_steady_result
def translate_state(request: Request, job_id: str, lang: str = "ko") -> dict:
    """번역 상태. 없으면 {"status":"none","lang"}. stale-running은 error로 조정해 반환.

    report.json(마지막으로 완료된 번역의 리포트)이 있으면 사유별 집계(skip_reasons·
    kept_reasons·reference_rule)를 덧붙인다 — 원문이 그대로 남은 이유를 상태 폴링 한
    번으로 알 수 있게 한다. counts는 지금 읽을 수 있는 번역본의 집계다(다시 번역이 실패·취소로
    끝난 뒤에는 그대로 남은 이전 번역본의 것) — kept_original이 0보다 크면 retry_failed로 다시
    보낼 문단이 있다. 리포트 경고(용어집 LLM 판정 실패·참고문헌 규칙 불일치·캐시
    전량 무효 등)도 "warnings"(문자열 목록)로 덧붙인다 — 예전에는 /translate/report를
    따로 열어야만 보였다. 경고가 없으면 키 자체가 없다.
    """
    job = _get_job(request, job_id)
    _check_lang(lang)
    return _verified_translate_state(request, job, lang)


def _verified_translate_state(request: Request, job, lang: str) -> dict:
    """Use the same snapshot for polling and SSE, even after headers have been sent."""
    state = _stale_adjusted_state(request, job, lang)
    if job.delete_requested:
        return {"status": "canceled", "lang": lang, "error": "작업이 종료되었습니다."}
    if state is None:
        return {"status": "none", "lang": lang}
    status = state.get("status")
    if status == "running":
        if state.get("last_success"):
            try:
                publication.published_dir(job.dir, lang, state)
            except ValueError:
                state["needs_repair"] = True
        return state
    # A terminal error/cancellation can restore the previous version only if
    # the same checks as a non-forced POST still pass.
    if status != "done" and not state.get("last_success"):
        return state
    separator = _job_page_separator(job, _state(request).settings)
    if not publication.reusable(job.dir, lang, state, separator):
        state["needs_repair"] = True
        if status == "done":
            state.update(status="error", error="번역 결과가 손상되어 다시 생성해야 합니다.")
        return state
    try:
        published = publication.pin(job, lang, state=state)
    except ValueError:
        return {**state, "status": "error", "needs_repair": True, "error": "번역 결과가 손상되어 다시 생성해야 합니다."}
    report = _read_translate_report(published, lang)
    counts = _published_counts(job, lang, state, report)
    if counts is not None:
        state["counts"] = counts
    if status != "done":
        return state
    if report is not None and report.get("run_id") == state.get("run_id"):
        for key in ("translated", "cached", "skipped", "no_targets", "no_target_reason"):
            if key in report:
                state[key] = report[key]
        for key in _TRANSLATE_REASON_KEYS:
            if key in report:
                state[key] = report[key]
        raw = report.get("warnings")
        warnings = [
            str(w)[:_TRANSLATE_STATE_WARNING_CHARS]
            for w in (raw if isinstance(raw, list) else [])
            if isinstance(w, str) and w.strip()
        ][:_TRANSLATE_STATE_WARNINGS_MAX]
        if warnings:
            state["warnings"] = warnings
    return state


@router.get("/jobs/{job_id}/translate/report")
@_steady_result
def translate_report(request: Request, job_id: str, lang: str = "ko") -> dict:
    """번역 품질 리포트(translations/{lang}/report.json). 없으면 404.

    kept_original(원문 유지 유닛 id)·사유별 집계·경고를 그대로 노출한다.
    """
    job = _get_result(request, job_id, lang)
    _check_lang(lang)
    report = _read_translate_report(job, lang)
    if report is None:
        raise HTTPException(404, "번역 리포트가 없습니다 — 먼저 번역을 실행하세요")
    return {"job_id": job_id, "lang": lang, "run_id": job.run_id, **report}


@router.post("/jobs/{job_id}/translate/cancel")
def translate_cancel(request: Request, job_id: str, lang: str = "ko") -> JSONResponse:
    """실행 중이면 cancel 이벤트를 set하고 202 canceling, 아니면 현재 상태를 반환."""
    st = _state(request)
    job = _get_job(request, job_id)
    _check_lang(lang)
    with st.translate_lock, publication.commit_lock:
        task = st.translate_tasks.get((job_id, lang))
        state = _read_translate_state(job, lang) or {}
        if task is not None and state.get("status") == "running":
            task["interrupted"] = False  # 종료와 겹쳐도 사용자 취소로 남긴다
            task["cancel"].set()
            return JSONResponse(
                {"job_id": job_id, "lang": lang, "status": "canceling"}, status_code=202
            )
    state = _stale_adjusted_state(request, job, lang)
    if state is None:
        return JSONResponse(
            {"job_id": job_id, "lang": lang, "status": "none"}, status_code=200
        )
    return JSONResponse(state, status_code=200)


@router.get("/jobs/{job_id}/translate/events")
async def translate_events(request: Request, job_id: str, lang: str = "ko") -> StreamingResponse:
    """번역 진행 SSE (job_events와 동일 패턴). 스냅샷: done→done 후 종료, error/canceled→
    error 후 종료, running→progress 스냅샷 후 구독 루프. state가 없으면 404."""
    st = _state(request)
    job = _get_job(request, job_id)
    _check_lang(lang)
    # POST /translate가 202를 준 직후에는 워커 스레드가 아직 state.json을 쓰기 전일
    # 수 있다. 그 창에서 404를 주면 프런트가 SSE를 포기하고 폴백도 못 한다 —
    # 레지스트리에 태스크가 있으면 '실행 중'으로 보고 스트림을 연다.
    with st.translate_lock:
        registered = (job_id, lang) in st.translate_tasks
    if not registered and _stale_adjusted_state(request, job, lang) is None:
        raise HTTPException(404, "번역 상태가 없습니다")
    broker = st.broker
    channel = _translate_channel(job_id, lang)
    _require_sse_room(broker, channel)

    def _done_data(state: dict) -> dict:
        return {
            "run_id": state.get("run_id"), "no_targets": state.get("no_targets", False),
            "no_target_reason": (state.get("last_success") or {}).get("no_target_reason", ""),
            "phase": "translate", "lang": lang,
            "markdown_url": f"/api/jobs/{job_id}/markdown?lang={lang}",
            "html_url": f"/api/jobs/{job_id}/html?lang={lang}",
            "layout_url": f"/api/jobs/{job_id}/layout?lang={lang}",
        }

    async def gen():
        # 구독 먼저, 그 다음 스냅샷 재조회 — job_events와 같은 순서라 구독~완료 사이 이벤트를
        # 놓치지 않는다 (엔진이 state를 먼저 쓰고 스레드가 이후 done/error를 발행하므로,
        # 스냅샷이 running이면 종료 이벤트는 아직 큐로 들어온다).
        try:
            q = broker.subscribe(channel)
        except SubscriberLimitError:
            yield _SSE_BUSY_RETRY
            return
        try:
            yield "retry: 3000\n\n"
            if job.hidden:
                yield _sse_format("error", {"message": "삭제된 작업입니다", "deleted": True})
                return
            state = await anyio.to_thread.run_sync(
                _read_steady, job, lambda: _verified_translate_state(request, job, lang),
            )
            status = state.get("status")
            if status == "done":
                yield _sse_format("done", _done_data(state))
                return
            if status in ("error", "canceled"):
                yield _sse_format("error", {
                    "message": state.get("error") or "오류",
                    "canceled": status == "canceled",
                    "run_id": state.get("run_id"),
                })
                return
            yield _sse_format("progress", {
                "phase": "translate", "lang": lang,
                "run_id": state.get("run_id"),
                "current": state.get("current") or 0,
                "total": state.get("total") or 0,
                "status": "running",
            })

            idle = 0
            while True:
                if _sse_should_stop(request) or await request.is_disconnected():
                    return
                item = await anyio.to_thread.run_sync(
                    functools.partial(_sse_poll, q), limiter=_SSE_LIMITER,
                )
                if job.hidden:
                    yield _sse_format("error", {"message": "삭제된 작업입니다", "deleted": True})
                    return
                if item is None:
                    idle += 1
                    if idle >= 15:
                        idle = 0
                        yield ": ping\n\n"
                    continue
                idle = 0
                event, data = item
                yield _sse_format(event, data)
                if event in ("done", "error"):
                    return
        finally:
            broker.unsubscribe(channel, q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


# ── 페이지 Q&A + LLM 프로바이더 카탈로그 (Localight 이식) ──────────────────
@router.get("/providers")
async def llm_providers(request: Request) -> dict:
    """프로바이더 카탈로그 — LlmRouter.providers() 그대로 반환
    (default_provider/default_reasoning_effort/providers[]).
    Ollama 모델 목록은 /api/tags 라이브 조회(:cloud·remote_host 필터링 포함)."""
    catalog = await _state(request).llm_router.providers()
    for item in catalog["providers"]:
        item["capabilities"] = {
            model: policy.capabilities(item["id"], model) for model in item["models"]
        }
    return catalog


# /api/providers가 광고하는 프로바이더 전부(local-openai 포함) — 단일 출처는
# app.llm.QA_PROVIDER_IDS. 광고된 프로바이더를 UI가 명시해 보내면 400이 되면 안 된다.
_QA_PROVIDERS = QA_PROVIDER_IDS
# app/llm/providers.py는 클라이언트 입력 거절(모델 허용목록·프로바이더 위반)과 실제
# 업스트림 장애를 같은 LlmError로 던진다. 앞의 것은 재시도해도 소용없으므로 400,
# 뒤의 것만 503으로 매핑한다. 문구의 단일 출처는 providers.py이며
# tests/test_api_qa.py가 실제 문구로 이 매핑을 고정한다.
_LLM_INPUT_ERROR_MARKERS = (
    "is not an allowed",
    "is not an on-device",
    "Unsupported OpenAI provider",
    "Unknown LLM provider",
)


def _llm_error_status(message: str) -> int:
    return 400 if any(marker in message for marker in _LLM_INPUT_ERROR_MARKERS) else 503


async def _ask_while_connected(request: Request, router, doc, **kwargs):
    # FastAPI has already read and validated the JSON body. There is no other
    # consumer of receive() here, so a disconnect can interrupt a header wait.
    async def disconnected():
        while (await request.receive())["type"] != "http.disconnect":
            continue

    if await request.is_disconnected():
        raise HTTPException(499, "질문 연결이 종료되었습니다")
    answer = asyncio.create_task(router.ask(**kwargs))
    request.app.state.library.activity.track(doc, answer)
    listener = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait((answer, listener), return_when=asyncio.FIRST_COMPLETED)
        if answer in done:
            if answer.cancelled():
                raise HTTPException(409, "문서나 전송 정책이 바뀌어 질문이 중단되었습니다")
            return answer.result()
        listener.result()
        raise HTTPException(499, "질문 연결이 종료되었습니다")
    finally:
        # The caller holds the concurrency slot until httpx exits its async
        # context. Also drain both tasks on server-side cancellation.
        for task in (answer, listener):
            if not task.done():
                task.cancel()
        await asyncio.gather(answer, listener, return_exceptions=True)


@router.post("/jobs/{job_id}/qa")
async def job_qa(request: Request, job_id: str, body: AskRequest) -> dict:
    """완료된 잡의 단일 페이지 텍스트를 컨텍스트로 질문에 답한다 (Localight /ask 계약).

    404 잡 없음 / 409 미완료 잡(번역과 동일) / 422 페이지 범위 밖·빈 페이지 /
    400 잘못된 프로바이더·허용목록 밖 모델 / 429 상한 초과 / 503 업스트림 LLM 장애.
    컨텍스트는 해당 페이지 하나뿐 — 캐시 없음.
    """
    st = _state(request)
    job = _get_result(request, job_id)
    if job.status != "done":
        raise HTTPException(409, "변환이 완료된 잡만 질문할 수 있습니다")
    if body.provider is not None and body.provider not in _QA_PROVIDERS:
        raise HTTPException(400, f"지원하지 않는 LLM 프로바이더: {body.provider}")
    # 무인증 서비스의 비용 상한 — 운영자의 유료 키를 임의 사용자가 소진하지 못하게 한다.
    guard = _abuse_guard(st, "qa")
    guard.check_rate((f"qa:job:{job_id}", f"qa:ip:{_client_key(request)}"))

    llm_router = st.llm_router
    page = body.page or 1
    # result.md 읽기+분할은 blocking 파일 IO — async 핸들러의 루프를 막지 않게 오프로드
    try:
        page_count, text = await anyio.to_thread.run_sync(_read_steady, job, lambda: get_page_context(
            job.dir, page, _job_page_separator(job, st.settings),
        ))
    except PageIndexError as exc:
        raise HTTPException(409, str(exc)) from exc
    expected = job.progress.get("total_pages")
    if expected and page_count and expected != page_count:
        raise HTTPException(409, "원문과 Markdown 페이지 수가 달라 질문할 페이지를 확인할 수 없습니다")

    if not (1 <= page <= page_count):
        raise HTTPException(422, f"페이지 {page}은 1-{page_count} 범위를 벗어났습니다")
    if not text:
        raise HTTPException(422, "이 페이지에서 텍스트를 찾지 못했습니다")

    provider = body.provider or st.settings.llm_provider
    model = body.model or llm_router.default_model(provider)
    # 요청이 effort를 생략하면 서버 기본(LLM_REASONING_EFFORT) — 'default'는 그대로
    # 통과시켜 프로바이더 페이로드에서 생략되게 한다 (Localight 매핑 유지).
    effort = body.reasoning_effort or st.settings.llm_reasoning_effort
    context = f"[Page {page}]\n{text}"
    if not guard.acquire():
        raise HTTPException(
            429,
            "동시에 처리 중인 질문이 너무 많습니다 — 잠시 후 다시 시도하세요",
            headers={"Retry-After": "5"},
        )
    try:
        remote = policy.remote_provider(provider)
        doc = policy.guard(st.library, job.document_id, remote)()
        with policy.sending(policy.pinned(st.library, doc, remote)):
            result = await _ask_while_connected(
                request, llm_router, doc,
                question=body.question,
                context=context,
                provider=provider,
                model=model,
                reasoning_effort=effort,
                reasoning_summary=body.reasoning_summary,
                thinking=body.thinking,
            )
    except LlmError as e:
        raise HTTPException(_llm_error_status(str(e)), str(e)) from e
    finally:
        guard.release()
    # 답변은 마크다운·TeX로 온다(로컬 모델: '**TURBOQUANT**'·'$$D_{\mathrm{mse}}(Q) := …$$') —
    # 질문 탭이 글자 그대로 보여 줬다. /html·/render-preview와 같은 안전 렌더러(텍스트 이스케이프,
    # 이미지는 잡 파일만)로 만든 조각을 함께 준다. answer(원문)는 그대로다.
    answer_html = await anyio.to_thread.run_sync(
        render_markdown_html, str(result.content or ""), f"/api/jobs/{job_id}/files",
    )
    # Localight /ask 응답 형태 그대로(+ answer_html)
    return {
        "answer": result.content,
        "answer_html": answer_html,
        "provider": result.provider,
        "model": result.model,
        "page": page,
        "reasoning_effort": result.reasoning_effort,
        "reasoning_summary": result.reasoning_summary,
        "thinking_requested": result.thinking_requested,
        "usage": result.usage,
        "remote": result.remote,
        "local_only": not result.remote,
    }


@router.post("/jobs/{job_id}/render-preview")
async def render_preview(request: Request, job_id: str) -> HTMLResponse:
    """클라이언트가 보낸 (정리된) 마크다운을 안전 렌더 — 라이브 미리보기용.
    /html과 동일한 렌더러라 XSS 이스케이프·표 복원·이미지 URL 재작성이 적용된다.

    404 잡 없음 / 413 본문 96KiB 초과 / 429 레이트리밋·동시 렌더 상한(Retry-After)."""
    st = _state(request)
    job = _get_job(request, job_id)
    # 스트리밍 수신하며 상한을 먼저 검사 — 전체를 메모리에 적재한 뒤 검사하면
    # 상한 초과 본문도 일단 다 받게 되어 상한의 의미가 없다.
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > _PREVIEW_MAX_BYTES:
            raise HTTPException(413, f"미리보기 본문이 너무 큽니다 ({_PREVIEW_MAX_BYTES // 1024}KiB 초과)")
        chunks.append(chunk)
    # 인증 없는 렌더 엔드포인트의 비용 상한 — 잡·IP 키를 원자적으로, 크기에 비례해 매긴다.
    guard = _abuse_guard(st, "preview")
    guard.check_rate(
        (f"preview:job:{job_id}", f"preview:ip:{_client_key(request)}"),
        cost=max(1, -(-size // _PREVIEW_COST_UNIT)),
    )
    text = b"".join(chunks).decode("utf-8", "replace")

    # 렌더(상한 크기에서 0.1초 이상)는 async 핸들러의 이벤트 루프를 막지 않게 오프로드.
    # 공유 _md(markdown-it) 인스턴스는 렌더 시 상태 변이가 없어(파스 상태는
    # 호출별 StateCore) 스레드 안전 — sync 핸들러(/html 등)가 이미 스레드풀에서
    # 동시 사용 중인 기존 불변식이다.
    def _render() -> str:
        return render_markdown_html(
            text, f"/api/jobs/{job_id}/files", figure_boxes=_load_figure_boxes(job)
        )

    if not guard.acquire():
        raise HTTPException(
            429,
            "동시에 처리 중인 미리보기가 너무 많습니다 — 잠시 후 다시 시도하세요",
            headers={"Retry-After": "1"},
        )
    try:
        html = await anyio.to_thread.run_sync(_render)
    finally:
        guard.release()
    return HTMLResponse(html)


@router.delete("/jobs/{job_id}", status_code=204)
def delete_job(request: Request, job_id: str) -> Response:
    st = _state(request)
    _get_job(request, job_id)
    trash_job(st, job_id)
    return Response(status_code=204)


def trash_job(st, job_id, version=None):
    try:
        st.store.move_document(job_id, version=version)
    except OSError as exc:
        raise HTTPException(507, "휴지통 상태를 기록할 수 없습니다") from exc
    except KeyError as exc:
        raise HTTPException(404, "잡을 찾을 수 없습니다") from exc
    ev = st.cancel_events.get(job_id)
    if ev is not None:
        ev.set()
    # 이 잡의 실행 중 번역 스레드도 함께 취소 — 삭제된 디렉터리에 유료 API 호출과
    # 파일 기록을 계속하지 않게 한다 (레지스트리 정리는 _run_translate_thread finally 몫).
    with st.translate_lock:
        for (jid, _lang), task in st.translate_tasks.items():
            if jid == job_id:
                task["cancel"].set()
    st.broker.publish(job_id, "error", {
        "message": "삭제된 작업입니다", "canceled": True, "deleted": True,
    })
    _forget_job_caches(job_id)


def _answer_head_on_get_routes(api_router: APIRouter) -> int:
    """GET 라우트마다 HEAD 짝 라우트를 단다 — 이벤트 스트림(SSE) 라우트는 뺀다. 단 개수를 돌려준다.

    FastAPI GET 라우트는 HEAD를 받지 않아, 프런트엔드 정적 마운트("/")가 HEAD /api/…를 가로채
    404를 줬다(다운로드 관리자·프로브가 있는 문서를 없다고 봤다). 짝 라우트는 같은 엔드포인트·
    응답 클래스·상태 코드로 GET과 같은 헤더(Content-Type·Content-Length)를 내고, 본문은 서버
    (uvicorn)가 보내지 않는다 — FileResponse는 파일도 읽지 않는다. GET 라우트의 메서드 집합에
    HEAD를 더하지 않는 이유: OpenAPI 스키마에 같은 operationId의 head 연산이 생겨(중복 경고·
    클라이언트 생성기 오류) 스키마에서는 뺀다. 끝나지 않는 이벤트 스트림은 본문을 버려도 연결을
    붙잡으므로 짝을 달지 않는다. 메서드 이름은 HTTPMethod로 쓴다 — env 키 계약 스캐너
    (test_ci_ops_contracts)가 이 파일의 따옴표 친 대문자 4자 이상 문자열을 env 키로 센다."""
    get_routes = [
        route for route in api_router.routes
        if isinstance(route, APIRoute) and route.methods == {HTTPMethod.GET.value}
    ]
    added = 0
    for route in get_routes:
        try:
            returns = typing.get_type_hints(route.endpoint).get("return")
        except Exception:  # noqa: BLE001 — 해석할 수 없는 주석은 스트리밍으로 보지 않는다
            returns = None
        if isinstance(returns, type) and issubclass(returns, StreamingResponse):
            continue
        api_router.add_api_route(
            route.path.removeprefix(api_router.prefix),
            route.endpoint,
            methods=[HTTPMethod.HEAD.value],
            include_in_schema=False,
            name=f"{route.name}_head",
            response_class=route.response_class,
            status_code=route.status_code,
            response_model=route.response_model,
            dependencies=route.dependencies,
        )
        added += 1
    return added


# 라우트를 모두 정의한 뒤 한 번 — 이 라우터를 쓰는 모든 앱에 적용된다
_answer_head_on_get_routes(router)
