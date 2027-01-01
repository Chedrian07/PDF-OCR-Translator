"""OpenAI 호환 클라이언트 — Chat Completions·Responses API 양쪽 지원.

로컬 서버(vLLM·Ollama·llama.cpp 등)는 어느 한쪽만 지원하는 경우가 많아 api_mode
"auto"는 첫 호출에서 쓸 API를 골라 영구 래치한다. 공개 호스트는 responses를 시도하고
404/405/501이면 chat으로 간다. 로컬 주소는 chat이 먼저다 — oMLX·LM Studio는 responses에도
답하지만 그쪽으로 래치하면 SSE와 폭주 차단(_RunawayGuard)이 빠진다. 로컬 주소의 게이트웨이가
responses만 제대로 처리할 수도 있어, chat이 실패하면 responses를 한 번 보내 본다.
requests만 쓰며(런타임 기존 의존성), 실제 전송은 _post 한 메서드로 모아 테스트가
그것만 몽키패치하도록 한다.

잘림(truncation) 처리: chat `finish_reason=="length"` / responses
`status=="incomplete"`를 감지하면 같은 요청을 **max_tokens 2배로 1회 재시도**한다
(2026-07-08 합의 정책 ②). thinking 모델은 reasoning 토큰이 같은 예산에서 차감되어
effort 테이블(types.REASONING_MAX_TOKENS)로도 드물게 잘릴 수 있다.
재시도 뒤에도 잘렸으면 **잘린 출력을 반환하지 않고** TranslateOutputTruncated(유닛
단위 거부)를 던진다 — 종전처럼 잘린 출력을 돌려주면 플레이스홀더 없는 산문은 래더에
들어가지도 않고 문단 끝이 빠진 채 채택·캐시됐다(probe:MLX-02). 반복 루프·과도한
길이처럼 재시도해도 같은 결과가 뻔하면 2배 재시도 자체를 생략한다(probe:MLX-05).

스트리밍(TRANSLATE_STREAM, auto = chat 모드): SSE로 받으면 read timeout이 '토큰 사이
정지 시간'이 되어 느리지만 진행 중인 생성은 끊기지 않는다. HTTP 왕복은 헬퍼 스레드에서
돌고 호출 스레드는 0.1초마다 취소를 본다 — 취소되면 즉시 반환하고 소켓을 끊어, 서버
(mlx_lm 등)가 다음 토큰 쓰기에서 끊김을 보고 생성을 멈춘다. 비스트리밍 요청은 서버가
끝까지 생성한 뒤에야 끊김을 알 수 있다(고아 생성, probe:MLX-04). 응답 본문은
TRANSLATE_MAX_RESPONSE_MB를 넘으면 읽기를 멈춘다(라이브러리 버전과 무관한 상한) —
선언된 Content-Length를 먼저 보고, 본문은 비스트리밍·SSE 모두 고정 크기 조각(압축이면
풀린 크기)으로 읽어 청크 전송이 아닌 HTTP/1.0 스트림(mlx_lm.server)에서도 점진적으로 건다.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import socket
import ssl
import threading
import time
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from urllib.parse import unquote_plus, urlsplit, urlunsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import HTTPError as Urllib3HTTPError
from urllib3.exceptions import ProtocolError, ReadTimeoutError

from .masking import is_degenerate_repetition
from .types import (
    TranslateAPIError,
    TranslateCancelled,
    TranslateConfig,
    TranslateContentRejected,
    TranslateEmptyOutput,
    TranslateError,
    TranslateOutputTruncated,
    TranslateTimeout,
    TranslateUnitRejected,
    _base_url_host,
    _host_is_loopback,
    url_is_local,
)

logger = logging.getLogger(__name__)

# auto 모드에서 다른 API로의 폴백을 유발하는 상태코드
_FALLBACK = frozenset({404, 405, 501})
# 유닛 하나가 결정적으로 거부되는 상태코드 (입력이 너무 길거나 서버가 처리 불가).
# 인증(401/403)·엔드포인트(404)처럼 전역 원인인 코드는 여기 넣지 않는다.
_UNIT_REJECTED = frozenset({400, 413, 422})

# 접속 단계 상한 — 응답 생성이 아무리 길어도 TCP 연결 자체는 10초 안에 되거나 안 된다.
# 스칼라 timeout은 connect에도 read와 같은 값(기본 180s)을 걸어, 엔드포인트가 죽으면
# 워커 하나가 시도당 수십 초(리눅스 SYN 재시도 상한 ~127초)를 붙잡혔다. 재시도 4회 ×
# 백오프까지 더하면 잡 하나가 오류를 알리는 데 500초를 넘긴다 — 동시성을 올릴수록
# 그만큼 워커가 통째로 묶인다. read 타임아웃은 그대로라 정상 응답에는 영향이 없다.
_CONNECT_TIMEOUT_S = 10.0

# 지수 백오프의 상한. 서버가 Retry-After로 알려 준 시간은 _SERVER_WAIT_BUDGET_S까지 따른다.
_MAX_BACKOFF_S = 30.0
# 서버가 거절하는 동안 자동으로 기다리는 총시간. 분당 한도 창(60초)이 두 번 지나고도 남는다.
_SERVER_WAIT_BUDGET_S = 180.0
# 429에 쓸 만한 Retry-After가 없을 때의 첫 대기. 이후 3배씩 _MAX_BACKOFF_S까지 늘린다.
_RATE_LIMIT_MIN_WAIT_S = 1.0
# 429 대기가 끝난 뒤 요청을 하나씩 내보내는 최소 간격(실제 간격은 1–2배로 흩는다).
_RESUME_SPACING_S = 0.5
# 아무도 나아가지 못하는 동안 한 요청이 맨 앞에서 이만큼 기다려도 거절되면 줄 맨 뒤로 보낸다.
# 분당 한도라면 그 전에 풀린다.
_HEAD_WAIT_LIMIT_S = 60.0
# 물러난 뒤의 거절 직후에 다른 요청이 받아들여진 일이 이만큼 쌓이면 한도가 아니라 그 원문의 문제로
# 본다. 한 번은 마침 그때 한도가 풀린 것일 수 있다.
_PASSED_OVER_LIMIT = 3

# 잘린 출력이 '쓸 수 없을 만큼 길다'고 보는 최소 길이(문자) — _hopeless_truncation 참조.
_OVERLONG_MIN_CHARS = 2000
# 스트림 도중 폭주(반복 루프·과도한 길이) 검사 간격 — 본문이 이만큼(문자) 늘 때마다 한 번.
# longest_repetition은 12k자에 ~6ms라 30k자 출력 전체에서도 수십 번·수백 ms다.
_RUNAWAY_CHECK_EVERY = 1000

# 응답 정지(ReadTimeout) 재시도 상한 — 재시도는 같은 긴 생성의 반복이고 비스트리밍
# 서버는 끊긴 요청도 끝까지 생성한다(실측: 4회 중복, 고아 32,768토큰). 최대 1회.
_MAX_TIMEOUT_RETRIES = 1
# 헬퍼 스레드의 HTTP 왕복을 기다리는 동안 취소를 관측하는 주기(초)
_CANCEL_POLL_S = 0.1
# 본문 수신 조각 크기 — 비스트리밍·SSE 공통. 상한 검사가 이 단위로 점진적으로 걸린다.
_BODY_CHUNK = 64 * 1024
# 사용자가 off를 적었는데 본문 없이 사고가 이만큼(문자) 오면 서버가 따르지 않는 것으로 보고 알린다
_IGNORED_OFF_CHARS = 2000
# [DONE] 뒤 본문 끝(청크 종료 표시) 소진 상한 — keep-alive 연결을 풀에 돌려주려고 짧게만
# 읽는다. [DONE] 뒤에도 스트림을 열어 두는 서버에 막히지 않게 시간·바이트를 묶는다.
_DRAIN_TIMEOUT_S = 1.0
_DRAIN_MAX_BYTES = 64 * 1024
# auto 스트리밍을 서버가 거부했다고 보는 상태코드 — 같은 요청을 비스트리밍으로 1회 시도
_STREAM_REJECTED = frozenset({400, 415, 422})

# thinking 출력 표기 — 여는 태그는 선두에서만 의미가 있다(템플릿이 프롬프트 끝에
# `<think>`를 미리 넣는 Qwen3 계열은 content가 여는 태그 없이 '…</think>답'으로 온다).
_THINK_OPEN_RE = re.compile(r"^\s*<think>")
_THINK_CLOSE = "</think>"

# 생성 종료 사유의 서버별 표기(소문자 비교). 값이 없으면 정상 종료로 본다.
_FINISH_STOP = frozenset({
    "stop", "eos", "eos_token", "end_turn", "stop_sequence", "complete", "completed",
})
_FINISH_LENGTH = frozenset({"length", "max_tokens", "max_output_tokens"})
_FENCE_RE = re.compile(r"^```[^\n]*\n(.*?)```\s*$", re.DOTALL)
_TEMPERATURE_OMISSION_WARNING = (
    "번역 API가 temperature를 지원하지 않습니다 — 이 클라이언트는 "
    "temperature를 생략하고 서버 기본값을 사용합니다"
)
_RESPONSES_INPUT_LIST_WARNING = (
    "번역 API가 Responses input 목록을 요구합니다 — 이 클라이언트는 "
    "같은 원문을 user 메시지 목록 형식으로 전달합니다"
)
_DEFAULT_THINKING_WARNING = (
    "번역 API가 기본으로 붙인 thinking 끄기 요청(chat_template_kwargs)을 받지 않습니다 — "
    "이 클라이언트는 빼고 보냅니다"
)
_IGNORED_OFF_WARNING = (
    "번역 서버가 TRANSLATE_REASONING=off를 따르지 않고 계속 생각(thinking)합니다 — 시간과 토큰이 "
    "더 듭니다. 서버에서 thinking을 끄거나 다른 모델을 쓰세요"
)


def _retryable(status: int) -> bool:
    """같은 요청을 잠시 뒤 다시 보낼 만한 일시적 오류인가.

    5xx는 501(미지원)·505(HTTP 버전)만 빼고 모두 일시 장애로 본다. CDN·공급자는 표준 밖의
    코드(Cloudflare 520–524, 과부하 529)도 쓴다.
    """
    return status in (408, 429) or (status >= 500 and status not in (501, 505))


def _temperature_rejection(body: dict | str) -> tuple[bool, bool]:
    """Recognize explicit parameter rejection, never a generic HTTP 400.

    The second flag identifies a server reporting active reasoning. That must
    not hide an explicit user request to turn reasoning off.
    """
    error = body.get("error", body) if isinstance(body, dict) else body
    param = error.get("param") if isinstance(error, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    message = error.get("message", "") if isinstance(error, dict) else error
    if not isinstance(message, str):
        message = ""
    message = message.lower()
    rejected = param == "temperature" and code in ("unsupported_parameter", "unsupported_value")
    rejected = rejected or any(re.search(pattern, message) for pattern in (
        r"unsupported (?:parameter|value)\s*:?\s*['\"`]?temperature\b",
        r"(?:does not|doesn't|doesn’t) support\s+(?:the\s+)?(?:parameter\s+)?['\"`]?temperature\b",
        r"\btemperature\b.{0,40}\b(?:not supported|unsupported|not allowed)\b",
    ))
    active = bool(re.search(r"\breasoning (?:is )?(?:active|enabled)\b", message))
    return bool(rejected), active


def _responses_input_list_rejection(body: dict | str) -> bool:
    error = body.get("error", body) if isinstance(body, dict) else body
    message = error.get("message", error.get("detail", "")) if isinstance(error, dict) else error
    return isinstance(message, str) and bool(re.search(r"\binput must be a list\b", message, re.IGNORECASE))



# 공급자 콘텐츠 정책 필터의 거부 표지(소문자 비교). 상태코드로는 판정할 수 없다 — LiteLLM은
# OpenAI 추론 모델의 400 invalid_prompt를 ContentPolicyViolationError로 감싸 500으로 준다.
_CONTENT_POLICY_MARKERS = (
    "contentpolicyviolation",            # LiteLLM ContentPolicyViolationError
    "content_policy_violation",          # OpenAI code
    "invalid_prompt",                    # OpenAI 추론 모델 프롬프트 필터 code
    "flagged as potentially violating",  # 같은 필터의 메시지
    "content management policy",         # Azure OpenAI 메시지
    "responsibleaipolicyviolation",      # Azure inner code
    "content_filter",                    # Azure code
)


def _content_policy_rejection(body: dict | str) -> bool:
    """오류 본문이 콘텐츠 정책 필터의 거부인가 — 그 원문의 문제이지 엔드포인트 장애가 아니다."""
    error = body.get("error", body) if isinstance(body, dict) else body
    if isinstance(error, dict):
        text = " ".join(str(error.get(key) or "") for key in ("message", "type", "code", "detail"))
    else:
        text = str(error or "")
    text = text.lower()
    return any(marker in text for marker in _CONTENT_POLICY_MARKERS)


def _quota_exhausted(body: dict | str) -> bool:
    """기다려도 풀리지 않는 한도(크레딧·결제)인가 — 오류의 code/type으로만 판정한다.

    문구로는 가를 수 없다. Gemini 호환 API는 분당 한도에도 'exceeded your current quota'라고
    답한다.
    """
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return False
    return any(
        kind == "insufficient_quota" or kind.startswith("billing")
        for kind in (str(error.get(key) or "").lower() for key in ("code", "type"))
    )


_QUOTA_MESSAGE = (
    "번역 API 계정의 사용 한도(크레딧)가 소진됐습니다 — 공급자의 요금제·결제 설정을 확인한 뒤 "
    "다시 번역하세요. 이미 번역한 부분은 이어서 사용합니다"
)


def _retry_after(headers: dict) -> float | None:
    """Retry-After(초 또는 HTTP 날짜)를 지금부터 기다릴 초로 바꾼다. 없거나 못 읽으면 None."""
    raw = _header(headers, "Retry-After").strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        target = _http_date(raw)
        if target is None:
            return None
        # 서버와 이 컴퓨터의 시계가 달라도 맞도록 같은 응답의 Date를 기준으로 한다.
        now = _http_date(_header(headers, "Date"))
        seconds = target - (time.time() if now is None else now)
    return max(0.0, seconds) if math.isfinite(seconds) else None


def _http_date(value: str) -> float | None:
    try:
        return parsedate_to_datetime(value).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None


def _duration(seconds: float) -> str:
    total = math.ceil(seconds)
    if total < 60:
        return f"{total}초"
    minutes = math.ceil(total / 60)
    if minutes < 60:
        return f"{minutes}분"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}시간 {minutes}분" if minutes else f"{hours}시간"


def _wait_too_long(status: int, asked: float) -> TranslateAPIError:
    return (_LimitReached if status == 429 else TranslateAPIError)(
        f"번역 API가 {_duration(asked)} 뒤에 다시 요청하라고 응답했습니다 (HTTP {status}) — "
        f"자동으로 기다리는 시간({_duration(_SERVER_WAIT_BUDGET_S)})을 넘으므로 중단했습니다. "
        "그 시간이 지난 뒤 다시 번역하세요. 이미 번역한 부분은 이어서 사용합니다"
    )


def _wait_exhausted(status: int, asked: float | None, detail: str) -> TranslateAPIError:
    what = "요청 한도" if status == 429 else "일시 오류"
    last = f"(서버가 마지막으로 요청한 대기: {_duration(asked)})" if asked else ""
    return (_LimitReached if status == 429 else TranslateAPIError)(
        f"번역 API의 {what}(HTTP {status})가 자동으로 기다리는 시간"
        f"({_duration(_SERVER_WAIT_BUDGET_S)}) 안에 풀리지 않았습니다{last} — 잠시 뒤 다시 번역하거나 "
        "TRANSLATE_CONCURRENCY를 낮추세요. 이미 번역한 부분은 이어서 사용합니다. "
        f"서버 응답: {detail}"
    )


def _only_this_limited(detail: str) -> TranslateUnitRejected:
    return _UnitLimited(
        "번역 API가 다른 요청은 처리하면서 이 원문만 요청 한도(HTTP 429)로 계속 거절했습니다. "
        f"서버 응답: {detail}"
    )


def _finish_kind(reason) -> str:
    """종료 사유를 stop | length | content_filter | error로 통일한다. 모르는 값이면 ""."""
    if reason is None or reason == "":
        return "stop"
    value = str(reason).strip().lower()
    if value in _FINISH_STOP:
        return "stop"
    if value in _FINISH_LENGTH:
        return "length"
    return value if value in ("content_filter", "error") else ""


def _unknown_finish(field: str, reason) -> TranslateUnitRejected:
    # 끝까지 생성됐는지 알 수 없는 출력이라 쓰지 않는다. 이 응답만의 문제일 수 있어 유닛 단위다.
    return TranslateUnitRejected(
        f"번역 API가 알 수 없는 종료 사유({field}={str(reason)[:60]})로 응답을 끝냈습니다"
    )


class _Refusals:
    """요청 하나가 429로 거절된 이력 — 요청 한도와 그 원문만의 문제를 가르는 데 쓴다."""

    __slots__ = ("waited", "progress", "yielded", "rounds")

    def __init__(self) -> None:
        self.waited = 0.0    # 아무도 나아가지 못하는 동안 이 요청의 429로 기다린 시간
        self.progress = 0    # waited를 세기 시작한 때의 _RateGate._progress
        self.yielded = False  # 줄 맨 뒤로 물러났는가
        self.rounds: list[int] = []  # 물러난 뒤 이 요청의 429로 시작한 round


class _RateGate:
    """429를 받으면 이 클라이언트의 모든 worker가 함께 멈췄다가 차례로 재개하게 한다.

    worker마다 따로 재시도하면 같은 한도 창 안에서 저마다 횟수를 다 쓰고 잡이 실패한다.
    대기 구간(round)마다 번호를 붙여, 그 전에 떠난 요청들이 함께 받은 429는 한 번으로 센다.
    예산은 마지막 성공 뒤로 멈춘 시간과, 멈춤이 끝난 뒤 다시 거절되기까지 흐른 시간의 합이다.
    429도 늦게 올 수 있어(상류에 재시도하는 게이트웨이) 답이 없는 요청이 받아들여졌는지는 알 수
    없다. 예산이 다하면 그때 답을 기다리던 요청까지만 결과를 보고, 모두 거절되면 끝낸다.
    거절된 요청은 줄 맨 앞을 지켜, 빡빡한 한도에서도 순서대로 통과한다.
    """

    def __init__(self, workers: int) -> None:
        self._workers = max(1, workers)
        self._lock = threading.Lock()
        self._accepting = [False]  # round마다, 그때 떠난 요청이 성공했는가
        self._progress = 0       # 성공한 요청이 떠난 round 중 가장 늦은 것
        self._paused = 0.0       # 마지막 성공 뒤로 멈춘 시간의 합
        self._refusing = 0.0     # 그동안 멈춤이 끝난 뒤 다시 거절되기까지 흐른 시간의 합
        self._counted = 0.0      # 두 합에 넣은 마지막 시각
        self._last_call = -1     # 예산이 다한 round — 여기까지 떠난 요청의 답은 기다린다
        self._awaited = 0        # 그중 아직 답이 없는 요청 수
        self._until = 0.0        # 이 시각 전에는 새 요청을 보내지 않는다
        self._next_start = 0.0   # 재개 중 다음 요청의 출발 시각
        self._next_last = 0.0    # 재개 중 맨 뒤로 물러난 요청의 출발 시각
        self._resuming = 0       # 간격을 두고 내보낼 남은 요청 수
        self._waits = 0          # 성공 없이 이어진 대기 횟수
        self._queued = 0         # 출발을 기다리는 요청 수
        self._active = 0         # 응답을 기다리는 요청 수

    def enqueue(self) -> None:
        with self._lock:
            self._queued += 1

    def reserve(self, refusals: _Refusals) -> tuple[int, float]:
        """(현재 round, 출발까지 기다릴 초). 기다리는 동안 round가 바뀌면 다시 예약해야 한다."""
        with self._lock:
            now = time.monotonic()
            round_ = len(self._accepting) - 1
            if self._resuming <= 0:
                return round_, max(0.0, self._until - now)
            self._resuming -= 1
            start = max(now, self._next_last if refusals.yielded else self._next_start)
            following = start + _RESUME_SPACING_S * (1 + random.random())
            if refusals.yielded:
                self._next_last = following
            else:
                self._next_start = following
            return round_, start - now

    def depart(self, round_: int) -> bool:
        """예약한 차례에 떠난다. 기다리는 동안 새 대기가 시작됐으면 False."""
        with self._lock:
            if round_ != len(self._accepting) - 1:
                return False
            self._queued -= 1
            self._active += 1
            return True

    def give_up(self) -> None:
        """떠나지 않고 줄에서 빠진다(취소)."""
        with self._lock:
            self._queued -= 1

    def answered(self, round_: int, refused: bool) -> None:
        with self._lock:
            self._active -= 1
            if not refused:  # 받아들여진 요청에 든 시간일 수 있다
                self._counted = max(self._counted, time.monotonic())
            if round_ <= self._last_call:
                self._awaited -= 1

    def succeeded(self, round_: int) -> None:
        with self._lock:
            self._accepting[round_] = True
            self._paused = max(0.0, self._until - time.monotonic())
            self._refusing = 0.0
            self._last_call, self._awaited = -1, 0
            if round_ > self._progress:
                self._progress = round_
                self._waits = 0

    def limited(
        self, round_: int, asked: float | None, detail: str, refusals: _Refusals, queued: float,
    ) -> float | None:
        """round_에 떠난 요청이 429를 받았다. 새 대기를 시작했으면 그 초를, 아니면 None을 준다.

        queued는 그 요청이 다른 잡에 밀려 전송 차례를 기다린 시간이다 — 서버의 거절이 아니다.
        자동으로 기다릴 수 있는 시간을 넘으면 TranslateAPIError, 이 원문만 거절되면
        TranslateUnitRejected.
        """
        with self._lock:
            passed_over = sum(self._accepting[r] for r in refusals.rounds)
            if passed_over >= _PASSED_OVER_LIMIT:
                raise _only_this_limited(detail)
            if asked is not None and asked > _SERVER_WAIT_BUDGET_S:
                raise _wait_too_long(429, asked)
            exhausted = (
                _only_this_limited(detail) if passed_over else _wait_exhausted(429, asked, detail)
            )
            if round_ <= self._last_call and self._awaited <= 0:
                raise exhausted
            now = time.monotonic()
            if now > self._counted:
                if self._paused > 0:
                    self._refusing += max(0.0, now - self._counted - queued)
                self._counted = now
            pending = max(0.0, self._until - now)
            current = len(self._accepting) - 1
            if round_ != current and (asked is None or asked <= pending + 1.0):
                return None  # 이미 시작한 대기가 이 거절도 덮는다
            if refusals.progress != self._progress:
                refusals.progress, refusals.waited = self._progress, 0.0
            if not refusals.yielded and refusals.waited >= _HEAD_WAIT_LIMIT_S:
                refusals.yielded = True
                wait = max(_RATE_LIMIT_MIN_WAIT_S, asked or 0.0)  # 다른 요청을 바로 보내 본다
            elif asked is None:
                wait = min(_MAX_BACKOFF_S, _RATE_LIMIT_MIN_WAIT_S * 3 ** min(self._waits, 9))
            else:
                wait = max(_RATE_LIMIT_MIN_WAIT_S, asked)
            room = _SERVER_WAIT_BUDGET_S - self._paused + pending
            if room > pending + self._refusing and (asked is None or asked <= room):
                wait = min(wait, room)
            elif self._active <= 0:
                raise exhausted
            elif self._awaited <= 0:
                self._last_call, self._awaited = current, self._active
            self._paused += wait - pending
            self._accepting.append(False)
            if refusals.yielded:
                refusals.rounds.append(current + 1)
            self._waits += 1
            if self._active <= 0:  # 응답 중인 요청이 있으면 그것이 한도를 채우고 있을 수 있다
                refusals.waited += wait - pending
            # 같은 한도를 나눠 쓰는 다른 잡·프로세스와도 어긋나게 조금 늦춘다.
            self._until = self._counted = now + wait
            self._next_start = now + wait * (1 + 0.05 * random.random())
            self._next_last = self._next_start + self._queued * _RESUME_SPACING_S * 1.5
            self._resuming = self._workers
            return wait


def _names_thinking_field(body: dict | str) -> bool:
    """오류 본문이 thinking 끄기 필드를 지목하는가 — 상태코드로는 알 수 없다(게이트웨이는
    업스트림 400을 500으로, mlx_lm은 템플릿 오류를 404로 돌려준다)."""
    text = str(body).lower()
    return "chat_template" in text or "enable_thinking" in text


class _NeedsFallback(Exception):
    """내부용 — auto 모드에서 responses가 미지원임을 신호."""


# 아래는 로컬 auto 협상(_negotiate_local)이 원인을 구분하는 내부 하위형이다. 공개 계약은
# TranslateAPIError·TranslateUnitRejected이고, _raise_flight_error가 error_type(*args)로 복제하므로 생성자를 바꾸지 않는다.
class _EndpointMissing(TranslateAPIError):
    """404·405·501 — 이 API가 없거나 모델 ID가 틀렸다."""


class _AuthFailed(TranslateAPIError):
    """401 — 다른 API로 보내도 같은 키다. 403은 이 경로만 막힌 것일 수 있어 넣지 않는다."""


class _Unreachable(TranslateAPIError):
    """서버에 연결하지 못했다 — 다른 API로 보내도 대기만 두 배가 된다."""


class _LimitReached(TranslateAPIError):
    """429가 자동 대기 안에 풀리지 않았거나 크레딧이 소진됐다 — 다른 API로 보내도 같은 계정이다."""


class _UnitLimited(TranslateUnitRejected):
    """다른 요청은 통과하는데 이 원문만 429다 — 다른 API로 보내면 모두를 다시 멈춰 세운다."""


class _RequestCancelled(TranslateCancelled):
    """내부용 — 요청 전·진행 중에 cancel/abort를 관찰했다(공개 계약은 TranslateCancelled)."""


class _StreamErrorEvent(requests.exceptions.RequestException):
    """내부용 — 200 응답 안의 일시 장애. 전송 오류와 같은 백오프로 재시도한다."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status  # 오류 이벤트가 알린 상태코드 — 429는 한도 대기로 보낸다


class _StreamBusy(_StreamErrorEvent):
    """내부용 — 과부하·모델 언로드처럼 요청 내용과 무관한 장애. 우리가 덧붙인 필드를 의심하지 않는다."""


class _ResponseTooLarge(TranslateAPIError):
    """내부용 — 응답 본문이 TRANSLATE_MAX_RESPONSE_MB를 넘었다(공개 계약은 TranslateAPIError).

    최초 요청에서는 고장·악성 게이트웨이 신호라 잡 전체 오류로 두고, 잘림 뒤 2배 재시도
    에서만 잘림(유닛 단위)으로 바꾼다 — complete() 참조.
    """


class _ModeFlight:
    """auto 최초 협상의 결과/오류를 동시 호출자에게 한 번만 공개한다."""

    __slots__ = ("event", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.error: tuple[type[BaseException], tuple] | None = None


class _HeaderWait:
    """응답 헤더를 기다리는 연결을 다른 스레드가 끊을 수 있게 붙잡는다.

    헤더가 오면 바로 놓는다 — 그 뒤의 연결은 풀로 돌아가 다른 요청이 쓸 수 있다. 붙잡기·놓기와
    끊기를 같은 잠금 안에서 해, 늦은 취소가 남의 연결을 끊지 않는다.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sock = None
        self._aborted = False

    def hold(self, sock) -> None:
        with self._lock:
            self._sock = sock
            if self._aborted:
                _shutdown_connection(sock)

    def release(self) -> None:
        with self._lock:
            self._sock = None

    def abort(self) -> None:
        with self._lock:
            self._aborted = True
            _shutdown_connection(self._sock)


# requests에는 요청별 정보를 연결까지 넘길 통로가 없다 — 전송 스레드마다 하나씩 둔다.
_transfer_local = threading.local()


class _HeldConnection:
    """요청을 보내고 헤더를 기다리는 동안 이 스레드의 _HeaderWait에 소켓을 맡기는 연결."""

    def _hold(self) -> None:
        wait = getattr(_transfer_local, "wait", None)
        if wait is not None and self.sock is not None:
            wait.hold(self.sock)

    def connect(self) -> None:
        super().connect()
        self._hold()

    def request(self, *args, **kwargs) -> None:
        self._hold()  # 풀에서 꺼낸 연결은 connect를 거치지 않는다
        super().request(*args, **kwargs)

    def getresponse(self):
        try:
            return super().getresponse()
        finally:
            wait = getattr(_transfer_local, "wait", None)
            if wait is not None:
                wait.release()


class _HeldHTTPConnection(_HeldConnection, HTTPConnection):
    pass


class _HeldHTTPSConnection(_HeldConnection, HTTPSConnection):
    pass


class _HeldHTTPPool(HTTPConnectionPool):
    ConnectionCls = _HeldHTTPConnection


class _HeldHTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _HeldHTTPSConnection


_HELD_POOLS = {"http": _HeldHTTPPool, "https": _HeldHTTPSPool}


class _TransportAdapter(HTTPAdapter):
    """헤더 대기를 끊을 수 있고, 로컬 서버에는 환경의 프록시를 쓰지 않는 전송 계층.

    프록시 환경 변수는 루프백·사설 주소도 예외로 두지 않아, 모델 다운로드용 프록시로 원문과
    API 키가 나갔다. 사설망 서버도 여기서 막는다 — 세션의 trust_env는 루프백에서만 끈다
    (_new_session). 리디렉션도 여기를 지나므로 요청마다 실제 주소로 판정한다.
    """

    def init_poolmanager(self, *args, **kwargs) -> None:
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = _HELD_POOLS

    def proxy_manager_for(self, proxy, **kwargs):
        manager = super().proxy_manager_for(proxy, **kwargs)
        if not proxy.lower().startswith("socks"):  # SOCKS는 전용 연결 클래스를 쓴다
            manager.pool_classes_by_scheme = _HELD_POOLS
        return manager

    def send(self, request, *args, **kwargs):
        if url_is_local(request.url):
            kwargs["proxies"] = {}
            request.headers.pop("Proxy-Authorization", None)
        return super().send(request, *args, **kwargs)


def _new_session(base_url: str) -> requests.Session:
    session = requests.Session()
    adapter = _TransportAdapter()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    if _host_is_loopback(_base_url_host(base_url)):
        # 이 컴퓨터의 서버에는 .netrc도 쓰지 않는다(Q&A의 _LOCAL_TRUST_ENV와 같은 경계) — 켜 두면
        # requests가 우리 Authorization 헤더를 .netrc의 계정으로 바꾼다. trust_env를 끄면 환경의
        # CA 묶음(사설 인증서) 설정도 무시되므로 그 값만 먼저 옮긴다.
        session.verify = session.merge_environment_settings(
            "https://localhost", {}, True, None, None,
        )["verify"]
        session.trust_env = False
    return session


def _normalize_base_url(raw: str) -> str:
    url = raw.strip().rstrip("/")
    # 빈 포트 교정: "https://host:/v1" → "https://host/v1" (사용자 .env 실측)
    url = re.sub(r"^(https?://[^/]+?):(?=/|$)", r"\1", url)
    # origin만 적은 일반적인 OPENAI_BASE_URL도 수용한다. 기존의 /v1 또는
    # 공급자별 커스텀 경로는 절대 바꾸지 않고, path가 정말 비었을 때만 /v1을
    # 붙인다. query/fragment는 그대로 보존한다.
    parts = urlsplit(url)
    if parts.scheme in ("http", "https") and parts.netloc and not parts.path:
        url = urlunsplit((parts.scheme, parts.netloc, "/v1", parts.query, parts.fragment))
    return url


def _endpoint_url(base_url: str, path: str) -> str:
    """base의 query/fragment 앞에 API path를 붙인다 (문자열 이어붙이기 금지)."""
    parts = urlsplit(base_url)
    endpoint_path = f"{parts.path.rstrip('/')}/{path.lstrip('/')}"
    return urlunsplit((parts.scheme, parts.netloc, endpoint_path, parts.query, parts.fragment))


class OpenAICompatClient:
    def __init__(
        self,
        cfg: TranslateConfig,
        *,
        request_semaphore: threading.Semaphore | None = None,
        transport_group=None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        self.cfg = cfg
        self.base_url = _normalize_base_url(cfg.base_url)
        self._credentials = _credential_literals(cfg)
        self.session = _new_session(self.base_url)
        self._chat_first = url_is_local(self.base_url)
        self._request_semaphore = request_semaphore
        self._transport_group = transport_group
        self.before_send: Callable[[str], None] | None = None
        self._cancel_check = cancel_check
        self._latched: str | None = None  # auto 확정 모드 (인스턴스 수명 동안 유지)
        self._mode_lock = threading.Lock()  # _latched/_mode_flight 상태만 짧게 보호
        self._mode_flight: _ModeFlight | None = None
        self.api_mode_used = "" if cfg.api_mode == "auto" else cfg.api_mode
        # auto 스트리밍 래치 — None=미확인, True=스트림 성공, False=서버가 거부해 비스트리밍
        self._stream_ok: bool | None = None
        # Responses store:false 래치 — False면 서버가 store 파라미터를 거부해 빼고 보낸다
        self._store_ok: bool | None = None
        # Only moves to True, under _mode_lock; concurrent successful requests
        # must not restore a parameter another request already proved unsupported.
        self._temperature_disabled = False
        self._responses_input_list = False
        self._gate = _RateGate(cfg.concurrency)
        self._slot = threading.local()  # queued: 이 스레드의 요청이 전송 차례를 기다린 초
        # 기본 thinking 끄기(cfg.default_reasoning) — 사용자의 선택이 아니라서 서버가 받지 않으면
        # 뺀다. _ok는 이 필드를 실은 요청이 성공한 적이 있음(이후의 무관한 400을 필드 탓으로
        # 돌리지 않는다), _refused는 더 싣지 않음. 둘 다 True로만 바뀐다.
        self._default_thinking = (
            bool(cfg.default_reasoning) and not cfg.reasoning
            and cfg.effective_reasoning_style == "chat_template_kwargs"
            and "chat_template_kwargs" not in cfg.extra_body_dict
        )
        self._default_thinking_ok = False
        self._default_thinking_refused = False
        # chat으로 고정한 뒤 거부된 유닛을 responses로도 보내 볼까 — 그 API가 못 쓰는 것이면 False
        self._responses_rescue = self._chat_first
        self._off_ignored = False  # 서버가 사용자의 off를 따르지 않는 것을 봤다

    def set_cancel_check(self, check: Callable[[], bool] | None) -> None:
        """엔진의 cancel+abort predicate를 주입한다 (사용자 제공 client와 호환용 선택 API)."""
        self._cancel_check = check

    @property
    def temperature_omitted(self) -> bool:
        with self._mode_lock:
            disabled = self._temperature_disabled
        return disabled or (self.cfg.temperature == "none" and "temperature" not in self.cfg.extra_body_dict)

    @property
    def compatibility_warnings(self) -> tuple[str, ...]:
        with self._mode_lock:
            warnings = []
            if self._temperature_disabled:
                warnings.append(_TEMPERATURE_OMISSION_WARNING)
            if self._responses_input_list:
                warnings.append(_RESPONSES_INPUT_LIST_WARNING)
            if self._off_ignored:
                warnings.append(_IGNORED_OFF_WARNING)
            return tuple(warnings)

    @property
    def responses_input_list(self) -> bool:
        with self._mode_lock:
            return self._responses_input_list

    def _raise_if_cancelled(self) -> None:
        check = self._cancel_check
        if check is not None and check():
            raise _RequestCancelled("번역 요청이 취소되었습니다")

    def _wait_or_cancel(self, seconds: float) -> None:
        """재시도 backoff를 잘게 기다려 취소 뒤 새 요청이 나가지 않게 한다."""
        wait = max(0.0, float(seconds))
        if self._cancel_check is None:
            time.sleep(wait)
            return
        deadline = time.monotonic() + wait
        while True:
            self._raise_if_cancelled()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.1, remaining))

    def _enter_gate(self, refusals: _Refusals) -> int:
        """요청 한도 대기가 끝나고 이 요청의 차례가 될 때까지 기다린다. 떠나는 round를 준다."""
        self._gate.enqueue()
        while True:
            round_, wait = self._gate.reserve(refusals)
            if wait > 0:
                try:
                    self._wait_or_cancel(wait)
                except BaseException:
                    self._gate.give_up()
                    raise
            if self._gate.depart(round_):
                return round_

    def _rate_limited(
        self, round_: int, headers: dict, body: dict | str, refusals: _Refusals,
    ) -> None:
        """429 하나를 공동 대기에 알린다 — 기다릴 수 없으면 TranslateAPIError."""
        wait = self._gate.limited(
            round_, _retry_after(headers), _body_preview(body, self._credentials), refusals,
            getattr(self._slot, "queued", 0.0),
        )
        if wait is not None:
            asked = _header(headers, "Retry-After")
            logger.warning(
                "번역 API 요청 한도(HTTP 429) — 이 잡의 요청을 %.1fs 멈춘 뒤 차례로 재개%s",
                wait, f" (Retry-After: {asked[:60]})" if asked else "",
            )

    @staticmethod
    def _raise_flight_error(error: tuple[type[BaseException], tuple]) -> None:
        error_type, error_args = error
        try:
            cloned = error_type(*error_args)
        except TypeError as clone_error:
            raise TranslateAPIError("번역 API 초기 모드 협상에 실패했습니다") from clone_error
        raise cloned

    # ── 전송 심(seam) — 테스트는 이 메서드만 몽키패치 ──────────────────
    def _post(self, path: str, payload: dict) -> tuple[int, dict | str, dict]:
        """(status, body(json이면 dict 아니면 str), headers) 반환.

        payload["stream"]이 참이면 SSE를 받아 비스트리밍과 같은 모양의 dict로 조립한다
        (choices[0].message.content·finish_reason·usage) — 파서와 테스트가 한 모양만 본다.
        """
        url = _endpoint_url(self.base_url, path)
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        return self._exchange(url, payload, headers)

    def _exchange(self, url: str, payload: dict, headers: dict) -> tuple[int, dict | str, dict]:
        """Only the transport can release a slot once it has taken ownership.

        On cancellation the caller returns at once and shuts the connection down,
        which also ends the transfer. Only a transfer that is still connecting
        (at most _CONNECT_TIMEOUT_S) stays counted after its caller left.
        """
        check = self._cancel_check
        abort = threading.Event()
        done = threading.Event()
        header_wait = _HeaderWait()
        box: dict = {"header_wait": header_wait}
        semaphore = self._request_semaphore

        def transfer():
            try:
                self._raise_if_cancelled()
                return self._transfer(url, payload, headers, abort, box)
            finally:
                if semaphore is not None:
                    semaphore.release()

        def run() -> None:
            try:
                box["result"] = transfer()
            except BaseException as exc:
                box["error"] = exc
            finally:
                done.set()

        if semaphore is not None:
            started = time.monotonic()
            while not semaphore.acquire(timeout=_CANCEL_POLL_S):
                self._raise_if_cancelled()
            self._slot.queued = time.monotonic() - started
        if check is None:
            return transfer()
        try:
            thread = threading.Thread(target=run, daemon=True, name="translate-http")
            if self._transport_group is None:
                thread.start()
            else:
                self._transport_group.start_transfer(thread)
        except BaseException:
            if semaphore is not None:
                semaphore.release()
            raise
        deadline = time.monotonic() + self.cfg.timeout_s
        while not done.wait(_CANCEL_POLL_S):
            canceled = check()
            # Streaming read deadlines are idle timeouts. Slow but healthy
            # token streams must not inherit the first-header deadline.
            if canceled or ("resp" not in box and time.monotonic() >= deadline):
                abort.set()
                header_wait.abort()
                _shutdown_socket(box.get("resp"))
                if canceled:
                    raise _RequestCancelled("번역 요청이 취소되었습니다")
                raise requests.exceptions.ReadTimeout("translation request deadline exceeded")
        if "error" in box:
            raise box["error"]
        return box["result"]

    def _transfer(
        self, url: str, payload: dict, headers: dict, abort: threading.Event, box: dict,
    ) -> tuple[int, dict | str, dict]:
        """실제 POST + 본문 수신(스트리밍이면 SSE 조립). 응답 크기 상한을 강제한다."""
        _transfer_local.wait = box.get("header_wait")
        try:
            if self.before_send:
                self.before_send(url)
            resp = self.session.post(
                url, json=payload, headers=headers, stream=True, allow_redirects=False,
                # (connect, read) — min은 timeout_s를 10초 미만으로 줄인 설정을 존중한다.
                # stream=True라 read는 '바이트 사이 정지 시간' 상한이다.
                timeout=(min(_CONNECT_TIMEOUT_S, self.cfg.timeout_s), self.cfg.timeout_s),
            )
        finally:
            _transfer_local.wait = None
        box["resp"] = resp
        try:
            if abort.is_set():  # 헤더가 막 도착한 순간 취소됐다 — 서버에 끊김을 알린다
                raise _RequestCancelled("번역 요청이 취소되었습니다")
            status = resp.status_code
            hdrs = dict(resp.headers)
            ctype = _header(hdrs, "Content-Type").lower()
            if status == 200 and payload.get("stream") and "text/event-stream" in ctype:
                return status, self._read_sse(resp, hdrs, abort, _prompt_text(payload)), hdrs
            return status, _decode_body(self._read_body(resp, hdrs, abort)), hdrs
        except requests.exceptions.ConnectionError as exc:
            # stream=True 본문 수신 중 read timeout은 requests가 ConnectionError로 감싼다 —
            # 응답 정지와 연결 끊김을 구분해야 재시도 정책·안내가 맞는다.
            if _is_read_timeout(exc):
                raise requests.exceptions.ReadTimeout(str(exc)) from exc
            raise
        finally:
            resp.close()

    def _cap_bytes(self) -> int:
        return self.cfg.max_response_mb * 1024 * 1024

    def _too_large(self) -> TranslateAPIError:
        return _ResponseTooLarge(
            f"번역 API 응답이 상한({self.cfg.max_response_mb}MB)을 넘어 읽기를 중단했습니다 — "
            "게이트웨이 이상이 아니라면 TRANSLATE_MAX_RESPONSE_MB를 올리세요"
        )

    def _check_declared(self, hdrs: dict) -> None:
        """선언된 Content-Length가 상한을 넘으면 본문을 읽기 전에 거절한다."""
        declared = _header(hdrs, "Content-Length")
        if declared.isdigit() and int(declared) > self._cap_bytes():
            raise self._too_large()

    def _read_body(self, resp, hdrs: dict, abort: threading.Event) -> bytes:
        cap = self._cap_bytes()
        self._check_declared(hdrs)
        buf = bytearray()
        for chunk in resp.iter_content(_BODY_CHUNK):
            if abort.is_set():
                raise _RequestCancelled("번역 요청이 취소되었습니다")
            buf += chunk
            if len(buf) > cap:
                raise self._too_large()
        return bytes(buf)

    def _read_sse(
        self, resp, hdrs: dict, abort: threading.Event, prompt: str | None = None,
    ) -> dict:
        """SSE(chat.completion.chunk) 스트림을 비스트리밍 응답 모양의 dict로 조립한다.

        고정 크기(_BODY_CHUNK)로 읽는다. 종전 iter_content(chunk_size=None)은 청크 전송이
        아닌 응답(HTTP/1.0·Connection: close — mlx_lm.server 형식)을 EOF까지 한 번에 읽고
        urllib3의 압축 해제 상한도 꺼, 끝없이 보내는 서버에는 상한 검사가 본문 전체를
        메모리에 올린 뒤에야 돌았다(translate-1). 파서는 [DONE] 전에는 부분 출력을 쓰지
        않으므로 조각이 묶여 와도 결과·지연은 같다.

        prompt(요청의 사용자 입력)를 주면 본문이 폭주하는지 도중에 본다(_RunawayGuard) — 이미
        쓸 수 없게 된 출력이면 [DONE]을 기다리지 않고 TranslateOutputTruncated로 끝내고, 호출자가
        연결을 닫아 서버 생성도 멈춘다.
        """
        cap = self._cap_bytes()
        self._check_declared(hdrs)
        acc = _StreamAccumulator(self._credentials)
        explicit_off = self.cfg.reasoning == "off"  # 기본값(default_reasoning)은 알릴 것이 아니다
        guard = _RunawayGuard(prompt) if prompt is not None else None
        lines = _LineBuffer()
        received = 0
        chunks = resp.iter_content(_BODY_CHUNK)
        for chunk in chunks:
            if abort.is_set():
                raise _RequestCancelled("번역 요청이 취소되었습니다")
            if not chunk:
                continue
            received += len(chunk)
            if received > cap:
                raise self._too_large()
            for line in lines.feed(chunk):
                if acc.feed(line):
                    if acc.error is None:
                        _drain_after_done(resp, chunks, abort)
                    return acc.body()
                if explicit_off and not acc.content_chars:
                    self._note_ignored_off(acc.reasoning_chars)
            if guard is not None:
                guard.check(acc)
        acc.feed(lines.rest())
        acc.feed(b"")  # 마지막 이벤트 경계
        if not acc.complete:
            raise requests.exceptions.ChunkedEncodingError(
                "번역 API 스트림이 완료 신호 없이 끊겼습니다"
            )
        return acc.body()

    def _note_ignored_off(self, reasoning_chars: int) -> None:
        """사용자가 끈 thinking을 서버가 계속한다 — 클라이언트마다 한 번 알리기만 한다.

        스트림을 끊거나 2배 재시도를 건너뛰지 않는다. off를 무시해도 결국 답하는 서버가 있고,
        끊으면 나뉜 조각도 그만큼 생각해 지금 되는 번역이 원문으로 남는다.
        """
        if self._off_ignored or reasoning_chars <= _IGNORED_OFF_CHARS:
            return
        with self._mode_lock:
            if self._off_ignored:
                return
            self._off_ignored = True
        logger.warning(_IGNORED_OFF_WARNING)

    # ── 공개 API ───────────────────────────────────────────────────
    def complete(self, system: str, user: str, *, max_tokens: int) -> str:
        """번역문을 반환한다. 잘림이 남으면 TranslateOutputTruncated(유닛 단위 거부).

        잘린 출력은 어떤 경로로도 반환하지 않는다 — 호출자가 캐시·게시하지 않게.
        오류 문구에서는 설정된 자격 증명 원문을 가린다(_credential_literals).
        """
        try:
            return self._complete(system, user, max_tokens)
        except TranslateError as e:
            if self._credentials:
                e.args = tuple(
                    _redact_literals(arg, self._credentials) if isinstance(arg, str) else arg
                    for arg in e.args
                )
            raise

    def _complete(self, system: str, user: str, max_tokens: int) -> str:
        text, truncated = self._complete_once(system, user, max_tokens)
        if not truncated:
            return text  # 빈 응답은 _parse가 TranslateEmptyOutput으로 이미 raise
        # 잘림(finish_reason=length / responses incomplete) — 예산 2배로 1회 재시도.
        if self.cfg.max_tokens_param == "none":
            # max_tokens를 안 보내는 설정이면 재시도는 같은 요청의 반복이다. mlx_lm은
            # 이때 서버 기본 --max-tokens 512에서 자른다(probe:MLX-02).
            logger.warning(
                "번역 API 출력 잘림 — TRANSLATE_MAX_TOKENS_PARAM=none이라 서버 기본 상한에서"
                " 잘렸고 재시도할 수 없습니다"
            )
            raise self._truncated(text, None, "max_tokens 미전송 — 서버 기본 상한")
        hopeless = _hopeless_truncation(text, user)
        if hopeless:
            # 온도 0 greedy 루프는 2배 예산도 끝까지 태운다(실측 8192→16384 연속 루프).
            logger.warning("번역 API 출력 잘림 — %s, 2배 재시도 생략", hopeless)
            raise self._truncated(text, max_tokens, hopeless)
        logger.warning("번역 API 출력 잘림 — max_tokens %d→%d로 1회 재시도", max_tokens, max_tokens * 2)
        try:
            retry_text, retry_truncated = self._complete_once(system, user, max_tokens * 2)
        except TranslateUnitRejected as e:
            # 2배 예산이 서버 상한을 넘어 400 등 — 그 유닛의 원인은 여전히 잘림이다.
            # 연결 실패·5xx 같은 전역 오류는 그대로 전파한다(엔드포인트 문제).
            raise self._truncated(text, max_tokens, f"2배 재시도 거부: {e}") from e
        except _ResponseTooLarge as e:
            # 2배 예산의 thinking 스트림이 응답 상한을 넘었다(xhigh 163,840토큰 ≈ 53MB SSE >
            # 기본 32MB) — 최초 응답이 이미 잘림을 보였으니 원인은 여전히 잘림이다. 종전에는
            # 상한 오류가 잘림 처리를 우회해 잡 전체가 실패했다(translate-6).
            raise self._truncated(text, max_tokens, "2배 재시도 응답이 응답 상한을 넘음") from e
        if not retry_truncated:
            return retry_text
        why = _hopeless_truncation(retry_text, user) or "2배 예산에서도 잘림"
        raise self._truncated(retry_text or text, max_tokens * 2, why)

    def _truncated(self, text: str, budget: int | None, why: str) -> TranslateOutputTruncated:
        if not text:
            # 본문이 한 글자도 없다 = thinking이 예산을 다 썼다 → 서버측 안내
            return TranslateOutputTruncated(_exhausted_message(self.cfg))
        where = f"max_tokens({budget})" if budget else "서버 상한"
        return TranslateOutputTruncated(
            f"번역 API 출력이 {where}에서 잘렸습니다({why}) — 잘린 번역은 쓰지 않습니다"
        )

    def _complete_once(self, system: str, user: str, max_tokens: int) -> tuple[str, bool]:
        """1회 완성 시도 — (텍스트, 잘림 여부) 반환. auto 모드 폴백/래치 담당."""
        if self.cfg.api_mode != "auto":
            return self._send(
                self.cfg.api_mode, system, user, max_tokens, allow_fallback=False,
            )

        # concurrency worker들이 모두 _latched=None을 보고 /responses를 중복 probe하지
        # 않게 첫 capability negotiation을 single-flight한다. 성공 뒤 각 유닛 요청은
        # lock 밖에서 병렬로 흐르고, 최초 probe가 전역 원인(연결·인증·5xx)으로 실패하면
        # 그 시점의 동시 대기자 모두 같은 오류를 받아 죽은 endpoint를 직렬로 다시 두드리지
        # 않는다. owner 유닛 고유의 거부(TranslateUnitRejected)는 공개하지 않는다 — 대기자는
        # 각자 자기 요청으로 협상한다(translate-7).
        owner = False
        with self._mode_lock:
            flight = self._mode_flight
            if flight is not None and flight.event.is_set() and flight.error is not None:
                self._raise_flight_error(flight.error)
            mode = self._latched
            if mode is None and flight is None:
                flight = self._mode_flight = _ModeFlight()
                owner = True

        if not owner and flight is not None:
            # Event.wait 자체는 cancel을 모르므로 짧게 끊는다. owner는 모든 경로에서
            # result/error를 공개한 뒤 반드시 set한다.
            while not flight.event.wait(0.1):
                self._raise_if_cancelled()
            if flight.error is not None:
                self._raise_flight_error(flight.error)
            with self._mode_lock:
                mode = self._latched
            if mode is None:
                # owner의 실패가 그 유닛 고유의 거부(400·빈 출력·시간 초과 등)였다 — 협상
                # 결과가 없으니 이 유닛의 요청으로 직접(병렬로) 협상한다. 그 오류를 복제하면
                # 요청을 보내지도 않은 유닛이 같은 사유로 거부·강등됐다.
                return self._negotiate(system, user, max_tokens)
            return self._send_latched(mode, system, user, max_tokens)

        if mode is not None:
            return self._send_latched(mode, system, user, max_tokens)

        try:
            return self._negotiate(system, user, max_tokens)
        except TranslateUnitRejected:
            raise  # 유닛 단위 거부 — 대기자에게 공개하지 않는다(위 대기자 분기 참조)
        except BaseException as exc:
            flight.error = (type(exc), exc.args)
            raise
        finally:
            flight.event.set()
            if flight.error is not None or self._latched is None:
                # 이미 flight 참조를 얻은 동시 대기자들은 같은 오류를 받되, 나중의
                # 순차 호출은 새 협상을 허용한다. 일시 500/연결 오류 하나를 client
                # 수명 전체에 영구 래치하면 glossary 실패 뒤 본 번역도 회복할 수 없다.
                with self._mode_lock:
                    if self._mode_flight is flight:
                        self._mode_flight = None

    def _send_latched(self, mode: str, system: str, user: str, max_tokens: int) -> tuple[str, bool]:
        """고정된 API로 보낸다. 로컬 chat이 유닛을 거부하면(400·413·422) responses로 한 번 보내 본다.

        vLLM(0.16까지)의 chat은 입력 + max_tokens가 컨텍스트를 넘으면 400이지만 responses는 출력
        상한을 남은 만큼 줄여 받는다 — chat이 먼저가 되면서 큰 유닛만 원문으로 남지 않게 한다.
        """
        try:
            return self._send(mode, system, user, max_tokens, allow_fallback=False)
        except TranslateUnitRejected as exc:
            # 잘림·빈 출력·시간 초과·정책 거부·이 원문만의 429(하위형)는 API를 바꿔도 같다
            if type(exc) is not TranslateUnitRejected or mode != "chat" or not self._responses_rescue:
                raise
            error = exc
        try:
            return self._send("responses", system, user, max_tokens, allow_fallback=True)
        except (TranslateCancelled, TranslateContentRejected, _LimitReached):
            raise  # 풀리지 않는 한도는 이 유닛이 아니라 잡의 문제다 — 원문으로 채우고 넘어가지 않는다
        except TranslateUnitRejected:
            pass  # 이 유닛은 responses도 받지 않는다
        except (_NeedsFallback, TranslateAPIError):
            self._responses_rescue = False
        raise error  # except 밖에서 — _negotiate_local과 같은 이유

    def _negotiate(self, system: str, user: str, max_tokens: int) -> tuple[str, bool]:
        """auto 협상 1회 — 먼저 쓸 API를 보내고 404/405/501이면 다른 쪽을 쓴다(모듈 설명 참조).

        responses가 200이면 responses로 래치한다. 유닛 단위 거부(4xx·빈 출력·시간 초과)는
        래치 없이 그대로 올린다 — 다음 호출이 다시 협상한다. 로컬 주소는 순서가 반대다.
        """
        if self._chat_first:
            return self._negotiate_local(system, user, max_tokens)
        try:
            result = self._send("responses", system, user, max_tokens, allow_fallback=True)
        except _NeedsFallback:
            with self._mode_lock:
                self._latched = "chat"
                self.api_mode_used = "chat"
            return self._send("chat", system, user, max_tokens, allow_fallback=False)
        with self._mode_lock:
            self._latched = "responses"
            self.api_mode_used = "responses"
        return result

    def _negotiate_local(self, system: str, user: str, max_tokens: int) -> tuple[str, bool]:
        """로컬 주소의 auto 협상 1회 — chat을 보내고, 실패하면 responses를 한 번 보내 본다."""
        try:
            result = self._send("chat", system, user, max_tokens, allow_fallback=False)
        except (
            TranslateCancelled, TranslateTimeout, TranslateOutputTruncated,
            TranslateContentRejected, _AuthFailed, _Unreachable, _LimitReached, _UnitLimited,
        ):
            raise  # API를 바꿔도 결과가 같거나 대기만 길어진다
        except TranslateAPIError as exc:
            error = chat_error = exc
        else:
            with self._mode_lock:
                self._latched = self.api_mode_used = "chat"
            return result
        try:
            result = self._send("responses", system, user, max_tokens, allow_fallback=True)
        except (TranslateCancelled, _LimitReached):
            raise
        except _NeedsFallback:
            pass  # responses도 없다 — chat 오류가 모델 ID 안내까지 담고 있다
        except TranslateAPIError as exc:
            if isinstance(chat_error, _EndpointMissing):
                error = exc  # chat이 없는 서버다 — 실제로 답한 쪽의 오류가 원인이다
        else:
            with self._mode_lock:
                if self._latched is None:  # 함께 협상한 다른 유닛이 chat으로 성공했으면 그쪽을 둔다
                    self._latched = self.api_mode_used = "responses"
            return result
        raise error  # except 밖에서 올린다 — 자격 증명을 가리기 전의 오류가 원인 사슬에 붙지 않게

    # ── 내부 ────────────────────────────────────────────────────────

    def _use_stream(self, mode: str) -> bool:
        """이 요청을 SSE로 받을까 — responses 모드는 비스트리밍(이벤트 형식이 다르다)."""
        if mode != "chat" or self.cfg.stream == "off":
            return False
        return self.cfg.stream == "on" or self._stream_ok is not False

    def _carries_default_thinking(self, payload: dict) -> bool:
        return self._default_thinking and "chat_template_kwargs" in payload

    def _refuse_default_thinking(self) -> None:
        with self._mode_lock:
            warn = not self._default_thinking_refused
            self._default_thinking_refused = True
        if warn:
            logger.warning(_DEFAULT_THINKING_WARNING)

    def _without_default_thinking(
        self, payload: dict, body: dict | str, *, rejected: bool,
    ) -> dict | None:
        """실패한 요청을 기본 thinking 끄기 없이 다시 보낼 본문 — 그럴 이유가 없으면 None.

        본문이 필드를 지목하면 바로 확정한다. 아니면 이 필드로 성공한 적이 없을 때만 의심하고
        (rejected), 확정은 빼고 보낸 요청이 성공한 뒤에 한다(_send).
        """
        if not self._carries_default_thinking(payload):
            return None
        if _names_thinking_field(body):
            self._refuse_default_thinking()
        elif not rejected or self._default_thinking_ok:
            return None
        return {key: value for key, value in payload.items() if key != "chat_template_kwargs"}

    def _build_payload(
        self, mode: str, system: str, user: str, max_tokens: int, *, stream: bool = False,
        default_thinking: bool = True,
    ) -> dict:
        cfg = self.cfg
        temp_ok = cfg.temperature != "none"
        if mode == "responses":
            p: dict = {"model": cfg.model, "instructions": system, "input": user}
            if self._store_ok is not False:
                # Responses는 store 생략 시 true — OpenAI는 응답 객체를 30일 보관하고 oMLX는
                # 원문+번역을 SSD에 최근 1000건까지 평문 영속한다(mlx-integration-2).
                # Q&A 클라이언트와 같은 store:false 약속을 번역 경로에도 지킨다.
                p["store"] = False
            if temp_ok:
                p["temperature"] = float(cfg.temperature)
            if cfg.max_tokens_param != "none":
                p["max_output_tokens"] = max_tokens
        else:
            p = {
                "model": cfg.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if temp_ok:
                p["temperature"] = float(cfg.temperature)
            if cfg.max_tokens_param == "max_tokens":
                p["max_tokens"] = max_tokens
            elif cfg.max_tokens_param == "max_completion_tokens":
                p["max_completion_tokens"] = max_tokens
            if stream:
                # include_usage: 마지막 청크에 usage를 싣는다(OpenAI·vLLM·mlx_lm 공통).
                # mlx_lm은 stream_options가 있으면 include_usage 키를 반드시 읽는다.
                p["stream"] = True
                p["stream_options"] = {"include_usage": True}
        reasoning = cfg.reasoning
        if default_thinking and self._default_thinking and not self._default_thinking_refused:
            reasoning = cfg.default_reasoning
        _apply_reasoning(p, mode, reasoning, cfg.effective_reasoning_style)
        _merge_extra_body(p, cfg.extra_body_dict)
        with self._mode_lock:
            if self._temperature_disabled:
                p.pop("temperature", None)
            if mode == "responses" and self._responses_input_list:
                p["input"] = [{"role": "user", "content": [{"type": "input_text", "text": user}]}]
        return p

    def _send(
        self, mode: str, system: str, user: str, max_tokens: int, allow_fallback: bool
    ) -> tuple[str, bool]:
        path = "responses" if mode == "responses" else "chat/completions"
        payload = self._build_payload(
            mode, system, user, max_tokens, stream=self._use_stream(mode),
        )
        attempt = 0
        timeouts = 0
        stream_probe = False  # auto 스트리밍이 거부돼 같은 요청을 비스트리밍으로 재시도 중
        store_probe = False   # store 파라미터가 거부돼 store 없이 재시도 중
        policy_retries = 0    # 콘텐츠 정책 거부 뒤 같은 요청을 다시 보낸 횟수
        server_wait = 0.0     # 5xx·408의 Retry-After를 따라 기다린 시간의 합
        refusals = _Refusals()
        default_probe = False  # 기본 thinking 끄기만 빼고 같은 요청을 재시도 중
        while True:
            self._raise_if_cancelled()
            round_ = self._enter_gate(refusals)
            refused = False
            headers: dict = {}
            failure: Exception | None = None  # 200 본문에 실려 온 오류
            try:
                try:
                    status, body, headers = self._post(path, payload)
                    refused = status == 429
                    if status == 200 and _is_error_body(mode, body):
                        failure = _stream_error(
                            body["error"], self._credentials,
                            "스트림 오류" if "stream_stats" in body else "오류 응답(HTTP 200)",
                        )
                        refused = isinstance(failure, _StreamErrorEvent) and failure.status == 429
                    elif status == 200:
                        result = self._parse(mode, body)
                except _StreamErrorEvent as e:
                    refused = e.status == 429
                    raise
                finally:
                    self._gate.answered(round_, refused)
                if failure is not None:
                    # 429는 필드가 아니라 한도의 문제다 — 바로 다시 보내지 않고 아래에서 함께 기다린다.
                    plain = None if refused else self._without_default_thinking(
                        payload, body, rejected=type(failure) is TranslateUnitRejected,
                    )
                    if plain is None:
                        raise failure
                    payload = plain
                    default_probe = True
                    continue
                if status == 200:
                    self._gate.succeeded(round_)
            except _RequestCancelled:
                raise
            except TranslateUnitRejected as e:
                self._gate.succeeded(round_)  # 이 원문만 거부됐다 — 요청 한도는 풀려 있다
                # 끄기를 받고도 답을 reasoning 필드에 넣는 서버가 있다(vLLM의 Qwen3 +
                # deepseek_r1 파서) — 이 필드로 답을 받은 적이 없으면 빼고 한 번 더 보낸다.
                plain = (
                    self._without_default_thinking(payload, "", rejected=True)
                    if isinstance(e, TranslateEmptyOutput) else None
                )
                if plain is None:
                    raise
                payload = plain
                default_probe = True
                continue
            except requests.exceptions.ReadTimeout as e:
                # 응답 정지 — 스트리밍이면 토큰 사이, 비스트리밍이면 대기열+생성 전체가
                # timeout_s를 넘었다. 재시도는 같은 긴 생성의 반복이라 최대 1회만 한다.
                if timeouts < min(_MAX_TIMEOUT_RETRIES, self.cfg.max_retries):
                    timeouts += 1
                    wait = self._backoff({}, attempt)
                    logger.warning(
                        "번역 API 응답 시간 초과(%gs) — %.1fs 후 재시도 (%d/%d)",
                        self.cfg.timeout_s, wait, timeouts, _MAX_TIMEOUT_RETRIES,
                    )
                    self._wait_or_cancel(wait)
                    continue
                raise TranslateTimeout(
                    f"번역 API 응답 시간 초과 — {self.cfg.timeout_s:g}초 동안 응답이 없었습니다"
                    " (TRANSLATE_TIMEOUT_S, 서버 대기열·생성 속도 확인)"
                ) from e
            except requests.RequestException as e:
                # ConnectionError·Timeout뿐 아니라 본문 수신 중 끊김(ChunkedEncodingError·
                # ContentDecodingError 등 RequestException 계열, ConnectionError 비상속)도
                # 일시적 네트워크 결함이므로 같은 백오프로 재시도한다. 스트림 중간의 일시
                # 장애 이벤트(_StreamErrorEvent)도 같다. HTTP 상태코드 분기는 _post가 응답을
                # 반환한 경우(아래)라 이 절과 무관하다.
                stream_error = isinstance(e, _StreamErrorEvent)
                if stream_error and e.status == 429:
                    self._rate_limited(round_, headers, str(e), refusals)
                    continue
                if attempt < self.cfg.max_retries:
                    wait = self._backoff({}, attempt)
                    logger.warning(
                        "번역 API %s — %.1fs 후 재시도 (%d/%d)",
                        "오류 응답" if stream_error else f"연결 오류({type(e).__name__})",
                        wait, attempt + 1, self.cfg.max_retries,
                    )
                    self._wait_or_cancel(wait)
                    attempt += 1
                    continue
                unreachable = not stream_error and _is_unreachable(e)
                if not unreachable and not isinstance(e, _StreamBusy):
                    # 이름을 대지 않는 500이나 끊김으로 거부하는 서버도 있다 — 포기하기 전에
                    # 우리가 덧붙인 필드를 빼고 한 번만 더 보낸다.
                    plain = self._without_default_thinking(payload, "", rejected=True)
                    if plain is not None:
                        payload = plain
                        default_probe = True
                        continue
                if stream_error:
                    raise TranslateAPIError(str(e)) from e
                # requests 예외 문구에는 요청 URL(쿼리 포함)·호스트·포트가 그대로 있다 — 이
                # 문구는 state.json·SSE로 무인증 노출되므로 원인만 고정 문구로 요약하고,
                # 상세는 쿼리를 가린 채 서버 로그에만 남긴다(security-2). 원인 사슬은 끊는다
                # (from None): 호출자의 logger.exception이 traceback에 requests·urllib3 예외를
                # 쿼리째 찍어 OPENAI_BASE_URL의 쿼리 자격증명이 로그에 평문으로 남았다
                # (security-1). 원인 요약(_transport_reason)은 여기서 이미 계산했다.
                logger.warning(
                    "번역 API 연결 실패 — 재시도 소진: %s", _redact_query(str(e)),
                )
                raise (_Unreachable if unreachable else TranslateAPIError)(
                    f"번역 API 연결 실패({_transport_reason(e)}) — "
                    "OPENAI_BASE_URL과 서버 실행·네트워크 상태를 확인하세요"
                ) from None

            if status == 200:
                if not result[0]:
                    pass  # 본문 없이 잘렸다 — 이 필드가 통하는지 알 수 없다
                elif self._carries_default_thinking(payload):
                    self._default_thinking_ok = True
                elif default_probe and not self._default_thinking_ok:
                    self._refuse_default_thinking()
                if store_probe:
                    self._store_ok = False
                    logger.warning(
                        "번역 API가 store 파라미터를 거부했습니다 — 이 잡은 store 없이 보냅니다"
                        " (서버의 응답 보관 정책을 확인하세요)"
                    )
                elif "store" in payload:
                    self._store_ok = True
                if stream_probe:
                    self._stream_ok = False
                    logger.warning(
                        "번역 API가 스트리밍 요청을 거부했습니다 — 이 잡은 비스트리밍으로 진행합니다"
                        " (TRANSLATE_STREAM=0으로 고정 가능)"
                    )
                elif payload.get("stream"):
                    self._stream_ok = True
                return result
            if _quota_exhausted(body):
                raise _LimitReached(_QUOTA_MESSAGE)
            if _content_policy_rejection(body):
                # 원문이 공급자 콘텐츠 정책 필터에 걸렸다 — 상태코드(LiteLLM은 500)와 무관하게
                # 이 유닛의 거부다. 일시 장애로 재시도하면 같은 자리에서 잡 전체가 실패했다.
                # 같은 프롬프트가 다음 요청에서는 통과하기도 해서(실측: 통과했던 6천 자 유닛이
                # 다음 실행에서 걸림) 백오프 없이 한 번만 다시 보낸다.
                if policy_retries < min(1, self.cfg.max_retries):
                    policy_retries += 1
                    logger.warning("번역 API 콘텐츠 정책 거부(HTTP %d) — 같은 요청을 1회 다시 보냅니다", status)
                    continue
                raise TranslateContentRejected(
                    f"번역 API가 이 원문을 콘텐츠 정책 위반 가능성으로 거부했습니다 (HTTP {status})"
                )
            temperature_rejected, reasoning_active = (
                _temperature_rejection(body) if status == 400 else (False, False)
            )
            if temperature_rejected and "temperature" in payload:
                if self.cfg.reasoning == "off" and reasoning_active:
                    raise TranslateAPIError(
                        "번역 API가 reasoning=off 요청 뒤에도 reasoning이 활성화됐다고 응답했습니다"
                        " — TRANSLATE_REASONING_STYLE을 확인하세요"
                    )
                with self._mode_lock:
                    warn = not self._temperature_disabled
                    self._temperature_disabled = True
                if warn:
                    logger.warning(_TEMPERATURE_OMISSION_WARNING)
                # The removed field also bounds this compatibility retry: a
                # repeated temperature rejection falls through to the real error.
                payload = {key: value for key, value in payload.items() if key != "temperature"}
                continue
            if (
                status == 400 and mode == "responses" and isinstance(payload.get("input"), str)
                and _responses_input_list_rejection(body)
            ):
                with self._mode_lock:
                    warn = not self._responses_input_list
                    self._responses_input_list = True
                if warn:
                    logger.warning(_RESPONSES_INPUT_LIST_WARNING)
                payload = {
                    **payload,
                    "input": [{"role": "user", "content": [{"type": "input_text", "text": user}]}],
                }
                continue
            if status == 429:
                # 횟수가 아니라 시간으로 센다 — 한도 창은 보통 1분이라 재시도 몇 번으로는 못 넘는다.
                self._rate_limited(round_, headers, body, refusals)
                continue
            # 가장 먼저 빼 볼 것은 우리가 덧붙인 필드다.
            plain = self._without_default_thinking(
                payload, body, rejected=status in _STREAM_REJECTED and not temperature_rejected,
            )
            if plain is not None:
                payload = plain
                default_probe = True
                continue
            if (
                payload.get("stream") and self.cfg.stream == "auto"
                and self._stream_ok is None and status in _STREAM_REJECTED
                and not temperature_rejected
            ):
                # 스트리밍(stream_options 등)을 모르는 엄격한 서버일 수 있다 — 같은 요청을
                # 비스트리밍으로 1회 보내 보고, 그게 성공하면 이 클라이언트는 비스트리밍으로
                # 래치한다. 비스트리밍도 같은 오류면 원래 오류 처리로 간다(유닛 거부 등).
                # 기본 thinking 끄기를 빼도 거부됐으면 그 필드가 원인인지 알 수 없다 — 이 요청에는
                # 되살리지 않되, 성공해도 래치하지 않고 다음 유닛이 다시 가린다.
                payload = self._build_payload(
                    mode, system, user, max_tokens, stream=False,
                    default_thinking=self._carries_default_thinking(payload),
                )
                default_probe = False
                stream_probe = True
                continue
            if (
                "store" in payload and self._store_ok is None
                and status in _STREAM_REJECTED and "store" in str(body).lower()
                and not temperature_rejected
            ):
                # store를 모르는 엄격한 Responses 구현 — 빼고 1회 재시도, 성공하면 래치.
                payload = {k: v for k, v in payload.items() if k != "store"}
                store_probe = True
                default_probe = False
                continue
            if allow_fallback and status in _FALLBACK:
                raise _NeedsFallback()
            if status in (401, 403):
                raise (_AuthFailed if status == 401 else TranslateAPIError)(
                    "번역 API 인증 실패 — OPENAI_API_KEY를 확인하세요"
                )
            if status == 404 and mode == "chat":
                raise _EndpointMissing(_not_found_message(self.cfg.model, body, self._credentials))
            if _retryable(status) and attempt < self.cfg.max_retries:
                wait = self._backoff(headers, attempt)
                if (asked := _retry_after(headers)) is not None:
                    server_wait += asked
                    if asked > _SERVER_WAIT_BUDGET_S:
                        raise _wait_too_long(status, asked)
                    if server_wait > _SERVER_WAIT_BUDGET_S:
                        raise _wait_exhausted(
                            status, asked, _body_preview(body, self._credentials),
                        )
                ra = _header(headers, "Retry-After")[:60] or None
                logger.warning(
                    "번역 API HTTP %d — %.1fs 후 재시도 (%d/%d)%s",
                    status, wait, attempt + 1, self.cfg.max_retries,
                    f" (Retry-After: {ra})" if ra is not None else "",
                )
                self._wait_or_cancel(wait)
                attempt += 1
                continue
            if status == 500:
                # 429·502·503은 필드를 거부하는 응답이 아니다 — 이름 없는 500만 의심한다.
                plain = self._without_default_thinking(payload, body, rejected=True)
                if plain is not None:
                    payload = plain
                    default_probe = True
                    continue
            # 재시도 불가 4xx는 결정적 거부 — 같은 요청을 다시 보내도 같은 자리에서
            # 죽는다. 엔진이 유닛 단위로 강등(래더 → 원문 유지)할 수 있게 구분한다.
            if status in _UNIT_REJECTED:
                raise TranslateUnitRejected(
                    f"번역 API 오류 (HTTP {status}): {_body_preview(body, self._credentials)}"
                )
            raise (_EndpointMissing if status in _FALLBACK else TranslateAPIError)(
                f"번역 API 오류 (HTTP {status}): {_body_preview(body, self._credentials)}"
            )

    def _backoff(self, headers: dict, attempt: int) -> float:
        asked = _retry_after(headers)
        if asked is not None:
            return asked  # 상한은 호출자가 _SERVER_WAIT_BUDGET_S로 건다
        return min(_MAX_BACKOFF_S, float(3 ** attempt))  # 1 → 3 → 9 → 27 → 30

    def _parse(self, mode: str, body: dict | str) -> tuple[str, bool]:
        """(텍스트, 잘림 여부) 반환. 잘림 = chat finish_reason이 길이 상한(_finish_kind) /
        responses status=="incomplete" (미제공 서버는 False — 종전과 동일 동작).
        생성이 오류로 끝났으면 _StreamErrorEvent로 재시도하고, 모르는 종료 사유는 유닛만 거부한다.
        빈 응답은 오류지만, 잘려서 빈 경우(reasoning이 예산 소진)는 재시도 대상이므로
        raise하지 않고 ("", True)로 넘긴다."""
        if not isinstance(body, dict):
            raise TranslateAPIError(
                f"번역 API 응답 파싱 실패: {_body_preview(body, self._credentials)}"
            )
        try:
            if body.get("error") and _content_policy_rejection(body):
                raise TranslateContentRejected("번역 API가 이 원문을 콘텐츠 정책으로 거부했습니다")
            if mode == "responses":
                status = body.get("status")
                details = body.get("incomplete_details")
                if isinstance(details, dict) and details.get("reason") == "content_filter":
                    raise TranslateContentRejected("번역 API가 이 원문을 콘텐츠 정책으로 거부했습니다")
                if isinstance(status, str):
                    status = status.lower()
                if status == "failed":
                    raise _generation_failed(None, "status=failed", self._credentials)
                if status not in (None, "completed", "incomplete"):
                    raise _unknown_finish("status", status)
                output = body.get("output", [])
                if not isinstance(output, list) or not all(isinstance(item, dict) for item in output):
                    raise ValueError
                message_status = [item.get("status") for item in output if item.get("type") == "message"]
                for reason in message_status:
                    if reason not in (None, "completed", "incomplete"):
                        raise _unknown_finish("status", reason)
                truncated = status == "incomplete" or "incomplete" in message_status
                ot = body.get("output_text")
                if ot is not None and not isinstance(ot, str):
                    raise ValueError
                if isinstance(ot, str) and ot.strip():
                    text = ot
                else:
                    text = _parse_responses_output(body.get("output", []))
            else:
                choice = body["choices"][0]
                reason = choice.get("finish_reason")
                finish = _finish_kind(reason)
                if finish == "content_filter":
                    raise TranslateContentRejected("번역 API가 이 원문을 콘텐츠 정책으로 거부했습니다")
                if finish == "error":
                    raise _generation_failed(
                        choice.get("error"), "finish_reason=error", self._credentials,
                    )
                if not finish:
                    raise _unknown_finish("finish_reason", reason)
                truncated = finish == "length"
                text = choice["message"]["content"]
                if text is not None and not isinstance(text, (str, list)):
                    raise ValueError
        except (KeyError, IndexError, TypeError, AttributeError, ValueError) as e:
            raise TranslateAPIError(
                f"번역 API 응답 파싱 실패: {_body_preview(body, self._credentials)}"
            ) from e
        text = _postprocess(text)
        if not text and not truncated:
            # 사고만 내고 끝났거나 빈 문자열 — 같은 프롬프트(온도 0)면 같은 결과라 유닛 단위.
            raise TranslateEmptyOutput("번역 API가 빈 응답을 반환했습니다")
        return text, truncated


class _LineBuffer:
    """받은 바이트 조각을 줄 단위로 나눈다(줄 끝 CR 제거) — 전체 비용이 받은 바이트에 선형.

    종전에는 조각마다 누적 버퍼를 새로 이어 붙이고 처음부터 다시 split해, 개행 없는 줄이
    길어질수록 CPU가 제곱으로 늘었다(8MB에 9초 — 데이터가 계속 와 read timeout도 걸리지
    않는다, translate-8). 새로 붙은 구간에서만 개행을 찾고, 완성된 줄들은 한 번만 자른다.
    """

    __slots__ = ("_buf", "_scan")

    def __init__(self) -> None:
        self._buf = bytearray()
        self._scan = 0  # 이 위치 앞에는 개행이 없다

    def feed(self, chunk: bytes) -> list[bytes]:
        buf = self._buf
        buf += chunk
        end = buf.rfind(b"\n", self._scan)
        if end < 0:
            self._scan = len(buf)
            return []
        complete = bytes(buf[:end])
        del buf[:end + 1]
        self._scan = len(buf)  # 마지막 개행 뒤 조각에는 개행이 없다
        return [line.rstrip(b"\r") for line in complete.split(b"\n")]

    def rest(self) -> bytes:
        """개행으로 끝나지 않은 마지막 줄."""
        return bytes(self._buf).rstrip(b"\r")


class _StreamAccumulator:
    """chat.completion.chunk SSE 이벤트를 모아 비스트리밍 응답 모양으로 만든다.

    delta.content만 본문으로 잇고 reasoning/reasoning_content는 길이만 센다(사고 과정은
    번역문이 아니다). 스트림 중간의 {"error": …}는 비스트리밍의 200 오류 본문과 같은 모양으로
    넘겨 _send가 한곳에서 분류한다 — 부분 출력을 번역문으로 돌려주지 않는다.
    """

    def __init__(self, credentials: tuple[str, ...] = ()) -> None:
        self.credentials = credentials  # 오류 문구에서 가릴 설정 원문(_credential_literals)
        self.data: list[bytes] = []
        self.parts: list[str] = []
        self.content_chars = 0
        self.reasoning_chars = 0
        self.finish_reason: str | None = None
        self.usage: dict | None = None
        self.error = None  # 스트림 중간 오류 이벤트의 error 값
        self.done = False

    @property
    def complete(self) -> bool:
        return self.done or self.finish_reason is not None

    def feed(self, line: bytes) -> bool:
        """SSE 한 줄을 먹인다. [DONE]을 만나면 True(더 읽을 필요 없음)."""
        if not line:
            self._dispatch()
            return self.done
        if line.startswith(b":"):
            return False  # 주석 — mlx_lm의 prefill keepalive 등
        name, _, value = line.partition(b":")
        if name == b"data":
            self.data.append(value[1:] if value.startswith(b" ") else value)
        return False

    def _dispatch(self) -> None:
        if not self.data:
            return
        text = b"\n".join(self.data).decode("utf-8", "replace").strip()
        self.data = []
        if text == "[DONE]":
            self.done = True
            return
        try:
            event = json.loads(text)
        except ValueError as e:
            raise TranslateAPIError(
                f"번역 API 스트림 파싱 실패: {_body_preview(text, self.credentials)}"
            ) from e
        if not isinstance(event, dict):
            raise TranslateAPIError("번역 API 스트림 형식이 올바르지 않습니다")
        if event.get("error"):
            self.error = event["error"]
            self.done = True
            return
        if isinstance(event.get("usage"), dict):
            self.usage = event["usage"]
        choices = event.get("choices", [])
        if not isinstance(choices, list) or not all(isinstance(choice, dict) for choice in choices):
            raise TranslateAPIError("번역 API 스트림 선택 항목이 올바르지 않습니다")
        for choice in choices:
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or choice.get("message") or {}
            if isinstance(delta, dict):
                content = delta.get("content")
                if content:
                    piece = _content_text(content)
                    self.parts.append(piece)
                    self.content_chars += len(piece)
                # vLLM 0.11–0.15는 같은 사고를 두 필드에 함께 싣는다 — 한 번만 센다
                self.reasoning_chars += max(
                    len(delta[key]) if isinstance(delta.get(key), str) else 0
                    for key in ("reasoning_content", "reasoning")
                )
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
        if _finish_kind(self.finish_reason) == "error":
            # 오류 객체 없이 생성이 실패로 끝났다 — 여기까지의 부분 출력은 번역문이 아니다.
            raise _generation_failed(None, "finish_reason=error", self.credentials, "스트림 오류")

    def body(self) -> dict:
        if self.error is not None:
            return {"error": self.error, "stream_stats": {"reasoning_chars": self.reasoning_chars}}
        return {
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "".join(self.parts)},
                "finish_reason": self.finish_reason,
            }],
            "usage": self.usage or {},
            "stream_stats": {"reasoning_chars": self.reasoning_chars},
        }


class _RunawayGuard:
    """스트림 도중 이미 쓸 수 없게 된 출력을 알아채 생성을 일찍 끊는다.

    소형 모델의 반복 루프는 max_tokens까지 생성한 뒤에야 거부됐다 — 로컬 0.8B 번역에서 요청
    415건 중 29건이 8192토큰을 끝까지 태워 전체 요청 시간의 75%를 썼다(P4 실앱). 같은 출력은
    끝까지 받아도 쓰이지 않는다: 루프는 늘기만 하고, 본문의 반복이 프롬프트(원문 포함)의 반복보다
    길면 출력 게이트(원문 대비 반복)도 거부하며, 프롬프트의 4배를 넘는 본문은 길이비 게이트를
    반드시 넘는다. 그래서 본문이 프롬프트의 2배를 넘은 뒤부터 _RUNAWAY_CHECK_EVERY자마다
    그 둘을 확인한다. 본문은 _postprocess를 거친 것이다 — reasoning을 분리하지 않는 서버의
    긴 <think>…는 답이 아니므로 세지 않는다(정상 사고 뒤의 답을 끊지 않게).

    길이 기준은 답이 사고와 **구분될 때만** 쓴다 — content에 `</think>`가 왔거나(그 뒤가 답),
    서버가 reasoning을 별도 필드로 보낸다(content가 곧 답). 템플릿이 `<think>`를 프롬프트 끝에
    미리 넣는 thinking 모델(Qwen3·QwQ·R1 distill)을 reasoning 분리 없이 서빙하면 content가 여는
    태그 없이 사고로 시작해, `</think>`가 오기 전에는 사고와 답을 가를 수 없다. 그 사고를 답으로
    세어 '입력의 4배'로 끊었더니 정상 사고 뒤의 답까지 잃고 콜드 런 잡 전체가 실패했다(감사
    delta-pdf-translate-1). 그런 출력은 반복 루프만 본다 — 루프는 사고든 답이든 쓸 수 없다.
    길이로 끊지 않은 출력도 완료 뒤 엔진의 길이비 게이트가 판정한다(느릴 뿐 틀리지 않는다).
    """

    def __init__(self, prompt: str) -> None:
        self.prompt = prompt
        self.overlong = max(4 * len(prompt), _OVERLONG_MIN_CHARS)
        self.next_check = max(2 * len(prompt), _OVERLONG_MIN_CHARS)

    def check(self, acc: "_StreamAccumulator") -> None:
        if acc.content_chars < self.next_check:
            return
        self.next_check = acc.content_chars + _RUNAWAY_CHECK_EVERY
        raw = "".join(acc.parts)
        text = _postprocess(raw)
        # 답이 사고와 구분되는가 — `</think>` 뒤이거나, 사고가 reasoning 필드로 따로 왔다
        delimited = _THINK_CLOSE in raw or acc.reasoning_chars > 0
        if is_degenerate_repetition(text, self.prompt):
            why = "반복 루프에 빠져"
        elif delimited and len(text) > self.overlong:
            why = "입력의 4배를 넘어"
        else:
            return
        logger.warning("번역 API 출력이 %s %d자에서 스트림을 끊음 — 잘린 번역은 쓰지 않습니다",
                       why, len(text))
        raise TranslateOutputTruncated(
            f"번역 API 출력이 {why} {len(text):,}자에서 생성을 끊었습니다 — 잘린 번역은 쓰지 않습니다"
        )


def _prompt_text(payload: dict) -> str:
    """요청의 사용자 입력(원문이 든 프롬프트) — _RunawayGuard의 기준."""
    messages = payload.get("messages")
    if isinstance(messages, list):
        return "".join(
            message["content"] for message in messages
            if isinstance(message, dict) and message.get("role") == "user"
            and isinstance(message.get("content"), str)
        )
    value = payload.get("input")
    return value if isinstance(value, str) else ""


def _status_code(value) -> int | None:
    """오류 객체의 code/status — 정수 또는 숫자 문자열만 HTTP 상태코드로 본다."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


# 스트림 오류 객체의 type/code 문자열 중 '그 입력이 거부됐다'는 뜻 — 유닛 단위 거부로 본다.
# prefill_memory_*(oMLX)는 프롬프트가 메모리에 안 들어간 것이라 유닛을 나누면 통과한다.
_STREAM_UNIT_ERROR_KINDS = ("invalid_request", "context_length", "prefill_memory")


def _generation_failed(
    err, finish: str, credentials: tuple[str, ...] = (), where: str = "응답 오류",
) -> Exception:
    """생성이 오류로 끝난 응답 — 오류 객체가 있으면 그 코드로, 없으면 일시 장애로 분류한다."""
    if err:
        return _stream_error(err, credentials, where)
    return _StreamErrorEvent(f"번역 API {where}: 생성이 오류로 끝났습니다({finish})")


def _is_error_body(mode: str, body: dict | str) -> bool:
    """HTTP 200인데 오류인 본문인가 — oMLX는 헤더를 먼저 보내 이후의 실패가 200으로 온다.

    error를 함께 실어도 끝까지 온 답(stop)은 종전처럼 답으로, 예산에서 잘린 답(length)은 잘림으로,
    콘텐츠 필터는 정책 거부로 다룬다(_parse). finish_reason이 없으면 오류 앞의 부분 출력일 수 있어
    오류로 본다.
    """
    if not isinstance(body, dict) or not body.get("error"):
        return False
    if mode == "chat":
        try:
            choice = body["choices"][0]
            finish = _finish_kind(choice["finish_reason"] or "error")
            if finish == "content_filter":
                return False
            return not (finish in ("stop", "length") and _postprocess(choice["message"]["content"]))
        except (KeyError, IndexError, TypeError):
            pass
    return True


def _stream_error(
    err, credentials: tuple[str, ...] = (), where: str = "스트림 오류",
) -> Exception:
    """200 응답 안의 {"error": …}(스트림 이벤트·JSON 본문)를 HTTP 상태코드와 같은 정책으로
    분류한다(translate-5).

    OpenRouter·LiteLLM 같은 게이트웨이는 스트림이 시작된 뒤의 공급자 장애를 HTTP 200 본문
    안의 오류 이벤트로 보낸다. 종전에는 이를 재시도 없는 API 오류로 올려, 비스트리밍이면
    502로 와 재시도됐을 일시 장애 한 번에 잡 전체가 실패했다.
      * 콘텐츠 정책 거부(코드와 무관) → 유닛 거부(TranslateContentRejected)
      * oMLX의 모델 언로드·관리자 중단(invalid_request_error인데 code 없음) → 일시 장애
      * 400·413·422 또는 invalid_request·context_length 유형 → 유닛 거부
      * 401·403 → 인증 실패(전역), 그 밖의 재시도 불가 4xx → 전역 API 오류
      * 소진된 크레딧·결제 한도 → 전역 API 오류
      * 5xx·408·코드 없음 → 일시 장애로 보고 백오프 재시도, 429 → 요청 한도 대기
        (둘 다 _StreamErrorEvent)
    """
    detail = _body_preview({"error": err}, credentials)
    if _quota_exhausted({"error": err}):
        return _LimitReached(_QUOTA_MESSAGE)
    if _content_policy_rejection({"error": err}):
        return TranslateContentRejected(f"번역 API가 이 원문을 콘텐츠 정책 위반 가능성으로 거부했습니다 ({where})")
    status = None
    kind = ""
    if isinstance(err, dict):
        if not err.get("code") and str(err.get("message") or "").lower().startswith("request aborted"):
            return _StreamBusy(f"번역 API {where}: {detail}")
        status = _status_code(err.get("code"))
        if status is None:
            status = _status_code(err.get("status"))
        kind = f"{err.get('type') or ''} {err.get('code') or ''}".lower()
        if status is None and "rate_limit" in kind:
            status = 429
    if status in _UNIT_REJECTED or (status != 429 and any(k in kind for k in _STREAM_UNIT_ERROR_KINDS)):
        return TranslateUnitRejected(f"번역 API {where}: {detail}")
    if status in (401, 403):
        return (_AuthFailed if status == 401 else TranslateAPIError)(
            "번역 API 인증 실패 — OPENAI_API_KEY를 확인하세요"
        )
    if status is not None and 400 <= status < 500 and not _retryable(status):
        return TranslateAPIError(f"번역 API {where}: {detail}")
    busy = status is not None and _retryable(status) and status != 500
    return (_StreamBusy if busy else _StreamErrorEvent)(f"번역 API {where}: {detail}", status)


def _error_detail(body: dict | str, credentials: tuple[str, ...] = ()) -> str:
    """오류 본문의 서버 메시지 — JSON {"error": "…"|{"message": "…"}}일 때만."""
    if not isinstance(body, dict):
        return ""
    err = body.get("error")
    if isinstance(err, dict):
        err = err.get("message") or err.get("code") or ""
    return _redact_literals(str(err or body.get("detail") or ""), credentials)[:300]


def _not_found_message(model: str, body: dict | str, credentials: tuple[str, ...] = ()) -> str:
    """chat 404 진단 — 경로가 없는 것인지 모델 ID가 틀린 것인지 구분한다(probe:MLX-07).

    종전에는 모든 404를 'OPENAI_BASE_URL이 /v1까지 포함하는지 확인'으로 바꾸고 서버
    본문을 버렸다. mlx_lm은 모르는 모델 ID에 404 + {"error": …}를 내고 그 사이 현재
    모델을 언로드하므로, 사용자는 URL만 고치며 헤맸다. JSON 오류 본문이 있으면 모델
    ID 문제로 안내하고 서버 메시지를 보여 준다. 순수 'Not Found'만 경로 문제로 본다.
    """
    detail = _error_detail(body, credentials)
    if detail:
        return (
            f"번역 API가 404를 반환했습니다 — 모델 ID(OPENAI_MODEL/TRANSLATE_MODEL={model})가 "
            "서버의 /v1/models 목록과 다를 수 있습니다(mlx_lm.server는 default_model 또는 "
            f"/v1/models의 id 그대로). 서버 응답: {detail}"
        )
    return "번역 API 엔드포인트 없음 — OPENAI_BASE_URL이 /v1까지 포함하는지 확인하세요"


def _header(headers: dict, name: str) -> str:
    """헤더 값을 대소문자 무관하게 찾는다 — dict(resp.headers)는 서버가 보낸 표기를 그대로
    키로 쓴다. mlx_lm.server는 'Content-type'을 보내 SSE 판정이 빗나갔다(실측)."""
    wanted = name.lower()
    for key, value in headers.items():
        if str(key).lower() == wanted:
            return str(value)
    return ""


def _decode_body(raw: bytes) -> dict | str:
    """비스트리밍 본문 — JSON이면 파싱 결과, 아니면 텍스트(오류 미리보기용)."""
    text = raw.decode("utf-8", "replace")
    try:
        return json.loads(text)
    except ValueError:
        return text


_QUERY_RE = re.compile(r"\?[^\s'\"()<>]*")


def _redact_query(text: str) -> str:
    """URL 쿼리 문자열을 가린다 — base URL 쿼리에 자격증명을 싣는 게이트웨이 설정 대비."""
    return _QUERY_RE.sub("?<redacted>", text)


# 이보다 짧은 설정 값은 가리지 않는다 — 테스트 더미 키('sk-x')·'tenant=x' 같은 짧은 값을 가리면
# 오류 문구의 평범한 글자까지 지워진다. 실제 키·토큰은 훨씬 길다.
_MIN_CREDENTIAL_LEN = 6


def _credential_literals(cfg: TranslateConfig) -> tuple[str, ...]:
    """오류 문구에서 가릴 설정 원문 — API 키, base URL 쿼리 값(인코딩 전후)·userinfo 비밀번호.

    상류 오류 본문(HTTP 4xx 미리보기·스트림 오류 이벤트·404 진단)은 state.json을 거쳐 무인증
    /translate/state·SSE로 나간다. 게이트웨이가 요청 URL·헤더를 오류 본문에 되울리면 쿼리 키나
    API 키가 함께 나가므로, 클라이언트 경계(complete)에서 이 값들을 '<redacted>'로 바꾼다."""
    found = {cfg.api_key or ""}
    try:
        parts = urlsplit(cfg.base_url or "")
        found.add(parts.password or "")
    except ValueError:  # 형식 오류 URL — 클라이언트가 요청 때 같은 오류로 실패한다
        return ()
    for pair in parts.query.split("&"):
        raw = pair.partition("=")[2]
        found.update((raw, unquote_plus(raw)))
    # 긴 것부터 바꾼다 — 한 값이 다른 값을 품어도 남는 조각이 없게
    return tuple(sorted((v for v in found if len(v) >= _MIN_CREDENTIAL_LEN), key=len, reverse=True))


def _redact_literals(text: str, literals: tuple[str, ...]) -> str:
    for value in literals:
        text = text.replace(value, "<redacted>")
    return text


def _os_error_in(exc: BaseException) -> OSError | None:
    """requests → urllib3(MaxRetryError.reason) → 소켓 오류로 이어지는 원인 사슬의 OS 오류."""
    queue: list[BaseException] = [exc]
    seen: set[int] = set()
    while queue and len(seen) < 16:
        cur = queue.pop(0)
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, OSError) and not isinstance(cur, requests.RequestException):
            return cur
        reason = getattr(cur, "reason", None)
        linked = [*cur.args, reason, cur.__cause__, cur.__context__]
        queue.extend(x for x in linked if isinstance(x, BaseException))
    return None


def _transport_reason(exc: BaseException) -> str:
    """연결 오류 원인의 사용자용 요약 — 주소·쿼리를 담지 않는 고정 문구만 쓴다."""
    if isinstance(exc, requests.exceptions.SSLError):
        return "TLS 오류"
    if isinstance(exc, requests.exceptions.ProxyError):
        return "프록시 오류"
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return "연결 시간 초과"
    if isinstance(exc, requests.exceptions.ChunkedEncodingError):
        return "응답 수신 중 연결 끊김"
    if isinstance(exc, requests.exceptions.ContentDecodingError):
        return "응답 압축 해제 실패"
    if isinstance(exc, (requests.exceptions.InvalidURL, requests.exceptions.MissingSchema,
                        requests.exceptions.InvalidSchema)):
        return "잘못된 URL"
    cause = _os_error_in(exc)
    if isinstance(cause, socket.gaierror):
        return "호스트 이름을 찾을 수 없음"
    if isinstance(cause, ssl.SSLError):
        return "TLS 오류"
    if isinstance(cause, ConnectionRefusedError):
        return "연결 거부"
    if isinstance(cause, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
        return "연결 끊김"
    if isinstance(cause, TimeoutError):
        return "시간 초과"
    if cause is not None and cause.errno:
        return os.strerror(cause.errno)  # 'Network is unreachable' 등 — 주소를 담지 않는다
    return type(exc).__name__


def _is_unreachable(exc: BaseException) -> bool:
    """요청이 서버에 닿지 못했는가(거부·DNS·TLS·프록시·잘못된 URL).

    연결된 뒤 응답 도중 끊긴 것은 아니다 — 그 요청 형식만 처리하지 못하는 서버일 수 있다.
    """
    if isinstance(exc, requests.exceptions.ConnectionError):
        return not (exc.args and isinstance(exc.args[0], ProtocolError))
    return isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.InvalidURL,
                            requests.exceptions.MissingSchema, requests.exceptions.InvalidSchema))


def _is_read_timeout(exc: BaseException) -> bool:
    """requests가 ConnectionError로 감싼 urllib3 ReadTimeoutError인가."""
    inner = exc.args[0] if exc.args else None
    return isinstance(inner, ReadTimeoutError) or "Read timed out" in str(exc)


def _response_socket(resp):
    """응답이 읽고 있는 소켓 — urllib3 내부 속성에 기대므로 못 찾으면 None."""
    raw = getattr(resp, "raw", None)
    sock = getattr(getattr(raw, "_connection", None), "sock", None)
    if sock is None:
        fp = getattr(getattr(raw, "_fp", None), "fp", None)
        sock = getattr(getattr(fp, "raw", None), "_sock", None)
    return sock


def _shutdown_socket(resp) -> None:
    """진행 중인 응답의 소켓을 끊는다 — 서버는 다음 토큰 쓰기에서 끊김을 보고 생성을 멈춘다.

    다른 스레드가 recv에 막혀 있어도 shutdown(SHUT_RDWR)은 즉시 깨운다(close만으로는
    리눅스에서 깨지 않는다). 연결 반납(close)은 읽던 헬퍼 스레드가 finally에서 한다 —
    여기서 반납하면 다른 워커가 아직 읽히는 중인 연결을 재사용할 수 있다.
    urllib3 내부 속성에 기대므로 찾지 못하면 조용히 넘어간다(헬퍼가 다음 청크에서 끊는다).
    """
    _shutdown_connection(_response_socket(resp))


def _shutdown_connection(sock) -> None:
    # HTTPS 프록시 안의 TLS(SSLTransport)는 소켓을 감싼 객체다.
    raw = getattr(sock, "socket", sock)
    if not isinstance(raw, socket.socket):
        return
    try:
        # SSLSocket.shutdown은 TLS 상태를 먼저 지워, 보내는 중인 스레드가 평문을 쓸 수 있다.
        socket.socket.shutdown(raw, socket.SHUT_RDWR)
    except OSError:
        pass


def _drain_after_done(resp, chunks, abort: threading.Event) -> None:
    """[DONE] 뒤 남은 본문(청크 종료 표시)을 짧게 읽어 연결을 keep-alive 풀로 돌려준다.

    requests는 본문을 끝까지 읽지 않은 응답을 close()에서 소켓째 닫는다. [DONE]에서 바로
    반환하면 종료 청크(0\\r\\n\\r\\n)가 소켓에 남아, 원격 HTTPS에서는 유닛 요청마다 TCP+TLS를
    새로 맺었다(translate-4). 길이가 정해진 keep-alive 본문(chunked·Content-Length)만
    시도하고, [DONE] 뒤에도 스트림을 열어 두는 서버에 막히지 않게 소켓 읽기 시간과 총
    시간·바이트를 묶는다. 다 읽지 못하면 종전처럼 연결을 닫을 뿐이다.
    """
    raw = getattr(resp, "raw", None)
    if raw is None:
        return
    framed = bool(getattr(raw, "chunked", False)) or getattr(raw, "length_remaining", None) is not None
    if not framed or "close" in _header(dict(resp.headers), "Connection").lower():
        return
    sock = _response_socket(resp)
    if sock is None:
        return
    try:
        # 되돌리지 않는다 — 다 읽으면 urllib3가 연결을 공유 풀에 즉시 반납해 다른 워커가 이미
        # 쓰고 있을 수 있고, urllib3는 재사용 때 전송·응답 대기 직전에 타임아웃을 다시 건다.
        # 못 다 읽으면 close()가 연결째 닫으므로 이 값이 남지 않는다.
        sock.settimeout(_DRAIN_TIMEOUT_S)
    except OSError:
        return
    deadline = time.monotonic() + _DRAIN_TIMEOUT_S
    drained = 0
    try:
        for chunk in chunks:  # 끝까지 돌면 requests가 본문을 다 읽은 것으로 보고 연결을 반납한다
            drained += len(chunk)
            if abort.is_set() or drained > _DRAIN_MAX_BYTES or time.monotonic() > deadline:
                return
    except (requests.RequestException, OSError, Urllib3HTTPError):
        return  # 시간 초과·끊김 — 연결은 close()가 닫는다


def _hopeless_truncation(text: str, user: str) -> str:
    """잘린 출력을 2배 예산으로 다시 받아도 쓸 수 없을 게 뻔한 이유 — 없으면 "".

    본문이 비었으면(thinking이 예산을 다 씀) 2배 예산이면 본문까지 갈 수 있어 재시도한다.
    프롬프트 전체 길이를 쓰는 이유: 클라이언트는 원문 구간을 모른다. 원문 ⊂ 프롬프트라
    '프롬프트의 4배 초과'면 원문 대비 게이트 상한(3–4배)도 반드시 넘는다(보수적).
    짧은 프롬프트는 thinking 뒤 남은 본문 몇 줄만으로도 4배를 넘으므로 하한을 둔다.
    """
    if not text:
        return ""
    if is_degenerate_repetition(text):
        return "반복 루프 감지"
    if len(text) > max(4 * len(user), _OVERLONG_MIN_CHARS):
        return "출력이 입력의 4배를 넘음"
    return ""


def _exhausted_message(cfg: TranslateConfig) -> str:
    """출력이 전부 잘렸을 때의 안내 — 원인은 대개 thinking이 예산을 다 쓴 것이다.

    종전 문구('TRANSLATE_REASONING 예산을 확인하세요')는 off가 이미 설정돼 있어도 같은
    말을 해 원인을 가렸다. mlx_lm·oMLX는 reasoning 필드를 무시하고 thinking을 켜므로
    서버측에서 끄는 방법까지 안내한다.
    """
    style = cfg.effective_reasoning_style
    if not cfg.reasoning and cfg.default_reasoning == "off":
        how = "이미 thinking을 끄도록 요청했지만 서버가 따르지 않았습니다"
    elif not cfg.reasoning:
        how = "TRANSLATE_REASONING=off로 thinking을 끄세요"
    elif cfg.reasoning == "off" and style in ("openrouter", "none"):
        how = (
            f"TRANSLATE_REASONING=off가 이 서버에 전달되지 않았을 수 있습니다(방식: {style}) — "
            "로컬 MLX·vLLM 서버는 TRANSLATE_REASONING_STYLE=chat_template_kwargs를 쓰세요"
        )
    elif cfg.reasoning == "off":
        how = "서버가 thinking 끄기 요청을 따르지 않았습니다"
    else:
        how = f"reasoning effort({cfg.reasoning})를 낮추거나 off로 두세요"
    return (
        "번역 API 출력이 max_tokens에서 전부 잘렸습니다 — 모델의 thinking(reasoning)이 "
        f"출력 예산을 모두 쓴 것으로 보입니다. {how}. 서버에서 끄려면 mlx_lm.server는 "
        "--chat-template-args '{\"enable_thinking\":false}', oMLX·LM Studio는 모델별 "
        "thinking 설정을 끄거나 비-thinking(Instruct) 모델을 쓰세요"
    )


def _apply_reasoning(p: dict, mode: str, reasoning: str, style: str) -> None:
    """TRANSLATE_REASONING 값을 서버 계열별 필드로 싣는다 (types.REASONING_STYLES 참조).

    reasoning이 빈 값이면 아무것도 보내지 않는다. 로컬 서버의 기본 off는 호출자가 넘긴다.
    """
    if not reasoning or style == "none":
        return
    off = reasoning == "off"
    if style == "openrouter":
        p["reasoning"] = {"enabled": False} if off else {"effort": reasoning}
    elif style == "chat_template_kwargs":
        # mlx_lm·oMLX·vLLM·llama.cpp가 채팅 템플릿 인자로 넘긴다. mlx_lm은 Qwen 계열에
        # enable_thinking=True를 기본 주입하므로 off를 반드시 명시해야 꺼진다.
        p["chat_template_kwargs"] = {"enable_thinking": not off}
        if not off:
            # effort 개념이 있는 모델(gpt-oss 등)용 — 모르는 서버·모델은 무시한다.
            if mode == "responses":
                p["reasoning"] = {"effort": reasoning}
            else:
                p["reasoning_effort"] = reasoning
    elif style == "reasoning_effort":
        effort = "none" if off else reasoning
        if mode == "responses":
            p["reasoning"] = {"effort": effort}
        else:
            p["reasoning_effort"] = effort


def _merge_extra_body(p: dict, extra: dict) -> None:
    """TRANSLATE_EXTRA_BODY 병합 — 객체 값은 한 단계 합치고(chat_template_kwargs 등)
    나머지는 덮어쓴다. 클라이언트가 책임지는 키는 설정 단계에서 이미 거부됐다."""
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(p.get(key), dict):
            p[key] = {**p[key], **value}
        else:
            p[key] = value


def _parse_responses_output(output) -> str:
    """responses output[] 순회 — reasoning은 건너뛰고 message의 output_text/text를 잇는다."""
    if not isinstance(output, list):
        return ""
    parts: list[str] = []
    for item in output:
        if not isinstance(item, dict) or item.get("type") == "reasoning":
            continue
        if item.get("type") == "message":
            for c in item.get("content", []) or []:
                if isinstance(c, dict) and c.get("type") in ("output_text", "text"):
                    t = c.get("text")
                    if isinstance(t, str):
                        parts.append(t)
    return "".join(parts)


def _strip_think(text: str) -> str:
    """thinking 흔적을 걷어낸 본문.

    세 형태를 처리한다(감사 mlx-integration-6·translate-llm-16, probe:MLX-06):
      * `<think>…</think>답` — 선두 완결 블록(종전 유일 처리 형태)
      * `…</think>답` — 여는 태그가 프롬프트 쪽에 있어 content에는 닫는 태그만 온다.
        reasoning을 분리하지 않는 서버(llama.cpp --reasoning-format none, LM Studio
        분리 끔 등)에서 짧은 영어 독백이 번역문 앞에 붙은 채 게이트를 통과했다.
      * 닫히지 않은 선두 `<think>…` — 사고 도중 잘렸거나 사고만 냈다 → 본문 없음.
    원문의 `<think>` 리터럴은 마스킹이 플레이스홀더로 바꾸므로 출력의 태그는 언제나
    모델의 사고 표기다. 따라서 마지막 닫는 태그 뒤만 본문으로 쓴다.
    """
    if _THINK_CLOSE in text:
        return text.rsplit(_THINK_CLOSE, 1)[1]
    if _THINK_OPEN_RE.match(text):
        return ""
    return text


def _content_text(content) -> str:
    """message.content — 문자열 또는 [{"type":"text","text":…}] 파트 배열."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part["text"] for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
            and part.get("type") in (None, "text", "output_text")
        )
    return ""


def _postprocess(text) -> str:
    """thinking 흔적 제거, 전체 감싼 코드펜스 벗기기, strip."""
    text = _strip_think(_content_text(text)).strip()
    m = _FENCE_RE.match(text)
    if m:
        text = m.group(1).strip()
    return text.strip()


def _body_preview(body: dict | str, credentials: tuple[str, ...] = ()) -> str:
    """상류 본문 미리보기(200자) — 자르기 **전에** 설정 자격 증명 원문을 가린다(경계에 걸친
    키의 앞부분이 남지 않게)."""
    s = body if isinstance(body, str) else str(body)
    return _redact_literals(s, credentials)[:200]
