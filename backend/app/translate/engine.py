"""번역 오케스트레이터 — 공개 진입점 run_translation().

api.py는 이 함수만 안다. 워커 스레드에서 블로킹 호출되며, 진행률은
progress 콜백으로, 중단은 cancel 이벤트로 통신한다 (OCR 워커와 같은 패턴).

상태 전이: state.json을 이 함수가 직접 기록한다 —
  running(current/total 갱신) → done | error(message) | canceled
호출자는 예외를 SSE error 이벤트로만 중계하면 된다.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import logging
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import re

from ..pipeline import artifacts, publication
from ..pipeline.page_index import read_markdown_text, read_pages, write_index
from ..storage import atomic_json, sync_directory
from . import prompts
from .client import OpenAICompatClient
from .flight import SingleFlight
from .glossary import Glossary, build_glossary
from .masking import (
    _TOKEN_RE,
    drop_joined_quote_marks,
    is_degenerate_repetition,
    is_table,
    mask,
    numbers_changed,
    reads_like_prose,
    sanitize_translation,
    should_skip,
    tidy_cached_translation,
    unmask,
    untranslated_reason,
)
from .segment import (
    LineMap,
    apply_layout,
    assemble_pages,
    join_list,
    layout_covers_unit,
    layout_line_map,
    layout_units,
    map_unit_lines,
    reference_rule_mismatch,
    restore_structure,
    settle_references,
    split_list,
    split_markdown,
)
from .types import (
    PROMPT_V,
    TranslateAPIError,
    TranslateConfig,
    TranslateContentRejected,
    TranslateEmptyOutput,
    TranslateError,
    TranslateOutputTruncated,
    TranslateResult,
    TranslateTimeout,
    TranslateUnitRejected,
    cache_key,
)

logger = logging.getLogger(__name__)

# 문장 경계 — 종결부호 뒤 공백. 분할 지점·분할 가능 판정에 함께 쓴다.
_SENT_BOUND_RE = re.compile(r"(?<=[.!?…])\s+")
# 구조 유닛 감지 — 줄 시작이 표(|)·목록(-, *)·인용(>)·번호목록(숫자.)·펜스(```)인 줄.
_STRUCT_LINE_RE = re.compile(r"^\s*(?:[|>*-]|\d+\.|```)")


def _splittable(src: str) -> bool:
    """문장 분할 재시도 대상인가 — 여러 문장이고 구조 유닛(표·목록·인용·펜스)이 아니면 True."""
    if not _SENT_BOUND_RE.search(src):
        return False  # 문장 경계가 없으면 나눌 수 없다
    return not any(_STRUCT_LINE_RE.match(ln) for ln in src.split("\n"))


def _split_two(src: str) -> tuple[str, str] | None:
    """문장 경계 중 중앙에 가장 가까운 지점에서 2분할. (앞, 뒤) 또는 None(경계 없음/한쪽 공백).

    마스킹 토큰(여러 줄 $$ 수식 등) **내부**에 떨어지는 경계는 후보에서 제외한다 —
    토큰 한가운데를 자르면 반쪽의 짝 잃은 $$/$가 mask()에 잡히지 않아 원시 LaTeX가
    모델에 노출되고, sanitize가 잔여 $$를 지워 '조용한 수식 훼손'이 된다(무손실 위반).
    모든 경계가 토큰 내부면 None — 호출자가 분할을 포기하고 원문 유지로 귀결된다.
    """
    spans = [m.span() for m in _TOKEN_RE.finditer(src)]
    bounds = [
        b for b in (m.end() for m in _SENT_BOUND_RE.finditer(src))
        if not any(s < b < e for s, e in spans)
    ]
    if not bounds:
        return None
    mid = len(src) / 2
    cut = min(bounds, key=lambda b: abs(b - mid))
    left, right = src[:cut].rstrip(), src[cut:].lstrip()
    if not left or not right:
        return None
    return left, right


# HTML 표 유닛 — 문장 분할 대신 행(</tr>) 경계에서 자른다. 초대형 표(실측 6.4KB,
# 플레이스홀더 수십 개)는 한 번에 번역·repair가 모두 실패하는 유일한 유형이었다.
_TABLE_ROW_END_RE = re.compile(r"</tr\s*>", re.I)


def _is_table_unit(src: str) -> bool:
    return src.lstrip().lower().startswith("<table")


def _split_table(src: str) -> tuple[str, str] | None:
    """`</tr>` 경계 중 중앙에 가장 가까운 지점에서 2분할. 재결합은 단순 이어붙임 —
    행 사이 공백은 HTML 렌더에 무의미하므로 구조가 정확히 보존된다."""
    bounds = [m.end() for m in _TABLE_ROW_END_RE.finditer(src)]
    if len(bounds) < 2:
        return None  # 행이 하나뿐이면 나눠도 의미 없음
    mid = len(src) / 2
    # 마지막 </tr> 뒤에서 자르면 오른쪽이 </table>뿐이 된다 — 마지막 경계는 제외
    cut = min(bounds[:-1], key=lambda b: abs(b - mid))
    left, right = src[:cut], src[cut:]
    if not left.strip() or not right.strip():
        return None
    return left, right


def _join_table(_left_src: str, left: str, right: str) -> str:
    return left + right


def _gate_reason(src: str, text: str, mapping: dict, kind: str) -> str:
    """출력 게이트의 거부 사유 — 통과면 "". kind는 md 유닛의 블록 종류다(layout 블록은 "").

    Markdown 구조를 되살릴 수 없는 번역은 조립에서 버려지므로 여기서 거부해 래더가 다시
    시도하게 한다."""
    reason = untranslated_reason(src, text, mapping)
    if not reason and kind and restore_structure(src.rstrip("\n"), text, kind) is None:
        return "markdown-structure"
    return reason


def _md_kind(u) -> str:
    return u.kind if u.id.startswith("md:") else ""


_HANGUL_RE = re.compile(r"[가-힣]")


def _shows_korean(src: str, text: str) -> bool:
    """번역문에 원문보다 한글이 많은가 — 한 단어 제목·이름은 원문 그대로여도 게이트를 통과한다."""
    return len(_HANGUL_RE.findall(text)) > len(_HANGUL_RE.findall(src))


class _Usage:
    """한 실행이 쓴 API 사용량 — HTTP 요청 수, 재시도 수, 서버가 알려 준 토큰 수.

    client의 전송 메서드(_post)를 감싸 세므로 재시도·협상·잘림 재요청과 용어집 호출이 모두
    들어간다. _post가 없는 client는 complete 호출 수를 요청 수로 쓴다. 서버가 usage를 주지
    않으면 토큰 수는 None이다.
    """

    def __init__(self) -> None:
        self.calls = 0
        self._requests = 0
        self._tokens: dict[str, int | None] = {"input_tokens": None, "output_tokens": None}
        self._lock = threading.Lock()
        self._client = self._post = None

    def attach(self, client) -> None:
        post = getattr(client, "_post", None)
        if not callable(post):
            return

        def counted(*args, **kwargs):
            with self._lock:
                self._requests += 1
            reply = post(*args, **kwargs)
            self._note(reply)
            return reply

        client._post = counted
        self._client, self._post = client, post

    def detach(self) -> None:
        if self._client is not None:
            self._client._post = self._post
            self._client = None

    def add_call(self) -> None:
        with self._lock:
            self.calls += 1

    def _note(self, reply) -> None:
        body = reply[1] if isinstance(reply, tuple) and len(reply) > 1 else None
        usage = body.get("usage") if isinstance(body, dict) else None
        if not isinstance(usage, dict):
            return
        for name, chat_name in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
            count = usage.get(name, usage.get(chat_name))
            if type(count) is int and count >= 0:
                with self._lock:
                    self._tokens[name] = (self._tokens[name] or 0) + count

    def report(self) -> dict:
        with self._lock:
            requests = self._requests if self._post is not None else self.calls
            return {"requests": requests, "retries": max(0, requests - self.calls), **self._tokens}


def _rejection_reason(exc: TranslateUnitRejected) -> str:
    """step-0 유닛 거부의 kept_reason — 원문이 영어로 남은 원인을 report에서 구분한다."""
    if isinstance(exc, TranslateOutputTruncated):
        return "truncated"
    if isinstance(exc, TranslateEmptyOutput):
        return "empty-output"
    if isinstance(exc, TranslateTimeout):
        return "timeout"
    if isinstance(exc, TranslateContentRejected):
        return "content-policy"
    return "api-rejected"


def _repair_worthy(masked: str, clean: str, missing: list, dup: list) -> bool:
    """repair(태그만 바로잡기) 패스가 의미 있는가.

    repair 프롬프트는 '번역 내용은 그대로 두고 태그만 바로잡아'라고 지시한다. 고칠 태그가
    없으면(echo·거부문·길이비 거부 — 실측 빈 태그 목록 repair 4건 중 3건, 전부 실패)
    또는 출력이 반복 루프·과도한 길이면 같은 출력을 재생산할 뿐이다. 루프 출력의 repair는
    전 예산을 두 번 더 태웠다(유닛 하나에 생성 8회·max_tokens 합 98,304). 바로 분할로 간다.
    """
    if not (missing or dup) or not clean.strip():
        return False
    if is_degenerate_repetition(clean, masked):
        return False
    return len(clean) <= 4 * max(1, len(masked))


_SIGNATURE_PUNCT_RE = re.compile(r"[^\w\s]")


def _source_signature(src: str) -> str:
    """축퇴 집계용 원문 서명 — 대소문자·구두점·공백·단어 끝 복수형 s를 정규화한다."""
    words = _SIGNATURE_PUNCT_RE.sub(" ", src.casefold()).split()
    return " ".join(
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        for w in words
    )


# 용어집 LLM 판정이 실패했다는 표식 — 있으면 다음 전체 실행에서 glossary.json을 재사용하지
# 않고 다시 판정한다(성공하면 지운다). 내용은 실패 사유(문서 원문은 담지 않는다).
GLOSSARY_RETRY_MARK = "glossary.incomplete"

# 서로 다른 유닛 이만큼이 모두 품질 게이트에 걸리고 한국어 번역이 하나도 없으면 멈춘다 —
# 한국어를 못 쓰는 모델에 문서 전체를 두 번씩 보내고 영어 문서를 '완료'로 내던 문제.
_ALL_REJECTED_LIMIT = 20

# 번역한 유닛은 캐시가 이만큼 커질 때까지 하나마다, 그 뒤로는 간격을 두고 디스크에 남긴다 —
# 프로세스가 죽으면 그 사이의 유닛을 다시 과금한다. 1,000유닛 캐시(0.8MB) 저장은 약 4ms다.
_SAVE_EACH_MAX = 300
_SAVE_INTERVAL_S = 1.0

# report.json number_mismatch.units에 싣는 유닛 수 상한
_NUMBER_UNITS_MAX = 100

# 번역된 문단이 하나도 없을 때 오류 문구에 쓰는 사유 (화면의 원문 유지 사유와 같은 말)
_KEPT_LABELS = {
    "gate-rejected": "번역 품질 기준 미달",
    "placeholder-mismatch": "수식·인용 표식 불일치",
    "empty-output": "빈 응답",
    "api-rejected": "API 거부",
    "content-policy": "콘텐츠 정책 거부",
    "truncated": "응답 잘림",
    "timeout": "응답 시간 초과",
    "degenerate-output": "같은 응답 반복",
    "markdown-structure": "Markdown 구조 불일치",
}

# state.json error 문구 상한(자) — api.py _record_translate_failure와 같은 값.
_STATE_ERROR_MAX = 500


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.parent / (path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_write_json(path: Path, obj) -> None:
    _atomic_write(path, json.dumps(obj, ensure_ascii=False, indent=1))


def _zero_stats() -> dict:
    # kept_reason: 래더가 소진돼 원문 유지로 떨어질 때의 최초 패스 실패 사유
    # name_echo: 이름·코드 조각이라 원문 그대로 나온 것 — 모델이 실패한 증거가 아니다
    return {
        "retried": 0, "repaired": 0, "split": 0, "sanitized": 0, "kept_reason": "",
        "name_echo": False,
    }


@dataclass
class _TranslationRun:
    """한 번역 run의 실행 상태 — 종전 run_translation 클로저(nonlocal)의 승격판.

    중첩 def가 공유하던 cfg·client·용어집·컨텍스트·통계·캐시·게이트 집계를 필드로
    올려 단계별로 단위 테스트할 수 있게 한다. 갱신 시점과 순서는 종전과 동일하다 —
    report.json의 숫자는 이 이동으로 달라지지 않는다.
    """

    job_dir: Path
    lang: str
    cfg: TranslateConfig
    page_separator: str = "\n\n---\n\n"
    progress: Callable[[int, int], None] | None = None
    cancel: threading.Event | None = None
    force: bool = False  # True면 유닛 캐시를 읽지 않고 전부 재번역 (쓰기는 함)
    # True면 원문으로 남은 유닛만 보내는 실행 — 캐시 키가 바뀌지 않게 저장된 용어집을 그대로 쓴다
    retry_failed: bool = False
    client: object | None = None  # 테스트 주입용 — None이면 cfg로 OpenAICompatClient 생성

    # ── 진행률·집계 ──────────────────────────────────────────────────────────
    total: int = 0
    done: int = 0
    skipped: int = 0
    translated_n: int = 0
    cached_n: int = 0
    retried_n: int = 0    # 최초 패스 실패로 래더(repair/분할)에 진입한 유닛 수
    repaired_n: int = 0   # repair 패스로 복구된 유닛 수
    split_n: int = 0      # 문장 분할로 복구된 유닛 수
    sanitized_n: int = 0  # sanitize 치환 총건수 (모든 complete 출력 경로 합산)
    kept_original: list[str] = field(default_factory=list)
    # 관측용 사유별 집계 — "왜 이 문단이 영어로 남았나"를 report.json에서 구분한다.
    skip_reasons: dict[str, int] = field(default_factory=dict)   # references / already-korean / non-linguistic / identifier / unreadable
    # gate-rejected / placeholder-mismatch / empty-output / api-rejected / content-policy /
    # truncated / timeout / degenerate-output / markdown-structure
    kept_reasons: dict[str, int] = field(default_factory=dict)
    # 출력 게이트가 어떤 규칙으로 몇 번 거부했는가 (scaffold / refusal / repetition /
    # hangul-ratio / length-ratio). kept_reasons는 "래더까지 소진돼 영어로 남은" 최종 결과만 세므로,
    # 래더가 흡수한 거부(=추가 API 왕복 비용)와 오탐의 원인 규칙이 보이지 않았다.
    # 오탐 파도(임계값 회귀)와 진짜 공급자 고장을 이 분포로 구분한다.
    gate_reasons: dict[str, int] = field(default_factory=dict)
    gate_lock: threading.Lock = field(default_factory=threading.Lock)  # worker 스레드에서 증가한다
    ref_rule: dict = field(default_factory=dict)  # md·layout 참고문헌 규칙 불일치

    # ── 실행 자원 ────────────────────────────────────────────────────────────
    # 내부 abort — 유닛의 치명 오류(step-0 API 오류)가 전파되기 시작하면 set된다.
    # 이미 실행을 시작한 유닛이 다음 API 호출 전에 빠져나오게 해, 죽은 엔드포인트로
    # 남은 큐가 드레인되는 것(유닛 수 × 백오프)을 막는다. 사용자 취소(cancel)와 별개.
    abort: threading.Event = field(default_factory=threading.Event)
    # 이 run에서 API 왕복이 한 번이라도 성공했는가 = 엔드포인트·인증·설정은 정상이라는 신호.
    # step-0의 결정적 4xx를 유닛 강등으로 흡수해도 되는지 판단하는 데 쓴다.
    # **캐시 적중은 세우지 않는다** — API를 타지 않아 엔드포인트 건강의 증거가 아니다.
    # (세우면 모델명 오타로 전 요청이 400인 상태에서도 신규 유닛이 전부 kept로 강등돼
    #  잡이 조용히 done 된다.) 재개 run(이전 캐시 존재)에서 이게 0인 경우의 처리는
    #  _may_degrade·_verify_endpoint_health 참조.
    progressed: threading.Event = field(default_factory=threading.Event)
    # progressed가 아직 없는 상태에서 "판정을 run 끝으로 미룬 채" 강등한 4xx 건수와
    # 대표 메시지. 이전 run의 캐시가 있는 재개 run에서만 미룬다(_may_degrade 참조).
    unverified_rejects: int = 0     # gate_lock으로 보호 (worker 스레드에서 증가)
    unverified_msg: str = ""
    # 마지막 API 성공 이후 최초 패스가 시간 초과로 끝난 원문 서명들(gate_lock으로 보호) —
    # 성공 없이 임계에 닿으면 엔드포인트 고장으로 보고 잡을 실패시킨다(_note_timeout).
    timeout_sources: set[str] = field(default_factory=set)
    timed_out: set[str] = field(default_factory=set)  # 시간 초과로 원문을 유지한 유닛 id
    # 한국어 번역이 하나라도 나왔는가(이전 캐시 적중 포함), 그 전에 게이트가 거부한 원문 서명들
    # (gate_lock으로 보호) — _stop_if_all_rejected 참조
    korean_seen: threading.Event = field(default_factory=threading.Event)
    rejected_sources: set[str] = field(default_factory=set)
    name_echoes: set[str] = field(default_factory=set)  # 원문 그대로가 정상인 kept 유닛 id
    usage: _Usage = field(default_factory=_Usage)
    # 이전 run이 남긴 캐시 중 현재 출력 게이트를 통과하지 못해 버리고 다시 번역한 수
    # (gate_lock으로 보호). 종전 코드가 채택·캐시한 루프·잘림 흔적·캔드 응답을 재사용하지
    # 않기 위한 재검증이다(probe:MLX-02 — 재실행해도 같은 손상이 재사용됐다).
    cache_rejected: int = 0
    flights: SingleFlight = field(default_factory=SingleFlight)
    # 축퇴 스윕의 패스 간 기억 — 정규화 출력 → 그 출력을 받은 (정규화) 원문 서명 집합,
    # 그리고 이미 축퇴로 판정한 출력. 1차 스윕이 results에서 지운 출력을 2차 스윕이
    # 잊으면, 2차 패스의 짧은 지연 유닛('Abstract'·arXiv 사이드바) 두 개가 같은 캔드
    # 응답을 받아도 '원문 2종'이라 통과해 result.{lang}.md로 샜다(실측 replay).
    output_sources: dict[str, set[str]] = field(default_factory=dict)
    degenerate_outputs: set[str] = field(default_factory=set)
    # 분할로 복구된 유닛의 반쪽별 (원문, 번역) — 반쪽이 축퇴 출력이면 이어 붙인 결과도
    # 축퇴다. 이어 붙인 문자열은 다른 유닛 출력과 같지 않아 스윕을 빠져나갔다.
    fragments: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    # ── 문서 상태 (execute 단계에서 채워진다) ────────────────────────────────
    run_id: str | None = None
    _started: bool = field(init=False, default=False)
    _saved_at: float = field(init=False, default_factory=time.monotonic)  # 마지막 캐시·진행률 저장
    _unsaved: bool = field(init=False, default=False)
    run_dir: Path = field(init=False)
    previous: dict | None = field(init=False)
    standalone: bool = field(init=False)
    outcomes: dict[str, str] = field(default_factory=dict)
    md_pages: list[str] = field(default_factory=list)
    md_text: str = ""
    layout_pages: list | None = None
    md_units: list = field(default_factory=list)
    lay_units: list = field(default_factory=list)
    targets: list = field(default_factory=list)
    deferred: list = field(default_factory=list)
    md_skipped: set[str] = field(default_factory=set)  # 번역 제외로 판정된 md 유닛 id
    # 직전 유닛 꼬리 컨텍스트 (같은 소스 내에서만). 실제 프롬프트 입력이므로
    # 캐시 키에도 넣어 같은 문장이 다른 문맥의 번역을 잘못 공유하지 않게 한다.
    context_map: dict[str, str] = field(default_factory=dict)
    glossary: Glossary | None = None
    glossary_unsaved: bool = False  # 새 용어집을 게시할 때 저장한다
    results: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    tdir: Path = field(init=False)
    upath: Path = field(init=False)   # 유닛 캐시 파일 (translations/{lang}/units.json)
    started: str = field(init=False)

    def __post_init__(self) -> None:
        self.job_dir = Path(self.job_dir)
        self.tdir = self.job_dir / "translations" / self.lang
        # error 상태도 기록할 수 있도록 선행 생성하되 parents=False — 잡 디렉터리는 만들지
        # 않는다. 삭제(DELETE·TTL GC)와 겹친 번역 스레드가 parents=True로 잡 디렉터리를
        # 되살려 meta.json 없는 고아(translations/만 든 디렉터리)를 남겼다(api.py
        # _write_translate_state와 같은 규칙).
        try:
            self.tdir.parent.mkdir(exist_ok=True)
            self.tdir.mkdir(exist_ok=True)
        except FileNotFoundError:
            raise TranslateError(
                "작업 디렉터리가 없습니다 — 삭제된 작업은 번역할 수 없습니다"
            ) from None
        self.standalone = self.run_id is None
        current = publication.state_for(self.job_dir, self.lang)
        self.previous = publication.last_success(self.job_dir, self.lang, current)
        self.run_id = self.run_id or uuid.uuid4().hex
        self.run_dir = publication.run_dir(self.job_dir, self.lang, self.run_id)
        self.run_dir.parent.mkdir(exist_ok=True)
        self.run_dir.mkdir()
        self.upath = self.tdir / "units.json"
        self.started = _now()

    # ── 상태·취소 ────────────────────────────────────────────────────────────

    def write_state(self, status: str, current: int, total_: int, error: str | None = None,
                    *, success: dict | None = None) -> None:
        cfg = self.cfg
        mode = getattr(self.client, "api_mode_used", "") or (cfg.api_mode if cfg.api_mode != "auto" else "")
        with publication.commit_lock:
            active = publication.state_for(self.job_dir, self.lang)
            if active.get("run_id") != self.run_id and not (
                self.standalone and not self._started
            ):
                if self._cancel_set() or status == "error":
                    return
                raise TranslateError("이미 종료된 번역 실행입니다")
            if self._cancel_set() and status == "done":
                raise TranslateError("번역이 취소되었습니다")
            finished = _now() if status in ("done", "error", "canceled") else None
            atomic_json(self.tdir / "state.json", {
                "run_id": self.run_id,
                "last_success": {**success, "finished_at": finished} if success else self.previous,
                "lang": self.lang,
                "status": status,
                "current": current,
                "total": total_,
                # 무인증 /translate/state로 그대로 나간다 — api.py 실패 기록과 같은 상한
                "error": error[:_STATE_ERROR_MAX] if error else error,
                "model": cfg.model,
                "api_mode": mode,
                "prompt_v": PROMPT_V,
                "context": cfg.context,
                # 캐시 키 재료 — translate_eval이 units.json 키를 재현할 때 쓴다
                "temperature": cfg.temperature,
                "temperature_omitted": bool(getattr(self.client, "temperature_omitted", cfg.temperature == "none")),
                "responses_input_list": bool(getattr(self.client, "responses_input_list", False)),
                "warnings": list(dict.fromkeys([
                    *self.warnings, *getattr(self.client, "compatibility_warnings", ()),
                ])),
                "reasoning": cfg.reasoning,
                # 실제 전달 방식(auto 확정값) — off가 서버에 닿았는지 확인하는 단서
                "reasoning_style": cfg.effective_reasoning_style,
                "request_variant": cfg.request_variant,
                "started_at": self.started,
                "finished_at": finished,
                "no_targets": status == "done" and total_ == 0,
            }, durable=bool(self.previous or success) or status != "running" or current == 0)
            self._started = True

    def _cancel_set(self) -> bool:
        return self.cancel is not None and self.cancel.is_set()

    def _halted(self) -> bool:
        return self.abort.is_set() or self._cancel_set()

    def flush_cache(self) -> None:
        if self.korean_seen.is_set():
            self.flights.confirm()
        snapshot = self.flights.snapshot()
        try:
            _atomic_write_json(self.upath, snapshot)
        except FileNotFoundError:
            pass  # 잡 삭제 경합 — 캐시는 잡과 함께 사라진다

    # ── 유닛 번역 ────────────────────────────────────────────────────────────

    def _max_toks(self, masked: str) -> int:
        # reasoning effort별 고정 예산 (types.REASONING_MAX_TOKENS, 사용자 확정) —
        # thinking 토큰이 같은 예산에서 차감되므로 길이 공식 대신 모드 상한을 그대로 쓴다.
        # 미사용 토큰은 과금되지 않고, 상한은 폭주 방지용이다.
        return self.cfg.max_output_tokens

    def _run_pass(
        self, prompt: str, max_toks: int, mapping: dict, masked: str = "", kind: str = "",
    ) -> tuple[str, list, list, int, str]:
        """complete → sanitize → unmask 한 번. (복원문, missing, dup, 치환건수, 정리된_원출력).

        masked(마스킹된 원문)를 주면 원문 산문에 원래 있던 `<t1`류 문자열을 잔여 플레이스
        홀더로 오인하지 않는다(translate-llm-9). kind는 md 유닛의 블록 종류다.
        """
        self.usage.add_call()
        raw = self.client.complete(prompts.SYSTEM_TRANSLATE, prompt, max_tokens=max_toks)
        # API 왕복 하나가 성공했다 = 엔드포인트·인증·설정은 정상. step-0의 결정적
        # 4xx를 유닛 단위로 강등해도 되는지 판단하는 신호(워커 안에서 즉시 세운다).
        self.progressed.set()
        with self.gate_lock:
            self.timeout_sources.clear()  # 엔드포인트가 살아 있다 — 연속 시간 초과 집계를 되돌린다
        clean, sc = sanitize_translation(raw, masked, mapping)
        restored, missing, dup = unmask(clean, mapping, masked)
        if kind in ("list", "blockquote") and not missing and not dup:
            restored = unmask(drop_joined_quote_marks(clean, mapping), mapping, masked)[0]
        return restored, missing, dup, sc, clean

    def _note_timeout(self, src: str, exc: TranslateTimeout) -> None:
        """최초 패스의 시간 초과 하나를 세고, 성공 없이 임계에 닿으면 잡을 실패시킨다.

        시간 초과가 유닛 단위 거부가 된 뒤로는(TranslateTimeout ⊂ TranslateUnitRejected)
        첫 성공 뒤 응답을 멈춘 엔드포인트에서도 유닛마다 최초 패스와 분할 반쪽의 시간
        초과를 모두 태운 뒤 영어 원문으로 done이 됐다 — 기본값이면 유닛당 ~12분, 그동안
        전역 번역 슬롯도 붙잡는다. 서로 다른 원문 수로 센다 — 같은 문단이
        layout 블록과 Markdown 문단으로, 또는 여러 쪽에서 이어 나가도 멈춘 것은 그 문단
        하나다(래더가 원문 유지로 처리). 동시 실행 한 파도(concurrency개)만큼의 문단이
        모두 멈춰야 엔드포인트 고장으로 본다. 어떤 API 왕복이든 성공하면 _run_pass가 0으로
        되돌린다.
        """
        limit = max(2, self.cfg.concurrency)
        with self.gate_lock:
            self.timeout_sources.add(_source_signature(src))
            streak = len(self.timeout_sources)
        if streak >= limit:
            raise TranslateAPIError(
                f"번역 API가 응답하지 않습니다 — 성공 없이 문단 {streak}개가 연속으로 시간"
                f" 초과됐습니다(TRANSLATE_TIMEOUT_S={self.cfg.timeout_s:g}초). 서버가 멈췄거나"
                " 대기열이 막혔는지 확인하세요(느린 서버라면 TRANSLATE_TIMEOUT_S를 늘리거나"
                " TRANSLATE_CONCURRENCY를 줄이세요)"
            ) from exc

    def _rejected(
        self, src: str, restored: str, missing: list, dup: list, mapping: dict, kind: str = "",
    ) -> str:
        """유닛 출력을 받지 않을 사유(kept_reasons의 슬러그) — 받으면 "".

        플레이스홀더 정합 + 비어있지 않음 + 출력 측 검증을 모두 통과해야 받는다.
        거부문·요약·영문 echo는 플레이스홀더가 온전해도 통과시키지 않는다.
        거절된 출력은 기존 래더(repair→분할)가 흡수하고, 다 소진되면 "kept"로
        떨어져 report.json에 남는다. publish는 status=="translated"일
        때만 호출되므로 units.json 오염도 함께 차단된다.

        게이트 거부는 사유별로 집계한다 — 래더가 흡수해 최종적으로 번역에
        성공한 건도 세므로 "오탐이 얼마나 비쌌나"가 report.json에 남는다.
        """
        self._note_output(src, restored)
        if missing or dup:
            return "placeholder-mismatch"
        if not restored.strip():
            return "empty-output"
        reason = _gate_reason(src, restored, mapping, kind)
        if reason:
            with self.gate_lock:
                self.gate_reasons[reason] = self.gate_reasons.get(reason, 0) + 1
            return reason if reason == "markdown-structure" else "gate-rejected"
        if _shows_korean(src, restored):
            self.korean_seen.set()
        return ""

    def _stop_if_all_rejected(self) -> None:
        """래더까지 게이트에 걸린 서로 다른 원문이 임계에 닿도록 한국어 번역이 없으면 멈춘다."""
        with self.gate_lock:
            count = len(self.rejected_sources)
        if (
            count >= _ALL_REJECTED_LIMIT and not self.korean_seen.is_set()
            and not self._has_cached_korean()
        ):
            raise TranslateError(self._no_korean_message(count))

    def _has_cached_korean(self) -> bool:
        """아직 차례가 오지 않은 유닛에 다시 쓸 수 있는 이전 한국어 번역이 있는가.

        앞쪽 유닛만 원문으로 남았던 작업을 다시 돌리면 캐시된 유닛을 읽기 전에 거부가 임계에
        닿는다. 같은 모델이 만든 번역이므로 멈출 이유가 아니다. 재사용 계측은 건드리지 않는다."""
        if self.force or not self.flights.prior_keys:
            return False
        cache = self.flights.snapshot()
        for u in (*self.targets, *self.deferred):
            masked, mapping, *_, key = self._unit_key(u)
            if key not in self.flights.prior_keys or key not in cache:
                continue
            text, reason = self._recheck(u, cache[key], mapping, masked)
            if not reason and _shows_korean(u.src, text):
                self.korean_seen.set()
                return True
        return False

    def _no_korean_message(self, count: int) -> str:
        return (
            f"번역 모델({self.cfg.model})이 문단 {count}개에 쓸 수 있는 한국어 번역을 하나도 내지"
            " 못했습니다. 한국어를 지원하지 않는 모델일 수 있습니다 — TRANSLATE_MODEL(또는"
            " OPENAI_MODEL) 설정을 확인하세요."
        )

    def _note_output(self, src: str, out: str) -> None:
        """축퇴 판정 증거 — 게이트 통과 여부와 무관하게 모든 모델 출력을 원문별로 모은다.

        고장 난 공급자가 모든 요청에 같은 문자열을 줄 때, 대부분은 유닛 게이트가 거부하고
        짧은 조각 두어 개만 통과한다. 통과분만 세면 '서로 다른 원문 3개' 기준에 못 미쳐
        그 두 개가 산출물에 남았다(verify_e2e 4쪽 fault=summary 실측). 같은 문자열이 서로
        다른 원문 여럿에 대한 응답이었다는 사실 자체가 축퇴의 증거다.
        """
        norm = " ".join(out.split())
        if not norm:
            return
        with self.gate_lock:
            self.output_sources.setdefault(norm, set()).add(_source_signature(src))

    def _translate_fragment(
        self, src, pairs, first, ctx, stats, keep=None, unit_kind: str = "", md_kind: str = "",
    ) -> str | None:
        """분할된 반쪽 하나를 독립 번역 — mask→complete→sanitize→unmask + repair 1회(추가 분할 없음).

        성공 시 복원문, 실패 시 None. sanitize 건수만 stats에 누적한다. 반쪽 단계의
        API 오류는 무손실 원칙상 치명적이지 않으므로 None 처리(원 유닛 원문 유지로 귀결).
        취소·abort는 API 호출 사이에서 확인한다 — 거대 표 래더가 취소 후에도 수 분간
        호출을 이어가지 않게(응답성)."""
        if self._halted():
            return None
        masked, mapping = mask(src)
        max_toks = self._max_toks(masked)
        prompt = prompts.build_unit_prompt(
            masked,
            pairs,
            first,
            context_tail=ctx,
            keep_terms=keep,
            unit_kind=unit_kind,
        )
        try:
            restored, missing, dup, sc, clean = self._run_pass(prompt, max_toks, mapping, masked, md_kind)
        except TranslateError:
            return None
        stats["sanitized"] += sc
        if not self._rejected(src, restored, missing, dup, mapping, md_kind):
            stats.setdefault("fragments", []).append((src, restored))
            return restored
        if self._halted() or not _repair_worthy(masked, clean, missing, dup):
            return None
        try:
            rprompt = prompts.build_repair_prompt(masked, clean, missing + dup)
            r_restored, r_missing, r_dup, r_sc, _ = self._run_pass(rprompt, max_toks, mapping, masked, md_kind)
            stats["sanitized"] += r_sc
            if not self._rejected(src, r_restored, r_missing, r_dup, mapping, md_kind):
                stats.setdefault("fragments", []).append((src, r_restored))
                return r_restored
        except TranslateError:
            pass
        return None

    def _joined_ok(self, u, joined: str, mapping: dict) -> bool:
        """분할 반쪽들을 이어 붙인 결과도 유닛 전체 기준 게이트를 통과해야 채택한다.

        반쪽마다 게이트를 통과해도, 고장 난 공급자의 캔드 응답 두 개를 이은 '요약입니다.
        요약입니다.'는 유닛 원문 전체와 대조하면 길이비로 걸린다(verify_e2e 25쪽 실측
        유출). 정상 반쪽 번역의 결합은 전체 원문 대비 비율도 정상 범위다.
        """
        return not self._rejected(u.src, joined, [], [], mapping, _md_kind(u))

    def _unit_key(self, u):
        """유닛의 마스킹·용어집 파생값과 캐시 키 (유닛당 ~1.5ms — API 왕복의 0.04%)."""
        cfg = self.cfg
        masked, mapping = mask(u.src)
        pairs, first = self.glossary.for_unit(u.src, u.id)
        keep = self.glossary.keep_terms(u.src)
        ctx = self.context_map.get(u.id) if cfg.context else None
        # keep(A 원형)도 출력 정책을 바꾸므로 캐시 키에 포함 — (k, k) 쌍으로 해시
        key = cache_key(
            masked,
            cfg.model,
            pairs + first + [(k, k) for k in keep],
            original_src=u.src,
            unit_kind=u.kind,
            context_tail=ctx,
            temperature=cfg.temperature,
            reasoning=cfg.reasoning,
            request_variant=cfg.request_variant,
        )
        return masked, mapping, pairs, first, keep, key

    @staticmethod
    def _recheck(u, text: str, mapping: dict, masked: str | None) -> tuple[str, str]:
        """이전 run의 번역을 정리하고 현재 게이트로 다시 본다 — (번역문, 거부 사유)."""
        # 원출력 단계 정리('$…$' 감싸기·한쪽 달러·지어낸 '$'·다시 친 수식)가 생기기 전에 캐시된
        # 번역에는 그 흔적이 남아 있다 — 재번역해도 캐시 적중으로 그대로 쓰였다(delta-pdf-translate-5)
        text = tidy_cached_translation(text, mapping, u.src, masked)
        return text, _gate_reason(u.src, text, mapping, _md_kind(u)) if text.strip() else "empty"

    def _read_cache(self, u, key: str, mapping: dict, masked: str | None = None) -> tuple[bool, str]:
        """캐시 조회 — 이전 run이 남긴 항목은 현재 출력 게이트로 다시 검증한다.

        이번 run에서 게시된 값은 방금 게이트를 통과했으므로 그대로 쓴다. 이전 캐시가
        게이트(반복 루프·짧은 유닛 캔드 응답 등)에 걸리면 지우고 다시 번역한다 —
        게이트가 강화되기 전에 채택된 손상이 force 없이는 영원히 재사용되던 문제.
        """
        hit, text = self.flights.read(key)
        if not hit or key not in self.flights.prior_keys:
            return hit, text  # 이번 run의 결과 — korean_seen은 채택할 때 이미 반영됐다
        text, reason = self._recheck(u, text, mapping, masked)
        if not reason:
            if _shows_korean(u.src, text):
                self.korean_seen.set()
            return True, text
        self.flights.discard(key)
        with self.gate_lock:
            self.cache_rejected += 1
        logger.warning(
            "이전 캐시 재검증 탈락 — 다시 번역: %s (lang=%s, unit=%s, 사유=%s)",
            self.job_dir.name, self.lang, u.id, reason,
        )
        return False, ""

    def _may_degrade(self, exc: TranslateUnitRejected) -> bool:
        """step-0의 결정적 4xx를 유닛 강등(래더 → 원문 유지)으로 흡수해도 되는가.

        증거는 두 축이고 성격이 다르다.
        - progressed: **이번 run**의 API 왕복 성공 = 엔드포인트·인증·설정이 지금 정상.
          이게 있으면 4xx는 그 유닛의 결함이므로 즉시 강등한다.
        - 이전 run이 남긴 유닛 캐시(flights.prior_keys): 캐시 적중은 API를 타지 않아
          엔드포인트 건강의 증거가 **아니지만**, 이 잡이 같은 설정으로 이미 번역됐다는
          이력이다. 취소·오류 후 재개(캐시 워밍)에서는 대부분이 캐시 적중이라
          progressed가 끝까지 안 설 수 있고, 그때 신규 유닛 하나의 4xx로 잡 전체를
          하드 실패시키면 부분 캐시 보존(재개 비용 절감)이 무의미해진다.
          그래서 여기서는 전파하지 않고 **판정만 run 끝으로 미룬다**
          (_verify_endpoint_health: 이전 캐시가 실제로 적중했는지로 확정).

        캐시가 아예 없는 콜드 run은 이전 성공 이력이 전혀 없으므로 종전대로 즉시
        전파한다 — 죽은 엔드포인트에서 남은 큐가 드레인되는 것도 함께 막는다.
        (재개 run에서 판정을 미루면 최악의 경우 남은 큐가 드레인되지만, 결정적 4xx는
         _RETRYABLE이 아니라 백오프 없이 즉시 실패하므로 비용은 유닛 수 × 왕복 1회
         수준이다. 반대로 즉시 전파하면 캐시 적중 순서에 따라 판정이 흔들린다.)

        콘텐츠 정책 거부는 그 원문의 문제라 엔드포인트·설정 고장의 증거가 아니다 — 콜드
        run에서도 즉시 전파하지 않고 같은 run 끝 판정에 맡긴다(모두 거부되면 그때 실패).
        """
        if self.progressed.is_set():
            return True
        if not self.flights.prior_keys and not isinstance(exc, TranslateContentRejected):
            return False
        with self.gate_lock:
            self.unverified_rejects += 1
            if not self.unverified_msg:
                self.unverified_msg = str(exc)
        return True

    def translate_unit(self, u, precomputed=None):
        stats = _zero_stats()
        # 취소·abort 응답성: 이미 디스패치된 유닛도 API 호출·래더 단계 사이에서
        # 취소(사용자)·abort(치명 오류 전파)를 확인하고 "canceled" 센티널로 조기
        # 반환한다 (결과 미반영, kept 오염 없음).
        if self._halted():
            return u, u.src, "canceled", "", stats
        masked, mapping, pairs, first, keep, key = precomputed or self._unit_key(u)
        if not self.force:
            hit, cached_text = self._read_cache(u, key, mapping, masked)
            if hit:
                # 캐시 적중은 API를 타지 않으므로 progressed를 세우지 않는다 —
                # 죽은 엔드포인트에서도 신규 유닛이 조용히 강등되는 것을 막는다.
                # (이전 run 캐시의 적중은 flights.prior_hits로 따로 계측돼
                #  _verify_endpoint_health의 재개 판정에 쓰인다.)
                return u, cached_text, "cached", key, stats
        ctx = self.context_map.get(u.id) if self.cfg.context else None
        max_toks = self._max_toks(masked)
        prompt = prompts.build_unit_prompt(
            masked,
            pairs,
            first,
            context_tail=ctx,
            keep_terms=keep,
            unit_kind=u.kind,
        )

        # 0) 최초 패스 — complete→sanitize→unmask. 태그 완전하고 출력 검증을
        #    통과하면 즉시 성공.
        #    유닛 하나만 결정적으로 거부되는 재시도 불가 4xx(초대형 표·초장문이
        #    서버 n_ctx를 넘겨 400 등)는 잡 전체를 죽이는 대신 래더로 넘겨 강등한다.
        #    단 이 run에서 성공한 유닛이 아직 없으면 엔드포인트·설정 자체 문제일 수
        #    있으므로 강등 허용 여부는 _may_degrade가 판정한다.
        #    잘림(TranslateOutputTruncated)·빈 출력·응답 정지도 같은 유닛 단위 거부다 —
        #    분할하면 반쪽은 예산 안에 들고 생성도 짧아진다(종전엔 잡 전체 실패).
        rejection = ""
        try:
            restored, missing, dup, sc, clean = self._run_pass(
                prompt, max_toks, mapping, masked, _md_kind(u),
            )
        except TranslateUnitRejected as e:
            if not self._may_degrade(e):
                raise
            if isinstance(e, TranslateTimeout):
                self._note_timeout(u.src, e)  # 성공 없이 임계면 잡 전체 실패(TranslateAPIError)
            rejection = _rejection_reason(e)
            logger.warning("번역 유닛 최초 패스 거부(%s) — 래더로 강등: %s", rejection, u.id)
            restored, missing, dup, sc, clean = "", [], [], 0, ""
        stats["sanitized"] += sc
        reason = rejection or self._rejected(u.src, restored, missing, dup, mapping, _md_kind(u))
        if not reason:
            return u, restored, "translated", key, stats

        # 여기부터 신뢰도 래더 — 태그 누락·중복, 빈 출력, 출력 검증 실패, API 거부
        stats["retried"] = 1
        # 래더가 끝내 실패해 원문 유지로 떨어질 때 보고할 사유(최초 패스 기준).
        stats["kept_reason"] = reason
        stats["name_echo"] = (
            reason == "gate-rejected"
            and " ".join(restored.split()) == " ".join(u.src.split())
            and not reads_like_prose(u.src)
        )
        if self._halted():
            return u, u.src, "canceled", key, stats

        # 1) repair 패스 — 원문(태그 포함)+깨진 번역문을 주고 태그만 바로잡게 한다.
        #    API 거부는 고칠 깨진 출력 자체가 없고, 태그가 멀쩡한 게이트 거부·루프 출력은
        #    repair가 같은 출력을 재생산할 뿐이라(_repair_worthy) 바로 분할로 간다.
        if not rejection and _repair_worthy(masked, clean, missing, dup):
            try:
                rprompt = prompts.build_repair_prompt(masked, clean, missing + dup)
                r_restored, r_missing, r_dup, r_sc, _ = self._run_pass(
                    rprompt, max_toks, mapping, masked, _md_kind(u),
                )
                stats["sanitized"] += r_sc
                if not self._rejected(u.src, r_restored, r_missing, r_dup, mapping, _md_kind(u)):
                    stats["repaired"] = 1
                    return u, r_restored, "translated", key, stats
            except TranslateError:
                pass
        if self._halted():
            return u, u.src, "canceled", key, stats

        # 2a) HTML 표는 </tr> 행 경계에서, 목록·인용문은 항목·문단 경계에서 나눈다(깊이 2 = 최대
        #     4분할). 초대형 표·긴 목록은 반쪽도 실패할 수 있어 재귀 한 단계를 더 허용한다.
        listed = not _is_table_unit(u.src) and split_list(u.src) is not None
        if listed or _is_table_unit(u.src):
            split, join = (split_list, join_list) if listed else (_split_table, _join_table)
            shape_kind = "blockquote" if u.src.lstrip().startswith(">") else "list"

            def _part(src: str, depth: int) -> str | None:
                got = self._translate_fragment(
                    src, pairs, first, None, stats, keep, u.kind, _md_kind(u),
                )
                if got is None:
                    return _halves(src, depth - 1) if depth > 0 else None
                # 항목 표시를 잃은 조각은 이어 붙이기 전에 되살려야 항목 수가 맞는다
                return (restore_structure(src.rstrip("\n"), got, shape_kind) or got) if listed else got

            def _halves(src: str, depth: int) -> str | None:
                parts = split(src)
                left = _part(parts[0], depth) if parts else None
                right = _part(parts[1], depth) if left is not None else None
                return None if right is None else join(parts[0], left, right)

            joined = _halves(u.src, 1)
            if joined is not None and self._joined_ok(u, joined, mapping):
                stats["split"] = 1
                return u, joined, "translated", key, stats

        # 2b) 문장 분할 재시도(깊이 1) — 여러 문장·비구조 유닛만. 양쪽 성공 시 " "로 결합.
        elif _splittable(u.src):
            halves = _split_two(u.src)
            if halves is not None:
                left_src, right_src = halves
                left = self._translate_fragment(
                    left_src, pairs, first, ctx, stats, keep, u.kind, _md_kind(u),
                )
                if left is not None:
                    # 뒷반 컨텍스트: 앞반 src의 꼬리 200자 (컨텍스트 비활성 시 생략)
                    right_ctx = left_src[-200:] if self.cfg.context else None
                    right = self._translate_fragment(
                        right_src, pairs, first, right_ctx, stats, keep, u.kind, _md_kind(u),
                    )
                    if right is not None and self._joined_ok(u, left + " " + right, mapping):
                        stats["split"] = 1
                        return u, left + " " + right, "translated", key, stats

        # 3) 최종 실패 → 원문 유지 (무손실 원칙 불변). 단, 래더 실패가 취소로 인한
        #    조기 반환(None) 때문이면 kept_original 통계를 오염시키지 않는다.
        if self._halted():
            return u, u.src, "canceled", key, stats
        return u, u.src, "kept", key, stats

    def translate_unit_shared(self, u):
        """중복 유닛 single-flight 래퍼. 선점 스레드가 번역을 끝내면 그 결과를
        같이 쓰고(=cached), 선점 스레드가 실패·취소로 끝나면 오늘과 동일하게
        같은 outcome/예외를 공유한다. force도 이전 실행의 캐시만 건너뛰고
        한 실행 안에서는 동일한 요청을 한 번만 보낸다."""
        if self._halted():
            return u, u.src, "canceled", "", _zero_stats()
        self._stop_if_all_rejected()  # 다른 worker가 이미 임계에 닿았다 — 새 요청을 보내지 않는다
        precomputed = self._unit_key(u)
        key = precomputed[5]
        if not self.force:
            hit, cached_text = self._read_cache(u, key, precomputed[1], precomputed[0])
            if hit:
                return u, cached_text, "cached", key, _zero_stats()
        flight, owner = self.flights.acquire(key)
        if not owner:
            if not flight.wait_for(self._halted):
                return u, u.src, "canceled", key, _zero_stats()
            if flight.error is not None:
                flight.reraise()
            if flight.result is not None:
                _owner_u, text, status, result_key, _stats = flight.result
                if status == "kept":
                    # 재시도 통계는 0(추가 왕복 없음)이지만 사유는 선점 결과를 공유한다.
                    shared = _zero_stats()
                    shared["kept_reason"] = (_stats or {}).get("kept_reason", "")
                    shared["name_echo"] = (_stats or {}).get("name_echo", False)
                    return u, u.src, "kept", result_key, shared
                if status == "canceled":
                    return u, u.src, "canceled", result_key, _zero_stats()
                return u, text, "cached", result_key, _zero_stats()
            # 방어 경로 — event는 result/error 중 하나를 공개한 뒤에만 set한다.
            raise RuntimeError("동일 번역 유닛의 공유 결과가 없습니다")
        try:
            result = self.translate_unit(u, precomputed)
            if result[2] == "translated":
                # 대기 중인 중복에게 즉시 공개. 한국어를 한 번도 못 낸 모델이 되돌려준 짧은 제목은
                # 저장을 미룬다 — 실패한 실행이 남기면 모델을 고친 뒤에도 영어로 굳는다.
                self.flights.publish(
                    result[3], result[1],
                    confirmed=self.korean_seen.is_set() or _shows_korean(u.src, result[1]),
                )
            elif (
                result[2] == "kept" and result[4]["kept_reason"] == "gate-rejected"
                and not result[4]["name_echo"]
            ):
                with self.gate_lock:
                    self.rejected_sources.add(_source_signature(u.src))
                self._stop_if_all_rejected()
            flight.result = result
            return result
        except BaseException as exc:
            flight.capture(exc)
            raise
        finally:
            flight.event.set()

    # ── 디스패치·후처리 ──────────────────────────────────────────────────────

    def _canceled_result(self) -> TranslateResult:
        self.write_state("canceled", self.done, self.total)
        return TranslateResult(
            status="canceled", total=self.total, translated=self.translated_n, cached=self.cached_n,
            kept_original=self.kept_original, skipped=self.skipped,
            api_mode=getattr(self.client, "api_mode_used", "") or self.cfg.api_mode,
        )

    def _save_progress(self) -> None:
        self.flush_cache()
        # SSE 없이 state 폴링으로 보는 클라이언트(프런트 폴백)용 진행률
        self.write_state("running", self.done, self.total)
        self._saved_at, self._unsaved = time.monotonic(), False

    def _next_finished(self, finished: queue.SimpleQueue) -> cf.Future:
        """다음으로 끝난 유닛 — 느린 유닛을 기다리는 동안에도 저장 간격이 지나면 먼저 저장한다."""
        while True:
            wait = max(0.0, self._saved_at + _SAVE_INTERVAL_S - time.monotonic()) if self._unsaved else None
            try:
                return finished.get(timeout=wait)
            except queue.Empty:
                self._save_progress()

    def _dispatch(self, units: list) -> bool:
        """유닛 목록을 병렬 번역해 results·통계에 반영. 취소를 만나면 False.

        2단 패스(1차 targets → reconcile 폴백 시 deferred)가 같은 코드를 쓴다.
        """
        finished: queue.SimpleQueue = queue.SimpleQueue()
        futures: list[cf.Future] = []
        with cf.ThreadPoolExecutor(max_workers=max(1, self.cfg.concurrency)) as ex:
            try:
                for u in units:
                    if self._cancel_set():
                        return False
                    futures.append(ex.submit(self.translate_unit_shared, u))
                    futures[-1].add_done_callback(finished.put)
                for _ in futures:
                    fut = self._next_finished(finished)
                    # 취소됐거나, 유닛이 래더 도중 취소를 감지하고 조기 반환했다 — 결과 미반영
                    if self._cancel_set() or fut.result()[2] == "canceled":
                        for f in futures:
                            f.cancel()
                        return False
                    self._record(*fut.result())
            except BaseException:
                # 유닛 오류(step-0 API 오류 등)·저장 실패 전파 — 남은 futures를 취소하고
                # abort를 알린다. 이것 없이는 executor 종료(shutdown wait=True)가
                # 남은 큐 전체를 드레인해(죽은 엔드포인트 × 유닛별 백오프) 수 분
                # 뒤에야 error 상태가 기록된다. 원래 예외는 그대로 재전파.
                self.abort.set()
                for f in futures:
                    f.cancel()
                raise
        return True

    def _record(self, u, text: str, status: str, _key: str, stats: dict) -> None:
        """끝난 유닛 하나를 results·통계·진행률에 반영하고, 때가 됐으면 저장한다."""
        self.results[u.id] = text
        self.outcomes[u.id] = status
        self.retried_n += stats["retried"]
        self.repaired_n += stats["repaired"]
        self.split_n += stats["split"]
        self.sanitized_n += stats["sanitized"]
        if status == "cached":
            self.cached_n += 1
        elif status == "translated":
            self.translated_n += 1
            if stats.get("fragments"):
                self.fragments[u.id] = list(stats["fragments"])
        elif status == "kept":
            self.kept_original.append(u.id)
            kr = stats.get("kept_reason") or "unknown"
            self.kept_reasons[kr] = self.kept_reasons.get(kr, 0) + 1
            if stats["name_echo"]:
                self.name_echoes.add(u.id)
            if kr == "timeout":
                self.timed_out.add(u.id)
            # 식별자만 기록 — 문서 원문·번역문 내용은 로그에 남기지 않는다
            logger.warning(
                "번역 유닛 원문 유지: %s (lang=%s, unit=%s, 사유=%s)",
                self.job_dir.name, self.lang, u.id, kr,
            )
        self.done += 1
        if self.progress is not None:
            self.progress(self.done, self.total)
        self._unsaved = True
        if (
            (status == "translated" and len(self.flights.cache) <= _SAVE_EACH_MAX)
            or time.monotonic() - self._saved_at >= _SAVE_INTERVAL_S
        ):
            self._save_progress()

    def _verify_endpoint_health(self) -> None:
        """미뤄둔 4xx 강등을 확정하거나, 엔드포인트 고장으로 보고 잡을 실패시킨다.

        _may_degrade가 미룬 건은 "이번 run의 API 성공이 0"인 상태에서 강등된 것들이다.
        dispatch가 끝난 지금은 이전 캐시가 실제로 적중했는지(prior_hits)를 순서에
        무관하게 알 수 있다.
        - 적중 있음: 같은 모델·프롬프트·샘플링(캐시 키 재료)으로 만든 번역을 이번 run이
          재사용했다 = 설정 자체는 유효하다. 강등을 확정하되, API 성공이 0건이라는
          사실은 경고로 남긴다(엔드포인트가 이제 막 죽었을 수도 있다).
        - 적중 없음: 모델명 오타처럼 키가 전부 달라졌거나 처음부터 죽은 엔드포인트다.
          전 유닛이 kept로 조용히 done 되지 않도록 잡 전체를 실패시킨다.
        """
        if not self.unverified_rejects or self.progressed.is_set():
            return
        n, msg = self.unverified_rejects, self.unverified_msg
        self.unverified_rejects = 0  # 2차 패스에서 다시 판정 (경고 중복 방지)
        if not self.flights.prior_hits:
            raise TranslateAPIError(
                f"{msg} — 이번 실행에서 성공한 API 호출이 하나도 없습니다"
                f" (유닛 {n}개 연속 거부). 모델명·엔드포인트 설정을 확인하세요."
            )
        warn = (
            f"이번 실행에서 성공한 API 호출이 없습니다 — 신규 유닛 {n}개가 API 거부로"
            " 원문 유지되었고 나머지는 기존 캐시를 재사용했습니다."
            " 엔드포인트·모델 설정이 여전히 유효한지 확인하세요."
        )
        self.warnings.append(warn)
        logger.warning("번역 API 성공 0건: %s (lang=%s) — %s", self.job_dir.name, self.lang, warn)

    def _sweep_degenerate(self) -> None:
        # ── 문서 단위 축퇴(degenerate) 출력 방어 ──────────────────────────────
        # 유닛별 검증(looks_untranslated)은 "이 출력이 이 원문의 번역인가"만 본다.
        # 공급자가 고장 나 **모든 유닛에 같은 문자열**을 돌려주는 실패 모드(캔드 응답·
        # 루프·잘못 설정된 게이트웨이)는 유닛 하나만 보면 정상처럼 보여 통과한다.
        # 서로 다른 원문 여럿이 한 출력으로 수렴하면 그건 번역이 아니므로 원문을 지킨다.
        # 원문은 **전체 유닛**에서 찾는다. targets는 deferred 선별로 줄어들어 있어
        # 여기서 만들면 조회 실패분이 서로 다른 원문처럼 세어져 오탐이 난다.
        # 집계는 run 전체에 누적한다(output_sources) — 2차 패스 스윕이 1차에서 이미
        # 축퇴로 판정해 지운 출력을 잊지 않게. 한 번 축퇴로 판정된 출력은 이후 어느
        # 패스에서 나와도 축퇴다.
        results = self.results
        src_by_id = {u.id: u.src for u in (*self.md_units, *self.lay_units)}
        for uid, text in results.items():
            norm = " ".join(text.split())
            src = src_by_id.get(uid)
            if norm and src is not None:
                self.output_sources.setdefault(norm, set()).add(_source_signature(src))
        for pieces in self.fragments.values():
            for fsrc, fout in pieces:
                norm = " ".join(fout.split())
                if norm:
                    self.output_sources.setdefault(norm, set()).add(_source_signature(fsrc))
        for norm, srcs in self.output_sources.items():
            # 서로 다른 원문 3개 이상이 같은 출력 → 축퇴. 원문이 실제로 같은 유닛
            # (반복되는 표 헤더 등)이 같은 번역을 받는 것은 정상이므로 원문 기준으로 센다.
            # 대소문자·구두점·복수형만 다른 짧은 라벨('Training epoch'/'epochs')은 같은
            # 원문으로 친다 — 같은 정답으로 수렴한 정상 번역을 매 실행 재과금하던 오탐.
            if len(srcs) >= 3 and norm not in self.degenerate_outputs:
                self.degenerate_outputs.add(norm)
                logger.warning(
                    "번역 축퇴 출력 감지: %s (lang=%s, 원문 %d종이 동일 출력 → 원문 유지)",
                    self.job_dir.name, self.lang, len(srcs),
                )
        # 반쪽 중 하나라도 축퇴 출력이면 그 유닛의 결합 출력도 축퇴로 본다
        for uid, pieces in self.fragments.items():
            if uid in results and any(
                " ".join(fout.split()) in self.degenerate_outputs for _src, fout in pieces
            ):
                self.degenerate_outputs.add(" ".join(results[uid].split()))
        if not self.degenerate_outputs:
            self.flush_cache()
            return
        known = self.degenerate_outputs
        degenerate = [uid for uid, text in results.items() if " ".join(text.split()) in known]
        for uid in degenerate:
            results.pop(uid, None)
            if uid not in self.kept_original:
                self.kept_original.append(uid)
                self.kept_reasons["degenerate-output"] = self.kept_reasons.get("degenerate-output", 0) + 1
                self.outcomes[uid] = "kept"
        self._count_outcomes()
        # 캐시도 함께 비운다 — 축퇴 출력이 units.json에 남으면 공급자를 고친 뒤
        # force 없이 재실행해도 같은 손실이 그대로 재사용된다.
        self.flights.purge(lambda v: " ".join(v.split()) in known)
        self.flush_cache()

    def _count_outcomes(self) -> None:
        self.translated_n = sum(v == "translated" for v in self.outcomes.values())
        self.cached_n = sum(v == "cached" for v in self.outcomes.values())

    def _write_markdown(self, translations: dict[str, str]) -> None:
        rejected: set[str] = set()
        pages = assemble_pages(self.md_pages, translations, rejected=rejected)
        if rejected:
            # A layout-only mapping may have no separate Markdown request.
            # Count only units already included in total, and discard the
            # rejected cache entries so a later attempt can repair them.
            for unit in self.md_units:
                if unit.id in rejected and self.outcomes.get(unit.id) in ("cached", "translated"):
                    self.kept_original.append(unit.id)
                    self.outcomes[unit.id] = "kept"
                    reason = "markdown-structure"
                    self.kept_reasons[reason] = self.kept_reasons.get(reason, 0) + 1
                    self.flights.discard(self._unit_key(unit)[5])
            self.flush_cache()
        broken = self.kept_reasons.get("markdown-structure", 0) + len(rejected - self.outcomes.keys())
        if broken:
            self.warnings.append(f"Markdown 구조가 달라진 블록 {broken}개는 원문을 유지했습니다.")
        target = artifacts.markdown(self.run_dir, self.lang)
        _atomic_write(target, self.page_separator.join(pages))
        write_index(target, pages, self.page_separator)

    # ── 실행 단계 ────────────────────────────────────────────────────────────

    def _load_source(self) -> None:
        # POST 직후 SSE 접속(404 방지)을 위해 유닛 집계 전이라도 즉시 running을 남긴다.
        self.write_state("running", 0, 0)
        result_md = self.job_dir / "result.md"
        if not result_md.is_file():
            raise TranslateError("번역할 결과가 없습니다 — 변환이 완료된 잡인지 확인하세요")
        self.md_text = read_markdown_text(result_md)
        self.md_pages = read_pages(result_md, self.md_text, self.page_separator)

        layout_path = self.job_dir / "layout.json"
        self.layout_pages = None
        if layout_path.is_file():
            try:
                loaded = json.loads(layout_path.read_text(encoding="utf-8"))
            except Exception:
                loaded = None
            # 텍스트 블록이 있는 layout만 쓴다(artifacts.has_usable_layout과 같은 기준).
            # image 블록뿐인 옛 figure_only 잡의 layout은 번역할 유닛이 없는데도 layout.{lang}
            # .json을 만들어 그 잡이 좌표 내보내기 대상처럼 보이게 했다 — 레이아웃 없는 잡과
            # 똑같이 result.md만 번역한다.
            if isinstance(loaded, list) and artifacts.layout_has_text_blocks(loaded):
                self.layout_pages = loaded

    def _select_units(self) -> None:
        # 유닛 분리 — md(문서 순서) + layout
        self.md_units = split_markdown(self.md_text, self.page_separator, pages=self.md_pages)
        self.lay_units = layout_units(self.layout_pages) if self.layout_pages else []
        settle_references(self.md_units, self.lay_units)
        all_units = self.md_units + self.lay_units

        targets = []
        self.skipped = 0
        # 번역하지 않기로 결정한 layout 블록의 사유 — layout.{lang}.json에 실어
        # 보내면 PDF 내보내기가 "실패"가 아니라 "의도적 보존"으로 집계한다.
        self.preserved_layout: dict[str, str] = {}
        self.md_skipped = set()
        reasons: dict[str, str] = {}
        for u in all_units:
            # 유닛 자체 사유(references)가 우선, 없으면 게이트 판정 사유를 그대로 쓴다.
            reason = u.skip_reason or ("code" if u.kind == "fence" else should_skip(u.src))
            reasons[u.id] = reason
            if reason:
                self.skipped += 1
                self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1
                if u.id.startswith("lay:"):
                    self.preserved_layout[u.id] = reason
                else:
                    self.md_skipped.add(u.id)
            else:
                targets.append(u)
        self.targets = targets
        self.total = len(targets)

        # 2단 패스 — **모든 줄이 layout 블록에 커버되는** md 유닛은 layout 번역을 그대로
        # 쓰므로(유닛 단위 reconcile, _md_translations) 1차에서 빼둔다(deferred). 그
        # layout 블록이 번역에 실패한 경우에만 2차로 번역해 무손실 계약을 지킨다. 부분만
        # 걸치는 md 유닛(다중 줄 블록·표·수식 줄)은 지금처럼 1차에서 번역한다.
        # 번역하지 않기로 한 layout 블록(page_number 등)의 줄도 '커버됨'으로 본다 — 그
        # 줄은 원문 그대로가 정답이다. 종전에는 단일 개행으로 붙은 쪽 번호 줄 하나 때문에
        # md 문단이 지연되지 않아 같은 문장을 두 번 번역했다(버린 번역 6~71%).
        self.deferred = []
        if self.layout_pages is not None and self.lay_units:
            covered = layout_line_map(
                self.layout_pages, self.layout_pages, {u.id for u in self.lay_units},
            )
            if covered:
                remaining = []
                for u in self.targets:
                    if u.id.startswith("md:") and layout_covers_unit(u.src, *covered.on_page(u.page + 1)):
                        self.deferred.append(u)
                    else:
                        remaining.append(u)
                self.targets = remaining
                self.total = len(remaining)

        # md(heading 스윕·내용 판정)와 layout(ref_text) 참고문헌 규칙의 불일치 관측 — 같은
        # 영역이 result.{lang}.md와 PDF에서 서로 다르게 처리되는 사례를 리포트로 드러낸다.
        # 실제 건너뜀 사유와 deferred(layout 결과를 그대로 받는 md 유닛)로 판정한다 — 유닛의
        # heading 표시만 보면 제목 표기 없는 result.md(Unlimited-OCR)마다 오경보가 났다.
        self.ref_rule = reference_rule_mismatch(
            self.md_units, self.lay_units,
            reasons=reasons, deferred={u.id for u in self.deferred},
        )

        self.context_map = {}
        if self.cfg.context:
            for seq in (self.md_units, self.lay_units):
                prev = None
                for u in seq:
                    if prev is not None:
                        self.context_map[u.id] = prev.src[-200:]
                    prev = u

    def _prepare_run(self) -> None:
        cfg = self.cfg
        if self.client is None:
            self.client = OpenAICompatClient(cfg)
        # OpenAICompatClient는 전역 HTTP 슬롯 대기·재시도 backoff·auto 협상 중에도
        # 사용자 cancel과 내부 abort를 확인한다. 테스트/사용자 정의 client에는 이
        # 선택 API가 없어도 기존 프로토콜(complete)만으로 그대로 동작한다.
        set_cancel_check = getattr(self.client, "set_cancel_check", None)
        if callable(set_cancel_check):
            set_cancel_check(self._halted)
        self.usage.attach(self.client)
        self.write_state("running", 0, self.total)
        logger.info(
            "번역 시작: %s (lang=%s, 유닛 %d개, 건너뜀 %d)",
            self.job_dir.name, self.lang, self.total, self.skipped,
        )

        # 용어집 — 있으면 로드(캐시 안정), 없거나 force면 빌드 후 저장.
        # LLM 판정이 실패한 용어집은 '다시 판정할 것' 표식(glossary.incomplete)과 함께
        # 저장해 다음 전체 실행에서 다시 판정한다(실패한 문단만 다시 보내는 실행은 저장된 것을
        # 그대로 쓰고 표식도 둔다). 종전에는 서버를 켜기 전에 번역을 눌러
        # 실패하면 시드 전용 용어집이 영구 저장돼, 서버를 켜고 다시 돌려도 용어 일관성과
        # 첫 등장 병기가 force(전량 재과금) 없이는 돌아오지 않았다(translate-llm-6).
        gpath = self.tdir / "glossary.json"
        retry_mark = self.tdir / GLOSSARY_RETRY_MARK
        notes: list[str] = []
        glossary = Glossary() if not self.total else None
        reuse = self.retry_failed or not retry_mark.is_file()
        if gpath.is_file() and not self.force and reuse:
            try:
                glossary = Glossary.load(gpath)
            except (OSError, ValueError, KeyError, TypeError) as e:
                # 잘린·손상된 파일 — 매번 같은 오류로 실패하지 않게 다시 만든다(concurrency-9)
                notes.append("용어집 파일(glossary.json)이 손상돼 다시 만들었습니다")
                logger.warning(
                    "용어집 로드 실패 — 재생성: %s (lang=%s, %s)",
                    self.job_dir.name, self.lang, type(e).__name__,
                )
        built = glossary is None
        if built:
            # 취소(TranslateCancelled)는 build_glossary가 삼키지 않는다 → run 취소로 귀결
            glossary = build_glossary(self.md_text, self.md_units, self.client, cfg)
            if glossary.llm_ok or glossary.llm_failed:
                self.usage.add_call()
            if glossary.llm_ok:
                # 용어집 호출 성공도 엔드포인트·인증·모델이 정상이라는 증거다 — 콜드 run의
                # 첫 유닛이 빠른 400(초대형 표 등)을 받아도 잡 전체를 실패시키지 않는다
                # (translate-llm-7). 같은 클라이언트·모델로 방금 왕복이 성공했다.
                self.progressed.set()
        # 첫 등장 병기(policy D)는 번역 대상 유닛 순서로 정한다 — md와 layout 각각.
        # layout 잡에서 md 기준 first_unit만 두면 lay:* 유닛과 일치하지 않아 병기가
        # PDF·result.{lang}.md 어디에도 나오지 않았다(translate-llm-12). 건너뛴 유닛
        # (코드·참고문헌)의 등장은 번역되지 않으므로 첫 등장으로 치지 않는다.
        md_seq = [u for u in self.md_units if u.id not in self.md_skipped and not u.skip_reason]
        lay_seq = [u for u in self.lay_units if u.id not in self.preserved_layout]
        # 용어집을 이어 쓸 때는 이미 정한 자리를 지킨다 — 옮기면 병기를 잃은 유닛의 캐시 키가 바뀐다.
        changed = glossary.compute_first_units(
            md_seq, lay_seq, settled=() if built else (*self.md_units, *self.lay_units),
        )
        incomplete = glossary.llm_failed if built else retry_mark.is_file()
        if self.total and incomplete:
            notes.append("용어집 LLM 판정에 실패해 시드 용어집으로 번역했습니다 — 전체를 다시 번역하면 다시 판정합니다")
        self.glossary = glossary
        # 전체 다시 번역이 실패·취소되면 읽을 수 있는 번역은 이전 용어집의 것이다 — 게시할 때 바꿔야
        # 그 뒤의 실패 문단 재시도가 그 번역의 캐시를 그대로 쓴다.
        self.glossary_unsaved = (
            built and self.force and self.previous is not None and gpath.is_file()
        )
        if built and not self.glossary_unsaved:
            self._save_glossary()
        elif changed and not built:
            glossary.save(gpath)

        # 유닛 캐시 (dict: cache_key → 번역문)
        cache: dict[str, str] = {}
        if self.upath.is_file():
            try:
                loaded = json.loads(self.upath.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cache = loaded
            except Exception:
                cache = {}
        self.flights = SingleFlight(cache)

        self.warnings = list(glossary.warnings) + notes
        ref_rule = self.ref_rule
        if ref_rule.get("md_only") or ref_rule.get("layout_only"):
            self.warnings.append(
                "참고문헌 규칙 불일치 — 같은 원문이 한쪽 경로에서만 원문 유지됩니다"
                f" (md만 유지 {ref_rule.get('md_only', 0)}건,"
                f" layout(PDF)만 유지 {ref_rule.get('layout_only', 0)}건)"
            )
            logger.info(
                "참고문헌 규칙 불일치: %s (lang=%s, md_only=%d, layout_only=%d)",
                self.job_dir.name, self.lang, ref_rule.get("md_only", 0), ref_rule.get("layout_only", 0),
            )
        self.results = {}
        self.kept_original = []
        self.translated_n = 0
        self.cached_n = 0
        self.retried_n = 0
        self.repaired_n = 0
        self.split_n = 0
        self.sanitized_n = 0

    def _save_glossary(self) -> None:
        """새로 만든 용어집을 저장한다 — LLM 판정이 실패했으면 다시 판정할 표식을 남긴다."""
        self.glossary.save(self.tdir / "glossary.json")
        retry_mark = self.tdir / GLOSSARY_RETRY_MARK
        if self.glossary.llm_failed:
            _atomic_write(retry_mark, "\n".join(self.glossary.warnings) + "\n")
        else:
            retry_mark.unlink(missing_ok=True)

    def _write_outputs(self) -> TranslateResult | None:
        """reconcile·2차 패스·조립 후 산출물 기록. 2차 패스에서 취소되면 결과를 돌려준다."""
        if self.layout_pages is None:
            self._write_markdown(self.results)
            return None
        new_pages, mapping = self._layout_mapping()
        # 지연된 md 유닛 중 layout 번역으로 덮이지 않는 것(그 블록이 번역에 실패·축퇴)은
        # 지금 번역한다(2단 패스). SSE는 total 증가를 허용한다.
        # 방금 응답이 없던 블록이 든 유닛은 보내지 않는다 — 같은 글을 또 기다리게 될 뿐이고, 덮이는
        # 줄은 layout 번역을 쓴다. 다시 시도가 그 블록을 번역하면 이 유닛도 채워진다.
        stuck = layout_line_map(self.layout_pages, self.layout_pages, self.timed_out)
        pending = [
            u for u in self.deferred
            if self._mapped(u, mapping) is None and (not self._touches(u, stuck) or self._is_cached(u))
        ]
        if pending:
            self.total += len(pending)
            self.write_state("running", self.done, self.total)
            logger.info("layout으로 덮이지 않는 지연 md 유닛 %d개 2차 번역", len(pending))
            canceled = False
            try:
                canceled = not self._dispatch(pending)
                if not canceled:
                    # 2차 패스 유닛도 같은 축퇴 방어를 받아야 한다 —
                    # 1차 스윕은 이 dispatch 이전에 끝났다.
                    self._sweep_degenerate()
            finally:
                self.flush_cache()
            if canceled:
                return self._canceled_result()
            self._verify_endpoint_health()  # 2차 패스의 미뤄둔 4xx도 같은 기준으로 확정
            # 2차 스윕이 layout 결과까지 축퇴로 지웠을 수 있다(1차에서 원문 2종만 받은 캔드
            # 응답이 2차 지연 유닛에서 3종째가 될 때). 스윕 전 매핑으로 쓰면 리포트는 원문
            # 유지라면서 캔드 출력이 layout.{lang}.json·result.{lang}.md에 실렸다(translate-3).
            # 새로 덮이지 않게 된 지연 md 유닛은 자기 번역이 없으므로 원문으로 남는다(무손실).
            new_pages, mapping = self._layout_mapping()
        _atomic_write_json(artifacts.layout(self.run_dir, self.lang), new_pages)
        self._write_markdown(self._md_translations(mapping))
        return None

    def _layout_mapping(self) -> tuple[list, LineMap]:
        """layout.{lang}.json 페이지와 md 줄 → layout 번역 줄 매핑.

        results에는 원문 유지(kept) 유닛도 원문 그대로 들어 있다 — 그 블록은 번역 실패라
        매핑 재료에서 뺀다(md 쪽이 자기 번역으로 회복할 기회를 남긴다).
        """
        lay_trans = {u.id: self.results[u.id] for u in self.lay_units if u.id in self.results}
        preserved = getattr(self, "preserved_layout", None) or {}
        new_pages = apply_layout(self.layout_pages, lay_trans, preserved)
        kept = set(self.kept_original)
        final = {uid for uid in lay_trans if uid not in kept} | set(preserved)
        return new_pages, layout_line_map(self.layout_pages, new_pages, final)

    @staticmethod
    def _touches(u, mapping: LineMap) -> bool:
        """md 유닛에 이 layout 줄이 하나라도 들어 있는가."""
        if not mapping:
            return False
        lines, runs = mapping.on_page(u.page + 1)
        return map_unit_lines(u.src, lines, partial=True, runs=runs) is not None

    def _is_cached(self, u) -> bool:
        return not self.force and self.flights.read(self._unit_key(u)[5])[0]

    @staticmethod
    def _mapped(u, mapping: LineMap) -> str | None:
        """md 유닛 전체를 덮는 layout 번역 — 없거나 Markdown 구조를 되살릴 수 없으면 None."""
        lines, runs = mapping.on_page(u.page + 1)
        text = map_unit_lines(u.src, lines, runs=runs)
        if text is None or restore_structure(u.src.rstrip("\n"), text, u.kind) is None:
            return None
        return text

    def _md_translations(self, mapping: LineMap) -> dict[str, str]:
        """md 유닛별 최종 번역 — 유닛 단위 reconcile (translate-llm-1).

        모든 줄이 layout 번역으로 덮이는 유닛은 layout 번역을 쓴다(PDF·리더와 같은 표기).
        아니면 그 유닛 자신의 번역을, 둘 다 없으면 원문을 둔다. 종전 줄 단위 reconcile은
        커버리지 0.7 이상이면 md 유닛 번역을 전부 버리고 원문 줄로 출력을 다시 만들어,
        여러 줄 블록·상충 중복·수식 정의 줄이 result.ko.md에 영어로 남았다.
        건너뛴 md 유닛(참고문헌·코드)은 md 쪽 보존 정책을 따른다.
        """
        out: dict[str, str] = {}
        kept = set(self.kept_original)
        for u in self.md_units:
            if u.skip_reason or u.id in self.md_skipped:
                continue
            mapped = self._mapped(u, mapping)
            if mapped is not None:
                out[u.id] = mapped
            elif u.id in self.results and u.id not in kept:
                out[u.id] = self.results[u.id]
            else:
                # 자기 번역이 실패(원문 유지·축퇴)한 유닛도 layout 번역이 덮는 줄은 옮긴다 — 1쪽 md
                # 유닛(19줄)이 실패하자 같은 문장의 layout 번역(제목·초록·서론)까지 버려 한국어
                # 미리보기·result.ko.md의 1·6·12·20쪽이 통째로 영어였다(실앱 4B, PDF·리더는 한국어).
                lines, runs = mapping.on_page(u.page + 1)
                partial = map_unit_lines(u.src, lines, partial=True, runs=runs)
                if partial is not None:
                    out[u.id] = partial
                elif u.id in self.results:
                    out[u.id] = self.results[u.id]
        return out

    def _verify_any_translation(self) -> None:
        """한국어로 옮긴 유닛이 하나도 없으면 실패시킨다 — 원문뿐인 문서를 '완료'로 내지 않는다.

        이름·코드 조각처럼 원문 그대로가 정상인 유닛만 남은 문서는 실패가 아니다. 실패하면
        이전에 게시된 번역이 그대로 남는다."""
        failed = [uid for uid in self.kept_original if uid not in self.name_echoes]
        if not failed:
            return
        for u in (*self.md_units, *self.lay_units):
            if self.outcomes.get(u.id) in ("translated", "cached") and _shows_korean(
                u.src, self.results.get(u.id, ""),
            ):
                return
        reasons = {**self.kept_reasons}
        reasons["gate-rejected"] = reasons.get("gate-rejected", 0) - len(self.name_echoes)
        reason = max(reasons, key=reasons.__getitem__)
        if reason == "gate-rejected":
            raise TranslateError(self._no_korean_message(len(failed)))
        raise TranslateError(
            f"번역된 문단이 하나도 없습니다 — 번역할 문단 {len(failed)}개가 모두 실패했습니다"
            f"(주된 사유: {_KEPT_LABELS.get(reason, reason)}). 번역 모델({self.cfg.model})과 서버"
            " 설정을 확인한 뒤 다시 시도하세요."
        )

    def _changed_numbers(self) -> list[dict]:
        """숫자가 원문과 다를 수 있는 산문 유닛 — [{"unit", "page"}]. 원문은 싣지 않는다.

        표는 게이트가 이미 거부했다. md와 layout에 같은 문단이 있으면 한 번만 센다."""
        found: list[dict] = []
        seen: set[tuple[int, str]] = set()
        for u in (*self.md_units, *self.lay_units):
            text = self.results.get(u.id)
            if (
                text is None or self.outcomes.get(u.id) not in ("translated", "cached")
                or not re.search(r"\d", u.src) or is_table(u.src)
                or not numbers_changed(u.src, text, mask(u.src)[1])
            ):
                continue
            page = u.page + 1 if u.id.startswith("md:") else u.page
            if (page, u.src.strip()) not in seen:
                seen.add((page, u.src.strip()))
                found.append({"unit": u.id, "page": page})
        return found

    def _finish(self) -> TranslateResult:
        cfg = self.cfg
        if self.flights.confirm():
            self.flush_cache()  # 이름뿐인 문서처럼 원문 그대로가 정상인 결과
        prior_cache_n = self.flights.prior_count
        prior_hits = self.flights.prior_hits
        # 캐시 전량 무효화 안내 — PROMPT_V·모델·샘플링을 바꾸면 units.json 키가 전부
        # 달라져 기존 잡이 조용히 전량 재번역된다(그만큼 API 비용·시간이 든다).
        # 종전에는 이 사실이 어디에도 남지 않아 운영자가 청구서를 보고서야 알았다.
        if prior_cache_n and not prior_hits and not self.force and self.total:
            msg = (
                f"기존 캐시 {prior_cache_n}건이 하나도 적중하지 않아 유닛 {self.total}개를 "
                f"전량 재번역했습니다 — 프롬프트 버전(PROMPT_V={PROMPT_V})·모델"
                f"({cfg.model})·샘플링 설정 중 하나가 바뀌면 units.json 키가 전부 달라집니다. "
                "업그레이드 직후라면 정상이며, 잡마다 1회만 발생합니다."
            )
            self.warnings.append(msg)
            logger.warning("번역 캐시 전량 무효: %s (lang=%s) — %s", self.job_dir.name, self.lang, msg)

        changed_numbers = self._changed_numbers()
        if changed_numbers:
            pages = sorted({item["page"] for item in changed_numbers})
            where = ", ".join(map(str, pages[:10])) + (" 등" if len(pages) > 10 else "")
            self.warnings.append(
                f"숫자가 원문과 다를 수 있는 번역 문단이 {len(changed_numbers)}개 있습니다"
                f"({where}쪽) — 원문과 대조해 확인하세요."
            )

        api_mode = getattr(self.client, "api_mode_used", "") or cfg.api_mode
        self.warnings = list(dict.fromkeys([
            *self.warnings, *getattr(self.client, "compatibility_warnings", ()),
        ]))
        self._count_outcomes()
        no_target_reason = ""
        if not self.total:
            if self.skipped and self.skip_reasons.get("already-korean") == self.skipped:
                no_target_reason = "이미 한국어인 문서입니다."
            elif self.skip_reasons.get("non-linguistic"):
                no_target_reason = "번역할 영어 문장이 없습니다. 현재 영어에서 한국어로 번역할 수 있습니다."
            else:
                no_target_reason = "번역할 영어 본문이 없습니다. 코드·수식·참고문헌은 원문을 유지합니다."
            self.warnings.append(no_target_reason)
        _atomic_write_json(self.run_dir / "report.json", {
            "run_id": self.run_id,
            "page_separator": self.page_separator,
            # A later attempt can replace state.json with different cache settings.
            "cache_config": {
                "model": cfg.model, "prompt_v": PROMPT_V, "context": cfg.context,
                "temperature": cfg.temperature, "reasoning": cfg.reasoning,
                "request_variant": cfg.request_variant,
            },
            "total": self.total,
            "no_targets": not self.total,
            "no_target_reason": no_target_reason,
            "kept_original": self.kept_original,
            "retried": self.retried_n,
            "repaired": self.repaired_n,
            "split": self.split_n,
            "sanitized": self.sanitized_n,
            "skipped": self.skipped,
            # 사유별 내역 — 총합(skipped/kept_original)만으로는 "왜 영어로 남았나"를
            # 구분할 수 없어 사용자·프런트가 원인을 알 방법이 없었다.
            "skip_reasons": self.skip_reasons,
            "kept_reasons": self.kept_reasons,
            # 출력 게이트가 규칙별로 몇 번 거부했나 — 래더가 흡수한 건까지 포함한다.
            # gate_reasons 합 ≫ kept_reasons["gate-rejected"]이면 오탐이 비용만
            # 태우고 있다는 신호다(임계값 회귀 감시 지표).
            "gate_reasons": self.gate_reasons,
            # 이번 run 시작 시점의 units.json 항목 수와 그중 실제 재사용된 건수 —
            # cache_prior>0인데 cache_reused==0이면 PROMPT_V·모델·샘플링 변경으로
            # 캐시가 전량 무효화돼 전량 재번역(비용)이 발생한 것이다.
            "cache_prior": prior_cache_n,
            "cache_reused": len(prior_hits),
            # 이전 캐시 중 현재 출력 게이트에 걸려 버리고 다시 번역한 유닛 수
            "cache_rejected": self.cache_rejected,
            "reference_rule": self.ref_rule,
            # 여러 자리 수·소수가 원문과 다를 수 있는 산문 유닛 — 표기만 달라진 경우도 있어
            # 거부하지 않고 알리기만 한다
            "number_mismatch": {
                "count": len(changed_numbers), "units": changed_numbers[:_NUMBER_UNITS_MAX],
            },
            "usage": self.usage.report(),
            "cached": self.cached_n,
            "translated": self.translated_n,
            "api_mode": api_mode,
            "temperature": cfg.temperature,
            "temperature_omitted": bool(getattr(self.client, "temperature_omitted", cfg.temperature == "none")),
            "responses_input_list": bool(getattr(self.client, "responses_input_list", False)),
            "warnings": self.warnings,
        })
        success = publication.validate_run(
            self.job_dir, self.lang, self.run_id, self.page_separator,
            page_count=len(self.md_pages), has_layout=self.layout_pages is not None,
        )
        sync_directory(self.run_dir)
        sync_directory(self.run_dir.parent)
        # This can read a large old layout. Keep it outside the commit lock
        # and leave the final cancellation check immediately before publication.
        publication.remember_publication(self.job_dir, self.lang, self.previous)
        if self.glossary_unsaved:
            self._save_glossary()
        self.write_state("done", self.total, self.total, success=success)
        if self.standalone:
            # Direct Python callers historically read flat files. API requests
            # always use the pinned run and never depend on these copies.
            for src in (
                artifacts.markdown(self.run_dir, self.lang),
                artifacts.markdown(self.run_dir, self.lang).with_suffix(".pages.json"),
                self.run_dir / "report.json",
                *([artifacts.layout(self.run_dir, self.lang)] if self.layout_pages is not None else []),
            ):
                target = self.tdir if src.name == "report.json" else self.job_dir
                try:
                    _atomic_write(target / src.name, src.read_bytes().decode("utf-8"))
                except OSError:
                    logger.warning("이전 형식의 사본을 저장하지 못했습니다: %s", src.name)

        logger.info(
            "번역 완료: %s (lang=%s, 번역 %d·캐시 %d·원문유지 %d)",
            self.job_dir.name, self.lang, self.translated_n, self.cached_n, len(self.kept_original),
        )
        return TranslateResult(
            status="done", total=self.total, translated=self.translated_n, cached=self.cached_n,
            run_id=self.run_id, no_target_reason=no_target_reason,
            kept_original=self.kept_original, skipped=self.skipped, api_mode=api_mode,
        )

    def execute(self) -> TranslateResult:
        self._load_source()
        self._select_units()
        if self._cancel_set():
            return self._canceled_result()
        self._prepare_run()

        # 취소: 디스패치 전 선체크
        if self._cancel_set():
            self.flush_cache()
            return self._canceled_result()

        canceled = False
        try:
            canceled = not self._dispatch(self.targets)
        finally:
            # 정상·오류·취소 모든 경로에서 부분 캐시 보존 — 오류 전파 시에도 마지막
            # 주기 flush 이후 완료된 유닛의 번역이 유실되지 않게 한다.
            self.flush_cache()

        if canceled:
            return self._canceled_result()

        # 산출물을 쓰기 전에 판정한다 — 실패로 결론나면 부분 번역이 result.{lang}.md로
        # 나가지 않고 state는 error가 된다(캐시는 위 finally에서 이미 보존됐다).
        self._verify_endpoint_health()

        self._sweep_degenerate()

        early = self._write_outputs()
        if early is not None:
            return early
        self._verify_any_translation()
        return self._finish()


def run_translation(
    job_dir: Path,
    lang: str,
    cfg: TranslateConfig,
    *,
    page_separator: str = "\n\n---\n\n",
    progress: Callable[[int, int], None] | None = None,
    cancel: threading.Event | None = None,
    force: bool = False,  # True면 유닛 캐시를 읽지 않고 전부 재번역 (쓰기는 함)
    retry_failed: bool = False,  # True면 저장된 용어집을 그대로 써 원문으로 남은 유닛만 보낸다
    client=None,  # 테스트 주입용 — None이면 cfg로 OpenAICompatClient 생성
    run_id: str | None = None,
) -> TranslateResult:
    """job_dir의 result.md(+ 있으면 layout.json)를 lang으로 번역한다.

    산출물·캐시·상태 파일 계약은 types.py 모듈 docstring 참조.
    실패 시 TranslateError(사용자 표시용 한국어 메시지)를 던지고
    state.json에 error를 남긴다. 취소 시 부분 캐시는 보존된다.
    """
    run = _TranslationRun(
        job_dir=Path(job_dir),
        lang=lang,
        cfg=cfg,
        page_separator=page_separator,
        progress=progress,
        cancel=cancel,
        force=force,
        retry_failed=retry_failed,
        client=client,
        run_id=run_id,
    )
    try:
        return run.execute()
    except TranslateError as e:
        # 전역 HTTP 슬롯/재시도 대기에서 cancel을 관찰한 client도 TranslateError
        # 계열로 빠져나온다. 사용자가 이미 취소한 잡을 error로 덮어쓰지 않는다.
        if run._cancel_set():
            return run._canceled_result()
        run.write_state("error", run.done, run.total, error=str(e))
        raise
    except Exception as e:  # noqa: BLE001 — 사용자용 메시지로 감싸 재발생
        logger.exception("번역 중 오류: %s (lang=%s)", run.job_dir.name, lang)
        if run._cancel_set():
            return run._canceled_result()
        run.write_state("error", run.done, run.total, error=f"번역 중 오류: {e}")
        raise TranslateError(f"번역 중 오류: {e}") from e
    finally:
        run.usage.detach()
