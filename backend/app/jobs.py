"""잡 상태 저장(JobStore) · SSE 이벤트 브로커 · 단일 워커 스레드."""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import json
import logging
import os
import queue
import re
import shutil
import threading
import time
import unicodedata
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from . import storage
from .pipeline import artifacts, publication, rerun
from .storage import atomic_json

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable

    from .config import Settings
    from .engine.base import OCREngine

logger = logging.getLogger(__name__)

_META_NAME = "meta.json"
_UNCERTAIN_DELETE = ".delete-uncertain"
_DELETE_PENDING = ".delete-pending-"
# 빈 공간이 없을 때의 삭제 표식 — 잡 디렉터리 안에서 meta.json의 이름만 이것으로 바꾼다.
_DELETED_IN_PLACE = ".deleted"
_NO_SPACE = (errno.ENOSPC, errno.EDQUOT)
_EVENT_QUEUE_MAX = 2000
# EventSource 최초 연결·자동 재연결 전에 생성된 OCR 토큰을 복구한다. 페이지별
# decoded 문자 상한(16,384) × 최대 200페이지보다 넉넉하고, 단일 OCR 워커라
# 동시에 커지는 히스토리는 하나뿐이다. 터미널 이벤트에서 즉시 폐기한다.
_TOKEN_HISTORY_MAX_CHARS = 8 * 1024 * 1024
# 아직 워커 큐에 제출되지 않은(업로드 중) 잡의 정렬 키 — 제출된 잡보다 항상 뒤.
_UNSUBMITTED_SEQ = float("inf")
# 재시작이 실행 중이던 잡을 마감하는 사유 — 정상 종료(멈춘 자리)와 다음 기동(복원)이 함께 쓴다.
INTERRUPTED_MESSAGE = "서버 재시작으로 중단되었습니다"
# Job.stop_reason 값
_STOP_USER = "user"
_STOP_SHUTDOWN = "shutdown"
# 실패한 페이지만 다시 읽던 잡이 끝까지 못 가고 완료로 돌아왔을 때 참고로 남기는 문구의 머리
_REREAD_STOPPED = "실패한 페이지를 다시 읽다가 멈췄습니다"
# JobStore.create가 만드는 잡 디렉터리 이름 — 재시작 정리가 이 형식만 건드린다.
_JOB_DIR_NAME = re.compile(r"^j_[0-9a-f]{12}$")
# 쓰다 만 파일의 이름 — storage.atomic_json과 pipeline.artifacts가 붙이는 임시 이름(점 + 대상 이름 +
# 32자리 난수 + .tmp), 병합기의 고정된 임시 이름, 페이지 하나를 다시 만드는 임시 디렉터리.
_INTERRUPTED_WRITE = re.compile(
    r"\.[^/]+\.[0-9a-f]{32}\.tmp|\.(?:result\.md|layout\.json|boxes\.json)\.tmp"
    r"|\.page-retry-[a-z0-9_]{8}"
)
# SSE 구독자 상한. 브라우저 탭 하나는 채널당 스트림 1개(잡 이벤트·번역 이벤트)라
# 채널당 8이면 같은 잡을 탭 여덟 개로 봐도 넉넉하다. 전체 상한은 SSE 폴 스레드 예산
# (api._SSE_LIMITER = 64)과 같게 둔다 — 그 이상은 어차피 폴 차례를 기다린다. 상한이
# 없으면 스크립트 하나가 본문을 읽지 않는 연결 수천 개로 구독자 큐(각 2000건)와 접속
# replay 사본(각 최대 8M자)을 연결 수에 비례해 쌓을 수 있었다.
_SUBSCRIBERS_PER_CHANNEL = 8
_SUBSCRIBERS_TOTAL = 64
# 채널별 마지막 발행 시각 메모 상한 — 터미널 이벤트(done/error)에서 지우지만, 끝나지 않은
# 채널이 쌓여도 무한히 자라지 않게.
_ACTIVITY_MAX_CHANNELS = 4096
# 한 번도 준비된 적 없는 모델 서비스를 대기 상한 뒤에도 계속 확인하는 간격(초)
_FIRST_START_POLL_S = 2.0


class SubscriberLimitError(RuntimeError):
    """SSE 구독자 상한 초과 — 라우트가 503 + Retry-After(재시도)로 옮긴다."""


class DeleteUncertainError(OSError):
    """삭제 표식의 롤백을 확인할 수 없어 원본을 격리했다."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _default_progress() -> dict:
    return {"phase": "render", "current_page": 0, "total_pages": 0, "chunk": 0, "total_chunks": 0}


# notices를 따로 기록하기 전(meta에 "notices" 키가 없는) 잡의 warnings 가운데 정보성 메모를
# 가려내는 문구. runner가 지금 notices로 남기는 메시지의 고정 부분과 같아야 한다
# (tests/test_job_notices.py가 실제 runner 출력으로 대조한다). 옛 잡도 페이지 단위 엔진
# 안내·복구에 성공한 재처리 경위 때문에 'degraded'·'주의 N건'으로 보이지 않게 한다.
LEGACY_NOTICE_MARKERS = (
    "엔진은 페이지 단위 모델이라 문서를 페이지별로 처리했습니다",
    "개선되어 단독 재처리 결과를 채택",
    "측정 한계로 판단",
    "페이지별 재처리",  # 청크 복구 경위(MAX_LENGTH 도달·반복 감지·청크 변환 실패)
    # 0.1.0의 sidecar 엔진이 복구에 성공한 재시작·모델 로딩 대기를 warnings로 남긴 문구. 엔진은
    # 삭제됐지만 그때 변환한 잡에는 남아 있다. 복귀에 실패한 쪽은 다른 경고가 따로 남아 있으므로
    # 실제 손실은 가려지지 않는다.
    "sidecar 재시작/모델 재로드 대기 중",
    "모델 로딩 대기 중… (최초 기동은",
)


def split_legacy_warnings(messages: list[str]) -> tuple[list[str], list[str]]:
    """옛 meta의 단일 warnings 목록 → (경고, 참고). 순서는 각각 보존한다."""
    warnings: list[str] = []
    notices: list[str] = []
    for message in messages:
        text = str(message)
        target = notices if any(marker in text for marker in LEGACY_NOTICE_MARKERS) else warnings
        target.append(text)
    return warnings, notices


@dataclass
class Job:
    id: str
    filename: str
    mode: str
    dpi: int
    dir: Path
    workflow: str = "reader"
    status: str = "queued"  # queued|running|done|error|canceled
    created_at: str = field(default_factory=_now_iso)
    progress: dict = field(default_factory=_default_progress)
    error: str | None = None
    # 실제 품질 저하(플레이스홀더·원본 줄 이미지·충실도 미달 잔존·페이지 경계 불일치 …)
    # — quality.state는 이것만으로 정한다. 처리 경위·안내는 notices(정보성)로 따로 둔다.
    warnings: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    delete_requested: bool = False
    delete_uncertain: bool = False  # 쓰기는 중지하되, 늦게 끝난 워커도 원본을 지우면 안 된다.
    # 변환에 사용된 엔진/모델 메타 — 완료 후에도 어떤 모델로 변환했는지 확인 가능.
    # 구버전 meta.json에는 없으므로 복원 시 None 허용 (필드 부재 = 알 수 없음).
    engine: str | None = None
    model_id: str | None = None
    model_revision: str | None = None
    provider: str | None = None
    runtime: str | None = None
    # 워커 큐 제출 순번(런타임 전용, meta.json 미기록). 업로드 본문 수신이 끝난 뒤에야
    # submit()되므로 생성 순서와 어긋날 수 있다 — queue_position이 이 값을 쓴다.
    # 아직 제출 전(업로드 중)이면 None.
    submit_seq: int | None = None
    # 이 잡의 result.md를 조립한 페이지 구분자(PAGE_SEPARATOR) — 생성 시점 값을 meta에
    # 고정한다. 예전에는 읽는 쪽(/html·Q&A·번역)이 모두 **현재** 설정을 써서, 운영자가
    # 값을 바꾸면 기존 잡 전부의 페이지 분할이 깨졌다(Q&A가 다른 페이지를 근거로 답하는
    # 조용한 오답 포함). None = 알 수 없음(호출자가 현재 설정으로 대신한다).
    page_separator: str | None = None
    # 업로드·검증(probe)을 마치고 워커 큐에 제출됐는가 — meta.json에 기록된다.
    # 신규 업로드는 검증·제출 전까지 임시 디렉터리에만 존재한다.
    # 구버전 meta에는 이 표식이 없을 수 있다(부분 업로드이므로 자동 재개 금지).
    submitted: bool = False
    # 워커 큐 제출 순서 키(time.time_ns 기반, 스토어 안에서 단조 증가) — meta.json에 남아 재시작
    # 때 대기 잡을 원래 큐 순서로 다시 제출한다. created_at은 초 단위라 같은 초에 올린 잡은
    # 무작위 잡 ID로 순서가 갈렸고, 생성 순서는 큰 파일을 먼저 올리기 시작한 경우 실제 제출
    # 순서와 다르다. 구버전 meta·미제출 잡은 None(복원은 created_at으로 대신한다).
    submit_order: int | None = None
    # 워커가 큐에서 꺼내 실행을 맡았는가(런타임 전용). 상태는 모델 로딩 대기 동안
    # 여전히 queued라, '아직 아무도 맡지 않은 대기 잡'만 API가 즉시 취소할 수 있도록
    # 상태와 별도로 둔다 — JobStore.claim/try_cancel_queued가 같은 락에서 판정한다.
    claimed: bool = False
    document_id: str | None = None
    hidden: bool = False
    registration_pending: bool = False
    # Only used for the initial insert. Subsequent permissions live in the library.
    initial_external_allowed: bool = True
    # 취소 이벤트를 세운 이유(런타임 전용). 서버 종료도 사용자 취소와 같은 이벤트로 일을 멈추므로
    # 이벤트만으로는 둘을 구분할 수 없다. 사용자 취소가 항상 이긴다. 종료 표시 없이 이벤트만
    # 서 있으면 사용자 취소로 본다.
    stop_reason: str | None = None
    # 실행 시작·종료 시각(UTC ISO 초 단위) — mark_running/mark_finished가 찍고 meta에
    # 남는다. created_at만으로는 대기·처리 시간을 알 수 없었다(벤치마크·운영 관측).
    # None = 아직 아님/알 수 없음: 대기 중 취소된 잡은 started_at이 없고, 서버 재시작으로
    # 중단된 잡은 실제로 멈춘 시각을 몰라 finished_at을 비워 둔다. 구버전 meta에도 없다.
    started_at: str | None = None
    finished_at: str | None = None
    # notices 이전 meta(키 없음)에서 읽은 원래의 합쳐진 warnings(런타임 전용). None이 아니면
    # meta()가 분리 결과 대신 이 목록을 warnings로 쓰고 notices 키를 쓰지 않는다 — 기동마다
    # 지금의 LEGACY_NOTICE_MARKERS로 다시 가른다. 예전에는 page_separator를 고정하며 meta를
    # 다시 쓸 때 분리 결과를 영구 기록해, 표식을 고친 뒤에도 이식된 잡은 다시 가르지 못했다.
    legacy_warnings: list[str] | None = None
    # 끝내 읽지 못해 자리표시자로 남은 페이지(1부터). 이 기록이 없는 옛 meta는 빈 목록이다.
    failed_pages: list[int] = field(default_factory=list)
    # 마지막으로 다시 시도한 시각 — 목록은 새 접수처럼 맨 앞에 놓는다(created_at은 그대로)
    resubmitted_at: str | None = None
    # 다시 시도로 대기·실행 중인 잡이 돌아갈 자리(meta에 남는다): failed_pages_only와 접수 전의
    # progress·started_at·finished_at. failed_pages_only면 완료된 결과의 실패한 페이지만 다시
    # 읽으며, 어떻게 끝나도 완료로 돌아간다. 아니면 None.
    retry: dict | None = None
    # 결과 파일들이 한 번의 변환·다시 읽기에서 나온 것인가(런타임 전용). 새 결과를 옮기다 멈춘
    # 잡만 거짓이다 — 옛것과 새것이 섞여 있어 완료된 결과로 내줄 수 없다(rerun.unfinished).
    result_whole: bool = True
    # 결과를 새 페이지로 바꾸는 순간을 읽는 쪽에 알린다(런타임 전용)
    result_switch: publication.ResultSwitch = field(default_factory=publication.ResultSwitch)

    @property
    def rereads(self) -> bool:
        """완료된 결과에서 실패한 페이지만 다시 읽는 중(대기 포함)인가."""
        return bool(self.retry and self.retry.get("failed_pages_only"))

    @property
    def rereading(self) -> bool:
        """다시 읽는 동안에도 앞서 완료된 결과를 그대로 내주는가."""
        return self.status in ("queued", "running") and self.rereads and self.result_whole

    @property
    def has_result(self) -> bool:
        """완료된 결과를 내줄 수 있는가 — 리더·내보내기·Q&A의 기준이다."""
        return self.status == "done" or self.rereading

    def retryable(self) -> bool:
        """다시 시도할 수 있는 상태인가(번역이 도는지는 호출자가 따로 본다)."""
        if self.delete_requested:
            return False
        if self.status == "done":
            return bool(self.failed_pages)
        return self.status in ("error", "canceled") and artifacts.source_pdf(self.dir).is_file()

    def requeue(self) -> None:
        """다시 시도 — 새로 접수한 잡처럼 되돌린다(저장은 호출자 몫)."""
        if not self.rereads:  # 결과를 다 옮기지 못하고 멈춘 잡은 처음 돌아갈 자리를 지킨다
            self.retry = {
                "failed_pages_only": self.status == "done", "progress": self.progress,
                "started_at": self.started_at, "finished_at": self.finished_at,
            }
        self.status, self.error = "queued", None
        self.progress = _default_progress()
        self.started_at = self.finished_at = None
        self.claimed, self.stop_reason = False, None
        self.submitted = True
        self.resubmitted_at = _now_iso()

    def apply_reread(self, fields: dict) -> None:
        """다시 읽은 페이지를 옮긴 뒤의 기록(rerun)을 잡에 반영한다."""
        self.failed_pages = _page_list(fields["failed_pages"])
        self.warnings, self.notices = list(fields["warnings"]), list(fields["notices"])

    def return_to_done(self, status: str, reason: str | None) -> None:
        """실패한 페이지만 읽던 잡을 완료로 되돌린다. status·reason은 이번 실행이 끝난 사정이다."""
        before = self.retry or {}
        self.progress = before.get("progress") or self.progress
        if self.status == "queued":  # 시작하지 못했다
            self.started_at, self.finished_at = before.get("started_at"), before.get("finished_at")
        else:
            self.finished_at = _now_iso()
        self.status, self.error, self.retry = "done", None, None
        # 앞선 다시 시도의 사정은 지금 상태를 설명하지 않는다
        self.notices = [n for n in self.notices if not n.startswith(_REREAD_STOPPED)]
        if status == "error":
            self.notices.append(f"{_REREAD_STOPPED} — {reason}")

    def mark_running(self) -> None:
        """실행 시작 — 상태와 시작 시각을 함께 바꾼다(저장은 호출자 몫)."""
        self.status = "running"
        self.started_at = _now_iso()
        if not self.rereads:
            self.retry = None
        # 다시 실행되는 잡의 메시지는 새로 쌓인다 — 옛 meta 모양을 더는 지키지 않는다
        self.legacy_warnings = None

    def mark_finished(self, status: str, error: str | None = None) -> None:
        """터미널 상태(done|error|canceled)로 마감 — 상태·오류·종료 시각을 함께 바꾼다."""
        self.status = status
        self.error = error
        self.finished_at = _now_iso()

    def _result_block(self, *, include_files: bool = True) -> dict | None:
        if not self.has_result:
            return None
        base = f"/api/jobs/{self.id}"

        def _urls(subdir: str) -> list[str]:
            # include_files=False면 디렉터리 스캔 자체를 건너뛴다 — 목록 폴링처럼
            # 전 페이지 URL이 필요 없는 호출부의 전수 스캔 비용을 없앤다.
            # 키는 항상 유지하므로 기존 클라이언트 계약은 불변.
            if not include_files:
                return []
            d = self.dir / subdir
            if not d.is_dir():
                return []
            # 이미지 파일만 — images/boxes.json 같은 메타 파일은 목록에서 제외
            return [
                f"{base}/files/{subdir}/{f.name}"
                for f in sorted(d.iterdir())
                if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")
            ]

        return {
            "markdown_url": f"{base}/markdown",
            "html_url": f"{base}/html",
            "archive_url": f"{base}/archive",
            "original_archive_url": f"{base}/archive?scope=original",
            "viewer_manifest_url": f"{base}/viewer-manifest",
            "images": _urls("images"),
            "layouts": _urls("layout"),
            "pages": _urls("pages"),
            # 레이아웃 뷰/다운로드 가능 여부 — 레이아웃 기능(P14) 이전에 변환된
            # 잡에는 layout.json이 없어 /layout*이 404가 난다. 프런트가 이 플래그로
            # 버튼을 비활성화한다 (없으면 재변환 필요). 파일 존재가 아니라 텍스트 블록이
            # 있는가로 판정한다 — figure_only 엔진의 옛 잡(image 블록뿐인 layout.json)은
            # /layout·/pdf가 404·409인데 이 플래그만 True여서 버튼이 헛돌았다.
            "has_layout": artifacts.has_usable_layout(self.dir),
        }

    def to_dict(
        self, queue_position: int | None = None, *, include_files: bool = True,
        translating: bool = False,
    ) -> dict:
        d = {
            "job_id": self.id,
            "filename": self.filename,
            "status": self.status,
            "mode": self.mode,
            "workflow": self.workflow,
            "created_at": self.created_at,
            "progress": dict(self.progress),
            "error": self.error,
            "warnings": list(self.warnings),
            # 정보성 메모(품질 저하 아님) — 프런트는 흐린 '참고 N건'으로 보여 준다
            "notices": list(self.notices),
            "result": self._result_block(include_files=include_files),
            # 신규 필드(추가만 — 기존 필드 의미 불변). 구 잡은 null.
            "engine": self.engine,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "provider": self.provider,
            "runtime": self.runtime,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "failed_pages": list(self.failed_pages),
            "retryable": not translating and self.retryable(),
        }
        if self.document_id:
            d["document_id"] = self.document_id
        # 선택 필드 — queued 잡에만 존재(계약). running/터미널 잡은 필드 자체가 없다.
        if queue_position is not None:
            d["queue_position"] = queue_position
        # 선택 필드 — 완료된 결과를 내주면서 실패한 페이지만 다시 읽는 동안에만 존재(계약)
        if self.rereading:
            d["rereading"] = True
        return d

    def meta(self) -> dict:
        meta = {
            "id": self.id,
            "filename": self.filename,
            "mode": self.mode,
            "workflow": self.workflow,
            "dpi": self.dpi,
            "status": self.status,
            "created_at": self.created_at,
            "progress": self.progress,
            "error": self.error,
            "warnings": self.warnings,
            "notices": self.notices,
            "engine": self.engine,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "provider": self.provider,
            "runtime": self.runtime,
            "submitted": self.submitted,
            "submit_order": self.submit_order,
            "page_separator": self.page_separator,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "failed_pages": self.failed_pages,
        }
        # Preserve an opt-out across a crash between publishing the PDF and
        # inserting its document. Once submitted, the library owns the policy.
        if not self.submitted and not self.initial_external_allowed:
            meta["initial_external_allowed"] = False
        if self.resubmitted_at is not None:
            meta["resubmitted_at"] = self.resubmitted_at
        if self.retry is not None:
            meta["retry"] = self.retry
        if self.legacy_warnings is not None:
            # 옛 meta는 분리 전 모양 그대로 — 분류는 기동마다 지금 표식으로 다시 한다
            meta["warnings"] = list(self.legacy_warnings)
            del meta["notices"]
        return meta

    def finished_meta(self) -> dict:
        """다시 읽는 잡이 지금 내주는 결과의 meta — 다시 읽기 전 완료된 때의 모습이다."""
        before = self.retry or {}
        meta = {
            **self.meta(), "status": "done", "error": None,
            **{key: before.get(key) for key in ("progress", "started_at", "finished_at")},
        }
        meta.pop("retry", None)
        return meta


def _created_order(created_at: str) -> int:
    """submit_order가 없는 잡(구버전 meta)의 복원 순서 키 — created_at(초)을 ns로."""
    try:
        return int(datetime.fromisoformat(created_at).timestamp()) * 1_000_000_000
    except (TypeError, ValueError):
        return 0


def _search_key(text: str) -> str:
    """파일 이름 검색의 비교 형태 — macOS가 분해해 올린 한글(NFD)과 대소문자를 구분하지 않는다."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())


class JobStore:
    def __init__(self, jobs_dir: Path, library=None) -> None:
        self.library = library
        self.jobs_dir = jobs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._submit_seq = 0
        self._last_submit_order = 0
        # jobs/.recovery에 있는 작업 디렉터리 수와, 이번 시작에서 읽지 못해 제자리에 두고 건너뛴
        # 작업 수 — 둘 다 목록에 보이지 않는 작업이다. 접수를 마치지 못한 업로드는 세지 않는다.
        self.quarantined_jobs = 0
        self._skipped: set[str] = set()
        # 서버가 종료 중인가 — Worker가 자기 판정(Worker.shutting_down)을 연결한다.
        self.shutting_down: Callable[[], bool] = lambda: False
        self._lock = threading.RLock()

    def create(
        self, filename: str, mode: str, dpi: int, engine_info: dict | None = None,
        page_separator: str | None = None, workflow: str = "reader", *, staged: bool = False,
        external_allowed: bool = True,
    ) -> Job:
        job_id = f"j_{uuid.uuid4().hex[:12]}"
        job_dir = self.jobs_dir / (f".incoming-{job_id}" if staged else job_id)
        job_dir.mkdir(parents=True)
        job = Job(
            id=job_id, filename=filename, mode=mode, dpi=dpi, dir=job_dir,
            page_separator=page_separator, workflow=workflow,
            initial_external_allowed=external_allowed,
        )
        if engine_info:
            job.engine = engine_info.get("engine")
            job.model_id = engine_info.get("model_id")
            job.model_revision = engine_info.get("model_revision")
            job.provider = engine_info.get("provider")
            job.runtime = engine_info.get("runtime")
        if not staged:
            try:
                with self._lock:
                    self.save(job)
                    if self.library:
                        self.library.register(job)
                    self._jobs[job_id] = job
            except OSError:
                shutil.rmtree(job.dir, ignore_errors=True)
                raise
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job if job and not job.hidden else None

    def list(self, limit: int = 50) -> list[Job]:
        with self._lock:
            jobs = self._newest_first()
        return jobs[:limit]

    def _newest_first(self) -> list[Job]:
        """목록 순서 — 다시 시도한 잡은 새로 접수한 것처럼 그 시각으로 줄 세운다(락 안에서 부른다)."""
        return sorted(
            (j for j in self._jobs.values() if not j.hidden),
            key=lambda j: j.resubmitted_at or j.created_at, reverse=True,
        )

    def page(
        self, limit: int = 50, before: str | None = None, q: str = "",
    ) -> tuple[list[Job], bool, int]:
        """최신순 목록의 한 쪽 — (잡들, 뒤에 더 있는가, 전체 수).

        예전 목록은 최신 50건 고정이라 51번째부터의 잡은 UI에서 보이지도 지워지지도
        않았다(TTL 기본 0 — 디스크만 계속 는다). before(잡 ID)를 주면 그 잡 **다음**
        부터 이어 준다. 순서는 list()와 같다(created_at 내림차순, 같은 초는 생성 순서).
        커서 잡이 없으면(그 사이 삭제) KeyError — 처음부터 다시 받으면 된다.
        q를 주면 파일 이름에 그 글자가 든 잡만 돌려주고, 전체 수도 그 잡만 센다. 커서는 검색과
        무관한 목록의 위치다."""
        with self._lock:
            jobs = self._newest_first()
        start = 0
        if before is not None:
            try:
                start = [job.id for job in jobs].index(before) + 1
            except ValueError:
                raise KeyError(before) from None
        if q:
            wanted = _search_key(q)
            matches = [wanted in _search_key(job.filename) for job in jobs]
            total = sum(matches)
            jobs = [job for job, match in zip(jobs[start:], matches[start:], strict=True) if match]
        else:
            total, jobs = len(jobs), jobs[start:]
        return jobs[:limit], len(jobs) > limit, total

    def queue_positions(self) -> dict[str, int]:
        """FIFO 순번은 목록 전체에서 한 번만 계산한다. 같은 키는 삽입 순서다."""
        with self._lock:
            queued = sorted(
                (job for job in self._jobs.values() if not job.hidden and job.status == "queued"),
                key=lambda j: j.submit_seq if j.submit_seq is not None else _UNSUBMITTED_SEQ,
            )
            return {job.id: pos for pos, job in enumerate(queued, 1)}

    def queue_position(self, job: Job) -> int | None:
        return self.queue_positions().get(job.id) if job.status == "queued" else None

    def mark_submitted(self, job: Job) -> None:
        """검증된 PDF와 제출 기록을 함께 공개한다. 실패 시 큐에는 들어가지 않는다."""
        with self._lock:
            staged = job.dir == self.jobs_dir / f".incoming-{job.id}"
            if (job.delete_requested or job.status != "queued" or job.claimed
                    or (not staged and self._jobs.get(job.id) is not job)):
                raise ValueError("더 이상 제출할 수 없는 작업입니다")
            order = self._next_submit_order()
            pending = dataclasses.replace(job, submitted=True, submit_order=order)
            # A crash before registration must never requeue an unacknowledged PDF.
            self.save(job if staged and self.library else pending)
            if staged:
                target = self.jobs_dir / job.id
                job.dir.rename(target)
                job.dir = target
                if self.library:
                    job.registration_pending = True
                    try:
                        storage.sync_directory(self.jobs_dir)
                        if not self.library.register(job):
                            raise OSError("문서 등록 상태를 확인할 수 없습니다")
                        pending.dir = target
                        self.save(pending)
                        job.registration_pending = False
                    except OSError:
                        self._quarantine(target)
                        raise
                else:
                    storage.sync_directory(self.jobs_dir)
            self._count_submission(job, order)
            job.submitted = True
            self._jobs[job.id] = job

    def _next_submit_order(self) -> int:
        return max(time.time_ns(), self._last_submit_order + 1)

    def _count_submission(self, job: Job, order: int) -> None:
        self._submit_seq += 1
        self._last_submit_order = order
        job.submit_seq = self._submit_seq
        job.submit_order = order

    def mark_resubmitted(self, job: Job) -> None:
        """끝난 잡을 대기열 맨 뒤로 되돌린다 — 상태 판정과 기록이 한 락 안이라 한 번만 접수된다.

        삭제된 잡이면 KeyError, 다시 시도할 수 없는 상태면 ValueError, 기록하지 못하면 OSError."""
        with self._lock:
            if job.hidden or job.delete_requested or self._jobs.get(job.id) is not job:
                raise KeyError(job.id)
            if not job.retryable():
                raise ValueError("다시 시도할 수 없는 작업입니다")
            order = self._next_submit_order()
            pending = dataclasses.replace(job, submit_order=order)
            pending.requeue()
            try:
                self.save(pending)
            except OSError:
                # 교체까지 되고 동기화만 실패했을 수 있다 — 접수하지 않은 잡이 다음 기동에 돌지 않게
                with contextlib.suppress(OSError):
                    self.save(job)
                raise
            job.requeue()
            self._count_submission(job, order)

    def claim(self, job: Job) -> bool:
        """워커가 대기 잡의 실행을 맡는다 — 이미 취소됐거나(맡을 것 없음) 맡았으면 False.

        try_cancel_queued와 같은 락에서 판정하므로 '취소'와 '실행 시작'이 동시에
        일어나도 정확히 한쪽만 이긴다."""
        with self._lock:
            if job.hidden or job.status != "queued" or job.claimed or job.delete_requested:
                return False
            job.claimed = True
            return True

    def try_cancel_queued(self, job: Job, message: str) -> bool:
        """아직 워커가 맡지 않은 대기 잡을 지금 바로 취소로 마감한다. 마감했으면 True.

        예전에는 취소 이벤트만 세우고 워커가 그 잡을 꺼낼 때까지(앞 잡이 끝날 때까지,
        200쪽 Metal 잡이면 수십 분) queued·대기열 위치·'취소 중…'이 그대로였고, 그
        사이 재시작되면 canceled가 아니라 '서버 재시작으로 중단' 오류로 남았다.
        False면 워커가 마감한다 — 종료와 겹쳐도 사용자가 취소했다는 사실은 여기서 남긴다."""
        with self._lock:
            if job.status != "queued" or job.claimed or job.delete_requested:
                job.stop_reason = _STOP_USER
                return False
            self.finish(job, "canceled", message)
            return True

    def interrupt(self, job: Job, cancel: threading.Event) -> None:
        """서버 종료로 잡을 멈춘다 — 사용자가 이미 취소한 잡은 사용자 취소로 둔다."""
        with self._lock:
            if job.stop_reason is None and not cancel.is_set():
                job.stop_reason = _STOP_SHUTDOWN
            cancel.set()

    def leave_queued(self, job: Job, cancel: threading.Event) -> bool:
        """종료 때문에 시작하지 못한 잡을 대기열에 되돌린다. 되돌렸으면 True.

        meta.json은 접수 때 그대로라 다음 기동이 원래 순서로 다시 제출한다. 실행을 시작했거나
        사용자가 취소·삭제한 잡은 되돌리지 않는다. 되돌린 뒤의 취소는 try_cancel_queued가
        바로 마감한다."""
        with self._lock:
            # 취소 요청은 사유를 먼저 남기고 이벤트를 나중에 세운다 — 그 사이면 사유만 보인다.
            canceled = job.stop_reason == _STOP_USER or (
                cancel.is_set() and job.stop_reason != _STOP_SHUTDOWN)
            if job.status != "queued" or job.delete_requested or canceled:
                return False
            job.claimed, job.stop_reason = False, None
            return True

    def save(self, job: Job) -> None:
        """접수·실행·마감 기록은 필수다. 실패를 호출자에게 전달한다."""
        with self._lock:
            if not job.delete_requested:
                atomic_json(job.dir / _META_NAME, job.meta())

    def save_progress(self, job: Job) -> None:
        try:
            with self._lock:
                if not job.delete_requested:
                    atomic_json(job.dir / _META_NAME, job.meta(), durable=False)
        except OSError:
            logger.warning("잡 메타 기록 실패: %s", job.id, exc_info=True)

    def start(self, job: Job) -> None:
        with self._lock:
            pending = dataclasses.replace(job)
            pending.mark_running()
            try:
                self.save(pending)
            except OSError as exc:
                raise OSError("작업 실행 상태를 저장하지 못했습니다") from exc
            job.started_at, job.legacy_warnings = pending.started_at, None
            job.retry = pending.retry
            job.status = pending.status

    def finish(self, job: Job, status: str, error: str | None = None) -> tuple[str, str | None]:
        """GET·SSE가 디스크보다 먼저 성공을 관측하지 않도록 한다.

        서버 종료로 멈춘 잡은 재시작 중단으로 기록한다. 종료 중에 난 오류도 같다 — PDF 워커가
        같은 신호로 먼저 죽으면 멀쩡한 문서가 손상된 PDF로 남는다. 이번 실행이 끝난 (상태, 사유)를
        돌려준다 — 실패한 페이지만 다시 읽던 잡은 그것과 무관하게 완료로 돌아가므로 잡의 상태와
        다를 수 있다."""
        with self._lock:
            stopped = job.stop_reason == _STOP_SHUTDOWN
            if status == "error" and job.status == "running" and job.stop_reason is None:
                stopped = self.shutting_down()
            if stopped and status != "done":
                status, error = "error", INTERRUPTED_MESSAGE
            pending = dataclasses.replace(job)
            # 확정한 새 결과를 다 옮기지 못했으면 완료로 돌아갈 수 없다 — 옛 결과와 섞여 있다
            returns = job.rereads and not rerun.unfinished(job.dir)
            if returns:
                pending.return_to_done(status, error)
            else:
                if job.status == "queued" and job.retry:
                    pending.progress = job.retry.get("progress") or job.progress
                if not job.rereads:
                    pending.retry = None
                pending.mark_finished(status, error)
            try:
                self.save(pending)
            except OSError as exc:
                if status != "error":
                    raise OSError("작업 종료 상태를 저장하지 못했습니다") from exc
                logger.exception("오류 상태 저장 실패: %s", job.id)
                if not returns:
                    pending.error = f"작업 상태를 저장하지 못했습니다. {error or ''}"[:2000]
            else:
                if returns:
                    rerun.discard(job.dir)
            job.error, job.progress, job.notices = pending.error, pending.progress, pending.notices
            job.started_at, job.finished_at = pending.started_at, pending.finished_at
            if job.rereads and not returns:
                job.result_whole = False
            # 상태가 먼저다 — 다시 읽기를 마친 잡이 잠깐이라도 결과 없는 잡으로 보이지 않게
            job.status = pending.status
            job.retry = pending.retry
            return status, error if returns else pending.error

    def _save_preserving_mtime(self, job: Job, meta_path: Path) -> None:
        """meta를 다시 쓰되 mtime은 되돌린다 — 터미널 잡의 meta.json mtime은 TTL GC의
        '마지막 활동' 시계라, 이식(migration) 기록이 보존 기한을 늘리면 안 된다."""
        try:
            before = meta_path.stat()
        except OSError:
            return
        try:
            self.save(job)
            os.utime(meta_path, ns=(before.st_atime_ns, before.st_mtime_ns))
        except OSError:
            pass

    def remove(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)

    def _tombstone(self, job_id: str) -> Path:
        # 디렉터리 부분 삭제·지연 쓰기와 독립적으로 남아야 한다.
        return self.jobs_dir / f".deleted-{job_id}"

    def _delete_guard(self, job_id: str) -> Path:
        return self.jobs_dir / f"{_DELETE_PENDING}{job_id}"

    @staticmethod
    def _write_delete_record(path: Path, job_id: str) -> None:
        try:
            atomic_json(path, {"id": job_id})
        except storage.DirectorySyncError:
            logger.warning("삭제 표식 동기화 재시도: %s", job_id)
            storage.sync_directory(path.parent)

    def _commit_delete(self, job: Job) -> None:
        try:
            self._write_delete_markers(job.id)
        except OSError as exc:
            if exc.errno not in _NO_SPACE:
                raise
            logger.warning("빈 공간이 없어 새 파일 없이 삭제를 기록합니다: %s", job.id)
            self._mark_deleted_in_place(job.dir)

    @staticmethod
    def _mark_deleted_in_place(path: Path) -> None:
        """새 데이터 블록이 필요 없는 삭제 기록 — 꽉 찬 디스크에서도 지워서 공간을 되찾게 한다.

        디렉터리 자체는 옮기지 않는다. 늦게 끝나는 워커가 아직 그 경로에 쓴다. 항목이 많은
        jobs/에 새 이름을 넣으면 디렉터리 블록이 더 필요할 수도 있다."""
        meta, marker, guard = (path / name for name in (_META_NAME, _DELETED_IN_PLACE, _UNCERTAIN_DELETE))
        # 확정 전까지 원본을 보호하는 표식 — 하드 링크라 역시 공간이 필요 없다. 하드 링크가 없는
        # 파일시스템에서는 보호 없이 진행한다(아예 지울 수 없는 것보다 낫다).
        with contextlib.suppress(OSError):
            os.link(meta, guard)
            storage.sync_directory(path)
        try:
            meta.rename(marker)
            storage.sync_directory(path)
            guard.unlink(missing_ok=True)
        except OSError:
            try:
                if marker.exists():
                    marker.rename(meta)
                    storage.sync_directory(path)
                guard.unlink(missing_ok=True)
                storage.sync_directory(path)
            except OSError as exc:
                raise DeleteUncertainError(path.name) from exc
            raise
        with contextlib.suppress(OSError):
            storage.sync_directory(path)

    @staticmethod
    def _deleted_in_place(path: Path) -> bool:
        """meta.json이 없는 잡 디렉터리가 지우다 만 것인가 — 내용까지 맞는 표식만 믿는다."""
        try:
            record = json.loads((path / _DELETED_IN_PLACE).read_bytes())
        except (FileNotFoundError, ValueError, RecursionError):
            return False
        return isinstance(record, dict) and record.get("id") == path.name

    def _write_delete_markers(self, job_id: str) -> None:
        """삭제 표식과 별개로, 미확정인 동안 원본을 보호하는 표식을 유지한다."""
        guard = self._delete_guard(job_id)
        marker = self._tombstone(job_id)
        try:
            # replace 직후 읽기 전용이 되면 롤백도 격리 이동도 불가능하다.
            # 두 기록이 모두 남은 경우 재시작 시 guard가 우선한다.
            self._write_delete_record(guard, job_id)
            self._write_delete_record(marker, job_id)
            # 삭제 표식이 영속화됐다 — 이 확인이 있으면 여기서 죽어도 다음 시작이 삭제를 마친다
            with contextlib.suppress(OSError):
                atomic_json(guard, {"id": job_id, "confirmed": True}, durable=False)
            guard.unlink()
        except OSError:
            if self._delete_confirmed(guard, job_id):
                logger.warning("삭제 보호 표식을 다음 시작 때 정리합니다: %s", job_id, exc_info=True)
                return
            if not guard.exists():
                raise  # 첫 교체 전 실패
            try:
                # 삭제 표식 제거가 확정되기 전에는 보호 표식을 없애지 않는다.
                if marker.exists():
                    marker.unlink()
                    storage.sync_directory(self.jobs_dir)
                guard.unlink()
                storage.sync_directory(self.jobs_dir)
            except OSError as exc:
                raise DeleteUncertainError(job_id) from exc
            raise
        # 확정 표식은 이미 영속화됐다. 보호 표식 정리가 전원 장애로 되돌아가도
        # 재기동에서 작업을 다시 공개하지 않고 원본을 격리한다.
        try:
            storage.sync_directory(self.jobs_dir)
        except OSError:
            logger.warning("삭제 보호 표식 정리 동기화 실패: %s", job_id, exc_info=True)

    @staticmethod
    def _delete_confirmed(guard: Path, job_id: str) -> bool:
        """보호 표식에 삭제가 확정됐다는 확인이 있는가 — 읽을 수 없으면 확정되지 않은 것으로 본다."""
        try:
            return json.loads(guard.read_bytes()) == {"id": job_id, "confirmed": True}
        except (OSError, ValueError, RecursionError):
            return False

    def request_delete(self, job: Job) -> None:
        with self._lock:
            if job.delete_requested:
                return
            if self._jobs.get(job.id, job) is not job:
                raise KeyError(job.id)
            try:
                self._commit_delete(job)
            except DeleteUncertainError:
                job.delete_uncertain = job.delete_requested = True
                self._jobs.pop(job.id, None)
                # 격리 이동까지 실패해도 다음 기동에서 삭제 표식보다 우선한다.
                try:
                    atomic_json(job.dir / _UNCERTAIN_DELETE, {"id": job.id})
                except OSError:
                    logger.exception("삭제 불확실 표식 기록 실패: %s", job.id)
                self._quarantine(job.dir)
                raise
            job.delete_requested = True
            self._jobs.pop(job.id, None)

    def _empty_in_place(self, path: Path) -> None:
        """안쪽 표식만 남기고 비운다 — 도중에 멈춰도 다음 시작이 표식을 보고 이어서 지운다."""
        for entry in path.iterdir():
            if entry.name == _DELETED_IN_PLACE:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink(missing_ok=True)
        # 되찾은 공간에 바깥 표식을 남겨, 안쪽 표식이 사라진 뒤의 마지막 단계까지 보호한다.
        with contextlib.suppress(OSError):
            self._write_delete_record(self._tombstone(path.name), path.name)

    def _purge(self, path: Path) -> None:
        try:
            if path.exists():
                if (path / _DELETED_IN_PLACE).exists():
                    self._empty_in_place(path)
                shutil.rmtree(path)
            storage.sync_directory(self.jobs_dir)
            self._delete_guard(path.name).unlink(missing_ok=True)
            self._tombstone(path.name).unlink(missing_ok=True)
        except OSError:
            logger.warning("삭제를 다음 시작 때 재시도합니다: %s", path, exc_info=True)

    def delete_dir(self, job: Job) -> None:
        self.request_delete(job)
        if not job.delete_uncertain:
            self._purge(job.dir)

    def _quarantine(self, path: Path) -> None:
        # 메타가 없거나 잘못돼도 사용자의 원본과 결과를 지우지 않는다.
        recovery = self.jobs_dir / ".recovery"
        try:
            recovery.mkdir(exist_ok=True)
            target = recovery / path.name
            if target.exists():
                target = recovery / f"{path.name}-{uuid.uuid4().hex}"
            path.rename(target)
            self.quarantined_jobs += self._is_lost_job(target)
            logger.warning("복구가 필요한 작업을 격리했습니다: %s", target)
        except OSError:
            logger.exception("작업 격리 실패, 원위치에서 보존합니다: %s", path)

    @staticmethod
    def _is_lost_job(path: Path) -> bool:
        """격리된 것이 목록에서 사라진 작업인가 — 접수를 마치지 못한 업로드는 작업이 된 적이 없다."""
        return path.is_dir() and not path.name.startswith(".incoming-")

    @property
    def skipped_jobs(self) -> int:
        return len(self._skipped)

    def _skip(self, path: Path, exc: OSError) -> None:
        """읽지 못한 작업은 손상됐다고 볼 수 없다 — 옮기지 않고 다음 시작에 다시 읽는다."""
        self._skipped.add(path.name)
        logger.error("작업을 읽지 못해 이번 시작에서 건너뜁니다(파일은 그대로 둡니다): %s — %s", path, exc)

    def _recover_deletions(self) -> None:
        for guard in self.jobs_dir.glob(f"{_DELETE_PENDING}j_*"):
            name = guard.name.removeprefix(_DELETE_PENDING)
            if not _JOB_DIR_NAME.fullmatch(name):
                continue
            path = self.jobs_dir / name
            marker = self._tombstone(name)
            drafts = [] if marker.exists() else list(self.jobs_dir.glob(f".{marker.name}.*.tmp"))
            try:
                if self._delete_confirmed(guard, name) and (marker.exists() or not path.exists()):
                    guard.unlink()  # 확정된 삭제다 — 아래에서 마저 지운다
                    continue
                if drafts and not (path / _UNCERTAIN_DELETE).exists():
                    # 삭제 표식을 쓰다가 죽었다. 지운 것이 없고 삭제됐다고 답하지도 않았으니 그대로 둔다
                    guard.unlink()
                    for draft in drafts:
                        draft.unlink()
                    continue
            except OSError:
                logger.warning("삭제 보호 표식 정리 실패: %s", name, exc_info=True)
            if path.is_dir():
                self._quarantine(path)
            if not path.exists():
                self._quarantine(guard)
        for marker in self.jobs_dir.glob(".deleted-j_*"):
            name = marker.name.removeprefix(".deleted-")
            if not _JOB_DIR_NAME.fullmatch(name):
                continue
            path = self.jobs_dir / name
            try:
                if self._delete_guard(name).exists() or (path / _UNCERTAIN_DELETE).exists():
                    continue  # load_existing에서 격리한다.
                # 이름만 남은 표식으로 원본을 지우지 않는다.
                if json.loads(marker.read_bytes()) != {"id": name}:
                    raise ValueError("미확정 또는 손상된 삭제 기록입니다")
            except FileNotFoundError:
                continue
            except OSError as exc:
                if path.is_dir():
                    self._skip(path, exc)
                continue
            except (ValueError, RecursionError):
                logger.exception("삭제 기록 확인 실패, 원본 보존: %s", name)
                if path.is_dir():
                    self._quarantine(path)
                if not path.exists():
                    self._quarantine(marker)
                continue
            self._purge(path)

    def move_document(self, jid, restore=False, version=None):
        with self._lock:
            job = self._jobs[jid]
            self.library.transition(job, restore, version)
            job.hidden = not restore
            if job.hidden:
                # The DB already owns the transition. Always allow the API to signal cancellation.
                try:
                    self.try_cancel_queued(job, "휴지통으로 이동했습니다")
                except OSError:
                    logger.warning("대기 상태 저장 실패: %s", jid, exc_info=True)
            return job

    def purge_documents(self, protected):
        for jid in self.library.expired():
            if not _JOB_DIR_NAME.fullmatch(jid):
                self.library.finish_purge(jid, uncertain=True)
                continue
            with self._lock:
                job = self._jobs.get(jid)
                if job and (not job.hidden or job.status in ("running", "queued")):
                    continue
            if protected(jid):
                continue
            path = self.jobs_dir / jid
            try:
                if job:
                    self.delete_dir(job)
                elif path.exists() or self._tombstone(jid).exists():
                    # Only _recover_deletions validates orphaned markers on restart.
                    continue
            except DeleteUncertainError:
                self.library.finish_purge(jid, uncertain=True)
                continue
            if self._delete_guard(jid).exists() or any((self.jobs_dir / ".recovery").glob(jid + "*")):
                self.library.finish_purge(jid, uncertain=True)
            elif not path.exists() and not self._tombstone(jid).exists():
                self.library.finish_purge(jid)

    def gc_expired(
        self, ttl_days: int, is_protected: "Callable[[str], bool] | None" = None
    ) -> int:
        """TTL 지난 터미널 잡 자동 정리 (JOB_TTL_DAYS — 0 이하면 무동작).

        마지막 활동 시각은 meta.json mtime(save()가 상태 변화마다 재기록)과
        translations/*/state.json mtime의 최댓값 — OCR이 오래전에 끝났어도 최근
        번역된 잡은 보존한다. queued/running 잡은 절대 삭제하지 않고, is_protected
        (번역 스레드 활성 등)는 삭제 직전에 잡별로 호출한다 — 스냅샷 방식이면 GC
        패스 도중 시작된 번역이 보호되지 않는다. 삭제는 DELETE 엔드포인트와 같은
        delete_dir 경로. 삭제 수 반환."""
        if self.library is not None or ttl_days <= 0:
            return 0
        now = time.time()
        cutoff = now - ttl_days * 86400
        with self._lock:
            jobs = list(self._jobs.values())
        removed = 0
        for job in jobs:
            if job.status in ("queued", "running"):
                continue
            try:
                mtime = (job.dir / _META_NAME).stat().st_mtime
            except OSError:  # meta 유실 — 나이를 알 수 없으니 보수적으로 보존
                continue
            tdir = job.dir / "translations"
            if tdir.is_dir():
                for st in tdir.glob("*/state.json"):
                    try:
                        mtime = max(mtime, st.stat().st_mtime)
                    except OSError:
                        pass
            if mtime >= cutoff:
                continue
            if is_protected is not None and is_protected(job.id):
                continue
            logger.info("잡 GC: %s 삭제 (status=%s, %.1f일 경과 > TTL %d일)",
                        job.id, job.status, (now - mtime) / 86400, ttl_days)
            try:
                with self._lock:
                    if job.status in ("queued", "running"):
                        continue  # 그 사이 다시 시도했다
                    self.request_delete(job)
                self.delete_dir(job)
            except OSError:
                logger.exception("만료 작업 삭제 실패: %s", job.id)
                continue
            removed += 1
        return removed

    @staticmethod
    def _clean_leftovers(job: Job) -> None:
        """죽은 프로세스가 남겨 아무도 이어 쓰지 않는 파일을 지운다. 이름이 정확히 맞는 것만 건드린다."""
        for folder, names, files in os.walk(job.dir):
            for name in filter(_INTERRUPTED_WRITE.fullmatch, [*names, *files]):
                path = Path(folder, name)
                try:
                    if name in names and not path.is_symlink():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
                except OSError:
                    logger.warning("쓰다 만 파일을 지우지 못했습니다: %s", path, exc_info=True)
            names[:] = [name for name in names if not _INTERRUPTED_WRITE.fullmatch(name)]
        if job.status == "queued":
            return  # 곧 실행된다 — 작업 파일은 러너가 정리한다
        shutil.rmtree(job.dir / "work", ignore_errors=True)
        if not job.rereads:  # 새 결과를 옮기다 멈춘 잡은 .retry를 마저 옮겨야 한다
            rerun.discard(job.dir)
        if job.status == "done":
            with contextlib.suppress(OSError):
                rerun.forget_checkpoint(job.dir)

    def load_existing(self, default_page_separator: str | None = None) -> list[Job]:
        """서버 재시작 시 디스크의 잡 복원. 실행 중이던 잡은 오류로 마킹한다.

        업로드·검증을 마치고 대기열에 들어갔지만(submitted) 시작하지 못한 queued 잡은
        대기 상태 그대로 두고 원래 큐 순서(submit_order, 구버전 meta는 created_at)로
        돌려준다 — 호출자(앱 조립)가 워커에 다시 제출한다. 예전에는 이런 잡까지 '서버 재시작으로 중단' 오류로 확정해, 긴 잡 뒤에
        줄 세워 둔 PDF를 재시작(이미지 갱신·make dev 리로드)마다 다시 올려야 했다.
        제출 표식이 없는(업로드 도중 죽은) 잡은 원본이 부분일 수 있어 예전처럼 오류다.
        완료된 결과의 실패한 페이지만 다시 읽던 잡은 완료로 돌려놓는다 — 새 결과를 옮기다 죽었으면
        마저 옮긴다.

        default_page_separator: 페이지 구분자를 기록하기 전에 만든 잡에 고정할 값(보통
        현재 설정 — 그 잡이 만들어진 값의 가장 그럴듯한 추정). 한 번 meta에 남겨, 이후
        설정이 바뀌어도 그 잡의 페이지 분할이 따라 바뀌지 않게 한다."""
        restored: list[Job] = []
        if not self.jobs_dir.is_dir():
            return restored
        self._skipped.clear()
        with contextlib.suppress(OSError):
            self.quarantined_jobs = sum(
                self._is_lost_job(p) for p in (self.jobs_dir / ".recovery").iterdir())
        self._recover_deletions()
        for d in sorted(self.jobs_dir.iterdir()):
            meta_path = d / _META_NAME
            try:
                if not d.is_dir() or d.is_symlink():
                    continue
                if d.name.startswith(".incoming-") and _JOB_DIR_NAME.fullmatch(d.name[10:]):
                    self._quarantine(d)
                    continue
                if not _JOB_DIR_NAME.fullmatch(d.name):
                    continue
                if self._delete_guard(d.name).exists() or (d / _UNCERTAIN_DELETE).exists():
                    self._quarantine(d)
                    continue
                if self._tombstone(d.name).exists():
                    continue
                try:
                    raw = meta_path.read_text(encoding="utf-8")
                except FileNotFoundError:
                    if self._deleted_in_place(d):
                        self._purge(d)
                    else:
                        self._quarantine(d)
                    continue
                m = json.loads(raw)
                if (not isinstance(m, dict) or m.get("id") != d.name
                        or not isinstance(m.get("filename"), str)
                        or not isinstance(m.get("created_at", ""), str)
                        or not isinstance(m.get("progress", {}), dict)
                        or not isinstance(m.get("submitted", False), bool)
                        or not isinstance(m.get("initial_external_allowed", True), bool)
                        or m.get("status", "error") not in ("queued", "running", "done", "error", "canceled")):
                    raise ValueError("올바르지 않은 작업 메타데이터")
                warnings = [str(w) for w in m.get("warnings") or []]
                notices = m.get("notices")
                legacy_warnings = None
                if isinstance(notices, list):
                    notices = [str(n) for n in notices]
                else:
                    # notices 이전 meta — 한 목록에 섞여 있던 정보성 메모를 가려낸다(메모리만;
                    # 터미널 잡의 meta.json mtime은 TTL GC 시계라 이 일로 다시 쓰지 않는다).
                    # 다른 이식으로 meta를 다시 써도 분리 결과는 남기지 않는다(Job.legacy_warnings)
                    legacy_warnings = warnings
                    warnings, notices = split_legacy_warnings(warnings)
                job = Job(
                    id=m["id"], filename=m["filename"], mode=m.get("mode", "multi"),
                    dpi=int(m.get("dpi", 200)), dir=d, status=m.get("status", "error"),
                    workflow=m.get("workflow", "reader"),
                    created_at=m.get("created_at", _now_iso()),
                    progress=m.get("progress") or _default_progress(),
                    error=m.get("error"), warnings=warnings, notices=notices,
                    # 구버전 meta.json에는 없는 필드 — 없으면 None으로 안전 복원
                    engine=m.get("engine"), model_id=m.get("model_id"),
                    model_revision=m.get("model_revision"), provider=m.get("provider"), runtime=m.get("runtime"),
                    submitted=bool(m.get("submitted")),
                    initial_external_allowed=m.get("initial_external_allowed", True),
                    submit_order=_int_or_none(m.get("submit_order")),
                    page_separator=m.get("page_separator"),
                    started_at=m.get("started_at"), finished_at=m.get("finished_at"),
                    legacy_warnings=legacy_warnings,
                    failed_pages=_page_list(m.get("failed_pages")),
                    resubmitted_at=(
                        m["resubmitted_at"] if isinstance(m.get("resubmitted_at"), str) else None
                    ),
                    retry=m["retry"] if isinstance(m.get("retry"), dict) else None,
                )
                if self.library:
                    job.hidden = not self.library.register(job)
                    if job.hidden and job.document_id is None:
                        self._quarantine(d)
                        continue
                resumable = not job.hidden and job.status == "queued" and job.submitted and _source_intact(d)
            except (IsADirectoryError, ValueError, KeyError, TypeError, OverflowError, RecursionError):
                self._quarantine(d)
                continue
            except OSError as exc:
                self._skip(d, exc)
                continue
            try:
                if job.page_separator is None and default_page_separator is not None:
                    job.page_separator = default_page_separator
                    self._save_preserving_mtime(job, meta_path)
                if job.rereads:
                    try:
                        job.result_whole = not rerun.unfinished(d)
                    except OSError as exc:
                        self._skip(d, exc)
                        continue
                if resumable:
                    self._clean_leftovers(job)
                    with self._lock:
                        self._jobs[job.id] = job
                    restored.append(job)
                    continue
                changed = job.status in ("queued", "running")
                rereads = job.rereads
                if rereads:
                    try:
                        moved = rerun.roll_forward(d)
                    except OSError as exc:
                        self._skip(d, exc)
                        continue
                    if moved:
                        job.apply_reread(moved)
                    job.result_whole = True
                    # 멈춘 시각을 모르니 시작·종료 시각은 접수 전의 것으로 되돌린다
                    job.status = "queued"
                    job.return_to_done("done" if moved else "error", INTERRUPTED_MESSAGE)
                    changed = True
                elif changed:
                    # mark_finished를 쓰지 않는다 — 실제로 멈춘 시각(프로세스가 죽은 때)을
                    # 모르니 finished_at은 비워 둔다(재시작 시각을 적으면 처리 시간이 서버가
                    # 내려가 있던 시간만큼 부풀려 보인다).
                    job.status = "error"
                    job.error = INTERRUPTED_MESSAGE
                    job.retry = None
                with self._lock:
                    self._jobs[job.id] = job
                # 상태가 바뀐 잡만 재기록 — 터미널 잡의 meta.json mtime은 TTL GC의
                # "마지막 갱신" 시계라, 무조건 재저장하면 재시작마다 TTL이 리셋된다.
                if changed:
                    self.save(job)
                # 기록한 뒤에 치운다 — 먼저 치우고 죽으면 옮기던 결과의 기록을 잃는다
                self._clean_leftovers(job)
            except Exception:
                logger.exception("잡 메타 복원 실패: %s", d)
        def order(job: Job) -> int:
            return job.submit_order if job.submit_order is not None else _created_order(job.created_at)

        restored.sort(key=lambda job: (order(job), job.id))
        with self._lock:
            for job in restored:
                # 접수 기록은 이미 디스크에 있다. 런타임 순번만 복원한다.
                self._submit_seq += 1
                job.submit_seq = self._submit_seq
                self._last_submit_order = max(self._last_submit_order, order(job))
        if self.library:
            self.library.reconcile(set(self._jobs))
        return restored


def _int_or_none(value) -> int | None:
    """meta의 정수 필드 — bool·숫자 아닌 값·손상 값은 None(없는 것과 같다)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _page_list(value) -> list[int]:
    """meta의 페이지 번호 목록 — 없거나 손상됐으면 빈 목록."""
    if not isinstance(value, list) or any(type(n) is not int or n < 1 for n in value):
        return []
    return sorted(set(value))


def _source_intact(job_dir: Path) -> bool:
    """제출된 잡의 원본이 아직 PDF로 보이는가 — 다시 제출해도 될 최소 확인.

    원본은 업로드 때 probe를 통과한 뒤로 바뀌지 않는다. 그 사이 사라졌거나(외부 정리)
    잘렸다면(디스크 장애) 재실행하지 않고 예전처럼 오류로 마감한다. 읽기 오류는 판단하지
    않고 그대로 올린다."""
    try:
        with (job_dir / "source.pdf").open("rb") as f:
            return f.read(5) == b"%PDF-"
    except (FileNotFoundError, IsADirectoryError):
        return False


class EventBroker:
    """잡별 SSE 구독 큐 + 실행 중 OCR token 재연결 히스토리.

    느린 구독자의 큐가 가득 차면 token 이벤트를 버리되 그 구독자에 표식을 남긴다 —
    SSE 루프가 표식을 보고 누적 원문 replay로 재동기화한다(조용한 유실 금지:
    토큰 하나가 빠지면 <PAGE> 마커나 <|det|> 절반이 사라져 이후 페이지 귀속이
    영구히 어긋난다). 새 구독은 subscribe_with_replay()로 누적 원문을 한 번 받아
    중간 접속·재연결 갭을 복구한다.

    재처리(rewind)로 서버가 이미 보낸 출력을 폐기할 때는 truncate_token_history()로
    히스토리도 같은 지점까지 되돌린다 — 그러지 않으면 재연결 replay가 폐기된
    출력을 다시 실어 나른다.
    """

    def __init__(
        self,
        *,
        max_per_channel: int = _SUBSCRIBERS_PER_CHANNEL,
        max_total: int = _SUBSCRIBERS_TOTAL,
    ) -> None:
        self.max_per_channel = max_per_channel
        self.max_total = max_total
        self._subs: dict[str, list[queue.Queue]] = {}
        self._token_history: dict[str, deque[str]] = {}
        self._token_history_chars: dict[str, int] = {}
        self._token_history_truncated: set[str] = set()
        # 잡 시작부터 지금까지 발행한 token 문자 수(절대 오프셋). 앞쪽 절단과
        # 무관하게 단조 증가하므로 rewind 지점을 절대 좌표로 지정할 수 있다.
        self._token_emitted: dict[str, int] = {}
        # 채널별 마지막 발행 시각(time.time) — 실행 중 잡이 진행하고 있는지(웨지 관측)를
        # health가 읽는다(Worker.progress_snapshot).
        self._activity: dict[str, float] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _new_queue() -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=_EVENT_QUEUE_MAX)
        # 느린 구독자에게서 token을 버렸다는 표식 — SSE 루프가 이 플래그를 보고
        # 누적 원문 replay로 재동기화한다. 버린 채 조용히 넘어가면 <PAGE> 마커나
        # <|det|> 절반이 사라져 이후 페이지 귀속이 영구히 어긋난다.
        q.token_dropped = False
        return q

    def _over_limit_locked(self, job_id: str) -> bool:
        """_lock을 쥔 채로만 부른다 — 이 채널 또는 전체 구독자가 상한에 닿았는가."""
        if len(self._subs.get(job_id, ())) >= self.max_per_channel:
            return True
        return sum(len(subs) for subs in self._subs.values()) >= self.max_total

    def has_room(self, job_id: str) -> bool:
        """구독을 하나 더 받을 수 있는가 — 라우트가 스트림을 열기 전에 503을 고른다.
        (판정과 실제 구독 사이의 경합은 subscribe*가 다시 막는다.)"""
        with self._lock:
            return not self._over_limit_locked(job_id)

    def subscribe(self, job_id: str) -> queue.Queue:
        q = self._new_queue()
        with self._lock:
            if self._over_limit_locked(job_id):
                raise SubscriberLimitError(job_id)
            self._subs.setdefault(job_id, []).append(q)
        return q

    def subscribe_with_replay(self, job_id: str) -> tuple[queue.Queue, str, bool]:
        """구독 등록과 이전 token 스냅샷을 원자적으로 수행한다.

        락 안에서 먼저 히스토리를 복사하고 구독자를 등록한다. publish()도 같은
        락에서 히스토리 갱신과 구독자 스냅샷을 함께 하므로, 경계의 token은
        replay 또는 새 큐 중 정확히 한 곳에 들어간다(중복·유실 없음).
        """
        q = self._new_queue()
        with self._lock:
            if self._over_limit_locked(job_id):
                raise SubscriberLimitError(job_id)
            replay = "".join(self._token_history.get(job_id, ()))
            truncated = job_id in self._token_history_truncated
            self._subs.setdefault(job_id, []).append(q)
        return q, replay, truncated

    def unsubscribe(self, job_id: str, q: queue.Queue) -> None:
        with self._lock:
            subs = self._subs.get(job_id)
            if subs and q in subs:
                subs.remove(q)
            if subs is not None and not subs:
                del self._subs[job_id]

    def publish(self, job_id: str, event: str, data: dict) -> None:
        # 히스토리 갱신과 구독자 배달을 같은 락 안에서 수행한다 — resync()가
        # "대기 중 token을 비우고 히스토리를 스냅샷"하는 사이에 새 token이 큐로
        # 들어가면 replay와 중복된다. put_nowait는 블로킹하지 않아 안전하다.
        with self._lock:
            if event in ("done", "error"):
                self._activity.pop(job_id, None)
            else:
                if len(self._activity) >= _ACTIVITY_MAX_CHANNELS and job_id not in self._activity:
                    self._activity.clear()
                self._activity[job_id] = time.time()
            if event == "token":
                text = data.get("text")
                if isinstance(text, str) and text:
                    history = self._token_history.setdefault(job_id, deque())
                    history.append(text)
                    self._token_emitted[job_id] = self._token_emitted.get(job_id, 0) + len(text)
                    total = self._token_history_chars.get(job_id, 0) + len(text)
                    while history and total > _TOKEN_HISTORY_MAX_CHARS:
                        total -= len(history.popleft())
                        self._token_history_truncated.add(job_id)
                    self._token_history_chars[job_id] = total
            subs = list(self._subs.get(job_id, ()))
            if event in ("done", "error"):
                self._token_history.pop(job_id, None)
                self._token_history_chars.pop(job_id, None)
                self._token_history_truncated.discard(job_id)
                self._token_emitted.pop(job_id, None)
            for q in subs:
                try:
                    q.put_nowait((event, data))
                except queue.Full:
                    if event == "token":
                        # 유실을 표식으로 남긴다 — SSE 루프가 replay로 되살린다
                        q.token_dropped = True
                        continue
                    try:  # 오래된 것 하나 버리고 재시도
                        evicted = q.get_nowait()
                        if evicted[0] == "token":
                            # 제어 이벤트 자리를 만드느라 밀어낸 token도 유실이다
                            q.token_dropped = True
                        q.put_nowait((event, data))
                    except (queue.Empty, queue.Full):  # pragma: no cover
                        pass

    def truncate_token_history(self, job_id: str, keep_chars: int) -> None:
        """재처리로 폐기한 출력을 재연결 히스토리에서도 되돌린다.

        keep_chars는 잡 시작부터의 **절대** 문자 오프셋이다(BrokerSink가 발행한
        누계와 같은 좌표계). 앞쪽이 상한으로 잘린 잡은 절대 좌표를 복원할 수
        없으므로 건드리지 않는다 — 그런 잡의 replay는 클라이언트가 이미 거부한다.
        """
        with self._lock:
            history = self._token_history.get(job_id)
            emitted = self._token_emitted.get(job_id, 0)
            if history is None or keep_chars >= emitted:
                return
            if job_id in self._token_history_truncated:
                return
            drop = emitted - keep_chars
            while drop > 0 and history:
                last = history[-1]
                if len(last) <= drop:
                    history.pop()
                    drop -= len(last)
                else:
                    history[-1] = last[: len(last) - drop]
                    drop = 0
            self._token_emitted[job_id] = keep_chars
            self._token_history_chars[job_id] = sum(len(x) for x in history)

    def resync(self, job_id: str, q: queue.Queue) -> tuple[str, bool]:
        """유실 표식이 붙은 구독자를 누적 원문으로 되살린다.

        큐에 남은 token 이벤트를 버리고(그 내용은 히스토리에 이미 있다) 히스토리
        스냅샷을 돌려준다. publish()가 같은 락에서 배달하므로 스냅샷과 배달 사이에
        새 token이 끼어들지 않는다 — 중복·유실 없이 정확히 한 번씩만 전달된다.
        """
        with self._lock:
            q.token_dropped = False
            keep: list[tuple[str, dict]] = []
            while True:
                try:
                    item = q.get_nowait()
                except queue.Empty:
                    break
                # token은 히스토리에 이미 있다. reset도 마찬가지 — truncate가 publish
                # 보다 먼저 같은 락에서 일어나므로 스냅샷이 이미 절단된 상태다. 늦게
                # 배달하면 이미 되돌린 원문을 한 번 더 잘라 멀쩡한 페이지가 사라진다.
                if item[0] not in ("token", "reset"):
                    keep.append(item)
            for item in keep:
                try:
                    q.put_nowait(item)
                except queue.Full:  # pragma: no cover — 방금 비운 큐
                    break
            return (
                "".join(self._token_history.get(job_id, ())),
                job_id in self._token_history_truncated,
            )

    def publish_progress(self, job: Job) -> None:
        self.publish(job.id, "progress", {**job.progress, "status": job.status})

    def last_activity(self, job_id: str) -> float | None:
        """채널에 마지막으로 이벤트(token·progress·reset 등)를 발행한 시각(time.time)."""
        with self._lock:
            return self._activity.get(job_id)


class Worker(threading.Thread):
    """단일 워커: 모델이 프로세스당 1개이므로 잡을 직렬 처리한다."""

    def __init__(
        self,
        store: JobStore,
        broker: EventBroker,
        engine: "OCREngine",
        settings: "Settings",
        cancel_events: dict[str, threading.Event],
        load_state: dict | None = None,
        stop_requested: "Callable[[], bool] | None" = None,
    ) -> None:
        super().__init__(name="ocr-worker", daemon=True)
        self.store = store
        self.broker = broker
        self.engine = engine
        self.settings = settings
        self.cancel_events = cancel_events
        # /api/health의 model_load_error 출처(앱과 공유하는 dict). 예전에는 프리로드
        # 스레드만 기록해, PRELOAD_MODEL=0이거나 워커의 재시도 로드가 실패해도 health는
        # 'model_loaded:false, error:null'(아직 로딩 전)로 보였다 — 워커도 기록한다.
        self.load_state = load_state
        # (잡 ID, 제출 순번) — 대기 중 취소한 잡을 다시 시도하면 앞선 항목이 큐에 남아 있다
        self._queue: queue.Queue = queue.Queue()
        # 지금 실행 중인 잡과 워커의 마지막 진행 시각 — /api/health가 워커 웨지(살아 있지만
        # 진행하지 않는 상태)를 관측할 수 있게 한다. worker_alive는 스레드 생존만 본다.
        self.current_job_id: str | None = None
        self._last_beat: float | None = None
        # 종료 요청(stop) 표식과, 그것과 '잡 맡기'를 한 번에 판정하는 락 — stop() 뒤에는
        # current_job_id가 None에서 잡으로 바뀌지 않는다(앱 종료가 이 값을 믿고 판단한다).
        self._stopping = False
        self._state_lock = threading.Lock()
        # 서버의 종료 신호(main.ShutdownSignal — 신호 처리기가 락 없이 세운다)를 읽는 함수.
        # uvicorn은 신호 뒤 연결 정리(drain)를 마친 다음에야 lifespan 종료(stop())를 부른다 —
        # 그 사이 실행 중 잡이 끝나면 다음 대기 잡을 맡아, 프로세스와 함께 죽은 그 잡이 다음
        # 기동에 '서버 재시작으로 중단' 오류가 됐다(감사 delta-api-frontend-infra-3).
        self._stop_requested = stop_requested
        store.shutting_down = self.shutting_down

    def _settings_for(self, job: Job) -> "Settings":
        """이 잡을 실행할 설정 — 페이지 구분자는 잡에 고정된 값을 쓴다(재시작으로 다시
        제출된 대기 잡이 바뀐 PAGE_SEPARATOR로 조립되면 meta와 result.md가 어긋난다)."""
        separator = job.page_separator
        if not separator or separator == self.settings.page_separator:
            return self.settings
        return dataclasses.replace(self.settings, page_separator=separator)

    def submit(self, job: Job) -> None:
        with self._state_lock:
            if self.shutting_down():
                raise RuntimeError("서버가 종료 중입니다")
            self.store.mark_submitted(job)
            self._enqueue(job)

    def resubmit(self, job: Job) -> dict:
        """끝난 잡을 다시 대기열에 넣고, 워커가 맡기 전의 모습(API JSON)을 돌려준다."""
        with self._state_lock:
            if self.shutting_down():
                raise RuntimeError("서버가 종료 중입니다")
            if self.current_job_id == job.id:
                raise RuntimeError("앞선 실행을 정리하는 중입니다")
            self.store.mark_resubmitted(job)
            accepted = job.to_dict(queue_position=self.store.queue_position(job))
            # 앞선 실행의 취소 이벤트는 이미 서 있을 수 있다
            self.cancel_events[job.id] = threading.Event()
            self._enqueue(job)
            return accepted

    def wait_released(self, job_id: str, timeout: float) -> bool:
        """워커가 이 잡의 뒷정리(종료 이벤트·작업 파일)를 마칠 때까지 기다린다.

        상태는 뒷정리보다 먼저 끝난 것으로 보인다 — 그 사이 다시 접수하면 새 실행의 구독자가
        앞선 실행의 종료 이벤트를 받는다."""
        deadline = time.monotonic() + timeout
        while self.current_job_id == job_id:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return True

    def restore(self, jobs: list[Job]) -> None:
        """워커 시작 전, load_existing이 검증한 대기열을 디스크 쓰기 없이 복구한다."""
        for job in jobs:
            self._enqueue(job)

    def _enqueue(self, job: Job) -> None:
        self.cancel_events.setdefault(job.id, threading.Event())
        self._queue.put((job.id, job.submit_seq))

    def stop(self) -> None:
        """새 잡을 더 맡지 않게 하고 스레드를 끝낸다 — 진행 중인 잡은 끝까지 둔다.

        큐에 남은 대기 잡은 꺼내지 않는다(제출 표식이 meta에 남아 다음 기동이 다시 제출한다).
        예전에는 sentinel 앞의 대기 잡을 이어서 맡아, 종료 직후 프로세스가 끝나면 그 잡까지
        running으로 남아 '서버 재시작으로 중단' 오류가 됐다. 이 호출 뒤 current_job_id는
        진행 중이던 잡 → None으로만 바뀐다."""
        with self._state_lock:
            self._stopping = True
        self._queue.put(None)

    def shutting_down(self) -> bool:
        """서버가 종료 중인가 — 종료 신호를 받은 때부터 참이다."""
        return self._stopping or bool(self._stop_requested and self._stop_requested())

    def interrupt(self) -> None:
        """종료 때 진행 중인 잡(모델 대기 포함)을 멈춘다. stop() 뒤에 부른다."""
        job_id = self.current_job_id
        cancel = self.cancel_events.get(job_id)
        if cancel is None:
            return
        job = self.store.get(job_id)
        if job is None:  # 삭제된 잡 — 남길 기록이 없다
            cancel.set()
        else:
            self.store.interrupt(job, cancel)

    def _leave_for_next_start(self, job: Job, cancel: threading.Event) -> bool:
        """종료 중이고 아직 시작하지 않은 잡이면 대기열에 남긴다 — 참이면 마감하지 않는다."""
        return self.shutting_down() and self.store.leave_queued(job, cancel)

    def _finish_canceled(self, job: Job) -> None:
        """시작하지 못한 잡을 취소로 마감하고 알린다."""
        _, reason = self.store.finish(job, "canceled", "사용자에 의해 취소되었습니다")
        if not job.delete_requested:
            self.broker.publish(job.id, "error", {"message": reason, "canceled": True})

    def _beat(self) -> None:
        self._last_beat = time.time()

    def progress_snapshot(self) -> tuple[str | None, float | None]:
        """(실행 중 잡 ID 또는 None, 마지막 진행 시각 time.time 또는 None).

        진행 = 잡 시작·종료, 그 잡 채널의 모든 이벤트(페이지 진행·토큰 스트림·모델 로딩 대기
        알림). 잡이 있는데 이 시각이 오래됐으면 워커가 멈춘 것이다(예전에는 적대적 PDF 하나가
        렌더를 영원히 붙잡아도 health가 worker_alive=true만 보였다 — 감사 security-2)."""
        job_id = self.current_job_id
        last = self._last_beat
        if job_id is not None:
            activity = self.broker.last_activity(job_id)
            if activity is not None and (last is None or activity > last):
                last = activity
        return job_id, last

    def _drains_objc_pool_per_job(self) -> bool:
        """잡마다 ObjC 오토릴리스 풀로 감쌀지 — 실제 디바이스가 Metal(torch MPS)일 때만.

        이 워커는 끝나지 않는 스레드라 런루프의 풀이 없다. 엔진은 로드와 생성 구간을 감싸지만(v2
        디코드 루프에는 스텝별 풀이 없다) 그 바깥(재시도 전 캐시 반환·충실도 재처리 사이 등)에서
        autorelease된 MPS 임시 객체는 회수 지점이 없어 프로세스 수명 내내 쌓인다
        (objc_pool 참조). 잡 단위 풀이 마지막 회수 지점이다. engine.device는 registry가
        auto를 풀어 둔 실제 디바이스다(settings.device는 'auto'일 수 있다).
        MLX는 켜지 않는다 — v1 모델 실측(M4 Max, 8쪽 잡 5회 연속, 한 프로세스): RSS
        2627→2629→2645→2645→2647MB, MLX 활성 메모리 6363MB 고정으로 잡별 누적이 없다."""
        return getattr(self.engine, "device", "") == "metal"

    def _wait_for_engine(
        self, cancel: threading.Event, on_wait: "Callable[[str], None]"
    ) -> None:
        """엔진이 준비될 때까지 기다린다. 못 기다리면 예외, 취소되면 JobCanceled.

        한 번도 준비된 적 없는 모델 서비스는 첫 모델 다운로드 중일 수 있다 — 대기 상한을 넘기면
        /api/health에 오류를 올리되 잡은 실패시키지 않고 준비되거나 취소될 때까지 기다린다."""
        from .engine.base import EngineUnavailable

        while True:
            first_start = not self.engine.ever_ready
            try:
                return self.engine.wait_until_ready(cancel, on_wait=on_wait)
            except EngineUnavailable as e:
                if not first_start:
                    raise
                if self.load_state is not None:
                    self.load_state["error"] = str(e)[:500]
                on_wait("모델이 아직 준비되지 않아 계속 기다리는 중… (모델 서비스 상태를 확인하세요)")
                cancel.wait(_FIRST_START_POLL_S)

    def run(self) -> None:
        from .engine.base import EngineUnavailable, JobCanceled
        from .engine.objc_pool import autorelease_pool
        from .pipeline.runner import execute_job

        while True:
            if self._queue.empty():
                # 밀린 잡이 없으면 다음에 올라오는 잡은 모델 대기 상한을 처음부터 쓴다. 밀려
                # 있던 잡끼리는 상한 하나를 나눠 쓴다 — 잡마다 상한만큼 기다렸다 실패하지 않게.
                self.engine.renew_wait_budget()
            entry = self._queue.get()
            with self._state_lock:
                # 종료 신호를 받았으면 대기 잡을 맡지 않는다 — 제출 표식이 meta에 남아 다음
                # 기동이 다시 제출한다(stop()과 같은 규칙, 신호 시점부터 적용)
                if entry is None or self.shutting_down():
                    return
                job_id, submit_seq = entry
                job = self.store.get(job_id)
                if job is not None and job.submit_seq != submit_seq:
                    continue  # 취소한 뒤 다시 접수한 잡이다 — 뒤에 있는 새 항목의 차례에 맡는다
                self.current_job_id = job_id
            # 잡 단위 예외 방벽 — execute_job이나 마감 경로(store.save의 OSError 등)에서
            # 예외가 새어 나와도 워커 스레드가 죽으면 안 된다. 죽으면 이후 제출되는
            # 모든 잡이 영구 queued로 남고 프로세스 재시작 외에 복구 수단이 없다.
            # cancel_events 정리는 finally로 일원화한다(모든 종료 경로 공통).
            job = None
            try:
                job = self.store.get(job_id)
                if job is None:
                    # queued 상태에서 삭제돼 dequeue 시 이미 사라진 잡
                    continue
                if not self.store.claim(job):
                    # 대기 중에 API가 이미 취소로 마감했다(종료 이벤트도 그쪽이 발행)
                    continue
                cancel = self.cancel_events.setdefault(job_id, threading.Event())
                self._beat()
                if self._leave_for_next_start(job, cancel):
                    continue
                if job.delete_requested or cancel.is_set():
                    self._finish_canceled(job)
                    continue
                try:
                    if not self.engine.loaded:
                        def _on_wait(note: str) -> None:
                            # 모델 로딩 대기를 진행 상태로 알린다 — 프론트가 "모델 로딩
                            # 대기 중…"을 표시하고, 잡이 조용히 멈춘 것처럼 보이지 않게 한다.
                            job.progress = {**_default_progress(), "phase": "loading", "note": note}
                            self.broker.publish_progress(job)

                        _on_wait("모델 로딩 대기 중…")
                        self._wait_for_engine(cancel, _on_wait)
                        if self.load_state is not None:
                            self.load_state["error"] = None  # 재시도 성공 — 옛 오류는 무효
                except JobCanceled:
                    if self._leave_for_next_start(job, cancel):
                        continue
                    # 대기 중 사용자가 취소 — 오류가 아니라 취소로 마감
                    self._finish_canceled(job)
                    continue
                except Exception as e:  # noqa: BLE001 — 로드 실패를 잡 오류로 변환
                    if self._leave_for_next_start(job, cancel):
                        continue
                    if self.load_state is not None:
                        self.load_state["error"] = str(e)[:500]
                    message = f"모델 로드 실패: {e}"
                    if isinstance(e, EngineUnavailable):
                        logger.warning("모델 서비스가 돌아오지 않아 잡을 끝냅니다: %s (%s)", job_id, e)
                        message = (
                            "모델 서비스가 돌아오지 않아 변환을 시작하지 못했습니다. 모델 서비스 "
                            f"상태를 확인한 뒤 다시 변환하세요 ({e})"
                        )
                    else:
                        logger.exception("엔진 로드 실패")
                    _, reason = self.store.finish(job, "error", message[:2000])
                    self.broker.publish(job_id, "error", {"message": reason})
                    continue
                # 기다리는 사이 종료가 시작됐으면 준비됐어도 시작하지 않는다
                if self._leave_for_next_start(job, cancel):
                    continue
                with autorelease_pool(self._drains_objc_pool_per_job()):
                    execute_job(
                        job, self.store, self.broker, self.engine, self._settings_for(job), cancel,
                    )
            except Exception:  # noqa: BLE001 — 워커 스레드 영구 정지 방지
                logger.exception("잡 처리 중 예기치 못한 오류: %s", job_id)
                # 메모리 상 running으로 남으면 DELETE도 거부돼(api의 running 가드)
                # 사용자가 치울 수 없다 — 터미널(error)로 마감한다.
                stuck = self.store.get(job_id)
                if stuck is not None and stuck.status in ("queued", "running"):
                    _, reason = self.store.finish(stuck, "error", "잡 처리 중 내부 오류가 발생했습니다")
                    self.broker.publish(job_id, "error", {"message": reason})
            finally:
                if job is not None and job.delete_requested:
                    self.store.delete_dir(job)
                self.cancel_events.pop(job_id, None)
                if self.current_job_id is not None:
                    self.current_job_id = None
                    self._beat()
