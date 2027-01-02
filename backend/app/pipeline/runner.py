"""잡 실행 오케스트레이션: 렌더 → 청크 OCR → 병합. 워커 스레드에서 호출된다."""

from __future__ import annotations

import contextlib
import errno
import gc
import logging
import os
import re
import shutil
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from ..engine.base import (
    EngineError,
    EngineUnavailable,
    JobCanceled,
    OCREngine,
    OutputLimitError,
    RepetitiveOutputError,
)
from ..engine.objc_pool import autorelease_pool
from ..engine.region_rescue import RescueFailed
from ..storage import atomic_json
from .fidelity import (
    _INFLATION_SLACK,
    InkCoverage,
    PageFidelity,
    evaluate_layout_pages,
    evaluate_raw_page,
    ink_coverage,
)
from .layout import blocks_to_raw, figure_slots, parse_page_blocks
from .merge import (
    ChunkResult,
    CompletedPrefix,
    IncrementalMerger,
    is_misplaced,
    keep_leading_pages,
    load_title_levels,
    overlapping_blocks,
    owns_any,
    seems_overlapping,
    split_pages,
)
from . import artifacts, pdf_worker, rerun
from .page_index import read_markdown_text, read_pages
from .pdf import render_pdf_pages, storage_error

if TYPE_CHECKING:  # pragma: no cover
    from ..config import Settings
    from ..jobs import EventBroker, Job, JobStore

logger = logging.getLogger(__name__)

_TOKEN_FLUSH_CHARS = 256
_TOKEN_FLUSH_SECS = 0.1
_BOX_END = "<|/det|>"
_PAGE_MARKER = "<PAGE>"
# 잡 단위 경고 상한 — 엔진 경고는 청크(기본 1페이지)마다 나올 수 있어 상한이 없으면
# meta.json이 비대해지고 5초 주기 GET /api/jobs 응답까지 부풀린다. 참고(notices)도 같다.
_MAX_JOB_WARNINGS = 200
_MAX_JOB_NOTICES = 200
# 충실도 재처리 채택에 요구하는 최소 개선폭. 0.01 수준의 요동으로 페이지를
# 갈아끼우면 라이브 뷰만 흔들리고 얻는 것이 없다. 실측 회수 사례는 전부
# 0.45→0.97처럼 큰 폭이라 0.05는 넉넉히 통과한다.
_FIDELITY_ACCEPT_MARGIN = 0.05
# 본문 조각이 그 쪽의 것이면 분량의 이만큼은 그 쪽의 원본 글자에 있다. 실측(논문 2편): 제 조각은
# 글자의 5%가 틀려도 0.63 이상, 남의 조각은 그 쪽이 글자를 5% 잃었을 때 95%가 0.46 이하다
_PIECE_MIN_FOUND_SHARE = 0.6
# 단독 재처리 점수가 이 이내로만 움직이면 전사가 아니라 지표의 한계다(같은 출력을
# 다시 낸 것). 경고를 '측정 한계'로 써서 품질 문제로 오해되지 않게 한다.
_FIDELITY_SAME_SCORE = 0.01
# 후보 글자가 정답의 이 비율에도 못 미치면 '페이지 유실'(청크가 페이지를 통째로 놓침)
# — 게이트의 존재 이유라 예산에서 먼저 쓰고, 회로 차단 뒤에도 재처리한다.
_LOST_PAGE_SHARE = 0.10
# 문서 단위 회로 차단 — 이만큼 재처리했는데 하나도 채택되지 않으면 이 문서에서는
# 지표가 전사를 제대로 재지 못하는 것이다. 이후 부분 열화 페이지 재처리를 멈춘다.
_GATE_BREAKER_ATTEMPTS = 3
# 모델 서비스가 끊긴 뒤 준비 확인을 시작하기까지 두는 시간(초) — 추론 프로세스가 죽는 순간에는
# HTTP 서버가 아직 '준비됨'으로 답할 수 있어, 바로 다시 보내면 멀쩡한 페이지가 실패로 굳는다.
# 같은 요청에서 되풀이되면 두 배씩 늘린다.
_OUTAGE_SETTLE_S = 1.0
# 한 요청(청크·페이지)을 보내려고 시도하는 총 횟수 — 준비됐다고 답하면서 요청은 받지 않는
# 서비스에서 끝없이 돌지 않게 한다(대기 합 약 30초).
_OUTAGE_MAX_ATTEMPTS = 6
# 보낼 때마다 서비스를 내린 페이지가 성공한 요청 없이 이만큼 이어지면 페이지가 아니라 서비스의
# 문제다 — 남은 쪽을 모두 자리표시자로 채우지 않고 잡을 끝낸다. 이웃한 두 쪽까지는 격리한다.
_OUTAGE_MAX_LOST_PAGES = 3


class _JobStopped(EngineError):
    """계속하면 남은 쪽을 모두 잃는 오류 — 페이지 격리로 넘기지 않고 잡을 끝낸다."""


class _ServiceLost(_JobStopped):
    """모델 서비스가 돌아오지 않거나 요청마다 내려감."""


class _StorageFailed(_JobStopped):
    """저장 공간이 없거나 저장 장치에 쓸 수 없음 — __cause__가 원래 오류다."""


def _storage_reason(error: OSError) -> str:
    if error.errno in (errno.ENOSPC, errno.EDQUOT):
        return "저장 공간이 부족해"
    return "저장 장치에 쓸 수 없어"


def _kept_pages(pages: list[str]) -> str:
    done = len(pages)
    while done and _FAILED_PAGE_MD in pages[done - 1]:
        done -= 1  # 끝에 붙은 자리표시자는 변환된 쪽이 아니다
    return f"{done}페이지까지의 결과는 보존했습니다" if done else "변환된 페이지가 없습니다"


def _stop_on_storage_error(
    job_dir: Path, merger: "IncrementalMerger | None", error: OSError, separator: str,
) -> str:
    """저장 장치 오류로 끝나는 잡의 결과를 지키고 사용자에게 보일 오류 문구를 만든다."""
    # 작업 파일을 먼저 비운다 — 남은 공간으로 결과와 작업 상태를 쓸 수 있어야 한다
    shutil.rmtree(job_dir / "work", ignore_errors=True)
    with contextlib.suppress(OSError):
        for unfinished in job_dir.glob(".*.tmp"):
            unfinished.unlink()
    if merger is not None and merger.pages_md:
        try:
            # 병합 도중 끊기면 result.md와 페이지 정보가 어긋나 결과 전체를 읽을 수 없다
            merger.finalize()
        except OSError as again:
            logger.warning("저장 장치 오류 뒤 결과를 다시 쓰지 못함: %s", again)
        # 마지막 저장에서 끊겼으면 빈 페이지 경고를 이미 남겼다
        merger.warnings[:] = dict.fromkeys(merger.warnings)
    markdown = job_dir / "result.md"
    try:
        # 메모리가 아니라 디스크에 실제로 남은 페이지를 알린다
        kept = _kept_pages(read_pages(markdown, read_markdown_text(markdown), separator, strict=True))
    except FileNotFoundError:
        kept = _kept_pages([])
    except (OSError, ValueError):
        kept = "저장된 결과가 온전하지 않을 수 있습니다"
    remedy = (
        "디스크 공간을 확보한" if error.errno in (errno.ENOSPC, errno.EDQUOT)
        else "저장 장치 상태를 확인한"
    )
    return (
        f"{_storage_reason(error)} 변환을 중단했습니다. {kept}. "
        f"{remedy} 뒤 다시 변환하세요 ({error.strerror or errno.errorcode[error.errno]})"
    )


def _raw_pages(out_dir: Path) -> list[str]:
    """엔진 원출력(raw_pages.json — 벤더 패치 P14의 `{"pages": ["<|det|>…"]}`). 파일이
    없거나 깨졌으면 빈 목록."""
    import json

    try:
        payload = json.loads((out_dir / "raw_pages.json").read_text(encoding="utf-8"))
        pages = payload.get("pages") if isinstance(payload, dict) else payload
        return [str(raw or "") for raw in pages or []]
    except Exception:  # noqa: BLE001 — 판정 불가는 '미채택'으로 흡수된다
        return []


def _retry_raw(page_dir: Path) -> str | None:
    """단독 재처리의 원출력. 없거나 비었으면 None."""
    raw = next(iter(_raw_pages(page_dir)), "")
    return raw if raw.strip() else None


def _retry_fidelity(
    source_pdf: Path, page_dir: Path, page: int,
    should_cancel: Callable[[], bool] | None = None,
) -> "PageFidelity | None":
    """단독 재처리 산출물을 원본 대비로 판정한다. 원출력이 없으면 None — 채택하지 않는다
    (원래 결과를 지킨다). should_cancel이 참이 되면 JobCanceled(판정 워커를 끝낸다)."""
    raw = _retry_raw(page_dir)
    return None if raw is None else evaluate_raw_page(source_pdf, raw, page, should_cancel)


def _piece_is_foreign(
    source_pdf: Path, page: int, rest: list[str], piece: str,
    should_cancel: Callable[[], bool],
) -> bool:
    """page의 조각들(rest)에 이어 붙인 piece가 그 쪽의 원본에 없는 글인가(못 재면 False).

    점수가 올랐는지만 보면 안 된다 — page가 글자를 잃었으면 아무 글이나 붙여도 조금 오른다."""
    without = evaluate_raw_page(source_pdf, "\n".join(rest), page, should_cancel)
    together = evaluate_raw_page(source_pdf, "\n".join([*rest, piece]), page, should_cancel)
    if not (without.measurable and together.measurable):
        return False
    found = (together.score - without.score) * together.truth_chars
    return found <= (together.ocr_chars - without.ocr_chars) * _PIECE_MIN_FOUND_SHARE


def _page_from_slots(
    merger: IncrementalMerger, raws: list[str], start_page: int, sources: list[int],
    page: int, page_dir: Path, title_levels: list[list],
) -> ChunkResult:
    """청크의 sources번째 모델 페이지들을 물리 페이지 page의 결과로 꾸린다(없으면 빈 페이지).

    그림은 page의 이미지에서 다시 자른다 — 모델 쪽 크롭은 밀린 자리의 이미지를 자른 것이다."""
    import json

    from PIL import Image

    from ..engine.figure_geometry import refine_figure_box

    (page_dir / "images").mkdir(parents=True)
    parts: list[str] = []
    boxes: dict[str, dict] = {}
    base = 0
    with Image.open(merger.job_dir / "pages" / f"page_{page:04d}.png") as raster:
        image = raster.convert("RGB")
    width, height = image.size
    for k in sources:
        markdown = merger.pages_md[start_page - 1 + k]
        for block in parse_page_blocks(raws[k]):
            if "crop_index" not in block:
                continue
            x0, y0, x1, y1 = block["bbox"]
            original = (
                int(x0 / 999 * width), int(y0 / 999 * height),
                int(x1 / 999 * width), int(y1 / 999 * height),
            )
            if original[2] <= original[0] or original[3] <= original[1]:
                continue
            box = refine_figure_box(image, original)
            name = f"{base + block['crop_index']}.jpg"
            image.crop(box).save(page_dir / "images" / name)
            boxes[name] = {
                "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                "image_width": width, "image_height": height,
                **({"refined": True} if box != original else {}),
            }
        parts.append(re.sub(
            rf"!\[\]\(images/p{start_page + k:04d}_(\d+)\.jpg\)",
            lambda m, base=base: f"![](images/{base + int(m[1])}.jpg)", markdown,
        ))
        base += sum(len(slot) for slot in figure_slots(raws[k]))
    (page_dir / "boxes.json").write_text(json.dumps(boxes), encoding="utf-8")
    raw = "\n".join(raws[k] for k in sources)
    (page_dir / "raw_pages.json").write_text(json.dumps({"pages": [raw]}), encoding="utf-8")
    if title_levels:
        levels = [level for k in sources if k < len(title_levels) for level in title_levels[k]]
        (page_dir / "title_levels.json").write_text(json.dumps([levels]), encoding="utf-8")
    return ChunkResult(page_dir, page, 1, "\n\n".join(parts), single=True)


@dataclass(frozen=True)
class _PageCheck:
    """게이트가 본 페이지 하나의 상태 — 원본 글자와 대조한 점수, 대조할 글자가 없으면 원본
    이미지의 글자 줄이 결과에 들어간 비율."""

    fidelity: PageFidelity
    ink: InkCoverage | None = None
    blank: bool = False  # 원본에 내용이 분명히 있는데 결과가 비었다

    @property
    def measured(self) -> bool:
        return self.fidelity.measurable

    @property
    def lost(self) -> bool:
        """페이지를 통째로 놓쳤는가. 숨은 OCR 레이어는 품질을 몰라도 분량은 말해 준다."""
        r = self.fidelity
        return self.blank or (
            (r.measurable or r.hidden_layer) and r.ocr_chars < r.truth_chars * _LOST_PAGE_SHARE
        )

    @property
    def missing_lines(self) -> bool:
        return not self.measured and self.ink is not None and self.ink.poor

    @property
    def value(self) -> float:
        if self.measured:
            return self.fidelity.score
        if self.lost:
            return 0.0
        return self.ink.covered if self.ink is not None else 1.0

    def degraded(self, threshold: float) -> bool:
        return self.value < threshold if self.measured else self.lost or self.missing_lines

    @property
    def label(self) -> str:
        if self.measured:
            return f"{self.value:.2f}"
        if self.blank:
            return "빈 결과"
        if self.missing_lines:
            return f"글자 줄의 {self.ink.covered:.0%}만 있음"
        return "본문 거의 없음"

    def improved_by(self, after: "_PageCheck | None") -> bool:
        """단독으로 다시 읽은 결과가 실제로 더 나은가."""
        if after is None:
            return False
        if self.measured:
            return after.measured and after.value >= self.value + _FIDELITY_ACCEPT_MARGIN
        if self.blank:
            return not after.blank
        return after.fidelity.ocr_chars > self.fidelity.ocr_chars and (
            (self.lost and not after.lost)
            or (
                self.ink is not None and after.ink is not None
                and after.ink.covered >= self.ink.covered + _FIDELITY_ACCEPT_MARGIN
            )
        )


def _page_ranges(pages: list[int]) -> str:
    """[1, 2, 3, 7] → '1–3페이지, 7페이지' — 화면은 'N페이지'마다 그 쪽으로 가는 링크를 건다."""
    parts: list[list[int]] = []
    for page in sorted(pages):
        if parts and page == parts[-1][-1] + 1:
            parts[-1] = [parts[-1][0], page]
        else:
            parts.append([page])
    return ", ".join("–".join(map(str, part)) + "페이지" for part in parts)


@dataclass
class _GateTally:
    """한 가지 잣대(원본 글자·이미지의 글자 줄)로 다시 읽은 결과의 문서 단위 집계."""

    scored: int = 0      # 결과를 실제로 비교한 재처리 — 회로 차단은 이것만 센다
    accepted: int = 0
    same: int = 0        # 같은 점수를 다시 냈다
    failed: int = 0      # 예외로 끝나 비교하지 못했다
    tripped: bool = False

    @property
    def metric_limit(self) -> bool:
        """지금까지의 재처리가 모두 같은 점수를 다시 냈다 — 페이지가 아니라 지표의 한계다."""
        return self.scored > 0 and self.same == self.scored and not self.failed


@dataclass
class _GateState:
    """충실도 게이트의 문서 단위 상태. 건너뛴 페이지는 모았다가 잡이 끝날 때 한 번 알린다."""

    text: _GateTally = field(default_factory=_GateTally)
    ink: _GateTally = field(default_factory=_GateTally)
    over_budget: dict[int, _PageCheck] = field(default_factory=dict)
    after_breaker: dict[int, _PageCheck] = field(default_factory=dict)
    scanned: list[int] = field(default_factory=list)
    cut_short: bool = False  # 검사를 끝내지 못한 청크가 있다(서비스·저장 장치 중단)

    @classmethod
    def restore(cls, saved: dict) -> "_GateState":
        """asdict로 저장한 상태를 되살린다(JSON을 거쳐 페이지 번호 키는 문자열이다)."""
        def checks(pages: dict) -> dict[int, _PageCheck]:
            return {
                int(page): _PageCheck(
                    PageFidelity(**check["fidelity"]),
                    InkCoverage(**check["ink"]) if check["ink"] else None, check["blank"],
                )
                for page, check in pages.items()
            }

        return cls(
            _GateTally(**saved["text"]), _GateTally(**saved["ink"]),
            checks(saved["over_budget"]), checks(saved["after_breaker"]), saved["scanned"],
        )

    def tally(self, check: _PageCheck) -> _GateTally:
        return self.text if check.measured else self.ink

    def skips(self, check: _PageCheck) -> bool:
        """회로 차단 뒤에는 통째로 유실된 페이지만 다시 읽는다."""
        return self.tally(check).tripped and not check.lost

    def report(self, merger: IncrementalMerger) -> None:
        """건너뛴 페이지와 원본 글자와 대조하지 못한 스캔 페이지를 알린다. 두 번 부르면 no-op."""
        limited = {p: c for p, c in self.after_breaker.items() if c.measured}
        missing = {p: c for p, c in self.after_breaker.items() if not c.measured}
        over = {}
        hinted = {}
        for page, check in self.over_budget.items():
            if check.measured and not check.lost and self.text.metric_limit:
                limited[page] = check
            elif check.measured or check.blank or check.missing_lines:
                over[page] = check
            else:
                hinted[page] = check  # 품질을 모르는 숨은 레이어의 분량만 근거다

        def listed(checks: dict[int, _PageCheck], remedy: str = "") -> str:
            # 번호만 이어 쓴다 — 화면이 '페이지: 5, 6'의 각 번호를 그 쪽으로 가는 링크로 만든다
            pages = sorted(checks)
            labels = ", ".join(checks[page].label for page in pages)
            return f"{', '.join(map(str, pages))} (차례로 {labels}{remedy})"

        if over:
            merger.warnings.append(
                "충실도 미달이지만 재처리 예산이 모자라 건너뛴 페이지: "
                + listed(over, "; OCR_FIDELITY_MAX_RETRY_RATIO로 상한 조정")
            )
        if missing:
            merger.warnings.append(
                "원본 이미지의 글자 줄 일부가 결과에 없지만 앞선 재처리가 모두 개선되지 않아 다시 "
                f"읽지 않은 페이지: {listed(missing)}"
            )
        if limited:
            merger.notices.append(
                f"충실도 미달이지만 측정 한계로 판단해 다시 읽지 않은 페이지: {listed(limited)}"
            )
        if hinted:
            merger.notices.append(
                "숨은 글자 레이어에 비해 본문이 거의 없지만 재처리 예산이 모자라 건너뛴 페이지: "
                f"{', '.join(map(str, sorted(hinted)))}"
            )
        if self.scanned:
            merger.notices.append(
                f"{_page_ranges(self.scanned)}: 스캔처럼 이미지로 된 페이지라 원본 글자와 "
                "대조하지 못했습니다 — 빠진 글자 줄이 있는지만 이미지로 확인했습니다"
            )
        self.over_budget, self.after_breaker, self.scanned = {}, {}, []


def _partial_marker_suffix(text: str) -> int:
    """<PAGE>의 진부분 접두사로 끝나면 그 길이 — 델타 경계에 걸친 마커 보류용."""
    for size in range(min(len(text), len(_PAGE_MARKER) - 1), 0, -1):
        if text.endswith(_PAGE_MARKER[:size]):
            return size
    return 0


def _page_span(start_page: int, num_pages: int) -> str:
    end = start_page + num_pages - 1
    return f"{start_page}페이지" if num_pages == 1 else f"{start_page}–{end}페이지"


class BrokerSink:
    """엔진 토큰 스트림 → SSE token 이벤트(코얼레싱) + **서버가 소유하는** 페이지 프레이밍.

    라이브 3패널(레이아웃 박스·RAW·미리보기)은 전부 이 스트림 하나만 보고 페이지를
    센다. 그래서 "스트림의 k번째 <PAGE> 세그먼트 == 글로벌 페이지 k" 불변식을
    모델이 아니라 서버가 보장한다:

    - multi 호출: 모델이 페이지마다 <PAGE>를 낸다 → 통과시키며 카운트
    - single 호출(per_page 모드·폴백 재처리): 모델은 마커를 내지 않는다 →
      서버가 페이지 시작에 하나 주입하고 모델이 흘린 마커는 제거한다
    - 합성 페이지(실패 플레이스홀더, 원래 결과로 되돌린 페이지): emit_page()로 직접 프레이밍

    이 불변식이 없으면 폴백 재처리 동안 진행률이 멈추고(마커가 없어 페이지가
    올라가지 않음) 이후 모든 박스가 한 페이지에 쌓인다. 폐기(재처리)에는
    rewind_to()가 reset 이벤트 + 토큰 히스토리 절단을 함께 낸다.
    """

    def __init__(self, job: "Job", store: "JobStore", broker: "EventBroker") -> None:
        self._job = job
        self._store = store
        self._broker = broker
        self._buf: list[str] = []
        self._buf_len = 0
        self._box_tail = ""
        self._last_flush = time.monotonic()
        self._marker_tail = ""
        self._chunk_start = 1
        self._chunk_pages = 1
        self._pages_seen = 0
        self._expect_markers = True
        self._need_marker = False
        # 발행한 token 문자 누계(EventBroker._token_emitted와 같은 좌표계) +
        # 페이지 시작 오프셋 — rewind_to가 정확히 그 지점까지 되돌린다.
        self._emitted = 0
        self._marks: dict[int, int] = {}

    def _drain_marker_tail(self) -> None:
        """완성되지 않은 채 남은 부분 마커 조각을 본문으로 확정한다."""
        if self._marker_tail:
            tail, self._marker_tail = self._marker_tail, ""
            self._append(tail)

    def set_chunk(
        self, start_page: int, *, expect_markers: bool = True, num_pages: int = 1
    ) -> None:
        """다음 엔진 호출이 만들 첫 글로벌 페이지와 페이지 수를 선언한다.

        expect_markers=False면 모델이 <PAGE>를 내지 않는 호출(run_single)이라
        서버가 대신 주입한다. num_pages는 마커 과부족을 보정하는 기준이다 —
        merge도 같은 기준으로 result.md 페이지 수를 맞추므로(split_pages 초과분
        병합·부족분 빈 페이지) 라이브와 최종 산출물의 페이지 경계가 일치한다."""
        self._drain_marker_tail()
        self.flush()
        self._chunk_start = start_page
        self._chunk_pages = max(1, num_pages)
        self._pages_seen = 0
        self._marker_tail = ""
        self._expect_markers = expect_markers
        self._need_marker = not expect_markers
        self._marks[start_page] = self._emitted

    def finish_chunk(self) -> None:
        """모델이 낸 마커가 청크의 페이지 수보다 적으면 모자란 만큼 채운다.

        merge가 부족분을 빈 페이지로 보정하는 것과 같은 계약 — 채우지 않으면
        이후 모든 페이지의 세그먼트 인덱스가 밀려 박스가 엉뚱한 페이지에 붙는다."""
        self._drain_marker_tail()
        while self._pages_seen < self._chunk_pages:
            self._pages_seen += 1
            self._begin_page(self._chunk_start + self._pages_seen - 1)
            self._append(_PAGE_MARKER)
        self.flush()

    def on_text(self, text: str) -> None:
        if not text:
            return
        # 델타 경계에 걸친 마커(`<PA` + `GE>`)는 완성될 때까지 보류한다 — 스트림에
        # 내보내지도, 마커로 세지도 않는다. 최대 5자라 지연은 무시할 수준이다.
        data = self._marker_tail + text
        self._marker_tail = ""
        hold = _partial_marker_suffix(data)
        if hold:
            self._marker_tail = data[-hold:]
            data = data[:-hold]
        if not data:
            return

        if not self._expect_markers:
            # single 출력에 섞여 나온 마커는 프레이밍을 깨뜨린다 — 제거하고
            # 페이지 시작 마커는 서버가 정확히 하나만 넣는다.
            data = data.replace(_PAGE_MARKER, "")
            if self._need_marker:
                self._need_marker = False
                self._pages_seen += 1  # finish_chunk가 또 채우지 않도록 함께 센다
                self._begin_page(self._chunk_start)
                self._append(_PAGE_MARKER)
            if data:
                self._append(data)
            return

        while True:
            idx = data.find(_PAGE_MARKER)
            if idx == -1:
                break
            head, data = data[:idx], data[idx + len(_PAGE_MARKER):]
            if head:
                self._append(head)
            if self._pages_seen >= self._chunk_pages:
                # 청크 페이지 수를 넘는 초과 마커는 스트림에서 지운다 — merge가
                # 초과분을 마지막 페이지에 합치는 것과 같은 계약이라 라이브와
                # 최종 result.md의 페이지 경계가 어긋나지 않는다.
                continue
            # 마커 앞의 꼬리는 **이전** 페이지 몫이다. 다음 페이지 선언(progress)
            # 보다 먼저 내보내야 클라이언트가 그 꼬리의 박스를 이전 페이지에 붙인다.
            self.flush()
            self._pages_seen += 1
            self._begin_page(self._chunk_start + self._pages_seen - 1)
            self._append(_PAGE_MARKER)
        if data:
            self._append(data)

    def _begin_page(self, page: int) -> None:
        """페이지 시작을 진행률로 알리고 **되감기 지점을 기록**한다.

        진행률 선언은 마커 토큰보다 먼저 나가야 한다 — 클라이언트는 선언 직후의
        첫 마커를 재확인(no-op)으로 소비하므로 이 순서가 곧 페이지 귀속 계약이다
        (frontend/js/core.js groundAnnounce).

        마크를 여기서 남기는 이유: 예전에는 `set_chunk`만 마크를 남겨 **청크의 첫
        페이지에만** 되감기 지점이 있었다. 그래서 8쪽 청크 한가운데(33–40쪽의 38쪽)를
        `rewind_to`로 물리려 하면 아무 이벤트도 내지 않고 조용히 no-op이 됐고, 그 뒤
        `emit_page`를 부르면 세그먼트가 하나 늘어 "k번째 <PAGE> == 페이지 k" 불변식이
        깨진다(이후 전 페이지의 박스 귀속이 밀린다). 충실도 게이트는 청크 중간
        페이지를 교체해야 하므로 모든 페이지에 마크가 필요하다.

        먼저 flush하는 이유: 마크는 "이 페이지가 시작하는 발행 오프셋"이어야 한다.
        버퍼가 남아 있으면 마크가 앞 페이지의 꼬리를 가리켜 되감기가 그것까지 지운다.
        (`finish_chunk`의 채움 경로가 정확히 그 상태로 이 함수를 부른다.)
        """
        self.flush()
        # setdefault — `set_chunk`가 이미 남긴 청크 시작 마크를 덮어쓰지 않는다.
        self._marks.setdefault(page, self._emitted)
        total = max(self._job.progress.get("total_pages", 1), 1)
        current = min(page, total)
        if current > self._job.progress.get("current_page", 0):
            self._job.progress["current_page"] = current
            self._broker.publish_progress(self._job)

    def _append(self, text: str) -> None:
        self._buf.append(text)
        self._buf_len += len(text)
        now = time.monotonic()
        # No more deltas may arrive until the paragraph is complete. A box
        # closer can span deltas, even across a size- or time-based flush.
        if (
            self._buf_len >= _TOKEN_FLUSH_CHARS
            or now - self._last_flush >= _TOKEN_FLUSH_SECS
            or (">" in text and _BOX_END in self._box_tail + "".join(self._buf))
        ):
            self.flush()

    def emit_page(self, page: int, text: str) -> None:
        """스트리밍 없이 만들어진 페이지를 라이브 스트림에도 같은 프레이밍으로 넣는다.

        실패 플레이스홀더와 원래 결과로 되돌린 페이지가 대상이다 — 세그먼트를 건너뛰면
        이후 모든 페이지의 프리뷰 경계와 박스 귀속이 한 칸씩 밀린다."""
        self.set_chunk(page, expect_markers=False)
        self.on_text(text or " ")
        self.finish_chunk()  # 본문이 비어도 세그먼트는 반드시 하나 남긴다

    def rewind_to(self, page: int, reason: str) -> None:
        """이미 보낸 page 이후의 출력을 폐기하라고 클라이언트에 알린다.

        서버가 work_dir를 지우고 같은 페이지를 다시 처리할 때 호출한다. 클라이언트의
        원문은 append-only라 알려주지 않으면 폐기된 출력이 영원히 남는다(박스 중복,
        잘린 <table>이 뒤 내용을 통째로 삼킨 미리보기, RAW 중복). 재연결 replay가
        같은 쓰레기를 다시 싣지 않도록 토큰 히스토리도 함께 되돌린다."""
        self._drain_marker_tail()
        self.flush()
        mark = self._marks.get(page)
        if mark is None or mark >= self._emitted:
            # 시작 지점을 모르거나(잘못 자르느니 그대로 둔다) 아직 이 페이지의
            # 출력이 나가지 않았다 — 물릴 것이 없으니 잡음도 내지 않는다.
            return
        for stale in [p for p in self._marks if p > page]:
            del self._marks[stale]
        self._pages_seen = 0
        self._need_marker = not self._expect_markers
        self._broker.truncate_token_history(self._job.id, mark)
        self._emitted = mark
        self._box_tail = ""
        self._broker.publish(
            self._job.id, "reset", {"from_page": page, "reason": reason}
        )
        prev = max(0, page - 1)
        if self._job.progress.get("current_page", 0) > prev:
            self._job.progress["current_page"] = prev
            self._broker.publish_progress(self._job)

    def flush(self) -> None:
        if self._buf:
            payload = "".join(self._buf)
            self._box_tail = (self._box_tail + payload)[1 - len(_BOX_END):]
            self._emitted += len(payload)
            self._broker.publish(self._job.id, "token", {"text": payload})
            self._buf = []
            self._buf_len = 0
        self._last_flush = time.monotonic()


# multi 프롬프트 길이 = 쪽당 이미지 토큰(1024px 전역 뷰: (16+1)×16+1 = 273) × 쪽 수 + 텍스트
# 5토큰(BOS + "Multi page parsing."). 실토크나이저로 1·2·4·8쪽 = 278·551·1097·2189 실측.
_MULTI_IMAGE_TOKENS_PER_PAGE = 273
_MULTI_PROMPT_TEXT_TOKENS = 5


def chunk_length_budget_note(settings: "Settings", engine: OCREngine) -> str | None:
    """multi 청크의 최악 길이가 MAX_LENGTH를 넘는 설정이면 기동 시 1회 남길 안내문.

    최악 길이 = 쪽 수 × (MAX_PAGE_OUTPUT_TOKENS + 쪽당 이미지 토큰) + 프롬프트 텍스트.
    배포 기본값(MAX_LENGTH 32,768 < 8쪽 × (6,144 + 273) + 5 = 51,341)에서 늘 참이라,
    예전처럼 잡마다 WARNING으로 내면 모든 multi 잡이 경고로 시작했다. 넘쳐도 잘린 청크는
    끝까지 생성된 앞 페이지(텍스트 레이어가 있으면 원본과 대조해 확인한 페이지)를 지키고
    잘린 페이지부터 페이지별로 다시 처리한다(시간이 더 든다). 그래서 설정 안내로 한 번만
    알린다. 대조할 텍스트 레이어가 없는 스캔은 모델의 페이지 마커를 그대로 믿으므로 '내용이
    빠지지 않는다'고 단정하지 않는다. MAX_LENGTH를 쓰는 생성 엔진(unlimited2)이
    토큰을 스트리밍하는 multi 청크에만 해당한다 — 아니면 None."""
    if engine.name != "unlimited2":
        return None
    caps = engine.capabilities()
    if not caps.supports_multi_page or caps.stream_granularity != "token":
        return None
    pages = max(1, caps.preferred_chunk_size or settings.pages_per_chunk)
    page_tokens = settings.max_page_output_tokens or 0
    if pages <= 1 or not page_tokens:
        return None
    worst = pages * (page_tokens + _MULTI_IMAGE_TOKENS_PER_PAGE) + _MULTI_PROMPT_TEXT_TOKENS
    if worst <= settings.max_length:
        return None
    return (
        f"참고: MAX_LENGTH={settings.max_length:,}는 {pages}쪽 청크의 최악 길이 "
        f"{worst:,}토큰({pages}쪽 × (MAX_PAGE_OUTPUT_TOKENS {page_tokens:,} + 이미지 "
        f"{_MULTI_IMAGE_TOKENS_PER_PAGE}) + 프롬프트 {_MULTI_PROMPT_TEXT_TOKENS})보다 작습니다. "
        "출력이 아주 긴 청크는 꼬리 페이지가 MAX_LENGTH에서 잘립니다. 끝까지 생성된 앞 "
        "페이지(텍스트 레이어가 있으면 원본 본문과 대조해 확인한 페이지)는 그대로 쓰고 잘린 "
        "페이지부터 페이지별로 다시 처리하므로 시간이 더 듭니다. 재처리를 줄이려면 "
        "MAX_LENGTH를 늘리거나 PAGES_PER_CHUNK를 줄이세요."
    )


_FAILED_PAGE_MD = "> ⚠️ 이 페이지는 변환에 실패했습니다"
# 영역 재처리(engine.run_single_rescue)용 렌더 해상도 — 공식 README의 PDF 변환 값이다.
# 실측: 200 DPI에서 반복 생성으로 실패한 16쪽 중 6쪽은 300 DPI 한 장 읽기만으로 돌아왔다.
RESCUE_DPI = 300
# 텍스트 레이어가 없어 충실도로 판정할 수 없는 페이지는, 인식 불가로 남긴 줄의 높이가
# 페이지 높이의 이 비율을 넘을 때만 영역 재처리 결과를 버린다. 못 읽은 곳도 원본 이미지와
# 안내로 페이지에 남으므로, 절반까지는 읽은 글을 살리는 편이 자리표시자보다 낫다.
_RESCUE_MAX_UNREADABLE_SHARE = 0.50


def _empty_device_cache() -> None:
    """실패한 청크 재시도 전 디바이스 캐시 반환 — OOM류 실패 후 가용 메모리 복구.
    (unlimited.py의 _release_device_cache와 동일한 best-effort empty_cache 패턴)

    torch를 **이미 올린** 프로세스에서만 한다 — SGLang 웹 백엔드가
    첫 실패에서 무거운 torch를 새로 임포트하지 않게. MPS 캐시 반환은 ObjC 임시 객체를
    autorelease로 넘기므로 엔진과 같이 오토릴리스 풀 안에서 부른다 — 잡 워커는 끝나지
    않는 스레드라 풀 없이는 그 객체가 프로세스 수명 내내 쌓인다(objc_pool 참조)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            with autorelease_pool(True):
                torch.mps.empty_cache()
    except Exception:  # pragma: no cover — 방어적
        pass


def _error_summary(error: BaseException) -> str:
    return f"{error.__class__.__name__}: {str(error)[:200]}"


def _detach(error: BaseException) -> BaseException:
    """예외가 쥔 traceback 프레임을 놓고 예외(클래스·메시지)만 남긴다.

    실패한 엔진 호출의 예외는 traceback을 통해 run_multi → 벤더 generate 프레임을,
    그 프레임은 실패 시도의 KV 캐시·이미지·활성화 텐서를 붙잡는다. 예외를 그대로
    보관하면 재시도 직전의 캐시 해제가 그 메모리를 돌려받지 못해 같은 OOM이 재발하고,
    잡이 끝날 때(순환 GC 전)까지 유니파이드 메모리에 남는다(PyTorch FAQ의 그 패턴).
    원인 사슬(__cause__/__context__)의 프레임도 함께 비운다.
    """
    stack: list[BaseException] = [error]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if node.__traceback__ is not None:
            traceback.clear_frames(node.__traceback__)
            node.__traceback__ = None
        for linked in (node.__cause__, node.__context__):
            if linked is not None:
                stack.append(linked)
    return error


def _failure_reason(error: BaseException) -> str:
    """사용자 경고에 쓰는 실패 사유 — 원인(특히 닿은 출력 상한)을 이름으로 드러낸다.

    상한 이름은 OutputLimitError.limit_label로 온다(기본은 MAX_LENGTH)."""
    if isinstance(error, OutputLimitError):
        return f"{error.limit_label} 도달(출력 잘림)"
    if isinstance(error, EngineUnavailable):
        return "모델 서비스 장애"
    if isinstance(error, RepetitiveOutputError):
        return "반복/출력 상한 감지"
    return "변환 실패"


def _truncated_segments(error: BaseException) -> list[str]:
    """출력 상한이나 반복으로 끊긴 multi 출력의 페이지 세그먼트 — 마지막이 끊긴 페이지다.

    엔진이 RepetitiveOutputError.partial_output에 run_multi 형식(`<PAGE>` 구분, 산출물은
    out_dir에 있음)의 출력을 실어 줬을 때만이다. 어느 앞부분을 살릴지는 원본과 대조해
    정한다(IncrementalMerger.completed_prefix, 반복은 _confirmed_pages). 판단할 수 없으면
    빈 목록 — 청크 전체를 페이지별로 다시 처리한다.
    """
    if not isinstance(error, RepetitiveOutputError):
        return []
    partial = error.partial_output
    if not isinstance(partial, str) or "<PAGE>" not in partial:
        return []
    return split_pages(partial)


def _confirmed_pages(mapping: list[int | None]) -> int:
    """반복으로 끊긴 출력에서 '세그먼트 k = 페이지 k'가 원본 본문으로 확인된 앞 페이지 수.

    세그먼트 수로는 모델이 페이지를 쪼개거나 합친 것이 드러나지 않는다. 그래서 제자리에
    매칭된 세그먼트 **앞**까지만 센다 — 그 세그먼트가 앞 페이지들의 끝을 확인해 준다. 그
    사이에서 대조하지 못한 페이지(표·그림)는 개수가 맞으므로 제자리로 본다."""
    confirmed = 0
    for index, page in enumerate(mapping):
        if page == index:
            confirmed = index
        elif page is not None:
            break
    return confirmed


def _add_failed_chunk(
    merger: IncrementalMerger,
    work_dir: Path,
    start_page: int,
    num_pages: int,
    single: bool,
    err: Exception,
    sink: "BrokerSink | None" = None,
    detail: str = "",
) -> None:
    """재시도까지 실패한 청크를 기대 페이지 수만큼의 플레이스홀더로 보정.

    merge의 <PAGE> 계약(청크당 num_pages개 페이지)을 그대로 지켜 글로벌 페이지
    번호 정합을 유지하고, warnings에 남긴 뒤 다음 청크로 계속하게 한다.
    라이브 스트림에도 같은 수의 페이지 세그먼트를 넣어 result.md와 프레이밍을
    맞춘다 — 건너뛰면 이후 페이지의 박스·프리뷰 경계가 통째로 밀린다."""
    work_dir.mkdir(parents=True, exist_ok=True)  # 엔진이 만들기 전에 실패했을 수 있음
    if single:
        md = _FAILED_PAGE_MD
    else:
        md = "<PAGE>\n" + "\n<PAGE>\n".join([_FAILED_PAGE_MD] * num_pages)
    merger.add_failed_page(ChunkResult(work_dir, start_page, num_pages, md, single=single))
    if sink is not None:
        for offset in range(1 if single else num_pages):
            sink.emit_page(start_page + offset, _FAILED_PAGE_MD)
    span = _page_span(start_page, num_pages)
    extra = f"; {detail}" if detail else ""
    merger.warnings.append(
        f"{span}: {_failure_reason(err)}로 플레이스홀더 삽입 ({_error_summary(err)}{extra})"
    )


def _page_input(job: "Job", page: int, settings: "Settings", cancel: threading.Event) -> Path:
    """다시 읽을 페이지의 이미지 — 없거나 렌더에 실패해 흰 페이지였으면 다시 렌더한다."""
    pages_dir = job.dir / "pages"
    path = pages_dir / f"page_{page:04d}.png"
    failures = artifacts.render_failures(pages_dir)
    if path.is_file() and page not in failures:
        return path
    fresh_dir = job.dir / "work" / "render"
    render_pdf_pages(
        job.dir / "source.pdf", fresh_dir, job.dpi, settings.max_pages,
        should_cancel=cancel.is_set, only_pages={page}, retry_page=page,
    )
    if page not in artifacts.render_failures(fresh_dir):
        os.replace(fresh_dir / path.name, path)
        # 그 사이 리더가 다른 페이지를 다시 만들었을 수 있다(derived.retry_source_page) — 기록을 새로 읽는다
        atomic_json(
            pages_dir / "render_failures.json", sorted(artifacts.render_failures(pages_dir) - {page}),
        )
    return path


def _finish_reread(
    job: "Job", store: "JobStore", merger: "rerun.FailedPagesMerger | None",
    status: str, message: str,
) -> tuple[str, str | None]:
    """실패한 페이지만 다시 읽던 잡을 마감한다 — 끝까지 읽은 페이지까지는 결과에 반영한다.

    파일을 옮기고 잡이 완료로 돌아갈 때까지가 한 번의 교체다 — 그동안 결과를 읽는 요청은 기다린다."""
    with job.result_switch.replacing():
        return _publish_reread(job, store, merger, status, message)


def _publish_reread(
    job: "Job", store: "JobStore", merger: "rerun.FailedPagesMerger | None",
    status: str, message: str,
) -> tuple[str, str | None]:
    if merger is not None and not job.delete_requested:
        try:
            job.apply_reread(merger.publish(job.warnings, job.notices))
        except (OSError, ValueError) as error:
            logger.exception("다시 읽은 페이지를 결과에 옮기지 못함: %s", job.id)
            moved = None
            # 확정한 뒤에 멈췄으면 한 번 더 — 그래도 안 되면 다음 시도나 다음 기동이 마저 옮긴다
            with contextlib.suppress(OSError):
                moved = rerun.roll_forward(job.dir)
            if moved:
                job.apply_reread(moved)
            elif status != "error":
                status = "error"
                message = f"다시 읽은 페이지를 저장하지 못했습니다 ({_error_summary(error)})"
    try:
        return store.finish(job, status, message)
    except OSError as error:
        return store.finish(job, "error", str(error))


def execute_job(
    job: "Job",
    store: "JobStore",
    broker: "EventBroker",
    engine: OCREngine,
    settings: "Settings",
    cancel: threading.Event,
) -> None:
    sink = BrokerSink(job, store, broker)
    merger: IncrementalMerger | None = None
    gate = _GateState()
    # 완료된 결과에서 실패한 페이지만 다시 읽는가 — 어떻게 끝나도 잡은 완료로 돌아간다
    rereads = job.rereads
    single_pages = rereads or job.mode == "per_page"
    try:
        # 엔진/모델 메타 확정 — 업로드 시점에는 sidecar health(revision 등)를 모를 수
        # 있으므로, 엔진이 로드된 실행 시작 시점에 실제 사용값으로 갱신한다.
        start_caps = engine.capabilities()
        if not rereads:  # 일부만 다시 읽는 결과는 대부분을 읽은 모델의 이름을 지킨다
            job.engine = engine.name
            job.model_id = start_caps.model_id or job.model_id
            job.model_revision = start_caps.model_revision or job.model_revision
            job.provider = start_caps.provider
            job.runtime = start_caps.runtime
        job.progress.pop("note", None)
        job.progress.update(phase="render", current_page=0, chunk=0, total_chunks=0)
        store.start(job)
        broker.publish_progress(job)

        def _render_cb(done: int, total: int) -> None:
            # 렌더 단계에서도 페이지 단위로 취소/삭제에 반응한다 — 대형 문서(수백 p)
            # 렌더가 끝날 때까지 취소가 무시되지 않게. 예외는 render_pdf_pages를
            # 관통해 아래 JobCanceled 핸들러로 떨어진다.
            if cancel.is_set():
                raise JobCanceled()
            job.progress.update(current_page=done, total_pages=total)
            broker.publish_progress(job)

        # 렌더는 PDF 워커 프로세스에서 페이지마다 돈다(pdf_worker — 서버 GIL을 쥐지 않고 페이지당
        # 시간 상한). should_cancel은 렌더 중인 페이지의 워커까지 끝내 취소가 페이지 하나를 다
        # 기다리지 않게 한다 — 예전에는 적대적 페이지 하나가 렌더 콜백에 영영 닿지 않아 취소·
        # 삭제가 무시됐다(감사 security-2).
        if rereads:
            # 앞선 시도가 확정하고 다 옮기지 못한 결과만 — 다 옮긴 기록을 되풀이하면 그 뒤의 번역을 거둔다
            if rerun.unfinished(job.dir) and (moved := rerun.roll_forward(job.dir)):
                job.apply_reread(moved)
                store.save(job)
            job.result_whole = True
            merger = rerun.FailedPagesMerger(job.dir, settings.page_separator, job.failed_pages)
            shutil.rmtree(job.dir / "work", ignore_errors=True)
            total = len(merger.pages_md)
        else:
            pages = render_pdf_pages(
                job.dir / "source.pdf", job.dir / "pages", job.dpi, settings.max_pages, _render_cb,
                should_cancel=cancel.is_set,
            )
            total = len(pages)
        if cancel.is_set():
            raise JobCanceled()

        caps = engine.capabilities()
        if single_pages:
            chunk_size = 1
        else:
            # 엔진이 preferred_chunk_size를 정하지 않으면(None) PAGES_PER_CHUNK를 쓴다.
            chunk_size = caps.preferred_chunk_size or settings.pages_per_chunk
        chunk_size = max(1, chunk_size)
        # MAX_LENGTH와 청크 최악 예산의 조합은 설정의 성질이라 잡마다 알리지 않는다 — 기동 시
        # 1회 안내(chunk_length_budget_note)로 충분하다. 실제로 잘린 청크는 아래 페이지별
        # 복구가 그 잡의 참고(notices)로 남긴다.
        done_pages = done_chunks = 0  # 앞선 실행이 끝낸 앞부분
        resumed: dict | None = None
        # 이 값들이 같아야 끝난 앞 페이지에 이어 붙일 수 있다
        identity = {
            "engine": job.engine, "model_id": job.model_id, "model_revision": job.model_revision,
            "dpi": job.dpi, "separator": settings.page_separator, "mode": job.mode,
            "page_count": total,
        }
        if rereads:
            chunks = [(page, [_page_input(job, page, settings, cancel)]) for page in job.failed_pages]
        else:
            # 다 채운 뒤에만 merger로 둔다 — 여기서 디스크가 막혀도 앞선 실행의 결과를 덮지 않는다
            kept = IncrementalMerger(job.dir, settings.page_separator)
            resumed = rerun.resume(kept, identity)
            if resumed is None:
                rerun.start_over(job.dir)
                kept = IncrementalMerger(job.dir, settings.page_separator)
            else:
                gate = _GateState.restore(resumed["gate"])
                done_pages, done_chunks = len(kept.pages_md), resumed["chunks"]
            merger = kept
            # 앞선 실행의 메시지는 여기까지다 — 실행 중에 죽어도 지금 결과의 것이 남는다
            job.warnings, job.notices, job.failed_pages = merger.warnings, merger.notices, []
            chunks = [
                (done_pages + 1 + at, pages[done_pages + at:done_pages + at + chunk_size])
                for at in range(0, total - done_pages, chunk_size)
            ]
        total_chunks = done_chunks + len(chunks)
        job.progress.update(total_pages=total, total_chunks=total_chunks, current_page=0)
        store.save_progress(job)

        # 충실도 게이트의 단독 재처리 예산. 스캔·손상 문서에서 전 페이지를 다시
        # 돌려 런타임이 폭발하지 않게 막는다. 짧은 문서도 복구할 수 있게 최소 2쪽.
        retry_budget = [
            resumed["retry_budget"] if resumed is not None
            else max(2, int(total * max(0.0, settings.ocr_fidelity_max_retry_ratio)))
        ]
        engine.drain_warnings()  # 이전 잡의 잔여 경고 폐기 (엔진은 잡 간 공유된다)
        engine.drain_notices()
        if not single_pages and not caps.supports_multi_page and resumed is None:
            # 페이지 단위 모델 안내 — 한 번만 기록 (multi를 선택해도 정상 처리되지만
            # 내부적으로는 페이지별 추론이며 오류도 페이지 단위로 격리된다 — 여러 쪽
            # 청크가 실패하면 청크 재시도 없이 페이지별 처리로 내린다). 결과 품질과 무관한
            # 처리 방식 안내라 참고(notices)다 — 경고면 이 엔진의 모든 잡이 'degraded'가 된다.
            merger.notices.append(
                f"{engine.name} 엔진은 페이지 단위 모델이라 문서를 페이지별로 처리했습니다"
                " (결과는 동일하게 하나의 Markdown으로 병합됨)"
            )

        # 서비스를 내려 포기한 페이지가 연달아 몇 쪽인가 — 서비스가 요청에 답하면 0으로 돌아간다
        lost_pages = 0

        def _service_lost(
            cause: Exception, what: str = "모델 서비스가 돌아오지 않아",
        ) -> _ServiceLost:
            kept = "끝내지 못한 페이지는 그대로 두었습니다" if rereads else _kept_pages(merger.pages_md)
            return _ServiceLost(
                f"{what} 변환을 중단했습니다. {kept}. "
                f"모델 서비스 상태를 확인한 뒤 다시 변환하세요 ({_error_summary(cause)})"
            )

        def _await_service(span: str, error: EngineUnavailable, settle: float) -> None:
            """모델 서비스가 돌아올 때까지 잡 안에서 기다린다. 못 돌아오면 _ServiceLost."""
            logger.warning(
                "%s: 모델 서비스 중단 (%s) — 복구를 기다립니다", span, _error_summary(error)
            )

            def _show_wait(_note: str = "") -> None:
                job.progress["note"] = (
                    f"모델 서비스 연결이 끊겨 돌아오기를 기다리는 중… ({span}부터 이어서 변환)"
                )
                broker.publish_progress(job)

            _show_wait()
            try:
                if cancel.wait(settle):
                    raise JobCanceled()
                engine.wait_until_ready(cancel, on_wait=_show_wait)
            except JobCanceled:
                raise
            except Exception as lost:  # noqa: BLE001 — 대기 상한 초과 또는 기다려도 풀리지 않는 오류
                if cancel.is_set():
                    raise JobCanceled() from None
                raise _service_lost(lost) from lost
            finally:
                job.progress.pop("note", None)
            broker.publish_progress(job)

        def _call_engine(
            run: Callable, span: str, discard: Callable[[], None], *, num_pages: int = 1,
        ):
            """엔진 호출 하나. 서비스가 내려가면 복구를 기다려 같은 요청을 한 번 더 보낸다.

            다시 보낸 요청에서도 내려가면 그 입력이 원인일 수 있다. 서비스가 돌아온 뒤
            EngineUnavailable을 올려 호출자가 그 페이지만 격리하게 한다. 페이지를 바꿔도 계속
            내려가면(_OUTAGE_MAX_LOST_PAGES) 서비스의 문제로 보고 _ServiceLost를 올린다."""
            nonlocal lost_pages
            failed_requests = 0
            waited = 0.0

            def _answered() -> None:
                nonlocal lost_pages
                lost_pages = 0
                if waited:
                    merger.notices.append(
                        f"{span}: 모델 서비스가 중단돼 {waited:.0f}초 기다린 뒤 이어서 변환했습니다"
                    )

            for attempt in range(1, _OUTAGE_MAX_ATTEMPTS + 1):
                try:
                    result = run()
                except JobCanceled:
                    raise
                except EngineUnavailable as error:
                    if cancel.is_set():
                        raise JobCanceled() from None
                    # 끊긴 시도의 부분 출력은 기다리는 동안에도 라이브에 남기지 않는다
                    discard()
                    failed_requests += error.during_request
                    given_up = failed_requests > 1
                    if given_up and num_pages == 1:
                        lost_pages += 1
                        if lost_pages >= _OUTAGE_MAX_LOST_PAGES:
                            raise _service_lost(
                                error, "모델 서비스가 요청을 처리할 때마다 중단돼"
                            ) from error
                    if attempt == _OUTAGE_MAX_ATTEMPTS and not given_up:
                        raise _service_lost(error) from error
                    started = time.monotonic()
                    _await_service(span, error, _OUTAGE_SETTLE_S * 2 ** (attempt - 1))
                    waited += time.monotonic() - started
                    if given_up:
                        raise
                except Exception as error:
                    _answered()  # 실패로 답했어도 서비스는 살아 있다
                    if storage_error(error) is not None:
                        if cancel.is_set():
                            raise JobCanceled() from None
                        raise _StorageFailed(_error_summary(error)) from error
                    raise
                else:
                    _answered()
                    return result

        def _relive_text(page_number: int) -> str:
            """이미 병합한 페이지를 라이브에 **다시** 내보낼 때 쓸 본문.

            병합된 마크다운을 그대로 흘리면 `<|det|>` 태그가 없어 그 페이지들의
            레이아웃 박스가 라이브 뷰에서 사라진다(RAW·미리보기만 남는다).
            layout 블록에서 grounding을 복원해 박스 귀속을 지킨다.
            """
            for entry in merger.layout_pages:
                if int(entry.get("page") or 0) == page_number:
                    restored = blocks_to_raw(entry.get("blocks") or [])
                    if restored.strip():
                        return restored
                    break
            return merger.pages_md[page_number - 1]

        # 영역 재처리 예산(쪽) — 페이지별 single까지 반복 생성으로 실패한 페이지만 대상이고, 한
        # 페이지가 영역을 여러 번 부르므로(엔진 상한 RESCUE_MAX_CALLS) 병적인 문서의 런타임이
        # 폭발하지 않게 충실도 재처리와 같은 비율로 막는다. 짧은 문서도 몇 쪽은 살리게 최소 4쪽.
        rescue_budget = [
            resumed["rescue_budget"] if resumed is not None
            else max(4, int(total * max(0.0, settings.ocr_fidelity_max_retry_ratio)))
        ]

        def _rescue_render(page_number: int, out_dir: Path) -> Path | None:
            """영역 재처리용 RESCUE_DPI 렌더(PDF 워커 — 시간 상한·취소 포함). 못 하면 None."""
            source = job.dir / "source.pdf"
            if job.dpi >= RESCUE_DPI or not source.is_file():
                return None
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"page_{page_number:04d}.png"
            try:
                pdf_worker.run_page(
                    "app.pipeline.pdf:render_page_local", source, page_number - 1,
                    (path, RESCUE_DPI, total), pool=pdf_worker.current_pool(),
                    cancel=cancel.is_set,
                )
            except pdf_worker.PdfWorkerCanceled:
                raise JobCanceled() from None
            except Exception as error:  # noqa: BLE001 — 없으면 저장 페이지로 읽는다
                logger.warning(
                    "%d페이지 %d DPI 렌더 실패 (%s) — 저장 페이지로 영역 재처리",
                    page_number, RESCUE_DPI, _error_summary(error),
                )
                return None
            return path if path.is_file() else None

        def _rescue_line_text(page_number: int):
            """끝내 못 읽은 줄의 원본 텍스트 조회(PDF 워커) — 원본이 없거나 실패하면 채우지 않는다."""
            source = job.dir / "source.pdf"
            if not source.is_file():
                return None

            def line_text(boxes: list) -> list[str]:
                try:
                    return pdf_worker.run_page(
                        "app.pipeline.text_reference:line_texts_local", source, page_number - 1,
                        (boxes,), pool=pdf_worker.current_pool(), cancel=cancel.is_set,
                    )
                except pdf_worker.PdfWorkerCanceled:
                    raise JobCanceled() from None
                except Exception as error:  # noqa: BLE001 — 못 채우면 원본 줄 이미지만 남는다
                    logger.warning(
                        "%d페이지 인식 불가 줄 텍스트 조회 실패 (%s)",
                        page_number, _error_summary(error),
                    )
                    return []

            return line_text

        def _try_region_rescue(
            page_number: int, image_path: Path, page_dir: Path, page_error: Exception,
        ) -> tuple[bool, str]:
            """페이지별 single까지 반복·출력 상한으로 실패한 페이지를 영역 단위로 다시 읽는다.

            (True, "")면 병합까지 끝났다. (False, 사유)면 호출자가 자리표시자를 넣고 사유를
            경고에 덧붙인다. 채택은 원본 텍스트 레이어 대조(OCR_FIDELITY_THRESHOLD)로 판정한다 —
            루프가 없다는 것만으로는 내용이 맞다는 보장이 없다(실측: 루프 없이 0.22). 텍스트
            레이어가 없는 페이지는 인식 불가로 남긴 줄의 비율로만 막는다."""
            if not engine.supports_region_rescue or not isinstance(
                page_error, RepetitiveOutputError
            ):
                return False, ""
            if rescue_budget[0] <= 0:
                return False, "영역 재처리 예산 소진"
            rescue_budget[0] -= 1
            if cancel.is_set():
                raise JobCanceled()
            shutil.rmtree(page_dir, ignore_errors=True)
            page_dir.mkdir(parents=True, exist_ok=True)
            hires_dir = page_dir.parent / f"{page_dir.name}_hires"
            model_image = _rescue_render(page_number, hires_dir) or image_path

            def _on_region(calls: int) -> None:
                # 영역 호출 사이에는 토큰을 흘리지 않는다 — 진행 알림이 라이브 안내와 워커 생존
                # 신호(worker_progress_age_s)를 함께 맡는다
                job.progress["note"] = f"{page_number}페이지 반복 생성 구간을 나눠 다시 읽는 중 (영역 {calls})"
                broker.publish_progress(job)

            failure = ""

            def _rescue():
                sink.set_chunk(page_number, expect_markers=False)
                return engine.run_single_rescue(
                    model_image, image_path, page_dir, sink, cancel, on_region=_on_region,
                    line_text=_rescue_line_text(page_number),
                )

            def _discard_rescue() -> None:
                shutil.rmtree(page_dir, ignore_errors=True)
                page_dir.mkdir(parents=True, exist_ok=True)
                sink.rewind_to(page_number, "모델 서비스 중단")

            try:
                result = _call_engine(_rescue, f"{page_number}페이지", _discard_rescue)
            except (JobCanceled, _JobStopped):
                raise
            except RescueFailed as error:
                failure = f"영역 재처리 실패: {error}"
            except Exception as error:  # noqa: BLE001 — 페이지 단위 격리
                if cancel.is_set():
                    raise JobCanceled() from None
                logger.warning("%d페이지 영역 재처리 실패 (%s)", page_number, _error_summary(error))
                failure = f"영역 재처리 실패: {_error_summary(error)}"
            finally:
                job.progress.pop("note", None)
                shutil.rmtree(hires_dir, ignore_errors=True)
            if not failure:
                threshold = settings.ocr_fidelity_threshold
                source = job.dir / "source.pdf"
                fidelity = (
                    _retry_fidelity(source, page_dir, page_number, cancel.is_set)
                    if threshold > 0 and source.is_file() else None
                )
                score = fidelity.score if fidelity is not None else None
                if score is not None and score < threshold:
                    failure = f"영역 재처리 충실도 {score:.2f} < {threshold:.2f}"
                elif score is None and result.unreadable_share > _RESCUE_MAX_UNREADABLE_SHARE:
                    failure = f"영역 재처리 후에도 인식하지 못한 줄이 많음 ({result.unreadable}줄)"
            if failure:
                shutil.rmtree(page_dir, ignore_errors=True)
                sink.rewind_to(page_number, "영역 재처리 실패")
                return False, failure
            sink.finish_chunk()
            merger.add_chunk(ChunkResult(page_dir, page_number, 1, result.markdown, single=True))
            how = f"영역 {result.calls}회" + (f", 충실도 {score:.2f}" if score is not None else "")
            recovered = f"{page_number}페이지: 반복 생성으로 실패해 영역을 나눠 다시 읽어 복구했습니다"
            image_only = result.unreadable - result.filled
            if image_only > 0:
                # 텍스트가 없는 줄이 있다 — 보이기는 하지만 검색·복사·번역이 안 된다
                filled = f", {result.filled}줄은 원본 PDF 텍스트도 함께" if result.filled else ""
                merger.warnings.append(
                    f"{page_number}페이지: 반복 생성으로 실패해 영역을 나눠 다시 읽었지만 일부만 "
                    f"복구했습니다 — 끝내 읽지 못한 {result.unreadable}줄은 원본 줄 이미지로 "
                    f"넣었습니다(텍스트 없음 {image_only}줄{filled}) ({how})"
                )
            elif result.unreadable:
                merger.notices.append(
                    f"{recovered} — 끝내 읽지 못한 {result.unreadable}줄은 원본 줄 이미지와 "
                    f"원본 PDF 텍스트로 채웠습니다 ({how})"
                )
            else:
                merger.notices.append(f"{recovered} ({how})")
            return True, ""

        shown_pages = 0

        def _show_kept_pages(before: int) -> None:
            """다시 읽지 않는 페이지도 라이브에 내보낸다 — 화면은 k번째 마커를 k페이지로 센다."""
            nonlocal shown_pages
            job.progress["phase"] = "ocr"
            for page in range(shown_pages + 1, before):
                if cancel.is_set():
                    raise JobCanceled()
                sink.emit_page(page, _relive_text(page))
            shown_pages = before

        failed_chunks = 0
        last_chunk_error: Exception | None = None
        for ci, (start_page, chunk) in enumerate(chunks, done_chunks):
            if cancel.is_set():
                raise JobCanceled()
            if rereads or ci == done_chunks:
                _show_kept_pages(start_page)
            job.progress.update(phase="ocr", chunk=ci + 1, current_page=start_page)
            store.save_progress(job)
            broker.publish_progress(job)

            work_dir = job.dir / "work" / f"chunk_{ci:02d}"

            def _run_engine() -> str:
                # run_single은 <PAGE>를 내지 않는다 — 서버가 주입해야 라이브 뷰의
                # 페이지 프레이밍(진행률·박스 귀속·프리뷰 경계)이 유지된다.
                sink.set_chunk(
                    start_page,
                    expect_markers=not single_pages,
                    num_pages=1 if single_pages else len(chunk),
                )
                if single_pages:
                    return engine.run_single(chunk[0], work_dir, sink, cancel)
                return engine.run_multi(chunk, work_dir, sink, cancel)

            def _run_with_retry(
                run: Callable[[], str],
                context: str,
                *,
                span: str,
                reset_output: Callable[[], None],
                rewind_page: int,
                num_pages: int = 1,
                retry: bool = True,
            ) -> str:
                """엔진 호출을 1회 재시도하되 의미 반복은 즉시 호출자에게 넘긴다.

                반복 감지는 재시도해도 같은 내용에서 재발하므로 재시도 대상이
                아니다 — 복구(페이지별 재처리·영역 재처리)는 호출자 몫.
                `retry_same_page=False`인 예외(읽기 시간 초과·서버가 거부한 요청)와
                retry=False인 호출도 재시도 없이 곧바로 호출자의 페이지 격리로 넘긴다.
                모델 서비스 중단은 여기 오기 전에 _call_engine이 기다려 다시 보낸다."""
                def _discard() -> None:
                    reset_output()
                    sink.rewind_to(rewind_page, "모델 서비스 중단")

                try:
                    return _call_engine(run, span, _discard, num_pages=num_pages)
                except (JobCanceled, _JobStopped):
                    raise
                except RepetitiveOutputError:
                    if cancel.is_set():
                        raise JobCanceled() from None
                    raise
                except Exception as error:  # noqa: BLE001 — 청크 단위 격리
                    if not retry or getattr(error, "retry_same_page", True) is False:
                        if cancel.is_set():
                            raise JobCanceled() from None
                        raise
                    # 예외 객체는 보관하지 않는다 — 요약 문자열만 남기고 프레임을 놓아야
                    # 아래 캐시 해제가 실패 시도의 텐서를 실제로 돌려받는다.
                    first_error = _error_summary(error)
                    _detach(error)

                logger.warning(
                    "%s 실패 (%s) — 캐시 해제 후 1회 재시도", context, first_error
                )
                gc.collect()  # 프레임을 놓아도 순환 참조로 남은 텐서까지 회수
                _empty_device_cache()
                if cancel.is_set():
                    raise JobCanceled() from None
                reset_output()
                # 산출물과 함께 라이브 스트림도 되돌린다 — 첫 시도가 흘려보낸
                # 부분 출력이 남으면 재시도분과 중복된다.
                sink.rewind_to(rewind_page, f"{context} 재시도")
                try:
                    return _call_engine(run, span, _discard, num_pages=num_pages)
                except (JobCanceled, _JobStopped):
                    raise
                except Exception as retry_error:  # noqa: BLE001 — 청크 단위 격리
                    if cancel.is_set():
                        raise JobCanceled() from None
                    logger.warning(
                        "%s 재시도 실패 (%s: %s)",
                        context,
                        retry_error.__class__.__name__,
                        str(retry_error)[:200],
                    )
                    raise

            def _plan_page_order(
                start_page: int, chunk_pages: list[Path], work_dir: Path,
                layout: list[dict], scored: dict[int, _PageCheck],
                judge: Callable[[PageFidelity, list, str], _PageCheck],
            ) -> list[tuple[_PageCheck, ChunkResult]]:
                """밀린 페이지마다 제자리에 놓을 내용과 그 판정 — 옮길 것이 없으면 빈 목록.

                병합 결과는 읽기만 한다."""
                if sum(
                    c.measured and c.value < settings.ocr_fidelity_threshold
                    for c in scored.values()
                ) < 2:
                    return []  # 정합은 원본 본문을 다시 읽는다 — 여러 쪽이 낮을 때만
                raws = _raw_pages(work_dir)
                at = {int(entry["page"]): entry.get("blocks") or [] for entry in layout}
                count = len(chunk_pages)
                if len(raws) != count or len(at) != count or any(
                    [b.get("content") for b in parse_page_blocks(raw) if "crop_index" not in b]
                    != [b.get("content") for b in at[start_page + k] if "image" not in b]
                    for k, raw in enumerate(raws)
                ):
                    return []  # 병합기가 이미 원본과 대조해 옮긴 청크다
                aligned = merger._align_chunk_pages(
                    ChunkResult(work_dir, start_page, count, ""),
                    merger.pages_md[start_page - 1:start_page - 1 + count],
                )
                if aligned is None:
                    return []
                sources = {
                    slot: [k for k, target in enumerate(aligned[0]) if target == slot]
                    for slot in range(count)
                }
                source_pdf = job.dir / "source.pdf"
                # 글자 레이어가 없는 쪽은 대조되지 않아 이웃 쪽의 조각으로 묶이기도 한다 — 그
                # 본문이 이미 제자리이고 이웃 쪽의 글이 아니면 그대로 둔다(옮기면 그 쪽이 빈다)
                for slot, held in sources.items():
                    for k in [k for k in held if k != slot]:
                        # 배치는 순서를 지킨다 — k보다 바깥쪽의 조각은 이웃 쪽의 근거가 못 된다
                        rest = [j for j in held if (j < k if k > slot else j > k)]
                        if (
                            rest and not sources[k] and not scored[start_page + k].measured
                            and _piece_is_foreign(
                                source_pdf, start_page + slot, [raws[j] for j in rest], raws[k],
                                cancel.is_set,
                            )
                        ):
                            held.remove(k)
                            sources[k] = [k]
                after: dict[int, _PageCheck] = {}
                gains: list[float] = []
                for slot, held in sources.items():
                    if held == [slot]:
                        continue
                    page = start_page + slot
                    raw = "\n".join(raws[k] for k in held)
                    before = scored[page]
                    check = after[page] = judge(
                        evaluate_raw_page(source_pdf, raw, page, cancel.is_set),
                        parse_page_blocks(raw),
                        "\n\n".join(merger.pages_md[start_page - 1 + k] for k in held),
                    )
                    if before.measured and check.measured:
                        # 한 쪽만 보면 점수가 내려갈 수 있다(건너뛴 쪽은 비고, 이웃 쪽의 글도
                        # 우연히 높은 점수를 낸다) — 조각을 모은 쪽만 따로, 나머지는 합으로 본다
                        gains.append(check.value - before.value)
                        if len(held) > 1 and gains[-1] <= 0:
                            return []
                    elif len(held) > 1 and (
                        check.fidelity.ocr_chars > check.fidelity.truth_chars * _INFLATION_SLACK
                    ):
                        return []  # 글자가 적은 쪽에 그 쪽의 분량을 넘는 조각이 모였다
                # 글자가 적어 점수가 없는 쪽은 점수로 확인된 이웃을 따라 함께 옮긴다
                if len(gains) < 2 or sum(gains) < _FIDELITY_ACCEPT_MARGIN * len(gains):
                    return []
                return [
                    (check, _page_from_slots(
                        merger, raws, start_page, sources[page - start_page], page,
                        work_dir / "order" / f"page_{page:04d}", load_title_levels(work_dir),
                    ))
                    for page, check in after.items()
                ]

            def _restore_page_order(
                start_page: int, chunk_pages: list[Path], work_dir: Path,
                layout: list[dict], scored: dict[int, _PageCheck],
                judge: Callable[[PageFidelity, list, str], _PageCheck],
            ) -> list[int]:
                """이웃 쪽의 본문이 들어앉은 페이지들을 제자리로 옮기고, 옮긴 쪽을 돌려준다.

                모델이 한 쪽을 건너뛰고 다른 쪽을 둘로 나누면 마커 수는 맞지만 그 사이가 한
                칸씩 밀린다. 옮긴 뒤의 점수가 실제로 더 높을 때만 바꾸고, scored를 옮긴 쪽의
                새 판정으로 갱신한다."""
                try:
                    plan = _plan_page_order(
                        start_page, chunk_pages, work_dir, layout, scored, judge
                    )
                except JobCanceled:
                    raise
                except Exception as error:  # noqa: BLE001 — 못 옮기면 아래에서 다시 읽는다
                    if storage_error(error) is not None:
                        raise
                    logger.warning("페이지 순서를 대조하지 못함 (%s)", _error_summary(error))
                    return []
                if not plan:
                    return []
                # 옮길 내용을 모두 읽어 둔 뒤에 바꾼다 — 한 쪽씩 읽고 바꾸면 앞에서 바꾼 쪽을 읽는다
                pages: list[int] = []
                stuck: list[int] = []
                for check, moved in plan:
                    page = moved.start_page
                    try:
                        merger.replace_page(page, moved)
                        # 밀린 자리의 이미지에 그려진 박스 그림은 쓰지 않는다
                        (job.dir / "layout" / f"page_{page:04d}.jpg").unlink(missing_ok=True)
                    except Exception as error:  # noqa: BLE001 — 남은 쪽은 마저 옮긴다
                        if storage_error(error) is not None:
                            raise
                        logger.warning(
                            "%d페이지를 제자리로 옮기지 못함 (%s)", page, _error_summary(error)
                        )
                        stuck.append(page)
                        # 이 쪽의 본문은 이제 어디에도 없다 — 통째로 잃은 쪽으로 보고 다시 읽는다
                        fidelity = scored[page].fidelity
                        scored[page] = _PageCheck(
                            replace(
                                fidelity, score=0.0 if fidelity.measurable else None, ocr_chars=0
                            ),
                            blank=not fidelity.measurable,
                        )
                    else:
                        pages.append(page)
                        scored[page] = check
                if pages:
                    merger.notices.append(
                        f"{_page_ranges(pages)}: 본문이 이웃 쪽의 자리에 들어가 있어 원본 "
                        "본문과 대조해 제자리로 옮겼습니다"
                    )
                if stuck:
                    merger.warnings.append(
                        f"{_page_ranges(stuck)}: 이웃 쪽의 자리에 들어간 본문을 제자리로 옮기지 "
                        "못했습니다 — 다시 읽지 못하면 이웃 쪽의 본문이 남으니 원본을 확인하세요"
                    )
                return pages + stuck

            def _clear_overlaps(
                adopted: list[int], span_pages: range, refill: Callable[[int], None],
            ) -> None:
                """따로 다시 읽어 바꾼 쪽의 글이 이웃 쪽에 남아 있으면 지운다.

                모델이 페이지 표시를 늦게(이르게) 내면 한 쪽의 글 일부가 이웃 쪽에 붙는다. 그 쪽을
                다시 읽어 온전히 채우면 같은 글이 두 쪽에 있게 된다. 다시 읽은 쪽의 같은 자리에
                글자 그대로 있고, 다시 읽은 쪽의 원본에만 있으며, 그 자리에 이웃 쪽의 다른 글이
                인쇄된 것만 지운다. 확실하지 않으면 경고만 남긴다."""
                source_pdf = job.dir / "source.pdf"
                blocks_of = {
                    int(entry["page"]): entry["blocks"] for entry in merger.layout_pages
                    if int(entry.get("page") or 0) in span_pages
                }
                found: list[tuple[int, int, bool, int]] = []
                unsure: list[tuple[int, int, bool]] = []
                for page in adopted:
                    for near, at_end in ((page - 1, True), (page + 1, False)):
                        if near not in blocks_of or near in adopted:
                            continue
                        blocks, reread = blocks_of[near], blocks_of.get(page) or []
                        count = overlapping_blocks(blocks, reread, at_end=at_end)
                        if not count and not seems_overlapping(blocks, reread, "", at_end=at_end):
                            continue
                        source = "".join(merger._source_page_texts(near, 1))
                        foreign = False
                        if count:
                            piece = blocks[-count:] if at_end else blocks[:count]
                            rest = blocks[:-count] if at_end else blocks[count:]
                            foreign = not owns_any(piece, rest, source)
                            if (
                                foreign and is_misplaced(
                                    piece, rest, source, reread,
                                    "".join(merger._source_page_texts(page, 1)),
                                )
                                and _piece_is_foreign(
                                    source_pdf, near, [blocks_to_raw(rest)], blocks_to_raw(piece),
                                    cancel.is_set,
                                )
                            ):
                                found.append((near, page, at_end, count))
                                continue
                        if foreign or seems_overlapping(blocks, reread, source, at_end=at_end):
                            unsure.append((near, page, at_end))
                changed: list[int] = []
                for near, page, at_end, count in found:
                    if merger.drop_edge_blocks(near, count, at_end=at_end):
                        changed.append(near)
                        merger.notices.append(
                            f"{near}페이지: {'끝' if at_end else '처음'}에 붙어 있던 {page}페이지의 "
                            f"본문을 지웠습니다 — 다시 읽은 {page}페이지에 그대로 있습니다"
                        )
                    else:
                        unsure.append((near, page, at_end))
                for near, page, at_end in sorted(unsure):
                    merger.warnings.append(
                        f"{near}페이지: {'끝' if at_end else '처음'}부분에 {page}페이지의 본문이 "
                        "겹쳐 있는 것 같습니다 — 확실하지 않아 지우지 않았으니 원본을 확인하세요"
                    )
                if changed:
                    sink.rewind_to(min(changed), "이웃 쪽과 겹친 본문 정리")
                    refill(min(changed))

            def _repair_low_fidelity_pages(
                start_page: int, chunk_pages: list[Path], work_dir: Path,
            ) -> None:
                """청크 병합 직후, 원본 텍스트 레이어와 대조해 열화 페이지만 재처리.

                멀티페이지 추론은 처리량을 위해 8쪽을 한 컨텍스트에 넣는데, v1 모델은
                sliding_window=128의 12층 MoE라 그 범위에 걸친 구조 기록을 유지할
                수단이 없었다. v1 실측(46쪽 논문): p34·p39가 프로덕션에서 **0자**,
                p38이 0.409였는데 **같은 페이지를 단독 실행하면 0.945/0.972/0.971**이다.
                해상도 문제가 아니다(타일 모드는 +0.01~0.02) — 청크에서 빼내는 것이 번다.

                born-digital PDF에서는 PyMuPDF 텍스트 레이어가 공짜 정답이므로,
                열화를 정확히 탐지할 수 있다. 정답이 없는 페이지(스캔)는 결과가 비었거나 원본
                이미지의 글자 줄이 많이 빠졌을 때만 다시 읽는다. 재시도 결과가 **실제로 더
                나을 때만** 채택하므로 오탐의 대가는 정확성이 아니라 시간이다.
                """
                threshold = settings.ocr_fidelity_threshold
                if threshold <= 0 or single_pages:
                    return
                if cancel.is_set():
                    # 취소된 잡은 평가·되감기·예산 경고를 하지 않는다(헛된 MuPDF 분석과
                    # 오해를 부르는 '충실도 미달' 경고를 남기지 않게)
                    return
                # 게이트가 원리상 도움이 될 수 없는 엔진은 건너뛴다.
                #  · 텍스트 bbox를 안 주는 엔진(figure_only/none)은 블록 내용이 비어
                #    전 페이지가 0.00으로 나온다 — 전량 오탐이다.
                #  · 이미 페이지 단위로 도는 엔진은 재처리가 **같은 호출**이라 개선 여지가
                #    없다(중복 추론만 늘린다).
                #  · 같은 입력에 항상 같은 결과를 내는 어댑터는 건너뛴다.
                if caps.layout_capability != "full":
                    return
                if not caps.supports_multi_page or (caps.preferred_chunk_size or 0) == 1:
                    return
                if engine.deterministic_rerun:
                    return
                source_pdf = job.dir / "source.pdf"
                if not source_pdf.is_file():
                    return
                span_pages = range(start_page, start_page + len(chunk_pages))
                layout = [
                    lp for lp in merger.layout_pages
                    if int(lp.get("page") or 0) in span_pages
                ]
                if not layout:
                    return
                blocks_of = {int(lp["page"]): lp.get("blocks") or [] for lp in layout}

                def _check(r: PageFidelity, blocks: list, markdown: str) -> _PageCheck:
                    if r.measurable or r.timed_out:
                        return _PageCheck(r)
                    if cancel.is_set():
                        raise JobCanceled()
                    ink = ink_coverage(chunk_pages[r.page - start_page], blocks)
                    return _PageCheck(
                        r, ink, blank=ink is not None and ink.has_ink and not markdown.strip(),
                    )

                scored = {
                    r.page: _check(r, blocks_of[r.page], merger.pages_md[r.page - 1])
                    for r in evaluate_layout_pages(
                        source_pdf, layout, should_cancel=cancel.is_set
                    )
                }
                moved = _restore_page_order(
                    start_page, chunk_pages, work_dir, layout, scored, _check
                )
                gate.scanned.extend(pno for pno, c in scored.items() if c.fidelity.scanned)
                skipped_checks = sorted(pno for pno, c in scored.items() if c.fidelity.timed_out)
                if skipped_checks:
                    # 분석이 PDF 워커의 시간 상한을 넘은 페이지 — 판정하지 않았을 뿐 결과는
                    # 그대로다. 그 페이지가 열화돼도 게이트가 못 잡았다는 사실은 남긴다.
                    merger.notices.append(
                        f"{', '.join(map(str, skipped_checks))}페이지: 충실도 분석이 시간 상한을 "
                        "넘어 이 페이지의 충실도 검사를 건너뛰었습니다 (PDF_PAGE_TIMEOUT_S)"
                    )
                degraded = []
                for pno, check in sorted(scored.items()):
                    if not check.degraded(threshold):
                        continue
                    if gate.skips(check):
                        gate.after_breaker[pno] = check
                    else:
                        degraded.append(pno)
                if len(degraded) > retry_budget[0]:
                    # 예산은 통째로 유실된 페이지 → 점수가 낮은 페이지 순으로 쓴다(앞쪽
                    # 페이지의 경미한 오탐이 뒤쪽의 진짜 유실을 밀어내지 않게).
                    # 상한에 걸려 버리는 페이지를 조용히 넘기지 않는다 — 그러면
                    # "전부 검사했다"로 읽히지만 실제로는 손대지 못한 페이지가 남는다.
                    ranked = sorted(
                        degraded, key=lambda pno: (not scored[pno].lost, scored[pno].value, pno)
                    )
                    gate.over_budget.update(
                        (pno, scored[pno]) for pno in ranked[max(0, retry_budget[0]):]
                    )
                    degraded = sorted(ranked[: max(0, retry_budget[0])])
                if not degraded and not moved:
                    return
                first = min(degraded + moved)

                # 라이브 뷰는 페이지 단위로만 되감을 수 있다. 첫 열화 페이지까지
                # 물린 뒤, 그 뒤 정상 페이지는 병합된 마크다운으로 다시 내보낸다.
                sink.rewind_to(
                    first, "충실도 게이트 — 열화 페이지 재처리" if degraded else "페이지 순서 정정"
                )
                end_page = start_page + len(chunk_pages)

                def _refill(from_page: int) -> None:
                    """되감은 구간 중 아직 못 채운 페이지를 병합본으로 복원한다."""
                    for rest in range(from_page, end_page):
                        sink.emit_page(rest, _relive_text(rest))

                def _cancel_retry(pno: int, page_dir: Path) -> None:
                    """재처리 도중 취소 — 판정·채택·경고 없이 원래 결과로 되돌리고 끝낸다.

                    MLX는 취소되면 그때까지의 부분 출력을 정상 반환한다(torch·SGLang은
                    JobCanceled). 그것을 판정하면 취소된 잡에 '개선되지 않음' 품질 경고가 영구히
                    남고, 점수가 오르면 잘린 단독 결과가 채택될 수도 있었다(감사 pipeline-5)."""
                    shutil.rmtree(page_dir, ignore_errors=True)
                    sink.rewind_to(pno, "취소 — 재처리 중단")
                    sink.emit_page(pno, _relive_text(pno))
                    _refill(pno + 1)
                    raise JobCanceled()

                adopted: list[int] = []
                for pno in range(first, end_page):
                    if cancel.is_set():
                        # 되감아 놓고 그냥 끝내면 라이브 뷰에서 그 뒤 페이지가 사라진다.
                        _refill(pno)
                        raise JobCanceled()
                    if pno in degraded and gate.skips(scored[pno]):
                        gate.after_breaker[pno] = scored[pno]
                        degraded.remove(pno)
                    if pno not in degraded:
                        sink.emit_page(pno, _relive_text(pno))
                        continue
                    retry_budget[0] -= 1
                    before = scored[pno]
                    tally = gate.tally(before)
                    page_dir = work_dir / "fidelity" / f"page_{pno:04d}"
                    shutil.rmtree(page_dir, ignore_errors=True)
                    accepted = False
                    note = ""
                    # 결과가 품질 문제가 아닌가(채택·측정 한계) — 참고로, 아니면 경고로 남긴다
                    informational = False

                    def _retry_page(pno: int = pno, page_dir: Path = page_dir) -> str:
                        sink.set_chunk(pno, expect_markers=False)
                        return engine.run_single(
                            chunk_pages[pno - start_page], page_dir, sink, cancel
                        )

                    def _discard_retry(pno: int = pno, page_dir: Path = page_dir) -> None:
                        shutil.rmtree(page_dir, ignore_errors=True)
                        sink.rewind_to(pno, "모델 서비스 중단")

                    try:
                        page_md = _call_engine(_retry_page, f"{pno}페이지", _discard_retry)
                        if cancel.is_set():
                            raise JobCanceled()
                    except JobCanceled:
                        _cancel_retry(pno, page_dir)
                    except _JobStopped as stopped:
                        # 이 청크는 이미 병합됐다. 결과를 그대로 두고 게이트만 끝낸다 — 남은
                        # 청크가 있으면 그 첫 요청이 잡을 끝내고, 없으면 잡은 정상 완료다.
                        gate.cut_short = True
                        shutil.rmtree(page_dir, ignore_errors=True)
                        sink.rewind_to(pno, "재처리 중단")
                        _refill(pno)
                        left = [str(p) for p in degraded if p >= pno]
                        broken = storage_error(stopped)
                        why = _storage_reason(broken) if broken else "모델 서비스가 중단돼"
                        merger.warnings.append(
                            f"{', '.join(left)}페이지: 충실도 미달이지만 {why} "
                            "다시 읽지 못했습니다 — 원래 결과 유지"
                        )
                        if broken is None:
                            _clear_overlaps(adopted, span_pages, _refill)
                        return
                    except Exception as retry_error:  # noqa: BLE001 — 페이지 격리
                        if cancel.is_set():
                            _cancel_retry(pno, page_dir)
                        tally.failed += 1
                        note = (
                            f"재처리 실패({retry_error.__class__.__name__}) — 원래 결과 유지"
                        )
                        logger.warning(
                            "%d페이지 충실도 재처리 실패: %s", pno, retry_error
                        )
                    else:
                        after = None
                        try:
                            result = _retry_fidelity(source_pdf, page_dir, pno, cancel.is_set)
                            if result is not None:
                                after = _PageCheck(result) if before.measured else _check(
                                    # 처음과 같은 잣대(이미지의 글자 줄)로 비교한다
                                    replace(result, score=None, timed_out=False),
                                    parse_page_blocks(_retry_raw(page_dir) or ""), page_md,
                                )
                        except JobCanceled:
                            _cancel_retry(pno, page_dir)
                        except Exception as error:  # noqa: BLE001 — 판정 못 한 결과는 쓰지 않는다
                            logger.warning(
                                "%d페이지 재처리 결과를 판정하지 못함 (%s)",
                                pno, _error_summary(error),
                            )
                        if after is not None and (after.measured or not before.measured):
                            tally.scored += 1
                        if before.improved_by(after):
                            sink.finish_chunk()
                            merger.replace_page(
                                pno,
                                ChunkResult(page_dir, pno, 1, page_md, single=True),
                            )
                            accepted = True
                            adopted.append(pno)
                            tally.accepted += 1
                            # 열화를 고쳤으면 남은 품질 문제가 없다
                            informational = before.measured or not after.missing_lines
                            if before.measured:
                                note = (
                                    f"충실도 {before.value:.2f} → {after.value:.2f}로 "
                                    "개선되어 단독 재처리 결과를 채택"
                                )
                            elif not informational:
                                note = (
                                    "단독 재처리 결과로 바꿨지만 원본 이미지의 글자 줄 약 "
                                    f"{1 - after.ink.covered:.0%}가 여전히 결과에 없습니다 — 원본을 확인하세요"
                                )
                            elif before.lost:
                                was = "비어 있던" if before.blank else "본문이 거의 없던"
                                note = f"{was} 결과가 개선되어 단독 재처리 결과를 채택"
                            else:
                                note = (
                                    "원본 이미지의 글자 줄이 결과에 들어간 비율이 "
                                    f"{before.ink.covered:.0%} → {after.ink.covered:.0%}로 "
                                    "개선되어 단독 재처리 결과를 채택"
                                )
                        elif not before.measured:
                            if before.blank:
                                note = ""  # 빈 페이지는 병합기가 잡 끝에서 경고한다
                            elif before.missing_lines:
                                note = (
                                    f"원본 이미지의 글자 줄 약 {1 - before.ink.covered:.0%}가 결과에 "
                                    "없습니다 — 다시 읽어도 개선되지 않아 원래 결과 유지. 원본을 확인하세요"
                                )
                            else:
                                informational = True
                                note = (
                                    "숨은 글자 레이어에 비해 본문이 거의 없어 다시 읽었지만 달라지지 "
                                    "않아 원래 결과 유지"
                                )
                        elif (
                            after is not None
                            and after.measured
                            and abs(after.value - before.value) <= _FIDELITY_SAME_SCORE
                            and not before.lost
                        ):
                            # 단독 추론이 같은 전사를 다시 냈다 — 페이지가 아니라 지표의
                            # 한계다(수식·목차 표기 차이 등). 품질 문제로 읽히지 않게 참고로.
                            # (통째로 유실된 페이지가 또 비면 그건 진짜 실패다)
                            informational = True
                            tally.same += 1
                            note = (
                                f"충실도 {before.value:.2f} → {after.value:.2f} — 측정 "
                                "한계로 판단해 원래 결과 유지"
                            )
                        else:
                            got = (
                                f"{after.value:.2f}"
                                if after is not None and after.measured
                                else "판정 불가"
                            )
                            note = (
                                f"충실도 {before.value:.2f} → {got} — 개선되지 않아 "
                                "원래 결과 유지"
                            )
                    if not accepted:
                        shutil.rmtree(page_dir, ignore_errors=True)
                        sink.rewind_to(pno, "재처리 결과 미채택")
                        sink.emit_page(pno, _relive_text(pno))
                    if note:
                        target = merger.notices if informational else merger.warnings
                        target.append(f"{pno}페이지: {note}")
                    logger.info("%d페이지 충실도 게이트: %s", pno, note or "여전히 빈 결과")
                    if (
                        not tally.tripped
                        and tally.accepted == 0
                        and tally.scored >= _GATE_BREAKER_ATTEMPTS
                    ):
                        tally.tripped = True
                        # 지표가 이 문서를 재지 못한다는 판단 — 페이지 품질 문제가 아니다.
                        # (재처리 뒤에도 개선되지 않은 페이지는 위에서 각각 경고로 남았다)
                        limit = "측정 한계로 판단 — " if before.measured else ""
                        merger.notices.append(
                            f"충실도 게이트: 단독 재처리 {tally.scored}회가 모두 "
                            "개선되지 않아 이 문서에서는 부분 열화 페이지 재처리를 멈춥니다 "
                            f"({limit}통째로 유실된 페이지만 계속 재처리)"
                        )
                _clear_overlaps(adopted, span_pages, _refill)

            def _gate(gate_start: int, gate_pages: list[Path]) -> None:
                """충실도 게이트 — **선택적 개선**이다. 여기서 난 IO 오류가 이미 완주한
                청크를 error로 만들면 안 된다. 취소만 그대로 전파한다."""
                try:
                    _repair_low_fidelity_pages(gate_start, gate_pages, work_dir)
                except JobCanceled:
                    raise
                except Exception as gate_error:  # noqa: BLE001 — 게이트 단위 격리
                    if storage_error(gate_error) is not None:
                        raise  # 페이지를 갈아끼우다 끊겼다 — 남은 청크도 쓸 수 없다
                    logger.warning(
                        "충실도 게이트 실패 (%s) — 원래 결과를 유지하고 계속",
                        _error_summary(gate_error),
                    )
                    merger.warnings.append(
                        f"{_page_span(gate_start, len(gate_pages))}: 충실도 게이트가 "
                        f"실패해 건너뛰었습니다 ({gate_error.__class__.__name__})"
                    )

            def _recover_chunk_per_page(chunk_error: Exception) -> tuple[bool, Exception]:
                """multi 청크의 실패를 페이지 단위로 격리한다.

                순서는 페이지별 single(1회 재시도) → 영역 재처리(반복 생성만) → 플레이스홀더다.
                반복·출력 상한(RepetitiveOutputError)뿐 아니라 일반 예외(8쪽 prefill OOM,
                벤더가 특정 페이지에서 내는 예외)도 이 길로 온다 — 예전에는 재시도까지
                실패하면 청크 전 페이지가 플레이스홀더가 됐다. 출력 상한이나 반복으로 끊긴 청크는 끝까지
                생성된 앞 페이지를 그대로 살리고 끊긴 페이지부터만 다시 처리한다.
                """
                if cancel.is_set():
                    raise JobCanceled()
                span = _page_span(start_page, len(chunk))
                segments = _truncated_segments(chunk_error)
                # 살릴 앞부분은 세그먼트 수만으로 정하지 않는다 — 잘리기 전에 모델이 페이지를
                # 쪼개거나 건너뛰었으면 앞 페이지가 밀리고 잘린 페이지 직전 본문이 사라진다.
                # 모델 마커로 페이지를 나누는 엔진이면 원본 텍스트 레이어와 대조해 확인한다.
                if not segments:
                    prefix = CompletedPrefix()
                elif isinstance(chunk_error, OutputLimitError) or not caps.supports_multi_page:
                    prefix = merger.completed_prefix(
                        start_page, len(chunk), segments, verify=caps.supports_multi_page,
                    )
                else:
                    # 반복에 빠진 출력은 마커도 믿기 어렵다 — 원본으로 확인된 쪽만 남기고, 대조할
                    # 텍스트 레이어가 없으면(스캔본) 청크 전체를 다시 읽는다.
                    found = merger._match_source(start_page, len(chunk), segments)
                    confirmed = _confirmed_pages(found[0]) if found else 0
                    prefix = CompletedPrefix(confirmed, tuple(segments[:confirmed]))
                keep = prefix.pages
                # 닿은 상한의 이름(엔진 계약)
                limit = chunk_error.limit_label if isinstance(chunk_error, OutputLimitError) else ""
                if isinstance(chunk_error, OutputLimitError):
                    head = f"{limit} 도달로 출력이 잘려 페이지별 재처리"
                    if keep:
                        head += f"(끝까지 생성된 앞 {keep}쪽은 유지)"
                elif isinstance(chunk_error, RepetitiveOutputError):
                    head = "반복/출력 상한 감지로 페이지별 재처리"
                    if keep:
                        head += f"(끝까지 생성된 앞 {keep}쪽은 유지)"
                else:
                    head = f"청크 변환 실패로 페이지별 재처리 ({chunk_error.__class__.__name__})"
                logger.warning("%s: %s — %s", span, head, str(chunk_error)[:200])
                # 재처리 경위는 참고다 — 페이지별 single이 성공하면 내용·품질 손실이 없다.
                # 그래도 살리지 못한 페이지는 아래에서 페이지마다 플레이스홀더 경고로
                # 따로 남는다.
                merger.notices.append(f"{span}: {head} ({str(chunk_error)[:200]})")

                if keep:
                    # 잘린 페이지·시작 못 한 페이지의 산출물만 지우고 앞 페이지는 병합한다
                    # (산출물 이름은 모델 세그먼트 번호를 따른다 — 남길 세그먼트 수로 자른다).
                    keep_leading_pages(work_dir, len(prefix.segments))
                    reason = (
                        f"{limit} 도달 — 잘린 페이지부터 재처리" if limit
                        else "반복/출력 상한 감지 — 멈춘 페이지부터 재처리"
                    )
                    if prefix.alignment is None:
                        sink.rewind_to(start_page + keep, reason)
                    else:
                        # 라이브 스트림의 세그먼트는 모델 마커를 따라 물리 페이지와 어긋나 있다
                        # — 청크 시작부터 물리고 병합한 앞 페이지를 제자리에 다시 내보낸다.
                        sink.rewind_to(start_page, reason)
                    merger.add_chunk(ChunkResult(
                        work_dir, start_page, keep, prefix.markdown, alignment=prefix.alignment,
                    ))
                    if prefix.alignment is not None:
                        for page_number in range(start_page, start_page + keep):
                            sink.emit_page(page_number, _relive_text(page_number))
                    _gate(start_page, chunk[:keep])
                else:
                    # multi와 single은 이미지/레이아웃 파일명 규약이 다르다. 부분 multi
                    # 결과를 병합하지 않도록 제거하고 페이지마다 독립 디렉터리를 쓴다.
                    shutil.rmtree(work_dir, ignore_errors=True)
                    # 라이브 스트림도 청크 시작으로 되돌린다 — 폐기한 multi 출력이
                    # 남으면 재처리분과 중복되고(박스 2배), 상한에서 잘린 <table>이
                    # 뒤 내용을 통째로 삼킨 미리보기가 그대로 굳는다.
                    sink.rewind_to(start_page, f"{_failure_reason(chunk_error)} — 페이지별 재처리")
                failed_pages = 0
                last_error: Exception = chunk_error
                for local_page, image_path in enumerate(chunk):
                    if local_page < keep:
                        continue
                    if cancel.is_set():
                        raise JobCanceled()
                    global_page = start_page + local_page
                    page_dir = work_dir / "fallback" / f"page_{local_page:02d}"

                    def _run_page() -> str:
                        sink.set_chunk(global_page, expect_markers=False)
                        return engine.run_single(image_path, page_dir, sink, cancel)

                    try:
                        page_md = _run_with_retry(
                            _run_page,
                            f"{global_page}페이지 fallback OCR",
                            span=f"{global_page}페이지",
                            reset_output=lambda directory=page_dir: shutil.rmtree(
                                directory, ignore_errors=True
                            ),
                            rewind_page=global_page,
                        )
                    except (JobCanceled, _JobStopped):
                        raise
                    except Exception as page_error:  # noqa: BLE001 — 페이지 단위 격리
                        last_error = _detach(page_error)
                        if cancel.is_set():
                            raise JobCanceled()
                        shutil.rmtree(page_dir, ignore_errors=True)
                        sink.rewind_to(global_page, "페이지 변환 실패")
                        # 자리표시자 전에 반복 생성 페이지는 영역 단위로 한 번 더 읽는다
                        rescued, detail = _try_region_rescue(
                            global_page, image_path, page_dir, page_error
                        )
                        if not rescued:
                            failed_pages += 1
                            _add_failed_chunk(
                                merger, page_dir, global_page, 1, True, page_error, sink,
                                detail=detail,
                            )
                    else:
                        if cancel.is_set():
                            # MLX는 취소돼도 그때까지의 부분 출력을 정상 반환한다(torch·SGLang은
                            # JobCanceled) — 메인 경로처럼 생성된 부분까지만 병합하고 잘린 페이지임을
                            # 경고로 남긴 뒤 끝낸다.
                            # 그냥 병합하면 잘린 페이지가 정상 페이지처럼 굳는다(감사 pipeline-5).
                            sink.flush()
                            merger.add_chunk(
                                ChunkResult(page_dir, global_page, 1, page_md, single=True),
                                warn=False,
                            )
                            merger.warnings.append(
                                f"{global_page}페이지: 취소로 중단된 페이지 — 생성된 부분까지만 "
                                "병합했습니다"
                            )
                            raise JobCanceled()
                        # 토큰을 흘리지 않는 엔진에서도 세그먼트가 빠지지 않게
                        sink.finish_chunk()
                        merger.add_chunk(
                            ChunkResult(page_dir, global_page, 1, page_md, single=True)
                        )
                # 청크가 '전부 실패'인지는 페이지별로 다시 처리한 페이지만 본다 — 살린
                # 앞 페이지가 있으면 부분 성공이다.
                return keep == 0 and failed_pages == len(chunk), last_error

            def _recover_single_page_chunk(page_error: Exception) -> bool:
                """실패한 페이지를 제자리에 플레이스홀더로 남긴다 — PDF의 글자로 대신하지 않는다.

                반복 생성 페이지는 자리표시자 전에 영역 단위로 한 번 더 읽는다(살리면 True)."""
                if cancel.is_set():
                    raise JobCanceled()
                shutil.rmtree(work_dir, ignore_errors=True)
                sink.rewind_to(start_page, f"{_failure_reason(page_error)} — 페이지 변환 실패")
                detail = ""
                if len(chunk) == 1:
                    rescued, detail = _try_region_rescue(start_page, chunk[0], work_dir, page_error)
                    if rescued:
                        return True
                logger.warning(
                    "청크 %d/%d 최종 실패 (%s) — 플레이스홀더로 보정 후 계속",
                    ci + 1, total_chunks, _error_summary(page_error),
                )
                _add_failed_chunk(
                    merger, work_dir, start_page, len(chunk), single_pages,
                    page_error, sink, detail=detail,
                )
                return False

            # 청크 단위 격리: 한 청크가 죽어도(OOM·벤더 예외 등) 잡 전체를 죽이지
            # 않는다 — 캐시 해제 후 1회 재시도, 그래도 실패하면 페이지 단위로 격리해
            # 복구하고 계속. 취소(JobCanceled)는 절대 삼키지 않고 그대로 전파.
            # 재시도는 엔진 실행만 감싼다 — add_chunk는 비멱등(pages_md 확장)이라
            # 재시도에 포함하면 병합 도중 실패 시 페이지가 중복 병합될 수 있다.
            md: str | None = None
            try:
                md = _run_with_retry(
                    _run_engine,
                    f"청크 {ci + 1}/{total_chunks}",
                    span=_page_span(start_page, len(chunk)),
                    reset_output=lambda: shutil.rmtree(work_dir, ignore_errors=True),
                    rewind_page=start_page,
                    num_pages=len(chunk),
                    # 여러 쪽을 한 문맥으로 읽지 못하는 엔진의 여러 쪽 청크는
                    # 청크를 통째로 다시 보내지 않는다 — 실패한 한 쪽 때문에 정상 페이지까지
                    # GPU에서 다시 추론하게 된다. 곧바로 페이지별 처리로 내린다.
                    retry=caps.supports_multi_page or len(chunk) <= 1,
                )
            except (JobCanceled, _JobStopped):
                raise
            except Exception as chunk_error:  # noqa: BLE001 — 청크 단위 격리
                # 복구(페이지별 single·영역 재처리) 전에 실패 시도의 프레임을 놓고 캐시를
                # 반환한다 — 예외를 쥔 채 단독 재처리를 돌리면 traceback이 붙잡은 8쪽 시도의
                # KV·활성화가 살아 있어 '1쪽씩이면 통과'해야 할 OOM이 그대로 재발한다.
                # (_detach는 클래스·메시지·partial_output·limit_label을 그대로 둔다)
                _detach(chunk_error)
                gc.collect()
                _empty_device_cache()
                if single_pages or (
                    len(chunk) == 1 and not isinstance(chunk_error, RepetitiveOutputError)
                ):
                    # 다시 나눌 페이지가 없다(반복 생성은 multi 모드면 아래 single 재처리)
                    if not _recover_single_page_chunk(chunk_error):
                        failed_chunks += 1
                        last_chunk_error = _detach(chunk_error)
                else:
                    all_failed, last_error = _recover_chunk_per_page(chunk_error)
                    if all_failed:
                        failed_chunks += 1
                        last_chunk_error = _detach(last_error)
            # 엔진이 남긴 정화/절단 경고를 잡 warnings로 승격 — 내용이 빠졌는데
            # 조용히 done이 되지 않게 한다 (엔진의 상자 폐기·상한 절단 등).
            # 페이지 범위는 여기서 붙인다 (엔진은 전역 번호를 모른다).
            span = _page_span(start_page, len(chunk))
            for warning in engine.drain_warnings():
                if len(merger.warnings) < _MAX_JOB_WARNINGS:
                    merger.warnings.append(f"{span}: {warning}")
                elif len(merger.warnings) == _MAX_JOB_WARNINGS:
                    merger.warnings.append(
                        f"경고가 {_MAX_JOB_WARNINGS}건을 넘어 이후 항목은 생략됩니다 "
                        "(서버 로그에서 전체 확인)"
                    )
                    logger.warning("잡 %s: 경고 상한 도달 — 이후 경고는 로그에만 남습니다", job.id)
                else:
                    logger.warning("잡 %s 경고(생략됨): %s: %s", job.id, span, warning)
            for notice in engine.drain_notices():
                if len(merger.notices) < _MAX_JOB_NOTICES:
                    merger.notices.append(f"{span}: {notice}")
                else:
                    logger.info("잡 %s 참고(생략됨): %s: %s", job.id, span, notice)
            if md is not None and cancel.is_set() and rereads:
                raise JobCanceled()  # 끝까지 읽지 못했다 — 자리표시자를 그대로 둔다
            if md is not None and cancel.is_set():
                # MLX는 취소돼도 그때까지의 부분 출력을 정상 반환한다(torch·SGLang은 JobCanceled).
                # 그 부분까지만 병합하고 곧바로 끝낸다 — 모자란 마커를 채우면(finish_chunk) 진행률이
                # 실제(2~3쪽)와 달리 청크 끝으로 뛰고, 마커 보정·충실도 게이트는 '모델이
                # 페이지를 놓쳤다'·'재처리 예산 부족' 같은 엉뚱한 품질 경고를 영구히 남긴다.
                sink.flush()
                merger.add_chunk(
                    ChunkResult(work_dir, start_page,
                                1 if single_pages else len(chunk),
                                md, single=single_pages),
                    warn=False,
                )
                merger.warnings.append(
                    f"{_page_span(start_page, len(chunk))}: 취소로 중단된 청크 — "
                    "생성된 부분까지만 병합했습니다"
                )
                raise JobCanceled()
            if md is not None:
                # 모델이 마커를 덜 냈으면 채워 세그먼트 수를 페이지 수에 맞춘다
                sink.finish_chunk()
                # 병합은 엔진 성공 시 1회만 — 병합 실패는 잡 레벨 IO 오류로 취급한다.
                merger.add_chunk(
                    ChunkResult(work_dir, start_page,
                                1 if single_pages else len(chunk),
                                md, single=single_pages)
                )
                _gate(start_page, chunk)
            sink.flush()
            shown_pages = start_page + len(chunk) - 1
            if not rereads:
                job.failed_pages = sorted(merger.failed_pages)
            # 취소돼도 이 청크의 부분 출력까지는 병합 후에 중단한다
            if cancel.is_set():
                raise JobCanceled()

            if not rereads and not merger.failed_pages and not gate.cut_short:
                # 자리표시자나 검사를 못 끝낸 청크부터는 다시 시도할 때 처음부터 읽는다
                rerun.save_checkpoint(merger, identity, {
                    "chunks": ci + 1, "gate": asdict(gate),
                    "retry_budget": retry_budget[0], "rescue_budget": rescue_budget[0],
                })
            # 단조 가드 — 마커 과잉 생성으로 sink가 선행시킨 진행률을 되돌리지 않는다
            job.progress["current_page"] = max(
                job.progress.get("current_page", 0), shown_pages
            )
            store.save_progress(job)
            broker.publish_progress(job)

        # 전 청크 실패면 부분 성공이 없으므로 기존대로 잡 오류로 마감
        if not rereads and failed_chunks and failed_chunks == total_chunks:
            raise EngineError(
                f"모든 청크({total_chunks}개) 변환에 실패했습니다: {last_chunk_error}"
            ) from last_chunk_error

        job.progress["phase"] = "merge"
        broker.publish_progress(job)
        if rereads:
            if cancel.is_set() or job.delete_requested:
                raise JobCanceled()
            model = " · ".join(filter(None, (engine.name, start_caps.model_id)))
            if merger.replaced and model != " · ".join(filter(None, (job.engine, job.model_id))):
                merger.notices.append(
                    f"{_page_ranges(sorted(merger.replaced))}: 지금 설정된 모델({model})로 다시 읽었습니다"
                )
            ended, reason = _finish_reread(job, store, merger, "done", "")
            if ended != "done":
                broker.publish(job.id, "error", {"message": reason})
                return
        else:
            gate.report(merger)
            merger.finalize()
            if cancel.is_set() or job.delete_requested:
                raise JobCanceled()
            store.finish(job, "done")
            rerun.forget_checkpoint(job.dir)
        broker.publish(
            job.id,
            "done",
            {
                "markdown_url": f"/api/jobs/{job.id}/markdown",
                "archive_url": f"/api/jobs/{job.id}/archive",
                "original_archive_url": f"/api/jobs/{job.id}/archive?scope=original",
            },
        )
        logger.info("잡 완료: %s (%d페이지)", job.id, total)

    except JobCanceled:
        sink.flush()
        # 취소·오류로 끝나도 그때까지 쌓인 경고(플레이스홀더·재처리 등)는
        # 남긴다 — 부분 결과는 보존되는데 왜 그런지가 사라지면
        # 사용자는 정상 변환된 부분과 구분할 수 없다.
        message = "사용자에 의해 취소되었습니다"
        if rereads:
            ended, reason = _finish_reread(job, store, merger, "canceled", message)
        else:
            if merger is not None:
                gate.report(merger)
                job.failed_pages = sorted(merger.failed_pages)
            try:
                ended, reason = store.finish(job, "canceled", message)
            except OSError as exc:
                ended, reason = store.finish(job, "error", str(exc))
        if not job.delete_requested:
            broker.publish(job.id, "error", {"message": reason, "canceled": ended == "canceled"})
        logger.info("잡 취소: %s", job.id)
    except Exception as e:  # noqa: BLE001 — 잡 단위 격리
        sink.flush()
        logger.exception("잡 실패: %s", job.id)
        message = str(e) or e.__class__.__name__
        broken = storage_error(e)
        if rereads:
            if broken is not None:
                message = f"{_storage_reason(broken)} 변환을 중단했습니다"
                shutil.rmtree(job.dir / "work", ignore_errors=True)
            _, reason = _finish_reread(job, store, merger, "error", message[:2000])
        else:
            if broken is not None:
                message = _stop_on_storage_error(job.dir, merger, broken, settings.page_separator)
            if merger is not None:
                gate.report(merger)
                job.failed_pages = sorted(merger.failed_pages)
            _, reason = store.finish(job, "error", message[:2000])
        broker.publish(job.id, "error", {"message": reason})
    finally:
        if job.delete_requested:
            store.delete_dir(job)
        else:
            # 터미널 상태(done/error/canceled) 마감 시 work/ 정리 — 필요 산출물
            # (images/·layout/·result.md·layout.json)은 add_chunk 시점에 이미 잡
            # 루트로 이동/기록됐고, work/에는 boxes.json·raw_pages.json·실패 청크
            # 잔여물만 남아 잡마다 무한 축적된다.
            shutil.rmtree(job.dir / "work", ignore_errors=True)
