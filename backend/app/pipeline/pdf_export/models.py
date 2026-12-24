"""조판 계획·원문 span을 나르는 값 객체.

PyMuPDF Rect는 fitz를 지연 로드하는 모듈 계약 때문에 `object`로 둔다.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class _TextPaint:
    """글자를 칠하는 색(sRGB 0–1)과 불투명도."""

    color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    opacity: float = 1.0


@dataclass(frozen=True)
class _TextFitPlan:
    """리댁션 전에 검증을 끝낸 텍스트 삽입 계획.

    rect는 PyMuPDF Rect지만 이 모듈은 fitz를 quiet_fitz()로 지연 로드하므로
    구체 타입을 주석에 고정하지 않는다.
    """

    rect: object
    fontsize: float
    expanded: bool = False
    align: int = 0
    bold: bool = False
    lineheight: float | None = None
    origin: tuple[float, float] | None = None
    ink_rect: object | None = None
    first_origin: tuple[float, float] | None = None
    rich_runs: tuple[tuple[float, float, str, bool], ...] = ()


@dataclass(frozen=True)
class _Replacement:
    plan: _TextFitPlan
    text: str
    kind: str = "text"
    redact_rect: object | None = None
    fontname: str = "korea"
    fontfile: str | None = None
    source_rect: object | None = None
    block_index: int = -1
    bold_prefix: tuple[str, str] | None = None
    redact_rects: tuple[object, ...] = ()
    # 원문 글자의 색. 보이는 원문 글자가 없으면(스캔 픽셀 등) None — 검정으로 찍는다.
    paint: _TextPaint | None = None


@dataclass(frozen=True)
class _FlowCandidate:
    """한 페이지에서 원자적으로 재배치할 수 있는 번역 텍스트 블록."""

    block_index: int
    block_type: str
    text: str
    rect: object
    base_pt: float
    fontname: str
    fontfile: str | None
    align: int
    bold: bool
    lineheights: tuple[float | None, ...]
    redact_rects: tuple[object, ...]
    source_rect: object
    bold_prefix: tuple[str, str] | None = None
    # 가로로 나란히 놓였던 셀이 OCR 줄바꿈으로 평탄화된 블록을 원문의 시각 줄
    # 수로 되접은 대안 텍스트. 원래 조판이 실패할 때만 쓰며 평탄화가 아니면 None.
    reflow_text: str | None = None
    # 원문 줄·열 좌표에 그대로 조판할 수 있는 세그먼트. 리플로우까지 실패했을
    # 때 줄 단위 부분 회수에 쓴다(전부-아니면-전무를 피하는 마지막 단계).
    listing_segments: tuple[_LineSegment, ...] = ()
    # 번역이 바뀐 OCR 줄 중 원문 시각 줄에 정렬되지 않아 세그먼트가 되지 못한 줄 수.
    # 줄 단위로 조판하면 그 줄의 원문은 그대로 남으므로 보존 사유로 세어야 한다.
    listing_dropped: int = 0
    paint: _TextPaint | None = None


@dataclass(frozen=True)
class _LineSegment:
    """원문 시각 줄 안에서 OCR 논리 줄 하나가 차지하던 가로 구간.

    의사코드 리스팅과 가로 평탄화된 표에서 "몇 번째 줄의 어느 열"이 곧 의미다.
    번역문을 한 상자에 흘려 넣으면 그 구조가 사라지므로 세그먼트 단위로 원문
    좌표에 그대로 조판한다. `x1`은 같은 줄 다음 세그먼트가 시작하는 x(마지막
    세그먼트는 블록 우변)이며, `band`는 원문이 이미 점유하던 세로 띠다.
    """

    text: str
    original: str
    spans: tuple[_SourceSpan, ...]
    x0: float
    x1: float
    baseline: float
    size: float
    band: tuple[float, float]
    bold: bool = False


@dataclass(frozen=True)
class _TableCell:
    """row/col span을 펼치지 않고 보존한 HTML 표 셀."""

    row: int
    col: int
    rowspan: int
    colspan: int
    text: str


@dataclass(frozen=True)
class _RawTableCell:
    text: str
    rowspan: int = 1
    colspan: int = 1


@dataclass(frozen=True)
class _SourceSpan:
    """원문 PDF 텍스트 span과 조판 메타데이터."""

    rect: object
    text: str
    size: float
    flags: int
    origin: tuple[float, float]
    # 줄 진행 방향(get_text의 line dir, 비회전 공간). 리댁션 띠를 baseline 기준으로
    # 만들 때 회전된 줄(세로로 놓인 줄)도 같은 식으로 다루려면 필요하다.
    dir: tuple[float, float] = (1.0, 0.0)
    # 화면에 실제로 칠해지는 글자인가. 스캔에 얹힌 OCR 텍스트 레이어(렌더 모드 3,
    # 투명)는 False — 그런 span만 가진 블록의 원문은 텍스트가 아니라 래스터 픽셀이다.
    visible: bool = True
    # 폰트의 **원래** (ascender, descender) — em 단위. PyMuPDF는 둘의 차가 1em 미만이면
    # span bbox를 1em 높이로 늘려 보고하지만, MuPDF 리댁션은 원래 값으로 글리프 상자를
    # 잡는다. 모르면 None.
    metrics: tuple[float, float] | None = None
    # 기준선이 다른 글리프를 위아래로 쌓은 span(TeX 확장 괄호의 막대 조각 등)이면 글자 원점의
    # (최저, 최고) 높이 — `origin` 기준, 줄 위쪽 방향 pt. 아니면 None. 가운데 띠 하나로는
    # 가운데 조각만 지워지므로 리댁션 띠를 조각마다 이어 붙인다(spans._STACKED_ORIGIN_EM).
    stack: tuple[float, float] | None = None
    # 줄 위·아래로 튀어나와 OCR bbox와 조금만 겹치는 기호(근호·큰 괄호·악센트)를 맞닿은 블록에
    # 붙인 span이면 True — 그 블록을 교체하면 함께 지우지만 줄 구조 판단(시각 줄 수·리스팅
    # 정렬·굵은 접두)에는 쓰지 않는다(spans._edge_symbol_owner).
    edge: bool = False
    paint: _TextPaint = _TextPaint()
    # 공백이 아닌 첫 글자의 원점. get_texttrace의 같은 글자를 찾아 그린 순서를 읽는 열쇠다 —
    # MuPDF가 줄 안에 끼워 넣은 공백은 그 기록에 없어 `origin`으로는 못 찾는다.
    anchor: tuple[float, float] | None = None
    # 양식 필드(annotation)가 그린 글자 — 텍스트 리댁션으로 지워지지 않고 사용자가 고칠 수 있다.
    field: bool = False
    # 글꼴 이름 — 같은 코드의 글자가 기호 글꼴에서는 상자나 동그라미다.
    font: str = ""
