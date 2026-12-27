"""페이지 OCR 충실도 — born-digital PDF의 텍스트 레이어를 정답으로 쓰는 게이트.

## 왜 필요한가

멀티페이지 추론(`PAGES_PER_CHUNK`, 기본 8)은 처리량을 위해 여러 페이지를 한
컨텍스트에 넣는다. 그런데 v1 모델(`baidu/Unlimited-OCR`)은 `sliding_window=128`의
12층 MoE라 8쪽에 걸친 구조 기록을 유지할 구조적 수단이 없었다. v1 실측(46쪽 논문):

    p34  프로덕션 0자   → 그 페이지만 단독 재실행하면 일치도 0.945
    p39  프로덕션 0자   → 단독 0.972
    p38  프로덕션 0.409 → 단독 0.971 (gundam 타일 모드 0.988)

즉 **모델이 그 페이지를 못 읽는 게 아니라, 청크 안에서 놓친다.** 해상도 문제도
아니다 — 타일 모드가 벌어 주는 건 0.01~0.02뿐이고, 청크에서 빼내는 것이 0.5~0.97을
번다.

지금 모델(`baidu/Unlimited-OCR-2`)은 읽고 있는 쪽의 이미지 블록을 직접 찾아 읽는다. 위 수치를 v2에서
다시 재지는 않았고, 게이트는 안전장치로 유지한다.

born-digital PDF에서는 PyMuPDF가 뽑는 텍스트가 **공짜 정답**이다. 페이지별로
대조해 열화를 탐지하고, 그 페이지만 단독 재실행한다.

## 지표 설계

세 가지 실패 양태를 잡아야 한다: (1) 페이지 통째 유실, (2) 일부 유실,
(3) 반복·중복 전사로 인한 과생성. 그리고 **정상인데 오탐하면 안 되는** 셋이 있다:

  * **표** — 모델은 `<table>` HTML을 낸다. 태그를 벗기면 길이는 맞지만 셀 순서가
    PDF 읽기 순서와 다르다. 실측 p18은 difflib ratio 0.292인데 정상 페이지다.
    → **순서 민감 지표(LCS·difflib)를 쓰면 표에서 오탐한다.**
  * **그림·차트** — 모델이 `image`/`chart`로 분류한 영역의 PDF 텍스트는 의도적으로
    본문으로 뽑지 않는다. → 정답에서 그 영역을 빼야 한다(`_FIGURE_TYPES`).
  * **코드 리스팅** — 꺾쇠(`Vector<Component>`)는 HTML 태그가 아니다.
    → 태그 제거는 이름 화이트리스트로만(`_MARKUP_RE`).

그래서 정답·후보를 정규화한 뒤 **정답 문자 bigram의 잔존율 × 과생성 페널티**로 잰다
(`score()` 참조). 전역 순서에 둔감하고(표 안전), 유실과 과생성을 각각 잡는다.

## 계약

`page_fidelity()`는 0.0~1.0 또는 None(판정 불가)을 돌려준다. **None은 실패가
아니다** — 스캔 PDF처럼 정답이 없으면 점수로 판정하지 않는다는 뜻이다. 스캔에 얹힌
보이지 않는 OCR 레이어도 정답이 아니다: 다른 OCR의 결과라 품질을 알 수 없다. 그런
페이지는 원본 이미지의 글자 줄이 블록에 덮였는지만 본다(`ink_coverage`).
"""

from __future__ import annotations

import contextlib
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PIL import Image

from ..engine.base import JobCanceled

logger = logging.getLogger(__name__)

# 취소 확인 콜백(runner의 cancel.is_set). 분석 루프가 이것을 보고 JobCanceled를 올린다.
CancelCheck = Callable[[], bool] | None
# 벡터 경로 순회 중 취소를 확인하는 간격 — 10^6 경로 페이지에서도 수십 ms 안에 반응
_CANCEL_POLL_PATHS = 4096


def _check_cancel(should_cancel: CancelCheck) -> None:
    if should_cancel is not None and should_cancel():
        raise JobCanceled()

# 모델이 내는 **HTML 태그만** 벗긴다. 표 마크업을 남기면 표 페이지가 통째로 열화로
# 보이지만(실측 p18: 12,716자 중 12,427자가 정상 <table> 마크업), 범용 `<[^>]*>`는
# 반대로 **정답을 파괴한다** — 코드 리스팅의 `#include <AK/Debug.h>`·`Vector<Component>`가
# 태그로 오인되고, 줄을 이어 붙인 뒤 적용하므로 한 줄의 `<`가 수십 줄 뒤의 `>`까지
# 삼킨다(실측 p33: 정답 2,532자 → 866자, 65.8% 증발 / 46쪽 합계 2,877자).
# 그래서 태그 이름 화이트리스트 + 줄바꿈 금지로 묶는다. 실측: 정답 삭제 0건,
# 모델의 표 마크업 8,209건은 그대로 제거된다.
_HTML_TAGS = (
    "table|thead|tbody|tfoot|tr|td|th|caption|colgroup|col"
    "|b|i|u|em|strong|sup|sub|br|hr|p|div|span|ul|ol|li|dl|dt|dd"
    "|code|pre|a|img|h[1-6]|figure|figcaption|blockquote"
)
# 태그 이름 뒤에는 공백·`/`·`>` 중 하나만 온다. `\b`로 두면 수학 표기 `<a, b>`·
# `<u, v>`·`<p|H|p>`가 태그로 먹힌다(내적·쌍대쌍·기댓값을 그렇게 쓰는 논문이 있다).
_MARKUP_RE = re.compile(
    rf"</?(?:{_HTML_TAGS})(?=[\s/>])[^>\n]*>", re.IGNORECASE
)
# 비교는 **글자와 숫자만**으로 한다(정답·후보에 똑같이). 구두점·기호·마크다운 장식·
# 공백은 전사 품질과 무관하게 양쪽 표기만 다른 경우가 대부분이다:
#   · 목차의 점선 리더(`Introduction ........ 3`) — 모델은 점을 줄이거나 생략한다.
#     실측 unlimited-ocr-paper.pdf 2쪽: 빠진 bigram 596개 중 562개가 `..`, 0.465로 오탐.
#   · 수식 — PDF 글리프(`∥x∥`, `⟨y, x⟩`, `Q−1`)와 모델 LaTeX(`\|x\|`, `\langle y,
#     x\rangle`, `Q^{-1}`). 2504.19874v1.pdf 13쪽이 0.656으로 오탐.
#   · 리거처(`eﬃciently`)·전각·위첨자 숫자 — NFKC로 맞춘다.
# LaTeX 명령 이름(`\frac`, `\mathbb`)은 후보만 부풀리므로 지우되, 그리스 문자처럼
# PDF에 글자로 남는 명령은 그 글자로 바꾼다. 유실(통째로 빠진 문장)과 과생성(중복
# 전사)은 글자·숫자 bigram에 그대로 드러나므로 게이트의 탐지력은 유지된다.
_NON_WORD_RE = re.compile(r"[\W_]+")
_LATEX_CMD_RE = re.compile(r"\\([A-Za-z]+)")
_LATEX_LETTERS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "θ",
    "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ",
    "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω", "ell": "ℓ",
}

# 판정에 필요한 최소 정답 분량. 이보다 짧은 페이지(표지·백지·전면 그림)는
# 정답 자체가 빈약해 지표가 요동친다 — 게이트를 걸지 않는다.
MIN_TRUTH_CHARS = 200
# 텍스트 레이어 자체를 믿을 수 없는 페이지 — Type3 글꼴·깨진 ToUnicode는 사용자 영역
# 문자(PUA)·U+FFFD·제어 문자를 낸다. 그런 '정답'과 대조하면 정상 전사도 0점이 되어
# 페이지 단독 추론을 헛되이 쓰고 거짓 '충실도 미달' 경고를 남긴다 → 판정 불가.
_BROKEN_GLYPH_SHARE = 0.20
# 정규화 뒤 글자·숫자가 원문(공백 제외)의 이 비율에 못 미치면 정답이 대부분 기호다.
_MIN_WORD_SHARE = 0.30
# 보이지 않는 글자(렌더 모드 3, 스캔 이미지에 덮임)가 이 비율을 넘는 레이어는 정답으로 쓰지
# 않는다 — 그 글자가 전부 틀리면 완벽한 전사도 기본 임계값(0.70)에 못 미친다.
_HIDDEN_LAYER_SHARE = 0.30
# 이미지가 페이지를 이만큼 덮고 보이는 글자가 거의 없으면 스캔 페이지다. 배경 이미지를 깐
# 슬라이드는 글자가 적어도 스캔이 아니다 — 스캔에 찍힌 도장·꼬리말만큼만 봐준다.
_SCAN_IMAGE_COVER = 0.60
_SCAN_MAX_VISIBLE_CHARS = 40
# 과생성 허용 배수. 1.0이면 정답보다 조금만 길어도 깎여 LaTeX 전개가 많은 문서가
# 억울해진다. 실측 최적은 1.2(마진 0.357)지만 그 여유를 사서 1.3을 쓴다(마진 0.319).
# 이 값이 발동하는 페이지는 46쪽 중 중복 전사된 p37 하나뿐이다.
_INFLATION_SLACK = 1.3
# 그림 블록으로 덮인 줄을 정답에서 뺄 때의 면적 기준.
_IMAGE_LINE_COVER = 0.5
# 모델의 그림 분류를 믿기 위해 원본 PDF가 그 영역에 그려야 하는 최소 면적 비율.
# 10%면 실제 도표·래스터는 넉넉히 넘고, 머리글 괘선 하나만 걸친 "가짜 전면 그림"은
# 걸러진다(실측: 이 논문의 그림·차트 19개는 전부 통과, 본문 영역은 전부 탈락).
_GRAPHIC_MIN_COVER = 0.10
# 모델이 "본문 텍스트로 뽑지 않는" 것이 정상인 블록 타입. `image`만 보면 차트가 빠진다
# — 실측 이 논문의 그림 블록은 image 12개 + **chart 7개**이고, chart 4개로만 이루어진
# p25는 전사가 완벽한데도 차트 안 텍스트가 정답에 남아 0.729로 떨어졌다(임계 0.70과
# 간격 0.029). equation은 LaTeX로 전사되므로 대상이 아니다.
_FIGURE_TYPES = frozenset({"image", "chart", "figure", "diagram"})
# 표시수식 블록. PDF 텍스트 레이어의 글리프(`E = mc2`)와 모델의 LaTeX
# (`\\(E = mc^{2}\\)`)는 **같은 내용인데 길이가 크게 다르다** — 그대로 두면 수식이 많은
# 페이지가 과생성으로 오탐된다(리뷰 지적: truth 504자 vs LaTeX 972자 → 0.594).
# 양쪽에서 함께 빼면 대칭이라 수식이 없는 문서에는 무해한 no-op이다.
# `text` 블록 **안**의 인라인 수식은 뺄 수 없지만, 정규화(LaTeX 명령 제거 + 글자·숫자만
# 비교)가 글리프와 LaTeX의 표기 차이를 흡수한다(실측 2504.19874v1.pdf 13쪽 0.656 → 0.99).
_EQUATION_TYPES = frozenset({
    "equation", "formula", "isolate_formula", "interline_equation",
})
# 수식 블록이 페이지를 이만큼 넘게 덮으면 분류를 믿지 않는다 — 그림과 같은 이유로
# (놓친 페이지를 통째로 한 블록으로 부르는 경우) 정답이 사라지는 것을 막는다.
_EQUATION_MAX_COVER = 0.5
# 영역 재처리로도 모델이 끝내 못 읽은 줄의 안내 블록(engine.region_rescue.UNREADABLE_LABEL).
# 원본 PDF 텍스트를 실을 수 있어 **후보에서만** 뺀다 — 넣으면 채택 게이트가 정답을 정답과
# 비교해 모델을 재지 못한다. 정답에는 그 줄이 남으므로 못 읽은 만큼 점수가 깎인다.
_UNREADABLE_TYPE = "unreadable"


def normalize(text: str) -> str:
    """비교용 정규화 — 마크업·LaTeX 명령을 지우고 NFKC 후 글자·숫자만 남긴다(소문자)."""
    text = unicodedata.normalize("NFKC", _MARKUP_RE.sub(" ", text or ""))
    text = _LATEX_CMD_RE.sub(lambda m: _LATEX_LETTERS.get(m.group(1), " "), text)
    return _NON_WORD_RE.sub("", text).casefold()


def _bigrams(text: str) -> Counter:
    return Counter(text[i : i + 2] for i in range(len(text) - 1))


def containment(truth: str, candidate: str) -> float:
    """정답 bigram 중 후보에 살아남은 비율 (0~1) — "몇 %가 남았나"."""
    if not truth:
        return 1.0
    a = _bigrams(truth)
    total = sum(a.values())
    if total == 0:
        return 1.0
    return sum((a & _bigrams(candidate)).values()) / total


def inflation_penalty(truth: str, candidate: str) -> float:
    """후보가 정답보다 `_INFLATION_SLACK`배 넘게 길면 그 비율만큼 깎는다.

    containment만으로는 **과생성**을 못 잡는다 — 모델이 같은 페이지를 두 번 전사하거나
    앞 페이지까지 삼켜도 정답 bigram은 전부 들어 있어 1.0이 나온다(실측 p37: 인쇄
    36·37쪽을 한 페이지에 중복 전사, containment 0.974). 페널티를 곱하면 0.49다.
    """
    if not candidate:
        return 1.0
    return min(1.0, _INFLATION_SLACK * len(truth) / len(candidate))


def score(truth: str, candidate: str) -> float:
    """충실도 = 정답 잔존율 × 과생성 페널티.

    **대칭 지표(Dice)를 쓰지 않는 이유**: 게이트가 잡아야 하는 것은 *손실*인데 Dice는
    "빠졌다"와 "더 썼다"를 한 숫자에 섞어 둘 다 둔감해진다. 실측(게이트 적용 실행의
    p18): 표 내용의 33%가 빠졌는데 Dice는 0.702로 임계값 0.70을 통과했고 containment는
    0.587로 잡았다. 손실률과 과생성을 분리하면 각각 따로 조절할 수도 있다.

    전역 순서에는 여전히 둔감해야 한다 — 모델은 표를 `<table>` HTML로 내고 셀 순서가
    PDF 읽기 순서와 다르다. 그래서 단어가 아니라 **문자 bigram 다중집합**을 센다
    (단어 토큰은 띄어쓰기가 없는 중국어·일본어에서 무너진다).

    실측 분리 마진(46쪽, 열화 4쪽이 확인된 실행): 대상 최고 0.494 vs 비대상 최저 0.813.
    """
    return containment(truth, candidate) * inflation_penalty(truth, candidate)


@dataclass(frozen=True)
class PageFidelity:
    """한 페이지의 판정 결과. score is None이면 정답이 없어 판정하지 않았다.

    timed_out이면 분석이 PDF 워커의 시간 상한(PDF_PAGE_TIMEOUT_S)을 넘었거나 앞서 넘은
    페이지라 판정하지 않았다 — 러너가 그 페이지의 게이트를 건너뛰고 참고(notice)를 남긴다.
    hidden_layer면 글자가 대부분 보이지 않는 OCR 레이어다: truth_chars는 그 레이어의 분량이라
    페이지가 통째로 빠졌는지 짐작하는 데만 쓴다. scanned면 원본 글자가 이미지에만 있다."""

    page: int
    score: float | None
    truth_chars: int
    ocr_chars: int
    reason: str = ""
    timed_out: bool = False
    hidden_layer: bool = False
    scanned: bool = False

    @property
    def measurable(self) -> bool:
        return self.score is not None


def _pdf_graphic_areas(
    fitz, page, rects: list, should_cancel: CancelCheck = None
) -> list[float]:
    """PDF가 각 사각형 안에 실제로 그린 그림·벡터의 면적 합(중복 허용) — 페이지당 1회 추출.

    모델의 그림 분류를 **원본으로 검증**하는 데 쓴다. 중복 계산은 의도적이다 —
    과대평가는 "모델 분류를 믿는다"는 기존 동작으로 떨어질 뿐이라 안전하다.

    예전에는 그림 블록마다 `get_image_info()`·`get_drawings()`를 페이지 전체에 대해
    새로 불러, 벡터 10^6개 페이지 + 그림 블록 3개면 한 페이지에 24초·1.67GB를 쓰며
    GIL을 쥐었다. 목록은 페이지당 한 번만 뽑고 모든 블록의 교차 면적을 같은 패스에서
    더한다. `get_cdrawings()`(목록 모드)는 `get_drawings()`와 같은 경로·사각형을 내되
    경로마다 Point/Rect 객체를 만들지 않는다(실측: 두 샘플 논문 4,262개 경로에서 동일).
    """
    totals = [0.0] * len(rects)
    if not rects:
        return totals
    boxes = [(r.x0, r.y0, r.x1, r.y1) for r in rects]

    def _add(bbox) -> None:
        x0, y0, x1, y1 = bbox
        for i, (a0, b0, a1, b1) in enumerate(boxes):
            w = min(x1, a1) - max(x0, a0)
            if w > 0:
                h = min(y1, b1) - max(y0, b0)
                if h > 0:
                    totals[i] += w * h

    try:
        for info in page.get_image_info():
            _add(info["bbox"])
    except Exception:  # noqa: BLE001 — 그림 목록 실패는 '검증 불가'
        pass
    _check_cancel(should_cancel)
    try:
        drawings = page.get_cdrawings()
    except Exception:  # noqa: BLE001
        drawings = []
    for n, drawing in enumerate(drawings):
        if n % _CANCEL_POLL_PATHS == 0:
            _check_cancel(should_cancel)
        box = drawing.get("rect") if isinstance(drawing, dict) else None
        if box is not None:
            try:
                _add(box)
            except (TypeError, ValueError):  # 형식이 깨진 경로는 건너뛴다
                continue
    return totals


def _block_rect(fitz, page, block: dict):
    """블록 bbox(0-999 정규화, 렌더 공간) → 비회전 PDF 좌표 사각형. 없거나 퇴화면 None."""
    bbox = block.get("bbox")
    if not bbox or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    w, h = page.rect.width, page.rect.height
    rect = fitz.Rect(x1 / 999 * w, y1 / 999 * h, x2 / 999 * w, y2 / 999 * h)
    rect = rect * page.derotation_matrix
    rect.normalize()
    return None if rect.is_empty else rect


def _trusted_figures(
    fitz, page, blocks: list[dict], should_cancel: CancelCheck = None
) -> list[tuple[int, object]]:
    """모델이 그림으로 분류한 블록 중 **원본에 실제로 그림이 있는** 것의 (번호, 사각형).

    검증이 필요한 이유: 청크 안에서 페이지를 놓친 모델이 빈 출력 대신 전면 `image`
    블록 하나를 내면(판독 실패 영역을 그림으로 분류하는 것은 OCR 모델의 흔한 동작),
    정답 텍스트가 통째로 가려져 `truth_chars=0` → '정답 부족' → **게이트가 존재
    이유인 바로 그 실패에서 침묵한다.** 원본 PDF가 거기에 아무것도 그리지 않았다면
    그 분류는 틀린 것이므로 무시한다.
    """
    # 인식 불가 줄의 원본 이미지(안내 블록과 같은 상자)는 모델이 분류한 그림이 아니다 — 그 줄은
    # 정답에 남아 못 읽은 만큼 깎여야 한다(옅은 배경 상자가 그려진 줄이면 '그림'으로 믿게 된다)
    line_crops = {
        tuple(b.get("bbox") or ()) for b in blocks
        if isinstance(b, dict) and str(b.get("type") or "") == _UNREADABLE_TYPE
    }
    candidates = []
    for i, b in enumerate(blocks):
        if not isinstance(b, dict):
            continue
        if str(b.get("type") or "") not in _FIGURE_TYPES and not b.get("image"):
            continue
        if line_crops and tuple(b.get("bbox") or ()) in line_crops:
            continue
        rect = _block_rect(fitz, page, b)
        if rect is not None and rect.get_area() > 0:
            candidates.append((i, rect))
    areas = _pdf_graphic_areas(fitz, page, [r for _, r in candidates], should_cancel)
    # 원본에 그림이 거의 없으면 모델의 그림 분류를 믿지 않는다
    return [
        (i, rect) for (i, rect), drawn in zip(candidates, areas)
        if drawn >= abs(rect.get_area()) * _GRAPHIC_MIN_COVER
    ]


def _image_rects(fitz, page, blocks: list[dict], should_cancel: CancelCheck = None) -> list:
    """믿을 수 있는 그림 블록의 사각형 (`_trusted_figures`의 사각형만)."""
    return [rect for _, rect in _trusted_figures(fitz, page, blocks, should_cancel)]


def _trusted_equations(fitz, page, blocks: list[dict]) -> list[tuple[int, object]]:
    """표시수식 블록의 (번호, 사각형). 합쳐서 페이지 절반을 넘게 덮으면 전부 믿지 않는다."""
    out = []
    for i, b in enumerate(blocks):
        if not isinstance(b, dict) or str(b.get("type") or "") not in _EQUATION_TYPES:
            continue
        rect = _block_rect(fitz, page, b)
        if rect is not None:
            out.append((i, rect))
    page_area = abs(page.rect.get_area()) or 1.0
    if sum(abs(r.get_area()) for _, r in out) > page_area * _EQUATION_MAX_COVER:
        return []
    return out


def _equation_rects(fitz, page, blocks: list[dict]) -> list:
    """표시수식 블록의 사각형. 페이지의 절반을 넘게 덮으면 믿지 않는다."""
    return [rect for _, rect in _trusted_equations(fitz, page, blocks)]


def ocr_text(blocks: list[dict], excluded: set[int] | None = None) -> str:
    """비교용 후보 텍스트 — 정답에서 영역을 빼는 블록은 후보에서도 뺀다.

    한쪽만 빼면 비대칭이 된다: 그림 영역을 정답에서 지우면서 모델이 그 그림에 대해
    쓴 글자를 후보에 남기면, 완벽한 전사가 과생성으로 보인다. 반대로 분류를 믿지
    않아 정답에 **남긴** 영역(그림이 그려지지 않은 '그림', 페이지 절반을 넘게 덮는
    '수식')의 블록 내용은 후보에도 남겨야 한다 — 예전에는 타입만 보고 늘 빼서, 수식
    분류를 불신한 페이지가 정답에만 수식이 남아 열화로 보였다.
    excluded가 None이면 타입만 보고 그림·수식 블록을 뺀다(영역 검증 없는 호출용).
    인식 불가 안내 블록(_UNREADABLE_TYPE)은 어느 쪽이든 후보에서 뺀다.
    """
    if excluded is None:
        skip = _EQUATION_TYPES | _FIGURE_TYPES | {_UNREADABLE_TYPE}
        return " ".join(
            str(b.get("content") or "")
            for b in blocks
            if str(b.get("type") or "") not in skip
        )
    return " ".join(
        str(b.get("content") or "") for i, b in enumerate(blocks)
        if i not in excluded and str(b.get("type") or "") != _UNREADABLE_TYPE
    )


def _image_infos(page) -> list[dict]:
    try:
        return page.get_image_info()
    except Exception:  # noqa: BLE001 — 그림 목록 실패는 '이미지 없음'으로 본다
        return []


def _hidden_share(fitz, page, spans: list[dict]) -> float:
    """글자 중 화면에 보이지 않는 것의 비율 — 투명 글자와 나중에 그린 이미지에 덮인 글자."""
    from .pdf_export.models import _SourceSpan
    from .pdf_export.spans import _hide_occluded_spans, _span_is_visible

    records = [
        _SourceSpan(
            fitz.Rect(span["bbox"]), "".join((span.get("text") or "").split()), 0.0, 0,
            (0.0, 0.0), visible=_span_is_visible(span),
        )
        for span in spans if span.get("bbox")
    ]
    total = sum(len(r.text) for r in records)
    if not total:
        return 0.0
    if any(r.visible for r in records):
        records = _hide_occluded_spans(fitz, page, records, _image_infos(page))
    return sum(len(r.text) for r in records if not r.visible) / total


def _is_scan(fitz, page) -> bool:
    page_area = abs(page.rect.get_area()) or 1.0
    drawn = sum(
        max(0.0, x1 - x0) * max(0.0, y1 - y0)
        for x0, y0, x1, y1 in (info["bbox"] for info in _image_infos(page))
    )
    if drawn < page_area * _SCAN_IMAGE_COVER:
        return False
    lines = _spans_outside(fitz, page, [])
    hidden = _hidden_share(fitz, page, [span for line in lines for span in line])
    return len(normalize(_lines_text(lines))) * (1 - hidden) < _SCAN_MAX_VISIBLE_CHARS


def _spans_outside(fitz, page, rects: list) -> list[list[dict]]:
    """페이지 텍스트 레이어의 줄(span 목록) 중 rects에 덮이지 않은 것."""
    kept: list[list[dict]] = []
    try:
        raw = page.get_text("dict")
    except Exception:  # noqa: BLE001 — 텍스트 추출 실패는 '정답 없음'으로 처리
        return []
    for blk in raw.get("blocks", []):
        for line in blk.get("lines", []):
            bbox = line.get("bbox")
            if not bbox:
                continue
            lr = fitz.Rect(bbox)
            area = lr.get_area()
            if area > 0 and any(
                (lr & ir).get_area() / area > _IMAGE_LINE_COVER for ir in rects
            ):
                continue
            kept.append(line.get("spans", []))
    return kept


def _lines_text(lines: list[list[dict]]) -> str:
    return " ".join("".join(sp.get("text") or "" for sp in line) for line in lines)


def truth_text(fitz, page, blocks: list[dict], should_cancel: CancelCheck = None) -> str:
    """페이지의 정답 텍스트 — 그림·표시수식 블록에 덮인 줄은 뺀다.

    모델은 그림 안의 글자를 본문으로 뽑지 않는 것이 정상 동작이다. 정답에서 빼지
    않으면 그림이 큰 페이지가 전부 열화로 보인다. 수식은 후보에서도 빼므로 대칭이다.
    """
    rects = _image_rects(fitz, page, blocks, should_cancel) + _equation_rects(fitz, page, blocks)
    return _lines_text(_spans_outside(fitz, page, rects))


def _broken_glyph(char: str) -> bool:
    code = ord(char)
    if 0xE000 <= code <= 0xF8FF or code >= 0xF0000 or code == 0xFFFD:
        return True  # 사용자 영역(PUA)·대체 문자 — 글자 매핑이 없는 글꼴
    return unicodedata.category(char) == "Cc"


def _untrusted_truth(raw_truth: str, normalized: str) -> str:
    """정답으로 쓸 수 없는 텍스트 레이어면 사유, 아니면 빈 문자열."""
    visible = [c for c in raw_truth if not c.isspace()]
    if not visible:
        return ""
    broken = sum(1 for c in visible if _broken_glyph(c))
    if broken / len(visible) >= _BROKEN_GLYPH_SHARE:
        return f"텍스트 레이어 신뢰 불가(깨진 글리프 {broken * 100 // len(visible)}%)"
    if len(normalized) / len(visible) < _MIN_WORD_SHARE:
        return "텍스트 레이어 신뢰 불가(대부분 기호)"
    return ""


def page_fidelity_blocks(
    fitz, page, blocks: list, page_number: int, should_cancel: CancelCheck = None
) -> PageFidelity:
    """파싱된 블록 목록을 원본 PDF 텍스트 레이어와 대조한다.

    **파싱 뒤**의 블록을 재는 것이 핵심이다 — 페이지 정렬·초과 마커 보정까지
    거친 '실제로 병합된 결과'를 판정해야 게이트가 사용자가 보는 것과 같은
    대상을 본다.
    """
    blocks = [b for b in (blocks or []) if isinstance(b, dict)]
    regions = _trusted_figures(fitz, page, blocks, should_cancel)
    regions += _trusted_equations(fitz, page, blocks)
    # 정답에서 뺀 영역의 블록만 후보에서도 뺀다 — 양쪽이 같은 블록을 본다
    ocr = normalize(ocr_text(blocks, excluded={i for i, _ in regions}))
    lines = _spans_outside(fitz, page, [r for _, r in regions])
    raw_truth = _lines_text(lines)
    truth = normalize(raw_truth)
    untrusted = _untrusted_truth(raw_truth, truth)
    if untrusted:
        return PageFidelity(page_number, None, len(truth), len(ocr), untrusted)
    if len(truth) < MIN_TRUTH_CHARS:
        return PageFidelity(
            page_number, None, len(truth), len(ocr), "정답 텍스트 부족", scanned=_is_scan(fitz, page),
        )
    if _hidden_share(fitz, page, [sp for line in lines for sp in line]) > _HIDDEN_LAYER_SHARE:
        return PageFidelity(
            page_number, None, len(truth), len(ocr), "보이지 않는 OCR 레이어 — 판정 생략",
            hidden_layer=True, scanned=True,
        )
    return PageFidelity(page_number, score(truth, ocr), len(truth), len(ocr))


# ── 정답 텍스트가 없는 페이지: 이미지의 글자 줄이 블록에 덮였는가 ──────────────
#
# 페이지 이미지를 세로 띠로 나눠 띠마다 글자 줄처럼 생긴 조각(높이·농도)을 센다. 띠가 좁아
# 기울어진 스캔에서도 줄 사이가 비고, 사진·괘선·가장자리 그림자는 줄 조각이 되지 않는다.
_INK_SIDE = 1000          # 긴 변을 이 정도로 줄여 본다
_INK_CELL = 20            # 종이 색(칸의 중앙값)을 재는 칸 — 어두운 배경·얼룩을 따라간다
_INK_CONTRAST = 48        # 종이 색과 이만큼 다르면 잉크다
_INK_STRIPS = 16
_LINE_MIN_ROWS = 4
_LINE_MAX_HEIGHT = 0.035  # 페이지 높이 대비
_LINE_DENSITY = (0.06, 0.60)
_LINE_MIN_WIDTH = 0.5     # 줄 조각이 띠의 폭을 채우는 최소 비율
_LINE_MIN_STRIPS = 3      # 이만큼 옆으로 이어져야 줄이다 — 사진의 무늬·얼룩은 이어지지 않는다
_BLOCK_PAD = 8            # 블록 상자의 오차(0~999)
# 위아래 가장자리(페이지 높이 대비)의 줄은 세지 않는다 — 모델은 머리글·바닥글을 흔히 뺀다
_RUNNING_BAND = 0.07
# 덮이지 않은 조각이 이만큼은 돼야 유실로 본다 — 페이지 폭을 채운 한 줄이 10~14개다
_MISSING_MIN_PIECES = 12
_MISSING_MIN_SHARE = 0.25
# 결과가 빈 페이지에 내용이 분명히 있다고 볼 잉크 비율 — 잡티 낀 빈 스캔은 0.0004,
# 제목 한 줄만 있는 페이지는 0.002다.
_CLEAR_INK_SHARE = 0.001


@dataclass(frozen=True)
class InkCoverage:
    """페이지 이미지의 글자 줄 조각 수와 그중 어느 블록에도 덮이지 않은 수."""

    pieces: int
    missing: int
    has_ink: bool

    @property
    def covered(self) -> float:
        return 1.0 - self.missing / self.pieces if self.pieces else 1.0

    @property
    def poor(self) -> bool:
        return (
            self.missing >= _MISSING_MIN_PIECES
            and self.missing >= self.pieces * _MISSING_MIN_SHARE
        )


def _covering_boxes(blocks: list) -> list[tuple[float, ...]]:
    """내용이 있는 블록의 상자 — 글자 없이 상자만 낸 텍스트 블록은 아무것도 덮지 않는다."""
    boxes = []
    for b in blocks or []:
        if not isinstance(b, dict):
            continue
        figure = str(b.get("type") or "") in _FIGURE_TYPES or b.get("image")
        if not figure and not normalize(str(b.get("content") or "")):
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in b.get("bbox") or ())
        except (TypeError, ValueError):
            continue
        boxes.append((x0, y0, x1, y1))
    return boxes


def _runs(strips: list[list[tuple[int, int, bool]]]) -> list[list[int]]:
    """줄 조각마다 같은 높이의 조각이 뒤쪽 띠로 몇 개나 이어지는가(자신 포함)."""
    out: list[list[int]] = []
    following: list[tuple[int, int, int]] = []
    for pieces in reversed(strips):
        lengths = [
            1 + max((
                length for top, bottom, length in following
                if min(piece[1], bottom) - max(piece[0], top)
                >= 0.6 * max(piece[1] - piece[0], bottom - top)
            ), default=0)
            for piece in pieces
        ]
        following = [(p[0], p[1], n) for p, n in zip(pieces, lengths)]
        out.append(lengths)
    return out[::-1]


def ink_coverage(image_path, blocks: list) -> InkCoverage | None:
    """페이지 이미지에서 글자 줄을 찾아 블록이 덮은 만큼을 잰다 — 이미지를 못 읽으면 None."""
    try:
        with Image.open(image_path) as image:
            gray_image = image.convert("L").reduce(max(1, round(max(image.size) / _INK_SIDE)))
    except (OSError, ValueError) as error:
        logger.warning("페이지 이미지를 읽지 못해 글자 줄을 확인하지 않음 (%s)", error)
        return None
    gray = np.asarray(gray_image, dtype=np.int16)
    height, width = gray.shape
    if min(height, width) < _INK_SIDE // 10:
        return None  # 띠로 나눌 만한 페이지가 아니다
    cell = _INK_CELL
    padded = np.pad(gray, ((0, -height % cell), (0, -width % cell)), mode="edge")
    rows, cols = padded.shape[0] // cell, padded.shape[1] // cell
    paper = np.median(padded.reshape(rows, cell, cols, cell), axis=(1, 3))
    paper = np.repeat(np.repeat(paper, cell, axis=0), cell, axis=1)[:height, :width]
    ink = np.abs(gray - paper) > _INK_CONTRAST

    covered = np.zeros_like(ink)
    for x0, y0, x1, y1 in _covering_boxes(blocks):
        top, left = (max(0, int((v - _BLOCK_PAD) / 999 * size)) for v, size in ((y0, height), (x0, width)))
        bottom, right = (
            max(0, int(np.ceil((v + _BLOCK_PAD) / 999 * size))) for v, size in ((y1, height), (x1, width))
        )
        covered[top:bottom, left:right] = True

    found: list[list[tuple[int, int, bool]]] = []  # 띠마다 (위, 아래, 덮였는가)
    edges = np.linspace(0, width, _INK_STRIPS + 1).astype(int)
    for left, right in zip(edges, edges[1:]):
        found.append([])
        strip = ink[:, left:right]
        inked = np.concatenate(([0], (strip.sum(axis=1) >= 2).astype(np.int8), [0]))
        steps = np.diff(inked)
        for top, bottom in zip(np.flatnonzero(steps == 1), np.flatnonzero(steps == -1)):
            if not _LINE_MIN_ROWS <= bottom - top <= _LINE_MAX_HEIGHT * height:
                continue
            if bottom <= _RUNNING_BAND * height or top >= (1 - _RUNNING_BAND) * height:
                continue
            piece = strip[top:bottom]
            if not _LINE_DENSITY[0] <= piece.mean() <= _LINE_DENSITY[1]:
                continue
            if piece.any(axis=0).mean() < _LINE_MIN_WIDTH:
                continue
            inside = (piece & covered[top:bottom, left:right]).sum() * 2 >= piece.sum()
            found[-1].append((int(top), int(bottom), bool(inside)))
    rightward = _runs(found)
    leftward = _runs(found[::-1])[::-1]
    lines = [
        piece for pieces, *runs in zip(found, rightward, leftward)
        for piece, after, before in zip(pieces, *runs) if after + before - 1 >= _LINE_MIN_STRIPS
    ]
    return InkCoverage(
        len(lines), sum(1 for piece in lines if not piece[2]),
        # 가장자리는 스캐너 그림자가 남는 자리라 내용으로 세지 않는다
        bool(ink[height // 25:-(height // 25) or None, width // 25:-(width // 25) or None].mean()
             >= _CLEAR_INK_SHARE),
    )


def page_fidelity(fitz, page, raw_page: str, page_number: int) -> PageFidelity:
    """벤더 원출력 문자열(`<|det|>type [bbox]<|/det|>내용`)을 대조한다."""
    from .layout import parse_page_blocks

    try:
        blocks = parse_page_blocks(raw_page or "")
    except Exception:  # noqa: BLE001 — 파싱 실패해도 원문 대조는 가능하다
        blocks = []
    if not blocks and raw_page:
        # 파서가 아무것도 못 얻었어도 원출력에 글자가 있으면 그대로 쓴다 —
        # 문법이 깨졌을 뿐 내용은 있을 수 있고, 그건 열화가 아니다.
        blocks = [{"type": "text", "content": raw_page}]
    return page_fidelity_blocks(fitz, page, blocks, page_number)


def _import_fitz():
    """(fitz, None) 또는 (None, 사유). PyMuPDF가 없으면 게이트를 걸지 않는다."""
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover — 배포 환경엔 항상 있다
        return None, "pymupdf 없음"
    return fitz, None


# 분석이 PDF 워커의 시간 상한을 넘은 페이지의 판정 사유
ANALYSIS_TIMEOUT_REASON = "분석 시간 상한 초과 — 판정 생략"


def evaluate_layout_page_local(
    pdf_path, page_index: int, entry: dict, should_cancel: CancelCheck = None,
) -> PageFidelity:
    """(PDF 워커) layout.json 페이지 하나(`{page, blocks}`)를 원본과 대조한다.

    원본 PDF를 열 수 없으면 '판정 불가'다(게이트를 걸지 않는다). 페이지 분석 중의 예외는
    그대로 올린다 — 러너의 게이트 격리(_gate)가 경고로 남긴다."""
    from . import pdf_worker

    pno = page_index + 1
    fitz, missing = _import_fitz()
    if fitz is None:
        return PageFidelity(pno, None, 0, 0, missing)
    with contextlib.ExitStack() as stack:
        try:
            doc = stack.enter_context(pdf_worker.open_document(pdf_path))
        except Exception:  # noqa: BLE001 — 원본 PDF 접근 실패는 '판정 불가'
            return PageFidelity(pno, None, 0, 0, "원본 PDF 열기 실패")
        if pno < 1 or pno > doc.page_count:
            return PageFidelity(pno, None, 0, 0, "페이지 범위 밖")
        return page_fidelity_blocks(
            fitz, doc[pno - 1], entry.get("blocks") or [], pno, should_cancel,
        )


def evaluate_raw_page_local(pdf_path, page_index: int, raw_page: str) -> PageFidelity:
    """(PDF 워커) 단독 재실행 결과 한 장을 같은 잣대로 판정한다."""
    from . import pdf_worker

    page_number = page_index + 1
    fitz, missing = _import_fitz()
    if fitz is None:
        return PageFidelity(page_number, None, 0, 0, missing)
    with contextlib.ExitStack() as stack:
        try:
            doc = stack.enter_context(pdf_worker.open_document(pdf_path))
        except Exception:  # noqa: BLE001
            return PageFidelity(page_number, None, 0, 0, "원본 PDF 열기 실패")
        if page_number < 1 or page_number > doc.page_count:
            return PageFidelity(page_number, None, 0, 0, "페이지 범위 밖")
        return page_fidelity(fitz, doc[page_number - 1], raw_page, page_number)


def _isolated_page(
    target: str, pdf_path, page_number: int, args: tuple, should_cancel: CancelCheck,
    *, task_polls_cancel: bool,
) -> PageFidelity:
    """페이지 판정 하나를 PDF 워커에서 — 시간 상한·워커 사망은 그 페이지만 '판정 생략'.

    task_polls_cancel: 작업이 벡터 순회 중에 스스로 취소를 확인하는가 — inline 모드에서
    should_cancel을 키워드로 넘긴다(프로세스 모드에서는 부모가 워커를 끝낸다)."""
    from . import pdf_worker

    try:
        return pdf_worker.run_page(
            target, pdf_path, page_number - 1, args, cancel=should_cancel,
            cancel_kwarg="should_cancel" if task_polls_cancel else None,
        )
    except pdf_worker.PdfWorkerCanceled:
        raise JobCanceled() from None
    except pdf_worker.PdfWorkerTimeout:  # 앞서 상한을 넘은 페이지(격리 메모) 포함
        return PageFidelity(page_number, None, 0, 0, ANALYSIS_TIMEOUT_REASON, timed_out=True)
    except pdf_worker.PdfWorkerCrashed:
        return PageFidelity(
            page_number, None, 0, 0, "분석 중 처리 프로세스가 비정상 종료 — 판정 생략",
            timed_out=True,
        )


def evaluate_layout_pages(
    pdf_path, layout_pages: list, should_cancel: CancelCheck = None
) -> list[PageFidelity]:
    """layout.json 형태의 페이지들(`{page, blocks}`)을 판정한다.

    페이지마다 PDF 워커 작업 하나로 돈다(pdf_worker — 호출 맥락의 풀, OCR 경로는 ocr):
    벡터·텍스트 분석이 서버 GIL을 쥐지 않고, 페이지 하나가 시간 상한(PDF_PAGE_TIMEOUT_S)을
    넘거나 워커를 죽이면 그 페이지만 timed_out(판정 생략)으로 남는다(감사 A11 — 예전에는
    벡터 10^6개 페이지 분석이 수 분·1.6GB를 서버 프로세스에서 썼다).
    should_cancel(runner의 cancel.is_set)이 참이 되면 페이지마다·벡터 경로 순회 중에(워커
    모드에서는 부모가 워커를 끝내) JobCanceled를 올린다 — 벡터가 많은 문서에서 청크 평가가
    오래 걸릴 때 취소 클릭이 그동안 무시되지 않게."""
    out: list[PageFidelity] = []
    for p in layout_pages:
        _check_cancel(should_cancel)
        pno = int(p.get("page") or 0)
        out.append(_isolated_page(
            "app.pipeline.fidelity:evaluate_layout_page_local", pdf_path, pno, (p,),
            should_cancel, task_polls_cancel=True,
        ))
    return out


def evaluate_raw_page(
    pdf_path, raw_page: str, page_number: int, should_cancel: CancelCheck = None,
) -> PageFidelity:
    """단독 재실행 결과 한 장을 같은 잣대로 판정한다(채택 여부 판단용) — PDF 워커에서.

    should_cancel이 참이면 JobCanceled — 시작 전에 확인하고, 프로세스 모드에서는 판정 중에도
    부모가 워커를 끝낸다. 취소된 잡의 재처리 판정이 페이지 시간 상한까지 취소를 무시하지 않게."""
    _check_cancel(should_cancel)
    return _isolated_page(
        "app.pipeline.fidelity:evaluate_raw_page_local", pdf_path, page_number,
        (raw_page,), should_cancel, task_polls_cancel=False,
    )
