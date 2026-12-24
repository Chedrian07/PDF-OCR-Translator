"""청크 단위 모델 출력을 잡 단위 최종 결과로 병합.

입력 규약(엔진 출력, base.py 참조):
- multi 청크: `<PAGE>` 구분 마크다운 + chunk_dir/images/page_{i}_{k}.jpg
  + chunk_dir/result_with_boxes_{i}.jpg  (i는 청크 내 0-based)
- single 청크: 페이지 1장 마크다운 + chunk_dir/images/{k}.jpg
  + chunk_dir/result_with_boxes.jpg

출력(잡 디렉터리, ARCHITECTURE.md §4):
- images/p{글로벌페이지:04d}_{k}.jpg  (1-based)
- layout/page_{글로벌페이지:04d}.jpg
- result.md — 페이지들을 page_separator로 join (청크 완료 시마다 부분 갱신)
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .artifacts import layout_has_text_blocks
from .fidelity import normalize as _comparable_text
from .layout import CONTROL_TAG
from .page_index import write_index

logger = logging.getLogger(__name__)

_IMG_MULTI = re.compile(r"!\[\]\(images/page_(\d+)_(\d+)\.jpg\)")
_IMG_SINGLE = re.compile(r"!\[\]\(images/(\d+)\.jpg\)")
_GLOBAL_IMAGE = re.compile(r"!\[\]\(images/(p\d+_(?:x\d+_)?\d+\.jpg)\)")
_FILE_MULTI = re.compile(r"^page_(\d+)_(\d+)\.jpg$")
_FILE_SINGLE = re.compile(r"^(\d+)\.jpg$")
_BOXES_FILE = re.compile(r"^result_with_boxes_(\d+)\.jpg$")
_SPECIAL_TOKEN = re.compile(r"<\|[^|>]{0,64}\|>")  # 원본 대조용 정규화 전용 — 본문은 CONTROL_TAG만 지운다
# 코드펜스(``` / ~~~) 여닫이 줄 — 최대 3칸 들여쓰기까지 펜스로 인정(CommonMark)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
# 렌더 단계가 남긴 경고를 잡 경고로 승계할 때의 상한 (runner의 40칸 예산 보호)
_MAX_RENDER_WARNINGS = 5

# ── 모델 페이지 → 물리 페이지 정합 ────────────────────────────────────────
# 마커 과부족은 꼬리에서만 생기지 않는다. 모델이 한 페이지를 둘로 쪼개거나 한
# 페이지를 통째로 건너뛰면 그 **뒤의 모든 페이지**가 한 칸씩 밀린다. 개수만 맞추면
# result.md와 layout.json이 엉뚱한 물리 페이지를 가리키고, PDF 내보내기는 그
# 좌표를 믿고 원문을 영구 리댁션한다(실측: 46p 논문에서 layout 6개 페이지가 밀려
# 23쪽의 프로젝트명 29개가 삭제되고 24쪽 캡션이 그 자리에 찍혔다).
# 그래서 원본 PDF 텍스트 레이어와 내용을 대조해 위치를 정한다.
_ALIGN_PROBE_CHARS = 32     # 대조 프로브 길이
_ALIGN_MIN_PROBE_SRC = 40   # 이보다 짧은 모델 페이지는 정합 판정 대상이 아니다
_ALIGN_MIN_SCORE = 0.34     # 프로브 적중률이 이 미만이면 매칭으로 인정하지 않는다
_ALIGN_MIN_PAGE_CHARS = 80  # 물리 페이지 텍스트가 이보다 짧으면 텍스트 레이어 없음
# 정합을 믿기 위한 최소 매칭 비율(모델·물리 페이지 수 중 작은 쪽 기준). 이보다 적게
# 맞으면 근거가 약하다 — 매칭 안 된 페이지가 앞 페이지에 쌓여 위치 기반보다 나빠진다.
_ALIGN_MIN_MATCHED_SHARE = 0.5
_IMAGE_REF = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HEADING_MARKS = re.compile(r"^#{1,6}[ \t]+", re.MULTILINE)
# 이웃 쪽과 겹친 글로 보기 위한 최소 글자 수 — 짧은 꼬리말·쪽 번호는 우연히도 같다
_OVERLAP_MIN_CHARS = 20
_OVERLAP_MIN_BLOCK = 12
_OVERLAP_BOX_SLACK = 20  # 같은 자리를 두 번 읽은 상자의 오차(0~999)
_OVERLAP_MIN_COVER = 0.5  # 상자의 이만큼이 다른 글에 덮이면 그 자리에는 다른 글이 인쇄돼 있다


def _align_norm(text: str) -> str:
    """대조용 정규화 — 모델만 내는 표기(그라운딩 토큰·그림 참조·HTML 표 태그·LaTeX
    명령)와 공백·구두점·대소문자 차이를 지운다(fidelity.normalize와 같은 글자·숫자 비교).

    예전에는 `<|..|>`와 비단어 문자만 지워 표 페이지의 `<table><tr><td>`가 'tabletrtd…'로,
    `![](images/page_0_1.jpg)`·`\\mathbb`가 글자로 프로브에 남았다. 표·수식·그림 페이지가
    임계 미만으로 떨어져 앞 페이지에 붙고 제자리는 비었다(실측 TurboQuant 6쪽은 자기
    물리 페이지에 대해서도 0.33).
    """
    text = _SPECIAL_TOKEN.sub(" ", text or "")
    return _comparable_text(_IMAGE_REF.sub(" ", text))


def _probe_score(model_text: str, page_text: str) -> float:
    """모델 페이지 본문이 이 물리 페이지에서 얼마나 확인되는가 (0..1)."""
    if len(model_text) < _ALIGN_MIN_PROBE_SRC or not page_text:
        return 0.0
    step = _ALIGN_PROBE_CHARS
    probes = [
        model_text[i : i + step]
        for i in range(0, max(1, len(model_text) - step + 1), step)
    ]
    probes = [p for p in probes if len(p) == step][:24]  # 앞부분 표본으로 충분
    if not probes:
        return 0.0
    return sum(1 for p in probes if p in page_text) / len(probes)


def _bare(text: str) -> str:
    """Markdown과 블록 본문을 글자 그대로 비교하기 위해 공백과 제목 표시만 뺀 글."""
    return "".join(_HEADING_MARKS.sub("", text).split())


def overlapping_blocks(blocks: list[dict], reread: list[dict], *, at_end: bool) -> int:
    """쪽의 끝(at_end)이나 처음에서 다시 읽은 이웃 쪽과 글자 그대로 겹치는 블록 수.

    페이지 표시가 늦으면 뒤쪽의 **첫** 글이 앞쪽 끝에, 이르면 앞쪽의 **마지막** 글이 뒤쪽 처음에
    붙는다. 이웃 쪽의 그 자리에서 시작하는(끝나는) 글만 세므로 두 쪽에 다 있는 머리말·꼬리말은
    걸리지 않는다. 그림이 섞이면 거기서 멈춘다."""
    page = "".join(_bare(str(b.get("content") or "")) for b in reread)
    text, found = "", 0
    for count, block in enumerate(reversed(blocks) if at_end else blocks, 1):
        if "image" in block or len(text) > len(page):
            break
        content = _bare(str(block.get("content") or ""))
        text = content + text if at_end else text + content
        if len(text) >= _OVERLAP_MIN_CHARS and (
            page.startswith(text) if at_end else page.endswith(text)
        ):
            found = count
    return found


def _same_places(blocks: list[dict], reread: list[dict]) -> bool:
    """blocks가 모두 다시 읽은 쪽에서 같은 글이 있는 자리의 것인가.

    표시가 어긋나 붙은 글은 제 쪽의 좌표를 그대로 갖는다. 두 쪽에 따로 인쇄된 같은 글(앞쪽의 끝줄과
    뒤쪽의 첫 줄)은 자리가 다르다 — 그림으로 인쇄돼 원본 글자로는 가릴 수 없는 것도 갈라낸다."""
    slack = _OVERLAP_BOX_SLACK

    def at_same_place(block: dict) -> bool:
        x0, y0, x1, y1 = block["bbox"]
        text = _bare(str(block.get("content") or ""))
        return any(
            text in _bare(str(other.get("content") or ""))
            and other["bbox"][0] - slack <= x0 and other["bbox"][1] - slack <= y0
            and x1 <= other["bbox"][2] + slack and y1 <= other["bbox"][3] + slack
            for other in reread
        )

    return all(at_same_place(block) for block in blocks)


def _is_own(text: str, source: str, rest: str) -> bool:
    """이 쪽의 원본에 있고 나머지 블록이 아직 내지 않은 글인가(모두 _align_norm한 글)."""
    return source.count(text) > rest.count(text)


def _covered(box: list[int], others: list[list[int]]) -> float:
    """box의 넓이 가운데 others에 덮인 비율."""
    x0, y0, x1, y1 = box
    shared = sum(
        max(0, min(x1, right) - max(x0, left)) * max(0, min(y1, bottom) - max(y0, top))
        for left, top, right, bottom in others
    )
    return shared / max(1, (x1 - x0) * (y1 - y0))


def _in_source(block: dict, source: str) -> bool:
    """블록의 글이 그 쪽의 원본 글자에서 확인되는가."""
    text = _align_norm(str(block.get("content") or ""))
    return bool(text) and (text in source or _probe_score(text, source) >= _ALIGN_MIN_SCORE)


def is_misplaced(
    blocks: list[dict], rest: list[dict], source: str, reread: list[dict], reread_source: str,
) -> bool:
    """이웃 쪽(reread)과 글자가 같은 blocks가 이 쪽에 인쇄된 것일 수 없는가.

    이 쪽의 원본 글자(source)에 없다는 것만으로는 모자란다 — 그림으로 인쇄된 머리말·꼬리말은 어느
    쪽의 원본 글자에도 없고 쪽마다 같은 자리에 있다. 이웃 쪽의 원본 글자(reread_source)에는 있고,
    그 자리마다 이 쪽의 다른 글(rest 가운데 원본에서 확인된 것)이 인쇄돼 있을 때만 참이다. 이웃
    쪽에 그 글 말고 글이 거의 없으면 본문 위에 찍힌 줄일 수도 있어 거짓이다."""
    size, whole = (
        sum(len(_bare(str(b.get("content") or ""))) for b in some) for some in (blocks, reread)
    )
    if whole - size < _OVERLAP_MIN_CHARS or not _same_places(blocks, reread):
        return False
    printed = [block["bbox"] for block in rest if _in_source(block, source)]
    return all(
        _in_source(block, reread_source) and _covered(block["bbox"], printed) >= _OVERLAP_MIN_COVER
        for block in blocks
    )


def owns_any(blocks: list[dict], rest: list[dict], source: str) -> bool:
    """blocks 가운데 이 쪽의 원본(source)에 있는 글이 하나라도 있는가."""
    others = _align_norm("\n".join(str(b.get("content") or "") for b in rest))
    texts = (_align_norm(str(b.get("content") or "")) for b in blocks)
    return any(_is_own(text, source, others) for text in texts if text)


def seems_overlapping(
    blocks: list[dict], reread: list[dict], source: str, *, at_end: bool,
) -> bool:
    """쪽의 끝(처음)에 다시 읽은 이웃 쪽의 앞부분(뒷부분) 글이 남은 것으로 보이는가.

    글자가 조금 다르게 읽힌 겹침까지 찾는 느슨한 판정 — 지우는 근거로는 쓰지 않는다."""
    page = _align_norm("\n".join(str(b.get("content") or "") for b in reread))
    texts = [_align_norm(str(b.get("content") or "")) for b in blocks]
    for i in reversed(range(len(texts))) if at_end else range(len(texts)):
        text = texts[i]
        if len(text) < _OVERLAP_MIN_BLOCK:
            continue
        # 긴 블록은 글자 몇 개가 달라도 대부분의 조각이 그대로 있다
        if text not in page and _probe_score(text, page) < _ALIGN_MIN_MATCHED_SHARE:
            return False
        others = "\n".join(texts[:i] + texts[i + 1:])
        if _is_own(text, source, others) or (
            text not in source and _probe_score(text, source) >= _ALIGN_MIN_SCORE
        ):
            return False
        pieces = [text] if text in page else [
            text[j:j + _ALIGN_PROBE_CHARS] for j in range(0, len(text), _ALIGN_PROBE_CHARS)
        ]
        at = next(found for found in map(page.find, pieces) if found >= 0)
        if (at < len(page) / 2) == at_end:
            return True
    return False


def _without_edge(markdown: str, text: str, *, at_end: bool) -> str | None:
    """markdown의 끝(처음)에서 text(_bare한 글)만큼의 줄을 뺀 나머지. 줄 단위로 맞지 않으면 None."""
    lines = markdown.split("\n")
    edge, size, count = [], 0, 0
    while size < len(text) and count < len(lines):
        count += 1
        edge.append(_bare(lines[-count] if at_end else lines[count - 1]))
        size += len(edge[-1])
    if "".join(reversed(edge) if at_end else edge) != text:
        return None
    return "\n".join(lines[:-count] if at_end else lines[count:]).strip()


def align_model_pages(model_texts: list[str], page_texts: list[str]) -> list[int | None]:
    """모델이 낸 k번째 페이지 → 물리 페이지의 로컬 인덱스 (없으면 None).

    두 수열 모두 문서 순서라 단조 정합이다. 양쪽 건너뛰기를 허용하는 DP로
    총 적중률을 최대화한다. 순수 함수 — tests/test_merge.py에서 직접 검증한다.
    """
    n, m = len(model_texts), len(page_texts)
    if not n or not m:
        return [None] * n
    score = [
        [_probe_score(model_texts[k], page_texts[i]) for i in range(m)] for k in range(n)
    ]
    NEG = float("-inf")
    # best[k][i] = 모델 0..k-1을 물리 0..i-1에 단조 배치했을 때의 최대 점수
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    for k in range(n + 1):
        for i in range(m + 1):
            if k == 0 and i == 0:
                continue
            cand = []
            if k > 0:
                cand.append((best[k - 1][i], ("skip_model", k - 1, None)))  # 모델 페이지 미배치
            if i > 0:
                cand.append((best[k][i - 1], ("skip_page", None, i - 1)))   # 물리 페이지 비움
            if k > 0 and i > 0 and score[k - 1][i - 1] >= _ALIGN_MIN_SCORE:
                cand.append((
                    best[k - 1][i - 1] + score[k - 1][i - 1],
                    ("match", k - 1, i - 1),
                ))
            if not cand:
                best[k][i] = NEG
                continue
            best[k][i], back[k][i] = max(cand, key=lambda c: c[0])
    out: list[int | None] = [None] * n
    k, i = n, m
    while k > 0 or i > 0:
        step = back[k][i]
        if step is None:
            break
        kind, mk, pi = step
        if kind == "match":
            out[mk] = pi
            k, i = k - 1, i - 1
        elif kind == "skip_model":
            k -= 1
        else:
            i -= 1
    return out


def assign_slots(
    mapping: list[int | None],
    num_pages: int,
    score: "Callable[[int, int], float] | None" = None,
) -> list[int]:
    """정합 결과(모델 페이지 k → 물리 슬롯 또는 None)를 모든 모델 페이지의 슬롯으로 채운다.

    1. 단조 갭 채우기: 앞뒤 매칭(또는 청크 양 끝) 사이의 미매칭 모델 페이지 수가 그
       사이 빈 슬롯 수와 같으면 순서대로 채운다 — 표·수식 페이지가 대조에 실패해도
       양옆이 맞으면 제자리를 찾는다(예: [0, None, 2] → 가운데는 1).
    2. 그래도 남은 미매칭 페이지는 **버리지 않고** 이웃 매칭 페이지에 붙인다. 기본은
       앞쪽(앞이 없으면 첫 슬롯)이고, score(k, slot)가 주어지면 연속 구간을 앞·뒤로 한
       번만 나누는 분할점 중 점수 합이 가장 큰 쪽을 고른다 — 둘로 쪼개진 페이지의 앞
       절반이 이전 페이지에 붙던 것을 막는다(순서는 단조로 유지된다).
    내용 손실 없이 물리 페이지 수를 정확히 지킨다.
    """
    n = len(mapping)
    slots: list[int | None] = [
        m if m is not None and 0 <= m < num_pages else None for m in mapping
    ]
    anchors = [(k, slots[k]) for k in range(n) if slots[k] is not None]
    bounds = [(-1, -1), *anchors, (n, num_pages)]
    for (ka, sa), (kb, sb) in zip(bounds, bounds[1:]):
        gap_models = range(ka + 1, kb)
        gap_slots = range(sa + 1, sb)
        if len(gap_models) and len(gap_models) == len(gap_slots):
            for k, slot in zip(gap_models, gap_slots):
                slots[k] = slot

    k = 0
    while k < n:
        if slots[k] is not None:
            k += 1
            continue
        run_end = k
        while run_end < n and slots[run_end] is None:
            run_end += 1
        run = list(range(k, run_end))
        prev = next((slots[i] for i in range(k - 1, -1, -1) if slots[i] is not None), None)
        nxt = slots[run_end] if run_end < n else None
        before = prev if prev is not None else 0
        split = len(run)  # 분할점: run[:split]은 앞, run[split:]은 뒤
        if score is not None and nxt is not None and nxt != before:
            best = None
            for t in range(len(run), -1, -1):  # 동점이면 앞쪽(예전 동작)을 고른다
                total = sum(score(i, before) for i in run[:t]) + sum(
                    score(i, nxt) for i in run[t:]
                )
                if best is None or total > best:
                    best, split = total, t
        for pos, i in enumerate(run):
            slots[i] = before if pos < split else nxt
        k = run_end
    return [int(slot) for slot in slots]


def _place(items: list, slots: list[int], num_pages: int, joiner: str) -> list:
    """슬롯 배정대로 항목들을 물리 페이지 자리에 모은다(같은 슬롯은 joiner로 잇는다)."""
    placed: list[list] = [[] for _ in range(num_pages)]
    for item, target in zip(items, slots):
        if 0 <= target < num_pages:
            placed[target].append(item)
    return [joiner.join(str(x) for x in s) if s else "" for s in placed]


def place_by_alignment(
    items: list, mapping: list[int | None], num_pages: int, joiner: str
) -> list:
    """정합 결과대로 모델 페이지들을 물리 페이지 자리에 배치한다(`assign_slots` 규칙)."""
    padded = list(mapping[: len(items)]) + [None] * max(0, len(items) - len(mapping))
    return _place(items, assign_slots(padded, num_pages), num_pages, joiner)


def split_pages(markdown: str) -> list[str]:
    """`<PAGE>` 마커로 분리. 첫 마커 이전의 공백은 버린다."""
    parts = markdown.split("<PAGE>")
    if parts and not parts[0].strip():
        parts = parts[1:]
    return [p.strip() for p in parts]


def keep_leading_pages(chunk_dir: Path, keep: int) -> None:
    """multi 청크 산출물에서 앞 keep쪽(모델 페이지 0..keep-1)의 것만 남긴다.

    MAX_LENGTH에서 잘린 청크는 이미 끝난 앞 페이지를 살리고 나머지만 페이지별로
    다시 처리한다. 잘린 페이지·시작도 못 한 페이지의 크롭·오버레이·원출력이 남아
    있으면 add_chunk가 그것들을 마지막 보존 페이지로 접어 넣어 엉뚱한 그림이 붙는다.
    """
    images = chunk_dir / "images"
    if images.is_dir():
        for f in list(images.iterdir()):
            m = _FILE_MULTI.match(f.name)
            if m and int(m.group(1)) >= keep:
                f.unlink(missing_ok=True)
    if chunk_dir.is_dir():
        for f in list(chunk_dir.iterdir()):
            m = _BOXES_FILE.match(f.name)
            if m and int(m.group(1)) >= keep:
                f.unlink(missing_ok=True)
    raw_path = chunk_dir / "raw_pages.json"
    if raw_path.is_file():
        try:
            raw = json.loads(raw_path.read_text(encoding="utf-8"))["pages"]
        except Exception:  # noqa: BLE001 — 깨진 원출력은 레이아웃 없이 병합된다
            raw = None
        if isinstance(raw, list):
            kept = [str(p) for p in raw[:keep]] + [""] * max(0, keep - len(raw))
            _atomic_write_json(raw_path, {"pages": kept})
        else:
            raw_path.unlink(missing_ok=True)


def load_title_levels(chunk_dir: Path) -> list[list]:
    """title_levels.json — 페이지마다 제목 순서대로 모델이 준 깊이. 없거나 깨졌으면 빈 목록."""
    try:
        levels = json.loads((chunk_dir / "title_levels.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(levels, list):
        return []
    return [page if isinstance(page, list) else [] for page in levels]


def _global_image_name(global_page: int, k: int | str) -> str:
    return f"p{global_page:04d}_{k}.jpg"


def _refined_figure_bbox(meta) -> list[float] | None:
    """Convert explicitly refined crop pixels to layout units, or abstain.

    Older/unrefined boxes intentionally retain the model's normalized geometry.
    Refined metadata is an optional artifact; malformed values must not replace
    valid model coordinates or reach layout/PDF coordinate arithmetic.
    """
    if not isinstance(meta, dict) or meta.get("refined") is not True:
        return None
    keys = ("x1", "y1", "x2", "y2", "image_width", "image_height")
    try:
        values = [meta[key] for key in keys]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
            return None
        x1, y1, x2, y2, width, height = (float(v) for v in values)
    except (KeyError, OverflowError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2, width, height)):
        return None
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    return [x1 / width * 999, y1 / height * 999, x2 / width * 999, y2 / height * 999]


def _fold_local_page(chunk: "ChunkResult", local_page: int) -> tuple[int, str]:
    """청크 내 로컬 페이지 → (글로벌 페이지, 파일명 접두사).

    모델이 마커를 초과 생성하면 add_chunk가 초과 페이지를 마지막 페이지로 합친다.
    파일 이름도 같은 규칙으로 접어야 한다 — 접지 않으면 초과분이
    `start_page + local`로 계산돼 **다음 청크의 글로벌 페이지 네임스페이스**를
    침범하고, 다음 청크가 같은 이름으로 덮어써 엉뚱한 그림이 표시된다.
    접힌 파일은 접두사(`x{local}_`)로 구분해 청크 안에서도 충돌하지 않게 한다.
    """
    last = max(0, chunk.num_pages - 1)
    if local_page <= last:
        return chunk.start_page + local_page, ""
    return chunk.start_page + last, f"x{local_page}_"


def _neutralized_marker(core: str) -> str:
    """구분자 코어 줄을 렌더 결과는 유지하되 리터럴 일치는 깨는 형태로 바꾼다."""
    body = core.strip()
    if len(body) >= 3 and body[0] in "-*_" and set(body) == {body[0]}:
        # 마크다운 구분선 — 다른 구분선 문자로 바꿔도 렌더 결과(수평선)가 같다
        alt = "*" if body[0] != "*" else "-"
        return core.replace(body, alt * len(body))
    return core + " "  # 그 외 구분자: 후행 공백으로 리터럴 일치만 깬다


def _fenced_lines(lines: list[str]) -> list[bool]:
    """각 줄이 코드펜스 **내부**인지 여부 (펜스 줄 자체는 False).

    펜스 안의 텍스트는 렌더 결과가 곧 원문이라 `---`→`***` 치환이 곧 내용 변조다
    (YAML 문서 구분자·구분선 예제가 조용히 깨진다). 페이지 단위로 판정하므로
    닫히지 않은 펜스는 그 페이지 끝까지만 영향을 준다.
    """
    inside: list[bool] = []
    opener: str | None = None
    for line in lines:
        m = _FENCE.match(line)
        if opener is None:
            # 여는 펜스: 백틱 펜스의 info string에는 백틱이 올 수 없다(CommonMark)
            if m is not None and not (m.group(1)[0] == "`" and "`" in m.group(2)):
                opener = m.group(1)
            inside.append(False)
            continue
        closing = (
            m is not None
            and m.group(1)[0] == opener[0]
            and len(m.group(1)) >= len(opener)
            and not m.group(2).strip()      # 닫는 펜스는 info string을 갖지 않는다
        )
        inside.append(not closing)
        if closing:
            opener = None
    return inside


def _neutralize_separator(page_md: str, page_separator: str) -> str:
    """페이지 본문에서 page_separator와 리터럴로 충돌하는 줄을 무해화한다.

    새 작업은 별도 페이지 인덱스를 사용한다. 구분자만 아는 기존 Markdown 독자를 위해
    문서 안의 수평선도 가능한 한 구분자와 구별한다.
    OCR이 각주선·구분선을 `---` 한 줄로 뱉기만 해도 그 뒤 모든 페이지 인덱스가
    경고 없이 밀려 엉뚱한 페이지가 Q&A 컨텍스트로 들어간다.

    실제로 충돌할 수 있는 줄만 바꾼다 — 구분자가 요구하는 빈 줄 패딩까지 갖춘
    경우. 덕분에 setext 제목의 밑줄(`제목` 다음 줄의 `---`)은 건드리지 않는다.

    코드펜스 **안**에서는 구분선 문자 치환(`---`→`***`)을 쓰지 않는다 — 펜스 안은
    렌더 결과가 곧 원문이라 문자를 바꾸면 YAML 문서 구분자·구분선 예제가 조용히
    깨진다(result.md 포터빌리티 계약 위반). 대신 후행 공백만 붙여 리터럴 일치를
    깬다 — 렌더·YAML 의미는 보존되면서 페이지 경계 불변식은 그대로 지켜진다.
    """
    core = page_separator.strip("\n")
    if not core or "\n" in core:
        # 여러 줄짜리 코어를 가진 구분자는 줄 단위 무해화 대상이 아니다
        return page_md
    safe = _neutralized_marker(core)
    if safe == core:
        return page_md
    lines = page_md.split("\n")
    fenced = _fenced_lines(lines)
    prev_needs_blank = page_separator.startswith("\n\n")
    next_needs_blank = page_separator.endswith("\n\n")
    out = list(lines)
    for i, line in enumerate(lines):
        if line != core:
            continue
        # 페이지 양끝은 join이 구분자의 빈 줄을 붙여 주므로 "빈 줄"로 친다
        prev_ok = not prev_needs_blank or i == 0 or not lines[i - 1].strip()
        next_ok = not next_needs_blank or i == len(lines) - 1 or not lines[i + 1].strip()
        if prev_ok and next_ok:
            out[i] = core + " " if fenced[i] else safe
    return "\n".join(out)


def _clean(page_md: str, page_separator: str = "") -> str:
    page_md = CONTROL_TAG.sub("", page_md).strip()
    # 홀로 있는 CR은 Markdown 파서만 줄바꿈으로 센다 — 번역 조립의 줄 범위가 밀린다
    page_md = re.sub(r"\r(?!\n)", "\n", page_md)
    if page_separator:
        page_md = _neutralize_separator(page_md, page_separator)
    return page_md


def _atomic_write_json(path: Path, obj, indent: int | None = None) -> None:
    """tmp에 쓰고 원자적으로 교체 — 크래시 타이밍에도 파손 파일이 남지 않는다.
    단일 워커 스레드 전용이라 고정 tmp 이름으로 충분하다 (API 스레드의 폰트
    백필은 요청별 고유 tmp를 쓰므로 이름이 겹치지 않는다)."""
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=indent), encoding="utf-8")
    os.replace(tmp, path)


def _render_warnings(job_dir: Path) -> list[str]:
    """렌더 단계(pdf.render_pdf_pages)가 남긴 경고를 잡 경고로 승계한다.

    페이지 렌더 실패는 흰 페이지로 격리되는데, 렌더는 잡 경고 채널(=이 병합기)이
    만들어지기 **전**에 끝나므로 pages/render_warnings.json이 유일한 인계 지점이다.
    승계하지 않으면 흰 페이지에서 나온 빈 결과가 quality.state="ok"로 남아
    사용자가 정상 변환으로 오인한다.
    """
    path = job_dir / "pages" / "render_warnings.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [str(m) for m in data[:_MAX_RENDER_WARNINGS]]


@dataclass(frozen=True)
class SlotAlignment:
    """모델 페이지 k → 물리 슬롯(청크 내 0-based) — 원본 본문과 대조해 호출자가 이미 정한 배치.

    matched는 그 근거, 즉 대조로 직접 매칭된 모델 페이지 수다(나머지는 assign_slots가 채웠다).
    """

    slots: tuple[int, ...]
    matched: int


@dataclass
class ChunkResult:
    chunk_dir: Path
    start_page: int  # 글로벌 1-based
    num_pages: int
    markdown: str
    single: bool = False
    # 호출자가 정한 배치(잘린 청크의 앞부분 — completed_prefix). 주어지면 add_chunk가 다시
    # 정합하지 않고 이 배치를 쓴다. None이면 add_chunk가 마커 수를 보고 스스로 정한다.
    alignment: SlotAlignment | None = None


@dataclass(frozen=True)
class CompletedPrefix:
    """MAX_LENGTH에서 잘린 multi 출력 중 그대로 살릴 앞부분 (runner의 잘림 복구).

    pages: 끝까지 생성됐다고 볼 수 있는 앞 **물리** 페이지 수 — 그 뒤(잘린 페이지부터)는
    페이지별로 다시 처리한다. 0이면 청크 전체를 다시 처리한다.
    segments: 그 페이지들에 놓일 앞 모델 세그먼트(`<PAGE>` 구분 출력의 앞부분). 모델이
    페이지를 쪼갰으면 pages보다 많을 수 있다.
    alignment: 원본 본문과 대조해 정한 세그먼트 → 슬롯 배치. 위치 그대로(k번째 세그먼트 =
    k번째 페이지)면 None.
    """

    pages: int = 0
    segments: tuple[str, ...] = ()
    alignment: SlotAlignment | None = None

    @property
    def markdown(self) -> str:
        return "<PAGE>\n" + "\n<PAGE>\n".join(self.segments) if self.segments else ""


@dataclass(frozen=True)
class _Placement:
    """multi 청크의 모델 페이지 k → 물리 슬롯·크롭 파일명 접두사.

    크롭·참조·layout 이름은 전부 **물리 슬롯**으로 짓는다(`p{start+slot}_{prefix}{j}`).
    예전에는 정렬이 페이지를 옮겨도 모델 인덱스로 지어, 충실도 게이트가 빈 P쪽을 단독
    재처리해 교체(replace_page → `p{P}_*` 삭제)하면 실제로는 P+1쪽 것인 그림이 지워지고
    P쪽 새 크롭으로 덮였다. 한 슬롯에 모델 페이지가 여럿 모이면 두 번째부터 `x{k}_`
    접두사로 구분한다(초과 마커 접기와 같은 규칙).
    moved[k]: 정렬이 모델 페이지 k를 다른 슬롯으로 옮겼다 — 벤더는 크롭을 **입력
    래스터 k**에서 잘랐으므로 그 크롭은 엉뚱한 페이지의 그림이다(다시 잘라야 한다).
    """

    slots: tuple[int, ...]
    prefixes: tuple[str, ...]
    moved: tuple[bool, ...]

    @classmethod
    def build(cls, slots: list[int], moved: list[bool]) -> "_Placement":
        prefixes: list[str] = []
        seen: set[int] = set()
        for k, slot in enumerate(slots):
            prefixes.append("" if slot not in seen else f"x{k}_")
            seen.add(slot)
        return cls(tuple(slots), tuple(prefixes), tuple(moved))


class IncrementalMerger:
    def __init__(self, job_dir: Path, page_separator: str, out_dir: Path | None = None) -> None:
        self.job_dir = job_dir
        # 결과를 쓰는 곳 — 입력(pages/·source.pdf)은 언제나 job_dir에서 읽는다
        self.out_dir = out_dir or job_dir
        self.page_separator = page_separator
        self.images_dir = self.out_dir / "images"
        self.layout_dir = self.out_dir / "layout"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.layout_dir.mkdir(parents=True, exist_ok=True)
        self.pages_md: list[str] = []
        # 렌더 단계의 경고(흰 페이지 대체 등)를 잡 경고의 첫 항목으로 승계한다
        self.warnings: list[str] = _render_warnings(job_dir)
        # 잡 참고(정보성 메모) — 내용·품질에는 문제가 없는 처리 경위(페이지별 재처리로
        # 복구됨, 충실도 재처리 채택·측정 한계 등). warnings(실제 품질 저하)와 분리해야
        # quality.state가 복구에 성공한 잡까지 'degraded'로 보이지 않는다.
        self.notices: list[str] = []
        # 글로벌 이미지명 → figure bbox 메타 (벤더 P13의 boxes.json — 렌더 폭 계산용)
        self.figure_boxes: dict[str, dict] = {}
        # 레이아웃 뷰용 페이지 블록 (벤더 P14의 raw_pages.json → layout.json)
        self.layout_pages: list[dict] = []
        # 텍스트 블록 좌표를 실제로 받은 페이지가 하나라도 있었는가
        # (없으면 layout.json 미생성 — image 블록만으로는 세우지 않는다)
        self.has_layout_data = False
        # 끝내 읽지 못해 자리표시자로 남긴 페이지(1부터)
        self.failed_pages: set[int] = set()

    # ── 파일 이동 ──────────────────────────────────────────────

    def _load_chunk_boxes(self, chunk: ChunkResult) -> dict:
        p = chunk.chunk_dir / "boxes.json"
        if not p.is_file():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _crop_name(self, chunk: ChunkResult, placement: _Placement | None, k: int, j) -> str:
        """모델 페이지 k의 j번째 크롭 → 글로벌 이미지명(물리 슬롯 기준)."""
        if chunk.single:
            return _global_image_name(chunk.start_page, j)
        if placement is not None and k < len(placement.slots):
            return _global_image_name(
                chunk.start_page + placement.slots[k], f"{placement.prefixes[k]}{j}"
            )
        global_page, prefix = _fold_local_page(chunk, k)
        return _global_image_name(global_page, f"{prefix}{j}")

    def _recrop_moved_pages(
        self, chunk: ChunkResult, placement: _Placement, raw_pages: list
    ) -> set[tuple[int, int]]:
        """정렬이 옮긴 모델 페이지의 그림을 **물리 슬롯의 래스터**에서 다시 자른다.

        벤더는 모델 페이지 k의 그림 좌표로 입력 래스터 k를 잘랐다 — 페이지가 옮겨졌으면
        그 크롭은 다른 페이지의 픽셀이다. 원출력의 image 블록 좌표(0–999)로 벤더와
        같은 계산(int(v/999*크기))을 해 슬롯 래스터에서 자른다. 래스터나 원출력이 없으면
        벤더 크롭을 그대로 쓴다(best-effort). 반환: 다시 자른 (k, crop_index).
        """
        from PIL import Image

        from ..engine.figure_geometry import refine_figure_box
        from .layout import parse_page_blocks

        done: set[tuple[int, int]] = set()
        for k, moved in enumerate(placement.moved):
            if not moved or k >= len(raw_pages) or not raw_pages[k]:
                continue
            slot_page = chunk.start_page + placement.slots[k]
            raster = self.job_dir / "pages" / f"page_{slot_page:04d}.png"
            if not raster.is_file():
                continue
            try:
                figures = [
                    b for b in parse_page_blocks(str(raw_pages[k])) if "crop_index" in b
                ]
            except Exception:  # noqa: BLE001 — 기형 원출력: 벤더 크롭 유지(경고는 _page_blocks)
                continue
            if not figures:
                continue
            try:
                with Image.open(raster) as im:
                    im = im.convert("RGB")
                    width, height = im.size
                    for b in figures:
                        x1, y1, x2, y2 = (float(v) for v in b["bbox"])
                        box = (
                            max(0, min(width, int(x1 / 999 * width))),
                            max(0, min(height, int(y1 / 999 * height))),
                            max(0, min(width, int(x2 / 999 * width))),
                            max(0, min(height, int(y2 / 999 * height))),
                        )
                        if box[2] <= box[0] or box[3] <= box[1]:
                            continue
                        original_box = box
                        box = refine_figure_box(im, box)
                        name = self._crop_name(chunk, placement, k, b["crop_index"])
                        im.crop(box).save(self.images_dir / name)
                        self.figure_boxes[name] = {
                            "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                            "image_width": width, "image_height": height,
                        }
                        if box != original_box:
                            self.figure_boxes[name]["refined"] = True
                        done.add((k, int(b["crop_index"])))
            except Exception:  # noqa: BLE001 — 다시 자르기 실패는 벤더 크롭으로 폴백
                continue
        return done

    def _move_chunk_files(
        self,
        chunk: ChunkResult,
        placement: _Placement | None = None,
        recropped: set[tuple[int, int]] | frozenset = frozenset(),
    ) -> None:
        chunk_boxes = self._load_chunk_boxes(chunk)
        img_src = chunk.chunk_dir / "images"
        if img_src.is_dir():
            for f in sorted(img_src.iterdir()):
                if chunk.single:
                    m = _FILE_SINGLE.match(f.name)
                    if not m:
                        continue
                    dest = self.images_dir / self._crop_name(chunk, None, 0, m.group(1))
                else:
                    m = _FILE_MULTI.match(f.name)
                    if not m:
                        continue
                    k, j = int(m.group(1)), m.group(2)
                    if (k, int(j)) in recropped:
                        f.unlink(missing_ok=True)  # 엉뚱한 래스터의 크롭 — 다시 잘랐다
                        continue
                    dest = self.images_dir / self._crop_name(chunk, placement, k, j)
                meta = chunk_boxes.get(f.name)
                if isinstance(meta, dict):
                    self.figure_boxes[dest.name] = meta
                shutil.move(str(f), str(dest))
        self._write_boxes()

        if chunk.single:
            boxes = chunk.chunk_dir / "result_with_boxes.jpg"
            if boxes.is_file():
                shutil.move(str(boxes), str(self.layout_dir / f"page_{chunk.start_page:04d}.jpg"))
        else:
            for f in sorted(chunk.chunk_dir.glob("result_with_boxes_*.jpg")):
                m = _BOXES_FILE.match(f.name)
                if m:
                    k = int(m.group(1))
                    if k >= chunk.num_pages:
                        continue  # 초과 생성분 — 마지막 페이지의 오버레이를 덮지 않는다
                    if placement is not None and k < len(placement.slots) and (
                        placement.moved[k] or placement.prefixes[k]
                    ):
                        # 벤더는 오버레이를 입력 래스터 k에 그렸다 — 옮겨진 페이지의
                        # 박스가 엉뚱한 페이지 위에 그려진 그림이라 쓰지 않는다
                        continue
                    shutil.move(
                        str(f),
                        str(self.layout_dir / f"page_{chunk.start_page + k:04d}.jpg"),
                    )

    def _write_boxes(self) -> None:
        # 비었을 때도 파일이 이미 있으면 갱신해야 한다 — 마지막 그림이 사라진 뒤
        # (replace_page의 _drop_page_artifacts) 옛 항목이 그대로 남으면 레이아웃
        # 뷰가 없는 크롭을 그리려 한다.
        if self.figure_boxes or (self.images_dir / "boxes.json").is_file():
            # 원자적 교체 — API 스레드(/html의 _load_figure_boxes)가 기록 중인 파일을
            # 반쯤 읽는 일이 없게 (비원자 기록은 torn read → 풀폭 폴백을 유발했다)
            _atomic_write_json(self.images_dir / "boxes.json", self.figure_boxes, indent=1)

    # ── 레이아웃 뷰 (Phase B — 부가 산출물, 결측 시 조용히 스킵) ─────────

    def _page_size(self, global_page: int) -> tuple[int, int]:
        p = self.job_dir / "pages" / f"page_{global_page:04d}.png"
        try:
            from PIL import Image

            with Image.open(p) as im:
                return im.size
        except Exception:
            return (1000, 1414)  # A4 비율 폴백

    def _load_raw_pages(self, chunk: ChunkResult) -> list:
        """청크의 raw_pages.json(벤더 P14 계약). 좌표 데이터 **유무** 판정은 여기서
        하지 않는다 — `['']`나 image det뿐인 원출력도 비어 있지 않은 리스트라, 여기서
        has_layout_data를 세우면 텍스트 좌표가 없는 잡도 layout.json을 남긴다.
        판정은 파싱된 블록을 보는 `_note_layout_data`가 맡는다."""
        raw_path = chunk.chunk_dir / "raw_pages.json"
        if not raw_path.is_file():
            return []
        try:
            raw_pages = json.loads(raw_path.read_text(encoding="utf-8"))["pages"]
        except Exception:
            return []
        if not isinstance(raw_pages, list) or not raw_pages:
            return []
        return raw_pages

    def _note_layout_data(self, pages: list[dict]) -> None:
        """파싱된 페이지에 텍스트 블록이 있으면 '좌표 데이터를 받았다'로 기록한다.

        image 블록만 있는 페이지(figure_only 엔진·그림 전용 페이지)나 빈 페이지만으로는
        layout.json을 만들지 않는다 — 그런 layout은 facsimile HTML·번역 PDF에서 원문
        래스터만 남기는 '텍스트 없는 레이아웃'이다(artifacts.has_usable_layout과 같은 기준).
        """
        if not self.has_layout_data and layout_has_text_blocks(pages):
            self.has_layout_data = True

    def _source_page_texts(self, start_page: int, num_pages: int) -> list[str]:
        """start_page부터 num_pages개 물리 페이지의 원본 텍스트 (정합 대조용, 정규화됨).

        텍스트 레이어가 없는 스캔 PDF면 빈 목록 — 호출자는 기존 위치 기반
        동작으로 안전하게 되돌아간다. 원문은 PDF 워커에서 페이지마다 읽는다(pdf.page_plain_texts
        — 적대적 페이지가 OCR 워커 스레드·서버 GIL을 붙잡지 않게). 한 페이지라도 시간 상한을
        넘거나 실패하면 정합하지 않는다."""
        from .pdf import page_plain_texts

        try:
            raws = page_plain_texts(
                self.job_dir / "source.pdf",
                [start_page - 1 + local for local in range(num_pages)],
            )
        except Exception:  # noqa: BLE001 — 정합은 선택적 개선이다
            return []
        if raws is None:
            return []
        texts = [_align_norm(raw) for raw in raws]
        return texts if any(len(t) >= _ALIGN_MIN_PAGE_CHARS for t in texts) else []

    def _match_source(
        self, start_page: int, num_pages: int, model_pages: list[str]
    ) -> tuple[list[int | None], list[str], list[str]] | None:
        """모델 페이지들을 원본 물리 페이지와 대조한다 → (매칭, 정규화한 모델 본문, 원본 본문).

        대조할 텍스트 레이어가 없으면(스캔 PDF·추출 실패) None."""
        page_texts = self._source_page_texts(start_page, num_pages)
        if not page_texts:
            return None
        model_texts = [_align_norm(p) for p in model_pages]
        return align_model_pages(model_texts, page_texts), model_texts, page_texts

    @staticmethod
    def _well_matched(mapping: list[int | None], num_pages: int) -> bool:
        """정합을 믿을 만큼 매칭됐는가(모델·물리 페이지 수 중 작은 쪽의 절반 이상).

        대조가 (거의) 실패하면 근거가 약한 재배치는 위치 기반보다 나빠질 수 있다(매칭 안 된
        페이지가 앞 페이지에 쌓이고 제자리가 빈다)."""
        matched = sum(1 for m in mapping if m is not None)
        return matched > 0 and matched >= min(len(mapping), num_pages) * _ALIGN_MIN_MATCHED_SHARE

    def _align_chunk_pages(
        self, chunk: "ChunkResult", model_pages: list[str]
    ) -> tuple[list[int], int] | None:
        """모델 페이지 → 물리 슬롯(모든 모델 페이지)과 매칭 수. 정합할 수 없으면 None
        (호출자는 위치 기반 배치로 돌아간다)."""
        if chunk.single or chunk.num_pages <= 1 or len(model_pages) <= 1:
            return None
        found = self._match_source(chunk.start_page, chunk.num_pages, model_pages)
        if found is None:
            return None
        mapping, model_texts, page_texts = found
        if not self._well_matched(mapping, chunk.num_pages):
            return None
        slots = assign_slots(
            mapping, chunk.num_pages,
            score=lambda k, slot: _probe_score(model_texts[k], page_texts[slot]),
        )
        return slots, sum(1 for m in mapping if m is not None)

    def completed_prefix(
        self, start_page: int, num_pages: int, segments: list[str], *, verify: bool = True
    ) -> CompletedPrefix:
        """잘린 multi 출력(segments — 마지막이 잘린 페이지)에서 그대로 살릴 앞부분을 정한다.

        세그먼트 수만 믿으면 안 된다. 잘리기 전에 모델이 한 페이지를 둘로 쪼갰거나 건너뛰었으면
        '마지막을 뺀 k개 = 앞 k쪽'이 틀린다 — 잘린 페이지 직전 물리 페이지의 본문이 통째로
        버려지고 남긴 페이지는 한 칸씩 밀린다(layout까지 밀려 번역 PDF가 엉뚱한 원문을 지운다).
        앞부분을 '세그먼트 k개 = k쪽'으로 병합하면 개수가 늘 맞아 add_chunk의 마커 수 정합도
        걸리지 않는다. 그래서 텍스트 레이어가 있으면 **잘린 세그먼트까지** 원본과 대조한다:

        - 잘린 세그먼트가 놓이는 물리 페이지부터 다시 처리한다(그 페이지는 끝까지 생성되지
          않았다). 그보다 앞에 아무 세그먼트도 놓이지 않은 페이지(모델이 건너뜀)가 있으면
          거기부터 다시 처리한다.
        - 남기는 세그먼트는 대조한 배치(alignment)대로 병합한다 — 쪼개진 페이지는 한 쪽에 합친다.
        - 대조 근거가 약한데 위치와 어긋나는 매칭이 있으면 아무것도 남기지 않는다(전부 재처리).

        verify=False(페이지 단위 엔진 — 페이지마다 따로 생성해 세그먼트가 곧 페이지다)나
        텍스트 레이어가 없는 스캔 PDF는 위치 그대로(마지막 세그먼트를 뺀 앞 k개 = 앞 k쪽)다.
        """
        total = len(segments)
        positional = (
            CompletedPrefix(total - 1, tuple(segments[: total - 1]))
            if 0 < total - 1 < num_pages else CompletedPrefix()
        )
        if total < 2 or num_pages < 2 or not verify:
            return positional
        found = self._match_source(start_page, num_pages, segments)
        if found is None:
            return positional
        mapping, model_texts, page_texts = found
        if not self._well_matched(mapping, num_pages):
            if any(m is not None and m != k for k, m in enumerate(mapping)):
                return CompletedPrefix()
            return positional
        slots = assign_slots(
            mapping, num_pages,
            score=lambda k, slot: _probe_score(model_texts[k], page_texts[slot]),
        )
        covered = set(slots[:-1])
        keep = next((p for p in range(slots[-1]) if p not in covered), slots[-1])
        count = sum(1 for slot in slots[:-1] if slot < keep)  # 슬롯은 단조라 앞부분이다
        if keep <= 0 or count <= 0:
            return CompletedPrefix()
        kept = tuple(slots[:count])
        alignment = None
        if count != keep or any(slot != k for k, slot in enumerate(kept)):
            alignment = SlotAlignment(kept, sum(1 for m in mapping[:count] if m is not None))
        return CompletedPrefix(keep, tuple(segments[:count]), alignment)

    def _ingest_layout(
        self,
        chunk: ChunkResult,
        slot_raws: list[list[tuple[int, str]]],
        placement: _Placement | None = None,
    ) -> None:
        """청크의 모든 페이지를 layout_pages에 반영한다.

        slot_raws[L]은 물리 슬롯 L에 놓인 (모델 페이지 k, 원출력) 목록이다(add_chunk가
        markdown과 **같은 배치**로 만든다) — layout.json의 페이지가 result.md의 페이지와,
        그리고 원본 PDF의 물리 페이지와 1:1로 대응해야 facsimile 내보내기가 엉뚱한
        페이지의 원문을 지우지 않는다. 한 슬롯에 모델 페이지가 여럿이면 원출력을 모델
        페이지마다 따로 파싱한다 — 크롭 번호는 모델 페이지마다 0부터라 이어 붙인 뒤
        파싱하면 두 번째 페이지의 그림이 없는 파일을 가리킨다.
        """
        new_pages: list[dict] = []
        levels = dict(enumerate(load_title_levels(chunk.chunk_dir)))
        for local in range(chunk.num_pages):
            g = chunk.start_page + (0 if chunk.single else local)
            blocks: list[dict] = []
            for k, raw in slot_raws[local] if local < len(slot_raws) else []:
                for b in self._page_blocks(raw, g, levels.get(k)):
                    if "crop_index" in b:
                        # 벤더 크롭 순서 == boxes/이미지 저장 순서 → 글로벌 이미지명 매핑
                        b["image"] = self._crop_name(chunk, placement, k, b.pop("crop_index"))
                        if not (self.images_dir / b["image"]).is_file():
                            continue
                        self._apply_refined_figure_bbox(b)
                    blocks.append(b)
            w, h = self._page_size(g)
            page = {"page": g, "width": w, "height": h, "blocks": blocks}
            new_pages.append(page)
            self.layout_pages.append(page)
        self._note_layout_data(new_pages)
        # 원본 PDF 텍스트 레이어의 실측 폰트 크기를 이번 청크 페이지들에 주입.
        # (청크마다 pdf 재오픈 — ms 수준이라 무방. enrichment 실패는 잡을 깨지 않음.)
        try:
            from .pdf_fonts import enrich_layout_fonts

            enrich_layout_fonts(self.job_dir / "source.pdf", new_pages)
        except Exception:
            pass
        if self.has_layout_data and self.layout_pages:
            # 텍스트 좌표를 한 번도 받지 못한 잡(그림 블록뿐인 문서)은
            # layout.json을 만들지 않는다 — has_layout=false로 남아야 레이아웃 뷰/PDF
            # 내보내기가 텍스트 없는 캔버스를 제안하지 않는다.
            # 원자적 교체 — 크래시/재시작 타이밍에 layout.json이 파손된 채 남아
            # /layout이 500을 내는 일이 없게 (result.md의 _write_partial과 동일 패턴)
            _atomic_write_json(self.out_dir / "layout.json", self.layout_pages)

    def _page_blocks(self, raw, page_number: int, title_levels: list | None = None) -> list[dict]:
        """한 페이지 원출력 → layout 블록. 파싱 실패는 그 페이지 좌표만 비운다.

        모델 원출력은 신뢰할 수 없는 입력이다 — 한 페이지의 기형 grounding이 예외를 내면
        예전에는 add_chunk 전체가 실패해 청크(=잡)가 오류로 끝났다. 마크다운 본문은 그대로
        병합하고, 좌표를 잃은 사실은 경고(품질 저하 — 그 페이지는 좌표 보기·번역 PDF에서
        빠진다)로 남긴다."""
        from .layout import parse_page_blocks

        if not raw:
            return []
        try:
            return parse_page_blocks(str(raw), title_levels)
        except Exception as error:  # noqa: BLE001 — 페이지 단위 격리
            logger.warning("%d페이지 레이아웃 좌표 파싱 실패", page_number, exc_info=True)
            self.warnings.append(
                f"{page_number}페이지: 레이아웃 좌표를 해석하지 못해 이 페이지의 좌표 블록을 "
                f"비웠습니다 (본문은 유지; {type(error).__name__})"
            )
            return []

    def _apply_refined_figure_bbox(self, block: dict) -> None:
        bbox = _refined_figure_bbox(self.figure_boxes.get(block.get("image")))
        if bbox is not None:
            block["bbox"] = bbox

    # ── 페이지 단위 교체 (충실도 게이트의 복구 경로) ─────────────

    def _drop_page_artifacts(self, page_number: int) -> None:
        """이 페이지가 앞서 남긴 그림·박스 항목을 지운다.

        재실행 결과가 원본보다 그림을 **적게** 낼 수 있다. 지우지 않으면 아무도
        참조하지 않는 `p0038_1.jpg`가 남아 boxes.json과 레이아웃 뷰에 유령
        항목으로 뜬다.
        """
        prefix = f"p{page_number:04d}_"
        if self.images_dir.is_dir():
            for f in list(self.images_dir.iterdir()):
                if f.name.startswith(prefix):
                    f.unlink(missing_ok=True)
        for name in [name for name in self.figure_boxes if name.startswith(prefix)]:
            del self.figure_boxes[name]

    def replace_page(self, page_number: int, chunk: ChunkResult) -> bool:
        """이미 병합된 페이지 하나를 단독 재실행 결과로 교체한다.

        멀티페이지 청크를 쪼개 재사용할 수는 없다 — `_move_chunk_files`가 파일을
        **꺼내 가고**, multi의 local→global 매핑이 `chunk.start_page`에 묶여 있어
        하위 청크로 나누면 이미지 귀속이 깨진다. 그래서 청크는 정상 경로로 이미
        병합해 두고, 열화가 확인된 페이지만 이 API로 사후 교체한다.

        chunk는 `single=True`, `num_pages=1`, `start_page=page_number`여야 한다.
        교체했으면 True. 페이지 번호가 범위 밖이면 아무것도 하지 않고 False.
        """
        if not chunk.single or chunk.num_pages != 1 or chunk.start_page != page_number:
            raise ValueError(
                f"replace_page는 단일 페이지 청크만 받는다 "
                f"(single={chunk.single}, num_pages={chunk.num_pages}, "
                f"start_page={chunk.start_page} vs page={page_number})"
            )
        index = page_number - 1
        if not 0 <= index < len(self.pages_md):
            return False

        raw_pages = self._load_raw_pages(chunk)
        self._drop_page_artifacts(page_number)
        self._move_chunk_files(chunk)

        raw = str(raw_pages[0]) if raw_pages else ""
        page_md = self._figure_links(chunk.markdown, raw, single=True)
        page_md = _clean(self._rewrite_refs(page_md, chunk), self.page_separator)
        self.pages_md[index] = self._check_crops(page_md, page_number)

        levels = load_title_levels(chunk.chunk_dir)
        self._replace_layout_page(page_number, raw, levels[0] if levels else None)
        self._write_partial()
        return True

    def drop_edge_blocks(self, page_number: int, count: int, *, at_end: bool) -> bool:
        """쪽의 끝(처음) 블록 count개를 본문과 좌표에서 함께 지운다.

        본문에서 같은 글을 줄 단위로 찾지 못하거나 남는 블록이 없으면 그대로 두고 False."""
        entry = next((p for p in self.layout_pages if p.get("page") == page_number), None)
        if entry is None or not 0 < count < len(entry["blocks"]):
            return False
        blocks = entry["blocks"]
        dropped = blocks[-count:] if at_end else blocks[:count]
        markdown = _without_edge(
            self.pages_md[page_number - 1],
            "".join(_bare(str(b.get("content") or "")) for b in dropped), at_end=at_end,
        )
        if not markdown:
            return False
        self.pages_md[page_number - 1] = markdown
        entry["blocks"] = blocks[:-count] if at_end else blocks[count:]
        _atomic_write_json(self.out_dir / "layout.json", self.layout_pages)
        self._write_partial()
        return True

    def _replace_layout_page(
        self, page_number: int, raw: str, title_levels: list | None = None,
    ) -> None:
        """layout_pages에서 해당 물리 페이지의 블록만 새 원출력으로 갈아끼운다."""
        blocks = self._page_blocks(raw, page_number, title_levels)
        for b in blocks:
            if "crop_index" in b:
                b["image"] = _global_image_name(page_number, b.pop("crop_index"))
                self._apply_refined_figure_bbox(b)
        blocks = [b for b in blocks if "image" not in b or (self.images_dir / b["image"]).is_file()]
        width, height = self._page_size(page_number)
        page = {"page": page_number, "width": width, "height": height, "blocks": blocks}
        try:
            from .pdf_fonts import enrich_layout_fonts

            enrich_layout_fonts(self.job_dir / "source.pdf", [page])
        except Exception:  # noqa: BLE001 — enrichment 실패가 교체를 막지 않는다
            pass
        replaced = False
        for i, existing in enumerate(self.layout_pages):
            if existing.get("page") == page_number:
                self.layout_pages[i] = page
                replaced = True
                break
        if not replaced:
            # 좌표를 한 번도 못 받은 페이지였다면 순서를 지켜 끼워 넣는다.
            at = len(self.layout_pages)
            for i, existing in enumerate(self.layout_pages):
                if (existing.get("page") or 0) > page_number:
                    at = i
                    break
            self.layout_pages.insert(at, page)
        self._note_layout_data([page])
        if self.has_layout_data and self.layout_pages:
            _atomic_write_json(self.out_dir / "layout.json", self.layout_pages)

    # ── 마크다운 재작성 ────────────────────────────────────────

    @staticmethod
    def _figure_links(markdown: str, raw: str, *, single: bool) -> str:
        """Expand occurrences at merge time, keeping the shared MLX output contract."""
        if not raw or "image" not in raw or "images/" not in markdown:
            return markdown
        from .layout import figure_slots

        slots = figure_slots(raw)
        pattern = _IMG_SINGLE if single else _IMG_MULTI
        # Preserve unrelated Markdown examples or ungrounded legacy results.
        if not slots or len(slots) != len(pattern.findall(markdown)):
            return markdown
        indices = iter(slots)

        def expand(match: re.Match) -> str:
            prefix = "" if single else f"page_{match[1]}_"
            return "\n".join(f"![](images/{prefix}{i}.jpg)" for i in next(indices))

        return pattern.sub(expand, markdown)

    def _check_crops(self, markdown: str, page: int) -> str:
        def available(match: re.Match) -> str:
            if (self.images_dir / match[1]).is_file():
                return match[0]
            message = f"{page}페이지 그림을 저장하지 못했습니다. 원본 페이지를 확인하세요."
            if message not in self.warnings:
                self.warnings.append(message)
            return f"[{message}]"

        return _GLOBAL_IMAGE.sub(available, markdown)

    def _warn_empty_pages(self, only: set[int] | None = None) -> None:
        from PIL import Image

        for number, text in enumerate(self.pages_md, 1):
            if text.strip() or (only is not None and number not in only):
                continue
            source = self.job_dir / "pages" / f"page_{number:04d}.png"
            if not source.is_file():
                continue
            try:
                with Image.open(source) as image:
                    # Count ink only for empty outputs. A true white page is valid.
                    histogram = image.convert("L").histogram()
                    if sum(histogram[:225]) < max(8, image.width * image.height // 100000):
                        continue
            except OSError:
                self.warnings.append(f"{number}페이지 원본 이미지를 확인하지 못했습니다.")
                continue
            self.warnings.append(
                f"{number}페이지에 내용이 있지만 OCR 본문과 그림이 비어 있습니다. 원본을 확인하세요."
            )

    def _rewrite_refs(
        self, page_md: str, chunk: ChunkResult, placement: _Placement | None = None
    ) -> str:
        if chunk.single:
            return _IMG_SINGLE.sub(
                lambda m: f"![](images/{_global_image_name(chunk.start_page, m.group(1))})",
                page_md,
            )

        def _multi(m: re.Match) -> str:
            name = self._crop_name(chunk, placement, int(m.group(1)), m.group(2))
            return f"![](images/{name})"

        return _IMG_MULTI.sub(_multi, page_md)

    # ── 공개 API ───────────────────────────────────────────────

    def add_chunk(self, chunk: ChunkResult, *, warn: bool = True) -> None:
        """청크 하나를 병합한다.

        warn=False면 마커 과부족 보정 경고를 남기지 않는다(배치·보정 자체는 같다).
        취소로 끊긴 청크의 부분 출력은 마커가 모자란 게 당연한데, 그 경고가 잡에
        영구 기록되면 '모델이 페이지를 놓쳤다'는 엉뚱한 품질 문제로 읽힌다.
        """
        notes: list[str] = []
        pages = [chunk.markdown] if chunk.single else split_pages(chunk.markdown)
        raw_pages = self._load_raw_pages(chunk)
        for index, raw in enumerate(raw_pages[:len(pages)]):
            pages[index] = self._figure_links(pages[index], str(raw), single=chunk.single)

        if chunk.single:
            placement = None
            slot_raws = [[(0, raw_pages[0])]] if raw_pages else [[]]
            pages = [self._rewrite_refs(pages[0], chunk)]
            self._move_chunk_files(chunk)
            self._ingest_layout(chunk, slot_raws)
        else:
            # 개수가 어긋나면 **위치**부터 원본 PDF 본문과 대조해 정한다. 꼬리에서만
            # 보정하면 중간에서 쪼개지거나 건너뛴 경우 그 뒤가 전부 밀린다.
            aligned = None
            given = chunk.alignment
            if given is not None and len(given.slots) == len(pages) and all(
                0 <= slot < chunk.num_pages for slot in given.slots
            ):
                # 호출자가 이미 원본과 대조해 정한 배치(잘린 청크의 앞부분) — 다시 정합하면
                # 앞부분만으로 대조해 다른 답을 낼 수 있다
                aligned = (list(given.slots), given.matched)
            elif len(pages) != chunk.num_pages or (
                # 원출력(raw_pages.json)을 남기지 않는 엔진은 마커
                # 수만 본다. 빈 원출력을 '개수 불일치'로 세면 마커가 정확한 청크마다 정합(PDF
                # 워커 호출 N회)이 돌고 거짓 품질 경고가 붙었다(감사 pipeline-7).
                raw_pages and len(raw_pages) != chunk.num_pages
            ):
                aligned = self._align_chunk_pages(chunk, pages)
            if aligned is not None:
                slots, placed = aligned
                moved = [slot != k for k, slot in enumerate(slots)]
                if len(slots) != chunk.num_pages or any(moved):
                    # 대조 결과가 위치 그대로(마커 수도 맞음)면 고친 것이 없다 — 경고하지 않는다
                    notes.append(
                        f"{chunk.start_page}페이지 청크: 페이지 마커 {len(slots)}개 "
                        f"(기대 {chunk.num_pages}) — 원본 본문과 대조해 "
                        f"{placed}개 페이지를 제자리에 배치"
                    )
            else:
                # 위치 기반: 초과분은 마지막 페이지에 합치고 모자란 끝은 빈 페이지로
                last = chunk.num_pages - 1
                slots = [min(k, last) for k in range(len(pages))]
                moved = [False] * len(pages)
                if len(pages) > chunk.num_pages:
                    notes.append(
                        f"{chunk.start_page}페이지 청크: 페이지 마커 {len(pages)}개 "
                        f"(기대 {chunk.num_pages}) — 초과분을 마지막 페이지에 병합 "
                        "(초과분의 레이아웃 좌표는 제외됩니다)"
                    )
                elif len(pages) < chunk.num_pages:
                    notes.append(
                        f"{chunk.start_page}페이지 청크: 페이지 마커 {len(pages)}개 "
                        f"(기대 {chunk.num_pages}) — 빈 페이지로 보정"
                    )
            placement = _Placement.build(slots, moved)
            slot_raws: list[list[tuple[int, str]]] = [[] for _ in range(chunk.num_pages)]
            for k, slot in enumerate(slots):
                if k >= len(raw_pages) or (aligned is None and k >= chunk.num_pages):
                    continue  # 위치 기반의 초과분 좌표는 쓰지 않는다(마지막 페이지와 겹친다)
                slot_raws[slot].append((k, raw_pages[k]))
            pages = _place(
                [self._rewrite_refs(p, chunk, placement) for p in pages],
                slots, chunk.num_pages, "\n\n",
            )
            recropped = self._recrop_moved_pages(chunk, placement, raw_pages)
            self._move_chunk_files(chunk, placement, recropped)
            self._ingest_layout(chunk, slot_raws, placement)
        self.pages_md.extend(
            self._check_crops(_clean(text, self.page_separator), chunk.start_page + offset)
            for offset, text in enumerate(pages)
        )
        self._write_partial()
        if warn:
            self.warnings.extend(notes)

    def add_failed_page(self, chunk: ChunkResult) -> None:
        """읽지 못한 페이지의 자리표시자를 병합하고 그 번호를 남긴다."""
        self.add_chunk(chunk)
        self.failed_pages.update(range(chunk.start_page, chunk.start_page + chunk.num_pages))

    @property
    def markdown(self) -> str:
        # 전체 strip() 금지: 선두/말미 페이지가 비면(스캔 문서의 빈 표지 등)
        # 구분자의 공백 절반까지 먹혀 페이지가 통째로 사라진다 — result.md의
        # 페이지 수 계약(N페이지 = 구분자 N-1개)이 깨져 Q&A·번역·/html 문서 뷰의
        # 페이지 인덱스가 밀린다. 페이지별 양끝 공백은 _clean()이 이미 제거했다.
        return self.page_separator.join(self.pages_md) + "\n"

    def _write_partial(self, *, final: bool = False) -> None:
        tmp = self.out_dir / ".result.md.tmp"
        markdown = self.out_dir / "result.md"
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            handle.write(self.markdown)
            if final:
                handle.flush()
                os.fsync(handle)
        os.replace(tmp, markdown)
        pages = self.pages_md.copy() or [""]
        pages[-1] += "\n"
        write_index(markdown, pages, self.page_separator, durable=final)

    def finalize(self) -> str:
        self._warn_empty_pages()
        self._write_partial(final=True)
        return self.markdown
