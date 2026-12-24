"""번역 단위(유닛) 분리·재조립 — 마크다운과 레이아웃 두 소스.

마크다운은 페이지 구분자로 나눈 뒤 페이지별로 markdown-it 블록 토큰의 줄 범위를
유닛으로 삼는다. 재조립은 **원문 바이트를 최대한 보존**한다: 유닛 줄 범위만
번역문으로 교체하고 나머지(빈 줄·수평선 등)는 그대로 둔다.

핵심 골든 불변식:
  translations가 모든 유닛을 unit.src 그대로 매핑하면
  assemble_markdown 출력은 원본 md와 **바이트 동일**하다.

references 섹션은 skip_reason="references"로 표시한다(문서 끝까지, 같은 레벨 이하의 다음
heading 전까지). 그 안의 본문은 settle_references가 다시 번역 대상으로 푼다.
"""

from __future__ import annotations

import copy
import re
from collections import ChainMap
from dataclasses import dataclass

from markdown_it import MarkdownIt

from .masking import ends_citation, has_source_date, is_citation, may_be_citation, names_source, starts_citation

# 세그먼트 전용 파서 — commonmark + table (render.py와 별개 인스턴스, dollarmath 불필요:
# 수식은 마스킹이 처리하고 여기선 블록 줄 범위만 필요).
_md = MarkdownIt("commonmark").enable("table")

# level 0 블록 오프너 → 유닛 kind
_OPENERS = {
    "paragraph_open": "paragraph",
    "heading_open": "heading",
    "table_open": "table",
    "fence": "fence",
    "html_block": "html",
    "blockquote_open": "blockquote",
    "bullet_list_open": "list",
    "ordered_list_open": "list",
}

# markdown-it은 홀로 있는 CR도 줄바꿈으로 세지만 조립은 LF로만 나눈다 — 줄 범위가 밀려
# 뒤 문단이 번역되지 않거나 조립이 IndexError로 실패했다. 한 글자를 한 글자로 바꾸므로
# 오프셋은 그대로이고, CRLF는 건드리지 않는다.
_LONE_CR_RE = re.compile(r"\r(?!\n)")

_TITLE_MARK_RE = re.compile(r"^ {0,3}#{1,6}[ \t]+")
# 제목 끝의 `#`은 닫는 표시로 읽혀 사라진다 — OCR 후처리가 `\#`로 적는다("Programming in C \#")
_CLOSING_MARK_RE = re.compile(r"(?<=[ \t])#+(?=[ \t]*\Z)")
_BLANK_LINE_RE = re.compile(r"\n[ \t]*\n\s*")

_REF_HEADING_RE = re.compile(r"(?i)^(references?|bibliography|acknowledg\w*)$")


@dataclass
class Unit:
    id: str  # "md:{page}:{i}" | "lay:{page}:{i}"
    kind: str
    page: int
    src: str
    skip_reason: str = ""


def _page_blocks(page_text: str) -> list[dict]:
    """한 페이지의 level-0 블록들 → [{i, kind, s, e, level?, text?}] (문서 순서).

    i는 페이지 내 블록 인덱스(유닛 id에 사용), [s,e)는 0-based 줄 반열림 범위.
    heading은 level(int)과 inline 텍스트를 함께 싣는다(references 판별용).
    """
    tokens = _md.parse(page_text)
    blocks: list[dict] = []
    i = 0
    for idx, t in enumerate(tokens):
        if t.level != 0 or t.type not in _OPENERS or not t.map:
            continue
        b = {"i": i, "kind": _OPENERS[t.type], "s": t.map[0], "e": t.map[1]}
        if t.type == "heading_open":
            tag = t.tag[1:]
            b["level"] = int(tag) if tag.isdigit() else 1
            nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
            b["text"] = nxt.content if nxt is not None and nxt.type == "inline" else ""
        blocks.append(b)
        i += 1
    return blocks


def _mark_references(annotated: list[tuple[Unit, dict]]) -> None:
    """references/bibliography/acknowledgments heading부터 같은 레벨 이하의 다음
    heading 전까지 skip_reason="references"로 표시(문서 전역, 페이지 넘나듦)."""
    ref_level: int | None = None
    for unit, b in annotated:
        if unit.kind == "heading":
            level = b.get("level", 1)
            # 활성 references 구간을 닫는 heading(같은 레벨 이하 = 레벨 번호 ≤ 기준)
            if ref_level is not None and level <= ref_level:
                ref_level = None
            htext = (b.get("text") or "").strip().strip("#").strip()
            if _REF_HEADING_RE.match(htext):
                ref_level = level
                unit.skip_reason = "references"
                continue
        if ref_level is not None:
            unit.skip_reason = "references"


def split_markdown(md_text: str, page_separator: str, *, pages: list[str] | None = None) -> list[Unit]:
    """result.md를 페이지별 블록 유닛으로 분리(문서 순서)."""
    if pages is None:
        pages = md_text.split(page_separator)
    annotated: list[tuple[Unit, dict]] = []
    for page_idx, page in enumerate(pages):
        page = _LONE_CR_RE.sub("\n", page)
        lines = page.split("\n")
        for b in _page_blocks(page):
            src = "\n".join(lines[b["s"]:b["e"]])
            unit = Unit(id=f"md:{page_idx}:{b['i']}", kind=b["kind"], page=page_idx, src=src)
            annotated.append((unit, b))
    _mark_references(annotated)
    return [u for u, _ in annotated]


_ITEM_PREFIX = re.compile(r"^[ \t]*(?:(?:>[ \t]*|[-+*][ \t]+|\d{1,9}[.)][ \t]+))+")
_LABEL_REF = re.compile(r"\[[^\]\n]+\]\[([^\]\n]+)\]")


def _destinations(text: str) -> list[tuple[str, str]]:
    """Include the label syntax, since a URL alone need not form a link."""
    return [
        (part.type, part.attrGet("href") or part.attrGet("src") or "")
        for block in _md.parse(text)
        for part in block.children or []
        if part.type in ("link_open", "image")
    ]


def _block_shape(text: str) -> list[tuple[str, str, int]]:
    """블록 구조만 뽑은 서명 — 항목 수·중첩·항목 안 문단이 같으면 같다(줄바꿈 위치는 무관)."""
    return [(token.type, token.tag, token.level) for token in _md.parse(text)]


def _item_lines(text: str) -> list[int]:
    """목록 항목이 시작하는 줄 번호(중첩 포함, 한 줄에 겹친 표시는 하나로)."""
    return sorted({t.map[0] for t in _md.parse(text) if t.type == "list_item_open" and t.map})


_LIST_MARK_RE = re.compile(r"[-+*]|\d{1,9}[.)]")
_YEAR_RE = re.compile(r"(?:19|20)\d\d\.")


def _split_marker(line: str, own: list[str]) -> tuple[str, str]:
    """번역 줄을 (앞머리 표시, 본문)으로 나눈다. own은 원문 줄에 있는 목록 표시들.

    `- 2021. 5. 5. 발표`의 날짜도 항목 번호로 읽힌다 — 원문에 있는 만큼만 표시로 보고, 본문을
    여는 번호는 다시 목록이 되지 않게 이스케이프한다. 모델이 바꾼 표시(`-` → `1.`)는 표시다.
    """
    head = _ITEM_PREFIX.match(line)
    if not head:
        return "", line
    numbers = sum(mark[0].isdigit() for mark in own)
    for n, mark in enumerate(_LIST_MARK_RE.finditer(head[0])):
        if not mark[0][0].isdigit():
            continue
        year = _YEAR_RE.fullmatch(mark[0]) and mark[0] not in own
        if year or (n >= len(own) and numbers <= 0):
            return line[:mark.start()], f"{mark[0][:-1]}\\{line[mark.end() - 1:]}"
        numbers -= 1
    return head[0], line[head.end():]


def _with_marker(source_line: str, line: str) -> str:
    marker = _ITEM_PREFIX.match(source_line)
    if not marker:
        return line
    return marker[0] + _split_marker(line, _LIST_MARK_RE.findall(marker[0]))[1]


_BARE_QUOTE_RE = re.compile(r"[ \t>]*>[ \t]*")


# 본문의 부등호 — `>=`는 `≥`로 바뀌기도 하고, 화살표(`->`·`=>`)는 부등호가 아니다
_SIGN_RE = re.compile(r"(?<![-=])>|&gt;|≥")


def _quote_marks(text: str) -> tuple[int, int]:
    """본문이 있는 줄들의 (앞머리에 있는 인용 기호 수, 본문에 있는 부등호 수)."""
    marks = signs = 0
    for line in text.split("\n"):
        body = _ITEM_PREFIX.sub("", line)
        if body.strip():
            marks += line[:len(line) - len(body)].count(">")
            signs += len(_SIGN_RE.findall(body))
    return marks, signs


def _separate_signs(source: str, translated: str) -> str | None:
    """번역의 `>`를 인용 기호와 본문의 부등호로 가른다. 가를 수 없으면 None.

    번역은 부등호의 띄어쓰기와 자리를 바꾸므로(`p>0.05` → `p > 0.05`) 모양이 아니라 수로 본다.
    """
    source_marks, source_signs = _quote_marks(source)
    missing = source_signs - _quote_marks(translated)[1]
    if missing > 0:
        # `pages with >100 words` → `>100단어인 쪽` — 문장 첫머리로 온 부등호가 인용 기호로 읽힌다
        heads = map(_ITEM_PREFIX.match, source.split("\n"))
        depth = max((head[0].count(">") for head in heads if head), default=0)
        lines = translated.split("\n")
        for n, line in enumerate(lines):
            head = _ITEM_PREFIX.match(line)
            if missing > 0 and head and head[0].count(">") > depth:
                at = head[0].rindex(">")
                lines[n] = line[:at] + "\\" + line[at:]
                missing -= 1
        translated = "\n".join(lines)
    marks, signs = _quote_marks(translated)
    if marks >= source_marks:
        return translated
    # 줄을 합친 번역 — 문장 가운데에 인용 기호나 통째로 보호된 원문 줄(`> …`)이 남았으면 버린다
    bodies = "\n".join(_ITEM_PREFIX.sub("", line) for line in translated.split("\n"))
    attached = any(
        line.lstrip().startswith(">") and _quote_marks(line)[0] and line.strip() in bodies
        for line in source.split("\n")
    )
    return None if attached or signs > source_signs else translated


def _restore_items(source: str, translated: str, kind: str) -> str | None:
    """목록·인용문에 원문의 표시(`-`·`3.`·`>`)를 되살린다. 항목 구조가 다르면 None.

    이어지는 줄을 합치거나 다른 자리에서 나눈 번역은 받아들인다 — 줄 수만 비교하면 두 줄짜리
    항목을 한 줄로 옮긴 바른 번역까지 버렸다.
    """
    separated = _separate_signs(source, translated)
    if separated is None:
        return None
    translated = separated
    original, target = source.split("\n"), translated.split("\n")
    line_for_line = [_with_marker(a, b) for a, b in zip(original, target)]
    same_length = len(original) == len(target)
    if all(line.strip() for line in original):
        target = [line for line in target if line.strip()]
    candidates = []
    if len(original) == len(target):
        candidates.append([_with_marker(a, b) for a, b in zip(original, target)])
    if kind == "blockquote":
        target = [line if line.lstrip().startswith(">") else f"> {line}".rstrip() for line in target]
    starts = _item_lines(source)
    if kind == "blockquote" and not starts:
        target = ["".join(_split_marker(line, [])) for line in target]
    by_prefix = [n for n, line in enumerate(target) if _ITEM_PREFIX.sub("", line) != line]
    # 표시를 하나도 옮기지 않은 번역은 항목 하나로 본다 — 항목이 하나뿐인 목록이면 되살린다
    for found in (_item_lines("\n".join(target)), by_prefix or [0]):
        if len(found) != len(starts):
            continue
        lines = list(target)
        for a, b in zip(starts, found):
            lines[b] = _with_marker(original[a], lines[b])
        candidates.append(lines)
    if same_length:
        # 인용문의 문단을 `>` 없는 빈 줄로 나눈 번역 — 빈 줄을 빼면 두 문단이 하나로 합쳐진다
        candidates.append(line_for_line)
    shape = _block_shape(source)
    return next((text for text in map("\n".join, candidates) if _block_shape(text) == shape), None)


def split_list(source: str) -> tuple[str, str] | None:
    """목록은 항목 경계, 인용문은 문단 경계 중 가운데에 가까운 곳에서 둘로 나눈다.

    목록은 가장 바깥 항목부터 쓰고, 항목이 하나뿐이면 그 안의 하위 항목에서 나눈다."""
    tokens = _md.parse(source)
    blocks = [t for t in tokens if t.level == 0 and t.nesting >= 0]
    if len(blocks) != 1:
        return None
    lines = source.split("\n")
    if blocks[0].type == "blockquote_open":
        bare = [_BARE_QUOTE_RE.fullmatch(line) is not None for line in lines]
        first = bare.index(False) if False in bare else len(lines)
        starts = [n for n in range(first + 1, len(lines)) if bare[n - 1] and not bare[n]]
    elif _OPENERS.get(blocks[0].type) == "list":
        items = [(t.level, t.map[0]) for t in tokens if t.type == "list_item_open" and t.map]
        items = [item for item in items if item[1] > items[0][1]]
        outer = min((level for level, _ in items), default=0)
        starts = [n for level, n in items if level == outer]
    else:
        return None
    if not starts:
        return None
    cut = min(starts, key=lambda n: abs(2 * len("\n".join(lines[:n])) - len(source)))
    return "\n".join(lines[:cut]), "\n".join(lines[cut:])


_SEPARATOR_LINES_RE = re.compile(r"(?:\n[ \t>]*)*\Z")


def join_list(left_source: str, left: str, right: str) -> str:
    """나눠 번역한 목록·인용문을 잇는다 — 사이의 빈 줄(`>`만 있는 줄)은 원문대로 둔다."""
    separator = _SEPARATOR_LINES_RE.search(left_source)[0]
    return _SEPARATOR_LINES_RE.sub("", left, count=1).lstrip("\n") + separator + "\n" + right.strip("\n")


def restore_structure(source: str, translated: str, kind: str) -> str | None:
    """Return None if preserving the original syntax requires keeping the source."""
    if source == translated or kind == "fence":
        return source
    text = translated.strip("\n")
    if kind == "heading":
        underline = re.search(r"\n( {0,3}(?:=+|-+)[ \t]*)\Z", source)
        if underline:
            title = re.sub(r"\n {0,3}(?:=+|-+)[ \t]*\Z", "", text)
            text = re.sub(r"^ {0,3}#{1,6}[ \t]+", "", title) + underline[0]
        marker = re.match(r"^ {0,3}#{1,6}[ \t]+", source)
        if marker:
            text = marker[0] + re.sub(r"^ {0,3}#{1,6}[ \t]+", "", text)
            if not _CLOSING_MARK_RE.search(source):
                text = _CLOSING_MARK_RE.sub(r"\\\g<0>", text)
    elif kind in ("list", "blockquote"):
        restored = _restore_items(source, text, kind)
        if restored is None:
            return None
        text = restored
    elif kind == "table":
        original, target = source.splitlines(), text.splitlines()
        if len(original) != len(target):
            return None
        for n, line in enumerate(original):
            if n == 1:
                target[n] = line
            elif target[n].count("|") != line.count("|"):
                return None
        text = "\n".join(target)
    if "](" in source and _destinations(source) != _destinations(text):
        return None
    if "][" in source and _LABEL_REF.findall(source) != _LABEL_REF.findall(text):
        return None
    return text


def _trailing_blank_lines(lines: list[str], start: int, end: int) -> int:
    """[start, end) 줄 범위 끝에 붙은 빈 줄 수 — 번역문으로 바꿀 때 그대로 되살린다.

    markdown-it은 목록(bullet·ordered) 토큰의 줄 범위에 뒤따르는 빈 줄까지 넣는다.
    번역문은 끝 빈 줄이 없을 수 있어 범위를 통째로 바꾸면 목록과 다음 블록을 가르는
    빈 줄이 사라져 다음 문단이 마지막 목록 항목(lazy continuation)으로 흡수됐다(fresh-user-1).
    유닛 src·캐시 키는 그대로 두고 조립에서만 원문의 빈 줄을 보존한다."""
    count = 0
    while end - count > start + 1 and not lines[end - count - 1].strip():
        count += 1
    return count


def assemble_markdown(md_text: str, page_separator: str, translations: dict[str, str]) -> str:
    """기존 문자열 API에서는 분리자와 실제 충돌하는 새 본문만 거절한다."""
    pages = md_text.split(page_separator)
    out = assemble_pages(pages, translations, separator=page_separator)
    result = page_separator.join(out)
    if len(result.split(page_separator)) != len(pages):
        raise ValueError("조립 후 페이지 수 불일치")
    return result


def assemble_pages(
    pages: list[str], translations: dict[str, str], *,
    separator: str = "", rejected: set[str] | None = None,
) -> list[str]:
    """페이지 단위로만 교체한다. 인덱스가 있으면 본문의 구분자도 원문 그대로 둔다."""
    out_pages: list[str] = []
    for page_idx, page in enumerate(pages):
        page = _LONE_CR_RE.sub("\n", page)
        lines = page.split("\n")
        # 뒤에서 앞으로 교체 → 앞선 유닛의 줄 인덱스가 밀리지 않는다
        for b in sorted(_page_blocks(page), key=lambda x: x["s"], reverse=True):
            uid = f"md:{page_idx}:{b['i']}"
            if uid not in translations:
                continue
            original = "\n".join(lines[b["s"]:b["e"]])
            if original == translations[uid]:
                continue
            new_text = restore_structure(original.rstrip("\n"), translations[uid], b["kind"])
            if new_text is None or (separator and separator in new_text):
                if rejected is not None:
                    rejected.add(uid)
                continue  # 유닛 단위 선방어 — 구분자 유발 유닛은 원문 유지
            lines[b["s"]:b["e"]] = new_text.split("\n") + [""] * _trailing_blank_lines(
                lines, b["s"], b["e"],
            )
        out_pages.append("\n".join(lines))
    return out_pages


_LAYOUT_SKIP = {"ref_text": "references", "unreadable": "unreadable"}


def layout_units(pages: list) -> list[Unit]:
    """layout.json 페이지들에서 번역 대상 블록 유닛만 (content 있고 image 키 없음)."""
    units: list[Unit] = []
    for page in pages:
        pno = page.get("page")
        for i, block in enumerate(page.get("blocks", [])):
            if "image" in block:
                continue
            content = block.get("content")
            if not content or not str(content).strip():
                continue
            kind = str(block.get("type") or "text")
            units.append(
                Unit(
                    id=f"lay:{pno}:{i}",
                    kind=kind,
                    page=pno,
                    src=_LONE_CR_RE.sub("\n", content),
                    # 서지 항목은 저자명·학술지명·URL의 원문 표기를 유지한다.
                    # Markdown references 정책 및 PDF 내보내기 정책과 동일한 계약이다.
                    # 영역 재처리가 남긴 '인식 불가' 줄 안내도 번역하지 않는다
                    # (engine.region_rescue.UNREADABLE_LABEL — PDF 내보내기는 원문 줄을 둔다).
                    skip_reason=_LAYOUT_SKIP.get(kind, ""),
                )
            )
    return units


def _nonempty_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.split("\n") if ln.strip()]


def reference_rule_mismatch(
    md_units: list[Unit],
    lay_units: list[Unit],
    *,
    reasons: dict[str, str] | None = None,
    deferred: set[str] | frozenset[str] = frozenset(),
) -> dict:
    """md·layout 두 참고문헌 규칙의 불일치를 센다 (정책 변경 없이 관측만).

    md 경로는 heading 스윕(`_REF_HEADING_RE` 제목 이후 구간)을, layout 경로는 블록
    `type=="ref_text"`를 쓴다. 두 규칙은 **입력이 달라 하나로 합칠 수 없다** —
    layout 블록만 레이아웃 엔진이 준 타입을 갖고, Markdown에는 그 타입이 없다.
    반대로 heading 스윕은 타입을 주지 않는 엔진에서도 참고문헌을 보호한다. 그래서
    규칙을 통일하는 대신, 같은 원문 줄이 **한쪽에서만** 원문 유지되는 경우를 세어
    리포트 경고로 남긴다(같은 영역이 result.ko.md에선 번역, PDF에선 영어로 남는 사례).

    엔진은 `reasons`(유닛 id → 실제 건너뜀 사유: heading 스윕 또는 should_skip의 내용
    판정)와 `deferred`(layout 줄에 전부 덮여 layout 번역·보존을 그대로 받는 md 유닛 id)를
    넘긴다. 둘 다 실제 산출물 기준이다 — 예전에는 유닛의 heading 스윕 표시만 봐서,
    Unlimited-OCR처럼 result.md에 제목 표기(#)가 없는 잡은 참고문헌 목록을 내용으로
    건너뛰거나 layout 보존을 그대로 받아 두 산출물이 같아도 매번 '불일치' 경고를 냈다
    (실서버 25쪽 논문: layout만 유지 66건 경고, 실제 result.ko.md 참고문헌 한글 0자).
    `reasons`가 없으면 예전처럼 유닛의 `skip_reason`만 본다.

    반환: {"md_only": n, "layout_only": n, "sample_units": [유닛 id ...]}
      md_only     — md는 references로 건너뛰는데 layout은 번역 대상인 블록 수
      layout_only — layout은 ref_text로 건너뛰는데 md는 번역 대상인 블록 수
    """

    def _reason(unit: Unit) -> str:
        return unit.skip_reason if reasons is None else reasons.get(unit.id, unit.skip_reason)

    md_ref: set[str] = set()
    md_plain: set[str] = set()
    for unit in md_units:
        reason = _reason(unit)
        if reason == "references":
            target = md_ref
        elif reasons is None or (not reason and unit.id not in deferred):
            # 실제 판정 기준에서는 md 쪽이 **스스로 번역하는** 줄만 센다 — 다른 사유로
            # 건너뛰거나 layout 결과를 받는(deferred) 유닛은 갈라질 수 없다.
            target = md_plain
        else:
            continue
        for line in _nonempty_lines(unit.src):
            target.add(line)

    md_only = 0
    layout_only = 0
    sample_units: list[str] = []
    for unit in lay_units:
        reason = _reason(unit)
        is_ref = reason == "references"
        # 실제 판정 기준에서 '번역 대상'은 아무 사유로도 건너뛰지 않는 블록뿐이다(쪽 번호 등 제외).
        translated = not is_ref if reasons is None else not reason
        for line in _nonempty_lines(unit.src):
            if is_ref and line in md_plain and line not in md_ref:
                layout_only += 1
            elif translated and line in md_ref and line not in md_plain:
                md_only += 1
            else:
                continue
            # 블록당 1건만 센다 — 줄 수가 많은 블록이 집계를 왜곡하지 않게.
            # 표본은 유닛 id만 남긴다(문서 원문은 리포트에 싣지 않는다).
            if len(sample_units) < 5:
                sample_units.append(unit.id)
            break
    return {"md_only": md_only, "layout_only": layout_only, "sample_units": sample_units}


def apply_layout(
    pages: list,
    translations: dict[str, str],
    preserved: dict[str, str] | None = None,
) -> list:
    """deep copy 후 content만 교체 — bbox/fs/bold/vertical/fonts_v 등은 그대로.

    preserved는 "번역하지 않기로 **결정한**" 블록의 사유(code / identifier-list /
    references …)다. 블록에 그대로 실어 두면 PDF 내보내기가 그 블록을 실패가 아니라
    의도적 보존으로 집계한다 — 그러지 않으면 원문과 번역이 같아 `unchanged`로
    떨어져 번역 결함과 구분되지 않는다.
    """
    out = copy.deepcopy(pages)
    marks = preserved or {}
    for page in out:
        pno = page.get("page")
        for i, block in enumerate(page.get("blocks", [])):
            uid = f"lay:{pno}:{i}"
            if uid in translations:
                block["content"] = translations[uid]
            elif uid in marks:
                block["preserved"] = marks[uid]
    return out


def _layout_line_candidates(source_pages: list) -> list[tuple[int, int, str]]:
    """reconcile이 매핑 후보로 삼는 layout 블록들 → [(페이지 idx, 블록 idx, 원문)].

    필터: ref_text 제외, 비어있지 않은 content만. 여러 줄 블록은 유닛 전체·연속 줄 묶음 매핑에 쓴다.
    번역문 쪽 조건은 여기서 알 수 없으므로 뺀다.
    """
    out: list[tuple[int, int, str]] = []
    if not isinstance(source_pages, list):
        return out
    for page_idx, source_page in enumerate(source_pages):
        blocks = source_page.get("blocks", []) if isinstance(source_page, dict) else []
        for block_idx, source_block in enumerate(blocks):
            if not isinstance(source_block, dict):
                continue
            if str(source_block.get("type") or "") == "ref_text":
                continue
            source = _LONE_CR_RE.sub("\n", str(source_block.get("content") or "")).strip()
            if source:
                out.append((page_idx, block_idx, source))
    return out


def _title_lines(source: str, translated: str) -> list[tuple[str, str]]:
    """여러 줄 제목 블록 → Markdown에 적히는 꼴의 (원문, 번역) 쌍.

    OCR 후처리는 줄바꿈된 제목을 한 줄로 잇고 빈 줄 뒤(부제)는 문단으로 둔다. 번역이 빈 줄을
    잃었으면 가를 수 없다. 제목 줄은 본문 줄과 섞이지 않게 `# `을 붙인 키로 둔다."""
    originals, targets = _BLANK_LINE_RE.split(source), _BLANK_LINE_RE.split(translated)
    if "\n" not in source or len(originals) != len(targets):
        return []
    title = (f"# {' '.join(originals[0].split())}", " ".join(targets[0].split()))
    return [title, *zip(originals[1:], targets[1:])]


class LineMap(dict):
    """layout 원문(블록·줄) → 번역. 쪽마다 번역이 다른 원문은 그 쪽의 유닛에만 쓴다.

    머리글처럼 여러 쪽에 있는 글은 문맥이 달라 번역이 서로 다를 수 있다 — 전에는 매핑에서 빼
    Markdown 문단마다 요청을 하나씩 더 보냈다."""

    def __init__(self, shared: dict[str, str], pages: dict[int, dict[str, str]]) -> None:
        super().__init__(shared)
        self._pages = pages
        self._runs = line_runs(self)

    def on_page(self, number: int):
        """그 쪽(1부터)의 유닛에 쓸 (매핑, 여러 줄 묶음) — map_unit_lines에 그대로 넘긴다."""
        own = self._pages.get(number)
        if not own:
            return self, self._runs
        runs = {
            first: sorted([*found, *self._runs.get(first, ())], key=lambda run: len(run[0]), reverse=True)
            for first, found in line_runs(own).items()
        }
        return ChainMap(own, self), ChainMap(runs, self._runs)


def layout_line_map(
    source_pages: list,
    translated_pages: list,
    final_ids: set[str] | None = None,
) -> LineMap:
    """md 원문 한 줄 → layout 번역 한 줄 매핑 (layout을 단일 기준으로 쓰기 위한 재료).

    OCR merge 결과는 보통 각 layout 블록을 result.md의 한 줄로도 기록한다. md 유닛과
    layout 유닛을 따로 번역하면 같은 문장이 PDF와 Markdown에서 다르게 번역되므로,
    원문 한 줄과 layout 블록이 정확히 대응하면 layout 번역을 그대로 쓴다.

    final_ids가 주어지면 그 lay 유닛(번역 성공 또는 의도적 보존)의 블록만 쓴다 —
    번역에 실패해 원문이 남은 블록이 md 줄을 영어 그대로 '매핑'하지 않게 한다.
    ref_text는 매핑하지 않는다. 같은 원문의 번역이 쪽마다 다르면 그 쪽의 첫 번역을 on_page로만 준다.
    원문을 그대로 넘기면(translated_pages=source_pages) 덮일 수 있는 줄 — md 유닛 지연 판단용이다.
    """
    if not isinstance(source_pages, list) or not isinstance(translated_pages, list):
        return LineMap({}, {})
    candidates: dict[str, dict[int, str]] = {}  # 원문 → {쪽: 그 쪽의 첫 번역}
    conflicts: set[str] = set()
    for page_idx, block_idx, source in _layout_line_candidates(source_pages):
        if page_idx >= len(translated_pages):
            continue
        pno = source_pages[page_idx].get("page")
        if final_ids is not None and f"lay:{pno}:{block_idx}" not in final_ids:
            continue
        translated_page = translated_pages[page_idx]
        translated_blocks = (
            translated_page.get("blocks", []) if isinstance(translated_page, dict) else []
        )
        if block_idx >= len(translated_blocks):
            continue
        translated_block = translated_blocks[block_idx]
        if not isinstance(translated_block, dict):
            continue
        translated = _LONE_CR_RE.sub("\n", str(translated_block.get("content") or "")).strip()
        pairs = [(source, translated)]
        if "title" in str(source_pages[page_idx]["blocks"][block_idx].get("type") or "").lower():
            pairs += _title_lines(source, translated)
        number = pno if isinstance(pno, int) else page_idx + 1
        for original, text in pairs:
            # 한 줄 원문은 한 줄 번역만(줄 단위 치환이 줄 구조를 바꾸지 않게). 여러 줄 블록은
            # 유닛 전체 매핑에만 쓰이므로 번역의 줄 수가 달라도 된다.
            if not text or ("\n" in text and "\n" not in original):
                continue
            known = candidates.setdefault(original, {})
            if any(text != other for other in known.values()):
                conflicts.add(original)
            known.setdefault(number, text)
    pages: dict[int, dict[str, str]] = {}
    for original in conflicts:
        for number, text in candidates[original].items():
            pages.setdefault(number, {})[original] = text
    return LineMap(
        {original: next(iter(known.values())) for original, known in candidates.items()
         if original not in conflicts},
        pages,
    )


def line_runs(sources) -> dict[str, list[tuple[tuple[str, ...], str]]]:
    """여러 줄 layout 원문 → {첫 줄: [(줄 튜플, 원문 키), …]}(긴 것부터).

    md 유닛 하나가 layout 블록 여럿(단일 줄 제목·초록 + 여러 줄 저자 블록)을 이어 붙인 경우가
    있다 — Unlimited-OCR 25쪽 논문의 1쪽 md 유닛(19줄)은 7줄만 단일 줄 블록과 같고 나머지 12줄은
    3줄짜리 저자 블록 넷이었다. 연속한 md 줄 묶음이 여러 줄 블록과 줄 단위로 같으면 그 블록의
    번역으로 덮는다. 블록 안에 빈 줄이 있으면 묶음 매칭에 쓰지 않는다(유닛 전체 매칭만)."""
    runs: dict[str, list[tuple[tuple[str, ...], str]]] = {}
    for source in sources:
        if "\n" not in source:
            continue
        lines = tuple(line.strip() for line in source.split("\n"))
        if len(lines) < 2 or not all(lines):
            continue
        runs.setdefault(lines[0], []).append((lines, source))
    for candidates in runs.values():
        candidates.sort(key=lambda candidate: len(candidate[0]), reverse=True)
    return runs


def _title_text(line: str) -> str:
    """Markdown 제목 줄 → layout 제목 블록의 본문 (`## C \\#` → `C #`)."""
    return re.sub(r"(?<=[ \t])\\(?=#+\Z)", "", _TITLE_MARK_RE.sub("", line))


def _line_segments(lines: list[str], keys, runs) -> list[tuple[int, int, str | None]]:
    """md 유닛 줄을 layout 원문으로 덮은 구간 [(시작, 끝, 원문 키)] — 빈 줄은 '', 못 덮은 줄은 None.

    여러 줄 블록(연속 줄 묶음)이 같은 자리의 단일 줄 블록보다 먼저다."""
    segments: list[tuple[int, int, str | None]] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped:
            segments.append((index, index + 1, ""))
            index += 1
            continue
        for run, source in runs.get(stripped, ()):
            end = index + len(run)
            if tuple(line.strip() for line in lines[index:end]) == run:
                segments.append((index, end, source))
                index = end
                break
        else:
            texts = [stripped]
            if len(lines) == 1 and _TITLE_MARK_RE.match(stripped):
                # 제목 한 줄의 `#`은 Markdown에만 있다 — 표시는 restore_structure가 되살린다
                title = _title_text(stripped)
                texts += [title, f"# {title}"]
            key = next((text for text in texts if text in keys), None)
            segments.append((index, index + 1, key))
            index += 1
    return segments


def layout_covers_unit(src: str, sources, runs=None) -> bool:
    """md 유닛이 layout 원문으로 완전히 덮이는가 — 유닛 전체가 블록 하나와 같거나, 비어 있지 않은
    모든 줄이 단일 줄 블록 또는 여러 줄 블록의 연속 줄 묶음과 같다(map_unit_lines와 같은 규칙).
    runs는 line_runs(sources) — 유닛마다 다시 만들지 않게 호출자가 한 번 만들어 넘긴다."""
    if src.strip() in sources:
        return True
    segments = _line_segments(src.split("\n"), sources, line_runs(sources) if runs is None else runs)
    return any(key for _start, _end, key in segments) and all(
        key is not None for _start, _end, key in segments
    )


def settle_references(md_units: list[Unit], lay_units: list[Unit]) -> None:
    """참고문헌 제목 아래에서 서지 항목만 남기고 본문은 번역 대상으로 푼다.

    제목만 보는 스윕은 `Reference` 장·감사의 글과 그 아래 깊은 제목의 본문까지 원문으로 둔다.
    layout이 서지 항목(ref_text)을 구분한 문서는 그 구분을 따른다. 아니면 내용으로 판정하고,
    layout의 같은 항목도 함께 남겨 result.{lang}.md와 PDF가 같은 곳을 번역하게 한다."""
    body: set[str] = set()
    for unit in lay_units:
        if unit.skip_reason != "references":
            # 여러 줄 제목은 Markdown에서 한 줄이다
            body.update((*_nonempty_lines(unit.src), " ".join(unit.src.split())))

    def in_layout_body(unit: Unit) -> bool:
        lines = _nonempty_lines(unit.src)
        return bool(lines) and all(
            line in body or _title_text(line) in body for line in lines
        )

    swept = [unit for unit in md_units if unit.skip_reason == "references"]
    if any(unit.skip_reason == "references" for unit in lay_units):
        for unit in swept:
            if in_layout_body(unit):
                unit.skip_reason = ""
        return

    entries = _bibliography_units(md_units)
    for n, unit in enumerate(swept):
        if unit.id in entries:
            continue
        # 서지 목록의 제목은 목록과 함께 둔다 — layout이 있으면 그 제목 번역을 쓴다
        first = next((u for u in swept[n + 1:] if u.kind != "heading"), None)
        if (
            _REF_HEADING_RE.match(_TITLE_MARK_RE.sub("", unit.src).strip(" #\n")) and first is not None
            and first.id in entries and not in_layout_body(unit)
        ):
            continue
        unit.skip_reason = ""

    kept = {line for unit in swept if unit.id in entries for line in _nonempty_lines(unit.src)}
    kept -= {line for unit in md_units if unit.id not in entries for line in _nonempty_lines(unit.src)}
    for unit in lay_units:
        lines = _nonempty_lines(unit.src)
        if not unit.skip_reason and lines and (
            all(line in kept for line in lines) or " ".join(unit.src.split()) in kept
        ):
            unit.skip_reason = "references"


def _entries(unit: Unit) -> list[str]:
    """유닛 → 항목들. 이어진 번호 목록은 유닛 하나라, 한 글로 보면 제목들의 낱말이 쌓여 본문처럼 읽힌다."""
    text = re.sub(r"(?m)^[ \t]*>[ \t]?", "", unit.src).strip("\n")
    lines = text.split("\n")
    if unit.kind == "paragraph":
        # 줄바꿈은 대개 글이 접힌 자리다 — 앞줄이 항목으로 끝나고 뒷줄이 저자·번호로 시작해야 가른다.
        # 모든 줄이 항목으로 끝나면(제목부터 적은 항목) 한 줄을 한 항목으로 본다
        breaks = [n for n in range(1, len(lines)) if ends_citation(lines[n - 1])]
        starts = [n for n in breaks if starts_citation(lines[n])]
        if not starts and len(breaks) == len(lines) - 1:
            starts = breaks
    else:
        starts = _item_lines(text)
    starts = sorted({0, *starts})
    return ["\n".join(lines[a:b]) for a, b in zip(starts, [*starts[1:], len(lines)])]


def _bibliography_units(md_units: list[Unit]) -> set[str]:
    """참고문헌 제목 아래에서 내용이 서지인 유닛 id — 제목으로 나뉜 구간마다 판정한다."""
    sections: list[list[Unit]] = []
    open_section = False
    for unit in md_units:
        if unit.skip_reason != "references":
            open_section = False
        elif unit.kind == "heading" or not open_section:
            sections.append([])
            open_section = True
        if open_section and unit.kind in ("paragraph", "list", "blockquote"):
            sections[-1].append(unit)
    found: set[str] = set()
    for units in sections:
        cited: set[str] = set()
        dated: set[str] = set()
        total = 0
        for unit in units:
            entries = _entries(unit)
            whole = "\n".join(entries)
            hits = [is_citation(entry) for entry in entries]
            dates = [hit or has_source_date(entry) for hit, entry in zip(hits, entries)]
            total += sum(dates)
            if 2 * sum(hits) >= len(entries) or is_citation(whole):
                cited.add(unit.id)
            elif 2 * sum(dates) >= len(entries) or has_source_date(whole):
                dated.add(unit.id)
        # 저자 꼴을 못 알아본 목록도 연도가 거의 모든 항목에 있으면 서지다
        if (cited or total >= 3) and 2 * len(cited | dated) >= len(units):
            last = max(n for n, unit in enumerate(units) if unit.id in cited | dated)
            cited |= {
                unit.id for n, unit in enumerate(units)
                if may_be_citation(unit.src) or (n < last and names_source(unit.src))
            }
        found |= cited
    return found


def _keep_spacing(line: str, text: str) -> str:
    leading = line[:len(line) - len(line.lstrip())]
    trailing = line[len(line.rstrip()):]
    return f"{leading}{text}{trailing}"


def map_unit_lines(
    src: str, mapping: dict[str, str], *, partial: bool = False, runs=None,
) -> str | None:
    """md 유닛이 layout 번역으로 완전히 덮이면 그 결과, 아니면 None.

    유닛 전체가 블록 하나와 같으면 그 번역을 통째로, 아니면 비어 있지 않은 **모든**
    줄이 단일 줄 블록 또는 여러 줄 블록의 연속 줄 묶음으로 덮일 때 그 번역으로 바꾼 결과를
    돌려준다. 줄 앞뒤 공백은 보존한다(여러 줄 블록은 번역 줄 수가 같을 때 줄마다).

    reconcile을 유닛 단위로 한다(translate-llm-1). 종전 줄 단위 reconcile은 원문 줄로
    출력을 다시 만들어 매핑되지 않은 줄(여러 줄 블록·상충 중복·수식 정의 줄)을 영어로
    남기고, 1차에서 번역한 md 유닛 결과는 통째로 버렸다. 이제 한 줄이라도 매핑이
    없으면 그 유닛은 자기 번역(md 유닛 번역)을 쓴다.

    partial=True면 덮이지 않는 줄은 원문 그대로 두고 덮이는 줄만 바꾼다(하나도 없으면 None) —
    자기 번역이 실패해 원문으로 남은 유닛이 같은 문장의 layout 번역까지 버리지 않게 한다.
    runs는 line_runs(mapping) — 같은 mapping으로 여러 유닛을 볼 때 한 번 만들어 넘긴다.
    """
    whole = mapping.get(src.strip())
    if whole is not None:
        # 유닛 전체가 layout 블록 하나와 같다(여러 줄 블록 포함) — 그 번역을 통째로 쓴다
        lead = src[:len(src) - len(src.lstrip())]
        trail = src[len(src.rstrip()):]
        return f"{lead}{whole}{trail}"
    lines = src.split("\n")
    out: list[str] = []
    mapped_any = False
    for start, end, key in _line_segments(lines, mapping, line_runs(mapping) if runs is None else runs):
        if key == "":
            out.append(lines[start])
            continue
        if key is None:
            if not partial:
                return None
            out.extend(lines[start:end])
            continue
        mapped_any = True
        translated = mapping[key]
        if end - start == 1:
            out.append(_keep_spacing(lines[start], translated))
            continue
        # 번역 안의 빈 줄은 버린다 — md 문단 안에 빈 줄이 들어가면 문단이 둘로 갈라진다
        pieces = [piece.strip() for piece in translated.split("\n") if piece.strip()]
        if len(pieces) == end - start:
            out.extend(_keep_spacing(line, piece) for line, piece in zip(lines[start:end], pieces))
        else:
            lead = lines[start][:len(lines[start]) - len(lines[start].lstrip())]
            out.extend(f"{lead}{piece}" for piece in pieces)
    return "\n".join(out) if mapped_any else None
