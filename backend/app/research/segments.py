"""Bound model input by UTF-8 bytes while keeping the provenance of each passage."""

import re
from dataclasses import dataclass, field
from heapq import merge

from fastapi import HTTPException

from ..translate.masking import protected_spans
from ..translate.segment import split_markdown
from .expressions import FORMULA
from .sources import normalize

_BREAK = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
_ROW = re.compile(r"<tr\b[^>]*>.*?</tr\s*>", re.I | re.S)
_CAPTION = re.compile(r"^(?:table|tab\.|표)\s*[\dIVX]", re.I)
_NOTE = re.compile(r"^(?:notes?\b|units?\b|주\s*[:.]|단위\s*[:.]|[*†‡])", re.I)


def size(text):
    # A conservative upper bound for tokenizers with byte fallback.
    return len(text.encode())


@dataclass
class Window:
    text: str = ""
    sources: dict[str, tuple[int, str]] = field(default_factory=dict)
    quotes: dict[int, list[str]] = field(default_factory=dict)

    def contains(self, page, quote):
        return (
            type(page) is int
            and bool(quote)
            and any(quote in text for text in self.quotes.get(page, ()))
        )

    def extend(self, other):
        self.text = "\n".join(filter(None, (self.text, other.text)))
        self.sources.update(other.sources)
        for page, texts in other.quotes.items():
            self.quotes.setdefault(page, []).extend(texts)


def _table(unit):
    if unit.kind == "table":
        header, separator, *rows = unit.src.splitlines()
        return [header, separator], rows, []
    if unit.kind == "html" and re.search(r"<table\b", unit.src, re.I):
        rows = list(_ROW.finditer(unit.src))
        if len(rows) == 1:
            return [], [unit.src], []
        if len(rows) > 1:
            head = re.search(r"</thead\s*>", unit.src, re.I)
            start = sum(r.end() <= head.start() for r in rows) if head else 1
            foot = re.search(r"<tfoot\b", unit.src, re.I)
            end = sum(r.end() <= foot.start() for r in rows) if foot else len(rows)
            if 0 < start < end:
                return (
                    [unit.src[: rows[start].start()]],
                    [
                        unit.src[rows[j].start() : rows[j + 1].start()].rstrip()
                        if j + 1 < end
                        else rows[j].group()
                        for j in range(start, end)
                    ],
                    [unit.src[rows[end - 1].end() :]],
                )
    return None


def _blocks(body):
    """Retain all source gaps, including horizontal rules and unparsed OCR lines."""
    cursor = 0
    units = (
        split_markdown(body, "\f", pages=[body])
        if "|" in body or "<table" in body.lower()
        else []
    )
    protected = iter(protected_spans(body)) if units else iter(())
    span = next(protected, None)
    for i, unit in enumerate(units):
        table = _table(unit)
        if not table:
            continue
        header, rows, notes = table
        start = body.find(unit.src, cursor)
        if start < 0 or not rows:
            continue
        while span and span[1] <= start:
            span = next(protected, None)
        if span and span[0] <= start:
            continue
        end = start + len(unit.src)
        if i and _CAPTION.match(units[i - 1].src.strip()):
            caption = units[i - 1].src
            offset = body.rfind(caption, cursor, start)
            if offset >= cursor and not body[offset + len(caption) : start].strip():
                start = offset
                header.insert(0, caption)
        if i + 1 < len(units) and _NOTE.match(units[i + 1].src.strip()):
            note = units[i + 1].src
            rest = body[end:].lstrip()
            if rest.startswith(note):
                notes.append(note)
                end = len(body) - len(rest) + len(note)
        if body[cursor:start].strip():
            yield body[cursor:start].strip()
        yield header, rows, notes
        cursor = end
    if body[cursor:].strip():
        yield body[cursor:].strip()


def _atomic_spans(text):
    """OCR can leave equations without TeX delimiters, including inside TeX text."""
    equations = (m.span() for m in FORMULA.finditer(text))
    start = end = 0
    for first, last in merge(protected_spans(text), equations):
        if first >= end:
            if end:
                yield start, end
            start = first
        end = max(last, end)
    if end:
        yield start, end


def _sentences(text):
    spans = _atomic_spans(text)
    current = next(spans, None)
    start = 0
    for match in _BREAK.finditer(text):
        while current and current[1] <= match.start():
            current = next(spans, None)
        if current and current[0] <= match.start():
            continue
        yield text[start : match.start()]
        start = match.end()
    yield text[start:]


def _pieces(text, capacity):
    """Cut oversized prose at whitespace or a code point, never through an equation."""
    if size(text) <= capacity:
        yield text
        return
    spans = _atomic_spans(text)
    span = next(spans, None)
    start = 0
    while start < len(text):
        raw = text[start : start + capacity]
        end = start + len(raw.encode()[:capacity].decode(errors="ignore"))
        if end < len(text):
            whitespace = max(text.rfind(s, start, end) for s in (" ", "\n", "\t"))
            if whitespace > start + (end - start) // 2:
                end = whitespace
        while span and span[1] <= end:
            span = next(spans, None)
        if span and span[0] < end < span[1]:
            if span[0] > start:
                end = span[0]
            elif size(text[start : span[1]]) <= capacity:
                end = span[1]
            else:
                raise HTTPException(
                    413, "수식 또는 코드 한 개가 입력 한도를 초과합니다"
                )
        if end <= start:
            raise HTTPException(413, "입력 한도가 너무 작습니다")
        if piece := text[start:end].strip():
            yield piece
        start = end


def _page_windows(page, body, budget, annotate):
    label = f"\n[Page {page}]\n"
    capacity = budget - size(label)
    current = []
    used = 0
    serial = 0

    def entry(source):
        nonlocal serial
        tag = f"p{page}s{serial}"
        serial += 1
        prefix = f"[{tag}] " if annotate else ""
        return tag, source, prefix + source

    def emit(lines):
        text = label + "\n".join(line for _, _, line in lines)
        sources = {tag: (page, normalize(source)) for tag, source, _ in lines}
        joined = normalize("\n".join(source for _, source, _ in lines))
        return Window(text, sources, {page: [joined]})

    # Count the actual prefix before falling back to a conservative split.
    for block in _blocks(body):
        if isinstance(block, str):
            for sentence in _sentences(block):
                overhead = size(f"[p{page}s{serial}] ") if annotate else 0
                if annotate and size(sentence) + overhead > capacity:
                    overhead = size(f"[p{page}s{len(body)}] ")
                for piece in _pieces(sentence, capacity - overhead):
                    if not piece.strip():
                        continue
                    item = entry(piece.strip())
                    cost = size(item[2])
                    if current and used + cost > capacity:
                        yield emit(current)
                        current = []
                        used = 0
                    current.append(item)
                    used += cost + 1
            continue

        header, rows, notes = block
        before = [entry(s) for s in header if s.strip()]
        after = [entry(s) for s in notes if s.strip()]
        fixed = sum(size(line) + 1 for _, _, line in before + after)
        batch = []
        batch_cost = fixed
        for row in rows:
            item = entry(row)
            cost = size(item[2])
            if fixed + cost > capacity:
                raise HTTPException(413, "표 머리와 한 행이 입력 한도를 초과합니다")
            if batch and batch_cost + cost > capacity:
                if current:
                    yield emit(current)
                    current = []
                    used = 0
                yield emit(before + batch + after)
                batch = []
                batch_cost = fixed
            batch.append(item)
            batch_cost += cost + 1
        if current and used + batch_cost - 1 > capacity:
            yield emit(current)
            current = []
            used = 0
        current.extend(before + batch + after)
        used += batch_cost
    if current:
        yield emit(current)


def windows(pages, budget, *, annotate=True):
    if budget < 128:
        raise HTTPException(413, "모델 입력 한도에 맞춰 질문 또는 선택문을 줄이세요")
    result = []
    used = 0
    for page, body in pages.items():
        body = re.sub(r"(?<=[a-zA-Z])-\s*\n\s*(?=[a-zA-Z])", "", body).strip()
        for part in _page_windows(page, body, budget, annotate):
            cost = size(part.text)
            if cost > budget:
                raise HTTPException(413, "분석 구간이 모델 입력 한도를 초과했습니다")
            if not result or used + cost + 1 > budget:
                result.append(part)
                used = cost
            else:
                result[-1].extend(part)
                used += cost + 1
    if not result:
        raise HTTPException(422, "선택한 범위에 읽을 수 있는 근거가 없습니다")
    return result


def chunks(pages, budget):
    return [part.text for part in windows(pages, budget, annotate=False)]
