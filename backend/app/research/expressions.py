"""Lexical patterns shared by source segmentation and exact scientific search."""

import re
import unicodedata

_NUMBER = r"\d+(?:[.,]\d+)?(?:[eE][+−-]?\d+)?"
_ATOM = rf"(?:[A-Za-zΑ-Ωα-ω]{{1,12}}(?:_[\w]{{1,8}})?|{_NUMBER}%?)"
_OPERATOR = r"\s*[=+*/×÷−^±-]\s*"
_PAREN = rf"\(\s*{_ATOM}(?:{_OPERATOR}{_ATOM})*\s*\)"
_TERM = rf"(?:{_PAREN}|{_ATOM})"
FORMULA = re.compile(
    rf"(?<![A-Za-z0-9_]){_TERM}(?:{_OPERATOR}{_TERM})+(?![A-Za-z0-9_])"
)
QUANTITY = re.compile(
    rf"(?<![\d.])[+−-]?{_NUMBER}(?:\s*(?:%p?|GHz|MHz|GiB|MiB|kg|mg|mm|cm|ms|GB|MB|°C))?"
)


def normalize(text: str) -> str:
    """Use the same whitespace, line-break and Unicode rules for search and citations."""
    text = re.sub(r"(?<=[a-zA-Z])-\s*\n\s*(?=[a-zA-Z])", "", text)
    return " ".join(unicodedata.normalize("NFC", text).split())


def literal(query: str) -> re.Pattern:
    """Relax spacing around operators without turning 8.7 into a hit on 18.7."""
    query = query.strip()
    if not query:
        raise ValueError("empty query")
    formula = FORMULA.fullmatch(query)
    if formula:
        terms = re.split(r"\s*([()=+*/×÷−^±-])\s*", query)
        pattern = r"\s*".join(re.escape(token) for token in terms if token)
    elif QUANTITY.fullmatch(query):
        matched = re.match(rf"[+−-]?{_NUMBER}", query)
        unit = query[matched.end() :].strip()
        pattern = re.escape(matched[0]) + (r"\s*" + re.escape(unit) if unit else "")
    else:
        pattern = re.escape(query)
    if query[0].isdigit():
        pattern = r"(?<![\d.−+-])" + pattern
    if query[-1].isdigit():
        pattern += r"(?!\d|[.,]\d)"
    if query.endswith("%"):
        pattern += r"(?!p\b)"
    if formula:
        pattern = r"(?<![A-Za-z0-9_])" + pattern + r"(?![A-Za-z0-9_])"
    return re.compile(pattern, re.IGNORECASE)
