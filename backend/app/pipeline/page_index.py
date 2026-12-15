"""Page lengths are in Python characters, including the final Markdown newline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..storage import atomic_json


class PageIndexError(ValueError):
    """The page boundaries cannot be matched to this Markdown file."""


def index_path(markdown: Path) -> Path:
    return markdown.with_suffix(".pages.json")


def read_markdown_text(markdown: Path) -> str:
    """Keep CRLF intact. The byte digest and page offsets depend on it."""
    with markdown.open(encoding="utf-8", newline="") as handle:
        return handle.read()


def _legacy_pages(text: str, separator: str) -> list[str]:
    # Old files may have been written with host-dependent line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    separator = separator.replace("\r\n", "\n").replace("\r", "\n")
    return text.split(separator) if separator else [text]


def write_index(markdown: Path, pages: list[str], separator: str, *, durable=True) -> None:
    text = separator.join(pages)
    atomic_json(index_path(markdown), {
        "version": 1,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "lengths": [len(page) for page in pages],
    }, durable=durable)


def read_pages(markdown: Path, text: str, separator: str, *, strict=False) -> list[str]:
    """Prefer verified boundaries. Legacy files retain their stored separator."""
    index = index_path(markdown)
    if not index.is_file() and not strict:
        return _legacy_pages(text, separator)
    try:
        record = json.loads(index.read_bytes())
        lengths = record["lengths"]
        if (record["version"] != 1 or not isinstance(lengths, list)
                or not all(type(n) is int and n >= 0 for n in lengths)):
            raise ValueError
        if record["sha256"] != hashlib.sha256(text.encode()).hexdigest():
            # Legacy editors may replace the Markdown in place. A different
            # number of sections cannot be mapped safely to physical pages.
            fallback = _legacy_pages(text, separator)
            if not strict and len(fallback) == len(lengths):
                return fallback
            raise ValueError
        pages = []
        start = 0
        for length in lengths:
            pages.append(text[start:start + length])
            start += length + len(separator)
        if separator.join(pages) != text or [len(page) for page in pages] != lengths:
            raise ValueError
        return pages
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise PageIndexError("Markdown 페이지 정보를 확인할 수 없습니다. 원본을 확인하세요.") from exc
