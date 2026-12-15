"""Unlimited-OCR-2 token accounting independent of the text decoder's buffering."""

from __future__ import annotations

from .base import EngineError, OutputLimitError

PAGE_TOKEN = 128827
EOS_TOKEN = 1


class PageOutputLimit(OutputLimitError):
    limit_label = "MAX_PAGE_OUTPUT_TOKENS"

    def __init__(self, page: int, *, output: str | None = None):
        self.page = page
        # completed_prefix treats the final segment as unfinished. Never let
        # later segments in a forced multi-page transition hide an earlier cut.
        super().__init__(f"청크 {page}쪽에서 페이지 토큰 상한에 도달했습니다", output)


def first_capped_page(ids, limit: int) -> int | None:
    page = count = 0
    for token in ids:
        if token == PAGE_TOKEN:
            page += 1
            count = 0
        elif token != EOS_TOKEN:
            count += 1
            if count >= limit:
                return max(1, page)
    return None


def through_page(raw: str, page: int) -> str:
    """Include the unfinished segment for alignment, never later pages."""
    parts = raw.split("<PAGE>")
    return "<PAGE>".join(parts[:page + int(not parts[0].strip())])


class StreamTokens:
    """The pinned wheel sends a final nested output_ids row after finish_reason."""

    def __init__(self):
        self.ids: list[int] = []

    def append(self, rows) -> None:
        if not isinstance(rows, list):
            raise EngineError("SGLang output_ids must be an array")
        if rows and isinstance(rows[0], int):
            rows = [rows]
        for row in rows:
            if not isinstance(row, list) or any(type(t) is not int or t < 0 for t in row):
                raise EngineError("Malformed SGLang token sequence")
            # Support split deltas as well as cumulative snapshots. New
            # snapshots repeat the initial PAGE marker and the entire prefix.
            if (self.ids and self.ids[0] == PAGE_TOKEN and len(row) >= len(self.ids)
                    and row[:len(self.ids)] == self.ids):
                self.ids = row.copy()
            else:
                self.ids.extend(row)
