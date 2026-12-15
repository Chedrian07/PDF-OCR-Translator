"""페이지 Q&A (Localight 이식) — 요청 스키마 + 페이지 컨텍스트 헬퍼.

라우트는 api.py의 POST /jobs/{job_id}/qa가 담당한다. result.md의 물리 페이지
인덱스로 현재 쪽의 텍스트만 읽는다. 이전 작업은 저장된 구분자로 페이지를 찾는다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .pipeline.page_index import read_markdown_text, read_pages

# Localight app/schemas.py의 어휘 그대로 — 'default'는 프로바이더 페이로드에서 생략됨
ReasoningEffort = Literal[
    "default", "none", "minimal", "low", "medium", "high", "xhigh", "max"
]
ReasoningSummary = Literal["none", "auto", "concise", "detailed"]


class AskRequest(BaseModel):
    """Localight AskRequest 계약 (question 1–2000자, page 1-based)."""

    question: str = Field(min_length=1, max_length=2_000)
    page: int | None = Field(default=None, ge=1)  # None이면 1페이지
    provider: str | None = None                   # None이면 settings.llm_provider
    model: str | None = None                      # None이면 router.default_model(provider)
    # Localight 스키마 기본은 'low'였지만 여기서는 서버 설정(LLM_REASONING_EFFORT)이
    # 기본값의 단일 출처다 — None이면 settings.llm_reasoning_effort로 해석한다.
    reasoning_effort: ReasoningEffort | None = None
    reasoning_summary: ReasoningSummary = "none"
    thinking: bool = True


def get_page_context(job_dir: Path, page: int, page_separator: str) -> tuple[int, str]:
    """저장된 물리 페이지 인덱스 또는 이전 작업의 구분자로 해당 쪽만 읽는다."""
    md_path = Path(job_dir) / "result.md"
    text = read_markdown_text(md_path) if md_path.is_file() else ""
    if not text.strip():
        return 0, ""
    pages = read_pages(md_path, text, page_separator)
    if not (1 <= page <= len(pages)):
        return len(pages), ""
    return len(pages), pages[page - 1].strip()
