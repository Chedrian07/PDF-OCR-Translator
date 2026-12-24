"""업로드 → 번역 → 산출물 한 흐름 — 번역문이 뷰어 정렬·HTML·PDF 본문까지 실제로 닿는다.

브라우저 E2E(e2e-mock)와 같은 구성이다: 1쪽은 sample/sample.pdf와 글·좌표가 같은 영어 페이지,
2쪽은 번역할 문장이 없는 한국어 페이지. 원문이 이미 한국어인 기본 데모 출력으로는 원문을
그대로 돌려줘도 '한글이 있다'는 검사가 통과한다.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pymupdf
import pytest

from app.engine.fake import FakeEngine
from app.translate.client import OpenAICompatClient
from conftest import wait_done

SAMPLE = Path(__file__).resolve().parents[2] / "sample/sample.pdf"
SOURCE = (
    "This document validates PDF to Markdown conversion, "
    "including embedded figure extraction and table structure."
)
TARGET = "이 문서는 그림 추출과 표 구조를 포함한 변환을 검증합니다."


def _squash(text: str) -> str:
    """줄바꿈 위치는 조판 폭·글꼴에 따라 다르다 — 공백을 빼고 비교한다."""
    return re.sub(r"\s+", "", text)


@pytest.fixture
def sent(monkeypatch) -> list[str]:
    requests: list[str] = []

    def complete(_self, system, user, **_kwargs):
        if "용어집 편집자" in system:
            return "[]"
        source = user.rsplit("[번역할 원문]\n", 1)[-1].strip()
        requests.append(source)
        return source.replace(SOURCE, TARGET)

    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "mock")
    monkeypatch.setenv("OPENAI_MODEL", "mock")
    monkeypatch.setenv("TRANSLATE_CONTEXT", "0")
    monkeypatch.setattr(OpenAICompatClient, "complete", complete)
    return requests


def test_translation_reaches_the_rail_html_and_pdf(client, sent, monkeypatch):
    monkeypatch.setattr(client.app.state.engine, "english_pages", frozenset({"page_0001"}))
    created = client.post("/api/jobs", files={"file": ("sample.pdf", SAMPLE.read_bytes(), "application/pdf")})
    job = wait_done(client, created.json()["job_id"])
    assert job["status"] == "done", job
    url = f"/api/jobs/{job['job_id']}"
    assert client.post(url + "/translate").status_code == 202
    deadline = time.monotonic() + 30
    while (state := client.get(url + "/translate/state").json())["status"] == "running":
        assert time.monotonic() < deadline, state
        time.sleep(0.02)
    assert state["status"] == "done", state

    blocks = client.get(url + "/alignment?page=1&lang=ko").json()["blocks"]
    assert [b["target"] for b in blocks if b["source"] == SOURCE] == [TARGET]
    # 2쪽은 이미 한국어다 — 공급자에 보내지 않고 원문 그대로 둔다
    korean = client.get(url + "/alignment?page=2&lang=ko").json()["blocks"]
    assert korean and all(b["target"] == b["source"] and not b["translated"] for b in korean)
    assert sent and not any(re.search("[가-힣]", source) for source in sent)

    for route in ("/html?lang=ko", "/document.html?lang=ko"):
        html = client.get(url + route).text
        assert TARGET in html and SOURCE not in html, route

    exported = client.get(url + "/pdf?lang=ko&view=single")
    assert exported.status_code == 200, exported.text
    with pymupdf.open(stream=exported.content, filetype="pdf") as pdf:
        text = _squash(pdf[0].get_text())
    assert _squash(TARGET) in text and _squash(SOURCE) not in text
    assert client.get(url + "/pdf/report?lang=ko").json()["replaced"] > 0


def test_english_page_uses_the_same_text_in_markdown_and_layout():
    markdown, raw = FakeEngine._english_page("0.jpg")
    blocks = re.findall(r"<\|det\|>(\w+) \[[\d, ]+\]<\|/det\|>(.*)", raw)
    assert {kind for kind, _ in blocks} == {"title", "text", "image", "table"}
    assert all(content in markdown for _, content in blocks)
