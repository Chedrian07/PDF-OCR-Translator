"""변환 기록 검색 — GET /api/jobs?q=. 아직 화면에 불러오지 않은 작업까지 파일 이름으로 찾는다."""

import threading
import unicodedata
from pathlib import Path

import pytest


@pytest.fixture
def add(client):
    store = client.app.state.store
    count = 0

    def _add(name: str) -> str:
        nonlocal count
        job = store.create(name, "multi", 200)
        job.status = "done"
        job.created_at = f"2026-10-01T{count // 60:02d}:{count % 60:02d}:00+00:00"
        count += 1
        return job.id

    return _add


def _search(client, q: str, **params) -> dict:
    response = client.get("/api/jobs", params={"q": q, **params})
    assert response.status_code == 200, response.text
    return response.json()


def _ids(body: dict) -> list[str]:
    return [job["job_id"] for job in body["jobs"]]


def test_search_ignores_case_and_how_the_name_was_composed(client, add):
    korean = add(unicodedata.normalize("NFD", "연구 보고서 Final.pdf"))  # macOS에서 올린 이름
    german = add("STRASSE-Größe.pdf")
    add("other.pdf")
    for q in ("보고서", unicodedata.normalize("NFD", "보고서"), "서 fin", "FINAL", "  보고서 "):
        body = _search(client, q)
        assert _ids(body) == [korean] and body["total"] == 1 and body["has_more"] is False, q
    assert _ids(_search(client, "straße")) == [german]
    assert _search(client, "없는 이름") == {"jobs": [], "has_more": False, "total": 0}
    # 와일드카드·정규식이 아니라 글자 그대로다
    assert _search(client, ".*")["total"] == _search(client, "%")["total"] == 0


@pytest.mark.parametrize("q", ["", "   ", "\t"])
def test_blank_search_is_the_whole_list(client, add, q):
    ids = [add("a.pdf"), add("b.pdf")]
    assert _search(client, q) == client.get("/api/jobs").json()
    assert _ids(_search(client, q)) == ids[::-1]


def test_search_pages_through_matches_only(client, add):
    papers = []
    for index in range(7):
        papers.append(add(f"paper-{index}.pdf"))
        other = add(f"invoice-{index}.pdf")
    papers.reverse()
    first = _search(client, "paper", limit=3)
    assert (_ids(first), first["has_more"], first["total"]) == (papers[:3], True, 7)
    second = _search(client, "paper", limit=3, before=papers[2])
    assert (_ids(second), second["has_more"], second["total"]) == (papers[3:6], True, 7)
    last = _search(client, "paper", limit=3, before=papers[5])
    assert (_ids(last), last["has_more"], last["total"]) == (papers[6:], False, 7)
    # 커서는 목록의 위치다 — 검색에 맞지 않는 잡이어도 그 다음부터 잇는다
    assert _ids(_search(client, "paper", limit=2, before=other)) == papers[:2]
    assert client.get("/api/jobs?q=paper&before=j_000000000000").status_code == 422


def test_search_text_is_bounded(client, add):
    name = "가" * 60 + ".pdf"
    jid = add(name)
    assert _ids(_search(client, unicodedata.normalize("NFD", name))) == [jid]
    assert _search(client, "a" * 200)["total"] == 0
    refused = client.get("/api/jobs", params={"q": "a" * 201})
    assert refused.status_code == 422 and "200자" in refused.json()["detail"]


def test_search_reads_nothing_from_disk(client, add, monkeypatch):
    for index in range(5):
        add(f"paper-{index}.pdf")

    touched, here = [], threading.get_ident()

    def _recorded(original):
        def _call(self, *args, **kwargs):
            if threading.get_ident() == here:
                touched.append(str(self))
            return original(self, *args, **kwargs)

        return _call

    # 확인은 패치를 거둔 뒤에 한다 — pytest도 실패를 보고할 때 Path를 쓴다
    with monkeypatch.context() as patch:
        for name in ("stat", "open"):
            patch.setattr(Path, name, _recorded(getattr(Path, name)))
        missing = client.app.state.store.page(50, None, "없음")
        found = client.app.state.store.page(50, None, "paper-3")
    assert touched == []
    assert missing == ([], False, 0) and found[2] == 1
