"""Offline discovery and controlled provider tests. Never contact an external service."""

from concurrent.futures import ThreadPoolExecutor
import logging
import threading
import time

import httpx
import pytest

from app.research.bibliography import extract
from app.research.scholar import GRAPH, RECOMMEND

BASE = "/api/research/v1/documents/"
DOI = "10.1234/shared"
ID = "a" * 40


def add(client, title, *pages, allow=False):
    store = client.app.state.store
    job = store.create(
        title + ".pdf",
        "multi",
        144,
        page_separator="\n\n---\n\n",
        external_allowed=False,
    )
    (job.dir / "result.md").write_text(job.page_separator.join(pages))
    job.progress["total_pages"] = len(pages)
    job.status = "done"
    store.save(job)
    path = BASE + job.document_id
    if allow:
        response = client.put(
            path + "/policy", json={"external_allowed": True, "policy_version": 1}
        )
        assert response.status_code == 200
    return path


def answer(url, data, status=200, **headers):
    return httpx.Response(
        status, json=data, headers=headers, request=httpx.Request("GET", url)
    )


def test_local_references_citations_topics_and_duplicates_without_consent(
    client, monkeypatch
):
    monkeypatch.setattr(
        httpx, "get", lambda *a, **kw: pytest.fail("Unexpected network access")
    )
    target = add(
        client,
        "Target",
        "# Calibration under distribution shifts\narXiv:2401.00123v3\nAbstention thresholds improve calibration.",
        "References\n[1] K. Author. doi:10.1234/BASE.",
    )
    duplicate = add(client, "Duplicate", "# Reprint\narXiv:2401.00123v1")
    cited = add(client, "Earlier", "# Earlier work on uncertainty\nDOI:10.1234/base")
    citing = add(
        client,
        "Later",
        "# Later work\n# References\n[4] https://arxiv.org/abs/2401.00123",
    )
    related = add(
        client,
        "Related",
        "# Other experiments\nTemperature calibration and abstention thresholds",
    )
    hidden = add(client, "Trashed", "# Hidden\nCalibration and abstention")
    add(client, "Unrelated", "# Habitat\nWater birds.")
    assert client.post(hidden + "/trash", headers={"If-Match": "1"}).status_code == 200
    response = client.get(target + "/relations").raise_for_status().json()
    assert response["blocked"] and response["status"] == "unqueried"
    for field, expected in (
        ("internal", duplicate),
        ("internal_references", cited),
        ("internal_citations", citing),
        ("internal_related", related),
    ):
        assert [BASE + r["document_id"] for r in response[field]] == [expected]
    assert response["internal_citations"][0]["page"] == 1
    assert response["internal_references"][0]["page"] == 2
    assert "abstention" in response["internal_related"][0]["terms"]
    assert client.post(target + "/lookups", json={}).status_code == 403


@pytest.mark.parametrize(
    "body",
    [
        "Abstract\nDOI:10.1234/not-ours",
        "# References\nhttps://doi.org/10.1234/reference",
        "References\narXiv:2101.01234",
        "arXiv:2101.01234x",
        "DOI:10.1234/a\nDOI:10.1234/b",
        "DOI:10.1234/" + "z" * 250,
    ],
)
def test_unreliable_identifier_does_not_trigger_automatic_lookup(body):
    meta = extract(body, "known.pdf")
    assert not meta["doi"] and not meta["arxiv"]


def test_cached_results_survive_rate_limit_and_forced_refresh(client, monkeypatch):
    path = add(client, "Test", "# Test\nDOI:" + DOI, allow=True)
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        assert not kwargs["trust_env"] and not kwargs["follow_redirects"]
        if len(calls) > 3:
            return answer(url, {}, 429, **{"Retry-After": "700"})
        if url.startswith(RECOMMEND):
            return answer(
                url, {"recommendedPapers": [{"title": "Other", "paperId": "c" * 40}]}
            )
        if url.endswith("/citations"):
            return answer(url, {"data": []})
        return answer(
            url, {"paperId": ID, "title": "Test", "externalIds": {"DOI": DOI}}
        )

    monkeypatch.setattr(httpx, "get", get)
    prior = client.post(path + "/lookups", json={}).json()
    assert prior["status"] == "success"
    limited = client.post(path + "/lookups", json={"force": True}).json()
    assert limited["status"] == "limited"
    assert limited["retry_at"] - time.time() > 690
    assert limited["fetched"] == prior["fetched"]
    assert limited["related"] == prior["related"]
    assert sorted(limited["stale"]) == ["citations", "related"]
    assert client.post(path + "/lookups", json={"force": True}).json() == limited
    second = add(client, "Second", "# Another\nDOI:10.1234/second", allow=True)
    assert client.post(second + "/lookups", json={}).json()["status"] == "limited"
    assert len(calls) == 4
    assert (
        client.put(
            path + "/policy", json={"external_allowed": False, "policy_version": 2}
        ).status_code
        == 200
    )
    response = client.get(path + "/relations").json()
    assert response["blocked"] and response["related"] == prior["related"]
    assert client.post(path + "/lookups", json={}).status_code == 403


def test_confirmed_titles_and_cursor_are_bound_to_returned_papers(client, monkeypatch):
    path = add(client, "Test", "# Title one\nPrivate text", allow=True)
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs["params"]))
        if url == GRAPH + "search":
            return answer(
                url,
                {
                    "data": [
                        {"title": "One", "paperId": ID},
                        {"title": "Two", "paperId": "b" * 40},
                    ]
                },
            )
        if url.startswith(RECOMMEND):
            return answer(url, {"recommendedPapers": []})
        offset = kwargs["params"]["offset"]
        return answer(
            url,
            {
                "next": 20 if not offset else None,
                "data": [
                    {"citingPaper": {"title": "One", "paperId": "c" * 40}},
                    {
                        "citingPaper": {
                            "title": "Two",
                            "paperId": "d" * 40 if offset else "c" * 40,
                        }
                    },
                ],
            },
        )

    monkeypatch.setattr(httpx, "get", get)
    assert (
        client.post(path + "/lookups", json={"confirmed_title": "Not this"}).status_code
        == 422
    )
    assert not calls
    assert (
        len(
            client.post(
                path + "/lookups", json={"confirmed_title": "Title one"}
            ).json()["candidates"]
        )
        == 2
    )
    assert calls[0][1]["query"] == "Title one"
    assert (
        client.post(path + "/lookups", json={"candidate": "f" * 40}).status_code == 422
    )
    first = client.post(path + "/lookups", json={"candidate": ID}).json()
    assert (
        first["next_cursor"] == 20
        and len(first["citations"]) == 1
        and first["paper"]["title"] == "One"
    )
    assert client.post(path + "/lookups", json={"cursor": 200}).status_code == 409
    second = client.post(path + "/lookups", json={"cursor": 20}).json()
    assert second["next_cursor"] is None and len(second["citations"]) == 2
    assert len(calls) == 4
    assert "Private" not in str(calls)


def test_parallel_refresh_sends_one_identifier_and_one_request_per_collection(
    client, monkeypatch
):
    path = add(client, "Test", "# Test\nDOI:" + DOI, allow=True)
    calls = []
    waiting = threading.Event()
    release = threading.Event()
    joined = threading.Event()

    def get(url, **kwargs):
        calls.append(url)
        if url.endswith("/citations"):
            return answer(url, {"data": []})
        if url.startswith(RECOMMEND):
            return answer(url, {"recommendedPapers": []})
        waiting.set()
        assert release.wait(5)
        return answer(url, {"paperId": ID, "title": "Test"})

    monkeypatch.setattr(httpx, "get", get)
    scholar = client.app.state.scholar
    original = scholar.run

    def observe(key, load):
        if key in scholar.pending:
            joined.set()
        return original(key, load)

    monkeypatch.setattr(scholar, "run", observe)

    def refresh():
        return (
            client.post(path + "/lookups", json={"force": True})
            .raise_for_status()
            .json()
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(refresh)
        assert waiting.wait(5)
        second = pool.submit(refresh)
        try:
            assert joined.wait(5)
        finally:
            release.set()
        assert first.result() == second.result()
    assert len(calls) == 3


def test_mismatch_and_malformed_collection_do_not_look_like_zero_results(
    client, monkeypatch
):
    path = add(client, "Test", "# Title\nDOI:" + DOI, allow=True)

    def get(url, **kwargs):
        if url.startswith(RECOMMEND):
            return answer(url, {"recommendedPapers": [{"paperId": "invalid"}]})
        if url.endswith("/citations"):
            return answer(url, {"data": []})
        return answer(
            url, {"paperId": ID, "title": "Title", "externalIds": {"DOI": reported_doi}}
        )

    monkeypatch.setattr(httpx, "get", get)
    reported_doi = "10.1111/different"
    mismatch = client.post(path + "/lookups", json={}).json()
    assert mismatch["status"] == "failed" and "related" not in mismatch
    reported_doi = DOI
    partial = client.post(path + "/lookups", json={"force": True}).json()
    assert (
        partial["status"] == "partial"
        and "related" not in partial
        and partial["citations"] == []
    )


def test_httpx_logs_never_include_the_query(caplog):
    logger = logging.getLogger("httpx")
    with caplog.at_level(logging.INFO, logger="httpx"):
        logger.info(
            "HTTP Request: %s %s",
            "GET",
            httpx.URL(GRAPH + "search?query=private-title"),
        )
    assert "private-title" not in caplog.text
    assert "Semantic Scholar" in caplog.text


def test_citation_previews_preserve_names_fields_and_special_characters(client):
    path = add(
        client,
        "fallback",
        "Title: HDL & a_2\nAuthors: Kim, Jiho; 이수현\nYear: 2026\nJournal: R&D\nVolume: 3\nIssue: 2\nPages: 21-34\nDOI: 10.1234/base",
    )
    meta = client.get(path + "/metadata").json()
    assert meta["source"] == "candidate"
    assert meta["pages"] == "21-34"
    for fmt, expected in {
        "apa": "Kim, J., & 이수현. (2026). HDL & a_2. R&D, 3(2), 21–34. https://doi.org/10.1234/base",
        "ieee": "[1] J. Kim and 이수현, “HDL & a_2,” R&D, vol. 3, no. 2, pp. 21–34, 2026, doi: 10.1234/base.",
    }.items():
        result = client.get(path + "/citations?format=" + fmt).json()
        assert result["citation"] == expected
        assert result["missing"] == []
    bib = client.get(path + "/citations").json()["citation"]
    assert r"title = {{HDL \& a\_2}}" in bib
    assert "pages = {21--34}" in bib
    assert "author = {Kim, Jiho and 이수현}" in bib
    edited = client.patch(
        path + "/metadata",
        headers={"If-Match": str(meta["version"])},
        json={"title": "Revision"},
    ).json()
    assert edited["authors"] == meta["authors"] and edited["source"] == "user"
    assert edited["pages"] == "21-34"
    assert (
        client.get(path + "/citations").json()["citation"].splitlines()[0]
        == bib.splitlines()[0]
    )


def test_missing_fields_and_duplicate_citation_keys(client):
    outputs = [
        client.get(add(client, "Identical", "# Heading") + "/citations").json()
        for _ in range(2)
    ]
    assert outputs[0]["missing"] == ["authors", "year", "venue"]
    assert outputs[0]["citation"] != outputs[1]["citation"]
    for record in outputs:
        assert "?" not in record["citation"] and "year =" not in record["citation"]
        assert record["citation"].startswith("@misc{")
