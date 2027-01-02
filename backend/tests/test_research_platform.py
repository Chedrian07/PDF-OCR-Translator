"""Research contract with isolated jobs, SQLite and controlled local inference."""

import asyncio
import csv
import io
import json
import sqlite3
import httpx
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from PIL import Image

from app.jobs import JobStore
from app.research.analysis import chunks, size, verify
from app.research.bibliography import extract, reference_list
from app.research.db import Library, RETENTION
from app.research.policy import guard, sending, before_send
from app.research.sources import crop
from app.pipeline.page_index import write_index

BASE = "/api/research/v1"
PAGE = "Abstention improves 8.7% across 36 settings. TN / (TN + FN)"


class Engine:
    def __init__(self):
        self.calls = []
        self.delay = 0

    async def providers(self):
        return {
            "providers": [
                {"id": p, "available": True, "models": ["fixture", "other"]}
                for p in ("ollama", "openai-chat")
            ]
        }

    async def ask(self, **kwargs):
        self.calls.append(kwargs)
        await asyncio.sleep(self.delay)
        if "single-choice" in kwargs["question"]:
            data = {
                "items": [
                    dict(
                        prompt=f"q{i}",
                        options=["one", "two"],
                        answer=1,
                        hint="hint",
                        explanation="secret explanation",
                        page=1,
                        quote="8.7%",
                    )
                    for i in range(5)
                ]
            }
        else:
            data = {
                "claims": [
                    dict(text=PAGE, quote=PAGE, page=1),
                    dict(text="Unsupported", quote="missing", page=999),
                ]
            }
        return SimpleNamespace(content=json.dumps(data))


def fixture(st, pages, *, external_allowed=True):
    job = st.store.create(
        "paper.pdf",
        "multi",
        200,
        page_separator="\n\n---\n\n",
        external_allowed=external_allowed,
    )
    path = job.dir / "result.md"
    path.write_text(job.page_separator.join(pages))
    write_index(path, pages, job.page_separator)
    job.progress["total_pages"] = len(pages)
    job.status = "done"
    (job.dir / "pages").mkdir(exist_ok=True)
    Image.new("RGB", (80, 120), "red").save(job.dir / "pages/page_0001.png")
    st.store.save(job)
    return job


@pytest.fixture
def paper(client):
    st = client.app.state
    st.llm_router = Engine()
    job = fixture(
        st, [PAGE, "Outside this scope", "Same. Same."], external_allowed=False
    )
    path = BASE + "/documents/" + job.document_id
    doc = client.get(path).json()
    body = dict(
        kind="chat",
        question="What changed?",
        scope=dict(mode="pages", pages=[1, 1]),
        revision_id=doc["revision_id"],
        policy_version=1,
        provider="ollama",
        model="fixture",
    )
    return job, path, body


def submit(client, path, body, token="one", status=202):
    r = client.post(path + "/runs", json=body, headers={"Idempotency-Key": token})
    assert r.status_code == status, r.text
    return r.json()


def finish(client, data):
    url = BASE + "/runs/" + data["run_id"]
    for _ in range(200):
        r = client.get(url).json()
        if r["state"] not in ("queued", "running", "verifying"):
            return r
        time.sleep(0.01)
    pytest.fail("Run did not finish")


def test_scopes_events_idempotency_and_unverified_claims(client, paper):
    job, path, body = paper
    engine = client.app.state.llm_router
    result = finish(client, submit(client, path, body))
    assert result["state"] == "succeeded", result
    assert result["coverage"]["used_pages"] == [1]
    assert "Outside" not in engine.calls[0]["context"]
    assert result["result"]["claims"][0]["value_check"] == "matched"
    assert result["result"]["claims"][1]["evidence_ids"] == []
    assert submit(client, path, body, status=200)["run_id"] == result["run_id"]
    submit(client, path, body | {"question": "changed"}, status=409)
    saved = finish(client, submit(client, path, body, "two"))
    assert saved["result"]["cache_hit"] and len(engine.calls) == 1
    events = client.get(saved["events_url"]).text
    assert "event: result" in events and "What changed?" not in events
    assert not client.get(
        saved["events_url"], headers={"Last-Event-ID": str(saved["version"])}
    ).text
    submit(
        client,
        path,
        body | {"selection": {"page": 2, "quote": "Outside"}},
        token="bad",
        status=422,
    )
    submit(
        client,
        path,
        body | {"scope": {"mode": "pages", "pages": [4]}},
        token="invalid",
        status=422,
    )
    check = body | {"kind": "verify", "result_id": result["run_id"]}
    submit(client, path, check, "same", 422)
    assert (
        finish(client, submit(client, path, check | {"model": "other"}, "other"))[
            "state"
        ]
        == "succeeded"
    )
    assert (
        client.get(path + "/results/" + result["run_id"]).json()["result"]
        == result["result"]
    )


def test_shared_evidence_and_conflict(client, paper):
    job, path, body = paper
    note = dict(
        kind="citation",
        body_md="$$TN$$\n\ntext",
        revision_id=body["revision_id"],
        selection={"page": 3, "quote": "Same."},
    )
    item = client.post(path + "/records", json=note).json()
    assert item["evidence"][0]["location"] == "page_only"
    note["selection"]["quote"] = "wrong"
    assert client.post(path + "/records", json=note).status_code == 409
    url = path + "/records/" + item["record_id"]
    for expected in (200, 409):
        r = client.patch(
            url, json={"body_md": "memo\n~code~"}, headers={"If-Match": "1"}
        )
        assert r.status_code == expected
    assert r.json()["detail"]["version"] == 2
    assert "memo" in client.get(path + "/export?format=csv").text
    assert client.get(BASE + "/search?q=memo").json()["items"][0]["field"] == "notes"
    for duplicate in [False, True]:
        data = client.post(
            path + "/imports", json=[{"local_id": "a", "body_md": "legacy"}]
        ).json()
        assert data["items"][0]["duplicate"] == duplicate
    pos = dict(page=2, fraction=0.4, version=0, revision_id=body["revision_id"])
    assert client.put(path + "/position", json=pos).status_code == 200
    assert client.put(path + "/position", json=pos).status_code == 409
    assert client.delete("/api/jobs/" + job.id).status_code == 204
    assert client.get("/api/jobs/" + job.id).status_code == 404
    assert client.get(path + "/records").status_code == 404
    assert not client.get(BASE + "/search?q=memo").json()["items"]
    assert client.post(path + "/restore", headers={"If-Match": "2"}).status_code == 200
    assert client.get(path + "/position").json()["fraction"] == 0.4
    assert len(client.get(path + "/records").json()["items"]) == 2


def test_upload_opt_out_and_revocation(client, paper, monkeypatch):
    job, path, body = paper
    st = client.app.state
    submit(client, path, body | {"provider": "openai-chat"}, status=403)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setenv("OPENAI_MODEL", "fixture")
    assert client.post("/api/jobs/" + job.id + "/translate", json={}).status_code == 403
    assert (
        client.post(
            "/api/jobs/" + job.id + "/qa",
            json={"provider": "openai-chat", "question": "test", "model": "fixture"},
        ).status_code
        == 403
    )
    assert client.post(path + "/lookups", json={}).status_code == 403
    assert not st.llm_router.calls
    assert (
        client.put(
            path + "/policy", json={"policy_version": 1, "external_allowed": True}
        ).status_code
        == 200
    )
    check = guard(st.library, job.document_id, True, 2)
    with pytest.raises(HTTPException) as denied:
        with sending(check):
            client.put(
                path + "/policy", json={"policy_version": 2, "external_allowed": False}
            )
            before_send("https://example.invalid", {}, "chat")
    assert denied.value.status_code == 403


def test_quiz_answers_never_in_public_history(client, paper):
    _, path, body = paper
    run = finish(client, submit(client, path, body | {"kind": "quiz"}))
    assert run["state"] == "succeeded"
    url = path + "/quizzes/" + run["run_id"] + "/attempts"
    a = client.post(url).json()
    assert len(a["items"]) == 5
    for route in (
        path + "/results",
        path + "/attempts",
        run["events_url"],
        path + "/export",
        BASE + "/search?q=secret",
    ):
        assert "secret explanation" not in client.get(route).text
    for i, item in enumerate(a["items"]):
        assert "answer" not in item
        answer = path + "/attempts/" + a["attempt_id"] + "/answers"
        for _ in range(2):
            result = client.post(
                answer, json={"item_id": item["id"], "choice": int(i != 0)}
            ).json()
    assert result["score"] == 4 and result["answered"] == 5
    assert (
        client.post(answer, json={"item_id": item["id"], "choice": 0}).status_code
        == 409
    )
    retry = client.post(url).json()
    assert retry["answered"] == retry["score"] == 0
    assert retry["attempt_id"] != a["attempt_id"]
    assert all(
        "answer" not in item and "explanation" not in item for item in retry["items"]
    )
    first = client.get(path + "/attempts?limit=1").json()
    assert first["items"] == [{k: v for k, v in retry.items() if k != "items"}]
    assert first["next_cursor"] == 1
    second = client.get(path + "/attempts?limit=1&cursor=1").json()
    assert second["items"][0]["score"] == 4
    assert second["items"][0]["answered"] == 5
    assert second["next_cursor"] is None
    assert "secret explanation" not in json.dumps(second)
    assert (
        client.post(
            path + "/attempts/" + retry["attempt_id"] + "/answers",
            json={"item_id": item["id"], "choice": True},
        ).status_code
        == 422
    )
    other = fixture(client.app.state, ["different document"])
    other_url = BASE + "/documents/" + other.document_id + "/attempts"
    assert client.get(other_url).json()["items"] == []
    assert client.get(other_url + "/" + a["attempt_id"]).status_code == 404
    client.app.state.store.move_document(paper[0].id)
    assert client.get(path + "/attempts").status_code == 404
    client.app.state.store.move_document(paper[0].id, True)
    assert client.get(path + "/attempts/" + a["attempt_id"]).json()["score"] == 4


def test_checkpointed_long_analysis_and_cancel(client, monkeypatch):
    st = client.app.state
    st.llm_router = Engine()
    job = fixture(st, ["" if i in (7, 83) else PAGE + " data" * 50 for i in range(100)])
    path = BASE + "/documents/" + job.document_id
    monkeypatch.setenv(
        "RESEARCH_MODELS", json.dumps({"ollama/fixture": {"max_input_tokens": 2800}})
    )
    body = dict(
        kind="summary",
        scope={"mode": "full"},
        provider="ollama",
        model="fixture",
        policy_version=1,
        revision_id=client.get(path).json()["revision_id"],
    )
    st.llm_router.delay = 0.05
    run = submit(client, path, body)
    for _ in range(100):
        if len(st.llm_router.calls) >= 2:
            break
        time.sleep(0.01)
    url = BASE + "/runs/" + run["run_id"]
    assert client.post(url + "/cancel").json()["state"] == "canceled"
    st.llm_router.delay = 0
    resumed = client.post(
        url + "/resume", json=body, headers={"Idempotency-Key": "again"}
    )
    assert resumed.status_code == 202, resumed.text
    done = finish(client, resumed.json())
    assert done["state"] == "partial", done
    assert len(done["coverage"]["used_pages"]) == 98
    assert done["coverage"]["missing_pages"] == [8, 84]
    assert done["result"]["parts"] > 1
    segments = done["result"]["part_coverage"]
    assert len(segments) == done["result"]["parts"]
    assert segments[0]["cache_hit"]
    assert done["result"]["merge_steps"] > 0
    assert [p for part in segments for p in part["pages"]] == done["coverage"][
        "used_pages"
    ]
    assert (
        sum(
            c["context"] == st.llm_router.calls[0]["context"]
            for c in st.llm_router.calls
        )
        == 1
    )


def test_image_evidence_and_version_change(client, paper):
    job, path, body = paper
    region = dict(page=1, bbox=[250, 250, 750, 750])
    submit(client, path, body | {"selection": region}, status=422)
    note = client.post(
        path + "/records",
        json=dict(selection=region, revision_id=body["revision_id"], body_md="diagram"),
    ).json()
    url = path + "/evidence/" + note["evidence_ids"][0]
    assert client.get(url + "?image=true").content.startswith(b"\x89PNG")
    (job.dir / "result.md").write_text(
        job.page_separator.join(["updated", "second", "third"])
    )
    assert client.get(path).json()["revision_id"] != body["revision_id"]
    assert client.get(url).json()["location"] == "previous_revision"
    assert client.get(url + "?image=true").status_code == 200
    with pytest.raises(HTTPException):
        crop(job.dir / "pages/page_0001.png", [200, 0, 100, 500])


def test_expiry_requires_journal_and_data(client, paper, monkeypatch):
    job, path, _ = paper
    store = client.app.state.store
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    store.move_document(job.id)
    now += RETENTION - 1
    store.move_document(job.id, True)
    store.move_document(job.id)
    now += RETENTION
    assert client.post(path + "/restore", headers={"If-Match": "4"}).status_code == 410
    store.purge_documents(lambda _: True)
    assert job.dir.exists()
    for _ in range(2):
        store.purge_documents(lambda _: False)
    assert not job.dir.exists()
    with store.library.connect() as db:
        assert not db.execute("SELECT * FROM documents").fetchall()
        assert db.execute("SELECT stage FROM purge_journal").fetchone()[0] == "deleted"


def test_missing_database_blocks_startup(tmp_path):
    library = Library(tmp_path)
    library.path.unlink()
    with pytest.raises(OSError):
        Library(tmp_path)


def test_boundaries_and_negative_examples():
    text = "가나다" * 40
    total = size("\n[Page 1]\n" + text)
    assert len(chunks({1: text}, total)) == 1
    assert len(chunks({1: text}, total - 1)) == 2
    for wrong in ("TN", "TN / (FN + TN)", "8.7% across 33 settings", "FN TN FP TP"):
        assert verify(wrong, PAGE) != "matched"
    assert not extract("Title\nReferences\nDOI:10.1234/other", "Title")["doi"]


def test_replay_events_and_shared_cancellation(client, paper):
    _, path, body = paper
    engine = client.app.state.llm_router
    engine.delay = 0.4
    thread = client.post(path + "/threads", json={"title": "methods"}).json()
    body["thread_id"] = thread["thread_id"]
    first = submit(client, path, body)
    second = submit(client, path, body, "duplicate")
    for _ in range(100):
        if (
            engine.calls
            and client.get(BASE + "/runs/" + second["run_id"]).json()["state"]
            == "running"
        ):
            break
        time.sleep(0.005)
    assert (
        client.post(BASE + "/runs/" + first["run_id"] + "/cancel").json()["state"]
        == "canceled"
    )
    result = finish(client, second)
    assert result["state"] == "succeeded"
    assert len(engine.calls) == 1
    events = client.get(result["events_url"], headers={"Last-Event-ID": "1"}).text
    assert events.startswith("id: 2\n") and "event: result" in events
    assert "event: progress" in events
    assert (
        len(
            client.get(path + "/threads/" + body["thread_id"] + "/messages").json()[
                "items"
            ]
        )
        == 2
    )
    assert not client.get(path + "/threads/main/messages").json()["items"]
    other = fixture(client.app.state, [PAGE])
    other_path = BASE + "/documents/" + other.document_id
    body["revision_id"] = client.get(other_path).json()["revision_id"]
    submit(client, other_path, body, "different", 404)


def test_never_cache_malformed_results(client, paper, monkeypatch):
    _, path, body = paper
    engine = client.app.state.llm_router
    with monkeypatch.context() as patch:

        async def bad(**kwargs):
            return SimpleNamespace(content='{"claims":[')

        patch.setattr(engine, "ask", bad)
        assert finish(client, submit(client, path, body))["state"] == "failed"
    assert finish(client, submit(client, path, body, "retry"))["state"] == "succeeded"
    assert len(engine.calls) == 1


def test_local_preanalysis_cannot_use_permitted_remote(client, paper):
    _, path, body = paper
    client.put(path + "/policy", json={"policy_version": 1, "external_allowed": True})
    submit(
        client,
        path,
        body
        | dict(
            kind="summary", trigger="local", provider="openai-chat", policy_version=2
        ),
        status=403,
    )
    assert not client.app.state.llm_router.calls


def test_labels_and_lookup_consent(client, paper, monkeypatch):
    _, path, _ = paper
    calls = []

    def limited(url, **kwargs):
        calls.append((url, kwargs["params"]))
        return httpx.Response(429, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", limited)
    folder = client.post(BASE + "/folders", json=dict(name="One")).json()
    child = client.post(
        BASE + "/folders", json=dict(name="Child", parent=folder["id"])
    ).json()
    assert (
        client.patch(
            BASE + "/folders/" + folder["id"],
            json=dict(name="Loop", parent=child["id"]),
            headers={"If-Match": "1"},
        ).status_code
        == 409
    )
    assert (
        client.patch(
            path, json={"folder_ids": [folder["id"]]}, headers={"If-Match": "1"}
        ).status_code
        == 200
    )
    assert not client.get(
        BASE + "/search", params=dict(q="8.7%", folder=child["id"])
    ).json()["items"]
    assert client.get(
        BASE + "/search", params=dict(q="8.7%", folder=folder["id"])
    ).json()["items"]
    meta = client.patch(
        path + "/metadata",
        headers={"If-Match": "2"},
        json={"title": "Public title", "year": "2025"},
    ).json()
    assert (
        client.post(
            path + "/lookups", json={"confirmed_title": meta["title"]}
        ).status_code
        == 403
    )
    client.put(path + "/policy", json={"policy_version": 1, "external_allowed": True})
    assert (
        client.post(path + "/lookups", json={"confirmed_title": "wrong"}).status_code
        == 422
    )
    assert not calls
    assert (
        client.post(path + "/lookups", json={"confirmed_title": meta["title"]}).json()[
            "status"
        ]
        == "limited"
    )
    assert calls[0][1] == dict(query="Public title", fields="title,year", limit=5)
    assert client.get(path + "/metadata").json() == meta


def test_registration_failure_preserves_original(client, sample_pdf, monkeypatch):
    st = client.app.state

    def fail(job):
        raise OSError("full")

    monkeypatch.setattr(st.library, "register", fail)
    monkeypatch.setattr(st.store, "_quarantine", lambda root: None)
    assert (
        client.post(
            "/api/jobs", files={"file": ("paper.pdf", sample_pdf, "application/pdf")}
        ).status_code
        == 507
    )
    [original] = list(st.store.jobs_dir.glob("j_*/source.pdf"))
    assert original.read_bytes() == sample_pdf
    assert not json.loads((original.parent / "meta.json").read_bytes())["submitted"]
    assert not st.store.list()


@pytest.mark.parametrize("allowed", [False, True])
def test_registration_interruption_preserves_upload_choice(
    tmp_path, allowed, monkeypatch
):
    library = Library(tmp_path)
    store = JobStore(tmp_path, library)
    job = store.create(
        "fixture.pdf", "multi", 200, staged=True, external_allowed=allowed
    )

    def interrupt_registration(job):
        raise SystemExit

    monkeypatch.setattr(library, "register", interrupt_registration)
    with pytest.raises(SystemExit):
        store.mark_submitted(job)

    for _ in range(2):
        restored = JobStore(tmp_path, Library(tmp_path))
        assert restored.load_existing() == []
        assert restored.get(job.id).status == "error"
        with restored.library.connect() as db:
            assert [
                tuple(row)
                for row in db.execute(
                    "SELECT external_allowed,policy_version FROM documents"
                )
            ] == [(int(allowed), 1)]


def test_schema_upgrade_and_missing_job_guard(tmp_path):
    from app.research.db import _SCHEMA

    root = tmp_path / ".library"
    root.mkdir()
    db = sqlite3.connect(root / "library.sqlite3")
    db.executescript(_SCHEMA)
    db.execute("INSERT INTO purge_journal VALUES('j_lost','deleted',0)")
    db.commit()
    db.close()
    for _ in range(2):
        library = Library(tmp_path)
        job = SimpleNamespace(id="j_lost")
        assert not library.register(job)
        with library.connect() as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 3
            assert not db.execute("SELECT * FROM documents").fetchall()


def test_expired_trash_is_not_readable_by_repeat_transition(client, paper):
    _, path, _ = paper
    assert client.post(path + "/trash", headers={"If-Match": "1"}).status_code == 200
    with client.app.state.library.connect(True) as db:
        db.execute("UPDATE documents SET purge_after=0")
    assert client.post(path + "/trash", headers={"If-Match": "1"}).status_code == 410


def test_no_remote_ocr_before_consent(settings):
    from app.engine.sglang import SGLangEngine

    settings.sidecar_url = "https://example.invalid"
    with pytest.raises(ValueError, match="OCR_SIDECAR_URL"):
        SGLangEngine(settings)


def test_resolve_groups_names_and_ambiguous_references():
    refs = reference_list(
        [
            (1, "See [1, 3–5] and Lee et al. (2024)."),
            (
                2,
                "2 References\n[1] First\n[4] Fourth\n[7] Seventh\nLee, R. 2024. Paper",
            ),
        ]
    )
    assert [r["mentions"] for r in refs] == [[1], [1], [], [1]]
    ambiguous = reference_list(
        [(1, "Park (2022)"), (2, "References\nPark, J. 2022. A\nPark, C. 2022. B")]
    )
    assert len(ambiguous) == 2
    assert all(r["ambiguous"] and not r["mentions"] for r in ambiguous)


def test_metadata_lookup_only_sends_identifier_and_rechecks_policy(
    client, paper, monkeypatch
):
    _, path, _ = paper
    allowed = client.put(
        path + "/policy", json={"policy_version": 1, "external_allowed": True}
    ).json()
    assert allowed["policy_version"] == 2
    meta = client.patch(
        path + "/metadata",
        json=dict(title="Never send", doi="10.1234/only"),
        headers={"If-Match": "1"},
    ).json()
    calls = []

    def respond(url, **kwargs):
        calls.append(url)
        assert "Never" not in url and "query" not in kwargs["params"]
        assert not kwargs["follow_redirects"]
        if "DOI:" in url:
            data = {"title": "Found", "paperId": "a" * 40}
        elif "/recommendations/" in url:
            data = {"recommendedPapers": []}
        else:
            data = {"data": []}
        return httpx.Response(200, json=data, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", respond)
    lookup = client.post(path + "/lookups", json={}).json()
    assert len(calls) == 3 and lookup["status"] == "success"
    assert lookup["related"] == lookup["citations"] == []
    assert client.post(path + "/lookups", json={}).json() == lookup and len(calls) == 3
    assert client.get(path + "/metadata").json() == meta

    def revoke(url, **kwargs):
        client.put(
            path + "/policy", json={"policy_version": 2, "external_allowed": False}
        )
        return respond(url, **kwargs)

    monkeypatch.setattr(httpx, "get", revoke)
    assert client.post(path + "/lookups", json={"force": True}).status_code in (
        403,
        409,
    )
    assert len(calls) == 4


def test_model_passage_ids_cannot_reach_unseen_pages():
    from app.research.analysis import claims

    rows, refs = claims(
        json.dumps(
            {
                "claims": [
                    {"text": "TN", "quote": "TN", "page": 1, "source_id": "p1s0"},
                    {
                        "text": "wrong page",
                        "quote": "TN",
                        "page": 1,
                        "source_id": "p2s0",
                    },
                    {
                        "text": "wrong source",
                        "quote": "TN",
                        "page": 1,
                        "source_id": "p1s7",
                    },
                ]
            }
        ),
        {1: "TN / (TN + FN)"},
        "v1",
    )
    assert len(refs) == 1
    assert rows[0]["value_check"] != "matched"
    assert not rows[1]["evidence_ids"] and not rows[2]["evidence_ids"]


def test_cross_page_excerpts_are_atomic_and_scope_checked(client, paper):
    _, path, body = paper
    selections = [dict(page=1, quote="8.7%"), dict(page=2, quote="Outside this scope")]
    payload = dict(
        kind="citation",
        body_md="excerpt",
        revision_id=body["revision_id"],
        selections=selections,
    )
    invalid = payload | dict(selections=[selections[0], dict(page=2, quote="missing")])
    assert client.post(path + "/records", json=invalid).status_code == 409
    assert not client.get(path + "/records").json()["items"]
    item = client.post(path + "/records", json=payload).json()
    assert [r["page"] for r in item["evidence"]] == [1, 2]
    submit(client, path, body | {"selections": selections}, "outside", 422)
    submit(
        client,
        path,
        body | {"selection": selections[0], "selections": selections},
        "both",
        422,
    )
    assert not client.app.state.llm_router.calls
    data = body | dict(selections=selections, scope=dict(mode="pages", pages=[2, 1]))
    run = finish(client, submit(client, path, data))
    assert run["state"] == "succeeded"
    assert [r["page"] for r in run["result"]["evidence"]][:2] == [1, 2]
    assert "Same. Same." not in client.app.state.llm_router.calls[0]["context"]


def test_reocr_refreshes_only_affected_segments_and_their_merge(client, monkeypatch):
    st = client.app.state
    st.llm_router = Engine()
    pages = [PAGE + " " + "x" * 650, "Bravo " + "y" * 650, "Charlie " + "z" * 650]
    job = fixture(st, pages)
    path = BASE + "/documents/" + job.document_id
    monkeypatch.setenv(
        "RESEARCH_MODELS", json.dumps({"ollama/fixture": {"max_input_tokens": 2200}})
    )
    body = dict(
        kind="summary",
        scope=dict(mode="full"),
        provider="ollama",
        model="fixture",
        revision_id=client.get(path).json()["revision_id"],
        policy_version=1,
    )
    first = finish(client, submit(client, path, body))
    assert first["state"] == "succeeded"
    assert first["result"]["parts"] == 3
    old_calls = len(st.llm_router.calls)
    pages[1] = pages[1].replace("Bravo", "Delta")
    result = job.dir / "result.md"
    result.write_text(job.page_separator.join(pages))
    write_index(result, pages, job.page_separator)
    revision = client.get(path).json()["revision_id"]
    assert revision != body["revision_id"]
    updated = finish(
        client, submit(client, path, body | dict(revision_id=revision), "revised")
    )
    assert updated["state"] == "succeeded"
    assert [p["cache_hit"] for p in updated["result"]["part_coverage"]] == [
        True,
        False,
        True,
    ]
    assert len(st.llm_router.calls) == old_calls + 2
    assert "Delta" in st.llm_router.calls[old_calls]["context"]
    assert "Merge these partial results" in st.llm_router.calls[-1]["question"]
    cached = finish(
        client, submit(client, path, body | dict(revision_id=revision), "current")
    )
    assert cached["cache_hit"] and len(st.llm_router.calls) == old_calls + 2
    assert all(ref["revision_id"] == revision for ref in updated["result"]["evidence"])
    assert all(
        "[Page 1]" not in call["context"] and "[Page 3]" not in call["context"]
        for call in st.llm_router.calls[old_calls:]
    )
    assert (
        client.get(path + "/results/" + first["run_id"]).json()["result"]["evidence"][
            0
        ]["location"]
        == "previous_revision"
    )


def test_library_search_metadata_quoted_pages_and_unique_paging(client):
    job = fixture(
        client.app.state,
        [
            "# Scientific results\nAuthors: Ada Example\nDOI: 10.1234/abc",
            "Rates were 18.7% then 8.7%p.",
            "Outcome 8.7 % and TN / (TN + FN)",
        ],
    )
    path = BASE + "/documents/" + job.document_id
    doc = client.get(path).json()

    def search(q, **values):
        response = client.get(BASE + "/search", params={"q": q, **values})
        assert response.status_code == 200
        return response.json()

    assert search("Ada Example", fields="metadata")["items"][0]["field"] == "metadata"
    assert not search("authors", fields="metadata")["items"]
    first = search("8.7%")["items"]
    assert [(item["page"], item["match"]) for item in first] == [(3, "8.7 %")]
    assert search("TN/(TN+FN)")["items"][0]["page"] == 3
    record = client.post(
        path + "/records",
        json=dict(
            body_md="Important 8.7%",
            revision_id=doc["revision_id"],
            selection=dict(page=3, quote="Outcome"),
        ),
    ).json()
    result = search("8.7%", limit=1)
    assert result["items"] == first and result["next_cursor"] == 1
    result = search("8.7%", cursor=1, limit=1)
    item = result["items"][0]
    assert item["page"] == 3 and item["record_id"] == record["record_id"]
    assert item["field"] == "notes" and result["next_cursor"] is None
    assert client.get(
        path + "/records", params={"record_id": item["record_id"]}
    ).json()["items"] == [record]
    assert not search("8.7%", fields="title")["items"]
    client.app.state.store.move_document(job.id)
    assert not search("8.7%")["items"]


def test_selective_legacy_import_and_filtered_exports(client, paper):
    job, path, body = paper
    original = {"local_id": "existing", "body_md": "Old quote", "kind": "note"}
    old_id = client.post(path + "/imports", json=[original]).json()["items"][0][
        "record_id"
    ]
    records = [
        dict(local_id="legacy", page=1, lang="orig", kind="highlight", body_md="8.7%"),
        dict(local_id="repeated", page=3, kind="citation", body_md="Same."),
        dict(
            local_id="qa-3",
            page=2,
            kind="answer",
            body_md="=quoted\n\nAnswer",
            history=True,
        ),
        dict(local_id="bad-page", page=100, body_md="Outside the document"),
        dict(local_id="bad-revision", page=2, revision_id="old", body_md="Outdated"),
        dict(original, page=2, kind="citation"),
    ]
    data = client.post(path + "/imports", json=records).json()
    assert (data["imported"], data["duplicates"], data["failed"]) == (3, 1, 2)
    assert data["items"][-1]["record_id"] == old_id
    records[2]["local_id"] = "qa-1"
    again = client.post(path + "/imports", json=records).json()
    assert again["duplicates"] == 4 and again["imported"] == 0
    items = client.get(path + "/records").json()["items"]
    assert len(items) == 4
    assert (
        next(x for x in items if x["kind"] == "highlight")["evidence"][0]["location"]
        == "exact"
    )
    assert (
        next(x for x in items if x["kind"] == "citation")["evidence"][0]["location"]
        == "page_only"
    )
    answer = client.get(
        path + "/export", params={"format": "csv", "kind": "answer"}
    ).text
    rows = list(csv.DictReader(io.StringIO(answer)))
    assert len(rows) == 1 and rows[0]["body_md"] == "'=quoted\n\nAnswer"
    assert "2쪽" in rows[0]["sources"] and rows[0]["document_id"] == job.document_id
    md = client.get(path + "/export", params={"q": "8.7%"}).text
    assert "8.7%" in md and "Same." not in md and body["revision_id"] in md
    assert not client.get(path + "/records?kind=automatic").json()["items"]
    assert len(client.get(path + "/records?kind=manual").json()["items"]) == 4


@pytest.mark.parametrize("workflow", ["reader", "markdown_zip"])
@pytest.mark.parametrize("preference", [None, "true", "false"])
def test_upload_transfer_policy_is_atomic_and_survives_restore(
    client, sample_pdf, workflow, preference
):
    form = {"workflow": workflow}
    if preference is not None:
        form["external_allowed"] = preference
    created = client.post(
        "/api/jobs",
        data=form,
        files={"file": ("sample.pdf", sample_pdf, "application/pdf")},
    )
    assert created.status_code == 202
    job = client.app.state.store.get(created.json()["job_id"])
    path = BASE + "/documents/" + job.document_id
    expected = dict(external_allowed=preference != "false", policy_version=1)
    assert client.get(path + "/policy").json() == expected
    assert client.delete("/api/jobs/" + job.id).status_code == 204
    assert client.post(path + "/restore", headers={"If-Match": "2"}).status_code == 200
    assert client.get(path + "/policy").json() == expected


@pytest.mark.parametrize("version", [1, 2])
def test_previous_defaults_migrate_once_and_explicit_policies_are_preserved(
    tmp_path, version
):
    from app.research.db import _SCHEMA, _EXECUTION_SCHEMA

    root = tmp_path / ".library"
    root.mkdir()
    with sqlite3.connect(root / "library.sqlite3") as db:
        db.executescript(
            _SCHEMA.replace(
                "external_allowed INTEGER NOT NULL DEFAULT 1",
                "external_allowed INTEGER NOT NULL DEFAULT 0",
            )
        )
        if version == 2:
            db.executescript(_EXECUTION_SCHEMA)
        db.executemany(
            """INSERT INTO documents(document_id,job_id,title,workflow,updated,external_allowed,policy_version,state)
        VALUES(?,?,'Public fixture','reader',1,?,?,?)""",
            [
                ("default", "a", 0, 1, "active"),
                ("explicit", "b", 0, 3, "active"),
                ("allowed", "c", 1, 2, "active"),
                ("trash", "d", 0, 1, "trashed"),
            ],
        )
    library = Library(tmp_path)

    def policies(db):
        return {
            row[0]: tuple(row[1:])
            for row in db.execute(
                "SELECT document_id,external_allowed,policy_version,epoch,state FROM documents"
            )
        }

    with library.connect(True) as db:
        assert policies(db) == {
            "default": (1, 2, 1, "active"),
            "explicit": (0, 3, 0, "active"),
            "allowed": (1, 2, 0, "active"),
            "trash": (1, 2, 1, "trashed"),
        }
        db.execute(
            """UPDATE documents SET external_allowed=0,policy_version=3 WHERE document_id='default'"""
        )
    directory = tmp_path / "e"
    directory.mkdir()
    job = SimpleNamespace(
        id="e",
        dir=directory,
        workflow="reader",
        filename="new",
        initial_external_allowed=True,
    )
    assert library.register(job)
    job.initial_external_allowed = False
    assert library.register(job)
    private = SimpleNamespace(
        id="f",
        dir=tmp_path / "f",
        workflow="reader",
        filename="private",
        initial_external_allowed=False,
    )
    private.dir.mkdir()
    assert library.register(private)
    library = Library(tmp_path)
    with library.connect() as db:
        assert policies(db)["default"] == (0, 3, 1, "active")
        assert policies(db)[job.document_id] == (1, 1, 0, "active")
        assert policies(db)[private.document_id] == (0, 1, 0, "active")
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
