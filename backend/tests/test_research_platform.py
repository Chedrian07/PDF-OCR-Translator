"""Research contract with isolated jobs, SQLite and controlled local inference."""

import asyncio
import json
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from PIL import Image

from app.research.analysis import chunks, size, verify
from app.research.bibliography import extract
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


def fixture(st, pages):
    job = st.store.create("paper.pdf", "multi", 200, page_separator="\n\n---\n\n")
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
    job = fixture(st, [PAGE, "Outside this scope", "Same. Same."])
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


def test_default_denial_and_revocation(client, paper, monkeypatch):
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
    assert client.post(url).json()["answered"] == 0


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
