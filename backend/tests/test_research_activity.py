"""Exercise revocation against a model that has not returned any bytes."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException

from app.pipeline.page_index import write_index
from app.research import policy
from test_research_platform import BASE, PAGE, Engine, finish, fixture, submit


class Waiting(Engine):
    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.canceled = threading.Event()
        self.remote = 0

    async def ask(self, **kwargs):
        if kwargs["provider"] == "ollama":
            return await super().ask(**kwargs)
        policy.before_send("https://example.invalid/v1/chat/completions", {}, "chat")
        self.remote += 1
        self.started.set()
        try:
            await asyncio.wait_for(asyncio.Event().wait(), 5)
        except asyncio.CancelledError:
            self.canceled.set()
            raise
        raise AssertionError("Blocked model should have been canceled")


def permission(client, path, version, allow):
    return client.put(
        path + "/policy", json={"external_allowed": allow, "policy_version": version}
    )


@pytest.fixture
def waiting(client):
    st = client.app.state
    engine = st.llm_router = Waiting()
    job = fixture(st, [PAGE])
    path = BASE + "/documents/" + job.document_id
    assert permission(client, path, 1, True).status_code == 200
    public = client.get(path).json()
    assert "epoch" not in public
    doc = policy.guard(st.library, job.document_id, True)()
    return engine, job, path, doc


@pytest.mark.parametrize("change", ["revoke", "trash", "ocr"])
def test_invalidate_active_shared_and_queued_work(client, waiting, change):
    engine, job, path, doc = waiting
    body = dict(
        kind="chat",
        question="Compare",
        model="fixture",
        provider="openai-chat",
        scope={"mode": "full"},
        revision_id=doc["revision_id"],
        policy_version=2,
    )
    guard = policy.pinned(client.app.state.library, doc, True)
    first = submit(client, path, body)
    assert engine.started.wait(2)
    second = submit(client, path, body, "second")
    queued = submit(client, path, body | {"question": "Other"}, "queued")
    # A rejected stale update must not cancel valid work.
    assert permission(client, path, 1, False).status_code == 409
    assert not engine.canceled.is_set()
    if change == "revoke":
        assert permission(client, path, 2, False).status_code == 200
    elif change == "trash":
        assert client.delete("/api/jobs/" + job.id).status_code == 204
        assert (
            client.post(path + "/restore", headers={"If-Match": "2"}).status_code == 200
        )
    else:
        pages = [PAGE + " New source"]
        result = job.dir / "result.md"
        result.write_text(pages[0])
        write_index(result, pages, job.page_separator)
        assert client.get(path).json()["revision_id"] != doc["revision_id"]
    assert engine.canceled.wait(2)
    with pytest.raises(HTTPException):
        guard()
    for run in (first, second, queued):
        assert finish(client, run)["state"] == "interrupted"
    assert engine.remote == 1
    latest = client.get(path).json()
    local = body | dict(
        provider="ollama",
        policy_version=latest["policy_version"],
        revision_id=latest["revision_id"],
    )
    assert finish(client, submit(client, path, local, "local"))["state"] == "succeeded"
    assert engine.remote == 1 and len(engine.calls) == 1


def test_legacy_page_question_stops_during_header_wait(client, waiting):
    engine, job, path, _ = waiting
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(
            client.post,
            "/api/jobs/" + job.id + "/qa",
            json=dict(question="Compare", model="fixture", provider="openai-chat"),
        )
        assert engine.started.wait(2)
        assert permission(client, path, 2, False).status_code == 200
        assert engine.canceled.wait(2)
        assert pending.result(timeout=2).status_code == 409
    assert engine.remote == 1
