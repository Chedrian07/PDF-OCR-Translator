"""원문으로 남은 문단만 다시 번역하기 — POST /translate의 retry_failed.

끝난 번역에 실패한 문단이 섞여 있어도 force 없는 요청은 그 번역을 그대로 돌려주기만 했다. 남은 길은
문서 전체를 다시 과금하는 force뿐이었다. 실제 클라이언트로 로컬 가짜 서버를 불러, 서버가 받은 원문을 센다.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from conftest import wait_done
from test_translate_engine import koreanize

_SOURCE = "[번역할 원문]\n"
_PAGE = (
    "The alpha experiment number {page} describes every step in detail.\n\n"
    "The beta experiment number {page} reports the re-measured accuracy values.\n"
)


class _Provider:
    """`broken`에 든 문장은 영어 그대로 돌려준다 — 출력 검증에서 떨어져 원문으로 남는다."""

    def __init__(self) -> None:
        self.sources: list[str] = []
        self.broken: tuple[str, ...] = ()
        self.status = 200
        self.glossary: str | None = "[]"  # None이면 용어집 판정에 실패한다
        self.glossary_calls = 0
        self.gate: threading.Event | None = None
        provider = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                code, answer = provider.answer(body["messages"][-1]["content"])
                raw = json.dumps(answer).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def answer(self, prompt: str) -> tuple[int, dict]:
        if _SOURCE not in prompt:
            self.glossary_calls += 1
            if self.glossary is None:
                return 500, {"error": {"message": "injected"}}
            text = self.glossary
        else:
            source = prompt.split(_SOURCE, 1)[1]
            self.sources.append(source.strip())
            if self.gate is not None:
                self.gate.wait(20)
            if self.status != 200:
                return self.status, {"error": {"message": "injected"}}
            text = source if any(part in source for part in self.broken) else koreanize(source)
        return 200, {"choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant", "content": text}}]}

    def take(self) -> list[str]:
        taken, self.sources = sorted(self.sources), []
        return taken


@pytest.fixture
def provider(monkeypatch):
    fake = _Provider()
    thread = threading.Thread(
        target=fake.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    for name, value in {
        "OPENAI_BASE_URL": fake.url, "OPENAI_MODEL": "mock", "OPENAI_API_KEY": "mock",
        "TRANSLATE_API_MODE": "chat", "TRANSLATE_STREAM": "off", "TRANSLATE_MAX_RETRIES": "0",
        "TRANSLATE_REASONING": "off",  # 기본값이면 실패한 요청을 thinking 필드 없이 한 번 더 보낸다
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("app.api._warm_export_pdf", lambda *args: False)
    yield fake
    if fake.gate is not None:
        fake.gate.set()
    fake.server.shutdown()
    fake.server.server_close()


def _alpha(page: int) -> str:
    return f"The alpha experiment number {page} describes every step in detail."


def _beta(page: int) -> str:
    return f"The beta experiment number {page} reports the re-measured accuracy values."


@pytest.fixture
def job_url(client, sample_pdf, provider, monkeypatch) -> str:
    """3쪽 문서 — alpha 문장은 좌표 레이아웃에도 있고 beta 문장은 Markdown에만 있다."""
    monkeypatch.setattr(client.app.state.engine, "page_template", _PAGE)
    jid = client.post("/api/jobs", files={"file": ("a.pdf", sample_pdf)}).json()["job_id"]
    wait_done(client, jid)
    path = client.app.state.store.get(jid).dir / "layout.json"
    layout = json.loads(path.read_bytes())
    for number, page in enumerate(layout, 1):
        page["blocks"] = [b for b in page["blocks"] if b["type"] == "text"]
        page["blocks"][0]["content"] = _alpha(number)
    path.write_text(json.dumps(layout), encoding="utf-8")
    return f"/api/jobs/{jid}"


def _translate(client, url: str, **body):
    return client.post(f"{url}/translate", json=body)


def _finish(client, url: str) -> dict:
    jid = url.rsplit("/", 1)[1]
    deadline = time.monotonic() + 20
    while (jid, "ko") in client.app.state.translate_tasks:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    return client.get(f"{url}/translate/state").json()


def _first_run(client, url: str, provider, *broken: str) -> dict:
    provider.broken = broken
    assert _translate(client, url).status_code == 202
    state = _finish(client, url)
    assert state["status"] == "done", state
    provider.take()
    provider.broken = ()
    return state


def _korean(client, url: str) -> str:
    response = client.get(f"{url}/markdown?lang=ko")
    assert response.status_code == 200
    return response.text


def test_retry_sends_only_the_units_that_kept_the_source(client, provider, job_url):
    first = _first_run(client, job_url, provider, _beta(1), _beta(3))
    # 새로고침 뒤에도 버튼을 보일 수 있게 상태가 남은 수를 알려 준다
    assert first["counts"]["kept_original"] == 2 and first["counts"]["total"] > 2
    assert _beta(1) in _korean(client, job_url)

    plain = _translate(client, job_url)
    assert (plain.status_code, plain.json()["status"]) == (200, "done")
    assert provider.take() == []

    retry = _translate(client, job_url, lang="ko", force=False, retry_failed=True)
    assert (retry.status_code, retry.json()["status"]) == (202, "running")
    assert retry.json()["last_success"]["run_id"] == first["run_id"]
    second = _finish(client, job_url)
    assert provider.take() == [_beta(1), _beta(3)]
    assert second["status"] == "done" and second["run_id"] != first["run_id"]
    assert second["counts"]["kept_original"] == 0 and second["counts"]["translated"] == 2
    text = _korean(client, job_url)
    assert "The beta" not in text and koreanize(_beta(3)) in text

    # 남은 것이 없으면 끝난 번역처럼 답하고 아무것도 보내지 않는다
    again = _translate(client, job_url, retry_failed=True)
    assert (again.status_code, again.json()["status"]) == (200, "done")
    assert again.json()["run_id"] == second["run_id"]
    assert provider.take() == []


def test_retry_repairs_a_layout_block_and_its_paragraph_with_one_request(client, provider, job_url):
    first = _first_run(client, job_url, provider, _alpha(2))
    assert first["counts"]["kept_original"] > 0
    assert _translate(client, job_url, retry_failed=True).status_code == 202
    assert _finish(client, job_url)["counts"]["kept_original"] == 0
    assert provider.take() == [_alpha(2)]
    page = client.get(f"{job_url}/alignment?page=2&lang=ko").json()
    assert _alpha(2) not in _korean(client, job_url)
    assert koreanize(_alpha(2)) in json.dumps(page, ensure_ascii=False)


def test_failed_retry_keeps_the_translation_and_can_be_repeated(client, provider, job_url):
    first = _first_run(client, job_url, provider, _beta(1), _beta(3))
    before = _korean(client, job_url)
    provider.status = 401
    assert _translate(client, job_url, retry_failed=True).status_code == 202
    failed = _finish(client, job_url)
    assert failed["status"] == "error" and failed["last_success"] == first["last_success"]
    assert failed["counts"] == first["counts"]
    assert _korean(client, job_url) == before
    # 실패한 시도 뒤에도 보통 요청은 이전 번역을 돌려주고, 다시 시도는 같은 두 곳만 보낸다
    provider.status = 200
    provider.take()
    assert _translate(client, job_url).json()["run_id"] == first["run_id"]
    assert provider.take() == []
    assert _translate(client, job_url, retry_failed=True).status_code == 202
    assert _finish(client, job_url)["counts"]["kept_original"] == 0
    assert provider.take() == [_beta(1), _beta(3)]


def test_canceled_retry_keeps_the_translation_readable_all_the_time(client, provider, job_url):
    first = _first_run(client, job_url, provider, _beta(1), _beta(3))
    before = _korean(client, job_url)
    provider.gate = threading.Event()
    started = _translate(client, job_url, retry_failed=True)
    assert started.status_code == 202
    deadline = time.monotonic() + 20
    while not provider.sources:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    # 도는 동안 한 번 더 누르면 그 실행에 붙는다
    joined = _translate(client, job_url, retry_failed=True)
    assert (joined.status_code, joined.json()["run_id"]) == (200, started.json()["run_id"])
    assert _korean(client, job_url) == before
    assert client.post(f"{job_url}/translate/cancel").status_code == 202
    provider.gate.set()
    state = _finish(client, job_url)
    assert state["status"] == "canceled" and state["counts"] == first["counts"]
    assert _korean(client, job_url) == before


def test_retry_does_not_bill_the_whole_document_after_a_model_change(
    client, provider, job_url, monkeypatch,
):
    """캐시는 모델·프롬프트·샘플링마다 다르다. 설정을 바꾼 뒤의 '실패한 문단만'은 전부를 다시 보낸다."""
    first = _first_run(client, job_url, provider, _beta(1))
    monkeypatch.setenv("OPENAI_MODEL", "other")
    refused = _translate(client, job_url, retry_failed=True)
    assert refused.status_code == 409 and "전체" in refused.json()["detail"]
    assert provider.take() == []
    state = client.get(f"{job_url}/translate/state").json()
    assert (state["status"], state["run_id"]) == ("done", first["run_id"])

    monkeypatch.setenv("OPENAI_MODEL", "mock")
    assert _translate(client, job_url, retry_failed=True).status_code == 202
    _finish(client, job_url)
    assert provider.take() == [_beta(1)]


def test_force_still_sends_everything(client, provider, job_url):
    _first_run(client, job_url, provider, _beta(1))
    assert _translate(client, job_url, force=True, retry_failed=True).status_code == 202
    assert _finish(client, job_url)["status"] == "done"
    assert set(provider.take()) == {f(n) for f in (_alpha, _beta) for n in (1, 2, 3)}


def test_retry_shares_the_rate_limit(client, provider, job_url):
    _first_run(client, job_url, provider, _beta(1))
    limiter = client.app.state.abuse_guards["translate"].limiter
    limiter.limit = 1
    refused = _translate(client, job_url, retry_failed=True)
    assert refused.status_code == 429 and int(refused.headers["Retry-After"]) >= 1
    assert provider.take() == []


_NEW_TERMS = json.dumps([
    {"src": "alpha experiment", "ko": "알파 실험", "policy": "B"},
    {"src": "beta experiment", "ko": "베타 실험", "policy": "D"},
], ensure_ascii=False)


def test_retry_after_a_canceled_full_run_still_sends_only_the_failed_unit(client, provider, job_url):
    """전체 다시 번역은 용어집부터 새로 만든다. 취소되면 읽을 수 있는 번역은 이전 용어집의 것이다."""
    _first_run(client, job_url, provider, _beta(2))
    provider.glossary, provider.gate = _NEW_TERMS, threading.Event()
    assert _translate(client, job_url, force=True).status_code == 202
    deadline = time.monotonic() + 20
    while not provider.sources:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert client.post(f"{job_url}/translate/cancel").status_code == 202
    provider.gate.set()
    assert _finish(client, job_url)["status"] == "canceled"
    provider.take()
    provider.gate = None
    assert _translate(client, job_url, retry_failed=True).status_code == 202
    assert _finish(client, job_url)["counts"]["kept_original"] == 0
    assert provider.take() == [_beta(2)]


def test_retry_uses_the_stored_glossary_although_its_judgement_had_failed(client, provider, job_url):
    """판정을 다시 하면 새 용어가 든 문단의 캐시 키가 모두 바뀌어 번역한 문단까지 다시 보냈다."""
    folder = client.app.state.store.get(job_url.rsplit("/", 1)[1]).dir / "translations/ko"
    provider.glossary = None
    first = _first_run(client, job_url, provider, _beta(2))
    assert first["counts"]["kept_original"] == 1 and provider.glossary_calls == 1
    assert any("용어집" in warning for warning in first["warnings"])
    stored = (folder / "glossary.json").read_bytes()

    provider.glossary = _NEW_TERMS
    assert _translate(client, job_url, retry_failed=True).status_code == 202
    second = _finish(client, job_url)
    assert second["counts"]["kept_original"] == 0 and second["counts"]["translated"] == 1
    assert provider.take() == [_beta(2)] and provider.glossary_calls == 1
    assert (folder / "glossary.json").read_bytes() == stored
    # 용어집이 아직 임시라는 사실은 남아, 전체를 다시 번역할 때 판정한다
    assert any("용어집" in warning for warning in second["warnings"])
    assert _translate(client, job_url, force=True).status_code == 202
    third = _finish(client, job_url)
    assert provider.glossary_calls == 2 and len(provider.take()) == 6
    assert "베타 실험" in (folder / "glossary.json").read_text(encoding="utf-8")
    assert not any("용어집" in warning for warning in third.get("warnings", []))


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_retry_flag_must_be_a_boolean(client, provider, job_url, value):
    assert _translate(client, job_url, retry_failed=value).status_code == 422
    assert provider.take() == []
