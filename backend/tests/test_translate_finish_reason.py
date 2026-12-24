"""응답 종료 사유 — 서버마다 다른 표기를 받아들이고, 모르는 값은 그 유닛만 거부한다."""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.translate import client as client_mod
from app.translate.client import OpenAICompatClient
from app.translate.engine import run_translation
from app.translate.types import (
    TranslateAPIError,
    TranslateConfig,
    TranslateContentRejected,
    TranslateOutputTruncated,
    TranslateUnitRejected,
)


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch):
    monkeypatch.setattr(client_mod.OpenAICompatClient, "_backoff", lambda self, headers, attempt: 0.0)


@pytest.fixture
def server():
    """요청 본문을 받는 answer(payload) -> (본문, finish_reason)으로 답하는 chat 서버."""
    state = {"answer": lambda payload: ("번역", "stop"), "hits": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_POST(self):  # noqa: N802
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                state["hits"] += 1
                text, reason = state["answer"](payload)
            if payload.get("stream"):
                events = [
                    {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]},
                ]
                raw = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
                raw, kind = raw + b"data: [DONE]\n\n", "text/event-stream"
            else:
                raw = json.dumps({"choices": [
                    {"index": 0, "message": {"content": text}, "finish_reason": reason},
                ]}).encode()
                kind = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    state["url"] = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    try:
        yield state
    finally:
        httpd.shutdown()
        httpd.server_close()


def _cfg(server, **kw) -> TranslateConfig:
    return TranslateConfig(**{**dict(
        base_url=server["url"], api_key="", model="m", api_mode="chat", context=False,
    ), **kw})


@pytest.mark.parametrize("stream", ["on", "off"])
@pytest.mark.parametrize("reason", [
    None, "stop", "STOP", "eos", "eos_token", "end_turn", "stop_sequence", "complete", "completed",
])
def test_정상_종료의_여러_표기를_받아들인다(server, stream, reason):
    server["answer"] = lambda payload: ("완성된 번역", reason)
    client = OpenAICompatClient(_cfg(server, stream=stream))
    assert client.complete("s", "u", max_tokens=10) == "완성된 번역"
    assert server["hits"] == 1


@pytest.mark.parametrize("stream", ["on", "off"])
@pytest.mark.parametrize("reason", ["length", "LENGTH", "max_tokens", "MAX_TOKENS", "max_output_tokens"])
def test_길이_상한의_여러_표기를_잘림으로_다룬다(server, stream, reason):
    budgets = []

    def answer(payload):
        budgets.append(payload["max_tokens"])
        return "앞부분", reason

    server["answer"] = answer
    client = OpenAICompatClient(_cfg(server, stream=stream))
    with pytest.raises(TranslateOutputTruncated):
        client.complete("s", "u", max_tokens=10)
    assert budgets == [10, 20]


@pytest.mark.parametrize("stream", ["on", "off"])
@pytest.mark.parametrize("reason", ["weird", "abort", "tool_calls", 7])
def test_모르는_종료_사유는_유닛만_거부하고_받은_값을_알린다(server, stream, reason):
    server["answer"] = lambda payload: ("끝났는지 알 수 없는 번역", reason)
    client = OpenAICompatClient(_cfg(server, stream=stream))
    with pytest.raises(TranslateUnitRejected, match=str(reason)) as exc:
        client.complete("s", "u", max_tokens=10)
    assert "알 수 없는 번역" not in str(exc.value)
    assert server["hits"] == 1


@pytest.mark.parametrize("stream", ["on", "off"])
def test_대문자_콘텐츠_필터도_정책_거부다(server, stream):
    server["answer"] = lambda payload: ("일부", "CONTENT_FILTER")
    with pytest.raises(TranslateContentRejected):
        OpenAICompatClient(_cfg(server, stream=stream)).complete("s", "u", max_tokens=10)


@pytest.mark.parametrize("stream", ["on", "off"])
@pytest.mark.parametrize("reason", ["error", "ERROR"])
def test_오류로_끝난_생성은_스트리밍_여부와_무관하게_재시도한다(server, stream, reason):
    server["answer"] = lambda payload: ("부분", reason) if server["hits"] < 3 else ("완성", "stop")
    client = OpenAICompatClient(_cfg(server, stream=stream))
    assert client.complete("s", "u", max_tokens=10) == "완성"
    assert server["hits"] == 3


def test_계속_오류로_끝나면_재시도_횟수를_다_쓰고_실패한다(server):
    server["answer"] = lambda payload: ("부분", "error")
    client = OpenAICompatClient(_cfg(server, stream="off", max_retries=1))
    with pytest.raises(TranslateAPIError, match="finish_reason=error") as exc:
        client.complete("s", "u", max_tokens=10)
    assert not isinstance(exc.value, TranslateUnitRejected) and server["hits"] == 2


def test_오류_객체가_붙은_비스트리밍_종료는_그_코드로_분류한다():
    client = OpenAICompatClient(TranslateConfig(
        base_url="https://provider.example/v1", api_key="", model="m", api_mode="chat"))
    client._post = lambda path, payload: (200, {"choices": [{
        "message": {"content": ""}, "finish_reason": "error",
        "error": {"code": 400, "message": "context length exceeded"},
    }]}, {})
    with pytest.raises(TranslateUnitRejected, match="context length"):
        client.complete("s", "u", max_tokens=10)


@pytest.mark.parametrize("body", [
    {"status": "queued", "output_text": "부분"},
    {"output": [{"type": "message", "status": "in_progress",
                 "content": [{"type": "output_text", "text": "부분"}]}]},
])
def test_responses의_모르는_상태도_유닛만_거부한다(body):
    client = OpenAICompatClient(TranslateConfig(
        base_url="https://provider.example/v1", api_key="", model="m", api_mode="responses"))
    client._post = lambda path, payload: (200, body, {})
    with pytest.raises(TranslateUnitRejected, match="queued|in_progress"):
        client.complete("s", "u", max_tokens=10)


def test_responses의_failed는_재시도한다():
    replies = iter([
        (200, {"status": "failed", "error": {"code": "server_error", "message": "x"}}, {}),
        (200, {"status": "completed", "output_text": "완성"}, {}),
    ])
    client = OpenAICompatClient(TranslateConfig(
        base_url="https://provider.example/v1", api_key="", model="m", api_mode="responses"))
    client._post = lambda path, payload: next(replies)
    assert client.complete("s", "u", max_tokens=10) == "완성"


def test_한_문단의_이상한_종료가_긴_번역을_끝내지_않는다(tmp_path, server):
    md = "\n\n".join(
        f"Paragraph {i} explains the training procedure of the model in detail." for i in range(30)
    )
    (tmp_path / "result.md").write_text(md, encoding="utf-8")

    def answer(payload):
        numbers = re.findall(r"Paragraph (\d+) explains", payload["messages"][-1]["content"])
        if not numbers:
            return "[]", "stop"
        reason = "abort" if numbers[-1] == "20" else "eos"
        return f"문단 {numbers[-1]}은 모델의 학습 절차를 자세히 설명합니다.", reason

    server["answer"] = answer
    cfg = _cfg(server, concurrency=1)
    result = run_translation(tmp_path, "ko", cfg, client=OpenAICompatClient(cfg))
    assert result.status == "done"
    assert result.translated == 29 and len(result.kept_original) == 1
