"""auto 모드의 협상 순서 — 로컬 서버는 스트리밍되는 chat을, 원격은 responses를 먼저 쓴다."""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.translate.client import OpenAICompatClient
from app.translate.engine import run_translation
from app.translate.types import TranslateAPIError, TranslateConfig


def _translate(payload: dict) -> str:
    user = payload.get("input") or payload["messages"][-1]["content"]
    numbers = re.findall(r"Paragraph (\d+) explains", user)
    return f"문단 {numbers[-1]}은 모델의 학습 절차를 자세히 설명합니다." if numbers else "[]"


@pytest.fixture
def server():
    """두 API를 모두 지원하는 로컬 서버. replies[path]로 한쪽의 응답을 바꾼다."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_POST(self):  # noqa: N802
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            path = self.path.removeprefix("/v1/")
            self.server.seen.append((path, bool(payload.get("stream"))))
            status, body = self.server.replies.get(path, (200, None))
            text, kind = _translate(payload), "application/json"
            if body is None and payload.get("stream"):
                event = {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]}
                raw = b"data: " + json.dumps(event).encode() + b"\n\ndata: [DONE]\n\n"
                kind = "text/event-stream"
            elif body is None and path == "responses":
                raw = json.dumps({"status": "completed", "output_text": text}).encode()
            else:
                raw = json.dumps(body or {"choices": [
                    {"message": {"content": text}, "finish_reason": "stop"}]}).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    httpd.seen, httpd.replies = [], {}
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    httpd.url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()


def _cfg(base_url: str, **kw) -> TranslateConfig:
    return TranslateConfig(**{**dict(
        base_url=base_url, api_key="", model="local-model", context=False, max_retries=0,
    ), **kw})


_USER = "Paragraph 1 explains"


def test_두_API를_지원하는_로컬_서버는_스트리밍되는_chat으로_쓴다(server):
    client = OpenAICompatClient(_cfg(server.url))
    for _ in range(2):
        assert client.complete("s", _USER, max_tokens=10).startswith("문단 1은")
    assert server.seen == [("chat/completions", True)] * 2
    assert client.api_mode_used == "chat"


@pytest.mark.parametrize("status", [404, 405, 501])
def test_chat이_없는_로컬_서버는_responses로_래치한다(server, status):
    server.replies["chat/completions"] = (status, {"detail": "Not Found"})
    client = OpenAICompatClient(_cfg(server.url))
    for _ in range(2):
        assert client.complete("s", _USER, max_tokens=10).startswith("문단 1은")
    assert [path for path, _ in server.seen] == ["chat/completions", "responses", "responses"]
    assert client.api_mode_used == "responses"


def test_로컬_서버의_모델_ID_오류는_responses가_없어도_그대로_안내한다(server):
    server.replies["chat/completions"] = (404, {"error": "model 'local-model' not found"})
    server.replies["responses"] = (404, {"detail": "Not Found"})
    client = OpenAICompatClient(_cfg(server.url))
    with pytest.raises(TranslateAPIError, match="모델 ID.*local-model") as exc:
        client.complete("s", _USER, max_tokens=10)
    assert "not found" in str(exc.value)
    assert client.api_mode_used == ""


@pytest.mark.parametrize("base_url", [
    "https://api.openai.com/v1", "https://openrouter.ai/api/v1", "https://provider.example/v1",
])
def test_원격_서버는_responses를_먼저_시도한다(base_url):
    paths = []

    def post(path, payload):
        paths.append(path)
        return 200, {"status": "completed", "output_text": "번역"}, {}

    client = OpenAICompatClient(_cfg(base_url))
    client._post = post
    assert client.complete("s", "u", max_tokens=10) == "번역"
    assert paths == ["responses"]


def test_명시한_responses_모드는_로컬에서도_바꾸지_않는다(server):
    client = OpenAICompatClient(_cfg(server.url, api_mode="responses"))
    assert client.complete("s", _USER, max_tokens=10).startswith("문단 1은")
    assert server.seen == [("responses", False)]


def test_responses로_만든_번역_캐시를_chat으로_바뀐_뒤에도_쓴다(tmp_path, server):
    md = "\n\n".join(
        f"Paragraph {i} explains the training procedure of the model in detail." for i in range(5)
    )
    (tmp_path / "result.md").write_text(md, encoding="utf-8")
    first = run_translation(tmp_path, "ko", _cfg(server.url, api_mode="responses"))
    assert first.status == "done" and first.translated == 5
    server.seen.clear()
    again = run_translation(tmp_path, "ko", _cfg(server.url))
    assert again.status == "done" and again.cached == 5
    assert server.seen == []
