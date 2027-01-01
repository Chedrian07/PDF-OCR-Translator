"""번역 클라이언트의 전송 계층 — 로컬 서버의 프록시 우회, 헤더 대기 중 취소, 서버 종료."""

import contextlib
import json
import os
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from app import storage
from app.storage import BackgroundWriters
from app.translate.client import OpenAICompatClient
from app.translate.types import TranslateAPIError, TranslateCancelled, TranslateConfig

_ANSWER = {"choices": [{"message": {"content": "번역"}, "finish_reason": "stop"}]}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def _payload(self) -> dict:
        return json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")

    def _reply(self, status: int = 200, body=_ANSWER, headers=()) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        for name, value in (("Content-Type", "application/json"), *headers):
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):  # noqa: N802
        self._payload()
        self.server.seen.append((self.path, dict(self.headers)))
        self._reply()


@contextlib.contextmanager
def _serve(handler, tls: ssl.SSLContext | None = None):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    server.seen = []
    if tls is not None:
        server.socket = tls.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield server, server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def _cfg(base_url: str, **kw) -> TranslateConfig:
    return TranslateConfig(**{**dict(
        base_url=base_url, api_key="sk-secret-key", model="m", api_mode="chat",
        stream="off", max_retries=0, timeout_s=60.0,
    ), **kw})


# ── 프록시 ────────────────────────────────────────────────────────────────────

_PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


def _set_proxy(monkeypatch, url: str) -> None:
    for key in _PROXY_KEYS:
        monkeypatch.setenv(key, url)
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def proxy(monkeypatch):
    """받은 요청을 기록하는 프록시 — 환경 변수의 프록시로 설정한다."""
    with _serve(_Handler) as (server, port):
        _set_proxy(monkeypatch, f"http://user:proxy-pass@127.0.0.1:{port}")
        yield server


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_로컬_번역_서버에는_프록시를_거치지_않고_직접_보낸다(proxy, host):
    with _serve(_Handler) as (server, port):
        client = OpenAICompatClient(_cfg(f"http://{host}:{port}/v1"))
        assert client.complete("s", "원문", max_tokens=10) == "번역"
    assert proxy.seen == []
    assert [path for path, _ in server.seen] == ["/v1/chat/completions"]
    assert server.seen[0][1]["Authorization"] == "Bearer sk-secret-key"


def test_닫힌_프록시가_설정돼_있어도_로컬_번역은_동작한다(monkeypatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead = probe.getsockname()[1]
    _set_proxy(monkeypatch, f"http://127.0.0.1:{dead}")
    with _serve(_Handler) as (_server, port):
        client = OpenAICompatClient(_cfg(f"http://127.0.0.1:{port}/v1"))
        assert client.complete("s", "u", max_tokens=10) == "번역"


def test_로컬_서버의_리디렉션도_프록시로_새지_않는다(proxy):
    class Moved(_Handler):
        def do_POST(self):  # noqa: N802
            if self.path.startswith("/old"):
                self._payload()
                self.server.seen.append((self.path, dict(self.headers)))
                self._reply(307, {}, [("Location", "/v1/chat/completions")])
            else:
                super().do_POST()

    with _serve(Moved) as (server, port):
        client = OpenAICompatClient(_cfg(f"http://127.0.0.1:{port}/old"))
        with pytest.raises(TranslateAPIError, match="307"):
            client.complete("s", "u", max_tokens=10)
    assert proxy.seen == []
    assert [path for path, _ in server.seen] == ["/old/chat/completions"]
    assert "Proxy-Authorization" not in server.seen[0][1]


def test_원격_번역_서버는_환경의_프록시를_계속_쓴다(proxy):
    client = OpenAICompatClient(_cfg("http://provider.example/v1"))
    assert client.complete("s", "u", max_tokens=10) == "번역"
    assert [path for path, _ in proxy.seen] == ["http://provider.example/v1/chat/completions"]


@pytest.fixture(scope="module")
def local_ca(tmp_path_factory):
    """127.0.0.1용 자체 서명 인증서 — 사설 CA를 쓰는 로컬 HTTPS 서버의 대역."""
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("openssl이 없어 시험용 인증서를 만들 수 없다")
    root = tmp_path_factory.mktemp("ca")
    cert, key = root / "cert.pem", root / "key.pem"
    subprocess.run(
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "3650",
         "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1",
         "-keyout", str(key), "-out", str(cert)],
        check=True, capture_output=True,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context, str(cert)


def test_로컬_HTTPS_서버에는_REQUESTS_CA_BUNDLE을_계속_쓴다(proxy, monkeypatch, local_ca):
    context, bundle = local_ca
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", bundle)
    with _serve(_Handler, context) as (_server, port):
        client = OpenAICompatClient(_cfg(f"https://127.0.0.1:{port}/v1"))
        assert client.complete("s", "u", max_tokens=10) == "번역"
    assert proxy.seen == []


# ── 헤더 대기 중 취소 ─────────────────────────────────────────────────────────


class _StallHeaders(_Handler):
    """'stall' 요청에는 헤더를 보내지 않고 상대가 끊기를 기다린다."""

    entered: threading.Event
    hung_up: threading.Event

    def do_POST(self):  # noqa: N802
        if self._payload()["messages"][-1]["content"] != "stall":
            self._reply()
            return
        self.entered.set()
        with contextlib.suppress(OSError):
            self.connection.settimeout(300)
            if self.connection.recv(1) == b"":
                self.hung_up.set()
        self.close_connection = True


@pytest.fixture
def stall():
    class Handler(_StallHeaders):
        entered = threading.Event()
        hung_up = threading.Event()

    return Handler


def _transfers() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "translate-http"]


def _cancel_while_waiting(client: OpenAICompatClient, handler, canceled: threading.Event) -> None:
    errors: list[BaseException] = []

    def run():
        try:
            client.complete("s", "stall", max_tokens=10)
        except BaseException as exc:
            errors.append(exc)

    caller = threading.Thread(target=run, daemon=True)
    caller.start()
    assert handler.entered.wait(10)
    before = set(_transfers())
    canceled.set()
    # 읽기 제한(60초)이 아니라 취소가 전송을 끝낸다
    caller.join(5)
    assert not caller.is_alive() and isinstance(errors[0], TranslateCancelled)
    for thread in before:
        thread.join(5)
    assert not any(thread.is_alive() for thread in before)
    assert handler.hung_up.wait(5)


@pytest.mark.parametrize("reused", [False, True], ids=["new-connection", "pooled-connection"])
def test_헤더를_기다리는_요청도_취소하면_연결을_끊고_슬롯을_돌려준다(stall, reused):
    canceled = threading.Event()
    slots = threading.BoundedSemaphore(1)
    with _serve(stall) as (_server, port):
        client = OpenAICompatClient(
            _cfg(f"http://127.0.0.1:{port}/v1"), request_semaphore=slots, cancel_check=canceled.is_set,
        )
        if reused:
            assert client.complete("s", "첫 요청", max_tokens=10) == "번역"
        _cancel_while_waiting(client, stall, canceled)
        assert slots.acquire(timeout=5)


def test_TLS_연결의_헤더_대기도_취소된다(stall, local_ca, monkeypatch):
    context, bundle = local_ca
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", bundle)
    canceled = threading.Event()
    with _serve(stall, context) as (_server, port):
        client = OpenAICompatClient(
            _cfg(f"https://127.0.0.1:{port}/v1"), cancel_check=canceled.is_set)
        _cancel_while_waiting(client, stall, canceled)


def test_프록시를_거친_요청의_헤더_대기도_취소된다(stall, monkeypatch):
    canceled = threading.Event()
    with _serve(stall) as (_server, port):
        _set_proxy(monkeypatch, f"http://127.0.0.1:{port}")
        client = OpenAICompatClient(
            _cfg("http://provider.example/v1"), cancel_check=canceled.is_set)
        _cancel_while_waiting(client, stall, canceled)


def test_한_요청을_끊어도_같은_세션의_다른_요청은_끝까지_간다():
    """한 요청의 헤더 제한 시간이 지나 끊을 때, 나란히 흐르는 스트림의 연결은 그대로여야 한다."""
    streaming = threading.Event()
    finish = threading.Event()

    class Mixed(_Handler):
        def do_POST(self):  # noqa: N802
            if self._payload()["messages"][-1]["content"] == "stall":
                with contextlib.suppress(OSError):
                    self.connection.settimeout(300)
                    self.connection.recv(1)
                finish.set()  # 상대가 끊었다 — 이제 다른 스트림을 마저 보낸다
                self.close_connection = True
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            streaming.set()
            while not finish.wait(0.05):
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
            event = {"choices": [{"index": 0, "delta": {"content": "끝"}, "finish_reason": "stop"}]}
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\ndata: [DONE]\n\n")

    with _serve(Mixed) as (_server, port):
        client = OpenAICompatClient(
            _cfg(f"http://127.0.0.1:{port}/v1", stream="on", timeout_s=1.0),
            cancel_check=lambda: False,
        )
        got: list[str] = []
        other = threading.Thread(target=lambda: got.append(client.complete("s", "u", max_tokens=10)))
        other.start()
        assert streaming.wait(10)
        with pytest.raises(Exception, match="시간 초과"):
            client.complete("s", "stall", max_tokens=10)
        other.join(10)
    assert got == ["끝"]


# ── 종료 ──────────────────────────────────────────────────────────────────────


def test_종료는_파일을_쓰는_스레드만_끝까지_기다린다(monkeypatch):
    monkeypatch.setattr(storage, "_TRANSFER_JOIN_S", 0.1)
    writers = BackgroundWriters()
    stuck, written = threading.Event(), threading.Event()
    transfer = threading.Thread(target=stuck.wait, daemon=True)

    def write():
        time.sleep(0.5)  # 전송 스레드의 대기 상한보다 길다
        written.set()

    writers.start_transfer(transfer)
    writers.start(threading.Thread(target=write))
    closer = threading.Thread(target=writers.close, daemon=True)
    closer.start()
    closer.join(10)
    try:
        assert not closer.is_alive() and written.is_set() and transfer.is_alive()
        with pytest.raises(RuntimeError, match="종료 중"):
            writers.start_transfer(threading.Thread())
    finally:
        stuck.set()
        transfer.join(5)


_SERVER = r'''
import sys
from pathlib import Path

import uvicorn

from app.config import Settings
from app.main import create_app

data_dir, port = Path(sys.argv[1]), int(sys.argv[2])
app = create_app(Settings(
    engine="fake", device="cpu", data_dir=data_dir, preload_model=False, fake_delay=0.0,
    frontend_dir=data_dir / "no-frontend",
))
uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=5)
'''


def test_헤더를_보내지_않는_번역_서버가_있어도_SIGTERM에_바로_종료한다(tmp_path, stall):
    import httpx
    import pymupdf

    class AlwaysStall(stall):
        def _payload(self):
            super()._payload()
            return {"messages": [{"content": "stall"}]}

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 80), "The model explains the training procedure.", fontsize=14)
    pdf = doc.tobytes()
    doc.close()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    data_dir = tmp_path / "data"
    with _serve(AlwaysStall) as (_server, llm_port):
        env = {
            **{k: v for k, v in os.environ.items() if k not in _PROXY_KEYS},
            "DISABLE_DOTENV": "1", "PDF_WORKER_MODE": "inline",
            "OPENAI_BASE_URL": f"http://127.0.0.1:{llm_port}/v1", "OPENAI_MODEL": "m",
            "TRANSLATE_API_MODE": "chat", "TRANSLATE_TIMEOUT_S": "170",
        }
        proc = subprocess.Popen(
            [sys.executable, "-c", _SERVER, str(data_dir), str(port)],
            cwd=Path(__file__).resolve().parents[1], env=env,
        )
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as api:
                _until(lambda: api.get("/api/health").status_code == 200, proc)
                job = api.post(
                    "/api/jobs", files={"file": ("x.pdf", pdf, "application/pdf")}).json()["job_id"]
                _until(lambda: api.get(f"/api/jobs/{job}").json()["status"] == "done", proc)
                (data_dir / "jobs" / job / "result.md").write_text(
                    "The model explains the training procedure in detail.", encoding="utf-8")
                assert api.post(
                    f"/api/jobs/{job}/translate", json={"lang": "ko"}).status_code == 202
            assert stall.entered.wait(60)
            proc.send_signal(signal.SIGTERM)
            proc.wait(60)  # 종전에는 TRANSLATE_TIMEOUT_S(170초)를 다 채웠다
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(30)
    state = json.loads((data_dir / "jobs" / job / "translations/ko/state.json").read_text("utf-8"))
    # 사용자의 취소가 아니라 서버 종료로 끊긴 번역이다
    assert (state["status"], state["error"]) == (
        "error", "서버가 재시작되어 번역이 중단되었습니다 — 다시 실행하세요")


def _until(ready, proc, timeout: float = 90.0) -> None:
    import httpx

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert proc.poll() is None, "서버가 먼저 끝났다"
        with contextlib.suppress(httpx.TransportError):
            if ready():
                return
        time.sleep(0.1)
    raise AssertionError("서버 상태가 바뀌지 않았다")
