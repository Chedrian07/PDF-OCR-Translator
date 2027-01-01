"""다른 사이트가 브라우저를 시켜 보낸 상태 변경 요청(CSRF)의 거절 계약.

단순 요청(multipart 업로드, text/plain 번역 시작)은 CORS 사전 확인 없이 나가고 Host는 이 앱의
주소라 ALLOWED_HOSTS도 통과한다. 브라우저가 붙이는 Sec-Fetch-Site·Origin만이 출처를 알려 준다.
"""

import asyncio
import dataclasses
import http.client
import json
import socket
import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient

from conftest import wait_done

EVIL = "https://evil.example"


def _pdf(data: bytes) -> dict:
    return {"files": {"file": ("a.pdf", data, "application/pdf")}}


def _client(settings, **overrides) -> TestClient:
    from app.main import create_app

    return TestClient(create_app(dataclasses.replace(
        settings, **{"allowed_hosts": ["*"], **overrides},
    )))


def test_page_on_another_site_cannot_change_anything(client, sample_pdf):
    """두 출처를 연 브라우저 — evil.example의 페이지와 이 앱의 페이지가 같은 요청을 보낸다."""
    own = {"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"}
    evil = {"Origin": EVIL, "Sec-Fetch-Site": "cross-site"}
    jid = client.post("/api/jobs", headers=own, **_pdf(sample_pdf)).json()["job_id"]
    wait_done(client, jid)

    text = {"Content-Type": "text/plain"}
    attempts = [
        ("POST", "/api/jobs", _pdf(sample_pdf)),
        ("POST", f"/api/jobs/{jid}/translate", {"content": b'{"lang":"ko"}', "headers": text}),
        ("POST", f"/api/jobs/{jid}/cancel", {}),
        ("POST", f"/api/jobs/{jid}/render-preview", {"content": b"# x", "headers": text}),
        ("DELETE", f"/api/jobs/{jid}", {}),
    ]
    for method, path, request in attempts:
        headers = {**request.pop("headers", {}), **evil}
        response = client.request(method, path, headers=headers, **request)
        assert response.status_code == 403, (method, path, response.text)
        assert "다른 사이트" in response.json()["detail"]
    assert [job["job_id"] for job in client.get("/api/jobs").json()["jobs"]] == [jid]

    preview = client.post(
        f"/api/jobs/{jid}/render-preview", content="# 제목".encode(), headers={**text, **own},
    )
    assert preview.status_code == 200 and "<h1>제목</h1>" in preview.text
    # 읽기와 이벤트 스트림은 판정 대상이 아니다
    assert client.get("/api/jobs", headers=evil).status_code == 200
    assert "event: done" in client.get(f"/api/jobs/{jid}/events", headers=evil).text
    assert client.delete(f"/api/jobs/{jid}", headers=own).status_code == 204


def test_cross_site_upload_is_refused_before_the_body_is_read(settings, sample_pdf, monkeypatch):
    import starlette.formparsers as formparsers

    def _no_spool(*args, **kwargs):
        raise AssertionError("거절할 업로드를 디스크에 받았다")

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", _no_spool)
    with _client(settings) as client:
        response = client.post("/api/jobs", headers={"Origin": EVIL}, **_pdf(sample_pdf))
        assert response.status_code == 403
        assert {p.name for p in settings.jobs_dir.iterdir()} == {".owner.lock", ".library", ".library-initialized"}


@pytest.fixture
def refusing_port(settings):
    """실제 uvicorn 소켓 — 다 읽지 않은 본문을 두고 닫는 연결의 리셋은 서버에서만 드러난다."""
    with _client(settings) as client:
        running = uvicorn.Server(uvicorn.Config(
            client.app, host="127.0.0.1", port=0, lifespan="off", log_config=None,
        ))
        thread = threading.Thread(target=running.run, daemon=True)
        thread.start()
        while not running.started:
            assert thread.is_alive()
            time.sleep(0.01)
        try:
            yield running.servers[0].sockets[0].getsockname()[1]
        finally:
            running.should_exit = running.force_exit = True
            thread.join(30)


def _evil_upload(port: int, declared: int, sent: int) -> tuple[socket.socket, http.client.HTTPResponse]:
    """본문을 다 보낸 뒤에야 응답을 읽는 클라이언트(스트리밍 리버스 프록시)."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=30)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 64 * 1024)
    sock.sendall(
        f"POST /api/jobs HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: {EVIL}\r\n"
        f"Content-Type: application/pdf\r\nContent-Length: {declared}\r\n\r\n".encode()
    )
    sock.sendall(b"x" * sent)
    response = http.client.HTTPResponse(sock)
    response.begin()
    return sock, response


def test_refusal_reaches_a_client_that_sends_the_whole_upload_first(refusing_port):
    """본문을 남기고 연결을 닫으면 보내던 쪽은 리셋을 받아 403과 안내 문구를 잃었다."""
    size = 24 * 1024 * 1024
    sock, response = _evil_upload(refusing_port, size, size)
    with sock:
        assert response.status == 403
        assert "TRUSTED_ORIGINS" in json.loads(response.read())["detail"]
        assert sock.recv(1) == b""


def test_refused_client_that_stops_sending_is_disconnected(refusing_port, monkeypatch):
    monkeypatch.setattr("app.cross_site._DRAIN_MAX_SECONDS", 0.3)
    sock, response = _evil_upload(refusing_port, 1_000_000, 10)
    with sock:
        assert response.status == 403
        assert "다른 사이트" in json.loads(response.read())["detail"]
        assert sock.recv(1) == b""


def _refuse(receive) -> list[dict]:
    from app.cross_site import CrossSiteRequestMiddleware

    async def _app(scope, receive, send):
        raise AssertionError("거절할 요청이 앱에 닿았다")

    sent: list[dict] = []

    async def _send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/api/jobs",
             "headers": [(b"sec-fetch-site", b"cross-site")]}
    asyncio.run(asyncio.wait_for(CrossSiteRequestMiddleware(_app)(scope, receive, _send), 20))
    return sent


@pytest.mark.parametrize("chunk", [b"x" * 1000, b""], ids=["끝없는 본문", "빈 조각"])
def test_discarding_a_refused_body_is_bounded(monkeypatch, chunk):
    """거절한 연결을 본문으로 붙들 수 없다 — 양과 전체 시간에 모두 상한이 있다."""
    monkeypatch.setattr("app.cross_site._DRAIN_MAX_BYTES", 10_000)
    monkeypatch.setattr("app.cross_site._DRAIN_MAX_SECONDS", 0.3 if not chunk else 15)
    taken = 0

    async def _endless():
        nonlocal taken
        taken += len(chunk)
        await asyncio.sleep(0.01 if not chunk else 0)
        return {"type": "http.request", "body": chunk, "more_body": True}

    sent = _refuse(_endless)
    assert taken == (10_000 if chunk else 0)
    assert sent[0]["status"] == 403 and sent[-1].get("more_body", False) is False
    assert "다른 사이트" in json.loads(b"".join(m.get("body", b"") for m in sent[1:]))["detail"]


def test_refusal_ends_when_the_client_is_gone():
    calls = 0

    async def _gone():
        nonlocal calls
        calls += 1
        assert calls == 1, "끊긴 연결에서 본문을 계속 읽는다"
        return {"type": "http.disconnect"}

    assert _refuse(_gone)[0]["status"] == 403


# (Host, 요청 헤더, 통과하는가) — /cancel은 통과하면 없는 잡이라 404다.
_CASES = {
    "curl·스크립트": ("localhost:8000", {}, True),
    "주소창·북마크": ("localhost:8000", {"Sec-Fetch-Site": "none"}, True),
    "같은 출처(Host를 바꾸는 HTTPS 프록시)": (
        "backend:8000", {"Sec-Fetch-Site": "same-origin", "Origin": "https://ocr.example"}, True),
    # 평문 HTTP의 LAN 주소에는 브라우저가 Sec-Fetch-Site를 붙이지 않는다
    "make dev": ("127.0.0.1:8000", {"Origin": "http://127.0.0.1:8000"}, True),
    "Docker 포트 매핑": ("192.168.0.9:9000", {"Origin": "http://192.168.0.9:9000"}, True),
    "IPv6": ("[fd00::9]:8000", {"Origin": "http://[fd00::9]:8000"}, True),
    "IPv6 기본 포트": ("[fd00::9]", {"Origin": "http://[fd00::9]"}, True),
    "기본 포트 생략": ("ocr.lan:80", {"Origin": "http://ocr.lan"}, True),
    "TLS를 끝내는 프록시": ("ocr.lan", {"Origin": "https://ocr.lan"}, True),
    "TLS 프록시의 다른 포트": ("ocr.lan:8443", {"Origin": "https://ocr.lan:8443"}, True),
    "대소문자": ("OCR.lan:8000", {"Origin": "http://ocr.lan:8000"}, True),
    "같은 사이트의 같은 호스트": (
        "ocr.lan", {"Sec-Fetch-Site": "same-site", "Origin": "https://ocr.lan"}, True),
    "Origin만 온 다른 사이트": ("192.168.0.9:8000", {"Origin": EVIL}, False),
    "Origin 없는 다른 사이트": ("localhost:8000", {"Sec-Fetch-Site": "cross-site"}, False),
    "같은 사이트의 다른 호스트": (
        "ocr.example.com", {"Sec-Fetch-Site": "same-site", "Origin": "https://www.example.com"}, False),
    "같은 사이트인데 Origin 없음": ("ocr.example.com", {"Sec-Fetch-Site": "same-site"}, False),
    "같은 호스트의 다른 포트": ("localhost:8000", {"Origin": "http://localhost:3000"}, False),
    "샌드박스 iframe": ("localhost:8000", {"Origin": "null"}, False),
    "호스트 접두사 위장": ("ocr.lan", {"Origin": "http://ocr.lan.evil.example"}, False),
    "사용자 정보 위장": ("ocr.lan", {"Origin": "http://evil.example@ocr.lan"}, False),
    "깨진 Origin": ("ocr.lan", {"Origin": "http://[::1"}, False),
    "깨진 포트": ("ocr.lan", {"Origin": "http://ocr.lan:99999"}, False),
}


@pytest.mark.parametrize(("host", "headers", "allowed"), list(_CASES.values()), ids=list(_CASES))
def test_origin_is_compared_with_the_address_the_browser_used(settings, host, headers, allowed):
    with _client(settings) as client:
        response = client.post("/api/jobs/j_none/cancel", headers={"Host": host, **headers})
    assert response.status_code == (404 if allowed else 403), response.text


def test_foreign_host_is_still_refused_first(settings):
    with _client(settings, allowed_hosts=["localhost"]) as client:
        response = client.post(
            "/api/jobs/j_none/cancel", headers={"Host": "evil.example", "Origin": EVIL},
        )
    assert response.status_code == 400


def test_trusted_origins_cover_a_proxy_that_rewrites_host(settings, monkeypatch):
    from app.config import Settings

    monkeypatch.setenv("TRUSTED_ORIGINS", "http://OCR.lan:8080/, https://ocr.example.com")
    trusted = Settings.from_env().trusted_origins
    with _client(settings, trusted_origins=trusted) as client:
        def cancel(**headers) -> int:
            sent = {name.replace("_", "-"): value for name, value in headers.items()}
            return client.post(
                "/api/jobs/j_none/cancel", headers={"Host": "backend:8000", **sent},
            ).status_code

        assert cancel(Origin="http://ocr.lan:8080") == 404
        assert cancel(Origin="https://ocr.example.com", Sec_Fetch_Site="same-site") == 404
        assert cancel(Origin="https://ocr.lan:8080") == 403      # 스킴까지 같아야 한다
        assert cancel(Origin="http://ocr.lan") == 403
        assert cancel(Origin="null") == 403
        assert cancel(Origin="https://ocr.example.com", Sec_Fetch_Site="cross-site") == 403


@pytest.mark.parametrize("value", ["*", "ocr.example.com", "https://ocr.example.com/app", "null"])
def test_unusable_trusted_origin_stops_the_start(monkeypatch, value):
    from app.config import Settings

    monkeypatch.setenv("TRUSTED_ORIGINS", f"http://ok.lan,{value}")
    with pytest.raises(ValueError, match="TRUSTED_ORIGINS"):
        Settings.from_env()
    monkeypatch.setenv("TRUSTED_ORIGINS", "")       # compose는 미설정 키를 빈 문자열로 넘긴다
    assert Settings.from_env().trusted_origins == ()


@pytest.mark.parametrize("value", ["https://*.example.com", "http://*", "https://*:8443"])
def test_wildcard_trusted_origin_stops_the_start_and_says_why(monkeypatch, value):
    """ALLOWED_HOSTS의 `*.example.com` 표기를 옮겨 적으면 기동은 되고 모든 업로드가 403이었다."""
    from app.config import Settings

    monkeypatch.setenv("TRUSTED_ORIGINS", f"http://ok.lan,{value}")
    with pytest.raises(ValueError, match="TRUSTED_ORIGINS.*와일드카드"):
        Settings.from_env()
