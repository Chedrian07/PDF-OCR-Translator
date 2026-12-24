"""다른 사이트가 브라우저를 시켜 보낸 상태 변경 요청(CSRF)의 거절 계약.

단순 요청(multipart 업로드, text/plain 번역 시작)은 CORS 사전 확인 없이 나가고 Host는 이 앱의
주소라 ALLOWED_HOSTS도 통과한다. 브라우저가 붙이는 Sec-Fetch-Site·Origin만이 출처를 알려 준다.
"""

import dataclasses

import pytest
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
        assert [p.name for p in settings.jobs_dir.iterdir()] == [".owner.lock"]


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
