"""배포가 실제로 쓰는 서버 명령(Dockerfile·make dev)이 프록시 헤더를 누가 읽는지 정한다.

uvicorn은 기본으로 루프백 피어의 X-Forwarded-For를 client로 바꿔 앱에 넘긴다. 그러면
TRUSTED_PROXY_HOPS=0이어도 헤더를 그대로 넘기는 같은 호스트 프록시 뒤에서 요청마다 헤더만 바꿔
IP 레이트리밋을 피할 수 있었다. 헤더는 앱의 TRUSTED_PROXY_* 판정만 읽어야 한다.
"""

import dataclasses
import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient
from uvicorn.main import main as uvicorn_cli

REPO = Path(__file__).resolve().parents[2]


def _launch_arguments(source: str) -> list[str]:
    if source == "Dockerfile":
        text = (REPO / "backend/Dockerfile").read_text(encoding="utf-8")
        command = json.loads(re.findall(r"^CMD (\[.*\])$", text, re.MULTILINE)[-1])
    else:
        if shutil.which("make") is None:
            pytest.skip("make 없음")
        recipe = subprocess.run(
            ["make", "-s", "-n", "-C", str(REPO), source],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        command = shlex.split(recipe.replace("\\\n", " "))
    return command[command.index("uvicorn") + 1:]


@pytest.fixture(params=["Dockerfile", "dev", "dev-metal"])
def behind_local_proxy(request, settings, monkeypatch):
    """그 명령의 옵션으로 감싼 앱에 루프백 피어(같은 호스트의 리버스 프록시)로 붙는다."""
    from app.main import create_app

    monkeypatch.delenv("TRUSTED_PROXY_IPS", raising=False)
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")      # 환경 변수로도 다시 켜지지 않는다
    options = uvicorn_cli.make_context("uvicorn", _launch_arguments(request.param)).params
    app = create_app(dataclasses.replace(
        settings, allowed_hosts=["*"], upload_rate_limit_per_min=2,
    ))
    config = uvicorn.Config(
        app, log_config=None, proxy_headers=options["proxy_headers"],
        forwarded_allow_ips=options["forwarded_allow_ips"],
    )
    config.load()
    with TestClient(config.loaded_app, client=("127.0.0.1", 50000)) as client:
        yield client


def _upload(client, pdf: bytes, **headers: str) -> int:
    return client.post(
        "/api/jobs", files={"file": ("a.pdf", pdf, "application/pdf")},
        headers={name.replace("_", "-"): value for name, value in headers.items()},
    ).status_code


def test_forwarded_for_does_not_choose_the_rate_limit_bucket(
    behind_local_proxy, sample_pdf, monkeypatch,
):
    monkeypatch.delenv("TRUSTED_PROXY_HOPS", raising=False)
    assert [
        _upload(behind_local_proxy, sample_pdf, X_Forwarded_For=f"10.0.0.{n}") for n in range(3)
    ] == [202, 202, 429]


def test_one_trusted_local_proxy_still_separates_its_clients(
    behind_local_proxy, sample_pdf, monkeypatch,
):
    """TLS를 끝내는 같은 호스트 프록시 + TRUSTED_PROXY_HOPS=1 — 프록시가 붙인 마지막 항목이
    클라이언트이고, 출처 검사는 브라우저의 https 출처를 그대로 받아들인다."""
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    proxied = {"Host": "ocr.example.com", "X_Forwarded_Proto": "https",
               "Origin": "https://ocr.example.com"}

    def upload(forged: str, client_ip: str) -> int:
        return _upload(
            behind_local_proxy, sample_pdf, X_Forwarded_For=f"{forged}, {client_ip}", **proxied,
        )

    assert [upload(f"6.6.6.{n}", "203.0.113.5") for n in range(3)] == [202, 202, 429]
    assert upload("6.6.6.6", "203.0.113.6") == 202
    assert _upload(
        behind_local_proxy, sample_pdf, X_Forwarded_For="203.0.113.7",
        **{**proxied, "Origin": "https://evil.example"},
    ) == 403
