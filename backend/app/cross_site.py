"""다른 사이트가 사용자의 브라우저를 시켜 보낸 상태 변경 요청을 거절한다.

이 서비스는 인증이 없어, 같은 브라우저에서 연 다른 웹페이지가 POST 한 번으로 PDF를 올리거나
번역을 시작시킬 수 있었다. 단순 요청(multipart·text/plain)은 CORS 사전 확인 없이 나가고
ALLOWED_HOSTS도 통과한다 — Host는 이 앱의 주소 그대로이기 때문이다.
"""

import json
from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

_GUARDED_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_DEFAULT_PORTS = {"http": 80, "https": 443}
_DETAIL = (
    "다른 사이트에서 보낸 요청이라 거부했습니다 — 이 앱의 주소로 직접 접속해 다시 시도하세요. "
    "리버스 프록시를 쓰면 원래 Host를 포트까지 전달하거나 TRUSTED_ORIGINS에 접속 주소를 넣으세요"
)


def parse_origin(value: str) -> tuple[str, str, int] | None:
    """Origin(`scheme://host[:port]`) → (scheme, host, port). 웹 출처가 아니면(null 포함) None."""
    try:
        parts = urlsplit(value.strip())
        port = parts.port
    except ValueError:
        return None
    if (
        parts.scheme not in _DEFAULT_PORTS or not parts.hostname or "@" in parts.netloc
        or parts.path or parts.query or parts.fragment
    ):
        return None
    return parts.scheme, parts.hostname, _DEFAULT_PORTS[parts.scheme] if port is None else port


def _host_matches(host: str, origin: tuple[str, str, int]) -> bool:
    """Host 헤더가 origin과 같은 호스트·포트인가. 포트가 없으면 origin 스킴의 기본 포트다 —
    TLS를 끝내는 프록시 뒤에서는 앱이 보는 스킴·서버 포트가 브라우저의 것과 다르다."""
    scheme, name, port = origin
    try:
        parts = urlsplit(f"//{host.strip()}")
        host_port = parts.port
    except ValueError:
        return False
    return parts.hostname == name and (host_port or _DEFAULT_PORTS[scheme]) == port


class CrossSiteRequestMiddleware:
    """본문을 읽기 전에 헤더만 보고 판정하는 순수 ASGI 미들웨어 (GET·SSE는 그대로 통과).

    Sec-Fetch-Site는 브라우저가 붙이고 페이지가 바꿀 수 없지만 HTTPS·localhost에서만 온다.
    평문 HTTP로 접속한 LAN 주소에서는 Origin과 Host의 비교가 그 몫을 한다. 둘 다 없으면
    브라우저가 아니다(curl·스크립트·헬스체크).
    """

    def __init__(self, app: ASGIApp, trusted_origins: Iterable[str] = ()) -> None:
        self.app = app
        self.trusted = frozenset(map(parse_origin, trusted_origins)) - {None}

    def _allowed(self, headers: Headers) -> bool:
        site = headers.get("sec-fetch-site", "").strip().lower()
        if site == "cross-site":
            return False
        if site in ("same-origin", "none"):
            return True
        raw = headers.get("origin")
        if raw is None:
            return not site
        origin = parse_origin(raw)
        return origin is not None and (
            origin in self.trusted or _host_matches(headers.get("host", ""), origin)
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http" or scope["method"] not in _GUARDED_METHODS
            or self._allowed(Headers(scope=scope))
        ):
            await self.app(scope, receive, send)
            return
        body = json.dumps({"detail": _DETAIL}, ensure_ascii=False).encode()
        await send({
            "type": "http.response.start",
            "status": 403,
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(body)).encode()),
                # 남은 본문을 계속 받아 버리지 않도록 연결을 닫는다
                (b"connection", b"close"),
            ],
        })
        await send({"type": "http.response.body", "body": body})
