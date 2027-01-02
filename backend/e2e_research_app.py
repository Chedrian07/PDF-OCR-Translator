"""Single-request browser fixture. Excluded from the deployed backend."""

import os
from secrets import compare_digest

from app.config import Settings
from app.main import create_app
from tools.research_provider import fixture_settings, isolate_discovery


def create_research_fixture():
    token = os.environ.pop("E2E_RESEARCH_TOKEN")
    if (
        len(token) < 32
        or os.environ.get("OCR_TEST_MODE") != "1"
        or os.environ.get("OCR_ENGINE") != "fake"
    ):
        raise ValueError("An isolated browser test is required")
    settings = fixture_settings(Settings.from_env())
    app = create_app(settings)
    app.state.engine.english_pages = frozenset({"page_0001"})
    router = app.state.llm_router
    isolate_discovery(router)
    provider = settings.llm_provider
    model = router.default_model(provider)
    ask = router.ask
    used = False

    async def ask_once(**params):
        nonlocal used
        if (
            used
            or params["provider"] != provider
            or params["model"] != model
            or "Unlimited-OCR End-to-End Sample" not in params["context"]
            or not params["question"].endswith("첫 쪽에서 무엇을 설명하나요?")
        ):
            raise ValueError("Only the public synthetic question is allowed")
        used = True
        return await ask(**params)

    router.ask = ask_once

    async def isolated(scope, receive, send):
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            if not compare_digest(
                headers.get(b"x-research-fixture", b""), token.encode()
            ):
                await send(
                    {"type": "http.response.start", "status": 403, "headers": []}
                )
                await send({"type": "http.response.body", "body": b""})
                return
        await app(scope, receive, send)

    return isolated
