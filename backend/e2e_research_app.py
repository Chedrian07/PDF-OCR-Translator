"""Single-request browser fixture. Excluded from the deployed backend."""

import os
from pathlib import Path
from secrets import compare_digest

from dotenv import dotenv_values

from app.llm import OpenAIClient
from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]


def create_research_fixture():
    token = os.environ.pop("E2E_RESEARCH_TOKEN")
    if (
        len(token) < 32
        or os.environ.get("OCR_TEST_MODE") != "1"
        or os.environ.get("OCR_ENGINE") != "fake"
    ):
        raise ValueError("An isolated browser test is required")
    values = dotenv_values(ROOT / ".env", encoding="utf-8-sig")
    url = values["OPENAI_BASE_URL"].rstrip("/")
    if url not in ("https://openrouter.ai/api/v1", "https://api.openai.com/v1"):
        raise ValueError("Unsupported test destination")
    model = values["OPENAI_MODEL"]
    app = create_app()
    app.state.engine.english_pages = frozenset({"page_0001"})
    router = app.state.llm_router
    router.openai = OpenAIClient(
        api_key=values["OPENAI_API_KEY"],
        base_url=url,
        responses_models=(),
        chat_models=(model,),
        default_responses_model=model,
        default_chat_model=model,
    )
    ask = router.ask
    used = False

    async def ask_once(**params):
        nonlocal used
        if (
            used
            or params["provider"] != "openai-chat"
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
