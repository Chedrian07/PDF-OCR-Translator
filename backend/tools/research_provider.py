"""Opt-in, fixture-only configuration for synthetic and hash-pinned paper checks."""

from dataclasses import replace
from pathlib import Path

import httpx
from dotenv import dotenv_values

from app.config import Settings

ROOT = Path(__file__).resolve().parents[2]


def fixture_settings(settings: Settings, *, dotenv_path=ROOT / ".env"):
    if settings.engine != "fake" or settings.device != "cpu" or settings.preload_model:
        raise ValueError("Only isolated CPU fixtures can use this adapter")
    values = dotenv_values(dotenv_path, encoding="utf-8-sig")
    origin = (values.get("OPENAI_BASE_URL") or "").rstrip("/")
    model = (values.get("OPENAI_MODEL") or "").strip()
    key = (values.get("OPENAI_API_KEY") or "").strip()
    if not key or not model or "," in model or len(model) > 200:
        raise ValueError("One configured model and credential are required")
    # Never enable a second destination with credentials from the host shell.
    clean = replace(
        settings,
        openai_api_key="",
        llm_openai_api_key="",
        llm_local_openai_api_key="",
        llm_local_openai_base_url="",
        llm_openrouter_api_key="",
        llm_openrouter_model="",
        ollama_base_url="http://127.0.0.1:9",
    )
    if origin == "https://openrouter.ai/api/v1":
        return replace(
            clean,
            llm_provider="openrouter",
            llm_openrouter_api_key=key,
            llm_openrouter_model=model,
        )
    if origin == "https://api.openai.com/v1":
        return replace(
            clean,
            llm_provider="openai-chat",
            llm_openai_api_key=key,
            llm_openai_base_url=origin,
            llm_openai_chat_models=(model,),
            llm_openai_chat_model=model,
            llm_openai_responses_models=(),
            llm_openai_responses_model="",
        )
    raise ValueError("Unsupported test destination")


def isolate_discovery(router):
    router.ollama.transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"models": []})
    )
