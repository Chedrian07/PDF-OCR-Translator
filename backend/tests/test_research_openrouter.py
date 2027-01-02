"""Opt-in OpenRouter support through a synthetic transport. Never use host credentials."""

import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.llm import build_router, OpenRouterClient, LlmError
from tools.research_provider import fixture_settings
from test_research_platform import BASE, PAGE, finish, fixture, submit


def configured(monkeypatch):
    monkeypatch.setenv("DISABLE_DOTENV", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "translation-only")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("LLM_OPENAI_API_KEY", "openai-only")
    monkeypatch.setenv("LLM_OPENROUTER_API_KEY", "router-only")
    monkeypatch.setenv("LLM_OPENROUTER_MODEL", "lab/current")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LLM_LOCAL_OPENAI_BASE_URL", "")
    monkeypatch.setenv("OCR_DEVICE", "cpu")
    return Settings.from_env()


def isolated_router(settings):
    router = build_router(settings)
    router.ollama.transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"models": []})
    )
    return router


@pytest.mark.parametrize("missing", ["LLM_OPENROUTER_API_KEY", "LLM_OPENROUTER_MODEL"])
def test_configuration_never_inherits_another_credential_or_model(monkeypatch, missing):
    configured(monkeypatch)
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError, match="LLM_OPENROUTER"):
        Settings.from_env()
    monkeypatch.setenv("LLM_PROVIDER", "openai-chat")
    router = isolated_router(Settings.from_env())
    assert router.openrouter is None
    assert not router.configured("openrouter")
    assert router.default_model("openrouter") == ""
    assert not any(
        p["id"] == "openrouter" for p in asyncio.run(router.providers())["providers"]
    )


def test_qa_and_structured_analysis_use_only_the_explicit_route(client, monkeypatch):
    settings = configured(monkeypatch)
    assert all(
        secret not in repr(settings)
        for secret in ("router-only", "openai-only", "translation-only")
    )
    router = isolated_router(settings)
    assert router.configured("openrouter")
    assert router.openai.api_key == "openai-only"
    st = client.app.state
    st.llm_router = router
    calls = []

    def respond(request):
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer router-only"
        payload = json.loads(request.content)
        assert payload["model"] == "lab/current"
        calls.append(payload)
        content = json.dumps({"claims": [dict(text=PAGE, quote=PAGE, page=1)]})
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": content}}]
            },
        )

    router.openrouter.transport = httpx.MockTransport(respond)
    catalog = client.get("/api/providers").json()
    entry = next(p for p in catalog["providers"] if p["id"] == "openrouter")
    assert entry["models"] == ["lab/current"] and entry["remote"] and entry["available"]
    assert "router-only" not in json.dumps(catalog)
    job = fixture(st, [PAGE], external_allowed=False)
    path = BASE + "/documents/" + job.document_id
    doc = client.get(path).json()
    params = dict(question="What?", provider="openrouter", model="lab/current")
    data = params | dict(kind="chat", policy_version=1, revision_id=doc["revision_id"])
    qa = "/api/jobs/" + job.id + "/qa"
    assert client.post(qa, json=params).status_code == 403
    submit(client, path, data, "denied", 403)
    assert calls == []
    assert (
        client.put(
            path + "/policy", json=dict(external_allowed=True, policy_version=1)
        ).status_code
        == 200
    )
    assert client.post(qa, json=params | dict(model="lab/other")).status_code == 400
    submit(client, path, data | dict(policy_version=2, model="lab/other"), "other", 422)
    submit(
        client, path, data | dict(policy_version=2, trigger="local"), "background", 403
    )
    assert calls == []
    response = client.post(qa, json=params).json()
    assert response["provider"] == "openrouter" and not response["local_only"]
    run = finish(client, submit(client, path, data | dict(policy_version=2)))
    assert run["state"] == "succeeded" and run["result"]["evidence_ids"]
    assert len(calls) == 2
    assert (
        client.put(
            path + "/policy", json=dict(external_allowed=False, policy_version=2)
        ).status_code
        == 200
    )
    submit(client, path, data | dict(policy_version=3), "revoked", 403)
    assert len(calls) == 2


@pytest.mark.parametrize("status", [307, 401, 429, 503])
def test_no_redirect_or_key_echo_in_rejected_result(status):
    destinations = []

    def respond(request):
        destinations.append(request.url.host)
        return httpx.Response(
            status,
            headers={"location": "https://example.invalid/other"},
            json={"error": {"message": "Error with router-fixture-key"}},
        )

    client = OpenRouterClient(
        api_key="router-fixture-key",
        model="lab/current",
        transport=httpx.MockTransport(respond),
    )
    with pytest.raises(LlmError) as caught:
        asyncio.run(
            client.generate(
                provider="openrouter",
                model=None,
                system="system",
                prompt="question",
                reasoning_effort="default",
                reasoning_summary="none",
                thinking=False,
            )
        )
    assert destinations == ["openrouter.ai"]
    assert "router-fixture-key" not in str(caught.value)
    assert "OpenRouter" in str(caught.value)


def test_comma_separated_models_are_rejected():
    with pytest.raises(ValueError, match="one model"):
        OpenRouterClient(api_key="router-only", model="lab/first,lab/second")


@pytest.mark.parametrize(
    ("url", "provider"),
    [
        ("https://openrouter.ai/api/v1/", "openrouter"),
        ("https://api.openai.com/v1", "openai-chat"),
    ],
)
def test_isolated_adapter_preserves_only_its_configured_destination(
    tmp_path, url, provider
):
    path = tmp_path / "fixture.env"
    path.write_text(
        f"OPENAI_BASE_URL={url}\nOPENAI_API_KEY=fixture-only\nOPENAI_MODEL=lab/current"
    )
    base = Settings(
        engine="fake",
        device="cpu",
        preload_model=False,
        data_dir=tmp_path,
        llm_openai_api_key="ignored-key",
        llm_openrouter_api_key="ignored-key",
        llm_local_openai_api_key="ignored-key",
        openai_api_key="ignored-key",
    )
    settings = fixture_settings(base, dotenv_path=path)
    assert not settings.openai_api_key and not settings.llm_local_openai_api_key
    assert settings.llm_provider == provider
    assert (settings.llm_openrouter_api_key, settings.llm_openai_api_key) == (
        ("fixture-only", "") if provider == "openrouter" else ("", "fixture-only")
    )
    assert build_router(settings).default_model(provider) == "lab/current"
    with pytest.raises(ValueError, match="isolated CPU"):
        fixture_settings(Settings(engine="unlimited2", device="cpu"), dotenv_path=path)
    path.write_text(
        "OPENAI_BASE_URL=https://example.invalid/v1\nOPENAI_API_KEY=fixture-only\nOPENAI_MODEL=lab/current"
    )
    with pytest.raises(ValueError, match="Unsupported test destination"):
        fixture_settings(base, dotenv_path=path)
