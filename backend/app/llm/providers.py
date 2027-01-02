"""Localight에서 이식한 LLM 프로바이더 계층 — OpenAI Responses/Chat + 로컬 Ollama
+ 루프백 OpenAI 호환 서버(local-openai: oMLX·LM Studio·mlx_lm.server 등).

httpx로 전송 직전에 문서 정책을 확인한다. 테스트는 transport 주입으로
httpx.MockTransport를 꽂는다 (tests/test_llm_providers.py가 계약을 고정).

이식 시 지켜야 하는 계약:
  * OpenAI 두 경로(/responses, /chat/completions) 모두 store:false — 프라이버시 약속.
  * Chat Completions는 system 프롬프트에 role 'developer' + 최상위 reasoning_effort
    (중첩 reasoning 객체 금지); Responses는 thinking이고 effort가 'default'가 아닐 때만
    중첩 reasoning {effort, summary}.
  * Ollama think 매핑: thinking=False → False, effort∈{low,medium,high} → effort, 그 외 True.
  * :cloud/remote_host 모델은 models() 필터링 + generate() 재검증으로 이중 차단.
  * OpenAI model은 LLM_OPENAI_*_MODELS 허용목록(+기본 모델)에 없으면 요청 전에 거절.
  * 원시 chain-of-thought는 절대 노출하지 않는다 — Responses의 summary_text만 표면화.
  * local-openai는 루프백·host.docker.internal 전용(validate.local_openai_url)이고 전용
    키(LLM_LOCAL_OPENAI_API_KEY)만 쓴다 — 번역 키·Q&A OpenAI 키를 재사용하지 않는다.
    thinking 여부는 chat_template_kwargs.enable_thinking으로 전달하고(MLX 서버는
    reasoning 필드를 읽지 않는다), reasoning/reasoning_content는 버린다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, get_args

import httpx

from ..research.policy import before_send


ProviderId = Literal["openai-responses", "openai-chat", "ollama", "local-openai", "openrouter"]
# POST /qa가 받는 공급자 id의 단일 출처 — api.py의 허용 목록이 이 값을 쓰게 한다.
QA_PROVIDER_IDS: tuple[str, ...] = get_args(ProviderId)
_REMOTE_PROVIDERS = frozenset({"openai-responses", "openai-chat", "openrouter"})
# 로컬 서버 기본 생성 상한 — mlx_lm.server 기본(--max-tokens 512)은 답변을 자른다.
LOCAL_MAX_TOKENS = 8192
_THINK_OPEN_RE = re.compile(r"^\s*<think>")
# 생성 종료 사유의 서버별 표기(소문자 비교) — 번역 클라이언트(translate/client.py)와 같은 목록이다.
_FINISH_STOP = frozenset({
    "stop", "eos", "eos_token", "end_turn", "stop_sequence", "complete", "completed",
})
_FINISH_LENGTH = frozenset({"length", "max_tokens", "max_output_tokens"})
ReasoningEffort = Literal[
    "default", "none", "minimal", "low", "medium", "high", "xhigh", "max"
]
ReasoningSummary = Literal["none", "auto", "concise", "detailed"]


class LlmError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ModelInfo:
    name: str
    size: int | None = None


@dataclass(frozen=True, slots=True)
class GenerationResult:
    content: str
    model: str
    provider: ProviderId
    reasoning_effort: ReasoningEffort
    thinking_requested: bool
    reasoning_summary: str | None
    usage: dict[str, Any]

    @property
    def remote(self) -> bool:
        return self.provider in _REMOTE_PROVIDERS


# 이보다 짧은 키는 가리지 않는다 — 로컬 서버의 더미 키('x')를 가리면 오류 문구의 평범한 글자까지
# 지워진다. 번역 클라이언트(translate/client.py)와 같은 값이다.
_MIN_CREDENTIAL_LEN = 6


def _redact(text: str, api_key: str) -> str:
    """오류 문구에서 설정된 키 원문을 가린다.

    문구는 인증 없는 /qa 응답으로 나가는데, 서버·게이트웨이가 받은 Authorization 값을 오류에
    되울리기도 한다. 제어 문자가 든 키는 httpx가 이스케이프한 표기로 인용한다."""
    if len(api_key) < _MIN_CREDENTIAL_LEN:
        return text
    return text.replace(api_key, "<redacted>").replace(repr(api_key)[1:-1], "<redacted>")


def _api_error(response: httpx.Response, api_key: str = "") -> str:
    """업스트림 오류 본문의 앞부분 — 자르기 전에 키를 가린다(경계에 걸친 앞부분이 남지 않게)."""
    try:
        error = response.json().get("error", {})
        if isinstance(error, dict) and error.get("message"):
            return _redact(str(error["message"]), api_key)[:600]
    except (ValueError, TypeError, AttributeError):
        pass
    return _redact(response.text, api_key)[:600] or f"HTTP {response.status_code}"


def _response_object(response: httpx.Response) -> dict:
    try:
        data = response.json()
    except ValueError as exc:
        raise LlmError("LLM returned invalid JSON") from exc
    if (not isinstance(data, dict) or data.get("error")
            or (data.get("usage") is not None and not isinstance(data["usage"], dict))):
        raise LlmError("LLM returned an invalid response")
    return data


def _objects(value) -> list[dict]:
    if not isinstance(value, list) or not all(isinstance(part, dict) for part in value):
        raise LlmError("LLM returned an invalid response structure")
    return value


def _text(value) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise LlmError("LLM returned a non-text answer")
    return value


def _finish_value(reason) -> str:
    """비교용 종료 사유. 값이 없으면 정상 종료로 본다."""
    return "stop" if reason in (None, "") else str(reason).strip().lower()


def _chat_text(data: dict, provider: str, api_key: str = "") -> str:
    choices = _objects(data.get("choices"))
    if not choices:
        raise LlmError(f"{provider} returned an empty response")
    choice = choices[0]
    reason = choice.get("finish_reason")
    finish = _finish_value(reason)
    if finish in _FINISH_LENGTH:
        raise LlmError(f"{provider} answer was cut off at max_tokens. Ask a narrower question.")
    if finish not in _FINISH_STOP:
        raise LlmError(
            f"{provider} did not complete the answer "
            f"(finish_reason: {_redact(str(reason), api_key)[:60]})"
        )
    message = choice.get("message")
    if not isinstance(message, dict):
        raise LlmError(f"{provider} returned an invalid message")
    raw = message.get("content")
    if isinstance(raw, list):
        raw = "".join(
            _text(part.get("text")) for part in _objects(raw)
            if part.get("type") in (None, "text", "output_text")
        )
    return _strip_think(_text(raw)).strip()


class OpenAIClient:
    """Direct client for the OpenAI Responses and Chat Completions APIs."""

    supported = ("openai-responses", "openai-chat")
    service = "OpenAI"
    credential = "LLM_OPENAI_API_KEY"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        responses_models: tuple[str, ...],
        chat_models: tuple[str, ...],
        default_responses_model: str,
        default_chat_model: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.responses_models = responses_models
        self.chat_models = chat_models
        self.default_responses_model = default_responses_model
        self.default_chat_model = default_chat_model
        self.transport = transport

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def default_model(self, provider: ProviderId) -> str:
        if provider == "openai-responses":
            return self.default_responses_model
        return self.default_chat_model

    def allowed_models(self, provider: ProviderId) -> tuple[str, ...]:
        """LLM_OPENAI_*_MODELS 허용목록 + 해당 공급자의 기본 모델.

        기본 모델이 목록에 없게 설정된 배포에서도 기본 요청은 통과해야 한다."""
        listed = (
            self.responses_models if provider == "openai-responses" else self.chat_models
        )
        return tuple(dict.fromkeys((*listed, self.default_model(provider))))

    async def _post(
        self, path: str, payload: dict[str, Any], timeout: float = 600
    ) -> dict[str, Any]:
        if not self.configured:
            raise LlmError(
                f"{self.credential} is not configured. Add it to the host environment or Docker .env file."
            )
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                transport=self.transport,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            ) as client:
                url = f"{self.base_url}{path}"
                before_send(url, payload, "responses" if path == "/responses" else "chat")
                response = await client.post(url, json=payload)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LlmError(
                f"{self.service} API rejected the request: {_api_error(exc.response, self.api_key)}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LlmError(
                f"{self.service} API request failed: {_redact(str(exc), self.api_key)}"
            ) from exc
        return _response_object(response)

    @staticmethod
    def _responses_text(data: dict[str, Any]) -> str:
        direct = _text(data.get("output_text")).strip()
        parts: list[str] = []
        for item in _objects(data.get("output", [])):
            if item.get("type") != "message":
                continue
            if item.get("status") not in (None, "completed"):
                raise LlmError("OpenAI response was incomplete")
            for content in _objects(item.get("content", [])):
                if content.get("type") == "output_text" and content.get("text"):
                    parts.append(_text(content["text"]))
        return direct or "\n".join(parts).strip()

    @staticmethod
    def _responses_summary(data: dict[str, Any]) -> str | None:
        summaries: list[str] = []
        for item in _objects(data.get("output", [])):
            if item.get("type") != "reasoning":
                continue
            for summary in _objects(item.get("summary", [])):
                if summary.get("type") == "summary_text" and summary.get("text"):
                    summaries.append(_text(summary["text"]))
        return "\n".join(summaries).strip() or None

    async def generate(
        self,
        *,
        provider: ProviderId,
        model: str | None,
        system: str,
        prompt: str,
        reasoning_effort: ReasoningEffort,
        reasoning_summary: ReasoningSummary,
        thinking: bool,
    ) -> GenerationResult:
        if provider not in self.supported:
            raise LlmError(f"Unsupported {self.service} provider: {provider}")
        selected_model = model or self.default_model(provider)
        # 요청 model을 그대로 업스트림에 넘기면 LLM_OPENAI_*_MODELS 허용목록이
        # 실효가 없다 — Ollama의 온디바이스 재검증과 같은 자리에서 차단한다.
        allowed = self.allowed_models(provider)
        if selected_model not in allowed:
            raise LlmError(
                f"'{selected_model}' is not an allowed {provider} model. "
                f"Allowed: {', '.join(allowed)}."
            )

        if provider == "openai-responses":
            payload: dict[str, Any] = {
                "model": selected_model,
                "instructions": system,
                "input": prompt,
                "store": False,
            }
            reasoning: dict[str, str] = {}
            if thinking and reasoning_effort != "default":
                reasoning["effort"] = reasoning_effort
            if thinking and reasoning_summary != "none":
                reasoning["summary"] = reasoning_summary
            if reasoning:
                payload["reasoning"] = reasoning
            data = await self._post("/responses", payload)
            if data.get("status") not in (None, "completed"):
                raise LlmError("OpenAI response was incomplete")
            content = self._responses_text(data)
            summary = self._responses_summary(data)
        else:
            payload = {
                "model": selected_model,
                "messages": [
                    {"role": "developer", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "store": False,
            }
            if thinking and reasoning_effort != "default":
                payload["reasoning_effort"] = reasoning_effort
            data = await self._post("/chat/completions", payload)
            content = _chat_text(data, provider, self.api_key)
            summary = None

        if not content:
            raise LlmError(f"{provider} returned an empty response")
        return GenerationResult(
            content=content,
            model=str(data.get("model") or selected_model),
            provider=provider,
            reasoning_effort=reasoning_effort,
            thinking_requested=thinking,
            reasoning_summary=summary,
            usage=data.get("usage") or {},
        )


class OpenRouterClient(OpenAIClient):
    """Single-model Chat Completions client with a fixed origin and dedicated key."""

    supported = ("openrouter",)
    service = "OpenRouter"
    credential = "LLM_OPENROUTER_API_KEY"

    def __init__(
        self, *, api_key: str, model: str, transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        model = model.strip()
        if not model or len(model) > 200 or "," in model:
            raise ValueError("LLM_OPENROUTER_MODEL must name one model")
        super().__init__(
            api_key=api_key, base_url="https://openrouter.ai/api/v1",
            responses_models=(), chat_models=(model,),
            default_responses_model="", default_chat_model=model, transport=transport,
        )


# 로컬 공급자(Ollama·local-openai)는 HTTP(S)_PROXY·ALL_PROXY 같은 환경 프록시를 따르지 않는다.
# httpx는 기본(trust_env=True)으로 그 env를 따르고 루프백도 예외로 두지 않아, HF 다운로드용
# 프록시를 .env에 둔 사내망 배포에서 페이지 원문·질문·LLM_LOCAL_OPENAI_API_KEY가 프록시로
# 평문 전송됐다 — '루프백·host.docker.internal 전용(온디바이스)' 경계(validate.local_openai_url)가
# 조용히 깨졌다(감사 security-2). 원격 OpenAIClient는 그대로 env 프록시를 따른다.
_LOCAL_TRUST_ENV = False


class OllamaClient:
    """Client for an explicitly local Ollama server."""

    def __init__(
        self,
        base_url: str,
        default_model: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.transport = transport

    async def models(self) -> list[ModelInfo]:
        try:
            async with httpx.AsyncClient(
                timeout=2.5, transport=self.transport, trust_env=_LOCAL_TRUST_ENV,
            ) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
        except (httpx.HTTPError, OSError):
            return []

        local_models = []
        for item in response.json().get("models", []):
            name = item.get("name")
            if not name or item.get("remote_host") or name.endswith(":cloud"):
                continue
            local_models.append(ModelInfo(name=name, size=item.get("size")))
        return local_models

    async def generate(
        self,
        *,
        model: str | None,
        system: str,
        prompt: str,
        reasoning_effort: ReasoningEffort,
        reasoning_summary: ReasoningSummary,
        thinking: bool,
    ) -> GenerationResult:
        del reasoning_summary  # Ollama returns raw thinking, not a safe summary.
        selected_model = model or self.default_model
        local_model_names = {candidate.name for candidate in await self.models()}
        if selected_model not in local_model_names:
            raise LlmError(
                f"'{selected_model}' is not an on-device Ollama model. "
                "Cloud models are blocked; install a local model with `ollama pull qwen3:8b`."
            )
        think_value: bool | str = False
        if thinking:
            think_value = (
                reasoning_effort
                if reasoning_effort in {"low", "medium", "high"}
                else True
            )
        payload = {
            "model": selected_model,
            "stream": False,
            "think": think_value,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": 0.1},
        }
        try:
            async with httpx.AsyncClient(
                timeout=600, transport=self.transport, trust_env=_LOCAL_TRUST_ENV,
            ) as client:
                url = f"{self.base_url}/api/chat"
                before_send(url, payload, "ollama")
                response = await client.post(url, json=payload)
                response.raise_for_status()
        except httpx.ConnectError as exc:
            raise LlmError("Ollama is not running. Start it with `ollama serve`.") from exc
        except httpx.HTTPStatusError as exc:
            raise LlmError(
                f"Ollama rejected model '{selected_model}': {_api_error(exc.response)}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LlmError(f"Local Ollama request failed: {exc}") from exc

        data = _response_object(response)
        reason = data.get("done_reason")
        if data.get("done") is False or _finish_value(reason) not in _FINISH_STOP:
            raise LlmError(
                f"Ollama returned an incomplete response (done_reason: {str(reason)[:60]})"
            )
        if not isinstance(data.get("message"), dict):
            raise LlmError("Ollama returned an invalid message")
        content = _text(data["message"].get("content")).strip()
        if not content:
            raise LlmError("Ollama returned an empty response")
        usage = {
            key: data[key]
            for key in ("prompt_eval_count", "eval_count", "total_duration")
            if key in data
        }
        return GenerationResult(
            content=content,
            model=selected_model,
            provider="ollama",
            reasoning_effort=reasoning_effort,
            thinking_requested=thinking,
            # Never expose Ollama's raw message.thinking chain of thought.
            reasoning_summary=None,
            usage=usage,
        )


def _strip_think(text: str) -> str:
    """사고 흔적 제거 — 마지막 '</think>' 뒤만 본문, 닫히지 않은 선두 '<think>'는 본문 없음."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    if _THINK_OPEN_RE.match(text):
        return ""
    return text


class LocalOpenAIClient:
    """루프백 OpenAI 호환 서버용 Chat Completions 클라이언트 (provider id: local-openai).

    Apple Silicon에서 번역은 로컬 MLX 서버로 돌리면서 Q&A만 유료 api.openai.com 키나
    별도 Ollama가 필요하던 공백을 메운다(mlx-integration-11, infra-docs-15). 주소는
    validate.local_openai_url이 루프백·host.docker.internal로 제한하고, 모델은
    LLM_LOCAL_OPENAI_MODEL(S) 허용목록 밖이면 요청 전에 거절한다.
    """

    def __init__(
        self,
        base_url: str,
        *,
        default_model: str,
        models: tuple[str, ...] = (),
        api_key: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model.strip()
        self.models = tuple(m for m in models if m)
        self.api_key = api_key.strip()
        self.transport = transport

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.default_model)

    def allowed_models(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(m for m in (*self.models, self.default_model) if m))

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def available(self) -> bool:
        """서버가 떠 있는가 — GET /models 200. 네트워크 오류는 False(카탈로그가 죽지 않게)."""
        if not self.configured:
            return False
        try:
            async with httpx.AsyncClient(
                timeout=2.5, transport=self.transport, headers=self._headers(),
                trust_env=_LOCAL_TRUST_ENV,
            ) as client:
                response = await client.get(f"{self.base_url}/models")
        except (httpx.HTTPError, OSError):
            return False
        return response.status_code == 200

    async def generate(
        self,
        *,
        model: str | None,
        system: str,
        prompt: str,
        reasoning_effort: ReasoningEffort,
        reasoning_summary: ReasoningSummary,
        thinking: bool,
    ) -> GenerationResult:
        del reasoning_summary  # 로컬 서버는 안전한 요약을 주지 않는다 — 원시 사고는 비노출
        if not self.configured:
            raise LlmError(
                "LLM_LOCAL_OPENAI_BASE_URL and LLM_LOCAL_OPENAI_MODEL are not configured."
            )
        selected_model = model or self.default_model
        allowed = self.allowed_models()
        if selected_model not in allowed:
            raise LlmError(
                f"'{selected_model}' is not an allowed local-openai model. "
                f"Allowed: {', '.join(allowed)}."
            )
        payload: dict[str, Any] = {
            "model": selected_model,
            # 로컬 채팅 템플릿은 'developer' 롤을 모를 수 있다 — system을 쓴다.
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "max_tokens": LOCAL_MAX_TOKENS,
            # mlx_lm은 Qwen 계열에 thinking을 기본 주입하고 reasoning 필드는 읽지 않는다 —
            # 끄든 켜든 템플릿 인자로 명시한다(oMLX는 모델별 설정보다 이 값이 우선).
            "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        }
        if thinking and reasoning_effort not in ("default", "none"):
            payload["reasoning_effort"] = reasoning_effort
        try:
            async with httpx.AsyncClient(
                timeout=600, transport=self.transport, headers=self._headers(),
                trust_env=_LOCAL_TRUST_ENV,
            ) as client:
                url = f"{self.base_url}/chat/completions"
                before_send(url, payload, "chat")
                response = await client.post(url, json=payload)
                response.raise_for_status()
        except httpx.ConnectError as exc:
            # 문구는 /qa 응답으로 그대로 나간다 — 주소 대신 설정 이름만 안내한다(security-2).
            raise LlmError(
                "Local OpenAI-compatible server is not running "
                "(check LLM_LOCAL_OPENAI_BASE_URL)."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LlmError(
                "Local OpenAI-compatible server rejected the request: "
                f"{_api_error(exc.response, self.api_key)}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LlmError(
                f"Local OpenAI-compatible request failed: {_redact(str(exc), self.api_key)}"
            ) from exc

        data = _response_object(response)
        content = _chat_text(data, "local-openai", self.api_key)
        if not content:
            raise LlmError("local-openai returned an empty response")
        return GenerationResult(
            content=content,
            model=str(data.get("model") or selected_model),
            provider="local-openai",
            reasoning_effort=reasoning_effort,
            thinking_requested=thinking,
            reasoning_summary=None,
            usage=data.get("usage") or {},
        )


class LlmRouter:
    def __init__(
        self,
        *,
        openai: OpenAIClient,
        ollama: OllamaClient,
        default_provider: ProviderId,
        default_reasoning_effort: ReasoningEffort,
        local_openai: LocalOpenAIClient | None = None,
        openrouter: OpenRouterClient | None = None,
    ) -> None:
        self.openai = openai
        self.openrouter = openrouter
        self.ollama = ollama
        self.local_openai = local_openai
        self.default_provider = default_provider
        self.default_reasoning_effort = default_reasoning_effort

    def default_model(self, provider: ProviderId) -> str:
        if provider == "openrouter":
            return self.openrouter.default_chat_model if self.openrouter else ""
        if provider.startswith("openai-"):
            return self.openai.default_model(provider)
        if provider == "local-openai":
            return self.local_openai.default_model if self.local_openai else ""
        return self.ollama.default_model

    def configured(self, provider: str) -> bool:
        """네트워크 호출 없이 판정 가능한 구성 여부 (health의 qa_available용).

        ollama는 데몬 기동 여부를 동기로 알 수 없어 True — 실시간 가용성은 providers().
        """
        if provider == "openrouter":
            return self.openrouter is not None and self.openrouter.configured
        if provider.startswith("openai-"):
            return self.openai.configured
        if provider == "local-openai":
            return self.local_openai is not None and self.local_openai.configured
        return provider == "ollama"

    async def providers(self) -> dict[str, Any]:
        local_models = await self.ollama.models()
        return {
            "default_provider": self.default_provider,
            "default_reasoning_effort": self.default_reasoning_effort,
            "providers": [
                {
                    "id": "openai-responses",
                    "label": "OpenAI Responses",
                    "available": self.openai.configured,
                    "remote": True,
                    "supports_reasoning_summary": True,
                    "models": list(self.openai.responses_models),
                    "default_model": self.openai.default_responses_model,
                },
                {
                    "id": "openai-chat",
                    "label": "OpenAI Chat Completions",
                    "available": self.openai.configured,
                    "remote": True,
                    "supports_reasoning_summary": False,
                    "models": list(self.openai.chat_models),
                    "default_model": self.openai.default_chat_model,
                },
                {
                    "id": "ollama",
                    "label": "Ollama Local",
                    "available": bool(local_models),
                    "remote": False,
                    "supports_reasoning_summary": False,
                    "models": [model.name for model in local_models],
                    "default_model": self.ollama.default_model,
                },
                # 구성됐을 때만 광고한다 — 미구성 배포의 선택지를 늘리지 않는다.
                *([await self._local_openai_entry()] if self.configured("local-openai") else []),
                *([{
                    "id": "openrouter",
                    "label": "OpenRouter",
                    "available": True,
                    "remote": True,
                    "supports_reasoning_summary": False,
                    "models": [self.default_model("openrouter")],
                    "default_model": self.default_model("openrouter"),
                }] if self.configured("openrouter") else []),
            ],
        }

    async def _local_openai_entry(self) -> dict[str, Any]:
        local = self.local_openai
        assert local is not None
        return {
            "id": "local-openai",
            "label": "Local OpenAI-compatible (MLX)",
            "available": await local.available(),
            "remote": False,
            "supports_reasoning_summary": False,
            "models": list(local.allowed_models()),
            "default_model": local.default_model,
        }

    async def _generate(
        self,
        *,
        provider: ProviderId | None,
        model: str | None,
        system: str,
        prompt: str,
        reasoning_effort: ReasoningEffort,
        reasoning_summary: ReasoningSummary,
        thinking: bool,
    ) -> GenerationResult:
        selected_provider = provider or self.default_provider
        if selected_provider in _REMOTE_PROVIDERS:
            client = self.openrouter if selected_provider == "openrouter" else self.openai
            if client is None:
                raise LlmError("LLM_OPENROUTER_API_KEY and LLM_OPENROUTER_MODEL are not configured.")
            return await client.generate(
                provider=selected_provider,
                model=model,
                system=system,
                prompt=prompt,
                reasoning_effort=reasoning_effort,
                reasoning_summary=reasoning_summary,
                thinking=thinking,
            )
        if selected_provider == "ollama":
            return await self.ollama.generate(
                model=model,
                system=system,
                prompt=prompt,
                reasoning_effort=reasoning_effort,
                reasoning_summary=reasoning_summary,
                thinking=thinking,
            )
        if selected_provider == "local-openai":
            if self.local_openai is None:
                raise LlmError(
                    "LLM_LOCAL_OPENAI_BASE_URL and LLM_LOCAL_OPENAI_MODEL are not configured."
                )
            return await self.local_openai.generate(
                model=model,
                system=system,
                prompt=prompt,
                reasoning_effort=reasoning_effort,
                reasoning_summary=reasoning_summary,
                thinking=thinking,
            )
        raise LlmError(f"Unknown LLM provider: {selected_provider}")

    async def translate(
        self,
        *,
        text: str,
        target_language: str,
        provider: ProviderId | None,
        model: str | None,
        reasoning_effort: ReasoningEffort,
        reasoning_summary: ReasoningSummary,
        thinking: bool,
    ) -> GenerationResult:
        system = (
            "You are a meticulous academic paper translator. Translate only the "
            "provided page into the requested language. Preserve section headings, "
            "paragraph order, citations, equations, list structure, figure/table labels, "
            "and technical terms. Do not summarize, omit, or add commentary. Remove tokens "
            "such as <|12|>. Return only readable translated text with blank lines."
        )
        prompt = f"Target language: {target_language}\n\nPAGE TEXT:\n{text}"
        return await self._generate(
            provider=provider,
            model=model,
            system=system,
            prompt=prompt,
            reasoning_effort=reasoning_effort,
            reasoning_summary=reasoning_summary,
            thinking=thinking,
        )

    async def ask(
        self,
        *,
        question: str,
        context: str,
        provider: ProviderId | None,
        model: str | None,
        reasoning_effort: ReasoningEffort,
        reasoning_summary: ReasoningSummary,
        thinking: bool,
    ) -> GenerationResult:
        system = (
            "You are a research reading assistant. Answer using only the supplied paper "
            "context. If the context is insufficient, say so. Be concise, cite the page "
            "number when present, and never claim access to the rest of the paper."
        )
        prompt = f"PAPER CONTEXT:\n{context}\n\nQUESTION:\n{question}"
        return await self._generate(
            provider=provider,
            model=model,
            system=system,
            prompt=prompt,
            reasoning_effort=reasoning_effort,
            reasoning_summary=reasoning_summary,
            thinking=thinking,
        )
