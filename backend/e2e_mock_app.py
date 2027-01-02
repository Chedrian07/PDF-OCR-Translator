"""브라우저 E2E 전용 앱 진입점 — 외부 Q&A 호출을 메모리 mock으로 대체한다.

프로덕션 `app.main:app`에는 테스트 분기나 우회 키를 넣지 않는다. 이 모듈은
frontend/tests/e2e/mock-full-flow.e2e.mjs만 명시적으로 기동한다.
"""

from __future__ import annotations

import json

from app.llm import GenerationResult
from app.main import create_app
from app.research.policy import before_send


class MockOpenAIResponsesRouter:
    def default_model(self, provider: str) -> str:
        del provider
        return "mock-responses"

    async def providers(self) -> dict:
        return {
            "default_provider": "openai-responses",
            "default_reasoning_effort": "low",
            "providers": [{
                "id": "openai-responses",
                "label": "OpenAI Responses (E2E mock)",
                "available": True,
                "remote": True,
                "supports_reasoning_summary": True,
                "models": ["mock-responses", "mock-review"],
                "default_model": "mock-responses",
            }],
        }

    async def ask(
        self, *, question: str, context: str, provider: str | None,
        model: str | None, reasoning_effort: str, reasoning_summary: str,
        thinking: bool,
    ) -> GenerationResult:
        del context, provider, reasoning_summary
        content = "모의 Q&A 응답: 현재 페이지의 핵심을 확인하였다."
        if "Return only valid JSON" in question:
            quote = "Unlimited-OCR End-to-End Sample"
            claim = {"text": quote, "quote": quote, "page": 1, "category": "목적"}
            if "Independently check" in question:
                claim.update(claim_number=1, verdict="agree")
            elif "Build a glossary" in question:
                claim.update(term_en="Unlimited-OCR", term_ko="무제한 문자 인식", abbreviation="OCR")
            answer = {"claims": [claim], "suggestions": ["How was OCR evaluated?"]}
            if '"chart"' in question:
                payload = {"input": question}
                before_send("https://example.invalid/v1/responses", payload, "responses")
                assert payload["input"][0]["content"][1]["image_url"].startswith("data:image/png;base64,")
                answer["chart"] = {
                    "x_labels": ["Q1", "Q2", "Q3"], "y_label": "Revenue",
                    "legend": ["Sample"], "series": [{"name": "Sample", "values": [10, 15, 12]}],
                }
            content = json.dumps(answer)
            if "single-choice" in question:
                content = json.dumps({"items": [
                    {"prompt": f"Select the source title ({i})", "options": ["Other", quote],
                     "answer": 1, "hint": "Look at page one", "explanation": "The heading is the title.",
                     "page": 1, "quote": quote} for i in range(5)
                ]})
        return GenerationResult(
            content=content,
            model=model or "mock-responses",
            provider="openai-responses",
            reasoning_effort=reasoning_effort,
            thinking_requested=thinking,
            reasoning_summary="테스트용 요약",
            usage={"input_tokens": 12, "output_tokens": 9},
        )


app = create_app()
app.state.llm_router = MockOpenAIResponsesRouter()

# 기본 데모 출력은 전부 한국어라 번역이 화면·PDF에 닿았는지 볼 수 없다. 1쪽만 영어
# (sample/sample.pdf 1쪽과 같은 글)로 내고, 2쪽부터는 "번역할 문장 없음" 경우로 남긴다.
if app.state.engine.name == "fake":
    app.state.engine.english_pages = frozenset({"page_0001"})
