"""torch v2 생성 루프(_uocr_generate)의 로컬 규칙 — 스크립트된 가짜 모델로 확인한다."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from app.vendor.unlimited_ocr2.modeling_unlimitedocr import UnlimitedOCRForCausalLM  # noqa: E402

PAGE, EOS, VOCAB = 128827, 1, 129280


def _generate(script: list[int], pages: int, window: int) -> list[int]:
    """k번째 스텝에서 script[k]를 고르려는 모델을 끝까지 돌린다."""
    steps = iter(script)

    class Decoder(torch.nn.Module):
        config = SimpleNamespace(sparse_attention_config={})
        layers: list = []

        def forward(self, input_ids, past_key_values, **_kwargs):
            return SimpleNamespace(past_key_values=past_key_values, last_hidden_state=torch.zeros(1, 1, 1))

    class Head(torch.nn.Module):
        weight = torch.zeros(1)

        def forward(self, _hidden):
            logits = torch.zeros(1, 1, VOCAB)
            logits[..., next(steps)] = 10
            return logits

    model = SimpleNamespace(
        model=Decoder(), lm_head=Head(), config=SimpleNamespace(sparse_attention_config={"page_token_id": PAGE}),
    )
    tokenizer = SimpleNamespace(eos_token_id=EOS, decode=lambda *_a, **_k: "")
    out = UnlimitedOCRForCausalLM._uocr_generate(
        model, tokenizer, torch.tensor([0] + [PAGE] * pages), None, None, None,
        max_new_tokens=len(script), ngram_size=3, ngram_window=window,
    )
    return out["token_ids"]


@pytest.mark.parametrize("window", [5, 1024])
def test_ngram_history_restarts_on_every_page(window):
    """쪽마다 같은 머리말·서식은 반복 루프가 아니다. 한 쪽 안의 반복은 그대로 막는다."""
    pages = [PAGE, 5, 6, 7, 8] * 3
    assert _generate([*pages, EOS], pages=3, window=window) == pages
    loop = _generate([PAGE, 5, 6, 7, 5, 6, 7, EOS], pages=1, window=window)
    assert loop[:6] == [PAGE, 5, 6, 7, 5, 6] and loop[6] != 7


def test_ngram_history_is_bounded_by_the_window():
    far = [PAGE, 5, 6, 7, 8, 9, 10, 11, 5, 6, 7]
    assert _generate([*far, EOS], pages=1, window=5) == far
    assert _generate([*far, EOS], pages=1, window=1024)[10] != 7
