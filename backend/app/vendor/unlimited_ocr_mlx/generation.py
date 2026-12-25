# Adapted from mlx-vlm 0.7.4 (MIT): mlx_vlm/generate/ar.py generate_step — mlx-lm식
# async_eval 파이프라이닝만 남긴 그리디 전용 루프. [local patch M2] 원샷 프리필,
# [local patch M3] ngram·콜백·총 길이 상한. 출처·패치 내역: PROVENANCE.md
# 모듈 이름은 generation — 패키지가 내보내는 generate 함수와 같은 이름의 하위 모듈이
# 임포트되면 패키지 속성이 모듈로 덮여 ``from ... import generate``가 모듈을 돌려준다.
"""그리디 생성 루프 — torch infer/infer_multi의 generate(...)·fast_decode 자리.

계약 (torch 경로와 같은 의미):
- 그리디 argmax, EOS(tokenizer eos=1)를 만나면 그 토큰까지 포함해 끝낸다(HF와 동일).
- ``max_length``는 프롬프트 + 생성 **총 길이** 상한(HF max_length). 상한에서 EOS 없이
  끊기면 ``finish_reason == "length"`` / ``hit_max_length`` — 출력이 잘린 것이다
  (엔진은 OutputLimitError로 올려 runner의 페이지 단위 복구를 태운다).
- no-repeat-ngram: n, 창 w는 v2 레퍼런스처럼 **생성 토큰만** 기준이고 이력은 ``<PAGE>``마다 새로
  시작한다(torch 루프와 같은 로컬 규칙) — 쪽마다 같은 머리말·서식은 루프가 아니다.
- ``max_page_tokens``: 한 페이지의 생성 토큰 상한(0 = 없음). 닿으면 다음 토큰을 ``<PAGE>``
  (남은 페이지가 있을 때)나 EOS로 강제하고 그 페이지를 ``capped_pages``에 남긴 뒤 멈춘다 —
  판정은 torch ``_uocr_page_count_guard``와 같고, 버려질 뒤 페이지는 더 생성하지 않는다.
- ``on_token(id)``: 생성 토큰마다 순서대로(EOS 포함) 호출 — 스트리밍용.
- ``should_stop()``: 토큰마다 호출, True면 그 토큰까지 내고 멈춘다(취소·반복 감지).

토큰마다 값을 호스트로 읽은 뒤 다음 스텝을 계산한다(동기식) — 멈출 때 버리는 계산은 없다.
길이 상한에 닿는 스텝은 돌리지 않는다.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import mlx.core as mx

from .model import Model
from .processing import OCRInputs

FINISH_EOS = "eos"
FINISH_LENGTH = "length"
FINISH_STOP = "stop"
PAGE_TOKEN_ID = 128827


@dataclass
class GenerationResult:
    # 생성 토큰 — EOS로 끝났으면 EOS 포함 (torch output_ids[0, P:]와 같은 내용)
    token_ids: list[int] = field(default_factory=list)
    prompt_length: int = 0
    finish_reason: str = FINISH_LENGTH  # "eos" | "length" | "stop"
    prefill_seconds: float = 0.0  # 비전 인코딩 + 프리필 + 첫 토큰까지 (TTFT)
    decode_seconds: float = 0.0  # 첫 토큰 이후 마지막 토큰까지
    # max_page_tokens에서 끝을 강제한 페이지(청크 안 1부터) — 거기서 멈추므로 최대 하나
    capped_pages: list[int] = field(default_factory=list)

    @property
    def hit_max_length(self) -> bool:
        """MAX_LENGTH(총 길이)에 닿아 EOS 없이 끊김 — 출력이 잘렸다."""
        return self.finish_reason == FINISH_LENGTH

    @property
    def stopped(self) -> bool:
        return self.finish_reason == FINISH_STOP

    @property
    def decode_tokens_per_s(self) -> float:
        n = len(self.token_ids)
        return (n - 1) / self.decode_seconds if n > 1 and self.decode_seconds > 0 else 0.0


def generate(
    model: Model,
    inputs: OCRInputs,
    *,
    max_length: int,
    eos_token_id: int = 1,
    no_repeat_ngram_size: int = 0,
    ngram_window: int = 0,
    max_page_tokens: int = 0,
    on_token: Callable[[int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> GenerationResult:
    """프롬프트 1개(멀티페이지 청크 또는 단일 이미지)를 끝까지 생성한다.

    스레드: 호출 스레드의 기본 스트림에서 돈다(전역 스트림을 만들지 않음). 모델 가중치는
    읽기 전용이지만 같은 모델로 동시 생성은 GPU를 나눠 쓸 뿐이라 호출자가 직렬화한다."""
    prompt_len = inputs.prompt_length
    result = GenerationResult(prompt_length=prompt_len)
    if prompt_len >= max_length:
        # torch fast_decode와 같이 생성 없이 반환 — 프롬프트만으로 상한 소진(잘림)
        result.finish_reason = FINISH_LENGTH
        return result

    lm = model.language_model
    cache = model.make_cache()
    for c in cache:
        c.prepare(inputs.input_ids)
    expected_pages = int((inputs.input_ids == PAGE_TOKEN_ID).sum())
    tokens = result.token_ids
    t0 = time.perf_counter()
    feats = model.encode_images(inputs.global_views, inputs.crops, inputs.spatial_crop)
    embeds = model.get_input_embeddings(inputs.input_ids, inputs.images_seq_mask, feats)
    logits = lm(None, inputs_embeds=embeds, cache=cache, last_only=True)[:, -1, :]
    del feats, embeds
    t_first = None
    finish = FINISH_LENGTH
    marker_count = page_len = 0
    try:
        while prompt_len + len(tokens) < max_length:
            if should_stop is not None and should_stop():
                finish = FINISH_STOP
                break
            n = no_repeat_ngram_size
            # 이력은 현재 쪽 안에서만 본다 — 쪽마다 같은 머리말·서식은 반복 루프가 아니다
            if n > 0 and page_len >= n:
                prefix = tuple(tokens[-(n-1):]) if n > 1 else ()
                start = len(tokens) - (min(page_len, ngram_window) if ngram_window > 0 else page_len)
                banned = {tokens[i+n-1] for i in range(start,len(tokens)-n+1)
                          if tuple(tokens[i:i+n-1]) == prefix}
                for token in banned:
                    logits[:,token] = -mx.inf
            if marker_count > expected_pages:
                token = eos_token_id
            elif expected_pages > 0 and 0 < max_page_tokens <= page_len:
                result.capped_pages.append(max(1, marker_count))
                token = PAGE_TOKEN_ID if marker_count < expected_pages else eos_token_id
            elif marker_count < expected_pages:
                logits[:,eos_token_id] = -mx.inf
                token = int(mx.argmax(logits,axis=-1).item())
            else:
                token = int(mx.argmax(logits,axis=-1).item())
            if t_first is None:
                t_first = time.perf_counter()
            tokens.append(token)
            if token == PAGE_TOKEN_ID:
                marker_count += 1
                page_len = 0
            else:
                page_len += 1
            if on_token is not None:
                on_token(token)
            if token == eos_token_id:
                finish = FINISH_EOS
                break
            if result.capped_pages:
                finish = FINISH_STOP
                break
            if prompt_len+len(tokens) >= max_length:
                break
            for c in cache:
                c.prepare([token])
            logits = lm(mx.array([[token]],dtype=mx.int32),cache=cache)[:, -1, :]
            mx.eval(logits)
            if len(tokens)%256 == 0:
                mx.clear_cache()
    finally:
        cache.clear()
        mx.clear_cache()
    t_end = time.perf_counter()
    result.finish_reason = finish
    result.prefill_seconds = (t_first or t_end) - t0
    result.decode_seconds = t_end - (t_first or t_end)
    return result
