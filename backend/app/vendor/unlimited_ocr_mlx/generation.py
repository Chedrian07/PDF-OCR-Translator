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
- no-repeat-ngram: n, 창 w는 v2 레퍼런스처럼 **생성 토큰만** 기준(ngram.NgramIndex)이고 이력은
  ``<PAGE>``마다 새로 시작한다(torch 루프와 같은 로컬 규칙) — 쪽마다 같은 머리말·서식은 루프가 아니다.
- 페이지 가드(``_uocr_page_count_guard``): 마커 수가 프롬프트 페이지 수보다 적으면 EOS를
  금지하고, 넘으면 EOS를 강제한다. 현재 페이지가 ``max_page_tokens``에 닿으면 다음
  ``<PAGE>``(마지막 페이지면 EOS)를 강제하고 그 페이지를 ``capped_pages``에 남긴 뒤 멈춘다
  — 잘린 페이지 뒤는 runner가 버리고 다시 돌리므로 레퍼런스와 달리 더 생성하지 않는다.
- ``on_token(id)``: 생성 토큰마다 순서대로(EOS 포함) 호출 — 스트리밍용.
- ``should_stop()``: 토큰마다 호출, True면 그 토큰까지 내고 멈춘다(취소·반복 감지).

파이프라이닝: 토큰 k의 값을 호스트로 읽기(``.item()``) 전에 토큰 k+1 그래프를 만들어
``mx.async_eval``로 띄운다 — GPU가 쉬지 않는다. 페이지 가드는 그래프 안에서 계산한다.
ngram 금지는 토큰 k를 읽은 직후에 정확히 알 수 있고 k+1은 아직 아무도 쓰지 않았으므로,
금지가 있는 드문 스텝만 같은 로짓에서 토큰을 다시 고른다(forward는 버리지 않는다).
멈출 때(EOS·stop) 버리는 계산은 최대 1스텝이고, 길이 상한에 닿는 스텝은 띄우지 않는다.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import mlx.core as mx

from .model import Model
from .ngram import NgramIndex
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
    # max_page_tokens에 닿아 끝을 강제한 페이지(청크 안 1부터) — 거기서 멈추므로 최대 하나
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


@mx.compile
def _pick(logits, markers, page_tokens, pages, page_cap, eos_token_id):
    """로짓 [1, V] → 다음 토큰 [1] — 페이지 가드를 적용한 그리디 선택."""
    if pages > 0:
        eos = mx.arange(logits.shape[-1]) == eos_token_id
        logits = mx.where(eos & (markers < pages), -mx.inf, logits)
    token = mx.argmax(logits, axis=-1).astype(mx.int32)
    if pages > 0:
        if page_cap > 0:
            boundary = mx.where(markers < pages, PAGE_TOKEN_ID, eos_token_id)
            token = mx.where(page_tokens >= page_cap, boundary, token)
        token = mx.where(markers > pages, eos_token_id, token)
    return token


@mx.compile
def _count(token, markers, page_tokens):
    """토큰 [1]을 낸 뒤의 (마커 수, 현재 페이지의 토큰 수)."""
    is_page = token[0] == PAGE_TOKEN_ID
    return markers + is_page, mx.where(is_page, 0, page_tokens + 1)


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

    ``max_page_tokens``는 페이지당 생성 토큰 상한(0이면 없음).
    스레드: 호출 스레드의 기본 스트림에서 돈다(전역 스트림을 만들지 않음). 모델 가중치는
    읽기 전용이지만 같은 모델로 동시 생성은 GPU를 나눠 쓸 뿐이라 호출자가 직렬화한다."""
    prompt_len = inputs.prompt_length
    result = GenerationResult(prompt_length=prompt_len)
    if prompt_len >= max_length:
        # torch fast_decode와 같이 생성 없이 반환 — 프롬프트만으로 상한 소진(잘림)
        result.finish_reason = FINISH_LENGTH
        return result

    lm = model.language_model
    pages = int((inputs.input_ids == PAGE_TOKEN_ID).sum())
    ngram = NgramIndex(no_repeat_ngram_size, ngram_window) if no_repeat_ngram_size > 0 else None
    tokens = result.token_ids
    finish = FINISH_LENGTH
    t0 = time.perf_counter()
    t_first = None
    cache = model.make_cache()
    try:
        for c in cache:
            c.prepare(inputs.input_ids)
        feats = model.encode_images(inputs.global_views, inputs.crops, inputs.spatial_crop)
        embeds = model.get_input_embeddings(inputs.input_ids, inputs.images_seq_mask, feats)
        logits = lm(None, inputs_embeds=embeds, cache=cache, last_only=True)[:, -1, :]
        del feats, embeds
        # 가드 상태는 그래프 안(다음 토큰 선택용)과 호스트(잘린 페이지 기록용)에 하나씩 둔다.
        counts = (mx.array(0, mx.int32), mx.array(0, mx.int32))
        markers = page_tokens = 0
        token = _pick(logits, *counts, pages, max_page_tokens, eos_token_id)
        mx.async_eval(token, [c.state for c in cache])
        while True:
            if should_stop is not None and should_stop():
                finish = FINISH_STOP
                break
            last = prompt_len + len(tokens) + 1 >= max_length
            if not last:
                counts = _count(token, *counts)
                logits = lm(token[None], cache=cache)[:, -1, :]
                following = _pick(logits, *counts, pages, max_page_tokens, eos_token_id)
                mx.async_eval(following, [c.state for c in cache])
            value = int(token.item())
            if t_first is None:
                t_first = time.perf_counter()
                mx.clear_cache()  # 비전·프리필 임시 버퍼를 돌려준다
            capped = 0 < max_page_tokens <= page_tokens and 0 < pages and markers <= pages
            if capped:
                result.capped_pages.append(max(1, markers))
            tokens.append(value)
            is_page = value == PAGE_TOKEN_ID
            markers, page_tokens = markers + is_page, 0 if is_page else page_tokens + 1
            if on_token is not None:
                on_token(value)
            if value == eos_token_id:
                finish = FINISH_EOS
                break
            if capped:
                finish = FINISH_STOP
                break
            if last:
                break
            token = following
            if ngram is not None:
                if is_page:
                    ngram.clear()
                else:
                    ngram.push(value)
                banned = ngram.banned()
                if banned:
                    logits[:, mx.array(banned)] = -mx.inf
                    token = _pick(logits, *counts, pages, max_page_tokens, eos_token_id)
    finally:
        cache.clear()
        c = None  # noqa: F841 — 반복 변수가 K/V 버퍼를 붙잡지 않게
        mx.synchronize()  # 버린 스텝이 끝나야 그 스텝이 읽던 K/V 버퍼까지 반환된다
        mx.clear_cache()
    t_end = time.perf_counter()
    result.finish_reason = finish
    result.prefill_seconds = (t_first or t_end) - t0
    result.decode_seconds = t_end - (t_first or t_end)
    return result
