"""MLX 디코더(sparse·language)와 생성 루프(generation) — 작은 무작위 모델·대본 로짓으로 검증.

torch와의 어텐션 산술 대조는 test_unlimited2_sparse.py다. 여기서는 증분 디코드가 전체
프리필과 같은지, 선행 실행(look-ahead) 루프가 v2 torch 레퍼런스의 ngram·페이지 가드와 같은
토큰을 내는지 본다. mlx(Apple Silicon)가 없으면 모듈 전체를 건너뛴다.
"""

from __future__ import annotations

import json
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from _mlx_gate import require_mlx

require_mlx()

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from app.vendor.unlimited_ocr_mlx import loader, sparse  # noqa: E402
from app.vendor.unlimited_ocr_mlx.config import TextConfig  # noqa: E402
from app.vendor.unlimited_ocr_mlx.generation import generate  # noqa: E402
from app.vendor.unlimited_ocr_mlx.language import LanguageModel  # noqa: E402
from app.vendor.unlimited_ocr_mlx.processing import OCRInputs  # noqa: E402

PAGE, IMAGE, EOS = 128827, 128815, 1
FIXTURE = json.loads((Path(__file__).parent / "fixtures/unlimited2-config.json").read_text())


def _language_model(**overrides) -> LanguageModel:
    cfg = json.loads(json.dumps(FIXTURE))
    cfg.update(
        vocab_size=200, hidden_size=128, intermediate_size=128, moe_intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=1,
    )
    cfg["sparse_attention_config"].update(sparse_index_dim=64, page_token_id=199, image_token_id=198)
    cfg.update(overrides)
    lm = LanguageModel(TextConfig.from_hf(cfg))
    mx.random.seed(7)
    lm.load_weights([
        (k, mx.random.normal(v.shape) * (1.0 if "embed" in k else 0.1)) for k, v in tree_flatten(lm.parameters())
    ])
    return lm


def _prefill(lm, ids, last_only=False):
    cache = lm.make_cache()
    cache[0].prepare(ids)
    embeds = lm.model.embed_tokens(mx.array(ids)[None])
    return np.array(lm(None, inputs_embeds=embeds, cache=cache, last_only=last_only)[0]), cache


@pytest.mark.parametrize("remainder", [31, 0, 1])
@pytest.mark.parametrize("leading_marker", [True, False])
def test_compiled_decode_matches_a_full_prefill(monkeypatch, remainder, leading_marker):
    """한 토큰씩 디코드한 로짓 == 프롬프트+응답을 한 번에 프리필한 로짓 (블록 경계·버퍼 증가 포함)."""
    monkeypatch.setattr(sparse, "KV_STEP", 64)
    lm = _language_model()
    rng = np.random.default_rng(remainder)
    prompt = [0] + ([199] + [198] * 70) * 2
    prompt += rng.integers(2, 190, (remainder - len(prompt)) % 32 + 32).tolist()
    answer = rng.integers(2, 190, 260).tolist()
    answer[0 if leading_marker else 90] = 199
    answer[170] = 199
    want, _ = _prefill(lm, prompt + answer)
    got, cache = _prefill(lm, prompt, last_only=True)
    assert len(got) == 1  # 프롬프트 전체 × 어휘 크기의 로짓을 만들지 않는다
    rows = [got[-1]]
    for token in answer:
        rows.append(np.array(lm(mx.array([[token]]), cache=cache)[0, -1]))
    np.testing.assert_allclose(np.stack(rows), want[len(prompt) - 1 :], atol=2e-5 * np.abs(want).max())
    assert cache[0].capacity == cache[0].history[0].shape[0] > len(prompt) + 96  # 버퍼가 실제로 자랐다


def test_prefill_chunks_do_not_change_the_result(monkeypatch):
    lm = _language_model()
    ids = [0] + ([199] + [198] * 70) * 3 + list(range(2, 40))
    want, _ = _prefill(lm, ids)
    monkeypatch.setattr(sparse, "PREFILL_CHUNK", 33)
    np.testing.assert_allclose(_prefill(lm, ids)[0], want, atol=2e-5 * np.abs(want).max())


def test_quantized_decoder_keeps_the_router_dense_and_still_decodes():
    lm = _language_model()

    class Holder:
        language_model = lm

    loader.quantize_decoder(Holder)
    attention = lm.layers[1].self_attn
    assert isinstance(attention.q_proj, nn.QuantizedLinear)
    assert type(attention.dash_router.q_proj) is nn.Linear
    assert type(attention.dash_router.k_proj) is nn.Linear
    ids = [0, 199] + [198] * 70 + [5, 6]
    want, _ = _prefill(lm, ids + [199, 9])
    _, cache = _prefill(lm, ids)
    for token, row in zip([199, 9], want[-2:]):
        got = np.array(lm(mx.array([[token]]), cache=cache)[0, -1])
        np.testing.assert_allclose(got, row, atol=2e-5 * np.abs(want).max())


def test_loading_caps_the_buffer_pool(monkeypatch, tmp_path):
    """상한이 없으면 크기가 매번 다른 버퍼가 재사용되지 않고 수십 GB까지 쌓인다."""
    monkeypatch.setattr(loader, "build_model", lambda *_a, **_k: (SimpleNamespace(parameters=dict), None))
    monkeypatch.setattr(loader, "load_tokenizer", lambda _path: None)
    before = mx.set_cache_limit(0)
    try:
        loader.load("model", model_path=tmp_path)
    finally:
        limit = mx.set_cache_limit(before)
    assert 0 < limit <= 2 * 10**9


# ── 생성 루프: torch 레퍼런스의 ngram·페이지 가드와 대조 ─────────────────


class TableLM:
    """직전 토큰과 스텝 번호로 정해지는 로짓. 디코드 입력은 지연 배열 그대로 쓴다."""

    def __init__(self, table: np.ndarray) -> None:
        self.table = mx.array(table)  # [주기, 작은 어휘, 작은 어휘]
        self.small = [EOS, PAGE, *range(2, table.shape[-1])]
        self.steps = 0

    def row(self, step: int, previous: int) -> np.ndarray:
        out = np.full(PAGE + 1, -100.0, dtype=np.float32)
        out[self.small] = np.array(self.table[step % self.table.shape[0], previous % self.table.shape[1]])
        return out

    def __call__(self, inputs, inputs_embeds=None, cache=None, last_only=False):
        assert inputs is not None or last_only  # 프리필은 마지막 위치의 로짓만 달라고 한다
        step, self.steps = (0, 1) if inputs is None else (self.steps, self.steps + 1)
        previous = mx.array(0) if inputs is None else inputs[0, 0] % self.table.shape[1]
        logits = mx.full((PAGE + 1,), -100.0)
        logits[mx.array(self.small)] = self.table[step % self.table.shape[0], previous]
        return logits[None, None]


class TableModel:
    def __init__(self, lm) -> None:
        self.language_model = lm

    def make_cache(self):
        return []

    def encode_images(self, *_args):
        return mx.zeros((1, 4))

    def get_input_embeddings(self, input_ids, *_args):
        return mx.zeros((1, len(input_ids), 4))


def _inputs(pages: int) -> OCRInputs:
    ids = np.asarray([0] + [PAGE, IMAGE] * pages, dtype=np.int64)
    return OCRInputs(
        input_ids=ids, images_seq_mask=ids == IMAGE, global_views=np.zeros((1, 4, 4, 3), np.float32),
        crops=None, images_spatial_crop=[[1, 1]], images=[],
    )


def _reference(lm: TableLM, pages: int, limit: int, n: int, window: int, page_cap: int):
    """modeling_unlimitedocr._uocr_generate의 순서 그대로: ngram → 페이지 가드 → argmax.
    MLX처럼 첫 페이지 토큰 상한에서 멈춘다(레퍼런스는 계속 생성한다)."""
    torch = pytest.importorskip("torch")
    from app.vendor.unlimited_ocr2.modeling_unlimitedocr import (
        _uocr_no_repeat_ngram,
        _uocr_page_count_guard,
    )

    generated: list[int] = []
    state = {"scanned": 0, "marker_cum": 0, "page_len": 0}
    bans = 0
    while len(generated) < limit:
        raw = torch.from_numpy(lm.row(len(generated), generated[-1] if generated else 0))
        page = generated[len(generated) - _page_length(generated):]  # 이력은 쪽마다 새로 시작한다
        logits = _uocr_no_repeat_ngram(raw.clone(), page, n, window, set())
        bans += int((logits != raw).any())
        # 강제할 <PAGE>가 ngram에 금지돼 있으면 레퍼런스는 전부 -inf라 0번을 낸다. MLX는
        # 경계를 그대로 강제하므로(의도한 차이) 여기서도 금지를 되돌린다.
        logits[PAGE] = raw[PAGE] if 0 < page_cap <= _page_length(generated) else logits[PAGE]
        logits = _uocr_page_count_guard(logits, generated, pages, PAGE, EOS, page_cap, state)
        generated.append(int(torch.argmax(logits)))
        if generated[-1] == EOS or state.get("capped_pages"):
            break
    return generated, state.get("capped_pages", []), bans


def _page_length(tokens: list[int]) -> int:
    return tokens[::-1].index(PAGE) if PAGE in tokens else len(tokens)


@pytest.mark.parametrize("seed", range(12))
def test_lookahead_loop_matches_the_torch_ngram_and_page_guard(seed):
    rng = np.random.default_rng(seed)
    small, pages = int(rng.integers(4, 9)), int(rng.integers(1, 4))
    n, window = [(2, 8), (3, 20), (3, 0), (4, 64)][seed % 4]
    page_cap = [0, 7, 15][seed % 3]
    table = rng.normal(0, 1, (int(rng.integers(1, 4)), small, small)).astype(np.float32)
    table[..., 1] -= 1.5  # <PAGE>가 너무 자주 나오지 않게
    limit = 120
    want, capped, bans = _reference(TableLM(table), pages, limit, n, window or 10**9, page_cap)
    seen: list[int] = []
    got = generate(
        TableModel(TableLM(table)), _inputs(pages), max_length=1 + 2 * pages + limit,
        no_repeat_ngram_size=n, ngram_window=window, max_page_tokens=page_cap, on_token=seen.append,
    )
    assert got.token_ids == want == seen
    assert got.capped_pages == capped
    assert got.finish_reason == ("eos" if want[-1] == EOS else "stop" if capped else "length")
    assert bans or capped  # 금지나 상한이 실제로 걸리는 대본이다


def test_repetition_is_broken_without_an_extra_forward():
    """같은 토큰만 고르는 모델: n-1개 뒤부터 금지가 걸리고, forward는 토큰당 한 번이다."""
    table = np.zeros((1, 6, 6), dtype=np.float32)
    table[..., 2:] = [4, 3, 2, 1]
    lm = TableLM(table)
    got = generate(TableModel(lm), _inputs(1), max_length=3 + 12, no_repeat_ngram_size=5, ngram_window=100)
    assert got.token_ids == [2, 2, 2, 2, 2, 3, 2, 2, 2, 2, 4, 2]
    assert lm.steps == 12


@pytest.mark.parametrize("pages,boundary,finish", [(2, PAGE, "stop"), (0, None, "length")])
def test_page_cap_forces_the_boundary_and_stops(pages, boundary, finish):
    """잘린 페이지 뒤는 어차피 버려진다 — 강제한 경계까지만 내고, 스텝은 최대 하나 버린다."""
    table = np.zeros((1, 6, 6), dtype=np.float32)
    table[..., 2] = 5  # 마커도 EOS도 스스로 내지 않는다
    lm = TableLM(table)
    got = generate(TableModel(lm), _inputs(pages), max_length=1 + 2 * pages + 9, max_page_tokens=4)
    assert got.token_ids == ([2] * 4 + [boundary] if pages else [2] * 9)
    assert got.capped_pages == ([1] if pages else [])  # 첫 마커 전 텍스트도 1쪽으로 센다
    assert got.finish_reason == finish and lm.steps <= len(got.token_ids) + 1


def test_marker_beyond_the_prompt_pages_forces_eos():
    table = np.zeros((1, 6, 6), dtype=np.float32)
    table[..., 1] = 5
    got = generate(TableModel(TableLM(table)), _inputs(2), max_length=100)
    assert got.token_ids == [PAGE] * 3 + [EOS] and got.capped_pages == []


@pytest.mark.parametrize("stop_after", [0, 1, 5])
def test_stop_discards_at_most_one_computed_step(stop_after):
    lm = TableLM(np.random.default_rng(1).normal(0, 1, (3, 8, 8)).astype(np.float32))
    seen: list[int] = []
    got = generate(
        TableModel(lm), _inputs(3), max_length=100,
        on_token=seen.append, should_stop=lambda: len(seen) >= stop_after,
    )
    assert got.token_ids == seen and len(seen) == stop_after and got.stopped
    assert lm.steps <= stop_after + 1


def test_generation_releases_the_request_state(monkeypatch):
    """컴파일한 스텝과 K/V 버퍼는 요청이 소유한다 — 순환 참조 없이 바로 해제된다."""
    lm = _language_model(vocab_size=PAGE + 1)
    lm.config.sparse_attention_config.update(page_token_id=PAGE, image_token_id=IMAGE)
    states = []
    make_cache = lm.make_cache

    class Model(TableModel):
        def make_cache(self):
            cache = make_cache()
            states.append(weakref.ref(cache[0]))
            return cache

        def get_input_embeddings(self, input_ids, *_args):
            return lm.model.embed_tokens(mx.array(input_ids.astype(np.int32))[None])

    got = generate(Model(lm), _inputs(2), max_length=60)
    assert len(got.token_ids) == 55
    assert states[0]() is None
