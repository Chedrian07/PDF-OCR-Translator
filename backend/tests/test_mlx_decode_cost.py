"""디코드 비용의 구조 검사 — 시계 없이 작은 무작위 모델로 "느려질 구조"를 잡는다.

v2 이전 때 디코더가 3~4배 느려지고 프로세스 메모리가 43GB까지 커졌는데 어떤 테스트도 몰랐다.
시간은 기기·부하에 흔들리므로 그래프 크기, 버퍼 풀, 버퍼 복사, 선행 실행 순서를 본다.
실제 속도는 여기서 보장하지 않는다. 상한 옆의 값은 mlx 0.32.3에서 잰 것이다.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from _mlx_gate import require_mlx

require_mlx()

import mlx.core as mx  # noqa: E402
from test_mlx_decoder import TableLM, TableModel, _inputs, _language_model  # noqa: E402

from app.vendor.unlimited_ocr_mlx.generation import generate  # noqa: E402
from app.vendor.unlimited_ocr_mlx.processing import OCRInputs  # noqa: E402

# 층·디코드 스텝당 그래프 노드 — 요약을 매 토큰 다시 만들거나 mx.compile이 빠진 스텝을 막는다.
# 지금 151(Metal 143), 컴파일을 끄면 266, v2 이전 직후의 디코더는 561.
MAX_NODES_PER_LAYER = 200
# 첫 토큰 뒤 MLX 버퍼 풀 — 토큰마다 크기가 다른 K/V를 새로 만들면 재사용되지 않는 버퍼가 쌓인다
# (실모델에서 풀 35GB·프로세스 43GB). 지금 2~3MB, 그 디코더는 328MB.
MAX_POOL_MB = 20
# 한 스텝이 더 잡는 메모리의 1쪽 → 8쪽 문맥 증가량 — 길이에 비례하는 K/V를 토큰마다 복사하는
# 구조를 막는다. 지금 0.02MB, history를 매 토큰 쓰면 2.0MB, 이어 붙이던 디코더는 4.0MB.
MAX_STEP_GROWTH_MB = 0.5


def _prompt(pages: int) -> np.ndarray:
    """_language_model의 작은 어휘(마커 199, 이미지 198) — 로짓이 작아 메모리 측정에 섞이지 않는다."""
    return np.array([0] + ([199] + [198] * 273) * pages)


class TinyModel(TableModel):
    """실제 디코더를 쓰는 작은 모델. ``observe(호출 번호, 입력, lm)``로 LM 호출을 감쌀 수 있다."""

    def __init__(self, layers: int, observe=None) -> None:
        lm = _language_model(num_hidden_layers=layers)
        mx.eval(lm.parameters())
        self.lm, self.calls = lm, 0

        def call(inputs, **kwargs):
            if inputs is None or observe is None:
                return lm(inputs, **kwargs)
            self.calls += 1
            return observe(self.calls, inputs, lambda token: lm(token, **kwargs))

        super().__init__(call)

    def make_cache(self):
        cache = self.lm.make_cache()
        self.cache = cache[0]
        return cache

    def get_input_embeddings(self, input_ids, *_args):
        return self.lm.model.embed_tokens(mx.array(input_ids.astype(np.int32))[None])


def _generate(model, new: int, pages: int = 2, on_token=None) -> None:
    ids = _prompt(pages)
    inputs = OCRInputs(
        input_ids=ids, images_seq_mask=ids == 198, global_views=None, crops=None,
        images_spatial_crop=[[1, 1]], images=[],
    )
    # EOS id를 어휘 밖에 두어 항상 new개를 낸다
    got = generate(model, inputs, max_length=len(ids) + new, eos_token_id=-1, on_token=on_token)
    assert len(got.token_ids) == new


def _step_nodes(layers: int, tmp_path) -> int:
    dot = tmp_path / "step.dot"
    nodes = []

    def observe(_call, token, forward):
        logits = forward(token)
        mx.export_to_dot(str(dot), logits)
        nodes.append(len(re.findall("shape=rectangle", dot.read_text())))
        return logits

    _generate(TinyModel(layers, observe), 6)
    return max(nodes)


def test_decode_step_graph_stays_small(tmp_path):
    per_layer = _step_nodes(3, tmp_path) - _step_nodes(2, tmp_path)
    assert 0 < per_layer <= MAX_NODES_PER_LAYER


needs_pool = pytest.mark.skipif(
    not mx.metal.is_available(), reason="CPU 전용 mlx 빌드의 버퍼 풀·최고 메모리 카운터는 확인하지 않았다",
)


@needs_pool
def test_decode_reuses_its_buffers():
    pool = []
    _generate(TinyModel(2), 400, on_token=lambda _token: pool.append(mx.get_cache_memory() / 1e6))
    assert 0 < max(pool[8:]) <= MAX_POOL_MB  # 0이면 카운터가 움직이지 않은 것이다


def _step_memory(pages: int) -> float:
    """디코드 한 스텝이 활성 메모리 위로 더 잡는 양의 중앙값(MB). 앞 스텝이 끝난 뒤에 재서
    선행 실행과 겹치지 않게 한다."""
    extra = []

    def observe(_call, token, forward):
        mx.synchronize()
        mx.reset_peak_memory()
        before = mx.get_active_memory()
        logits = forward(token)
        mx.eval(logits)
        extra.append((mx.get_peak_memory() - before) / 1e6)
        return logits

    _generate(TinyModel(2, observe), 40, pages)
    return float(np.median(extra))


@needs_pool
def test_step_memory_does_not_grow_with_the_context():
    short, long = _step_memory(1), _step_memory(8)
    assert short > 0 and long - short <= MAX_STEP_GROWTH_MB, (short, long)


@pytest.mark.skipif(mx.default_device() == mx.cpu, reason="CPU 스트림은 실행 중인 스텝이 있어도 복사하지 않는다")
def test_closing_a_block_updates_the_history_in_place():
    """블록이 찰 때 앞 스텝이 아직 GPU에서 돌고 있어도 history를 제자리에서 고친다 — 아니면 32토큰마다
    문맥 전체의 K/V를 복사한다. 앞 스텝을 일부러 늦추고 버퍼 주소를 비교한다."""
    close = 32 - len(_prompt(2)) % 32 + 1  # 이 번째 디코드 호출이 첫 블록을 닫는다
    noise = mx.random.normal((2048, 2048))
    mx.eval(noise)
    addresses = []

    def observe(call, token, forward):
        if call in (close - 3, close + 1):
            history = model.cache.history[0]
            addresses.append(np.asarray(history).__array_interface__["data"][0])
        if call == close - 1:
            slow = noise
            for _ in range(4):
                slow = mx.tanh(slow @ noise)
            token = token + (slow[0, 0] * 0).astype(token.dtype)
        return forward(token)

    model = TinyModel(2, observe)
    _generate(model, close + 3)
    assert addresses[0] == addresses[1]


def test_next_forward_starts_before_the_token_is_read(monkeypatch):
    """토큰 k의 값을 기다리거나 넘기기 전에 k+1의 forward를 띄운다 — 아니면 콜백·샘플링 동안 GPU가 논다."""
    new = 10
    lm = TableLM(np.random.default_rng(0).normal(0, 1, (3, 8, 8)).astype(np.float32))
    waits, delivered = [], []

    def record(owner, name):
        real = getattr(owner, name)

        def wrapped(*args, **kwargs):
            waits.append(lm.steps)
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapped)

    # 값을 기다리는 방식이면 무엇이든 — .item() 하나만 보면 비교문·tolist()로 기다리는 루프를 놓친다
    for name in ("item", "tolist", "__bool__", "__int__", "__float__", "__index__", "__array__"):
        if hasattr(mx.array, name):
            record(mx.array, name)
    record(mx, "eval")
    record(mx, "synchronize")
    generate(
        TableModel(lm), _inputs(3), max_length=7 + new, eos_token_id=-1,
        on_token=lambda _token: delivered.append(lm.steps),
    )
    expected = [min(k + 2, new) for k in range(new)]
    assert delivered == expected
    assert waits == [*expected, new]  # 토큰마다 한 번, 끝에서 한 번(남은 스텝 정리)
