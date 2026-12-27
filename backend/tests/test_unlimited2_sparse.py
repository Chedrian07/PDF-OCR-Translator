"""Real arithmetic parity against pinned torch SR-SWA, including page changes."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from _mlx_gate import needs_mlx

PAGE = 128827
# 마커 전 텍스트, 페이지 전환, 프롬프트보다 하나 많은 마커를 지나며 블록 경계를 넘는다.
LATE_MARKERS = [42] * 40 + [PAGE] + [7] * 60 + [PAGE] + [9] * 50 + [PAGE] + [5] * 20


@needs_mlx
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize(
    "images,trailing,decoded",
    [
        ([273, 273], 3, [PAGE, 42, PAGE, 48]), ([273, 273], 26, LATE_MARKERS),
        ([273, 273], 27, LATE_MARKERS), ([273, 273], 28, LATE_MARKERS),
        # 타일 모드의 긴 한 쪽 — 후보 블록이 많아 entmax의 상위 16블록 창까지 쓴다
        ([1500], 3, [PAGE] + [42] * 40),
    ],
    ids=["markers-first", "length-31-mod-32", "length-0-mod-32", "length-1-mod-32", "tiled-page"],
)
def test_sparse_prefill_decode_and_document_isolation(images, trailing, decoded, heads):
    torch = pytest.importorskip("torch")
    import mlx.core as mx
    from transformers.cache_utils import DynamicCache
    from app.vendor.unlimited_ocr2.configuration_deepseek_v2 import DeepseekV2Config
    from app.vendor.unlimited_ocr2 import modeling_deepseekv2 as ref
    from app.vendor.unlimited_ocr2.modeling_unlimitedocr import _uocr_dash_decode_allow
    from app.vendor.unlimited_ocr_mlx.config import TextConfig
    from app.vendor.unlimited_ocr_mlx.sparse import SparseAttention, SparseCache

    cfg = json.loads(
        (Path(__file__).parent / "fixtures/unlimited2-config.json").read_text()
    )
    cfg.update(
        hidden_size=128 * heads,
        num_attention_heads=heads,
        num_key_value_heads=heads,
        num_hidden_layers=1,
        n_routed_experts=None,
    )
    cfg["sparse_attention_config"]["dash_use_triton"] = False
    config = DeepseekV2Config(**copy.deepcopy(cfg))
    torch.manual_seed(12)
    attention = ref._BaseAttn(config, 0).eval()
    if len(images) == 1:
        with torch.no_grad():  # 블록 점수를 비슷하게 만들어 entmax 지지 집합을 넓힌다
            attention.dash_router.q_norm.weight.fill_(-0.95)
    mlx_attention = SparseAttention(TextConfig.from_hf(cfg), 0)
    mlx_attention.load_weights(
        [
            (k, mx.array(v.detach().numpy()))
            for k, v in attention.state_dict().items()
            if not k.startswith("indexer.")
        ],
        strict=True,
    )
    decoder = SimpleNamespace(
        config=config, layers=[SimpleNamespace(self_attn=attention)]
    )
    state = ref.configure_dash_inference(decoder, True)
    prompt = [0] + [t for n in images for t in [PAGE] + [128815] * n] + [4] * trailing
    try:
        for _document in range(2):
            tcache = DynamicCache()
            mcache = SparseCache(cfg["sparse_attention_config"])
            with torch.no_grad():
                for ids in (prompt, *([token] for token in decoded)):
                    tokens = torch.tensor([ids])
                    x = torch.randn(1, len(ids), 128 * heads)
                    attention._sparse_source_input_ids = tokens
                    attention._dash_dec_allow = _uocr_dash_decode_allow(
                        attention.indexer, tokens, tcache
                    )
                    pos = torch.arange(
                        tcache.get_seq_length(), tcache.get_seq_length() + len(ids)
                    )[None]
                    want = attention(x, position_ids=pos, past_key_value=tcache)[
                        0
                    ].numpy()
                    mcache.prepare(ids)
                    actual = np.array(mlx_attention(mx.array(x.numpy()), cache=mcache))
                    np.testing.assert_allclose(actual, want, atol=1e-5, rtol=2e-4)
    finally:
        ref.configure_dash_inference(decoder, False, state=state)
