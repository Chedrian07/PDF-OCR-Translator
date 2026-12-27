"""작은 전체 모델의 그리디 토큰 — MLX generate()와 고정 torch _uocr_generate가 같아야 한다.

어텐션 한 층은 test_unlimited2_sparse.py가, 루프 규칙은 test_mlx_generate.py가 따로 본다.
여기서는 같은 무작위 가중치(2층·2헤드·MoE, fp32)를 두 구현에 넣고 페이지 좌표·라우팅·MoE·
ngram·페이지 가드를 한 번에 끝까지 돌린다. 실가중치 텍스트로는 라우팅의 작은 결함이 보이지
않는다(쪽당 CER 0.003 이하). 그중 top-16 창처럼 토큰을 바꾸지 않는 것은 어텐션 한 층의 대조만 잡는다.

torch 로짓의 1·2위 차이는 모든 대본에서 0.006 이상이라(측정) fp32 반올림으로는 뒤집히지 않는다.
의도한 차이 하나: MLX는 첫 페이지 토큰 상한에서 멈추고 torch는 계속 생성한다 — 거기까지만 비교한다.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from _mlx_gate import require_mlx

require_mlx()
torch = pytest.importorskip("torch")

import mlx.core as mx  # noqa: E402

from app.vendor.unlimited_ocr2 import modeling_unlimitedocr as torch_ocr  # noqa: E402
from app.vendor.unlimited_ocr2.configuration_deepseek_v2 import DeepseekV2Config  # noqa: E402
from app.vendor.unlimited_ocr2.modeling_deepseekv2 import DeepseekV2Model  # noqa: E402
from app.vendor.unlimited_ocr_mlx import sparse  # noqa: E402
from app.vendor.unlimited_ocr_mlx.config import TextConfig  # noqa: E402
from app.vendor.unlimited_ocr_mlx.generation import generate  # noqa: E402
from app.vendor.unlimited_ocr_mlx.language import LanguageModel  # noqa: E402
from app.vendor.unlimited_ocr_mlx.processing import OCRInputs  # noqa: E402

PAGE, IMAGE, EOS, VOCAB, DIM = 128827, 128815, 1, 129280, 128
WORDS = [EOS, PAGE, *range(2, 50)]  # 로짓이 열린 토큰 — 나머지는 0


class TorchText(torch_ocr.UnlimitedOCRModel):
    """비전 없는 v2 모델 — 페이지 좌표·후보 블록을 넘기는 forward는 원본 그대로 쓴다."""

    def __init__(self, config):
        DeepseekV2Model.__init__(self, config)


@pytest.fixture(scope="module")
def models():
    """같은 가중치를 든 (torch, MLX) 모델."""
    cfg = json.loads((Path(__file__).parent / "fixtures/unlimited2-config.json").read_text())
    cfg.update(
        vocab_size=VOCAB, hidden_size=DIM, intermediate_size=DIM, moe_intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=1,
    )
    cfg["sparse_attention_config"].update(dash_use_triton=False, sparse_index_dim=64)
    config = DeepseekV2Config(**copy.deepcopy(cfg))
    config._attn_implementation = "eager"
    torch.manual_seed(3)
    text = TorchText(config).eval()
    head = torch.nn.Linear(DIM, VOCAB, bias=False)
    with torch.no_grad():
        for name, p in text.named_parameters():
            if name.endswith(("proj.weight", "gate.weight")):
                p.normal_(0, 0.12)
            elif "embed" in name:
                p.normal_(0, 1)
            elif "head_cls" in name:
                p.normal_(0, 0.5)
        head.weight.zero_()
        head.weight[WORDS] = torch.randn(len(WORDS), DIM)
        head.weight[PAGE] *= 0.75  # 페이지가 너무 일찍 넘어가지 않게
    weights = {f"model.{k}": v for k, v in text.state_dict().items()} | {"lm_head.weight": head.weight}
    lm = LanguageModel(TextConfig.from_hf(cfg))
    weights = lm.sanitize({
        f"language_model.{k}": mx.array(v.detach().float().numpy())
        for k, v in weights.items() if ".indexer." not in k and "inv_freq" not in k
    })
    lm.load_weights([(k.removeprefix("language_model."), v) for k, v in weights.items()], strict=True)
    mx.eval(lm.parameters())
    return SimpleNamespace(model=text, lm_head=head, config=config), lm


@pytest.fixture
def effects(monkeypatch):
    """torch 쪽에서 실제로 선택을 바꾼 규칙 이름 — 대본이 규칙을 정말 지나갔는지 본다."""
    seen: set[str] = set()

    def spy(name, label):
        real = getattr(torch_ocr, name)

        def wrapped(logits, *args):
            before = int(torch.argmax(logits))
            logits = real(logits, *args)
            after = int(torch.argmax(logits))
            if after != before:
                seen.add(label(before, after))
            return logits

        monkeypatch.setattr(torch_ocr, name, wrapped)

    spy("_uocr_no_repeat_ngram", lambda _before, _after: "ngram")
    spy("_uocr_page_count_guard", lambda before, after: (
        "forced-eos" if after == EOS else "eos-ban" if before == EOS else "forced-page"
    ))
    return seen


def _mlx_model(lm):
    return SimpleNamespace(
        language_model=lm, make_cache=lm.make_cache, encode_images=lambda *_a: None,
        get_input_embeddings=lambda ids, *_a: lm.model.embed_tokens(mx.array(ids.astype(np.int32))[None]),
    )


# 이름: (쪽마다 이미지 토큰 수, 뒤 텍스트 수, ngram n, 창, 쪽 상한, 새 토큰 상한, 꼭 걸려야 하는 규칙)
CASES = {
    "long-decode": ([40, 86, 108], 19, 5, 1024, 0, 420, {"ngram", "forced-eos"}),
    "eos-ban": ([63, 35], 12, 5, 1024, 0, 420, {"ngram", "eos-ban", "forced-eos"}),
    "one-page": ([141], 2, 3, 64, 97, 420, {"ngram", "eos-ban", "forced-eos"}),
    "four-pages": ([58, 102, 127, 63], 14, 3, 64, 0, 200, {"ngram"}),
    "no-ngram": ([65, 91, 89], 6, 0, 0, 0, 100, set()),
    "real-page-size": ([273, 273], 28, 3, 64, 0, 200, {"ngram"}),
    "tiled-page": ([700], 3, 5, 1024, 0, 200, {"ngram"}),
    "cap-first-page": ([47, 86, 147, 48], 18, 3, 64, 40, 200, {"ngram", "forced-page"}),
    "cap-second-page": ([120, 145, 43, 117], 18, 3, 64, 97, 200, {"ngram", "forced-page"}),
    "cap-last-page": ([94, 135], 24, 3, 64, 40, 200, {"ngram", "forced-eos"}),
}


@pytest.mark.parametrize("case", CASES)
def test_greedy_tokens_match_the_torch_model(models, effects, monkeypatch, case):
    images, trailing, n, window, cap, new, expected = CASES[case]
    monkeypatch.setattr(sparse, "KV_STEP", 96)  # K/V 버퍼가 디코드 중에 자라게
    ids = np.array([0] + [t for count in images for t in [PAGE] + [IMAGE] * count] + [4] * trailing)
    limit = len(ids) + new
    torch_model, lm = models
    ref = torch_ocr.UnlimitedOCRForCausalLM._uocr_generate(
        torch_model, SimpleNamespace(eos_token_id=EOS, decode=lambda *_a, **_k: ""), torch.tensor(ids),
        None, None, None, max_length=limit, max_new_tokens=new, max_page_tokens=cap,
        ngram_size=n, ngram_window=window or 10**9,
    )
    # torch는 EOS를 목록에 넣지 않는다 — 상한 전에 끝났다면 EOS로 끝난 것이다
    want = ref["token_ids"] + [EOS] * (len(ref["token_ids"]) < new)
    got = generate(
        _mlx_model(lm),
        OCRInputs(
            input_ids=ids, images_seq_mask=ids == IMAGE, global_views=None, crops=None,
            images_spatial_crop=[[1, 1]], images=[],
        ),
        max_length=limit, no_repeat_ngram_size=n, ngram_window=window, max_page_tokens=cap,
    )
    assert got.capped_pages == ref["capped_pages"][:1]
    assert got.token_ids == (want[: len(got.token_ids)] if got.capped_pages else want)
    assert expected <= effects, effects
