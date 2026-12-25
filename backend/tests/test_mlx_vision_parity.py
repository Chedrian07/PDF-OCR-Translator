"""작은 SAM·CLIP·projector — 같은 무작위 가중치(fp32)를 넣은 MLX 비전 경로가 torch deepencoder와 같아야 한다.

1024(쪽 전체)와 640(타일 — 위치 임베딩을 다시 샘플링한다)을 함께 본다. 실가중치로 잰 상대오차는
두 크기 모두 3.4e-5 이하다. 비전 결함은 글자보다 표·그림 상자가 줄어드는 식으로 드러나 텍스트
비교만으로는 놓치기 쉽다(CLIP 활성함수 하나가 달라 1쪽의 블록이 19개에서 11개로 줄어든 적이 있다).
"""

from __future__ import annotations

import copy
import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from _mlx_gate import require_mlx

require_mlx()
torch = pytest.importorskip("torch")

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from addict import Dict  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from app.vendor.unlimited_ocr2 import deepencoder  # noqa: E402
from app.vendor.unlimited_ocr_mlx import vision  # noqa: E402
from app.vendor.unlimited_ocr_mlx.config import ModelConfig  # noqa: E402
from app.vendor.unlimited_ocr_mlx.model import Model, sanitize  # noqa: E402

DIM, SAM_WIDTH, LAYERS = 128, 64, 2
PARTS = ("sam_model", "vision_model", "projector")
MAX_ERROR = 2e-5


@pytest.fixture(scope="module")
def encoders():
    """같은 가중치를 든 (torch 인코더 셋, MLX 모델)."""
    clip = copy.deepcopy(deepencoder.vit_model_cfg)
    clip.num_layers = LAYERS
    reference = torch.nn.ModuleDict({
        "sam_model": deepencoder.ImageEncoderViT(
            depth=LAYERS, embed_dim=SAM_WIDTH, img_size=1024, mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), num_heads=2, patch_size=16,
            qkv_bias=True, use_rel_pos=True, global_attn_indexes=[1], window_size=14, out_chans=256,
        ),
        "vision_model": deepencoder.VitModel(cfg=clip, freeze_embed=False, freeze_pre_norm=False),
        "projector": deepencoder.MlpProjector(
            Dict(projector_type="linear", input_dim=2048, n_embed=DIM)
        ),
    }).eval()
    torch.manual_seed(5)
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if "pos_embed" in name or "rel_pos" in name or "position_embedding" in name:
                p.normal_(0, 0.1)
            elif p.ndim > 1:
                p.normal_(0, p[0].numel() ** -0.5)
            elif name.endswith(".weight"):  # LayerNorm 배율
                p.normal_(1, 0.1)
            else:
                p.normal_(0, 0.02)

    cfg = json.loads((Path(__file__).parent / "fixtures/unlimited2-config.json").read_text())
    cfg.update(
        vocab_size=64, hidden_size=DIM, intermediate_size=DIM, moe_intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
        projector_config=dict(projector_type="linear", input_dim=2048, n_embed=DIM),
        vision_config={"width": {
            "sam_vit_b": dict(width=SAM_WIDTH, layers=LAYERS, heads=2, global_attn_indexes=[1]),
            "clip-l-14-224": dict(layers=LAYERS),
        }},
    )
    model = Model(ModelConfig.from_dict(cfg))
    weights = sanitize(
        {f"model.{k}": mx.array(v.numpy()) for k, v in reference.state_dict().items()}, model.config
    )
    assert set(weights) == {k for k, _ in tree_flatten(model.parameters()) if k.startswith(PARTS)}
    model.load_weights(list(weights.items()), strict=False)  # 언어 모델은 쓰지 않는다
    return reference, model


def _error(encoders, size: int) -> float:
    """이미지 특징의 torch 대비 상대오차."""
    reference, model = encoders
    pixels = np.random.default_rng(size).uniform(-1, 1, (1, size, size, 3)).astype(np.float32)
    with torch.inference_mode():
        x = torch.from_numpy(pixels).permute(0, 3, 1, 2)
        sam = reference["sam_model"](x)
        clip = reference["vision_model"](x, sam)
        joined = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1)), dim=-1)
        want = reference["projector"](joined).numpy()
    got = np.array(model._encode(mx.array(pixels)))
    assert got.shape == want.shape == (1, (size // 64) ** 2, DIM)
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


@pytest.mark.parametrize("size", [1024, 640])
def test_image_features_match_torch(encoders, size):
    assert _error(encoders, size) <= MAX_ERROR


def test_a_wrong_activation_is_noticed(encoders, monkeypatch):
    """대조군 — mlx-vlm 0.7.4의 결함(PROVENANCE M1)을 넣으면 허용 오차를 크게 넘는다."""
    monkeypatch.setattr(vision.QuickGELU, "__call__", lambda self, x: nn.gelu(x))
    assert _error(encoders, 640) > 100 * MAX_ERROR
