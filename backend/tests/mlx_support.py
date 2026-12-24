"""MLX 검사 공용 — 실행 조건과 작은 모델 설정.

앱은 MLX를 Apple Silicon에서만 켠다(mlx_status). 모델 계산 자체는 `mlx[cpu]` 휠만 있으면
Linux에서도 돌아서, 그 환경에서는 검사를 건너뛰지 않는다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from app.vendor.unlimited_ocr_mlx import IMAGE_TOKEN_ID
from app.vendor.unlimited_ocr_mlx import mlx_status as product_mlx_status

_CHECKPOINT = json.loads(
    (Path(__file__).parent / "fixtures/unlimited2-config.json").read_text(encoding="utf-8")
)
# DASH/page2d 희소 어텐션 설정은 고정 체크포인트의 값 그대로다 — 마커 id도 실제 어휘의 것이다.
SPARSE_CONFIG = _CHECKPOINT["sparse_attention_config"]
VOCAB = _CHECKPOINT["vocab_size"]
PAGE_TOKEN_ID = SPARSE_CONFIG["page_token_id"]
assert SPARSE_CONFIG["image_token_id"] == IMAGE_TOKEN_ID

# 작은 MLX 모델: 어휘는 실제 크기(마커 id가 임베딩 범위 안), 나머지는 축소
TINY_CONFIG = {
    "model_type": "unlimited-ocr",
    "vocab_size": VOCAB,
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "n_shared_experts": 1,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 1,
    "topk_method": "greedy",
    "use_mla": False,
    "sliding_window_size": 8,
    "sparse_attention_config": SPARSE_CONFIG,
    "projector_config": {"projector_type": "linear", "input_dim": 256, "n_embed": 64},
    "vision_config": {
        "width": {
            "sam_vit_b": {
                "width": 32, "layers": 2, "heads": 2, "global_attn_indexes": [1],
                "downsample_channels": [64, 128],
            },
            "clip-l-14-224": {"width": 128, "layers": 1, "heads": 2, "image_size": 224, "patch_size": 14},
        }
    },
}


def mlx_status() -> tuple[bool, str]:
    """(검사 가능, 사유) — 앱에서 쓸 수 있거나, mlx CPU 휠이 설치된 Linux면 True."""
    ok, why = product_mlx_status()
    if ok or sys.platform != "linux":
        return ok, why
    try:
        import mlx.core as mx
    except ImportError:
        return False, why
    return True, f"mlx {mx.__version__} (CPU)"
