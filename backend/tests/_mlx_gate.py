"""MLX 연산 테스트를 돌릴지 정하는 한 곳.

- 기본: 제품과 같은 ``mlx_status()``(Apple Silicon + mlx + Metal). 아니면 사유를 보이고 건너뛴다.
- ``OCR_MLX_CPU_TESTS=1``: mlx.core만 있으면 되고 기본 장치를 CPU로 바꾼다. 같은 파일이 Linux의
  ``mlx[cpu]`` 휠에서도 돈다(CI backend-mlx-cpu 잡). 명시적으로 켠 실행이므로 mlx가 없으면
  건너뛰지 않고 임포트 오류로 실패한다.
"""

from __future__ import annotations

import os

import pytest

from app.vendor.unlimited_ocr_mlx import mlx_status

CPU_RUN = os.environ.get("OCR_MLX_CPU_TESTS") == "1"

if CPU_RUN:
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    MLX_OK, MLX_WHY = True, f"mlx {mx.__version__} (CPU)"
else:
    MLX_OK, MLX_WHY = mlx_status()

needs_mlx = pytest.mark.skipif(not MLX_OK, reason=MLX_WHY)


def require_mlx() -> None:
    """모듈 맨 위에서 부른다 — 돌릴 수 없으면 모듈 전체를 건너뛴다."""
    if not MLX_OK:
        pytest.skip(MLX_WHY, allow_module_level=True)
