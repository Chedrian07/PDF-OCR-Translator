"""MLX 생성 루프의 no-repeat-ngram 색인 — 앱 레퍼런스(native_ops.banned_ngram_tokens_py) 패리티.

색인은 순수 파이썬이라 mlx 없이도 돈다.
"""

from __future__ import annotations

import random

import pytest

from app.native_ops import banned_ngram_tokens_py as reference
from app.vendor.unlimited_ocr_mlx.ngram import NgramIndex

UNBOUNDED = 10**9  # window<=0 ↔ 무제한 창 (HF no_repeat_ngram_size)


def _ref(seq, n, w):
    return reference(seq, n, w if w and w > 0 else UNBOUNDED)


EDGE_CASES = [
    ([], 3, 10),
    ([1, 2], 3, 10),  # L < n
    ([1, 2, 3], 3, 10),  # L == n, 반복 없음
    ([1, 2, 1, 2], 3, 10),  # 접두어 (1,2) 다음 1 금지
    ([1, 2, 3, 1, 2, 4, 1, 2], 3, 100),  # 3·4 둘 다 금지
    ([5] * 40, 1, 8),  # n=1: 창 안 전 토큰 금지
    (list(range(10)) * 3, 2, 7),
    ([1, 2, 3, 9, 9, 1, 2], 3, 100),
    ([1, 2, 3] + [9] * 50 + [1, 2], 3, 4),  # 창 밖이면 금지 안 함
    ([7] * 35, 35, 1024),  # L == n
    ([7] * 36, 35, 1024),  # 첫 금지 발생
    ([7] * 100, 35, 34),  # w < n → 없음
    ([7] * 100, 35, 35),  # w == n → 1개 후보
    ([7] * 100, 35, 36),
    ([3, 4] * 600, 35, 1024),  # L > w (창 슬라이드)
    ([3, 4] * 600, 35, 128),  # 단일 모드 창
    ([3, 4] * 20, 3, 0),  # 무제한 창
    (list(range(64)) * 2, 35, None),
]


@pytest.mark.parametrize("seq,n,w", EDGE_CASES)
def test_edge_cases_match_reference(seq, n, w):
    index = NgramIndex(n, w or 0)
    for token in seq:
        index.push(token)
    assert index.banned() == _ref(seq, n, w)


def _low_entropy_seq(rng: random.Random, length: int, vocab: int) -> list[int]:
    base = [rng.randrange(vocab) for _ in range(rng.randint(1, 40))]
    return [base[i % len(base)] if rng.random() < 0.9 else rng.randrange(vocab) for i in range(length)]


def test_index_matches_reference_every_step():
    """push한 토큰만 본다 — 토큰마다 레퍼런스와 같은 금지 집합."""
    rng = random.Random(11)
    bans = 0
    for _ in range(60):
        n, w = rng.choice([1, 2, 3, 5, 35]), rng.choice([0, 1, 8, 35, 128, 1024])
        seq = _low_entropy_seq(rng, 600, rng.choice([5, 50, 129280]))
        index = NgramIndex(n, w)
        for k, token in enumerate(seq):
            index.push(token)
            got = index.banned()
            assert got == _ref(seq[: k + 1], n, w), (n, w, k)
            bans += bool(got)
    assert bans > 1000
