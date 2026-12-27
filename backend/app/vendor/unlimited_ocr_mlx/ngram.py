# Local module (not in mlx-vlm, which has no no-repeat-ngram) — [local patch M3] 일부.
# 출처·패치 내역: PROVENANCE.md
"""생성 루프(generation.py)의 no-repeat-ngram 색인.

의미론 = ``app.native_ops.banned_ngram_tokens_py(seq, n, w)``이고, ``seq``는 v2 레퍼런스
(``_uocr_no_repeat_ngram``)처럼 **생성 토큰만**이다: 마지막 ``w``개 안에서 현재 (n-1)-그램
접두어 다음에 왔던 토큰을 금지한다. 앱 기본값은 n=35, w=1024(멀티페이지)/128(단일).
생성 루프는 ``<PAGE>``를 낼 때마다 ``clear()``한다 — 쪽마다 같은 머리말·서식은 루프가 아니다.
"""

from __future__ import annotations


class NgramIndex:
    """생성 토큰만 보는 증분 no-repeat-ngram 색인 (호스트, 토큰당 사전 조회 한 번).

    토큰 k를 push한 직후의 ``banned()``가 토큰 k+1의 금지 집합이다 — 생성 루프가 전체 창을
    매 토큰 다시 훑지 않게 한다. ``window<=0``은 무제한 창."""

    def __init__(self, ngram_size: int, window: int):
        self.ngram_size = int(ngram_size)
        self.window = int(window)
        self._tokens: list[int] = []
        self._starts: dict[tuple[int, ...], list[int]] = {}  # (n-1)-그램 → 시작 위치

    def push(self, token: int) -> None:
        self._tokens.append(token)
        start = len(self._tokens) - self.ngram_size
        if start >= 0:
            self._starts.setdefault(tuple(self._tokens[start:-1]), []).append(start)

    def clear(self) -> None:
        self._tokens.clear()
        self._starts.clear()

    def banned(self) -> list[int]:
        n, length = self.ngram_size, len(self._tokens)
        if length < n:
            return []
        first = max(0, length - self.window) if self.window > 0 else 0
        starts = self._starts.get(tuple(self._tokens[length - n + 1 :]), ())
        return sorted({self._tokens[i + n - 1] for i in starts if i >= first})
