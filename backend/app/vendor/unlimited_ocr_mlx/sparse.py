# Ported from baidu/Unlimited-OCR-2 (MIT, Copyright (c) 2026 Baidu; ../unlimited_ocr2/LICENSE),
# revision c14071b5. Decode and prefill structure after mlx-vlm's DASH port (MIT; LICENSE),
# commit a1d02377. 출처: PROVENANCE.md
"""Unlimited-OCR-2 SR-SWA inference, ported from the pinned Baidu DASH code.

Every query reads up to 12 routed remote blocks (32 tokens each, with a log-prior
bias) plus an unbiased 128-token local window. Routing scores head_cls block
summaries with a top-16 entmax; the main and router RoPE both use the trained page2d
coordinates. No CUDA/Triton dependency.

One request-owned SparseCache is shared by all layers. Prompt page metadata is built
once per request on the host; during decode the page coordinates advance in the graph
from the sampled token array, so a step never waits for the token value.

A query's remote blocks end at least 97 tokens before it, so an open block is never
routed. Decode therefore writes each token into a small ring that is the local window,
and only a completed block moves to the preallocated history buffer and gets a (cached)
summary. Per-token writes never touch a buffer whose size depends on the context.

The in-graph page state, the per-block summary cache and the gather-then-SDPA decode
follow mlx-vlm's DASH port (MIT, see PROVENANCE.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ENTMAX_BLOCKS = 16  # torch dash_topm — entmax가 보는 상위 블록 수
PREFILL_CHUNK = 1024  # 프리필 마스크·점수 임시 배열의 질의 수 상한
KV_STEP = 2048  # 완성 블록 버퍼의 증가 단위(블록 크기의 배수)


@dataclass
class StepContext:
    """forward 한 번의 공유 입력 — 12개 층과 본 어텐션·라우터가 같은 값을 쓴다."""

    rope: tuple[mx.array, mx.array]  # page2d_rope의 (cos, sin), 본 어텐션 헤드용
    index_rope: tuple[mx.array, mx.array]  # 라우터용 — 차원이 같으면 rope와 같은 배열
    candidates: mx.array  # [L, blocks] 라우터가 고를 수 있는 원격 블록
    position: mx.array | None = None  # 디코드 질의의 절대 위치(int32 스칼라), 프리필은 None
    window_mask: mx.array | None = None  # 지역 창 링의 가산 마스크 — 아직 안 쓴 칸이 -inf


class SparseCache:
    """요청 하나의 디코드 상태: K/V, 라우터 요약, 페이지 좌표.

    호출 순서는 ``prepare(토큰)`` → 층 forward다. 호스트는 길이(offset)만 알고
    페이지·오프셋·마커 수는 그래프 안의 스칼라다."""

    def __init__(self, config: dict, num_layers: int = 1, head_dim: int | None = None):
        self.config = config
        self.head_dim = head_dim or config["sparse_index_dim"]
        self.offset = 0  # prepare가 끝난 토큰 수
        self.window_size = config["sparse_block_size"] * config["sparse_local_block"]
        self.capacity = 0  # history의 토큰 자리 수 — 블록 크기의 배수
        # 층별 K‖V 행 [토큰, 헤드, 2D]: 완성된 블록, 그리고 최근 128토큰 링(칸 = 위치 % 128)
        self.history: list[mx.array | None] = [None] * num_layers
        self.window: list[mx.array | None] = [None] * num_layers
        # 아직 안 찬 블록의 라우터 키 [층, 블록 크기, d]와 완성된 블록의 요약 [층, 블록, d]
        self.open_keys: mx.array | None = None
        self.summaries: mx.array | None = None
        self.head_cls: list[mx.array | None] = [None] * num_layers
        self.position = self.page = self.token = self.markers = None
        self.page_counts: mx.array | None = None
        self.allowed: mx.array | None = None
        self.context: StepContext | None = None
        self.step = None  # 요청 전용 mx.compile 디코드 함수 (language.py)
        self._image_blocks: np.ndarray | None = None

    # ── mx.compile에 넘기는 배열 상태 ──

    @property
    def state(self) -> dict:
        """디코드 스텝이 갱신하는 배열."""
        return {
            "window": self.window, "open_keys": self.open_keys, "position": self.position,
            "page": self.page, "token": self.token, "markers": self.markers,
        }

    @property
    def tables(self) -> dict:
        """디코드 스텝이 읽기만 하는 배열."""
        return {
            "history": self.history, "summaries": self.summaries,
            "page_counts": self.page_counts, "allowed": self.allowed,
        }

    def update(self, arrays: dict) -> None:
        for name, value in arrays.items():
            setattr(self, name, value)

    # ── 스텝 준비 ──

    def prepare(self, tokens) -> None:
        """forward 직전 호출: 프롬프트 전체(호스트 ids) 또는 디코드 토큰 하나."""
        if self.offset == 0:
            self._start(np.asarray(tokens, dtype=np.int64).reshape(-1))
            return
        self.reserve()
        self.advance(tokens if isinstance(tokens, mx.array) else mx.array(tokens))

    def _start(self, ids: np.ndarray) -> None:
        """프롬프트의 페이지 메타데이터를 요청당 한 번 만든다."""
        block = self.config["sparse_block_size"]
        image = ids == self.config["image_token_id"]
        marker = ids == self.config["page_token_id"]
        if not image.any() or not marker.any():
            raise ValueError("Unlimited-OCR-2 requires <PAGE><image> prompt markers")
        cum = np.cumsum(marker)
        last_image = int(np.flatnonzero(image)[-1])
        prompt_pages = int(cum[last_image])
        # 마지막 이미지 뒤의 텍스트는 응답 쪽으로 센다 — 페이지가 0부터 다시 시작한다.
        in_images = np.arange(len(ids)) <= last_image
        pages = np.maximum(np.where(in_images, cum, cum - prompt_pages), 0)
        counts = np.zeros(prompt_pages + 1, dtype=np.int64)
        offsets = np.empty_like(pages)
        for i, page in enumerate(pages):
            offsets[i] = counts[page]
            counts[page] += 1

        # 페이지별로 그 페이지의 이미지 토큰이 든 블록. 마지막 행은 "페이지 없음"이다.
        self._image_blocks = np.zeros((prompt_pages + 1, -(-len(ids) // block)), dtype=bool)
        self._image_blocks[cum[image] - 1, np.flatnonzero(image) // block] = True
        self.offset = len(ids)
        self.capacity = self._image_blocks.shape[1] * block + KV_STEP
        self._build_allowed()

        self.page_counts = mx.array(np.bincount(pages[in_images], minlength=prompt_pages + 1), mx.int32)
        self.position = mx.array(len(ids) - 1, mx.int32)
        self.page = mx.array(int(pages[-1]), mx.int32)
        self.token = mx.array(int(offsets[-1]), mx.int32)
        self.markers = mx.array(int(cum[-1]) - prompt_pages, mx.int32)  # 응답 쪽 마커 수
        query_page = np.where(in_images, cum, cum - prompt_pages) - 1
        self.context = self._step_context(
            mx.array(offsets, mx.int32), mx.array(pages, mx.int32), mx.array(query_page, mx.int32),
            mx.arange(len(ids)),
        )

    def _step_context(self, token, page, query_page, positions) -> StepContext:
        """질의 [L]의 좌표·페이지·위치 → 층이 공유하는 입력."""
        sp = self.config
        rope = page2d_rope(token, page, self.head_dim, sp)
        index_dim = sp["sparse_index_dim"]
        index_rope = rope if index_dim == self.head_dim else page2d_rope(token, page, index_dim, sp)
        # 첫 마커 전이거나 프롬프트에 없는 페이지면 마지막 행(전부 허용)을 쓴다.
        last = self.allowed.shape[0] - 1
        allowed = self.allowed[mx.where((query_page >= 0) & (query_page < last), query_page, last)]
        remote = mx.arange(self.allowed.shape[1]) <= (
            positions[:, None] // sp["sparse_block_size"] - sp["sparse_local_block"]
        )
        candidates = remote & allowed
        # 허용 블록이 아직 전부 지역 창 안이면 모든 원격 블록이 후보다.
        candidates = mx.where(mx.any(candidates, axis=-1, keepdims=True), candidates, remote)
        return StepContext(rope, index_rope, candidates)

    def _build_allowed(self) -> None:
        """후보 표를 블록 용량에 맞춘다. 이미지 블록이 없는 행은 모든 블록을 허용한다."""
        blocks = self.capacity // self.config["sparse_block_size"]
        table = np.zeros((self._image_blocks.shape[0], blocks), dtype=bool)
        table[:, : self._image_blocks.shape[1]] = self._image_blocks
        table[~table.any(axis=-1)] = True
        self.allowed = mx.array(table)

    def reserve(self) -> None:
        """다음 토큰 한 개의 자리를 만든다 — 길이만 쓰므로 토큰 값을 기다리지 않는다."""
        if self.offset % self.config["sparse_block_size"] == 0:
            self._close_block()
        self.offset += 1

    def _close_block(self) -> None:
        """막 찬 블록을 history로 옮기고 요약을 한 번 계산한다(97스텝 뒤에야 라우팅된다)."""
        block = self.config["sparse_block_size"]
        start = self.offset - block
        # 실행 중인 스텝이 history를 붙잡고 있으면 MLX가 버퍼 전체를 복사한다. 32스텝에 한 번
        # 그 스텝이 끝나길 기다려 제자리 갱신을 보장한다.
        mx.synchronize()
        if self.offset > self.capacity:
            self._grow()
        slot = start % self.window_size
        for i, window in enumerate(self.window):
            self.history[i][start : self.offset] = window[slot : slot + block]
        head = mx.stack(self.head_cls)[:, None]
        self.summaries[:, start // block] = summarize_blocks(self.open_keys[:, None], head)[:, 0]

    def _grow(self) -> None:
        def grown(a: mx.array, axis: int, extra: int) -> mx.array:
            shape = list(a.shape)
            shape[axis] = extra
            return mx.concatenate((a, mx.zeros(shape, dtype=a.dtype)), axis=axis)

        for i in range(len(self.history)):
            # 층마다 평가해 옛 버퍼와 새 버퍼가 한꺼번에 겹치지 않게 한다.
            self.history[i] = grown(self.history[i], 0, KV_STEP)
            mx.eval(self.history[i])
        mx.clear_cache()  # 옛 버퍼는 더 커진 요청에 다시 쓰이지 않는다
        self.capacity += KV_STEP
        self.summaries = grown(self.summaries, 1, KV_STEP // self.config["sparse_block_size"])
        self._build_allowed()

    def advance(self, token: mx.array) -> None:
        """페이지 좌표를 한 토큰 전진시킨다 — token 값은 아직 계산 전이어도 된다."""
        if token.size != 1:
            raise ValueError("SparseCache supports one decode token per step")
        is_page = token.reshape(()) == self.config["page_token_id"]
        self.position = self.position + 1
        self.markers = self.markers + is_page
        self.page = mx.minimum(self.page + is_page, self.page_counts.shape[0] - 1)
        self.token = mx.where(is_page, self.page_counts[self.page], self.token + 1)
        self.context = self._step_context(
            self.token[None], self.page[None], self.markers[None] - 1, self.position[None]
        )
        self.context.position = self.position
        self.context.window_mask = mx.where(mx.arange(self.window_size) <= self.position, 0.0, -mx.inf)

    # ── 층별 저장 ──

    def store_prompt(self, layer: int, k: mx.array, v: mx.array, index_k: mx.array, head_cls: mx.array) -> mx.array:
        """프리필 K/V를 저장하고 완성된 블록의 요약 [블록, d]를 돌려준다."""
        block = self.config["sparse_block_size"]
        rows = kv_rows(k, v)
        length = rows.shape[0]
        self.history[layer] = mx.zeros((self.capacity, *rows.shape[1:]), rows.dtype)
        self.history[layer][:length] = rows
        self.window[layer] = mx.zeros((self.window_size, *rows.shape[1:]), rows.dtype)
        recent = mx.arange(max(0, length - self.window_size), length)
        self.window[layer][recent % self.window_size] = rows[recent]
        self.head_cls[layer] = head_cls
        if self.summaries is None:
            dim, layers = index_k.shape[-1], len(self.history)
            self.summaries = mx.zeros((layers, self.capacity // block, dim))
            self.open_keys = mx.zeros((layers, block, dim))
        done = length // block
        if done:
            self.summaries[layer, :done] = summarize_blocks(
                index_k[: done * block].reshape(done, block, -1), head_cls
            )
        # 프롬프트가 블록 경계에서 끝나면 그 블록을 담아 둔다 — reserve가 같은 요약을 다시 쓴다.
        tail = index_k[(length - 1) // block * block :]
        self.open_keys[layer, : tail.shape[0]] = tail
        return self.summaries[layer]

    def store_token(self, layer: int, k: mx.array, v: mx.array, index_k: mx.array) -> mx.array:
        """디코드 토큰을 링에 쓰고, 자기 자신을 포함한 지역 창 [128, 헤드, 2D]를 돌려준다."""
        at = self.context.position
        self.window[layer] = mx.slice_update(self.window[layer], kv_rows(k, v), at % self.window_size, axes=[0])
        self.open_keys[layer, at % self.config["sparse_block_size"]] = index_k[0]
        return self.window[layer]


def kv_rows(k: mx.array, v: mx.array) -> mx.array:
    """[1, 헤드, L, D] 두 개 → 토큰마다 연속인 행 [L, 헤드, 2D]."""
    return mx.concatenate((k, v), axis=-1)[0].transpose(1, 0, 2)


def page2d_rope(token: mx.array, page: mx.array, dim: int, sp: dict) -> tuple[mx.array, mx.array]:
    """page2d 좌표 [L] → cos [L, 1, dim/2]·rotate_half 부호를 곱한 sin [L, 2, dim/2] (fp32)."""
    pairs = sp["sparse_rope_page_pairs"]
    tokens = dim // 2 - pairs
    if sp.get("sparse_rope_page_mod", 0):
        page = page % sp["sparse_rope_page_mod"]
    token_freq = sp["sparse_rope_tok_theta"] ** (-mx.arange(tokens, dtype=mx.float32) / tokens)
    page_freq = sp["sparse_rope_page_theta"] ** (-mx.arange(pairs, dtype=mx.float32) / pairs)
    angle = mx.concatenate(
        (token[:, None].astype(mx.float32) * token_freq, page[:, None].astype(mx.float32) * page_freq),
        axis=-1,
    )[:, None]
    return mx.cos(angle), mx.sin(angle) * mx.array([[-1.0], [1.0]])


def apply_rope(x: mx.array, rope: tuple[mx.array, mx.array]) -> mx.array:
    """x*cos + rotate_half(x)*sin. x는 [..., L, D]이고 cos/sin은 x의 dtype으로 내려 쓴다."""
    halves = x.reshape(*x.shape[:-1], 2, -1)
    cos, sin = (a.astype(x.dtype) for a in rope)
    return (halves * cos + halves[..., ::-1, :] * sin).reshape(x.shape)


def entmax15(x: mx.array) -> mx.array:
    """마지막 축이 내림차순으로 정렬된 행의 1.5-entmax."""
    x = (x - x[..., :1]) / 2
    rho = mx.arange(1, x.shape[-1] + 1, dtype=mx.float32)
    mean = mx.cumsum(x, axis=-1) / rho
    mean_sq = mx.cumsum(x * x, axis=-1) / rho
    delta = (1 - rho * (mean_sq - mean * mean)) / rho
    taus = mean - mx.sqrt(mx.maximum(delta, 0))
    support = mx.sum(taus <= x, axis=-1, keepdims=True)
    tau = mx.take_along_axis(taus, mx.maximum(support - 1, 0).astype(mx.int32), axis=-1)
    return mx.maximum(x - tau, 0) ** 2


def summarize_blocks(keys: mx.array, head_cls: mx.array) -> mx.array:
    """완성된 블록 [..., 블록 크기, d]의 head_cls 어텐션 요약 [..., d] (fp32)."""
    score = mx.sum(keys * head_cls.astype(mx.float32)[..., None, :], axis=-1) / math.sqrt(keys.shape[-1])
    weights = mx.softmax(mx.clip(score, -1e4, 1e4), axis=-1)
    return mx.sum(weights[..., None] * keys, axis=-2)


class RouterNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = mx.zeros((dim,))
        self.eps = eps

    def __call__(self, x):
        # 레퍼런스의 nan_to_num은 유한한 은닉에서 항등이라 뺐다.
        y = x.astype(mx.float32)
        y = y * mx.rsqrt(mx.mean(y * y, axis=-1, keepdims=True) + self.eps)
        y = mx.clip(y, -1e4, 1e4)
        return mx.clip(y * (1 + self.weight.astype(mx.float32)), -1e4, 1e4).astype(
            x.dtype
        )


class Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.sparse_attention_config["sparse_index_dim"]
        self.q_proj = nn.Linear(config.hidden_size, d, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, d, bias=False)
        self.q_norm = RouterNorm(d, eps=config.rms_norm_eps)
        self.k_norm = RouterNorm(d, eps=config.rms_norm_eps)
        self.head_cls = mx.zeros((d,))

    def qk(self, x: mx.array, context: StepContext) -> tuple[mx.array, mx.array]:
        """은닉 [1, L, D] → 라우터 질의·키 [L, d] (fp32)."""
        # Upstream disables autocast for the router but retains checkpoint dtype.
        q = apply_rope(self.q_norm(self.q_proj(x[0])), context.index_rope)
        k = apply_rope(self.k_norm(self.k_proj(x[0])), context.index_rope)
        return q.astype(mx.float32), k.astype(mx.float32)


class SparseAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.sp = sp = config.sparse_attention_config
        self.layer_idx = layer_idx
        self.n_heads, self.n_kv_heads = (
            config.num_attention_heads,
            config.num_key_value_heads,
        )
        self.head_dim = config.head_dim
        self.local_window = sp["sparse_block_size"] * sp["sparse_local_block"]
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(
                self,
                name,
                nn.Linear(
                    config.hidden_size, config.hidden_size, bias=config.attention_bias
                ),
            )
        self.dash_router = Router(config)

    def __call__(self, x: mx.array, cache: SparseCache | None = None) -> mx.array:
        if cache is None or cache.context is None:
            raise ValueError("SR-SWA requires a prepared request cache")
        L, context = x.shape[1], cache.context

        def shape(a):
            return a.reshape(1, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = apply_rope(shape(self.q_proj(x)), context.rope)
        k = apply_rope(shape(self.k_proj(x)), context.rope)
        v = shape(self.v_proj(x))
        index_q, index_k = self.dash_router.qk(x, context)
        if context.position is None:
            summaries = cache.store_prompt(self.layer_idx, k, v, index_k, self.dash_router.head_cls)
            out = self._prefill(q, k, v, index_q, summaries, context)
        else:
            window = cache.store_token(self.layer_idx, k, v, index_k)
            history, summaries = cache.history[self.layer_idx], cache.summaries[self.layer_idx]
            out = self._decode(q, history, window, index_q, summaries, context)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(1, L, -1))

    def _route(self, index_q, summaries, candidates):
        """질의 [n, d]의 원격 블록 [n, 12]·바이어스·유효 여부."""
        sp, d = self.sp, index_q.shape[-1]
        score = mx.clip(index_q @ summaries.T / math.sqrt(d), -1e4, 1e4)
        scale = sp["dash_scale_per_layer"][self.layer_idx] / math.sqrt(d)
        score = mx.where(candidates, score * scale, -1e4)
        top = mx.argsort(-score, axis=-1)[:, :ENTMAX_BLOCKS]
        prior = entmax15(mx.take_along_axis(score, top, axis=-1))
        top, prior = top[:, : sp["dash_topk_blocks"]], prior[:, : sp["dash_topk_blocks"]]
        valid = mx.take_along_axis(candidates, top, axis=-1)
        logp = mx.log(mx.maximum(prior, sp["dash_floor_per_layer"][self.layer_idx]))
        mean = mx.sum(mx.where(valid, logp, 0), axis=-1, keepdims=True) / mx.maximum(
            mx.sum(valid, axis=-1, keepdims=True), 1
        )
        return top, (logp - mean) / sp["dash_sigma"], valid

    def _attend(self, q, k, v, mask):
        # 레퍼런스 디코드(_decode_attend)처럼 fp32로 계산하고 결과만 연산 dtype으로 내린다.
        return mx.fast.scaled_dot_product_attention(
            q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32),
            scale=1 / math.sqrt(self.head_dim), mask=mask,
        ).astype(q.dtype)

    def _prefill(self, q, k, v, index_q, summaries, context):
        """고른 블록(+바이어스)과 지역 창을 가산 마스크로 만들어 질의 청크마다 SDPA."""
        L, block = q.shape[2], self.sp["sparse_block_size"]
        blocks = summaries.shape[0]
        out = []
        for start in range(0, L, PREFILL_CHUNK):
            end = min(L, start + PREFILL_CHUNK)
            position, key = mx.arange(start, end), mx.arange(end)
            top, bias, valid = self._route(index_q[start:end], summaries, context.candidates[start:end])
            mask = mx.full((end - start, blocks), -mx.inf)
            mask = mx.put_along_axis(mask, top, mx.where(valid, bias, -mx.inf), axis=-1)[:, key // block]
            age = position[:, None] - key
            mask = mx.where(age >= self.local_window, mask, mx.where(age >= 0, 0.0, -mx.inf))
            out.append(self._attend(q[:, :, start:end], k[:, :, :end], v[:, :, :end], mask))
        return mx.concatenate(out, axis=2)

    def _decode(self, q, history, window, index_q, summaries, context):
        """고른 블록 12개와 지역 창 128토큰만 모아 SDPA — 비용이 문맥 길이와 무관하다."""
        block = self.sp["sparse_block_size"]
        top, bias, valid = self._route(index_q, summaries, context.candidates)
        remote = top[0, :, None] * block + mx.arange(block)
        # 지역 창과 겹치는 토큰은 지역 창에서 바이어스 없이 읽는다.
        readable = valid[0, :, None] & (remote <= context.position - self.local_window)
        mask = mx.where(readable, bias[0, :, None], -mx.inf).reshape(-1)
        rows = mx.concatenate((mx.take(history, remote.reshape(-1), axis=0), window), axis=0)
        k, v = mx.split(rows.transpose(1, 0, 2)[None], 2, axis=-1)
        return self._attend(q, k, v, mx.concatenate((mask, context.window_mask)))
