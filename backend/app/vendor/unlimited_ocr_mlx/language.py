# Vendored from mlx-vlm 0.7.4 (MIT): mlx_vlm/models/deepseekocr/language.py
# (MoEGate·DeepseekV2MoE·디코더) + mlx_vlm/models/mlp.py (DeepseekMLP). 어텐션과 캐시는
# sparse.py에 있다. MLA·YaRN 분기는 이 모델이 쓰지 않아 뺐다(config가 거부). MoE 라우팅과 가중합은 v2 torch 레퍼런스처럼 fp32다.
# 출처·패치 내역: PROVENANCE.md
"""DeepseekV2 MoE 디코더 (Unlimited-OCR: 12층, MHA 10헤드, 64 routed top-6 + shared 2)."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .sparse import SparseAttention, SparseCache
from .config import TextConfig
from .switch_layers import SwitchGLU, swiglu


class DeepseekV2MLP(nn.Module):
    def __init__(self, config: TextConfig, hidden_size: int | None = None, intermediate_size: int | None = None):
        super().__init__()
        self.hidden_size = config.hidden_size if hidden_size is None else hidden_size
        self.intermediate_size = (
            config.intermediate_size if intermediate_size is None else intermediate_size
        )
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class MoEGate(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = mx.zeros((self.n_routed_experts, config.hidden_size))

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        # v2 torch 레퍼런스처럼 fp32 로짓·softmax. loader가 게이트 가중치를 fp32로 올려 두므로
        # 아래 가중치 캐스트는 실모델에서 아무 일도 하지 않는다.
        gates = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        scores = mx.softmax(gates, axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(scores, kth=-k, axis=-1)[..., -k:]
        weights = mx.take_along_axis(scores, inds, axis=-1)
        if k > 1 and self.norm_topk_prob:
            # torch MoEGate의 norm_topk_prob 분기 (이 체크포인트는 False — 미사용)
            denominator = weights.sum(axis=-1, keepdims=True) + 1e-20
            weights = weights / denominator * self.routed_scaling_factor
        else:
            weights = weights * self.routed_scaling_factor
        return inds, weights


class DeepseekV2MoE(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.num_experts_per_tok = config.num_experts_per_tok
        self.switch_mlp = SwitchGLU(
            config.hidden_size, config.moe_intermediate_size, config.n_routed_experts
        )
        self.gate = MoEGate(config)
        self.has_shared = config.n_shared_experts is not None
        if self.has_shared:
            self.shared_experts = DeepseekV2MLP(
                config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
            )

    def __call__(self, x: mx.array) -> mx.array:
        inds, scores = self.gate(x)
        y = self.switch_mlp(x, inds)  # [B, L, K, D] (x.dtype)
        y = (y.astype(mx.float32) * scores[..., None]).sum(axis=-2).astype(x.dtype)
        if self.has_shared:
            y = y + self.shared_experts(x)
        return y


class DeepseekV2DecoderLayer(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = SparseAttention(config, layer_idx)
        self.mlp = (
            DeepseekV2MoE(config)
            if (
                config.n_routed_experts is not None
                and layer_idx >= config.first_k_dense_replace
                and layer_idx % config.moe_layer_freq == 0
            )
            else DeepseekV2MLP(config)
        )
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, x: mx.array, cache: SparseCache | None = None) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class DeepseekV2Model(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [DeepseekV2DecoderLayer(config, idx) for idx in range(config.num_hidden_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        inputs: mx.array | None,
        inputs_embeds: mx.array | None = None,
        cache: SparseCache | None = None,
    ) -> mx.array:
        h = self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        for layer in self.layers:
            h = layer(h, cache)
        return self.norm(h)


class LanguageModel(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.model = DeepseekV2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array | None,
        inputs_embeds: mx.array | None = None,
        cache: list[SparseCache] | None = None,
        last_only: bool = False,
    ) -> mx.array:
        """프리필은 prepare(ids)를 마친 cache와 inputs_embeds로, 디코드는 토큰 [1, 1]로 부른다.

        디코드 inputs는 아직 계산되지 않은 배열이어도 된다 — 값을 호스트로 읽지 않는다."""
        if not cache:
            raise ValueError("SR-SWA requires a prepared request cache")
        state = cache[0]
        if inputs_embeds is None:
            state.reserve()
            if state.step is None:
                # 모양이 고정된 스텝 전체를 컴파일한다. 함수는 요청이 소유한다: 가중치를
                # 상수로 잡으므로 모델보다 오래 살면 안 되고, 추적은 버퍼가 커질 때만 다시 한다.
                state.step = mx.compile(self._decode_step)
            logits, arrays = state.step(inputs, state.state, state.tables)
            state.update(arrays)
            return logits
        h = self.model(None, inputs_embeds=inputs_embeds, cache=state)
        if last_only:
            # torch vendor patch P21과 같은 이유: 생성은 마지막 위치 로짓만 쓴다 —
            # 프리필에서 (길이 × vocab) 로짓을 실체화하지 않는다.
            h = h[:, -1:, :]
        return self.lm_head(h)

    def _decode_step(self, token: mx.array, arrays: dict, tables: dict) -> tuple[mx.array, dict]:
        """토큰 하나의 순수 함수 forward — 배열 상태를 받아 로짓과 새 상태를 돌려준다."""
        state = SparseCache(self.config.sparse_attention_config, len(self.layers), self.config.head_dim)
        state.update({**arrays, **tables})
        state.advance(token)
        return self.lm_head(self.model(token, cache=state)), state.state

    def make_cache(self) -> list[SparseCache]:
        """요청 상태 하나 — 모든 층이 공유한다."""
        return [SparseCache(self.config.sparse_attention_config, len(self.layers), self.config.head_dim)]

    @property
    def layers(self):
        return self.model.layers

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        return stack_experts(weights, self.config)


def stack_experts(weights: dict[str, mx.array], config: TextConfig) -> dict[str, mx.array]:
    """전문가별 gate/up/down 가중치(E개)를 switch_mlp 스택 [E, out, in]으로 묶는다.

    키는 매핑 후 이름(language_model.model.layers.*) 기준 — model.sanitize가 부른다."""
    prefix_root = "language_model.model.layers"
    for layer_idx in range(config.num_hidden_layers):
        prefix = f"{prefix_root}.{layer_idx}"
        for name in ("gate_proj", "down_proj", "up_proj"):
            first = f"{prefix}.mlp.experts.0.{name}.weight"
            if first in weights:
                to_join = [
                    weights.pop(f"{prefix}.mlp.experts.{e}.{name}.weight")
                    for e in range(config.n_routed_experts)
                ]
                weights[f"{prefix}.mlp.switch_mlp.{name}.weight"] = mx.stack(to_join)
    return weights
