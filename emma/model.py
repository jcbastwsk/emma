"""
Llama model definition for sharded inference.

Minimal Llama implementation using MLX that supports:
- Loading a subset of layers (pipeline parallelism)
- KV cache for autoregressive generation
- Quantized weights (4-bit)
"""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass
class LlamaConfig:
    hidden_size: int = 8192
    intermediate_size: int = 28672
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    num_hidden_layers: int = 80
    rms_norm_eps: float = 1e-5
    vocab_size: int = 128256
    rope_theta: float = 500000.0
    max_position_embeddings: int = 131072
    head_dim: int = 128  # hidden_size // num_attention_heads
    # Quantization
    quant_bits: int = 4
    quant_group_size: int = 64


def make_linear(in_features: int, out_features: int, config: LlamaConfig) -> nn.Module:
    """Create a quantized or regular linear layer."""
    return nn.QuantizedLinear(
        in_features, out_features,
        bias=False,
        group_size=config.quant_group_size,
        bits=config.quant_bits,
    )


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float = 1e-5):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight, self.eps)


class RotaryEmbedding:
    def __init__(self, dims: int, theta: float = 500000.0):
        self.dims = dims
        self.theta = theta

    def __call__(self, x, offset: int = 0):
        # x shape: [B, n_heads, seq_len, head_dim]
        seq_len = x.shape[2]
        positions = mx.arange(offset, offset + seq_len)
        freqs = 1.0 / (self.theta ** (mx.arange(0, self.dims, 2).astype(mx.float32) / self.dims))
        angles = positions[:, None] * freqs[None, :]
        cos = mx.cos(angles)
        sin = mx.sin(angles)
        # Reshape for broadcasting: [1, 1, seq_len, dims//2]
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
        # Apply rotary embedding
        x1 = x[..., : self.dims // 2]
        x2 = x[..., self.dims // 2 : self.dims]
        rx1 = x1 * cos - x2 * sin
        rx2 = x1 * sin + x2 * cos
        if x.shape[-1] > self.dims:
            return mx.concatenate([rx1, rx2, x[..., self.dims :]], axis=-1)
        return mx.concatenate([rx1, rx2], axis=-1)


class Attention(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5

        self.q_proj = make_linear(config.hidden_size, self.num_heads * self.head_dim, config)
        self.k_proj = make_linear(config.hidden_size, self.num_kv_heads * self.head_dim, config)
        self.v_proj = make_linear(config.hidden_size, self.num_kv_heads * self.head_dim, config)
        self.o_proj = make_linear(self.num_heads * self.head_dim, config.hidden_size, config)
        self.rope = RotaryEmbedding(self.head_dim, config.rope_theta)

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape

        q = self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = 0
        if cache is not None and cache[0] is not None:
            offset = cache[0].shape[2]

        q = self.rope(q, offset)
        k = self.rope(k, offset)

        if cache is not None and cache[0] is not None:
            k = mx.concatenate([cache[0], k], axis=2)
            v = mx.concatenate([cache[1], v], axis=2)

        new_cache = (k, v)

        # GQA: repeat KV heads
        if self.num_kv_heads < self.num_heads:
            n_rep = self.num_heads // self.num_kv_heads
            k = mx.repeat(k, n_rep, axis=1)
            v = mx.repeat(v, n_rep, axis=1)

        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        if mask is not None:
            scores = scores + mask
        weights = mx.softmax(scores, axis=-1)
        out = (weights @ v).transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out), new_cache


class MLP(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.gate_proj = make_linear(config.hidden_size, config.intermediate_size, config)
        self.up_proj = make_linear(config.hidden_size, config.intermediate_size, config)
        self.down_proj = make_linear(config.intermediate_size, config.hidden_size, config)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def __call__(self, x, mask=None, cache=None):
        r, new_cache = self.self_attn(self.input_layernorm(x), mask, cache)
        h = x + r
        r = self.mlp(self.post_attention_layernorm(h))
        return h + r, new_cache


class LlamaShard(nn.Module):
    """A shard of the Llama model — a contiguous range of layers."""

    def __init__(self, config: LlamaConfig, layer_start: int, layer_end: int,
                 has_embed: bool = False, has_head: bool = False):
        super().__init__()
        self.config = config
        self.layer_start = layer_start
        self.layer_end = layer_end
        self.has_embed = has_embed
        self.has_head = has_head

        if has_embed:
            self.embed_tokens = nn.QuantizedEmbedding(
                config.vocab_size, config.hidden_size,
                group_size=config.quant_group_size, bits=config.quant_bits,
            )

        self.layers = [TransformerBlock(config) for _ in range(layer_end - layer_start)]

        if has_head:
            self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
            self.lm_head = nn.QuantizedLinear(
                config.hidden_size, config.vocab_size,
                bias=False,
                group_size=config.quant_group_size,
                bits=config.quant_bits,
            )

    def __call__(self, x, mask=None, cache=None):
        if cache is None:
            cache = [None] * len(self.layers)

        if self.has_embed:
            x = self.embed_tokens(x)

        new_cache = []
        for i, layer in enumerate(self.layers):
            x, c = layer(x, mask, cache[i])
            new_cache.append(c)

        if self.has_head:
            x = self.norm(x)
            x = self.lm_head(x)

        return x, new_cache


def load_shard_from_tensors(tensors: dict[str, mx.array], layer_start: int,
                             layer_end: int, has_embed: bool, has_head: bool) -> LlamaShard:
    """Create a LlamaShard and populate it from raw tensors."""
    config = LlamaConfig()
    shard = LlamaShard(config, layer_start, layer_end, has_embed, has_head)

    # Map tensors to model parameters
    weights = {}
    for key, value in tensors.items():
        # Remap layer indices to local shard indices
        if "model.layers." in key:
            layer_num = int(key.split("model.layers.")[1].split(".")[0])
            local_idx = layer_num - layer_start
            new_key = key.replace(f"model.layers.{layer_num}.", f"layers.{local_idx}.")
        elif key.startswith("model.embed_tokens."):
            new_key = key.replace("model.embed_tokens.", "embed_tokens.")
        elif key.startswith("model.norm."):
            new_key = key.replace("model.norm.", "norm.")
        elif key.startswith("lm_head."):
            new_key = key  # keep as-is
        else:
            continue

        weights[new_key] = value

    shard.load_weights(list(weights.items()))
    return shard
