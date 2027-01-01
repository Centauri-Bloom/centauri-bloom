"""Llama-style Bloom decoder (Bloom 0.5).

RoPE, pre-norm RMSNorm, SwiGLU, no biases, tied input/output embeddings, and
grouped-query attention through torch scaled_dot_product_attention.

The GPT-2-style block in bloom.pretrain.model is unchanged. A config selects
this architecture with "arch": "llama".
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LlamaConfig:
    vocab_size: int = 16384
    context: int = 2048
    width: int = 1024
    heads: int = 16
    kv_heads: int = 4
    head_dim: int = 64
    ffn: int = 2816
    layers: int = 30
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    arch: str = "llama"

    def __post_init__(self):
        if self.arch != "llama":
            raise ValueError(f"LlamaConfig arch must be 'llama', got {self.arch!r}")
        if self.heads <= 0 or self.kv_heads <= 0 or self.heads % self.kv_heads:
            raise ValueError("heads must be a positive multiple of kv_heads")
        if self.heads * self.head_dim != self.width:
            raise ValueError("heads * head_dim must equal width")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        if min(self.vocab_size, self.context, self.width, self.ffn, self.layers) <= 0:
            raise ValueError("model dimensions must be positive")
        if self.rope_base <= 0:
            raise ValueError("rope_base must be positive")


def llama_param_count(cfg: LlamaConfig) -> int:
    """Unique parameters, with the tied embedding/head counted once."""
    w = cfg.width
    attn = w * (cfg.heads * cfg.head_dim) + 2 * w * (cfg.kv_heads * cfg.head_dim) + (cfg.heads * cfg.head_dim) * w
    mlp = 3 * w * cfg.ffn
    norms = 2 * w
    return cfg.vocab_size * w + cfg.layers * (attn + mlp + norms) + w


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def rope_cos_sin(seq, head_dim, base, device, dtype):
    """Cos/sin tables in the Llama half-rotation layout. Computed in float32."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x, cos, sin):
    """x: [batch, heads, time, head_dim]."""
    return x * cos + _rotate_half(x) * sin


class LlamaAttention(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.heads = cfg.heads
        self.kv_heads = cfg.kv_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.width, cfg.heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.width, cfg.kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.width, cfg.kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.heads * cfg.head_dim, cfg.width, bias=False)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, self.heads * self.head_dim)
        return self.o_proj(y)


class LlamaMLP(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.width, cfg.ffn, bias=False)
        self.up_proj = nn.Linear(cfg.width, cfg.ffn, bias=False)
        self.down_proj = nn.Linear(cfg.ffn, cfg.width, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaBlock(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.width, eps=cfg.norm_eps)
        self.attn = LlamaAttention(cfg)
        self.mlp_norm = nn.RMSNorm(cfg.width, eps=cfg.norm_eps)
        self.mlp = LlamaMLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class LlamaBloom(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(LlamaBlock(config) for _ in range(config.layers))
        self.norm = nn.RMSNorm(config.width, eps=config.norm_eps)
        self.head = nn.Linear(config.width, config.vocab_size, bias=False)
        self.head.weight = self.tokens.weight

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        n = tokens.shape[1]
        if not 1 <= n <= self.config.context:
            raise ValueError("sequence exceeds context")
        x = self.tokens(tokens)
        cos, sin = rope_cos_sin(n, self.config.head_dim, self.config.rope_base, x.device, x.dtype)
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.head(self.norm(x))


def init_llama(model: LlamaBloom, seed: int):
    """N(0, 0.02); residual output projections scaled by 1/sqrt(2 * layers)."""
    g = torch.Generator().manual_seed(seed)
    std = 0.02
    scale = std / math.sqrt(2 * model.config.layers)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.fill_(1.0)
            elif name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                p.copy_(torch.randn(p.shape, generator=g) * scale)
            else:
                p.copy_(torch.randn(p.shape, generator=g) * std)
    model.head.weight = model.tokens.weight
    return model
