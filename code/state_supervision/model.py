"""Decoder-only Transformer with rotary position embeddings and tied weights."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .format import EOS, PAD, TOKENS


@dataclass
class ModelConfig:
    width: int = 256
    layers: int = 6
    heads: int = 4
    context: int = 128
    ff_multiplier: int = 4
    vocab_size: int = len(TOKENS)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.width // cfg.heads
        if cfg.width % cfg.heads or self.head_dim % 2:
            raise ValueError("width/heads must be an even integer")
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        inv_freq = 1.0 / (
            10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def rotate(self, x, positions):
        angles = (
            positions.float()[:, None, :, None] * self.inv_freq[None, None, None, :]
        )
        cosine, sine = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine), dim=-1
        ).flatten(-2)

    def forward(self, x, mask, positions):
        b, t, c = x.shape
        qkv = (
            self.qkv(x)
            .reshape(b, t, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q, k = self.rotate(q, positions), self.rotate(k, positions)
        causal = torch.ones((t, t), device=x.device, dtype=torch.bool).tril()
        allowed = causal[None, None, :, :] & mask[:, None, None, :]
        # Fully masked left-padding queries get one harmless self key; this
        # avoids NaNs on attention backends without empty-row handling.
        eye = torch.eye(t, device=x.device, dtype=torch.bool)[None, None]
        allowed = allowed | (eye & ~mask[:, None, :, None])
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed, dropout_p=0.0
        )
        return self.out(attended.transpose(1, 2).reshape(b, t, c))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.ff = nn.Sequential(
            nn.Linear(cfg.width, cfg.ff_multiplier * cfg.width),
            nn.GELU(),
            nn.Linear(cfg.ff_multiplier * cfg.width, cfg.width),
        )

    def forward(self, x, mask, positions):
        x = x + self.attn(self.norm1(x), mask, positions)
        return x + self.ff(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.config = cfg or ModelConfig()
        self.embedding = nn.Embedding(self.config.vocab_size, self.config.width)
        self.blocks = nn.ModuleList(
            Block(self.config) for _ in range(self.config.layers)
        )
        self.norm = nn.LayerNorm(self.config.width)
        head_dim = self.config.width // self.config.heads
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        angles = torch.arange(self.config.context).float()[:, None] * inv_freq[None, :]
        self.register_buffer(
            "cos_cached", angles.cos()[None, None, :, :], persistent=False
        )
        self.register_buffer(
            "sin_cached", angles.sin()[None, None, :, :], persistent=False
        )
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids, attention_mask=None, right_padded=False):
        b, t = input_ids.shape
        if t > self.config.context:
            raise ValueError("Sequence exceeds context length")
        if right_padded:
            # For strictly right-padded sequences, causal masking prevents every
            # valid query from attending to trailing PAD keys. Avoiding a 4D
            # mask lets SDPA dispatch to fused causal kernels.
            x = self.embedding(input_ids)
            cos = self.cos_cached[:, :, :t, :].to(x.dtype)
            sin = self.sin_cached[:, :, :t, :].to(x.dtype)
            for block in self.blocks:
                h = block.norm1(x)
                attn = block.attn
                qkv = (
                    attn.qkv(h)
                    .reshape(b, t, 3, attn.heads, attn.head_dim)
                    .permute(2, 0, 3, 1, 4)
                )
                q, k, v = qkv.unbind(0)
                qe, qo = q[..., 0::2], q[..., 1::2]
                ke, ko = k[..., 0::2], k[..., 1::2]
                q = torch.stack(
                    (qe * cos - qo * sin, qe * sin + qo * cos), dim=-1
                ).flatten(-2)
                k = torch.stack(
                    (ke * cos - ko * sin, ke * sin + ko * cos), dim=-1
                ).flatten(-2)
                attended = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, dropout_p=0.0
                )
                x = x + attn.out(attended.transpose(1, 2).reshape(b, t, -1))
                x = x + block.ff(block.norm2(x))
            return F.linear(self.norm(x), self.embedding.weight)
        mask = input_ids.ne(PAD) if attention_mask is None else attention_mask
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
        x = self.embedding(input_ids)
        for block in self.blocks:
            x = block(x, mask, positions)
        return F.linear(self.norm(x), self.embedding.weight)

    def metadata(self):
        return {
            "config": asdict(self.config),
            "parameters": sum(p.numel() for p in self.parameters()),
        }


def training_flops(cfg: ModelConfig, batch: int, length: int) -> int:
    """Estimate forward and backward FLOPs at the padded sequence length.

    Each multiply-add counts twice. The forward pass includes the attention
    and feed-forward matrices and the output projection. We charge two more
    forward passes for backpropagation.
    """

    d, t, b = cfg.width, length, batch
    projections = (8 + 4 * cfg.ff_multiplier) * b * t * d * d
    attention = 4 * b * t * t * d
    head = 2 * b * t * d * cfg.vocab_size
    return int(3 * (cfg.layers * (projections + attention) + head))


@torch.no_grad()
def generate(model, prefixes, limits, device="cpu"):
    """Decode greedily with a separate limit on new tokens for each prompt."""
    if not prefixes:
        return []
    if len(prefixes) != len(limits) or any(n < 1 for n in limits):
        raise ValueError("Each prefix requires a positive generation limit")
    model.eval()
    width = max(map(len, prefixes))
    if width + max(limits) - 1 > model.config.context:
        raise ValueError("Generation would exceed context length")
    tokens = torch.full((len(prefixes), width), PAD, dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    for i, prefix in enumerate(prefixes):
        tokens[i, -len(prefix) :] = torch.tensor(prefix, device=device)
        mask[i, -len(prefix) :] = True
    outputs = [[] for _ in prefixes]
    active = [True] * len(prefixes)
    for step in range(max(limits)):
        nxt = model(tokens, mask)[:, -1].argmax(-1)
        values = nxt.tolist()
        append_mask = []
        for i, token in enumerate(values):
            was_active = active[i]
            append_mask.append(was_active)
            if was_active:
                outputs[i].append(token)
                active[i] = token != EOS and step + 1 < limits[i]
            else:
                nxt[i] = PAD
        if not any(active):
            break
        tokens = torch.cat((tokens, nxt[:, None]), dim=1)
        mask = torch.cat(
            (mask, torch.tensor(append_mask, device=device, dtype=torch.bool)[:, None]),
            dim=1,
        )
    return outputs
