"""A GPT-style decoder-only transformer, built from its parts. The defaults are GPT-2 small's layout.

Token ids -> token embedding + learned position embedding -> n_layer transformer blocks -> final LayerNorm
-> linear layer to one logit per vocabulary token. Each block is pre-norm, as in GPT-2:
    x = x + attention(layer_norm_1(x))
    x = x + feed_forward(layer_norm_2(x))
The output layer reuses the token embedding's weight matrix (weight tying), as GPT-2 does.
"""
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint  # pyright: ignore[reportUnknownVariableType]  (torch leaves part of its signature untyped)

KVCache = dict[str, Tensor]  # one block's cached attention keys ("k") and values ("v")


@dataclass
class GPTConfig:
    vocab_size: int = 50257       # GPT-2 tokenizer
    block_size: int = 1024        # longest context, in tokens
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768             # hidden size; each head works on n_embd / n_head = 64 dimensions
    dropout: float = 0.0          # 0 is usual for pretraining, where the model sees most text only once
    gradient_checkpointing: bool = True  # recompute block activations during backward: less memory, ~30% slower


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention in which each position sees only itself and earlier positions."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must divide evenly among the heads"
        self.n_head = config.n_head
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)    # query, key and value for every head at once
        self.out_proj = nn.Linear(config.n_embd, config.n_embd)   # mixes the heads' outputs back together
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, cache: KVCache | None = None) -> Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim): each head attends separately, over its own slice of C
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if cache is not None:  # generation: keep keys and values so later tokens need not recompute them
            if "k" in cache:
                assert T == 1, "once the cache holds keys, feed one token at a time"
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        # softmax(q @ k^T / sqrt(head_dim), with later positions masked out) @ v, as one fused kernel
        # (FlashAttention or memory-efficient attention on a GPU, so the T x T matrix is never stored).
        # A single new token may attend to every earlier position, so it needs no mask.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1,
                                           dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(y))


class FeedForward(nn.Module):
    """Applied to each position on its own: widen to 4x the hidden size, GELU, project back."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc_in = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.fc_out = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.fc_out(F.gelu(self.fc_in(x), approximate="tanh")))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.ffn = FeedForward(config)

    def forward(self, x: Tensor, cache: KVCache | None = None) -> Tensor:
        x = x + self.attn(self.ln_1(x), cache)
        return x + self.ffn(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying: one matrix maps ids to vectors and vectors to logits

        self.apply(self._init_weights)
        # GPT-2: layers that add into the residual stream start smaller, so its variance doesn't grow with depth
        for name, p in self.named_parameters():
            if name.endswith(("attn.out_proj.weight", "ffn.fc_out.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        bias = getattr(module, "bias", None)  # None for nn.Linear(..., bias=False)
        if isinstance(module, nn.Linear) and bias is not None:
            nn.init.zeros_(bias)

    def new_cache(self) -> list[KVCache]:
        """An empty key/value cache for generation: one dict per block, filled in place by forward()."""
        return [{} for _ in self.blocks]

    def forward(self, idx: Tensor, targets: Tensor | None = None, cache: list[KVCache] | None = None,
                last_only: bool = False) -> tuple[Tensor, Tensor | None]:
        """idx: (B, T) token ids. Returns logits (B, T, vocab_size) and, given targets (B, T), the next-token
        prediction loss: mean cross-entropy of predicting targets[:, t] from idx[:, :t + 1].

        For generation: pass cache=model.new_cache() with the prompt, then the same cache with one new
        token per call; idx then continues from the cached positions. last_only=True computes logits for
        the last position only, the one generation needs."""
        T = idx.size(1)
        past = cache[0]["k"].size(2) if cache is not None and "k" in cache[0] else 0
        assert past + T <= self.config.block_size, \
            f"{past + T} tokens is longer than block_size {self.config.block_size}"
        pos = torch.arange(past, past + T, device=idx.device)
        x: Tensor = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for i, block in enumerate(self.blocks):
            if self.config.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)  # keep only x; rerun the block during backward
            else:
                x = block(x, cache[i] if cache is not None else None)
        if last_only:
            x = x[:, -1:]
        logits: Tensor = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            # Under autocast, cross_entropy runs in float32 even when the logits are bfloat16 or float16.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # the tied output weight is counted once

    def configure_optimizer(self, lr: float = 6e-4, weight_decay: float = 0.1,
                            betas: tuple[float, float] = (0.9, 0.95), device_type: str = "cpu") -> torch.optim.AdamW:
        """AdamW: Adam with weight decay applied directly to the weights (decoupled). Matrices (linear and
        embedding weights) are decayed; biases and LayerNorm parameters are not. The defaults are the
        GPT-3 paper's settings for a model of this size."""
        params = list(self.parameters())
        groups: list[dict[str, Any]] = [
            {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=1e-8, fused=device_type == "cuda")
