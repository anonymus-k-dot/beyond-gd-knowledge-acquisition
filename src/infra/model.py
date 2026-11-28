"""Small decoder-only transformer with RoPE and access to internals.

Kept deliberately plain so the consolidation rule can read residual states and
MLP keys, overwrite residual states (patching), and edit MLP output weights.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_tables(T, head_dim, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    ang = torch.outer(torch.arange(T, device=device).float(), inv)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff):
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.w_in = nn.Linear(d, d_ff)
        self.w_out = nn.Linear(d_ff, d)
        self.cache = False      # keep MLP input/key for learning rules that need them

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        H = self.n_heads
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        xhat = self.ln2(a)
        key = F.gelu(self.w_in(xhat))
        if self.cache:
            self.saved = (xhat.detach(), key.detach())
        return a + self.w_out(key), key


class GPT(nn.Module):
    def __init__(self, vocab, d=256, n_layers=6, n_heads=4, d_ff=1024, max_len=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, n_heads, d_ff) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head_dim = d // n_heads
        self.max_len = max_len
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx, internals=False, patch=None):
        """idx: (B, T) right-padded token ids.

        internals=True also returns per-layer residual states after each block
        and per-layer MLP keys, each a list of (B, T, ·) tensors.
        patch: optional callable (layer, x) -> x applied to the residual stream
        after each block (used for activation patching).
        """
        B, T = idx.shape
        cos, sin = rope_tables(T, self.head_dim, idx.device)
        x = self.emb(idx)
        resid, keys = [], []
        for l, blk in enumerate(self.blocks):
            x, key = blk(x, cos, sin)
            if patch is not None:
                x = patch(l, x)
            if internals:
                resid.append(x)
                keys.append(key)
        logits = self.head(self.ln_f(x))
        return (logits, resid, keys) if internals else logits
