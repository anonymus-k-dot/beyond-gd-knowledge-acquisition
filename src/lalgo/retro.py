"""Retro-associative plasticity: a non-gradient term added to gradient descent.

Gradient descent on next-token prediction stores only "context -> next token":
the MLP at position t learns to push toward token t+1. Nothing ever trains a
token to evoke the context that predicted it, which is why models trained on
"A ... B" cannot answer "B ... ?" (the reversal curse).

This rule adds, at every step and every chosen MLP, a Hebbian outer product that
makes the units active at position t emit the MLP input seen at position t-1:

    M_l = sum_{b,t} xhat_l[b, t-1] (outer) key_l[b, t]          (shape: d x d_ff)
    W_out_l  <-  gradient step  +  alpha * (|grad W_out_l| / |M_l|) * M_l

No reversed data, no extra loss, no extra forward/backward pass: it uses only
activations the forward pass already computed. alpha sets its size relative to
the gradient. Weight decay bounds the Hebbian growth.
"""
import torch


def enable(model, layers):
    for l, blk in enumerate(model.blocks):
        blk.cache = l in layers


@torch.no_grad()
def apply(model, mask, alpha, layers, shuffle=False):
    """Call after loss.backward(), before optimizer.step(). mask: (B, T) non-pad."""
    pair = (mask[:, 1:] & mask[:, :-1]).float()             # valid (t-1, t) pairs
    for l in layers:
        blk = model.blocks[l]
        xhat, key = blk.saved
        prev = xhat[:, :-1].float() * pair[..., None]        # (B, T-1, d)
        cur = key[:, 1:].float()                             # (B, T-1, d_ff)
        if shuffle:                                          # control: break the pairing
            perm = torch.randperm(prev.shape[0] * prev.shape[1], device=prev.device)
            prev = prev.reshape(-1, prev.shape[-1])[perm].reshape(prev.shape)
        M = torch.einsum("btd,btf->df", prev, cur)
        g = blk.w_out.weight.grad
        scale = alpha * g.norm() / (M.norm() + 1e-12)
        g -= (scale * M).to(g.dtype)                         # optimizer subtracts grad
