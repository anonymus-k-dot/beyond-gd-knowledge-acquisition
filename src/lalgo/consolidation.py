"""Consolidated Reading: gradient-free, entity-keyed consolidation of in-context states.

Learning rule (no loss, no backprop, no learning rate):

  For each entity mentioned in new text c:
    informed state   = residual stream at the entity's last token, with c in context
    uninformed state = residual stream at the same token, with no context
    write            = smallest covariance-weighted change to MLP output weights that
                       makes the uninformed state reproduce the informed one,
                       keyed on the entity's own context-free MLP activation.

  Writes are spread over a band of layers S (bottom to top, recomputing the
  uninformed pass after each layer), solved jointly for all entities in a batch:

    dW_l = R_l (K^T C_l^-1 K + lam I)^-1 K^T C_l^-1

  where K holds the context-free keys, R_l the share of the remaining state gap,
  and C_l the second moment of keys on general data. After each write, C_l can
  absorb the written keys so later writes avoid them (continual protection).
"""
import torch


@torch.no_grad()
def gather(model, seqs, pos):
    """Residual states and MLP keys at one position per sequence.

    seqs: (N, T) right-padded ids; pos: (N,) index of the probe token.
    Returns lists over layers of (N, D) residuals and (N, d_ff) keys.
    """
    _, resid, keys = model(seqs, internals=True)
    rows = torch.arange(seqs.shape[0], device=seqs.device)
    return [r[rows, pos].float() for r in resid], [k[rows, pos].float() for k in keys]


@torch.no_grad()
def key_second_moment(model, batches, eps=1e-3):
    """C_l = E[k k^T] over all non-pad positions of general data, per layer."""
    sums, count = None, 0
    for seqs, mask in batches:
        _, _, keys = model(seqs, internals=True)
        m = mask.reshape(-1)
        flat = [k.reshape(-1, k.shape[-1])[m].float() for k in keys]
        if sums is None:
            sums = [torch.zeros(f.shape[1], f.shape[1], device=f.device) for f in flat]
        for s, f in zip(sums, flat):
            s += f.T @ f
        count += int(m.sum())
    out = []
    for s in sums:
        C = s / count
        out.append(C + eps * torch.trace(C) / C.shape[0] * torch.eye(C.shape[0], device=C.device))
    return out


class ConsolidatedReading:
    def __init__(self, model, layers, C, lam=1.0, protect=0.0):
        self.model = model
        self.layers = sorted(layers)
        self.Cinv = {l: torch.linalg.inv(C[l].double()).float() for l in self.layers}
        self.lam = lam
        self.protect = protect

    @torch.no_grad()
    def write(self, inf_seqs, inf_pos, un_seqs, un_pos, ctl_seqs=None, ctl_pos=None):
        """Consolidate the informed states into the uninformed pathway.

        With a control batch (same shape, a different document), the target is
        contrastive: uninformed + (informed - control), so only what is specific to
        this document is written, not the generic effect of having any context.
        """
        target, _ = gather(self.model, inf_seqs, inf_pos)  # fixed before any write
        if ctl_seqs is not None:
            ctl, _ = gather(self.model, ctl_seqs, ctl_pos)
            un0, _ = gather(self.model, un_seqs, un_pos)
            target = [u + t - c for u, t, c in zip(un0, target, ctl)]
        n = len(self.layers)
        stats = {}
        for j, l in enumerate(self.layers):
            un_resid, un_keys = gather(self.model, un_seqs, un_pos)
            gap = target[l] - un_resid[l]                     # (N, D)
            R = gap / (n - j)                                 # share of what is still missing
            K = un_keys[l]                                    # (N, d_ff)
            KC = K @ self.Cinv[l]                             # rows of K^T C^-1
            G = KC @ K.T                                      # K^T C^-1 K
            G = G + self.lam * torch.eye(G.shape[0], device=G.device)
            dW = R.T @ torch.linalg.solve(G, KC)              # (D, d_ff)
            self.model.blocks[l].w_out.weight += dW.to(self.model.blocks[l].w_out.weight.dtype)
            stats[l] = (gap.norm(dim=1).mean().item(), dW.norm().item())
            if self.protect > 0:
                self._absorb(l, K)
        return stats

    def _absorb(self, l, K):
        # C <- C + a K^T K via Woodbury, so later writes avoid these keys.
        Ci = self.Cinv[l]
        U = K @ Ci                                            # (N, d_ff)
        M = torch.eye(K.shape[0], device=K.device) / self.protect + U @ K.T
        self.Cinv[l] = Ci - U.T @ torch.linalg.solve(M, U)
