"""Trajectory Stitching (docs/05): learning by destination instead of by derivative.

A plain ReLU MLP. One learning round:
  1. forward the training set; record every layer's pre-activation u_l(x)
  2. successes S = correctly classified examples, failures F = the rest
  3. for each failure x (class y) and each layer l, its peer p_l(x) = the nearest success of
     class y at layer l, and the stitch distance d_l(x) = ||u_l(x) - u_l(p)|| / sigma_l
  4. x is stitched at its layer of closest approach l*(x) = argmin_l d_l(x)
  5. layers are re-solved bottom-up. Layer l gets the smallest change (ridge, all examples as
     preservation rows) that sends each failure stitched at l to its peer's pre-activation:
        dW_l = argmin  sum_{x stitched at l} g ||dW h(x) - (u_l(p) - u_l(x))||^2
                     + sum_{all others}           ||dW h(x)||^2  + lam N ||dW||^2
     If the solve were exact, x would follow p's forward trajectory from layer l on, so it would
     inherit p's (correct) output.
No loss, no gradient, no backward pass, no learning rate."""
import torch


class MLP:
    def __init__(self, sizes, seed=0, device="cuda"):
        g = torch.Generator().manual_seed(seed)
        self.W = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            w = torch.randn(b, a, generator=g) * (2.0 / a) ** 0.5
            self.W.append(torch.cat([w, torch.zeros(b, 1)], 1).to(device))   # bias column
        self.device = device

    @staticmethod
    def _aug(h):
        return torch.cat([h, torch.ones(h.shape[0], 1, device=h.device)], 1)

    def forward(self, X, upto=None):
        """Returns inputs H[l] (bias-augmented) and pre-activations U[l] for every layer."""
        H, U, h = [], [], X
        L = len(self.W) if upto is None else upto
        for l in range(L):
            ha = self._aug(h)
            u = ha @ self.W[l].T
            H.append(ha), U.append(u)
            h = torch.relu(u) if l < len(self.W) - 1 else u
        return H, U

    def predict(self, X, bs=8192):
        out = []
        for i in range(0, X.shape[0], bs):
            out.append(self.forward(X[i:i + bs])[1][-1].argmax(1))
        return torch.cat(out)


def nearest_peers(U, y, succ, fail_idx, sigma, chunk=4096):
    """For each failure, the nearest same-class success at this layer and the relative distance."""
    peer = torch.full((len(fail_idx),), -1, dtype=torch.long, device=U.device)
    dist = torch.full((len(fail_idx),), float("inf"), device=U.device)
    yf = y[fail_idx]
    for c in yf.unique():
        fi = (yf == c).nonzero().squeeze(1)
        si = (succ & (y == c)).nonzero().squeeze(1)
        if len(si) == 0:
            continue
        for a in range(0, len(fi), chunk):
            f = fi[a:a + chunk]
            d = torch.cdist(U[fail_idx[f]], U[si])
            m, j = d.min(1)
            dist[f], peer[f] = m / sigma, si[j]
    return peer, dist


def solve_readout(net, X, y, lam=1e-3):
    """Ridge readout to one-hot labels (the label is the readout's destination)."""
    H, _ = net.forward(X)
    h = H[-1]
    Y = torch.nn.functional.one_hot(y, net.W[-1].shape[0]).float()
    A = h.T @ h + lam * len(y) * torch.eye(h.shape[1], device=X.device)
    net.W[-1] = torch.linalg.solve(A, h.T @ Y).T


def stitch_round(net, X, y, gamma=1.0, lam=1e-3, layers=None, choose="closest"):
    """One round of Trajectory Stitching on the full training set. Returns diagnostics."""
    L = len(net.W)
    H, U = net.forward(X)
    pred = U[-1].argmax(1)
    succ = pred == y
    fail_idx = (~succ).nonzero().squeeze(1)
    info = {"train_acc": succ.float().mean().item(), "n_fail": len(fail_idx)}
    if len(fail_idx) == 0:
        return info
    allowed = list(range(L)) if layers is None else layers
    D = torch.full((L, len(fail_idx)), float("inf"), device=X.device)
    P = torch.full((L, len(fail_idx)), -1, dtype=torch.long, device=X.device)
    for l in allowed:
        Us = U[l][succ]
        sigma = (Us - Us.mean(0)).pow(2).sum(1).mean().sqrt() + 1e-8
        P[l], D[l] = nearest_peers(U[l], y, succ, fail_idx, sigma)
    if choose == "closest":
        lstar = D.argmin(0)
    else:                                   # fixed layer (ablation)
        lstar = torch.full((len(fail_idx),), int(choose), device=X.device)
    ok = torch.isfinite(D.gather(0, lstar[None]).squeeze(0))
    info["stitch_layers"] = torch.bincount(lstar[ok], minlength=L).tolist()
    N = X.shape[0]
    for l in range(L):
        sel = ok & (lstar == l)
        if sel.sum() == 0:
            continue
        H, U = net.forward(X, upto=l + 1)              # current inputs after lower re-solves
        xi, pi = fail_idx[sel], P[l][sel]
        R = U[l][pi] - U[l][xi]                         # move x to its peer's pre-activation
        Hl, Hf = H[l], H[l][xi]
        A = Hl.T @ Hl + (gamma - 1.0) * (Hf.T @ Hf) + lam * N * torch.eye(Hl.shape[1], device=X.device)
        dWt = torch.linalg.solve(A, gamma * Hf.T @ R)   # (d_in+1, d_out)
        net.W[l] = net.W[l] + dWt.T
    return info
