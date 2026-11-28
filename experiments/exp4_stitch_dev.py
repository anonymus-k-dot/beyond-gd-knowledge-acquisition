"""Development probe for Trajectory Stitching (docs/05). Dev data only (sklearn digits,
validation split); nothing here is a pre-registered test."""
import argparse, json, os, sys, time
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
from lalgo.stitch import MLP, stitch_round, solve_readout   # noqa: E402

DEV = "cuda"


def load_digits_split(seed):
    from sklearn.datasets import load_digits
    d = load_digits()
    X = torch.tensor(d.data, dtype=torch.float32)
    y = torch.tensor(d.target)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(y), generator=g)
    X, y = X[perm], y[perm]
    n_tr, n_va = 1100, 300
    mu, sd = X[:n_tr].mean(0), X[:n_tr].std(0) + 1.0
    X = (X - mu) / sd
    return [t.to(DEV) for t in (X[:n_tr], y[:n_tr], X[n_tr:n_tr + n_va], y[n_tr:n_tr + n_va])]


def acc(net, X, y):
    return (net.predict(X) == y).float().mean().item()


def run_stitch(Xtr, ytr, Xva, yva, sizes, seed, rounds, ridge_readout=False, **kw):
    net = MLP(sizes, seed=seed)
    hist = []
    if ridge_readout:
        solve_readout(net, Xtr, ytr)
        kw.setdefault("layers", list(range(len(sizes) - 2)))
    for r in range(rounds):
        info = stitch_round(net, Xtr, ytr, **kw)
        if ridge_readout:
            solve_readout(net, Xtr, ytr)
        info["val_acc"] = acc(net, Xva, yva)
        hist.append(info)
    info = {"round": rounds, "train_acc": acc(net, Xtr, ytr), "val_acc": acc(net, Xva, yva)}
    hist.append(info)
    return hist


def run_bp(Xtr, ytr, Xva, yva, sizes, seed, epochs, lr, bs=64):
    torch.manual_seed(seed)
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(torch.nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(torch.nn.ReLU())
    m = torch.nn.Sequential(*layers).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = len(ytr)
    out = []
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = torch.nn.functional.cross_entropy(m(Xtr[idx]), ytr[idx])
            opt.zero_grad(), loss.backward(), opt.step()
        with torch.no_grad():
            out.append({"epoch": ep + 1, "val_acc": (m(Xva).argmax(1) == yva).float().mean().item(),
                        "train_acc": (m(Xtr).argmax(1) == ytr).float().mean().item()})
    return out


def run_rf_ridge(Xtr, ytr, Xva, yva, sizes, seed, lam):
    """Fixed random hidden layers, ridge-regression readout (no feature learning)."""
    net = MLP(sizes, seed=seed)
    H, _ = net.forward(Xtr)
    Hv, _ = net.forward(Xva)
    h, hv = H[-1], Hv[-1]
    Y = torch.nn.functional.one_hot(ytr, sizes[-1]).float()
    W = torch.linalg.solve(h.T @ h + lam * len(ytr) * torch.eye(h.shape[1], device=DEV), h.T @ Y)
    return {"train_acc": ((h @ W).argmax(1) == ytr).float().mean().item(),
            "val_acc": ((hv @ W).argmax(1) == yva).float().mean().item()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=30)
    args = ap.parse_args()
    Xtr, ytr, Xva, yva = load_digits_split(args.seed)
    sizes = [64, 256, 256, 10]
    t = time.time()
    for gamma in [1.0, 10.0, 100.0]:
        for lam in [1e-4, 1e-2]:
            h = run_stitch(Xtr, ytr, Xva, yva, sizes, args.seed, args.rounds, ridge_readout=True,
                           gamma=gamma, lam=lam)
            best = max(x["val_acc"] for x in h)
            print(f"stitch g={gamma} lam={lam}: final train {h[-1]['train_acc']:.3f} val {h[-1]['val_acc']:.3f}"
                  f" best val {best:.3f} | layers r0 {h[0].get('stitch_layers')} r5 {h[min(5,len(h)-1)].get('stitch_layers')}",
                  flush=True)
    for lr in [1e-3, 3e-3]:
        h = run_bp(Xtr, ytr, Xva, yva, sizes, args.seed, 30, lr)
        print(f"bp lr={lr}: ep1 {h[0]['val_acc']:.3f} ep5 {h[4]['val_acc']:.3f} ep30 {h[-1]['val_acc']:.3f}"
              f" best {max(x['val_acc'] for x in h):.3f}", flush=True)
    for lam in [1e-4, 1e-3, 1e-2]:
        print(f"rf+ridge lam={lam}:", run_rf_ridge(Xtr, ytr, Xva, yva, sizes, args.seed, lam), flush=True)
    print(f"{time.time()-t:.1f}s")
