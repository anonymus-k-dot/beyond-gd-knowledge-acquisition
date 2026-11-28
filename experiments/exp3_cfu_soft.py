"""Exp-3b: CFU v1 (competitive conjunction, docs/04 §8). Same world, data and evaluator as
Exp-2. Config chosen on validation people; test reported.  usage: python exp3_cfu_soft.py SEED N"""
import json, os, sys, time
import torch
from exp2_common import llm, Data, Evaluator, OUT, score, replay_pool
from benchmarks.fictionworld import RELS
from lalgo.cfu import CFUSoft

SEED, N = int(sys.argv[1]), int(sys.argv[2])
KMAX = 8
path = os.path.join(OUT, f"cfu_soft_seed{SEED}_n{N}.json")
R = json.load(open(path)) if os.path.exists(path) else {}
t0 = time.time()
tok, m = llm.load(fp32=())          # forward-only: no matrix is trained or written
ev = Evaluator(tok, m)
D = Data(tok, m, SEED, N)
pool = replay_pool(tok, m)
gamma_f = m.model.norm.weight.float()
E_tok = m.lm_head.weight


def collect(split, layers):
    seqs, pos, ent, relk, toks = [], [], [], [], []
    for r in D.cache[split]["recs"]:
        s = r["q"] + r["a"] + [llm.NL]
        ks = list(range(len(r["a"]) + 1))
        seqs.append(s)
        pos.append([len(r["q"]) - 1 + k for k in ks])
        ent += [r["i"] + (N if r["rel"] == "reverse" else 0)] * len(ks)   # the entity mentioned
        relk += [RELS.index(r["rel"]) * KMAX + min(k, KMAX - 1) for k in ks]
        toks += [s[len(r["q"]) + k] for k in ks]
    ls = sorted(set(layers + [23]))
    H = {l: [] for l in ls}
    llm.FLOPS.reset()
    for s in range(0, len(seqs), 64):
        h, _ = llm.capture(m, seqs[s:s + 64], pos[s:s + 64], ls, want_keys=False)
        llm.FLOPS.add("cfu_build", llm.FLOPS.c.pop("_last"))
        for l in ls:
            H[l].append(h[l].cpu())
    return {l: torch.cat(v) for l, v in H.items()}, torch.tensor(ent), torch.tensor(relk), torch.tensor(toks), llm.FLOPS.c["cfu_build"]


def negatives(layer):
    """General text plus answer positions of the model's own general-topic questions (replay pool)."""
    out = []
    for s in range(0, 150, 25):
        ch = ev.S["cov_samples"][s:s + 25]
        h, _ = llm.capture(m, ch, [list(range(5, len(c), 4)) for c in ch], [layer], want_keys=False)
        out.append(h[layer].cpu())
    qa = pool["qa"][:600]
    for s in range(0, len(qa), 64):
        ch = qa[s:s + 64]
        h, _ = llm.capture(m, [c[0] for c in ch], [[i - 1 for i, v in enumerate(c[1]) if v][:4] for c in ch],
                           [layer], want_keys=False)
        out.append(h[layer].cpu())
    return torch.cat(out)


def whitening(X, G):
    A = torch.cat([X, G]).double()
    mu = X.double().mean(0)
    S = torch.cov(A.T)
    S += 1e-3 * S.diagonal().mean() * torch.eye(S.shape[0], dtype=torch.double)
    w, V = torch.linalg.eigh(S)
    return mu, V @ torch.diag(w.clamp_min(1e-10) ** -0.5) @ V.T


tok_norm = (gamma_f[None] * E_tok.float()).norm(dim=1)          # (V,)
NEG = {}


def run(split, layer, margin, tau, data):
    key = f"{split}/L{layer}/M{margin}/tau{tau}"
    if key in R:
        return R[key]
    H, ent, relk, toks, fl = data
    if layer not in NEG:
        NEG[layer] = negatives(layer)
    G = NEG[layer]
    mu, W = whitening(H[layer], G)
    bank = CFUSoft(m, layer, mu, W, margin=margin, tau=tau)
    rms_med = float(H[23].float().pow(2).mean(1).sqrt().median())
    info = bank.build(H[layer], ent, relk, toks, G, tok_norm, rms_med)
    U = gamma_f * E_tok[bank.unit_tok].float()
    bank.attach(U / U.norm(dim=1, keepdim=True))
    try:
        met = ev.val(m, D) if split == "val" else ev.test(m, D)
    finally:
        bank.detach()
    R[key] = dict(metrics=met, info=info, tflop=dict(cfu_build=(fl + info["flops"]) / 1e12))
    json.dump(R, open(path, "w"), indent=1)
    extra = f" heldout {met['heldout']['mean']:.3f}" if "heldout" in met else ""
    print(f"{key}: train {met['train']['mean']:.3f}{extra} facts {met['facts']:.3f} "
          f"own_act_med {info['own_act_median']:.2f} (pe {info['own_pe_median']:.2f}, pr {info['own_pr_median']:.2f}) "
          f"p10 {info['own_act_p10']:.2f} neg_pe_p99 {info['neg_pe_p99']:.3f} neg_act_p99 {info['neg_act_p99']:.3f} "
          f"TFLOP {R[key]['tflop']['cfu_build']:.1f} [{time.time()-t0:.0f}s]", flush=True)
    return R[key]


from functools import partial
ev.nll = partial(ev.nll, bs=8, sub=2)          # smaller KL batches: this process runs beside the main experiment
base_facts = {"val": ev.facts(m, "val"), "test": ev.facts(m, "test")}
layers = [21, 23]
dv = collect("val", layers)
grid = [(l, mg, tau) for l in layers for mg in (6.0, 12.0) for tau in (0.1, 0.3)]
grid += [(23, 24.0, 0.1), (23, 48.0, 0.1), (23, 24.0, 0.05)]      # margin edge extension (best was at M=12, the top)
for c in grid:
    run("val", *c, dv)
sel = {}
for reg, tol in {"strict": 0.03, "none": 1.0}.items():
    sel[reg] = max(grid, key=lambda c: score(R[f"val/L{c[0]}/M{c[1]}/tau{c[2]}"]["metrics"], base_facts["val"], tol=tol))
R["selected"] = {k: list(v) for k, v in sel.items()}
json.dump(R, open(path, "w"), indent=1)
for reg, c in sel.items():
    run("test", *c, collect("test", [c[0]]))
print("DONE", f"{time.time()-t0:.0f}s", flush=True)
