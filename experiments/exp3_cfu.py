"""Exp-3: Conjunctive Fact Units (docs/04 §6) on the Exp-2 world.

Builds units from the model's own question states (no document in context) and its own
in-context answers (the same generated supervision WTC and GD use), then evaluates with the
same Evaluator as Exp-2. Layer / margin / percentile chosen on validation people; test reported.

usage: python exp3_cfu.py SEED N
"""
import json, os, sys, time
import torch
from exp2_common import llm, Data, Evaluator, OUT, score
from benchmarks.fictionworld import RELS
from lalgo.cfu import CFUBank

SEED, N = int(sys.argv[1]), int(sys.argv[2])
KMAX = 8
LAYERS = [int(x) for x in os.environ.get("CFU_LAYERS", "21,23").split(",")]
path = os.path.join(OUT, f"cfu_seed{SEED}_n{N}.json")
R = json.load(open(path)) if os.path.exists(path) else {}
t0 = time.time()
tok, m = llm.load()
ev = Evaluator(tok, m)
D = Data(tok, m, SEED, N)
gamma_f = m.model.norm.weight.float()
E_tok = m.lm_head.weight


def collect(split, layers):
    """Residuals at every answer-producing position of the self-questions (uninformed),
    plus labels; also the final pre-norm residual RMS for the gain."""
    seqs, pos, ent, relk, toks = [], [], [], [], []
    for r in D.cache[split]["recs"]:
        s = r["q"] + r["a"] + [llm.NL]
        ks = list(range(len(r["a"]) + 1))
        seqs.append(s)
        pos.append([len(r["q"]) - 1 + k for k in ks])
        # the entity factor is the entity MENTIONED: the person (forward) or the company (reverse)
        ent += [r["i"] + (N if r["rel"] == "reverse" else 0)] * len(ks)
        relk += [RELS.index(r["rel"]) * KMAX + min(k, KMAX - 1) for k in ks]
        toks += [s[len(r["q"]) + k] for k in ks]
    H = {l: [] for l in layers + [23]}
    llm.FLOPS.reset()
    for s in range(0, len(seqs), 128):
        h, _ = llm.capture(m, seqs[s:s + 128], pos[s:s + 128], sorted(set(layers + [23])), want_keys=False)
        llm.FLOPS.add("cfu_build", llm.FLOPS.c.pop("_last"))
        for l in H:
            H[l].append(h[l].cpu())
    H = {l: torch.cat(v) for l, v in H.items()}
    return H, torch.tensor(ent), torch.tensor(relk), torch.tensor(toks), llm.FLOPS.c["cfu_build"]


def general(layer):
    out = []
    for s in range(0, 150, 25):
        ch = ev.S["cov_samples"][s:s + 25]
        h, _ = llm.capture(m, ch, [list(range(5, len(c), 4)) for c in ch], [layer], want_keys=False)
        out.append(h[layer].cpu())
    return torch.cat(out)


def whitening(X, G):
    A = torch.cat([X, G]).double()
    mu = X.double().mean(0)
    S = torch.cov(A.T)
    S += 1e-3 * S.diagonal().mean() * torch.eye(S.shape[0], dtype=torch.double)
    w, V = torch.linalg.eigh(S)
    return mu, V @ torch.diag(w.clamp_min(1e-10) ** -0.5) @ V.T


def run(split, layer, margin, pct, H, ent, relk, toks, fl_fwd):
    key = f"{split}/L{layer}/m{margin}/p{pct}"
    if key in R:
        return R[key]
    G = general(layer)
    mu, W = whitening(H[layer], G)
    bank = CFUBank(m, layer, mu, W, margin=margin, pct=pct)
    u = gamma_f * E_tok[toks.to(llm.DEV)].float()                      # (N, d)
    scale = u.norm(dim=1) / H[23].to(llm.DEV).float().pow(2).mean(1).sqrt()
    info = bank.build(H[layer], ent, relk, toks, scale, Xneg=G)
    U = gamma_f * E_tok[bank.unit_tok].float()
    bank.attach(U / U.norm(dim=1, keepdim=True))
    try:
        met = ev.val(m, D) if split == "val" else ev.test(m, D)
    finally:
        bank.detach()
    R[key] = dict(metrics=met, units=info["units"], dead_units=info["dead_units"],
                  tflop=dict(cfu_build=(fl_fwd + info["flops"]) / 1e12))
    json.dump(R, open(path, "w"), indent=1)
    extra = f" heldout {met['heldout']['mean']:.3f}" if "heldout" in met else ""
    print(f"{key}: train {met['train']['mean']:.3f}{extra} facts {met['facts']:.3f} units {info['units']}"
          f" dead {info['dead_units']} TFLOP {R[key]['tflop']['cfu_build']:.1f} [{time.time()-t0:.0f}s]", flush=True)
    return R[key]


base_facts = {"val": ev.facts(m, "val"), "test": ev.facts(m, "test")}
Hv, ev_, rv, tv, fv = collect("val", LAYERS)
grid = [(l, mg, p) for l in LAYERS for mg in (4.0, 8.0) for p in (0.99, 0.999)]
for l, mg, p in grid:
    run("val", l, mg, p, Hv, ev_, rv, tv, fv)
best = max(grid, key=lambda c: score(R[f"val/L{c[0]}/m{c[1]}/p{c[2]}"]["metrics"], base_facts["val"]))
R["selected"] = list(best)
json.dump(R, open(path, "w"), indent=1)
Ht, et, rt, tt, ft = collect("test", [best[0]])
run("test", *best, Ht, et, rt, tt, ft)
print("DONE", f"{time.time()-t0:.0f}s", flush=True)
