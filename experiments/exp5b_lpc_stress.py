"""Exp-5b: LPC stress test (docs/05 §4b): correlated attributes, non-additive
derived relation, width 64, population 1,000. Otherwise identical to exp5_lpc.py.

Exp-5: learning by population conditioning (LPC) vs gradient descent.

Pre-registration: docs/05_population_conditioning.md §4. Seed 99 is the
development seed; seeds 100-102 are test seeds, run with frozen code and grids.

Phases (all in one run per seed, base model cached):
  base     train the GPT on known entities (all relations, all wordings)
  k0       premise: rebuild held-out known entities' rows from their behaviour
  lpc      population conditioning (one-shot + gradient-free refinement), grid
  refs     ACM ablation, standard-init rows, population-mean rows
  gd_emb   gradient descent on the new rows only, grid
  gd_all   gradient descent on all weights with 50% replay, grid
  popsize  LPC with smaller populations (seed 100 only, diagnostic)
"""
import argparse, copy, json, math, os, sys, time
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
from infra.model import GPT, rope_tables                                  # noqa: E402
from benchmarks.popworld_hard import PopWorld, TAUGHT, DERIVED, INDEP, RELS     # noqa: E402

DEV = "cuda"
OUT = os.path.join(ROOT, "results", "exp5b")
D_MODEL = 64
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

LPC_RHO = (1e-3, 1e-2, 1e-1)
LPC_ALPHA = (0.5, 1.0)
LPC_K = (0, 1, 3, 10, 30)
GDE_LR = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
GDE_INIT = ("random", "mean")
GDE_EP = (1, 2, 3, 5, 10, 20, 40)
GDA_LR = (3e-5, 1e-4, 3e-4, 1e-3)
GDA_EP = (1, 2, 3, 5, 10, 20)


# ------------------------------------------------------------ model utils ----
def hidden_at(model, idx, W, pos):
    """Final-norm hidden state at the answer position, embedding matrix W."""
    B, T = idx.shape
    cos, sin = rope_tables(T, model.head_dim, idx.device)
    x = F.embedding(idx, W)
    for blk in model.blocks:
        x, _ = blk(x, cos, sin)
    return model.ln_f(x[torch.arange(B, device=idx.device), pos])


def logits_at(model, idx, W, pos):
    return model.head(hidden_at(model, idx, W, pos))


class Prompts:
    """Tokenized prompts for every (entity, relation, template) triple."""

    def __init__(self, world, ents, rels, tmpls):
        rows, pos, y, meta = [], [], [], []
        for e in ents:
            for r in rels:
                for t in tmpls:
                    toks = world.prompt(e, r, t)
                    rows.append(world.ids(toks))
                    pos.append(len(toks) - 1)
                    y.append(world.stoi[world.value(e, r)])
                    meta.append((e, RELS.index(r), t))
        T = max(len(r) for r in rows)
        X = torch.full((len(rows), T), world.pad, dtype=torch.long)
        for i, r in enumerate(rows):
            X[i, : len(r)] = torch.tensor(r)
        m = torch.tensor(meta)
        self.X, self.pos, self.y = X.to(DEV), torch.tensor(pos).to(DEV), torch.tensor(y).to(DEV)
        self.ent, self.rel, self.tmpl = m[:, 0].to(DEV), m[:, 1].to(DEV), m[:, 2].to(DEV)
        self.n = len(rows)


class Vocab:
    def __init__(self, world):
        self.ids = {r: torch.tensor(world.value_ids(r), device=DEV) for r in RELS}
        self.all = torch.cat([self.ids[r] for r in RELS])
        off, self.slice = 0, {}
        for r in RELS:
            self.slice[r] = slice(off, off + len(self.ids[r]))
            off += len(self.ids[r])


@torch.no_grad()
def run(model, W, P, V, chunk=8192):
    """Full-vocab argmax and value-token logits at every prompt's answer position."""
    preds, vlog = [], []
    for s in range(0, P.n, chunk):
        lg = logits_at(model, P.X[s:s + chunk], W, P.pos[s:s + chunk]).float()
        preds.append(lg.argmax(-1))
        vlog.append(lg[:, V.all])
    return torch.cat(preds), torch.cat(vlog)


def metrics(P, V, preds, vlog, refs=None):
    ok = (preds == P.y).float()
    rel_of = {r: (P.rel == RELS.index(r)) for r in RELS}
    taught = sum(rel_of[r] for r in TAUGHT).bool()
    derived = sum(rel_of[r] for r in DERIVED).bool()
    out = {
        "A_train": ok[taught & (P.tmpl < 2)].mean().item(),
        "A_held": ok[taught & (P.tmpl >= 2)].mean().item(),
        "T_derived": ok[derived].mean().item(),
        "per_rel": {r: ok[rel_of[r]].mean().item() for r in RELS},
    }
    confs, accs = [], []
    for r in INDEP:
        m = rel_of[r]
        lp = F.log_softmax(vlog[m][:, V.slice[r]], -1)
        H = -(lp.exp() * lp).sum(-1)
        K = lp.shape[1]
        confs.append(((math.log(K) - H) / math.log(K)).mean().item())
        accs.append(ok[m].mean().item())
    out["C_indep"] = sum(confs) / len(confs)
    out["acc_indep"] = sum(accs) / len(accs)
    # Diagnostic added after the dev run (not a gate): how far the independent
    # relations' outputs moved from a reference row (population mean / standard init).
    for name, rv in (refs or {}).items():
        kls, flips = [], []
        for r in INDEP:
            m = rel_of[r]
            lp = F.log_softmax(vlog[m][:, V.slice[r]], -1)
            lq = F.log_softmax(rv[m][:, V.slice[r]], -1)
            kls.append((lp.exp() * (lp - lq)).sum(-1).mean().item())
            flips.append((lp.argmax(-1) != lq.argmax(-1)).float().mean().item())
        out[f"drift_kl_{name}"] = sum(kls) / len(kls)
        out[f"drift_flip_{name}"] = sum(flips) / len(flips)
    return out


def evaluate(model, W, ctx):
    res = {}
    for split in ("val", "test"):
        P = ctx["P_eval"][split]
        refs = {k: v[split] for k, v in ctx.get("ref_vlog", {}).items()}
        res[split] = metrics(P, ctx["V"], *run(model, W, P, ctx["V"]), refs=refs)
    return res


@torch.no_grad()
def r_known(model, W, ctx):
    P = ctx["P_known_eval"]
    preds, _ = run(model, W, P, ctx["V"])
    return (preds == P.y).float().mean().item()


@torch.no_grad()
def behaviour(model, W, world, V, ents, rels, tmpls=(0, 1)):
    """Per-entity behaviour: value-restricted output distribution, averaged over templates."""
    blocks = []
    for r in rels:
        P = Prompts(world, ents, [r], tmpls)
        _, vlog = run(model, W, P, V)
        p = F.softmax(vlog[:, V.slice[r]], -1).view(len(ents), len(tmpls), -1).mean(1)
        blocks.append(p)
    return torch.cat(blocks, 1).double()


# ------------------------------------------------------------------ base ----
def train_base(world, seed, log):
    torch.manual_seed(seed)
    model = GPT(len(world.itos), d=D_MODEL, n_layers=6, n_heads=4, d_ff=4 * D_MODEL, max_len=32).to(DEV)
    P = Prompts(world, world.known, RELS, range(4))
    epochs, bs = 40, 512
    steps = epochs * math.ceil(P.n / bs)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    W = None
    step, t0 = 0, time.time()
    for ep in range(epochs):
        perm = torch.randperm(P.n, device=DEV)
        for s in range(0, P.n, bs):
            b = perm[s:s + bs]
            lg = logits_at(model, P.X[b], model.emb.weight, P.pos[b])
            loss = F.cross_entropy(lg, P.y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
        if (ep + 1) % 5 == 0:
            with torch.no_grad():
                preds, _ = run(model, model.emb.weight, P, Vocab(world))
                acc = (preds == P.y).float().mean().item()
            log(f"base ep{ep + 1} loss {loss.item():.4f} train-acc {acc:.4f} ({time.time() - t0:.0f}s)")
    return model


# ------------------------------------------------------------------- LPC ----
def lpc_gain(Epop, Bpop, rho):
    N, m = Bpop.shape
    mu_e, mu_b = Epop.mean(0), Bpop.mean(0)
    Ec, Bc = Epop - mu_e, Bpop - mu_b
    S_eb = Ec.T @ Bc / (N - 1)
    S_bb = Bc.T @ Bc / (N - 1)
    lam = rho * S_bb.trace() / m
    K = torch.linalg.solve(S_bb + lam * torch.eye(m, dtype=S_bb.dtype, device=S_bb.device), S_eb.T).T
    return mu_e, mu_b, K


def class_targets(world, Bpop, pop, rels):
    """beta[r][v]: the population's mean behaviour block r among members with value v."""
    beta, off = {}, 0
    for r in rels:
        K = len(world.values[r])
        vals = torch.tensor([world.facts[e][r] for e in pop], device=DEV)
        blk = Bpop[:, off:off + K]
        beta[r] = torch.stack([blk[vals == v].mean(0) if (vals == v).any() else blk.mean(0)
                               for v in range(K)])
        off += K
    return beta


def targets_for(world, beta, ents, rels):
    return torch.stack([torch.cat([beta[r][world.facts[e][r]] for r in rels]) for e in ents])


def set_rows(W0, ids, rows):
    W = W0.clone()
    W[ids] = rows.to(W.dtype)
    return W


# -------------------------------------------------------------- per seed ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    seed = args.seed
    os.makedirs(OUT, exist_ok=True)
    logf = open(os.path.join(OUT, f"seed{seed}.log"), "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    world = PopWorld(seed)
    V = Vocab(world)
    base_path = os.path.join(OUT, f"base_seed{seed}.pt")
    if os.path.exists(base_path):
        model = GPT(len(world.itos), d=D_MODEL, n_layers=6, n_heads=4, d_ff=4 * D_MODEL, max_len=32).to(DEV)
        model.load_state_dict(torch.load(base_path))
        log("loaded base model")
    else:
        model = train_base(world, seed, log)
        torch.save(model.state_dict(), base_path)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    W0 = model.emb.weight.detach().clone()

    known, new = world.known, world.new
    new_ids = torch.tensor([world.ent_id(e) for e in new], device=DEV)
    known_ids = torch.tensor([world.ent_id(e) for e in known], device=DEV)
    g = torch.Generator().manual_seed(seed)
    known_eval = [known[i] for i in torch.randperm(len(known), generator=g)[:500].tolist()]
    ctx = dict(V=V,
               P_eval={"val": Prompts(world, world.new_val, RELS, range(4)),
                       "test": Prompts(world, world.new_test, RELS, range(4))},
               P_known_eval=Prompts(world, known_eval, RELS, range(4)))
    res = dict(seed=seed, config=dict(LPC_RHO=LPC_RHO, LPC_ALPHA=LPC_ALPHA, LPC_K=LPC_K, GDE_LR=GDE_LR,
                                      GDE_INIT=GDE_INIT, GDE_EP=GDE_EP, GDA_LR=GDA_LR, GDA_EP=GDA_EP))
    res["R_known_base"] = r_known(model, W0, ctx)
    log(f"R_known base {res['R_known_base']:.4f}")
    n_obs_prompts = len(new) * len(TAUGHT) * 2          # evidence: 3 relations x 2 templates

    # ---------------------------------------------------------- K0 premise ----
    perm = torch.randperm(len(known), generator=g).tolist()
    held = [known[i] for i in perm[:300]]
    pop = [known[i] for i in perm[300:]]
    Ball = behaviour(model, W0, world, V, known, RELS)
    idx = {e: i for i, e in enumerate(known)}
    Bpop = Ball[[idx[e] for e in pop]]
    Epop = W0[[world.ent_id(e) for e in pop]].double()
    mu_e, mu_b, K = lpc_gain(Epop, Bpop, 1e-2)
    beta = class_targets(world, Bpop, pop, RELS)
    rows = mu_e + (targets_for(world, beta, held, RELS) - mu_b) @ K.T
    held_ids = torch.tensor([world.ent_id(e) for e in held], device=DEV)
    Wk = set_rows(W0, held_ids, rows)
    Ph = Prompts(world, held, RELS, range(4))
    preds, _ = run(model, Wk, Ph, V)
    k0 = (preds == Ph.y).float().mean().item()
    per = {r: (preds == Ph.y)[Ph.rel == RELS.index(r)].float().mean().item() for r in RELS}
    res["K0"] = dict(acc=k0, per_rel=per)
    log(f"K0 premise: rebuilt known entities acc {k0:.4f} {per}")

    # ------------------------------------------------- population (taught) ----
    t0 = time.time()
    Bpop = behaviour(model, W0, world, V, known, TAUGHT)                 # (N, 90)
    Epop = W0[known_ids].double()
    beta = class_targets(world, Bpop, known, TAUGHT)
    tgt = targets_for(world, beta, new, TAUGHT)                           # (n_new, 90)
    pop_cost = len(known) * len(TAUGHT) * 2                              # forward passes
    W_mu = set_rows(W0, new_ids, Epop.mean(0).expand(len(new), -1))
    ctx["ref_vlog"] = {name: {sp: run(model, Wr, ctx["P_eval"][sp], V)[1] for sp in ("val", "test")}
                       for name, Wr in (("mu", W_mu), ("init", W0))}
    res["pop_stats_seconds"] = time.time() - t0

    # ----------------------------------------------------------------- LPC ----
    res["lpc"] = []
    for rho in LPC_RHO:
        mu_e, mu_b, K = lpc_gain(Epop, Bpop, rho)
        for alpha in LPC_ALPHA:
            rows = mu_e + (tgt - mu_b) @ K.T
            for k in range(max(LPC_K) + 1):
                if k in LPC_K:
                    W = set_rows(W0, new_ids, rows)
                    ev = evaluate(model, W, ctx)
                    cost = pop_cost + k * n_obs_prompts
                    res["lpc"].append(dict(rho=rho, alpha=alpha, k=k, cost=cost, **ev))
                    log(f"LPC rho={rho} a={alpha} k={k}: val A_tr {ev['val']['A_train']:.3f} "
                        f"A_he {ev['val']['A_held']:.3f} T_der {ev['val']['T_derived']:.3f} "
                        f"C_ind {ev['val']['C_indep']:.3f}")
                if k == max(LPC_K):
                    break
                b = behaviour(model, set_rows(W0, new_ids, rows), world, V, new, TAUGHT)
                rows = rows + alpha * (tgt - b) @ K.T
    W = set_rows(W0, new_ids, rows)
    res["lpc_R_known_last"] = r_known(model, W, ctx)
    res["lpc_rows_identical_known"] = bool(torch.equal(W[known_ids], W0[known_ids]))

    # ---------------------------------------------------------------- refs ----
    mu_e = Epop.mean(0)
    acm = mu_e.expand(len(new), -1).clone()
    for r in TAUGHT:
        vals = torch.tensor([world.facts[e][r] for e in known], device=DEV)
        means = torch.stack([Epop[vals == v].mean(0) for v in range(len(world.values[r]))])
        acm += means[[world.facts[e][r] for e in new]] - mu_e
    res["refs"] = {
        "acm": evaluate(model, set_rows(W0, new_ids, acm), ctx),
        "standard_init": evaluate(model, W0, ctx),
        "mean_row": evaluate(model, set_rows(W0, new_ids, mu_e.expand(len(new), -1)), ctx),
    }
    for k_, v_ in res["refs"].items():
        log(f"ref {k_}: val {json.dumps({a: round(b, 3) for a, b in v_['val'].items() if a != 'per_rel'})}")

    # -------------------------------------------------------------- GD-emb ----
    P_tr = Prompts(world, new, TAUGHT, (0, 1))
    pos_of = {e: i for i, e in enumerate(new)}
    row_of_prompt = torch.tensor([pos_of[e] for e in P_tr.ent.tolist()], device=DEV)
    res["gd_emb"] = []
    bs = 256
    for init in GDE_INIT:
        for lr in GDE_LR:
            torch.manual_seed(seed)
            E = (W0[new_ids].clone() if init == "random" else mu_e.float().expand(len(new), -1).clone())
            E.requires_grad_(True)
            opt = torch.optim.Adam([E], lr=lr)
            for ep in range(1, max(GDE_EP) + 1):
                perm_ = torch.randperm(P_tr.n, device=DEV)
                for s in range(0, P_tr.n, bs):
                    b = perm_[s:s + bs]
                    W = W0.index_copy(0, new_ids, E)
                    lg = logits_at(model, P_tr.X[b], W, P_tr.pos[b])
                    loss = F.cross_entropy(lg, P_tr.y[b])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                if ep in GDE_EP:
                    ev = evaluate(model, W0.index_copy(0, new_ids, E.detach()), ctx)
                    res["gd_emb"].append(dict(init=init, lr=lr, epoch=ep, cost=ep * P_tr.n * 2, **ev))
                    log(f"GDemb {init} lr={lr} ep{ep}: val A_tr {ev['val']['A_train']:.3f} "
                        f"A_he {ev['val']['A_held']:.3f} T_der {ev['val']['T_derived']:.3f} "
                        f"C_ind {ev['val']['C_indep']:.3f}")

    # -------------------------------------------------------------- GD-all ----
    P_rep = Prompts(world, known, RELS, range(4))
    Tw = max(P_tr.X.shape[1], P_rep.X.shape[1])
    X_tr = F.pad(P_tr.X, (0, Tw - P_tr.X.shape[1]), value=world.pad)
    X_rep = F.pad(P_rep.X, (0, Tw - P_rep.X.shape[1]), value=world.pad)
    res["gd_all"] = []
    for lr in GDA_LR:
        torch.manual_seed(seed)
        m2 = copy.deepcopy(model)
        for p in m2.parameters():
            p.requires_grad_(True)
        m2.train()
        opt = torch.optim.Adam(m2.parameters(), lr=lr, betas=(0.9, 0.98))
        for ep in range(1, max(GDA_EP) + 1):
            perm_ = torch.randperm(P_tr.n, device=DEV)
            for s in range(0, P_tr.n, 128):
                b = perm_[s:s + 128]
                r_ = torch.randint(0, P_rep.n, (len(b),), device=DEV)
                X = torch.cat([X_tr[b], X_rep[r_]])
                pos = torch.cat([P_tr.pos[b], P_rep.pos[r_]])
                y = torch.cat([P_tr.y[b], P_rep.y[r_]])
                loss = F.cross_entropy(logits_at(m2, X, m2.emb.weight, pos), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if ep in GDA_EP:
                m2.eval()
                Wm = m2.emb.weight.detach()
                ev = evaluate(m2, Wm, ctx)
                rk = r_known(m2, Wm, ctx)
                res["gd_all"].append(dict(lr=lr, epoch=ep, cost=ep * P_tr.n * 2 * 3, R_known=rk, **ev))
                log(f"GDall lr={lr} ep{ep}: val A_tr {ev['val']['A_train']:.3f} A_he {ev['val']['A_held']:.3f} "
                    f"T_der {ev['val']['T_derived']:.3f} C_ind {ev['val']['C_indep']:.3f} R_known {rk:.3f}")
                m2.train()
        del m2

    # ------------------------------------------------- population size ----
    if False:
        best = max(res["lpc"], key=lambda r: r["val"]["A_held"])
        res["popsize"] = []
        for N in (300, 1000, 3000):
            sub = torch.randperm(len(known), generator=g)[:N].tolist()
            subE, subB = Epop[sub], Bpop[sub]
            pop_ents = [known[i] for i in sub]
            beta_s = class_targets(world, subB, pop_ents, TAUGHT)
            tgt_s = targets_for(world, beta_s, new, TAUGHT)
            mu_e_s, mu_b_s, K_s = lpc_gain(subE, subB, best["rho"])
            rows = mu_e_s + (tgt_s - mu_b_s) @ K_s.T
            for k in range(best["k"]):
                b = behaviour(model, set_rows(W0, new_ids, rows), world, V, new, TAUGHT)
                rows = rows + best["alpha"] * (tgt_s - b) @ K_s.T
            ev = evaluate(model, set_rows(W0, new_ids, rows), ctx)
            res["popsize"].append(dict(N=N, **ev))
            log(f"popsize N={N}: test A_tr {ev['test']['A_train']:.3f} A_he {ev['test']['A_held']:.3f} "
                f"T_der {ev['test']['T_derived']:.3f} C_ind {ev['test']['C_indep']:.3f}")

    with open(os.path.join(OUT, f"seed{seed}.json"), "w") as f:
        json.dump(res, f, indent=1)
    log("done")


if __name__ == "__main__":
    main()
