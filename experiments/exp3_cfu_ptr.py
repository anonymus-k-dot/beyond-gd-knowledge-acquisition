"""Exp-3c: CFU v2 (pointer entity factor, docs/04 §9). Same world/data/evaluator as Exp-2.
Config chosen on validation people per retention regime; test reported.
usage: python exp3_cfu_ptr.py SEED N"""
import json, os, sys, time
from functools import partial
import torch
from exp2_common import llm, Data, Evaluator, OUT, score, replay_pool
from benchmarks.fictionworld import RELS
from lalgo.cfu import CFUPointer

SEED, N = int(sys.argv[1]), int(sys.argv[2])
KMAX, LR_ = 8, 23
PER_ENTITY = os.environ.get("CFU_PER_ENTITY") == "1"
path = os.path.join(OUT, f"cfu_ptr{'_pe' if PER_ENTITY else ''}_seed{SEED}_n{N}.json")
R = json.load(open(path)) if os.path.exists(path) else {}
t0 = time.time()
tok, m = llm.load(fp32=())          # forward-only: no matrix is trained or written
ev = Evaluator(tok, m)
ev.nll = partial(ev.nll, bs=8, sub=2)
D = Data(tok, m, SEED, N)
pool = replay_pool(tok, m)
gamma_f = m.model.norm.weight.float()
E_tok = m.lm_head.weight
tok_norm = (gamma_f[None] * E_tok.float()).norm(dim=1)


def mention_end(q_ids, mention):
    text = tok.decode(q_ids)
    enc = tok(text, return_offsets_mapping=True)
    assert enc["input_ids"] == q_ids, "tokenization round trip failed"
    a = text.index(mention)
    b = a + len(mention)
    return max(i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < b and e > a)


def collect(split, les):
    people = D.people[split]
    seqs, pos, ent_e, ment = [], [], [], []
    ent_r, relk, toks = [], [], []
    for r in D.cache[split]["recs"]:
        p = people[r["i"]]
        mention = p["company"] if r["rel"] == "reverse" else p["name"]
        e = r["i"] + (N if r["rel"] == "reverse" else 0)
        s = r["q"] + r["a"] + [llm.NL]
        ks = list(range(len(r["a"]) + 1))
        seqs.append(s)
        ment.append(mention_end(r["q"], mention))
        ent_e.append(e)
        pos.append([len(r["q"]) - 1 + k for k in ks])
        ent_r += [e] * len(ks)
        relk += [RELS.index(r["rel"]) * KMAX + min(k, KMAX - 1) for k in ks]
        toks += [s[len(r["q"]) + k] for k in ks]
    Xe = {l: [] for l in les}
    Xr, fin = [], []
    llm.FLOPS.reset()
    for s0 in range(0, len(seqs), 64):
        ch = slice(s0, s0 + 64)
        H, _ = llm.capture(m, seqs[ch], [[p] for p in ment[ch]], sorted(les), want_keys=False)
        llm.FLOPS.c.pop("_last")             # the mention states come from the same pass as below
        for l in les:
            Xe[l].append(H[l].cpu())
        H, _ = llm.capture(m, seqs[ch], pos[ch], [LR_, 23] if LR_ != 23 else [23], want_keys=False)
        llm.FLOPS.add("cfu_build", llm.FLOPS.c.pop("_last"))
        Xr.append(H[LR_].cpu())
        fin.append(H[23].cpu())
    return ({l: torch.cat(v) for l, v in Xe.items()}, torch.tensor(ent_e), torch.cat(Xr), torch.tensor(ent_r),
            torch.tensor(relk), torch.tensor(toks), torch.cat(fin), llm.FLOPS.c["cfu_build"])


NEG_SEQS = [c[0] for c in pool["qa"][:400]] + ev.S["cov_samples"][:100]


NEG_FLOPS = {}


def neg_states(layer, all_pos=True):
    """Calibration negatives. Their forward pass is part of CFU's learning cost (one pass up to
    the deepest layer used, counted once)."""
    out, fl = [], 0.0
    for s0 in range(0, len(NEG_SEQS), 50):
        ch = NEG_SEQS[s0:s0 + 50]
        H, _ = llm.capture(m, ch, [list(range(len(c))) for c in ch], [layer], want_keys=False)
        llm.FLOPS.c.pop("_last")
        fl += llm.FLOPS.body(len(ch), max(len(c) for c in ch), layers=24)
        out.append(H[layer].cpu())
    NEG_FLOPS["pass"] = fl
    return torch.cat(out)


def whiten(X, G):
    A = torch.cat([X, G]).double()
    mu = A.mean(0)
    S = torch.cov(A.T)
    S += 1e-3 * S.diagonal().mean() * torch.eye(S.shape[0], dtype=torch.double)
    w, V = torch.linalg.eigh(S)
    return mu, V @ torch.diag(w.clamp_min(1e-10) ** -0.5) @ V.T


NEG = {}
lens = [len(c) for c in NEG_SEQS]


def run(split, le, margin, data):
    key = f"{split}/LE{le}/M{margin}"
    if key in R:
        return R[key]
    Xe, ent_e, Xr, ent_r, relk, toks, fin, fl = data
    for l in (le, LR_):
        if l not in NEG:
            NEG[l] = neg_states(l)
    mu_e, W_e = whiten(Xe[le], NEG[le])
    mu_r, W_r = whiten(Xr, NEG[LR_][::4])
    bank = CFUPointer(m, le, LR_, mu_e, W_e, mu_r, W_r, margin=margin, per_entity=PER_ENTITY)

    def neg_max(b):
        sc = b.entity_scores(NEG[le].to(llm.DEV))
        return torch.stack([c.max(0).values.max() for c in torch.split(sc, lens)])

    rms_med = float(fin.float().pow(2).mean(1).sqrt().median())
    info = bank.build(Xe[le], ent_e, Xr, ent_r, relk, toks, neg_max, tok_norm, rms_med)
    U = gamma_f * E_tok[bank.unit_tok].float()
    bank.attach(U / U.norm(dim=1, keepdim=True))
    try:
        met = ev.val(m, D) if split == "val" else ev.test(m, D)
    finally:
        bank.detach()
    R[key] = dict(metrics=met, info=info, tflop=dict(cfu_build=(fl + info["flops"]) / 1e12,
                                                     cfu_negatives=NEG_FLOPS.get("pass", 0.0) / 1e12))
    json.dump(R, open(path, "w"), indent=1)
    extra = f" heldout {met['heldout']['mean']:.3f}" if "heldout" in met else ""
    print(f"{key}: train {met['train']['mean']:.3f}{extra} facts {met['facts']:.3f} gate_own_med {info['own_gate_median']:.2f}"
          f" p10 {info['own_gate_p10']:.2f} gate_neg_p99 {info['neg_gate_p99']:.3f} units {info['units']}"
          f" TFLOP {sum(R[key]['tflop'].values()):.1f} [{time.time()-t0:.0f}s]", flush=True)
    return R[key]


base_facts = {"val": ev.facts(m, "val"), "test": ev.facts(m, "test")}
if "base_test" not in R:
    R["base_test"] = ev.test(m, D)        # floors on the same people: no-context acc, ICL, facts, kl=0
    json.dump(R, open(path, "w"), indent=1)
LES = [4, 8]
dv = collect("val", LES)
grid = [(le, mg) for le in LES for mg in (12.0, 24.0, 48.0)]
for c in grid:
    run("val", *c, dv)
sel = {reg: max(grid, key=lambda c: score(R[f"val/LE{c[0]}/M{c[1]}"]["metrics"], base_facts["val"], tol=tol))
       for reg, tol in {"strict": 0.03, "none": 1.0}.items()}
R["selected"] = {k: list(v) for k, v in sel.items()}
json.dump(R, open(path, "w"), indent=1)
for reg, c in sel.items():
    run("test", *c, collect("test", [c[0]]))
print("DONE", f"{time.time()-t0:.0f}s", flush=True)


if os.environ.get("DIAG_ICL") == "1":
    # Diagnostic only (design frozen): do ICL prompts about UNSEEN people open learned entities' gates?
    from benchmarks.fictionworld import answer, questions, qa_prompt
    c = sel["none"]
    data = collect("test", [c[0]])
    Xe, ent_e, Xr, ent_r, relk, toks, fin, fl = data
    for l in (c[0], LR_):
        if l not in NEG:
            NEG[l] = neg_states(l)
    mu_e, W_e = whiten(Xe[c[0]], NEG[c[0]])
    mu_r, W_r = whiten(Xr, NEG[LR_][::4])
    bank = CFUPointer(m, c[0], LR_, mu_e, W_e, mu_r, W_r, margin=c[1], per_entity=True)

    def neg_max(b):
        sc = b.entity_scores(NEG[c[0]].to(llm.DEV))
        return torch.stack([x.max(0).values.max() for x in torch.split(sc, lens)])

    bank.build(Xe[c[0]], ent_e, Xr, ent_r, relk, toks, neg_max, tok_norm, float(fin.float().pow(2).mean(1).sqrt().median()))
    U = gamma_f * E_tok[bank.unit_tok].float()
    prompts, golds = [], []
    for i, p in enumerate(D.people["icl"]):
        ctx = D.ctx_ids("icl", i)
        for rel in RELS:
            prompts.append(ctx + tok(qa_prompt(questions(p, rel)[0])).input_ids)
            golds.append(answer(p, rel))
    base_gen = llm.greedy(m, tok, prompts)
    bank.attach(U / U.norm(dim=1, keepdim=True))
    gates = []
    for s0 in range(0, len(prompts), 32):
        ch = prompts[s0:s0 + 32]
        x, att = llm.pad_right(ch)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            m.model(input_ids=x, attention_mask=att)
        g = bank.state["gate"]                                    # (B, T, E)
        for j, pr in enumerate(ch):
            gates.append(float(g[j, len(pr) - 1].max()))
    cfu_gen = llm.greedy(m, tok, prompts)
    bank.detach()
    rows = [(llm.contains(tok, b, a), llm.contains(tok, cg, a), gt) for b, cg, a, gt in zip(base_gen, cfu_gen, golds, gates)]
    broke = [r for r in rows if r[0] and not r[1]]
    kept = [r for r in rows if r[0] and r[1]]
    import statistics as st
    out = dict(n=len(rows), base_acc=sum(r[0] for r in rows) / len(rows), cfu_acc=sum(r[1] for r in rows) / len(rows),
               broken=len(broke), median_maxgate_broken=st.median([r[2] for r in broke]) if broke else None,
               median_maxgate_kept=st.median([r[2] for r in kept]) if kept else None,
               frac_broken_with_gate_gt_0p5=sum(r[2] > 0.5 for r in broke) / max(1, len(broke)),
               frac_kept_with_gate_gt_0p5=sum(r[2] > 0.5 for r in kept) / max(1, len(kept)))
    print("DIAG_ICL", json.dumps(out), flush=True)
    R["diag_icl"] = out
    json.dump(R, open(path, "w"), indent=1)


if os.environ.get("DIAG_OFFSCHEMA") == "1":
    # Diagnostic only (design frozen): questions about LEARNED people on relations never learned.
    # Leakage = the answer contains one of that person's learned attribute strings.
    from benchmarks.fictionworld import qa_prompt
    OFF = ["What is {n}'s favorite food?", "How old is {n}?", "What languages does {n} speak?",
           "Who is {n}'s best friend?", "What car does {n} drive?"]
    c = sel["none"]
    Xe, ent_e, Xr, ent_r, relk, toks, fin, fl = collect("test", [c[0]])
    for l in (c[0], LR_):
        if l not in NEG:
            NEG[l] = neg_states(l)
    mu_e, W_e = whiten(Xe[c[0]], NEG[c[0]])
    mu_r, W_r = whiten(Xr, NEG[LR_][::4])
    bank = CFUPointer(m, c[0], LR_, mu_e, W_e, mu_r, W_r, margin=c[1], per_entity=True)

    def neg_max(b):
        sc = b.entity_scores(NEG[c[0]].to(llm.DEV))
        return torch.stack([x.max(0).values.max() for x in torch.split(sc, lens)])

    bank.build(Xe[c[0]], ent_e, Xr, ent_r, relk, toks, neg_max, tok_norm, float(fin.float().pow(2).mean(1).sqrt().median()))
    U = gamma_f * E_tok[bank.unit_tok].float()
    prompts, attrs = [], []
    for p in D.people["test"]:
        for t in OFF:
            prompts.append(tok(qa_prompt(t.format(n=p["name"]))).input_ids)
            attrs.append([p["city"], p["job"], p["instrument"], p["company"]])
    base_gen = llm.greedy(m, tok, prompts)
    bank.attach(U / U.norm(dim=1, keepdim=True))
    cfu_gen = llm.greedy(m, tok, prompts)
    bank.detach()
    leak = lambda gens: sum(llm.contains(tok, g, a) for g, a in zip(gens, attrs)) / len(gens)
    out = dict(n=len(prompts), leak_base=leak(base_gen), leak_cfu=leak(cfu_gen),
               examples=[(tok.decode(prompts[i][-20:]), tok.decode(base_gen[i]), tok.decode(cfu_gen[i])) for i in range(0, 40, 8)])
    print("DIAG_OFFSCHEMA", json.dumps(out), flush=True)
    R["diag_offschema"] = out
    json.dump(R, open(path, "w"), indent=1)
