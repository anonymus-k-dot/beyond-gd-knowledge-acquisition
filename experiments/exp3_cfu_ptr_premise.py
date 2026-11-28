"""CFU v2 premise: is the entity's OWN last-token state (at a middle layer) a wording-invariant
key? Signatures from training wordings; held-out wordings ranked by the cumulative max over
positions of the match score (the pointer read). Also reports the separation from negatives.
Seed 0, validation people; no weights changed."""
import json, os, sys
import torch
from exp2_common import llm, Data, Evaluator, OUT, qa_prompt, replay_pool
from benchmarks.fictionworld import RELS, questions

n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
tok, m = llm.load(fp32=())
ev = Evaluator(tok, m)
D = Data(tok, m, 0, n)
pool = replay_pool(tok, m)
layers = [4, 8, 12, 16]


def span_last_token(text, sub):
    """Token index of the last token overlapping the first occurrence of `sub` in `text`."""
    enc = tok(text, return_offsets_mapping=True)
    a = text.index(sub)
    b = a + len(sub)
    last = None
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        if s < b and e > a:
            last = i
    return enc["input_ids"], last


def build(heldout):
    seqs, ent_pos, ent = [], [], []
    for i, p in enumerate(D.people["val"]):
        for rel in RELS:
            mention = p["company"] if rel == "reverse" else p["name"]
            for q in questions(p, rel, heldout):
                ids, j = span_last_token(qa_prompt(q), mention)
                seqs.append(ids)
                ent_pos.append(j)
                ent.append(i + (n if rel == "reverse" else 0))
    return seqs, ent_pos, torch.tensor(ent)


def states(seqs, pos_lists):
    out = {l: [] for l in layers}
    for s in range(0, len(seqs), 128):
        H, _ = llm.capture(m, seqs[s:s + 128], pos_lists[s:s + 128], layers, want_keys=False)
        for l in layers:
            out[l].append(H[l].cpu())
    return {l: torch.cat(v) for l, v in out.items()}


tr_seqs, tr_pos, tr_ent = build(False)
ho_seqs, ho_pos, ho_ent = build(True)
Str = states(tr_seqs, [[p] for p in tr_pos])
# held-out: every position of the question (the pointer reads them all), to test the cumulative max
Sho_all = states(ho_seqs, [list(range(len(s))) for s in ho_seqs])
neg_seqs = [c[0] for c in pool["qa"][:400]] + ev.S["cov_samples"][:100]
Sneg = states(neg_seqs, [list(range(len(s))) for s in neg_seqs])
res = {}
for l in layers:
    X = Str[l].double()
    G = Sneg[l].double()
    A = torch.cat([X, G])
    mu = A.mean(0)
    S = torch.cov(A.T)
    S += 1e-3 * S.diagonal().mean() * torch.eye(S.shape[0], dtype=torch.double)
    w, V = torch.linalg.eigh(S)
    W = V @ torch.diag(w.clamp_min(1e-10) ** -0.5) @ V.T
    E = int(tr_ent.max()) + 1
    Xt = (X - mu) @ W
    phi = torch.stack([Xt[tr_ent == e].mean(0) for e in range(E)])
    phi = phi / phi.norm(dim=1, keepdim=True)
    # held-out: per question, max over positions of each entity's score
    Ht = (Sho_all[l].double() - mu) @ W
    sc = Ht @ phi.T
    lens = [len(s) for s in ho_seqs]
    maxes = torch.stack([c.max(0).values for c in torch.split(sc, lens)])     # (Q, E)
    rank1 = float((maxes.argmax(1) == ho_ent).double().mean())
    own = maxes[torch.arange(len(ho_ent)), ho_ent]
    # negatives: per-sequence max over positions of the best entity score
    Gt = (G - mu) @ W
    gl = [len(s) for s in neg_seqs]
    neg_max = torch.stack([c.max(0).values.max() for c in torch.split(Gt @ phi.T, gl)])
    sep = float((own > torch.quantile(neg_max, 0.99)).double().mean())
    res[l] = dict(rank1_heldout=rank1, own_median=float(own.median()), neg_p99=float(torch.quantile(neg_max, 0.99)),
                  frac_own_above_neg_p99=sep)
    print(l, json.dumps(res[l]), flush=True)
json.dump(res, open(os.path.join(OUT, f"cfu_ptr_premise_n{n}.json"), "w"), indent=1)
