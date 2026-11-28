"""Exp-3: CFU premise test (docs/04 §6.3, C-kill-1).

Are (entity, relation) identities linearly present, wording-invariantly, at the
answer-producing position of the model's own questions WITHOUT the document?
Signatures are estimated on TRAINING wordings only; ranking is tested on HELD-OUT wordings.
Seed 0, validation people only. No weights are changed."""
import json, os, sys
import torch
from exp2_common import llm, Data, Evaluator, OUT, qa_prompt
from benchmarks.fictionworld import RELS, questions

n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
tok, m = llm.load()
ev = Evaluator(tok, m)
D = Data(tok, m, 0, n)
people = D.people["val"]
layers = [12, 16, 19, 21, 23]


def states(prompts):
    """Residual after each layer at the last prompt token (predicts the first answer token)."""
    out = {l: [] for l in layers}
    for s in range(0, len(prompts), 128):
        ch = prompts[s:s + 128]
        H, _ = llm.capture(m, ch, [[len(p) - 1] for p in ch], layers, want_keys=False)
        for l in layers:
            out[l].append(H[l].cpu())
    return {l: torch.cat(v) for l, v in out.items()}


def build(heldout):
    P, E, R = [], [], []
    for i, p in enumerate(people):
        for ri, rel in enumerate(RELS):
            for q in questions(p, rel, heldout):
                P.append(tok(qa_prompt(q)).input_ids)
                E.append(i)
                R.append(ri)
    return P, torch.tensor(E), torch.tensor(R)


Ptr, Etr, Rtr = build(False)
Pho, Eho, Rho = build(True)
Str, Sho = states(Ptr), states(Pho)
# general-text residuals for the whitening statistics (last-token-like positions: all positions)
gen = []
for s in range(0, 100, 25):
    ch = ev.S["cov_samples"][s:s + 25]
    H, _ = llm.capture(m, ch, [list(range(10, len(c), 8)) for c in ch], layers, want_keys=False)
    gen.append({l: H[l].cpu() for l in layers})
res = {}
for l in layers:
    X = Str[l].double()
    G = torch.cat([g[l] for g in gen]).double()
    allx = torch.cat([X, G])
    mu = X.mean(0)
    Sig = torch.cov(allx.T) + 1e-3 * torch.eye(allx.shape[1], dtype=torch.double) * torch.cov(allx.T).diagonal().mean()
    ev_, evec = torch.linalg.eigh(Sig)
    W = evec @ torch.diag(ev_.clamp_min(1e-8) ** -0.5) @ evec.T          # Sigma^{-1/2}
    Xt = (X - mu) @ W
    Ht = (Sho[l].double() - mu) @ W
    # relation signature first, then entity signature from relation-centred states
    psi = torch.stack([Xt[Rtr == r].mean(0) for r in range(len(RELS))])
    Xc = Xt - psi[Rtr]
    phi = torch.stack([Xc[Etr == e].mean(0) for e in range(len(people))])
    phi_n = phi / phi.norm(dim=1, keepdim=True)
    psi_n = psi / psi.norm(dim=1, keepdim=True)
    Hc = Ht - psi[Rho]                       # (uses true relation only to centre; reported separately below)
    ent_rank1_ho = float(((Ht @ phi_n.T).argmax(1) == Eho).double().mean())
    ent_rank1_ho_c = float(((Hc @ phi_n.T).argmax(1) == Eho).double().mean())
    ent_rank1_tr = float(((Xt @ phi_n.T).argmax(1) == Etr).double().mean())
    rel_ho = float(((Ht @ psi_n.T).argmax(1) == Rho).double().mean())
    # per-relation breakdown on held-out wording (entity ranking, uncentred)
    per_rel = {RELS[r]: float(((Ht[Rho == r] @ phi_n.T).argmax(1) == Eho[Rho == r]).double().mean()) for r in range(len(RELS))}
    res[l] = dict(entity_rank1_train=ent_rank1_tr, entity_rank1_heldout=ent_rank1_ho,
                  entity_rank1_heldout_relcentred=ent_rank1_ho_c, relation_acc_heldout=rel_ho, per_rel_heldout=per_rel)
    print(l, json.dumps(res[l]), flush=True)
json.dump(res, open(os.path.join(OUT, f"cfu_premise_n{n}.json"), "w"), indent=1)
