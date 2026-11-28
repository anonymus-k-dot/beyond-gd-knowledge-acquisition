"""Exp-1c: can in-context knowledge be translated into the model's own storage format?

The model already knows some people in both directions (trained reverse questions).
For them we observe, at the project-code token:
  p(Y) = parametric state (no context) minus the state an unknown code would have
  d(Y) = in-context state (biography in context) minus the parametric state
Fit a closed-form linear translator T with p ~ T d over known people. For a NEW
person X:
  target(X) = uninformed(X) + T (in-context(X) - uninformed(X))
and transplant target(X) into the context-free reverse question. No weights change;
this is the upper bound for a translated consolidation write.

Controls: untranslated in-context state; shuffled translator (T fit on mismatched
pairs); known person's state (where does parametric reverse knowledge live?).
"""
import json, os, random, sys
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "src"), ROOT]
import exp1_bioworld as E                      # noqa: E402
from infra.model import GPT                    # noqa: E402

DEV = E.DEV


@torch.no_grad()
def states_at(model, W, seqs, pos):
    x, _ = E.to_batch(seqs, W)
    _, resid, _ = model(x, internals=True)
    return torch.stack([r[torch.arange(len(seqs)), pos].float() for r in resid])  # (L, N, D)


def ridge(X, Y, lam):
    A = X.T @ X + lam * torch.eye(X.shape[1], device=X.device)
    return torch.linalg.solve(A, X.T @ Y)


def code_onehot(W, people):
    pre = torch.tensor([W.pre.index(p["pre"]) for p in people], device=DEV)
    suf = torch.tensor([W.suf.index(p["suf"]) for p in people], device=DEV)
    return torch.cat([F.one_hot(pre, len(W.pre)), F.one_hot(suf, len(W.suf)),
                      torch.ones(len(people), 1, device=DEV, dtype=torch.long)], 1).float()


def main(seed=0, context="question"):
    S = E.Setup(seed)
    W = S.W
    m = GPT(len(W.itos), d=256, n_layers=6, n_heads=4, d_ff=1024).to(DEV)
    m.load_state_dict(torch.load(os.path.join(ROOT, "results", "exp1", f"base_seed{seed}.pt"), map_location=DEV))
    m.eval()
    rng = random.Random(3)

    def prompts(people, with_bio):
        seqs, pos = [], []
        for p in people:
            q, _ = W.question(p, "rev")
            if context == "neutral":
                q = [p["pre"], p["suf"]]
            bio = W.bio(p, rng) if with_bio else []
            seqs.append(["<bos>"] + bio + q)
            pos.append(len(bio) + 1 + q.index(p["suf"]))
        return seqs, torch.tensor(pos, device=DEV)

    known, new = S.known_qa, S.new_val
    unk_tr, unk_te = S.new_test[:400], S.new_val   # unknown codes for the 'unknown state' model
    out = {}
    for layer in range(6):
        hp_known = states_at(m, W, *prompts(known, False))[layer]
        hc_known = states_at(m, W, *prompts(known, True))[layer]
        hu_unk = states_at(m, W, *prompts(unk_tr, False))[layer]
        B = ridge(code_onehot(W, unk_tr), hu_unk, 1.0)                 # unknown-code state model
        p = hp_known - code_onehot(W, known) @ B                        # parametric knowledge
        d = hc_known - hp_known                                         # in-context addition
        T = ridge(d, p, 10.0)
        T_shuf = ridge(d[torch.randperm(len(d))], p, 10.0)

        hu_new = states_at(m, W, *prompts(new, False))[layer]
        hc_new = states_at(m, W, *prompts(new, True))[layer]
        cands = {"untranslated": hc_new,
                 "translated": hu_new + (hc_new - hu_new) @ T,
                 "shuffled_T": hu_new + (hc_new - hu_new) @ T_shuf}
        # evaluation: context-free reverse question for the new people
        qs, pos = [], []
        for x in new:
            q, a = W.question(x, "rev")
            qs.append(["<bos>"] + q)
            pos.append(1 + q.index(x["suf"]))
        answers = [W.question(x, "rev")[1] for x in new]
        res = {}
        for name, st in cands.items():
            def make_patch(idxs, st=st):
                rows = torch.arange(len(idxs), device=DEV)
                ps = torch.tensor([pos[i] for i in idxs], device=DEV)
                vals = st[idxs]

                def f(l, h):
                    if l == layer:
                        h = h.clone()
                        h[rows, ps] = vals.to(h.dtype)
                    return h
                return f
            res[name] = round(E.answer_acc(m, W, qs, answers, patch=make_patch), 3)
        res["fit_r2"] = round(1 - ((d @ T - p) ** 2).sum().item() / ((p - p.mean(0)) ** 2).sum().item(), 3)
        out[layer] = res
        print(layer, json.dumps(res), flush=True)
    json.dump(out, open(os.path.join(ROOT, "results", "exp1", f"translate_{context}_seed{seed}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, sys.argv[2] if len(sys.argv) > 2 else "question")
