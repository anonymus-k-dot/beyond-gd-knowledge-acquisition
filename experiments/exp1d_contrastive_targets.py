"""Exp-1d: contrastive consolidation targets.

Problem found in exp1: informed-minus-uninformed state gaps are as large as the
states themselves -- they mostly encode "there is some context", not knowledge.
Contrastive target: subtract the state produced by a control document of the
same shape that is about someone else:
    delta = h(pos | this doc) - h(pos | control doc)
    target = h(pos | no context) + delta
Upper-bound test: transplant targets at the answer-producing positions ('A:' and
answer tokens, teacher-forced) of the context-free question; no weights change.
"""
import json, os, random, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "src"), ROOT]
import exp1_bioworld as E                      # noqa: E402
from infra.model import GPT                    # noqa: E402
from benchmarks.bioworld import KINDS          # noqa: E402

DEV = E.DEV


@torch.no_grad()
def tf_correct(model, W, seqs, ans_pos, targets, patch=None):
    """Teacher-forced exact match: argmax at every answer-producing position."""
    x, _ = E.to_batch(seqs, W)
    logits = model(x, patch=patch)
    rows = torch.arange(len(seqs), device=DEV)[:, None]
    pred = logits[rows, ans_pos].argmax(-1)
    return (pred == targets).all(1).float().mean().item()


def main(seed=0, n=300):
    S = E.Setup(seed)
    W = S.W
    m = GPT(len(W.itos), d=256, n_layers=6, n_heads=4, d_ff=1024).to(DEV)
    m.load_state_dict(torch.load(os.path.join(ROOT, "results", "exp1", f"base_seed{seed}.pt"), map_location=DEV))
    m.eval()
    rng = random.Random(4)
    people = S.new_val[:n]
    controls = S.new_test[:n]            # someone else's biography, same shape
    out = {}
    for kind in KINDS:
        un, inf, ctl, apos, tgt = [], [], [], [], []
        for p, c in zip(people, controls):
            q, a = W.question(p, kind)
            body = q + a[:-1]                                # teacher-forced answer tokens
            un.append(["<bos>"] + body)
            inf.append(["<bos>"] + W.bio(p, rng) + body)
            ctl.append(["<bos>"] + W.bio(c, rng) + body)
            k = len(a) - 1
            apos.append(list(range(len(q), len(q) + k)))     # positions predicting answer tokens
            tgt.append(W.ids(a[:-1]))
        apos_t = torch.tensor(apos, device=DEV)
        tgt_t = torch.tensor(tgt, device=DEV)
        off = len(inf[0]) - len(un[0])
        xu, _ = E.to_batch(un, W); xi, _ = E.to_batch(inf, W); xc, _ = E.to_batch(ctl, W)
        with torch.no_grad():
            _, ru, _ = m(xu, internals=True)
            _, ri, _ = m(xi, internals=True)
            _, rc, _ = m(xc, internals=True)
        rows = torch.arange(len(un), device=DEV)[:, None]
        res = {"no_patch": round(tf_correct(m, W, un, apos_t, tgt_t), 3)}
        gaps = {}
        for layer in range(6):
            h_u = ru[layer][rows, apos_t]
            h_i = ri[layer][rows, apos_t + off]
            h_c = rc[layer][rows, apos_t + off]
            for name, st in (("full", h_i), ("contrastive", h_u + (h_i - h_c))):
                def patch(l, h, st=st, layer=layer):
                    if l == layer:
                        h = h.clone()
                        h[rows, apos_t] = st.to(h.dtype)
                    return h
                res[f"{name}@{layer}"] = round(tf_correct(m, W, un, apos_t, tgt_t, patch), 3)
            gaps[layer] = dict(full=round((h_i - h_u).norm(dim=-1).mean().item(), 1),
                               contrastive=round((h_i - h_c).norm(dim=-1).mean().item(), 1),
                               state=round(h_u.norm(dim=-1).mean().item(), 1))
        out[kind] = dict(acc=res, gap_norms=gaps)
        print(kind, json.dumps(res), "\n   gaps", json.dumps(gaps), flush=True)
    json.dump(out, open(os.path.join(ROOT, "results", "exp1", f"contrastive_seed{seed}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
