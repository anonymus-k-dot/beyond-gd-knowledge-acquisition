"""Exp-1b diagnostic: where does in-context knowledge live, in a form the
no-context pathway can use?

For new people, run the question with the biography in context (informed) and
without (uninformed). Transplant informed residual states into the uninformed run
at a chosen layer, at one of:
  entity   the entity's last token in the question
  answer   the 'A:' token
  all      every question position (QF / Transmuting upper bound)
and measure no-context accuracy. No weights change.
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
def run(model, S, people, layer, where, seed=5):
    W, rng = S.W, random.Random(seed)
    res = {}
    for kind in KINDS:
        prompts, answers, states, poss = [], [], [], []
        for p in people:
            q, a = W.question(p, kind)
            bio = W.bio(p, rng)
            ent_last = (p["suf"] if kind == "rev" else p["l"])
            qpos = {"entity": [q.index(ent_last)], "answer": [len(q) - 1], "all": list(range(len(q)))}[where]
            xi, _ = E.to_batch([["<bos>"] + bio + q], W)
            _, resid, _ = model(xi, internals=True)
            off = 1 + len(bio)
            states.append(resid[layer][0, [off + j for j in qpos]])
            poss.append([1 + j for j in qpos])
            prompts.append(["<bos>"] + q)
            answers.append(a)

        def make_patch(idxs):
            st = torch.stack([states[i] for i in idxs])            # (n, P, D)
            ps = torch.tensor([poss[i] for i in idxs], device=DEV)  # (n, P)
            rows = torch.arange(len(idxs), device=DEV)[:, None].expand_as(ps)

            def f(l, x):
                if l == layer:
                    x = x.clone()
                    x[rows, ps] = st.to(x.dtype)
                return x
            return f
        res[kind] = round(E.answer_acc(model, W, prompts, answers, patch=make_patch), 3)
    return res


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    S = E.Setup(seed)
    m = GPT(len(S.W.itos), d=256, n_layers=6, n_heads=4, d_ff=1024).to(DEV)
    m.load_state_dict(torch.load(os.path.join(ROOT, "results", "exp1", f"base_seed{seed}.pt"), map_location=DEV))
    m.eval()
    people = S.new_val[:300]
    out = {}
    for where in ("entity", "answer", "all"):
        out[where] = {l: run(m, S, people, l, where) for l in range(6)}
        print(where, json.dumps(out[where]), flush=True)
    json.dump(out, open(os.path.join(ROOT, "results", "exp1", f"where_seed{seed}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
