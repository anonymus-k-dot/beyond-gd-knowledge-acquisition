"""Exp-1g: isolate the learning rule. Gradient descent is given EXACTLY the data
Self-Questioned Consolidation uses (one biography exposure + the model's own
self-asked, self-answered questions), for 1/3/10 epochs with tuned learning rate.
Compared with SQC's single closed-form write (configs from exp1f)."""
import json, os, random, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "src"), ROOT]
import exp1_bioworld as E                         # noqa: E402
import exp1e_self_questioning as Q                # noqa: E402
from infra.model import GPT                       # noqa: E402

DEV = E.DEV


def main(seed=0):
    S = E.Setup(seed)
    W = S.W
    ck = os.path.join(ROOT, "results", "exp1", f"base_seed{seed}.pt")

    def fresh():
        m = GPT(len(W.itos), d=256, n_layers=6, n_heads=4, d_ff=1024).to(DEV)
        m.load_state_dict(torch.load(ck, map_location=DEV))
        return m.eval()

    base = E.eval_all(fresh(), S, S.new_val[:50], "base")
    out = {}
    ns = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else (10, 50, 100, 250, 500)
    for n in ns:
        val, test = S.new_val[:n], S.new_test[:n]
        m0 = fresh()
        items_val = Q.self_qa_data(m0, S, val, random.Random(11))
        items_test = Q.self_qa_data(m0, S, test, random.Random(12))
        res = {}
        for ep in (1, 3, 10):
            best, lr_best = -2, None
            for lr in (3e-4, 1e-3, 3e-3):
                m = Q.gd_on_items(fresh().train(), S, items_val, ep, lr, seed=21).eval()
                s = E.score(E.eval_all(m, S, val, f"n={n} gd-selfqa/val ep={ep} lr={lr}"), base)
                if s > best:
                    best, lr_best = s, lr
            m = Q.gd_on_items(fresh().train(), S, items_test, ep, lr_best, seed=22).eval()
            res[ep] = dict(lr=lr_best, test=E.eval_all(m, S, test, f"n={n} GD-SELFQA TEST ep={ep} lr={lr_best}"))
        out[n] = res
        json.dump(out, open(os.path.join(ROOT, "results", "exp1", f"same_data_gd_seed{seed}.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
