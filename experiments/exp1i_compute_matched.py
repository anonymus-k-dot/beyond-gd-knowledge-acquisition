"""Exp-1i: compute accounting and compute-matched baselines for Write-then-Consolidate.

Cost unit: one token through a forward pass = 1; forward+backward = 3 (backward
~2x forward FLOPs). Counted by instrumenting GPT.forward (tokens = batch x length),
so every forward the methods actually run is included: self-answer decoding,
informed/uninformed consolidation passes, gradient-descent batches incl. replay.

Also runs gradient descent alone on the same self-generated data at 2 and 5 epochs
(LR tuned on validation people), filling in the compute curve between 1/3/10 (exp1g).
"""
import json, os, random, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "src"), ROOT]
import exp1_bioworld as E                         # noqa: E402
import exp1e_self_questioning as Q                # noqa: E402
from infra import model as model_mod              # noqa: E402
from lalgo.consolidation import key_second_moment  # noqa: E402

DEV = E.DEV
COUNT = {"fwd_tokens": 0, "grad": False}
_orig_forward = model_mod.GPT.forward


def counted_forward(self, idx, internals=False, patch=None):
    n = idx.shape[0] * idx.shape[1]
    COUNT["fwd_tokens"] += n * (3 if torch.is_grad_enabled() and self.training else 1)
    return _orig_forward(self, idx, internals=internals, patch=patch)


model_mod.GPT.forward = counted_forward


def cost(fn):
    COUNT["fwd_tokens"] = 0
    out = fn()
    return out, COUNT["fwd_tokens"]


def main(seed=0, ns=(100, 250, 500)):
    S = E.Setup(seed)
    W = S.W
    ck = os.path.join(ROOT, "results", "exp1", f"base_seed{seed}.pt")

    def fresh():
        m = model_mod.GPT(len(W.itos), d=256, n_layers=6, n_heads=4, d_ff=1024).to(DEV)
        m.load_state_dict(torch.load(ck, map_location=DEV))
        return m.eval()

    m0 = fresh()
    C = key_second_moment(m0, E.general_batches(S))
    base = E.eval_all(m0, S, S.new_val[:50], "base")
    wtc = json.load(open(os.path.join(ROOT, "results", "exp1", f"write_then_consolidate_seed{seed}.json")))
    out = {}
    for n in ns:
        test, val = S.new_test[:n], S.new_val[:n]
        r = {}
        # cost of the self-generated data itself (shared by GD-alone and WTC)
        items_test, c_gen = cost(lambda: Q.self_qa_data(fresh(), S, test, random.Random(12)))
        items_val = Q.self_qa_data(fresh(), S, val, random.Random(11))
        r["cost_generate_selfqa"] = c_gen
        # cost of one SQC write with the WTC-selected config (ep=3 config)
        cfg = wtc[str(n)]["3"]["cfg"]
        m = fresh()
        _, c_write = cost(lambda: Q.sqc(m, S, test, cfg["layers"], cfg["lam"], C, False, random.Random(12), S.new_val[-n:]))
        r["cost_write"] = c_write
        # cost of one GD epoch on the self-generated data (with replay)
        mg = fresh().train()
        _, c_ep = cost(lambda: Q.gd_on_items(mg, S, items_test, 1, 3e-4, seed=22))
        r["cost_gd_epoch"] = c_ep
        # GD alone at 2 and 5 epochs (accuracy), LR tuned on validation
        for ep in (2, 5):
            best, lr_best = -2, None
            for lr in (3e-4, 1e-3, 3e-3):
                m = Q.gd_on_items(fresh().train(), S, items_val, ep, lr, seed=21).eval()
                s = E.score(E.eval_all(m, S, val, f"n={n} gd-selfqa/val ep={ep} lr={lr}"), base)
                if s > best:
                    best, lr_best = s, lr
            m = Q.gd_on_items(fresh().train(), S, items_test, ep, lr_best, seed=22).eval()
            r[f"gd_ep{ep}"] = dict(lr=lr_best, test=E.eval_all(m, S, test, f"n={n} GD-SELFQA TEST ep={ep}"))
        out[n] = r
        print("COST", n, json.dumps({k: v for k, v in r.items() if k.startswith("cost")}), flush=True)
        json.dump(out, open(os.path.join(ROOT, "results", "exp1", f"compute_matched_seed{seed}.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    ns = tuple(int(v) for v in sys.argv[2].split(",")) if len(sys.argv) > 2 else (100, 250, 500)
    main(seed, ns)
