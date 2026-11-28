"""Exp-1h: Write-then-Consolidate.

Fast system: one closed-form Self-Questioned Consolidation write (no gradients).
Slow system: gradient descent on the same self-generated data (with replay) for a
few epochs. Question: does the write let gradient descent reach its 10-epoch
accuracy in 1-3 epochs? Compared against gradient descent alone (exp1g).
Selection on validation people, report on test people."""
import json, os, random, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "src"), ROOT]
import exp1_bioworld as E                         # noqa: E402
import exp1e_self_questioning as Q                # noqa: E402
from infra.model import GPT                       # noqa: E402
from lalgo.consolidation import key_second_moment  # noqa: E402

DEV = E.DEV


def main(seed=0, ns=(100, 250, 500)):
    S = E.Setup(seed)
    W = S.W
    ck = os.path.join(ROOT, "results", "exp1", f"base_seed{seed}.pt")

    def fresh():
        m = GPT(len(W.itos), d=256, n_layers=6, n_heads=4, d_ff=1024).to(DEV)
        m.load_state_dict(torch.load(ck, map_location=DEV))
        return m.eval()

    m0 = fresh()
    C = key_second_moment(m0, E.general_batches(S))
    base = E.eval_all(m0, S, S.new_val[:50], "base")
    out = {}
    for n in ns:
        val, test = S.new_val[:n], S.new_test[:n]
        items = {"val": Q.self_qa_data(m0, S, val, random.Random(11)),
                 "test": Q.self_qa_data(m0, S, test, random.Random(12))}
        res = {}
        for ep in (1, 3):
            best, best_cfg = -2, None
            for layers in ([1, 2, 3, 4, 5],):
                for lam in (3e3, 1e4):
                    for lr in (3e-4, 1e-3):
                        m = fresh()
                        Q.sqc(m, S, val, layers, lam, C, False, random.Random(11), S.new_test[-n:])
                        m = Q.gd_on_items(m.train(), S, items["val"], ep, lr, seed=21).eval()
                        r = E.eval_all(m, S, val, f"n={n} wtc/val ep={ep} {layers} lam={lam} lr={lr}")
                        s = E.score(r, base)
                        if s > best:
                            best, best_cfg = s, (layers, lam, lr)
            layers, lam, lr = best_cfg
            m = fresh()
            Q.sqc(m, S, test, layers, lam, C, False, random.Random(12), S.new_val[-n:])
            after_write = E.eval_all(m, S, test, f"n={n} WTC TEST write-only")
            m = Q.gd_on_items(m.train(), S, items["test"], ep, lr, seed=22).eval()
            res[ep] = dict(cfg=dict(layers=layers, lam=lam, lr=lr), after_write=after_write,
                           test=E.eval_all(m, S, test, f"n={n} WTC TEST ep={ep} {best_cfg}"))
        out[n] = res
        json.dump(out, open(os.path.join(ROOT, "results", "exp1", f"write_then_consolidate_seed{seed}.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    ns = tuple(int(v) for v in sys.argv[2].split(",")) if len(sys.argv) > 2 else (100, 250, 500)
    main(seed, ns)
