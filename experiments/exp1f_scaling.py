"""Exp-1f: how many new people can one round of Self-Questioned Consolidation learn
before interference wins? Compared with gradient-descent fine-tuning on the same
people. Config selected on validation people of the same count; test reported."""
import json, os, random, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "src"), ROOT]
import exp1_bioworld as E                         # noqa: E402
import exp1e_self_questioning as Q                # noqa: E402
from infra.model import GPT                       # noqa: E402
from lalgo.consolidation import key_second_moment  # noqa: E402

DEV = E.DEV


class A:  # minimal args for gd_finetune
    batch = 128


def main(seed=0):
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
    del m0
    out = {}
    grid = [dict(layers=b, lam=lam) for b in ([4], [3, 4], [2, 3, 4]) for lam in (1e3, 3e3, 1e4, 3e4)]
    ns = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else (10, 50, 100, 250, 500)
    for n in ns:
        val, test = S.new_val[:n], S.new_test[:n]
        best, cfg_best = -2, None
        for cfg in grid:
            m = fresh()
            Q.sqc(m, S, val, cfg["layers"], cfg["lam"], C, False, random.Random(11), S.new_test[-n:])
            r = E.eval_all(m, S, val, f"n={n} sqc/val {cfg}")
            s = E.score(r, base)
            if s > best:
                best, cfg_best = s, cfg
        m = fresh()
        Q.sqc(m, S, test, cfg_best["layers"], cfg_best["lam"], C, False, random.Random(12), S.new_val[-n:])
        sq = E.eval_all(m, S, test, f"n={n} SQC TEST {cfg_best}")
        gd = {}
        for Ex in (1, 3, 10):
            best_g, r_best = -2, None
            for lr in (3e-4, 1e-3, 3e-3):
                mg = E.gd_finetune(fresh().train(), S, val, Ex, lr, A, seed=21).eval()
                r = E.eval_all(mg, S, val, f"n={n} gd/val E={Ex} lr={lr}")
                s = E.score(r, base)
                if s > best_g:
                    best_g, lr_best = s, lr
            mg = E.gd_finetune(fresh().train(), S, test, Ex, lr_best, A, seed=22).eval()
            gd[Ex] = dict(lr=lr_best, test=E.eval_all(mg, S, test, f"n={n} GD TEST E={Ex} lr={lr_best}"))
        out[n] = dict(sqc=dict(cfg=cfg_best, test=sq), gd=gd)
        json.dump(out, open(os.path.join(ROOT, "results", "exp1", f"scaling_seed{seed}.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
