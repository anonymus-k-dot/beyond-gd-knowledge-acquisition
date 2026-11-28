"""Exp-2 pilot (v2): LR range, GD trainable set, write band/lambda, and write+1 epoch.
Seed 0, validation people only (test people are never touched here)."""
import json, os, sys, time
import torch
from exp2_common import llm, Data, Evaluator, OUT

n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
part = sys.argv[2] if len(sys.argv) > 2 else "all"
t0 = time.time()
tok, m = llm.load(fp32=("gate_proj", "up_proj", "down_proj") if part == "mlp" else ("down_proj",))
snap = llm.mlp_snapshot(m)
ev = Evaluator(tok, m)
D = Data(tok, m, 0, n)
items, groups = D.items("val"), D.groups("val")
path = os.path.join(OUT, f"pilot2_n{n}_{part}.json")
log = {"base": ev.val(m, D), "gen_tflop": D.cache["gen_flops_val"] / 1e12, "self_acc": D.cache["val"]["self_acc"]}
print("base", json.dumps(log["base"]), flush=True)


def rec(name, extra=None, t=None):
    v = ev.val(m, D)
    log[name] = dict(val=v, tflop={k: round(x / 1e12, 2) for k, x in llm.FLOPS.c.items()},
                     wall={k: round(x, 1) for k, x in llm.FLOPS.wall.items()}, extra=extra,
                     sec=None if t is None else round(time.time() - t, 1))
    print(name, json.dumps(v["train"]), "facts", round(v["facts"], 3), "TFLOP", log[name]["tflop"],
          f"{time.time()-t0:.0f}s", flush=True)
    json.dump(log, open(path, "w"), indent=1)


def fresh():
    llm.mlp_restore(m, snap)
    llm.FLOPS.reset()


if part in ("all", "gd"):
    for lr in (3e-6, 1e-5, 3e-5):
        fresh()
        t = time.time()
        llm.gd(m, items, 3, lr, "down_all", on_epoch=lambda e: rec(f"gd down_all 3ep-cosine lr{lr} @ep{e}", t=t))
if part == "mlp":
    for lr in (3e-6, 1e-5):
        fresh()
        t = time.time()
        llm.gd(m, items, 3, lr, "mlp_mid", on_epoch=lambda e: rec(f"gd mlp_mid 3ep-cosine lr{lr} @ep{e}", t=t))
if part in ("all", "write"):
    bands = {"b4-15": list(range(4, 16)), "b2-21": list(range(2, 22)), "b8-15": list(range(8, 16))}
    llm.FLOPS.reset()
    C = llm.key_cov(m, ev.S["cov_samples"], list(range(2, 22)))
    log["cov_tflop"] = llm.FLOPS.c["cov"] / 1e12
    print("cov TFLOP", log["cov_tflop"], flush=True)
    for bname, band in bands.items():
        for lam in (0.1, 1.0, 10.0):
            fresh()
            t = time.time()
            st = llm.write(m, groups, band, C, lam)
            rec(f"write {bname} lam{lam}", extra={str(k): v for k, v in st.items()}, t=t)
            if bname == "b4-15" and lam == 1.0:
                for lr in (1e-5, 3e-5):
                    fresh()
                    llm.write(m, groups, band, C, lam)
                    llm.gd(m, items, 1, lr, "down_all")
                    rec(f"wtc {bname} lam{lam} + 1ep lr{lr}")
print("DONE", f"{time.time()-t0:.0f}s", flush=True)
