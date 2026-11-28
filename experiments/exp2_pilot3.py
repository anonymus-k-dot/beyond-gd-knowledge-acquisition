"""Exp-2 pilot 3: both methods with the shared replay pool (amendment A1).
Seed 0, validation people only."""
import json, os, sys, time
from exp2_common import llm, Data, Evaluator, OUT, replay_pool

n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
part = sys.argv[2] if len(sys.argv) > 2 else "all"
t0 = time.time()
tok, m = llm.load()
snap = llm.mlp_snapshot(m)
ev = Evaluator(tok, m)
D = Data(tok, m, 0, n)
pool = replay_pool(tok, m)
gd_replay = [(i[:48], k[:48]) for i, k in pool["qa"] + pool["txt"]]   # capped at 48 tokens
write_replay = []
for ids, msk in pool["qa"]:
    ans = [i - 1 for i, v in enumerate(msk) if v][:4]
    write_replay.append((ids, ans))
items, groups = D.items("val"), D.groups("val")
path = os.path.join(OUT, f"pilot3_n{n}_{part}.json")
log = {}


def rec(name, t):
    v = ev.val(m, D)
    log[name] = dict(val=v, tflop={k: round(x / 1e12, 2) for k, x in llm.FLOPS.c.items()}, sec=round(time.time() - t, 1))
    print(name, json.dumps({k: round(x, 3) for k, x in v["train"].items()}), "facts", round(v["facts"], 3),
          "TFLOP", log[name]["tflop"], f"{time.time()-t0:.0f}s", flush=True)
    json.dump(log, open(path, "w"), indent=1)


def fresh():
    llm.mlp_restore(m, snap)
    llm.FLOPS.reset()


if part in ("all", "write"):
    C = llm.key_cov(m, ev.S["cov_samples"], list(range(4, 24)))
    for lam in (0.01, 0.1):
        for gamma in (1.0, 10.0, 100.0):
            fresh()
            t = time.time()
            llm.write(m, groups, list(range(4, 24)), C, lam, replay=write_replay, gamma=gamma)
            rec(f"write b4-23 lam{lam} gamma{gamma}", t)
if part in ("all", "gd"):
    for lr in (1e-4, 3e-4):
        fresh()
        t = time.time()
        llm.gd(m, items, 3, lr, "down_all", replay=gd_replay, on_epoch=lambda e: rec(f"gd+replay lr{lr} 3ep @ep{e}", t))
print("DONE", f"{time.time()-t0:.0f}s", flush=True)
