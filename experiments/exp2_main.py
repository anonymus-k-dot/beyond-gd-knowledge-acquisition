"""Exp-2 main: Write-then-Consolidate vs gradient descent on Qwen2.5-0.5B (docs/03).

Per (seed, n): tune both methods on validation people under the retention rule, then run
the selected configuration of every budget on test people. Resumable: every run is stored
under its own key in results/exp2/main_seed{seed}_n{n}.json and skipped if present.

usage: python exp2_main.py SEED N
"""
import json, os, sys, time
import torch
from exp2_common import llm, Data, Evaluator, OUT, replay_pool, score

SEED, N = int(sys.argv[1]), int(sys.argv[2])
GD_BUDGETS = (1, 2, 4, 8)
REGIMES = {"strict": 0.03, "none": 1.0}     # max allowed val R_facts drop
WTC_BUDGETS = (1, 2, 3)
LRS = tuple(float(x) for x in os.environ.get("LRS", "3e-5,1e-4,3e-4").split(","))
WRITE_CFGS = {                       # name -> (band, lambda, gamma)
    "b4-23_l0.01_g10": (list(range(4, 24)), 0.01, 10.0),
    "b12-23_l0.01_g10": (list(range(12, 24)), 0.01, 10.0),
    "b4-23_l0.01_g0": (list(range(4, 24)), 0.01, 0.0),     # strongest write; GD+replay repairs retention
}
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:                            # quick end-to-end check of the code path, separate output file
    GD_BUDGETS, WTC_BUDGETS, LRS = (1,), (1,), (1e-4,)
    WRITE_CFGS = dict(list(WRITE_CFGS.items())[:1])
path = os.path.join(OUT, f"main_seed{SEED}_n{N}{'_smoke' if SMOKE else ''}.json")
R = json.load(open(path)) if os.path.exists(path) else {}
t0 = time.time()

tok, m = llm.load()
snap = llm.mlp_snapshot(m)
ev = Evaluator(tok, m)
D = Data(tok, m, SEED, N)
pool = replay_pool(tok, m)
GD_REPLAY = [(i[:48], k[:48]) for i, k in pool["qa"] + pool["txt"]]   # capped at 48 tokens
W_REPLAY = [(ids, [i - 1 for i, v in enumerate(msk) if v][:4]) for ids, msk in pool["qa"]]
BASE_FACTS = {"val": ev.facts(m, "val"), "test": ev.facts(m, "test")}
R.setdefault("meta", dict(seed=SEED, n=N, lrs=LRS, gd_budgets=GD_BUDGETS, wtc_budgets=WTC_BUDGETS,
                          write_cfgs={k: [v[0][0], v[0][-1], v[1], v[2]] for k, v in WRITE_CFGS.items()},
                          base_facts=BASE_FACTS, self_acc={s: D.cache[s]["self_acc"] for s in ("val", "test")},
                          gen_tflop={s: D.cache[f"gen_flops_{s}"] / 1e12 for s in ("val", "test")}))
C = None
if "base_test" not in R:
    R["base_test"] = ev.test(m, D)            # floors: base no-context accuracy, ICL, facts, kl=0


def save():
    json.dump(R, open(path, "w"), indent=1)


def fresh():
    llm.mlp_restore(m, snap)
    llm.FLOPS.reset()


def cost():
    return {k: v / 1e12 for k, v in llm.FLOPS.c.items() if k != "eval"}


def evaluate(split):
    return ev.val(m, D) if split == "val" else ev.test(m, D)


def log(key, rec):
    R[key] = rec
    save()
    tr = rec["metrics"]["train"]["mean"]
    extra = f" heldout {rec['metrics']['heldout']['mean']:.3f}" if "heldout" in rec["metrics"] else ""
    print(f"{key}: train {tr:.3f}{extra} facts {rec['metrics']['facts']:.3f} TFLOP {sum(rec['tflop'].values()):.0f}"
          f" [{time.time()-t0:.0f}s]", flush=True)


def items(split, bio_only=False):
    it = D.items(split)
    return it[:N] if bio_only else it


def run_gd(split, E, lr, bio_only=False):
    key = f"{split}/gd{'_bio' if bio_only else ''}/E{E}/lr{lr}"
    if key in R:
        return R[key]
    fresh()
    llm.gd(m, items(split, bio_only), E, lr, "down_all", replay=GD_REPLAY, seed=SEED * 100 + E)
    log(key, dict(metrics=evaluate(split), tflop=cost()))
    return R[key]


WRITTEN = {}                         # (split, cfg, shuffled) -> CPU copy of down_proj after the write


def do_write(split, cfg, shuffled=False):
    global C
    k = (split, cfg, shuffled)
    if k in WRITTEN:
        llm.FLOPS.reset()
        with torch.no_grad():
            for l, w in zip(m.model.layers, WRITTEN[k][0]):
                l.mlp.down_proj.weight.copy_(w)
        llm.FLOPS.c.update(WRITTEN[k][1])
        return
    fresh()
    if C is None:
        C = llm.key_cov(m, ev.S["cov_samples"], list(range(4, 24)))
        R["meta"]["cov_tflop"] = llm.FLOPS.c.pop("cov") / 1e12
        save()
        llm.FLOPS.reset()
    band, lam, gamma = WRITE_CFGS[cfg]
    llm.write(m, D.groups(split), band, C, lam, replay=W_REPLAY, gamma=gamma, shuffle_targets=shuffled, seed=SEED)
    WRITTEN.clear()                  # keep at most one cached write in RAM
    WRITTEN[k] = ([l.mlp.down_proj.weight.detach().cpu().clone() for l in m.model.layers], dict(llm.FLOPS.c))


def run_wtc(split, cfg, E, lr, shuffled=False):
    key = f"{split}/wtc{'_shuf' if shuffled else ''}/{cfg}/E{E}/lr{lr}"
    if key in R:
        return R[key]
    llm.mlp_restore(m, snap)
    do_write(split, cfg, shuffled)
    if E > 0:
        llm.gd(m, items(split), E, lr, "down_all", replay=GD_REPLAY, seed=SEED * 100 + E)
    log(key, dict(metrics=evaluate(split), tflop=cost()))
    return R[key]


def pick(prefix_fn, cands, split="val", tol=0.03):
    best, arg = -9, None
    for c in cands:
        s = score(R[prefix_fn(c)]["metrics"], BASE_FACTS[split], tol=tol)
        if s > best:
            best, arg = s, c
    return arg, best


# ------------------------------------------------------------------ validation: gradient descent
def tune(run, keyf):
    """LR search with edge extension, per selection regime: if a regime's best LR is at an
    edge of the tried set, the next LR beyond it (x3 or /3) is added (at most two rounds).
    Returns {regime: best LR}."""
    tried = list(LRS)
    for lr in tried:
        run(lr)
    for _ in range(0 if SMOKE else int(os.environ.get("MAX_EXT", "2"))):
        new = set()
        for tol in REGIMES.values():
            ok = [lr for lr in tried if score(R[keyf(lr)]["metrics"], BASE_FACTS["val"], tol=tol) >= 0]
            if tol < 1 and not ok:           # nothing meets the retention rule: search toward smaller steps
                if min(tried) > 1e-6:
                    new.add(float(f"{min(tried) / 3:.0e}"))
                continue
            best = pick(keyf, tried, tol=tol)[0]
            if best == max(tried):
                new.add(float(f"{best * 3:.0e}"))
            elif best == min(tried):
                new.add(float(f"{best / 3:.0e}"))
        new -= set(tried)
        if not new:
            break
        for lr in sorted(new):
            tried.append(lr)
            run(lr)
    return {reg: pick(keyf, tried, tol=tol)[0] for reg, tol in REGIMES.items()}


gd_sel = {reg: {} for reg in REGIMES}
for E in GD_BUDGETS:
    for reg, lr in tune(lambda lr: run_gd("val", E, lr), lambda lr: f"val/gd/E{E}/lr{lr}").items():
        gd_sel[reg][E] = lr
R["gd_selected"] = {reg: {str(E): lr for E, lr in d.items()} for reg, d in gd_sel.items()}
save()

SKIP_WTC = os.environ.get("SKIP_WTC") == "1"     # GD-only (WTC already decided; GD curves needed for CFU)
# ------------------------------------------------------------------ validation: WTC
if not SKIP_WTC:
    lr_tried_e1 = {}
    for cfg in WRITE_CFGS:
        run_wtc("val", cfg, 0, 0.0)
        lr_tried_e1[cfg] = tune(lambda lr: run_wtc("val", cfg, 1, lr), lambda lr: f"val/wtc/{cfg}/E1/lr{lr}")
    wtc_sel = {}
    for reg, tol in REGIMES.items():
        cands = [(c, lr_tried_e1[c][reg]) for c in WRITE_CFGS]
        cfg = pick(lambda c: f"val/wtc/{c[0]}/E1/lr{c[1]}", cands, tol=tol)[0][0]
        sel = {1: lr_tried_e1[cfg][reg]}
        for E in WTC_BUDGETS[1:]:
            sel[E] = tune(lambda lr: run_wtc("val", cfg, E, lr), lambda lr: f"val/wtc/{cfg}/E{E}/lr{lr}")[reg]
        wtc_sel[reg] = dict(cfg=cfg, lr=sel)
    R["wtc_selected"] = {reg: dict(cfg=d["cfg"], lr={str(E): lr for E, lr in d["lr"].items()}) for reg, d in wtc_sel.items()}
    save()

# ------------------------------------------------------------------ test (union over regimes)
for reg in REGIMES:
    for E in GD_BUDGETS:
        run_gd("test", E, gd_sel[reg][E])
    if not SKIP_WTC:
        run_wtc("test", wtc_sel[reg]["cfg"], 0, 0.0)
        for E in WTC_BUDGETS:
            run_wtc("test", wtc_sel[reg]["cfg"], E, wtc_sel[reg]["lr"][E])
# controls (docs/03 G4 diagnostics), on the unconstrained selection
if not SKIP_WTC:
    w = wtc_sel["none"]
    run_wtc("test", w["cfg"], 1, w["lr"][1], shuffled=True)
g = gd_sel["none"]
best_gd_E = max(GD_BUDGETS, key=lambda E: R[f"test/gd/E{E}/lr{g[E]}"]["metrics"]["train"]["mean"])
run_gd("test", best_gd_E, g[best_gd_E], bio_only=True)
print("DONE", f"{time.time()-t0:.0f}s", flush=True)
