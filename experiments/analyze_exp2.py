"""Evaluate the pre-registered gates of docs/03 §3 on results/exp2/main_seed*_n*.json."""
import glob, json, math, os, re

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "exp2")


def reach(points, x):
    """Compute needed to reach accuracy x along a curve of (compute, acc) points, using the
    running maximum (a method can always stop at its best earlier point); linear
    interpolation between the last point below x and the first point at or above it."""
    pts = sorted(points)
    best, prev = -1.0, (0.0, -1.0)
    for c, a in pts:
        if a >= x:
            if best < 0 or prev[1] < 0:
                return c
            c0, a0 = prev
            return c0 + (c - c0) * (x - a0) / (a - a0) if a > a0 else c
        if a > best:
            best, prev = a, (c, a)
    return math.inf


def first_at(points_meta, x):
    """First (cheapest) run whose accuracy reaches x; returns its metrics."""
    for c, a, met in sorted(points_meta, key=lambda t: t[0]):
        if a >= x:
            return c, met
    return None, None


def analyze(path, regime):
    R = json.load(open(path))
    meta = R["meta"]
    gds, wsel = R.get("gd_selected", {}).get(regime), R.get("wtc_selected", {}).get(regime)
    if gds is None or wsel is None:
        return None
    cov = meta.get("cov_tflop", 0.0)
    gd = []
    for E, lr in gds.items():
        k = f"test/gd/E{E}/lr{lr}"
        if k in R:
            r = R[k]
            gd.append((sum(r["tflop"].values()), r["metrics"]["train"]["mean"], r["metrics"]))
    wtc = []
    k0 = f"test/wtc/{wsel['cfg']}/E0/lr0.0"
    if k0 in R:
        r = R[k0]
        wtc.append((sum(r["tflop"].values()), r["metrics"]["train"]["mean"], r["metrics"]))
    for E, lr in wsel["lr"].items():
        k = f"test/wtc/{wsel['cfg']}/E{E}/lr{lr}"
        if k in R:
            r = R[k]
            wtc.append((sum(r["tflop"].values()), r["metrics"]["train"]["mean"], r["metrics"]))
    if not gd or not wtc:
        return None
    A = max(a for _, a, _ in gd)
    target = 0.9 * A
    c_gd = reach([(c, a) for c, a, _ in gd], target)
    c_wtc = reach([(c + cov, a) for c, a, _ in wtc], target)
    c_wtc_am = reach([(c, a) for c, a, _ in wtc], target)
    _, mg = first_at(gd, target)
    _, mw = first_at([(c + cov, a, m) for c, a, m in wtc], target)
    base = meta["base_facts"]["test"]
    out = dict(regime=regime, seed=meta["seed"], n=meta["n"], A_star=A, target=target, C_gd=c_gd, C_wtc=c_wtc, C_wtc_amortized=c_wtc_am,
               ratio=c_wtc / c_gd if c_gd not in (0, math.inf) else None)
    out["G1"] = bool(c_wtc <= 0.5 * c_gd)
    if mw is not None and mg is not None:
        out["G2"] = bool(base - mw["facts"] <= 0.03 and mw["facts"] >= mg["facts"] - 0.02 and
                         mw["icl"] >= R["base_test"]["icl"] - 0.03 and mw["kl"] <= 1.5 * max(mg["kl"], 1e-4))
        out["G3"] = bool(mw["heldout"]["mean"] >= mg["heldout"]["mean"] - 0.03)
        out.update(wtc_point=dict(facts=mw["facts"], heldout=mw["heldout"]["mean"], icl=mw["icl"], kl=mw["kl"]),
                   gd_point=dict(facts=mg["facts"], heldout=mg["heldout"]["mean"], icl=mg["icl"], kl=mg["kl"]))
    else:
        out["G2"] = out["G3"] = False
    best_w_tr = max(m["train"]["mean"] for _, _, m in wtc)
    best_w_ho = max(m["heldout"]["mean"] for _, _, m in wtc)
    best_g_tr = max(m["train"]["mean"] for _, _, m in gd)
    best_g_ho = max(m["heldout"]["mean"] for _, _, m in gd)
    out["G4"] = bool(best_w_tr - best_g_tr >= 0.05 or best_w_ho - best_g_ho >= 0.05)
    out["best"] = dict(wtc_train=best_w_tr, wtc_heldout=best_w_ho, gd_train=best_g_tr, gd_heldout=best_g_ho)
    out["curves"] = dict(gd=[(round(c), round(a, 3), round(m["heldout"]["mean"], 3), round(m["facts"], 3)) for c, a, m in sorted(gd, key=lambda t: t[0])],
                         wtc=[(round(c + cov), round(a, 3), round(m["heldout"]["mean"], 3), round(m["facts"], 3)) for c, a, m in sorted(wtc, key=lambda t: t[0])])
    # diagnostics
    ks = [k for k in R if k.startswith("test/wtc_shuf/")]
    if ks:
        out["shuffled_write_plus_gd"] = R[ks[0]]["metrics"]["train"]["mean"]
        E = re.search(r"/E(\d+)/", ks[0]).group(1)
        same = f"test/wtc/{wsel['cfg']}/E{E}/lr{wsel['lr'][E]}"
        out["real_write_plus_gd_same_budget"] = R[same]["metrics"]["train"]["mean"] if same in R else None
    kb = [k for k in R if k.startswith("test/gd_bio/")]
    if kb:
        out["gd_bio_only"] = dict(train=R[kb[0]]["metrics"]["train"], heldout=R[kb[0]]["metrics"]["heldout"]["mean"])
    out["write_only"] = wtc[0][2]["train"]["mean"] if wtc else None
    out["gen_tflop"] = meta["gen_tflop"]["test"]
    out["cov_tflop"] = cov
    return out


if __name__ == "__main__":
    rows = [a for reg in ("strict", "none") for p in sorted([p for p in glob.glob(os.path.join(OUT, "main_seed*_n*.json")) if "smoke" not in p])
            if (a := analyze(p, reg))]
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if k != "curves"}))
        print("  GD  curve (TFLOP, train, heldout, facts):", r["curves"]["gd"])
        print("  WTC curve (TFLOP, train, heldout, facts):", r["curves"]["wtc"])
    json.dump(rows, open(os.path.join(OUT, "gates_summary.json"), "w"), indent=1)
