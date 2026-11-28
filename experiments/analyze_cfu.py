"""Evaluate the pre-registered CFU v2-pe criteria (docs/04 §10) against the GD curves of the
docs/03 main runs on the same seeds and test people."""
import glob, json, math, os, re
from analyze_exp2 import reach, first_at, OUT

D_MODEL, FWD_FLOPS_PER_TOKEN = 896, 2 * 357.9e6 + 2 * 896 * 151936     # non-embedding body + LM head


def overhead(units, ents, rks):
    """Per-token FLOPs of the unit bank: two whitenings, entity and relation scores, unit outputs."""
    d = D_MODEL
    return 2 * (2 * d * d + ents * d + rks * d + units * d)


def analyze(cfu_path, regime):
    seed, n = map(int, re.search(r"seed(\d+)_n(\d+)", cfu_path).groups())
    main_path = os.path.join(OUT, f"main_seed{seed}_n{n}.json")
    if not os.path.exists(main_path):
        return None
    C, M = json.load(open(cfu_path)), json.load(open(main_path))
    sel = C.get("selected", {}).get(regime)
    gsel = M.get("gd_selected", {}).get(regime)
    if sel is None or gsel is None:
        return None
    ck = f"test/LE{sel[0]}/M{sel[1]}"
    if ck not in C:
        return None
    cm, c_cost = C[ck]["metrics"], sum(C[ck]["tflop"].values())
    gd = []
    for E, lr in gsel.items():
        k = f"test/gd/E{E}/lr{lr}"
        if k in M:
            gd.append((sum(M[k]["tflop"].values()), M[k]["metrics"]["train"]["mean"], M[k]["metrics"]))
    if not gd:
        return None
    a_cfu = cm["train"]["mean"]
    c_gd = reach([(c, a) for c, a, _ in gd], a_cfu)
    gen = M["meta"]["gen_tflop"]["test"]
    _, gm = first_at(gd, a_cfu)
    if gm is None:                                   # GD never reaches CFU's accuracy: compare to GD's best
        gm = max(gd, key=lambda t: t[1])[2]
    base = C["base_test"]
    out = dict(regime=regime, seed=seed, n=n, cfg=sel, A_cfu=a_cfu, heldout_cfu=cm["heldout"]["mean"],
               C_cfu=c_cost, C_gd_to_match=c_gd, ratio=c_gd / c_cost,
               ratio_with_generation=(c_gd + gen) / (c_cost + gen), gen_tflop=gen,
               A_star_gd=max(a for _, a, _ in gd),
               cfu=dict(facts=cm["facts"], icl=cm["icl"], kl=cm["kl"]),
               gd_at_match=dict(train=gm["train"]["mean"], heldout=gm["heldout"]["mean"], facts=gm["facts"], icl=gm["icl"], kl=gm["kl"]),
               base=dict(facts=base["facts"], icl=base["icl"]))
    # diagnostic (not a gate): GD's held-out accuracy interpolated at exactly CFU's train accuracy
    pts = sorted(((m_["train"]["mean"], m_["heldout"]["mean"]) for _, _, m_ in sorted(gd, key=lambda t: t[0])))
    interp = None
    for (a0, h0), (a1, h1) in zip(pts, pts[1:]):
        if a0 <= a_cfu <= a1 and a1 > a0:
            interp = h0 + (h1 - h0) * (a_cfu - a0) / (a1 - a0)
            break
    out["diag_gd_heldout_at_cfu_acc"] = interp
    out["K1"] = bool(out["ratio"] >= 4 and out["ratio_with_generation"] >= 2)
    out["K2"] = bool(cm["facts"] >= gm["facts"] - 0.02 and cm["icl"] >= gm["icl"] - 0.03 and base["icl"] - cm["icl"] <= 0.10)
    out["K3"] = bool(cm["heldout"]["mean"] >= gm["heldout"]["mean"] - 0.03)
    info = C[ck].get("info", {})
    ents = 2 * n
    oh = overhead(info.get("units", 0), ents, 40)
    out["inference_overhead_frac"] = oh / FWD_FLOPS_PER_TOKEN
    return out


if __name__ == "__main__":
    rows = []
    for p in sorted(glob.glob(os.path.join(OUT, "cfu_ptr_pe_seed*_n*.json"))):
        for reg in ("strict", "none"):
            a = analyze(p, reg)
            if a:
                rows.append(a)
                print(json.dumps(a))
    json.dump(rows, open(os.path.join(OUT, "cfu_criteria_summary.json"), "w"), indent=1)
