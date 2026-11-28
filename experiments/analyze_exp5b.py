"""Apply the pre-registered gates of docs/05 §4 to results/exp5/seed*.json."""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "exp5b")


def pick(rows):
    """Selection rule: max validation held-out-wording accuracy; ties -> cheaper."""
    return max(rows, key=lambda r: (round(r["val"]["A_held"], 6), -r["cost"]))


def cost_to_reach(curve, target, a0):
    """Interpolated compute for a GD curve to reach test A_train >= target (None if never)."""
    prev_c, prev_a = 0, a0
    for r in curve:
        a = r["test"]["A_train"]
        if a >= target:
            if a == prev_a:
                return r["cost"]
            return prev_c + (r["cost"] - prev_c) * (target - prev_a) / (a - prev_a)
        prev_c, prev_a = r["cost"], a
    return None


def short(m):
    keys = ("A_train", "A_held", "T_derived", "C_indep", "acc_indep",
            "drift_kl_mu", "drift_flip_mu", "drift_kl_init", "drift_flip_init")
    return {k: round(m[k], 3) for k in keys if k in m}


def analyze(seed):
    d = json.load(open(os.path.join(OUT, f"seed{seed}.json")))
    lpc, gde, gda = pick(d["lpc"]), pick(d["gd_emb"]), pick(d["gd_all"])
    L, E, A = lpc["test"], gde["test"], gda["test"]
    out = dict(seed=seed, K0=d["K0"]["acc"],
               lpc_cfg=dict(rho=lpc["rho"], alpha=lpc["alpha"], k=lpc["k"], cost=lpc["cost"]),
               gde_cfg=dict(init=gde["init"], lr=gde["lr"], epoch=gde["epoch"], cost=gde["cost"]),
               gda_cfg=dict(lr=gda["lr"], epoch=gda["epoch"], cost=gda["cost"], R_known=gda["R_known"]),
               LPC=short(L), GD_emb=short(E), GD_all=short(A),
               refs={k: short(v["test"]) for k, v in d["refs"].items()},
               R_known_base=d["R_known_base"], R_known_lpc=d["lpc_R_known_last"])

    curve = [r for r in d["gd_emb"] if r["init"] == gde["init"] and r["lr"] == gde["lr"]]
    a0 = d["refs"]["standard_init" if gde["init"] == "random" else "mean_row"]["test"]["A_train"]
    need = cost_to_reach(curve, L["A_train"], a0)
    matched = next((r for r in curve if r["val"]["A_held"] >= lpc["val"]["A_held"]), None)
    out["matched_gd_emb"] = None if matched is None else dict(epoch=matched["epoch"], **short(matched["test"]))
    out["gd_emb_cost_to_lpc_A_train"] = need

    g = {}
    g["K0"] = d["K0"]["acc"] >= 0.80
    g["G1"] = L["A_train"] >= 0.90 and L["A_held"] >= 0.85
    g["G2"] = L["T_derived"] >= max(E["T_derived"], A["T_derived"]) + 0.10
    g["G3"] = L["C_indep"] <= 0.5 * min(E["C_indep"], A["C_indep"])
    g["G4"] = L["A_held"] >= E["A_held"] - 0.03
    g["G5"] = need is None or lpc["cost"] <= 0.25 * need
    g["G6"] = d["lpc_rows_identical_known"] and d["lpc_R_known_last"] == d["R_known_base"]
    out["gates"] = g
    out["advantage"] = g["K0"] and g["G1"] and g["G4"] and (g["G2"] or g["G3"])
    out["learns"] = g["K0"] and g["G1"]
    return out


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]] or [100, 101, 102]
    res = [analyze(s) for s in seeds if os.path.exists(os.path.join(OUT, f"seed{s}.json"))]
    for r in res:
        print(json.dumps(r, indent=1))
    if res:
        n = len(res)
        adv = sum(r["advantage"] for r in res)
        learns = sum(r["learns"] for r in res)
        any_adv = sum(r["gates"]["G2"] or r["gates"]["G3"] for r in res)
        if adv >= 2:
            verdict = "WORKING MECHANISM WITH ADVANTAGE over GD on the same parameters"
        elif learns >= 2 and any_adv < 2:
            verdict = "LEARNS, NO ADVANTAGE"
        elif learns < 2:
            verdict = "FAILS"
        else:
            verdict = "MIXED (learns; advantage gates split)"
        print(f"\nseeds={n} advantage={adv} learns={learns} -> {verdict}")
