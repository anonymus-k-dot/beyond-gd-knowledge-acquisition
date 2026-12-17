"""Score the original Exp-5b predictions in docs/05 §4b. See also docs/07."""
import argparse
import json
import os
from pathlib import Path

if __package__:
    from .analyze_exp5 import pick, cost_to_reach
else:
    from analyze_exp5 import pick, cost_to_reach

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "results" / "exp5b" / "step1"
OUT = Path(os.environ.get("EXP5B_OUT", DEFAULT_OUT))
SEEDS = (200, 201)


def evaluate_predictions(k0, lpc, acm, gd_cost):
    m = lpc["test"]
    # Inputs are float32 ratios of integer counts. Remove round-off at the cutoffs.
    gap = round(m["A_train"] - acm["test"]["A_train"], 6)
    return {
        "S1": 0.60 <= k0 < 1.0,
        "S2": m["A_train"] >= 0.80 and m["A_held"] >= 0.75,
        "S3": gap >= 0.05,
        "S4": None if gd_cost is None else gd_cost >= 4 * lpc["cost"],
        "S5_district": m["per_rel"]["district"],
    }


def summarize(data):
    selected = {method: pick(data[method]) for method in ("lpc", "gd_emb", "gd_all")}
    selected["lpc_one_shot"] = pick([x for x in data["lpc"] if x["k"] == 0])
    selected["acm"] = data["refs"]["acm"]
    lpc, gd = selected["lpc"], selected["gd_emb"]
    curve = sorted((x for x in data["gd_emb"] if x["init"] == gd["init"] and x["lr"] == gd["lr"]),
                   key=lambda x: x["epoch"])
    ref = "standard_init" if gd["init"] == "random" else "mean_row"
    a0 = data["refs"][ref]["test"]["A_train"]
    target = lpc["test"]["A_train"]
    need = 0 if a0 >= target else cost_to_reach(curve, target, a0)
    k0 = data["K0"]["acc"]
    return {
        "seed": data["seed"], "K0": k0,
        "predictions": evaluate_predictions(k0, lpc, selected["acm"], need),
        "gd_cost_to_target": need,
        "gd_cost_ratio": None if need is None else need / lpc["cost"],
        "gd_max_cost": curve[-1]["cost"],
        "gd_grid_covers_4x": curve[-1]["cost"] >= 4 * lpc["cost"],
        "selected": selected,
    }


def verdict(results):
    if sorted(row["seed"] for row in results) != list(SEEDS):
        return "incomplete"
    return "stop" if all(not r["predictions"]["S2"] for r in results) else "stop rule not triggered"


def display(name, m, cost="-"):
    def group(key):
        acc = m.get("district_pairs", {}).get(key, {}).get("accuracy")
        return f"{acc:7.3f}" if acc is not None else "      -"

    def accuracy(key):
        return f"{m[key]:7.3f}" if key in m else "      -"

    print(f"{name:21s} {accuracy('A_train')} {accuracy('A_held')} {accuracy('T_derived')}"
          f" {m['per_rel']['district']:8.3f} {group('seen')} {group('unseen')} {cost:>9}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=int, nargs="*", default=list(SEEDS))
    parser.add_argument("--directory", type=Path, default=OUT)
    args = parser.parse_args()
    rows = []
    for seed in dict.fromkeys(args.seeds):
        if seed not in SEEDS:
            parser.error("Expected stress seeds 200 and 201")
        path = args.directory / f"seed{seed}.json"
        if not path.exists():
            print(f"Pending seed {seed}")
            continue
        data = json.loads(path.read_text())
        if data["seed"] != seed:
            raise ValueError(f"Mismatched seed for {path}")
        row = summarize(data)
        rows.append(row)
        print(f"Seed {seed}  K0 {row['K0']:.4f}")
        for key, value in row["predictions"].items():
            print(f"  {key}  {value if value is not None else 'unmeasured'}")
        if row["gd_cost_to_target"] is None:
            print(f"GD-emb target unreached at {row['gd_max_cost']}  covers 4x {row['gd_grid_covers_4x']}")
        else:
            print(f"GD-emb cost to target {row['gd_cost_to_target']:.1f}  ratio {row['gd_cost_ratio']:.2f}")
        methods = row["selected"]
        structured = {}
        controls = args.directory / f"controls{seed}.json"
        if controls.exists():
            extra = json.loads(controls.read_text())
            if extra["seed"] != seed:
                raise ValueError(f"Mismatched seed for {controls}")
            methods.update(extra["selected"])
            structured = extra["structured"]
        print("Method                 Taught    Held Derived District    Seen  Unseen  Fwd-eq.")
        for name, entry in methods.items():
            display(name, entry["test"], entry.get("cost", "-"))
        for name, metrics in structured.items():
            display(name, metrics)
        if structured:
            print("Exploratory probe", extra["proximity"])
    print("S2 decision", verdict(rows))


if __name__ == "__main__":
    main()
