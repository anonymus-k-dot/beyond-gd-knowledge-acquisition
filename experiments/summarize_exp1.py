"""Print the exp1 results table from results/exp1/methods_seed*.json."""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
files = sorted(glob.glob(os.path.join(ROOT, "results", "exp1", "methods_seed*.json")))
for f in files:
    r = json.load(open(f))
    print(f"\n== {os.path.basename(f)} ==")
    if "patch_val" in r:
        print("patch upper bound (val, by layer):")
        for l, v in r["patch_val"].items():
            print(f"  layer {l}: {v}")
    rows = r.get("summary", {})
    print(f"{'method':70s} city   job    proj   rev")
    for name, v in rows.items():
        print(f"{name[:70]:70s} " + " ".join(f"{v[k]:.3f}" for k in ("city", "job", "proj", "rev")))
    for name in ("cr", "apc"):
        if name in r:
            t = r[name]["test"]
            print(f"{name} side effects: known_qa={t['known_qa']} icl={t['icl']}")
    if "base" in r:
        b = r["base"]["test"]
        print(f"base side metrics: known_qa={b['known_qa']} icl={b['icl']}")
