"""Verify stored Exp-6 predictions and apply docs/08 gates to complete seeds."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.ruleworld import DEV, FAMILIES, SEEDS, SIZE, make_world


def check_predictions(record, truth):
    pred = np.asarray(record["predictions"])
    if (pred.shape != truth.shape or pred.dtype.kind not in "iu"
            or not np.all((0 <= pred) & (pred < SIZE))):
        raise ValueError("Invalid prediction vector")
    if record["accuracy"] != float(np.mean(pred == truth)):
        raise ValueError("Score disagrees with the saved predictions")


def verify(record, seed):
    if record["seed"] != seed or [w["family"] for w in record["worlds"]] != list(FAMILIES):
        raise ValueError("Wrong seed or families")
    for w in record["worlds"]:
        if w["seed"] != seed:
            raise ValueError("World seed mismatch")
        source, target = make_world(seed, w["family"])
        truth = source.targets(source.order[160:])
        for n in (64, 128):
            run = w["budgets"][str(n)]
            for name, method in run["methods"].items():
                check_predictions(method["test"], truth)
                if name in ("frequency", "exclusion"):
                    continue
                trials = method["trials"]
                if len(trials) != 3 or max(trials, key=lambda t: t["validation"])["param"] != method["param"]:
                    raise ValueError("Unexpected selection")
                check_predictions(method["train"], source.targets(source.order[:n]))
                if name in ("association", "context_adam", "context_ridge"):
                    check_predictions(method["transfer"], target.targets(target.order[64:]))
            check_predictions(run["methods"]["association"]["permuted"], target.targets(target.order[64:]))
        entity = w["budgets"]["128"]["entity"]
        check_predictions(entity, truth)
        decoded = np.asarray(entity["decoded"])
        if decoded.shape != (len(truth), 2) or entity["exact_pair"] != np.all(decoded == source.order[160:], axis=1).mean():
            raise ValueError("Input recovery mismatch")


def summarize(world):
    run = world["budgets"]["128"]
    methods = run["methods"]
    direct = methods["association"]["test"]["accuracy"]
    transfer = methods["association"]["transfer"]["accuracy"]
    permuted = methods["association"]["permuted"]["accuracy"]
    controls = max(methods[name]["test"]["accuracy"] for name in ("context_ridge", "context_adam"))
    e = run["entity"]
    return {
        "seed": world["seed"], "family": world["family"], "direct": direct,
        "transfer": transfer, "permuted": permuted, "exact": e["exact_pair"], "entity": e["accuracy"],
        "rule_ok": direct >= .90 and transfer >= .80 and transfer - permuted >= .50,
        "entity_ok": e["exact_pair"] >= .95 and direct - e["accuracy"] <= .05,
        "update_ok": direct - controls >= .05,
    }


def gates(rows):
    groups = {family: [r for r in rows if r["family"] == family] for family in FAMILIES}
    if any(sorted(r["seed"] for r in group) != list(SEEDS) for group in groups.values()):
        return {"status": "incomplete"}
    negative = all(np.mean([r[k] for r in groups["random"]]) <= .12 for k in ("direct", "transfer"))
    decisions = {"status": "complete", "random_control": bool(negative)}
    for key in ("rule_ok", "entity_ok", "update_ok"):
        counts = {f: sum(r[key] for r in groups[f]) for f in FAMILIES if f != "random"}
        decisions[key] = dict(counts=counts, passed=bool(negative and min(counts.values()) >= 4))
    return decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "exp6")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    worlds = []
    hashes = None
    for seed in ((DEV,) if args.dev else SEEDS):
        path = args.out / f"seed{seed}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        verify(record, seed)
        if hashes is not None and record["hashes"] != hashes:
            raise ValueError("Inconsistent experiment code")
        hashes = record["hashes"]
        worlds.extend(record["worlds"])
    rows = [summarize(w) for w in worlds]
    print("Seed Family  Direct Transfer Permuted PairRecovery EndToEnd")
    for row in rows:
        print(row["seed"], f"{row['family']:7s}", *(f"{row[key]:8.2%}" for key in
              ("direct", "transfer", "permuted", "exact", "entity")))
    for family in FAMILIES:
        subset = [w for w in worlds if w["family"] == family]
        if not subset:
            continue
        for n in ("128", "64"):
            runs = [w["budgets"][n]["methods"] for w in subset]
            print(family, n, "source test accuracy")
            for name in runs[0]:
                acc = np.mean([r[name]["test"]["accuracy"] for r in runs])
                print(f"  {name:16s} {acc:7.2%}")
    print("Development only" if args.dev else json.dumps(gates(rows), indent=2))


if __name__ == "__main__":
    main()

