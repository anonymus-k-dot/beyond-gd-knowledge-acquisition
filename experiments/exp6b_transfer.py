"""Fresh-world comparison of observed versus transitively linked substitutions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from benchmarks.ruleworld import make_world, SIZE, FAMILIES
from lalgo.rectangles import associate, features
from lalgo.substitutions import expand

SEEDS = tuple(range(621, 626))
OUT = ROOT / "results" / "exp6b"


def score(x, y, direct, expanded):
    begin = perf_counter()
    votes = x @ direct
    middle = perf_counter()
    new = x @ expanded
    end = perf_counter()
    missed = ~votes.any(1)
    context = x.any(1)
    correct = new.argmax(1) == y

    def stats(mask):
        return {"n": int(mask.sum()), "correct": int(correct[mask].sum()),
                "covered": int(new[mask].any(axis=1).sum())}

    return dict(direct=float(np.mean(votes.argmax(1) == y)), expanded=float(correct.mean()),
                direct_predictions=votes.argmax(1).tolist(), expanded_predictions=new.argmax(1).tolist(),
                covered=int(new.any(1).sum()), no_vote=stats(missed), novel=stats(missed & context),
                no_context=stats(~context), direct_s=middle-begin, expanded_s=end-middle)


def run(seed, family):
    begin = perf_counter()
    source, target = make_world(seed, family)
    ready = perf_counter()
    queries = target.order[64:]
    target_x = features(target.observed(64), SIZE)[tuple(queries.T)]
    target_y = target.targets(queries)
    row = dict(seed=seed, family=family, generation_s=ready-begin, target_features_s=perf_counter()-ready)
    for n in (128, 64):
        start = perf_counter()
        masked = source.observed(n)
        X = features(masked, SIZE)
        idx = tuple(source.order[:n].T)
        t0 = perf_counter()
        direct = (associate(X[idx], masked[idx], SIZE) > 0).astype(np.float32)
        t1 = perf_counter()
        expanded = expand(direct)
        t2 = perf_counter()
        test = source.order[160:]
        row[str(n)] = dict(source_features_s=t0-start, direct_fit_s=t1-t0, expand_s=t2-t1,
                           original_links=int(direct.sum()), expanded_links=int(expanded.sum()),
                           source=score(X[tuple(test.T)], source.targets(test), direct, expanded),
                           transfer=score(target_x, target_y, direct, expanded))
    row["total_s"] = perf_counter()-begin
    return row


def decisions(rows):
    groups = {family: [r for r in rows if r["family"] == family] for family in FAMILIES}
    if any(sorted(r["seed"] for r in group) != list(SEEDS) for group in groups.values()):
        raise ValueError("Incomplete evidence")

    def passed(metrics):
        missed = metrics["no_vote"]
        return (metrics["expanded"] >= .90 and metrics["expanded"] - metrics["direct"] >= .05
                and missed["n"] > 0 and missed["correct"] * 2 >= missed["n"])

    counts = {f: sum(passed(r["128"]["transfer"]) for r in group)
              for f, group in groups.items() if f != "random"}
    random_score = float(np.mean([r["128"]["transfer"]["expanded"] for r in groups["random"]]))
    return dict(counts=counts, random_accuracy=random_score, passed=min(counts.values()) >= 4 and random_score <= .12)


def hashes():
    names = ["experiments/exp6b_transfer.py", "benchmarks/ruleworld.py",
             "src/lalgo/rectangles.py", "src/lalgo/substitutions.py"]
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Generate the archive once on CPU")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    path = args.out / "transfer.json"
    if args.run:
        if path.exists():
            parser.error(f"{path} already exists")
        args.out.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=1):
            rows = [run(seed, family) for seed in SEEDS for family in FAMILIES]
        with path.open("x", encoding="utf-8") as fp:
            json.dump(dict(numpy=np.__version__, scipy=scipy.__version__, hashes=hashes(), rows=rows),
                      fp, allow_nan=False, separators=(",", ":"))
            fp.write("\n")
    rows = json.loads(path.read_text())["rows"]
    for r in rows:
        m = r["128"]["transfer"]
        print(r["seed"], r["family"], f"{m['direct']:.2%} -> {m['expanded']:.2%}", m["no_vote"])
    print(decisions(rows))


if __name__ == "__main__":
    main()

