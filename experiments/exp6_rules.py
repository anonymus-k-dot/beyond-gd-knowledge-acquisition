"""Run the fixed Exp-6 protocol from docs/08_rule_discovery.md on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from benchmarks.ruleworld import DEV, FAMILIES, SEEDS, SIZE, make_world
from lalgo.rectangles import associate, features

OUT = ROOT / "results" / "exp6"
GRID = {
    "association": (0.0, 0.5, 1.0),
    "ridge": (0.001, 0.1, 10.0),
    "adam": (0.003, 0.01, 0.03),
    "mlp": (0.003, 0.01, 0.03),
}
STEPS = 200


def accuracy(pred, truth):
    return float(np.mean(pred == truth))


def one_hot(pairs):
    return np.eye(SIZE, dtype=np.float32)[pairs].reshape(len(pairs), 2 * SIZE)


def fit(method, x, y, param, seed):
    if method == "association":
        w = associate(x, y, SIZE, param)
        return lambda inputs: inputs @ w, w.size
    if method == "ridge":
        # Dual solve in observation space, then use the same linear interface.
        a = x.astype(np.float64)
        w = a.T @ np.linalg.solve(a @ a.T + param * np.eye(len(a)), np.eye(SIZE)[y])
        w = w.astype(np.float32)
        return lambda inputs: inputs @ w, w.size

    torch.manual_seed(seed)
    if method == "mlp":
        model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, SIZE))
    elif method == "adam":
        model = nn.Linear(x.shape[1], SIZE, bias=False)
        # Unobserved triples should not contribute random evidence.
        nn.init.zeros_(model.weight)
    else:
        raise ValueError(method)
    tx, ty = torch.from_numpy(x), torch.tensor(y, dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=param)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(tx), ty).backward()
        opt.step()

    @torch.no_grad()
    def predict(inputs):
        return model(torch.from_numpy(inputs)).numpy()

    return predict, sum(p.numel() for p in model.parameters())


def tune(method, x, labels, val_x, val_y, seed):
    trials = []
    best = None
    for param in GRID[method]:
        start = perf_counter()
        predict, params = fit(method, x, labels, param, seed)
        fitted = perf_counter()
        score = accuracy(predict(val_x).argmax(1), val_y)
        trials.append(dict(param=param, validation=score, fit_s=fitted-start,
                           validation_s=perf_counter()-fitted))
        if best is None or score > best["validation"]:
            best = dict(param=param, validation=score, parameters=params)
            selected = predict
    best["trials"] = trials
    return selected, best


def simple_controls(observed, queries):
    """Row and column counts, plus a Latin-square elimination heuristic."""
    counts = np.stack([(observed == label).astype(int) for label in range(SIZE)], axis=2)
    r, c = queries.T
    votes = counts.sum(axis=1)[r] + counts.sum(axis=0)[c]
    return {"frequency": votes.argmax(1), "exclusion": votes.argmin(1)}


def entity_path(train, val, test, seed):
    """Fit only city and job. District labels are inaccessible here."""
    start = perf_counter()
    torch.manual_seed(seed)
    entities = nn.Embedding(len(train), 64)
    reader = nn.Linear(64, SIZE * 2)
    optimizer = torch.optim.Adam([entities.weight, *reader.parameters()], lr=0.03)
    labels = torch.as_tensor(train, dtype=torch.long).flatten()
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(reader(entities.weight).reshape(-1, SIZE), labels).backward()
        optimizer.step()
    trained = perf_counter()
    E = entities.weight.detach().numpy().astype(np.float64)
    X = one_hot(train).astype(np.float64)
    center = X.mean(0)
    X -= center
    gram = X.T @ X
    cross = X.T @ (E - E.mean(0))
    with torch.no_grad():
        training_acc = accuracy(reader(entities.weight).reshape(-1, SIZE).argmax(1).numpy(), labels.numpy())

    @torch.no_grad()
    def decode(pairs, w):
        rows = E.mean(0) + (one_hot(pairs) - center) @ w
        return reader(torch.tensor(rows, dtype=torch.float32)).reshape(-1, 2, SIZE).argmax(2).numpy()

    validation = []
    best = -1
    for rho in (0.001, 0.01, 0.1):
        penalty = rho * gram.trace() / len(gram)
        w = np.linalg.solve(gram + penalty * np.eye(len(gram)), cross)
        score = float(np.all(decode(val, w) == val, axis=1).mean())
        validation.append(dict(rho=rho, accuracy=score))
        if score > best:
            best, selected, chosen = score, w, rho
    tuned = perf_counter()
    decoded = decode(test, selected)
    return decoded, dict(training_attribute_accuracy=training_acc, trials=validation, rho=chosen,
                         exact_pair=float(np.all(decoded == test, axis=1).mean()),
                         decoded=decoded.tolist(), training_s=trained-start,
                         tune_s=tuned-trained, decode_s=perf_counter()-tuned,
                         parameters=E.size + reader.weight.numel() + reader.bias.numel() + selected.size)


def evaluate(predict, features_by_pair, table, cells):
    start = perf_counter()
    scores = predict(features_by_pair[tuple(cells.T)])
    pred = scores.argmax(1)
    return dict(accuracy=accuracy(pred, table.targets(cells)), predictions=pred.tolist(),
                covered=float((scores != 0).any(axis=1).mean()), seconds=perf_counter()-start)


def experiment(seed, family):
    start = perf_counter()
    source, target = make_world(seed, family)
    setup = perf_counter()
    target_context = features(target.observed(64), SIZE)
    transfer = target.order[64:]
    raw = one_hot(source.order).reshape(-1, SIZE*2)
    raw_by_pair = np.empty((SIZE, SIZE, SIZE*2), dtype=np.float32)
    raw_by_pair[tuple(source.order.T)] = raw
    val, test = source.order[128:160], source.order[160:]
    perm = np.random.default_rng([seed, 707]).permutation(SIZE)
    result = dict(seed=seed, family=family, generation_s=setup-start,
                  shared_features_s=perf_counter()-setup, budgets={})
    for n in (128, 64):
        observed = source.observed(n)
        train = source.order[:n]
        begin = perf_counter()
        context = features(observed, SIZE)
        row = dict(features_s=perf_counter()-begin, feature_bytes=context.nbytes,
                   train_rectangles=int(context[tuple(train.T)].sum()),
                   active_triples=int(context[tuple(train.T)].any(axis=0).sum()),
                   methods={})
        result["budgets"][str(n)] = row
        t = perf_counter()
        for name, pred in simple_controls(observed, test).items():
            row["methods"][name] = dict(test=dict(accuracy=accuracy(pred, source.targets(test)),
                                                   predictions=pred.tolist()))
        row["simple_controls_s"] = perf_counter() - t
        for name, method, inputs in (
            ("raw_ridge", "ridge", raw_by_pair), ("raw_mlp", "mlp", raw_by_pair),
            ("association", "association", context), ("context_ridge", "ridge", context),
            ("context_adam", "adam", context),
        ):
            predict, stats = tune(method, inputs[tuple(train.T)], observed[tuple(train.T)],
                                  inputs[tuple(val.T)], source.targets(val), seed)
            row["methods"][name] = stats
            stats["train"] = evaluate(predict, inputs, source, train)
            stats["test"] = evaluate(predict, inputs, source, test)
            if inputs is context:
                stats["transfer"] = evaluate(predict, target_context, target, transfer)
            if name == "association":
                stats["permuted"] = evaluate(lambda z: predict(z)[:, perm], target_context, target, transfer)
                if n == 128:
                    frozen = predict
        if n == 128:
            # Run only after the direct-input predictions have been evaluated.
            decoded, info = entity_path(train, val, test, seed)
            t = perf_counter()
            pred = frozen(context[tuple(decoded.T)]).argmax(1)
            truth = source.targets(test)
            direct = np.asarray(row["methods"]["association"]["test"]["predictions"])
            info.update(accuracy=accuracy(pred, truth), predictions=pred.tolist(),
                        lost=int(np.sum((direct == truth) & (pred != truth))),
                        lookup_s=perf_counter()-t)
            row["entity"] = info
    result["total_s"] = perf_counter()-start
    return result


def code_hashes():
    paths = ("benchmarks/ruleworld.py", "src/lalgo/rectangles.py", "experiments/exp6_rules.py",
             "experiments/analyze_exp6.py")
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(DEV, *SEEDS))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"seed{args.seed}.json"
    if path.exists():
        parser.error(f"{path} already exists")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        record = dict(seed=args.seed, hashes=code_hashes(), numpy=np.__version__, torch=torch.__version__,
                      steps=STEPS, worlds=[])
        for family in FAMILIES:
            row = experiment(args.seed, family)
            record["worlds"].append(row)
            print(args.seed, family, round(row["total_s"], 2), "seconds", flush=True)
    with path.open("x", encoding="utf-8") as fp:
        json.dump(record, fp, allow_nan=False, separators=(",", ":"))
        fp.write("\n")


if __name__ == "__main__":
    main()

