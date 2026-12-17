"""Secondary comparisons from docs/07. No base training or gradient updates."""
import argparse
import json
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F

import exp5b_lpc_stress as s
from analyze_exp5b import OUT, SEEDS, pick
from run_exp5b import pair_mask, district_scores


def structured_controls(world):
    """Predict derived labels directly. Only the scorer reads new derived labels."""
    seen = pair_mask(world)
    facts = world.facts
    keys = {"country": ("city",), "language": ("city",), "sector": ("job",),
            "district": ("city", "job")}
    counts = defaultdict(Counter)
    for i in world.known:
        for rel, attrs in keys.items():
            values = tuple(facts[i][a] for a in attrs)
            for n in range(len(values) + 1):
                counts[rel, values[:n]][facts[i][rel]] += 1

    def mode(row, rel):
        values = tuple(row[a] for a in keys[rel])
        while (rel, values) not in counts:
            values = values[:-1]
        freq = counts[rel, values]
        return min(freq, key=lambda v: (-freq[v], v))

    predictions = {"frequency": [], "retrieval": []}
    for e in world.new_test:
        row = {a: facts[e][a] for a in s.TAUGHT}
        best = max(world.known, key=lambda i: sum(facts[i][a] == row[a] for a in row))
        predictions["retrieval"].append({r: facts[best][r] for r in s.DERIVED})
        predictions["frequency"].append({r: mode(row, r) for r in s.DERIVED})

    results = {}
    for name, preds in predictions.items():
        pairs = list(zip(world.new_test, preds))
        acc = {r: sum(y[r] == facts[i][r] for i, y in pairs) / len(pairs) for r in s.DERIVED}
        groups = {}
        for group, flag in (("seen", True), ("unseen", False)):
            subset = [(i, y) for i, y in pairs if seen[i] == flag]
            n = len(subset)
            hits = sum(y["district"] == facts[i]["district"] for i, y in subset)
            groups[group] = dict(entities=n, correct=hits, accuracy=hits / n if n else None)
        results[name] = dict(per_rel=acc, T_derived=sum(acc.values()) / len(acc), district_pairs=groups)
    return results


def labels(world, entities, observed):
    return torch.cat([
        F.one_hot(torch.tensor([world.facts[i][rel] for i in entities], device=s.DEV),
                  num_classes=len(world.values[rel]))
        for rel in observed
    ], dim=1).double()


def evaluate(model, W, prompts, vocab, observed, seen):
    preds, logits = s.run(model, W, prompts, vocab)
    result = s.metrics(prompts, vocab, preds, logits)
    result["district_pairs"] = district_scores(prompts, preds, seen)
    # The reduced evidence comparison scores only city and job as taught.
    ok = (preds == prompts.y).float()
    taught = torch.zeros_like(prompts.rel, dtype=torch.bool)
    for rel in observed:
        taught |= prompts.rel == s.RELS.index(rel)
    result["A_train"] = float(ok[taught & (prompts.tmpl < 2)].mean())
    result["A_held"] = float(ok[taught & (prompts.tmpl >= 2)].mean())
    return result


def proximity(model, W, known, world, vocab):
    """Compare behavior and one-hot writes using only taught facts."""
    X = s.behaviour(model, W, world, vocab, world.known, s.TAUGHT)
    Y = labels(world, world.known, s.TAUGHT)
    beta = s.class_targets(world, X, world.known, s.TAUGHT)
    targets = s.targets_for(world, beta, world.new, s.TAUGHT)
    mass = {}
    for rel in s.TAUGHT:
        cols = vocab.slice[rel]  # taught relations come first in RELS
        mass[rel] = float((X[:, cols] * Y[:, cols]).sum(1).mean())

    def centered_write(population, target):
        _, center, gain = s.lpc_gain(known, population, s.LPC_RHO[0])
        return (target - center) @ gain.T

    lpc = centered_write(X, targets)
    ridge = centered_write(Y, labels(world, world.new, s.TAUGHT))
    return dict(rho=s.LPC_RHO[0], mean_correct_probability=mass,
                relative_distance=float((lpc - ridge).norm() / ridge.norm()))


@torch.no_grad()
def controls(seed):
    world = s.PopWorld(seed)
    vocab = s.Vocab(world)
    model = s.GPT(len(world.itos), d=s.D_MODEL, n_layers=6, n_heads=4,
                  d_ff=4*s.D_MODEL, max_len=32).to(s.DEV)
    model.load_state_dict(torch.load(OUT / f"base_seed{seed}.pt", weights_only=True, map_location=s.DEV))
    model.eval()
    W = model.emb.weight
    known = W[[world.ent_id(e) for e in world.known]].double()
    new_ids = torch.tensor([world.ent_id(e) for e in world.new], device=s.DEV)
    seen = torch.tensor(pair_mask(world), device=s.DEV)
    val = s.Prompts(world, world.new_val, s.RELS, range(4))
    test = s.Prompts(world, world.new_test, s.RELS, range(4))
    selected, grids = {}, {}

    def compare(name, observed, use_behavior=False, refine=False):
        if use_behavior:
            X = s.behaviour(model, W, world, vocab, world.known, observed)
            beta = s.class_targets(world, X, world.known, observed)
            tgt = s.targets_for(world, beta, world.new, observed)
        else:
            X = labels(world, world.known, observed)
            tgt = labels(world, world.new, observed)
        candidates, writes = [], []
        for rho in s.LPC_RHO:
            mu, center, gain = s.lpc_gain(known, X, rho)
            for alpha in (s.LPC_ALPHA if refine else (0.0,)):
                rows = mu + (tgt - center) @ gain.T
                last = max(s.LPC_K) if refine else 0
                for k in range(last + 1):
                    current = s.set_rows(W, new_ids, rows)
                    if k in s.LPC_K:
                        population = len(world.known) if use_behavior else 0
                        cost = (population + k * len(world.new)) * len(observed) * 2
                        score = evaluate(model, current, val, vocab, observed, seen)
                        candidates.append(dict(rho=rho, alpha=alpha, k=k, cost=cost, val=score))
                        writes.append(rows)
                    if k < last:
                        actual = s.behaviour(model, current, world, vocab, world.new, observed)
                        rows = rows + alpha * (tgt - actual) @ gain.T

        def report(key, grid):
            choice = pick(grid)
            current = s.set_rows(W, new_ids, writes[candidates.index(choice)])
            scores = evaluate(model, current, test, vocab, observed, seen)
            selected[key] = dict(**choice, test=scores)
            print(key, choice["rho"], choice["k"], scores["A_held"], scores["per_rel"]["district"])

        grids[name] = candidates
        if refine:
            report("ridge_one_shot", [row for row in candidates if row["k"] == 0])
        report(name, candidates)

    compare("ridge", s.TAUGHT, refine=True)
    compare("lpc_city_job", ("city", "job"), use_behavior=True)
    compare("ridge_city_job", ("city", "job"))
    return dict(seed=seed, selected=selected, validation=grids, structured=structured_controls(world),
                proximity=proximity(model, W, known, world, vocab))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    seed = parser.parse_args().seed
    path = OUT / f"controls{seed}.json"
    if path.exists():
        parser.error(f"{path.name} already exists. Use analyze_exp5b.py.")
    torch.cuda.set_per_process_memory_fraction(0.75)
    result = controls(seed)
    path.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")
