"""Run docs/07 with the archived trainer and extra district breakdowns."""
import argparse
from unittest.mock import patch

import torch
import exp5b_lpc_stress as stress
from analyze_exp5b import OUT


def pair_mask(world):
    pairs = [(f["city"], f["job"]) for f in world.facts]
    known = {pairs[i] for i in world.known}
    return [p in known for p in pairs]


def district_scores(prompts, preds, seen):
    district = prompts.rel == stress.RELS.index("district")
    familiar = seen[prompts.ent]
    scores = {}
    for name, group in (("seen", familiar), ("unseen", ~familiar)):
        mask = district & group
        n = int(mask.sum())
        correct = int((preds[mask] == prompts.y[mask]).sum())
        scores[name] = {"questions": n, "correct": correct, "accuracy": correct / n if n else None}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(200, 201))
    seed = parser.parse_args().seed
    if (OUT / f"seed{seed}.json").exists():
        parser.error(f"Seed {seed} already completed. Use analyze_exp5b.py.")
    torch.cuda.set_per_process_memory_fraction(0.75)
    world = stress.PopWorld(seed)
    seen = torch.tensor(pair_mask(world), device=stress.DEV)
    original = stress.metrics

    def with_groups(P, V, preds, vlog, refs=None):
        result = original(P, V, preds, vlog, refs)
        # The archived validation logger only accepts scalar extra metrics.
        # Pair familiarity is a test-only diagnostic, never a selection input.
        if int(P.ent[0]) == world.new_test[0]:
            result["district_pairs"] = district_scores(P, preds, seen)
        return result

    # The original main reads --seed from argv. Keep its training and selection
    # inputs intact and intercept only the output directory and metric collection.
    with patch.object(stress, "OUT", str(OUT)), patch.object(stress, "metrics", with_groups):
        stress.main()


if __name__ == "__main__":
    main()
