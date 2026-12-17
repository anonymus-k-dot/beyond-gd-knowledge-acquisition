"""Regression tests for the isolated rule experiment. No training runs here."""
from pathlib import Path
import json
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from benchmarks.ruleworld import DEV, FAMILIES, SEEDS, SIZE, make_world
from experiments.analyze_exp6 import gates, summarize, verify
from experiments.exp6_rules import code_hashes
from lalgo.rectangles import associate, features


def test_query_never_reveals_own_label():
    observed = np.array([[0, 1, -1], [2, 1, 0], [0, -1, 1]])
    original = features(observed, 3)
    for i, j in np.ndindex(observed.shape):
        modified = observed.copy()
        modified[i, j] = (modified[i, j] + 1) % 3
        np.testing.assert_array_equal(original[i, j], features(modified, 3)[i, j])


def test_association_requires_observed_rule():
    train = np.array([[0, 1], [2, 3]])
    missing = np.array([[-1, 1], [2, 3]])
    query = features(missing, 4)[0, 0]
    assert query.sum() == 1 and query[(1*4+3)*4+2] == 1
    inputs = features(train, 4).reshape(4, -1)
    for label in (0, 2):
        y = train.ravel().copy()
        y[0] = label
        weights = associate(inputs, y, 4)
        assert (query @ weights).argmax() == label
    assert not features(np.array([[-1, -1], [2, 3]]), 4)[0, 0].any()
    with pytest.raises(ValueError):
        associate(inputs, missing.ravel(), 4)


def test_mask_and_context_invariance():
    for family in FAMILIES:
        source, target = make_world(DEV, family)
        for table in (source, target):
            assert len(set(map(tuple, table.order))) == SIZE**2
            x = table.observed(64)
            assert np.all((x >= 0).any(axis=0)) and np.all((x >= 0).any(axis=1))
            assert np.all(x[tuple(table.order[64:].T)] == -1)
            assert np.all(table.observed(128)[tuple(table.order[128:].T)] == -1)
            # Relabel input categories without changing output labels.
            perm = np.random.default_rng(1).permutation(SIZE)
            np.testing.assert_array_equal(features(x[perm], SIZE), features(x, SIZE)[perm])


def test_decisions_need_fresh_worlds_and_negative_control():
    rows = [dict(seed=s, family=f, direct=0, transfer=0, rule_ok=True, entity_ok=True, update_ok=False)
            for s in SEEDS for f in FAMILIES]
    assert gates(rows[:-1])["status"] == "incomplete"
    for row in rows[:2]:
        row["rule_ok"] = False
    assert gates(rows)["rule_ok"]["passed"]
    assert not gates(rows)["update_ok"]["passed"]
    rows[3]["rule_ok"] = False
    assert not gates(rows)["rule_ok"]["passed"]
    rows[2]["transfer"] = 1.0
    assert not gates(rows)["random_control"]


def test_archived_exp6():
    hashes = code_hashes()
    summaries = []
    for seed in SEEDS:
        result = json.loads((ROOT / f"results/exp6/seed{seed}.json").read_text())
        assert hashes == result["hashes"]
        verify(result, seed)
        for world in result["worlds"]:
            summaries.append(summarize(world))
            source, target = make_world(seed, world["family"])
            transfer_x = features(target.observed(64), SIZE)[tuple(target.order[64:].T)]
            for n in (64, 128):
                obs = source.observed(n)
                X = features(obs, SIZE)
                train = tuple(source.order[:n].T)
                method = world["budgets"][str(n)]["methods"]["association"]
                weights = associate(X[train], obs[train], SIZE, method["param"])
                for subset, x in (("test", X[tuple(source.order[160:].T)]), ("transfer", transfer_x)):
                    scores = x @ weights
                    np.testing.assert_array_equal(scores.argmax(1), method[subset]["predictions"])
                    assert method[subset]["covered"] == (scores != 0).any(1).mean()
                if n == 128:
                    entity = world["budgets"]["128"]["entity"]
                    decoded = np.asarray(entity["decoded"])
                    pred = (X[tuple(decoded.T)] @ weights).argmax(1)
                    np.testing.assert_array_equal(pred, entity["predictions"])
    assert gates(summaries)["status"] == "complete"

