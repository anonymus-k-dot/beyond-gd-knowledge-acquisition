"""CPU checks for Exp-5b scoring, diagnostics and the archived evidence."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import analyze_exp5b as analysis
from exp5b_controls import labels, proximity, structured_controls
from run_exp5b import district_scores, pair_mask, stress


def trial(train, held, cost=10, val=0.8, **kwargs):
    return dict(cost=cost, val={"A_held": val},
                test=dict(A_train=train, A_held=held, per_rel={"district": 0.22}), **kwargs)


def test_thresholds():
    result = analysis.evaluate_predictions(0.6, trial(0.8, 0.75), trial(0.75, 0.7), 40)
    assert result == dict(S1=True, S2=True, S3=True, S4=True, S5_district=0.22)
    result = analysis.evaluate_predictions(1.0, trial(0.79, 0.9), trial(0.78, 0.7), 39)
    assert not any(result[k] for k in ("S1", "S2", "S3", "S4"))
    result = analysis.evaluate_predictions(0.59, trial(0.9, 0.74), trial(0.7, 0.7), None)
    assert not result["S1"] and not result["S2"] and result["S4"] is None


def test_decision_requires_both_worlds():
    rows = [dict(seed=i, predictions={"S2": False}) for i in (200, 201)]
    assert analysis.verdict(rows[:1]) == "incomplete"
    assert analysis.verdict(rows + rows) == "incomplete"
    assert analysis.verdict(rows) == "stop"
    rows[1]["predictions"]["S2"] = True
    assert analysis.verdict(rows) == "stop rule not triggered"


def test_selected_curve_and_unreached_target():
    data = dict(seed=200, K0={"acc": 0.8},
                lpc=[trial(0.95, 1, 20, k=1), trial(0.8, 0.8, 10, k=0)],
                gd_emb=[trial(0.9, 0.95, 60, 0.95, init="mean", lr=0.1, epoch=2),
                        trial(0.7, 0.6, 30, 0.85, init="mean", lr=0.1, epoch=1),
                        trial(1.0, 1.0, 30, 0.6, init="mean", lr=0.2, epoch=1)],
                gd_all=[trial(0.9, 0.9)],
                refs=dict(mean_row=trial(0.1, 0.1), acm=trial(0.6, 0.6)))
    row = analysis.summarize(data)
    assert abs(row["gd_cost_to_target"] - 45) < 1e-6
    assert row["predictions"]["S4"]
    data["lpc"][1]["test"]["A_train"] = 0.99
    row = analysis.summarize(data)
    assert row["gd_cost_ratio"] is None and row["gd_grid_covers_4x"]
    assert row["predictions"]["S4"] is None


def test_pair_denominators_and_empty_group():
    d = stress.RELS.index("district")
    p = SimpleNamespace(ent=torch.tensor([0, 0, 1, 1, 2]), rel=torch.tensor([d, d, 0, d, d]),
                        y=torch.tensor([1, 2, 3, 4, 5]))
    preds = torch.tensor([1, 0, 3, 4, 5])
    groups = district_scores(p, preds, torch.tensor([True, False, False]))
    assert groups["seen"] == dict(correct=1, questions=2, accuracy=0.5)
    assert groups["unseen"] == dict(correct=2, questions=2, accuracy=1.0)
    assert district_scores(p, preds, torch.ones(3, dtype=torch.bool))["unseen"]["accuracy"] is None


def test_controls_use_only_known_derived_labels():
    def fact(city, job, district):
        return dict(city=city, job=job, food=1, country=0, language=1, sector=2, district=district)
    world = SimpleNamespace(known=[0, 1], new_test=[2, 3],
                            facts=[fact(1, 0, 2), fact(1, 1, 1), fact(1, 0, 2), fact(1, 2, 1)])
    assert pair_mask(world) == [True, True, True, False]
    controls = structured_controls(world)
    assert controls["frequency"]["per_rel"]["district"] == 1.0
    assert controls["retrieval"]["per_rel"]["district"] == 0.5
    world.facts[3]["district"] = 7
    assert structured_controls(world)["frequency"]["per_rel"]["district"] == 0.5


def test_perfect_population_reduces_to_label_ridge():
    world = SimpleNamespace(
        values={key: [0, 1] for key in stress.TAUGHT},
        known=[0, 1, 2, 3], new=[4, 5],
        facts=[dict(city=c, job=j, food=f) for c, j, f in
               [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 1, 0), (1, 0, 0)]],
    )
    vocab = SimpleNamespace(slice={key: slice(2*i, 2*i+2) for i, key in enumerate(stress.TAUGHT)})
    with patch.object(stress, "DEV", "cpu"):
        perfect = labels(world, world.known, stress.TAUGHT)
        with patch.object(stress, "behaviour", return_value=perfect):
            comparison = proximity(None, None, torch.eye(4, dtype=torch.double), world, vocab)
    assert comparison["relative_distance"] == 0
    assert set(comparison["mean_correct_probability"].values()) == {1.0}


def test_stress_evidence():
    for seed in analysis.SEEDS:
        data = json.loads((analysis.OUT / f"seed{seed}.json").read_text())
        controls = json.loads((analysis.OUT / f"controls{seed}.json").read_text())
        assert data["seed"] == controls["seed"] == seed
        assert [len(data[k]) for k in ("lpc", "gd_emb", "gd_all")] == [30, 70, 24]
        assert {k: len(v) for k, v in controls["validation"].items()} == {
            "ridge": 30, "lpc_city_job": 3, "ridge_city_job": 3,
        }
        assert data["lpc_rows_identical_known"]
        assert all(x["cost"] == 6000 + 3600 * x["k"] for x in data["lpc"])
        assert all(x["cost"] == 3600 * x["k"] for x in controls["validation"]["ridge"])
        world = stress.PopWorld(seed)
        assert controls["structured"] == structured_controls(world)
        mask = pair_mask(world)
        seen = sum(mask[i] for i in world.new_test)
        assert 0 < seen < len(world.new_test)
        for entry in (*data["lpc"], *data["gd_emb"], *data["gd_all"],
                      *data["refs"].values(), *controls["selected"].values()):
            m = entry["test"]
            groups = m["district_pairs"]
            assert groups["seen"]["questions"] == 4 * seen
            assert groups["unseen"]["questions"] == 4 * (len(world.new_test) - seen)
            correct = sum(g["correct"] for g in groups.values())
            assert abs(correct / 1200 - m["per_rel"]["district"]) < 1e-6
        for name, entry in controls["selected"].items():
            grid = controls["validation"]["ridge" if name == "ridge_one_shot" else name]
            if name == "ridge_one_shot":
                grid = [x for x in grid if x["k"] == 0]
            assert {k: v for k, v in entry.items() if k != "test"} == analysis.pick(grid)

