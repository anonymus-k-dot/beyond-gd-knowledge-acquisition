"""Tests for the additional substitution hypothesis in Exp-6b."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments.exp6b_transfer import OUT, decisions, hashes, run
from lalgo.substitutions import expand


def test_chain_and_inactive_substitutions():
    W = np.zeros((6, 6, 6, 6), dtype=np.float32)
    W[1, 0, 2, 3] = 1  # 0 -> 1 linked to 2 -> 3
    W[3, 2, 4, 5] = 1  # 2 -> 3 linked to 4 -> 5
    expanded = expand(W.reshape(-1, 6)).reshape(W.shape)
    assert np.all(expanded >= W)
    assert expanded[1, 0, 4, 5] == 1
    assert expanded[4, 5, 0, 1] == 0
    assert not expand(np.zeros((8, 2))).any()
    with pytest.raises(ValueError):
        expand(np.ones((4, 2)))


def test_saved_completions():
    record = json.loads((OUT / "transfer.json").read_text())
    assert record["hashes"] == hashes()
    decisions(record["rows"])
    for row in record["rows"]:
        replay = run(row["seed"], row["family"])
        for n in ("64", "128"):
            assert row[n]["original_links"] <= row[n]["expanded_links"]
            for split in ("source", "transfer"):
                m = row[n][split]
                assert m["no_vote"]["n"] == m["no_context"]["n"] + m["novel"]["n"]
                for key, value in m.items():
                    if not key.endswith("_s"):
                        assert value == replay[n][split][key]

