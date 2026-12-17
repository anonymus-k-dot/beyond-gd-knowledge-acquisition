"""Categorical tables for Exp-6. Keep the rule and hidden labels in the evaluator."""
from dataclasses import dataclass

import numpy as np

SIZE = 16
FAMILIES = ("cyclic", "xor", "random")
DEV = 610
SEEDS = tuple(range(611, 616))


@dataclass(frozen=True)
class Table:
    values: np.ndarray
    order: np.ndarray

    def observed(self, n):
        result = np.full_like(self.values, -1)
        cells = self.order[:n]
        result[tuple(cells.T)] = self.values[tuple(cells.T)]
        return result

    def targets(self, cells):
        return self.values[tuple(cells.T)]


def make_world(seed, family):
    """Return two independent input alphabets sharing a district code."""
    if family not in FAMILIES:
        raise ValueError(family)
    streams = np.random.SeedSequence([seed, FAMILIES.index(family)]).spawn(5)
    output = np.random.default_rng(streams[0]).permutation(SIZE)

    def sample(rule_seed, split_seed):
        rng = np.random.default_rng(rule_seed)
        city, job = rng.permutation(SIZE)[:, None], rng.permutation(SIZE)[None, :]
        if family == "cyclic":
            values = output[(city + job) % SIZE]
        elif family == "xor":
            values = output[city ^ job]
        else:
            values = rng.integers(SIZE, size=(SIZE, SIZE))

        split = np.random.default_rng(split_seed)
        while True:
            cells = np.stack(np.unravel_index(split.permutation(SIZE**2), values.shape), axis=1)
            if all(np.unique(cells[:64, i]).size == SIZE for i in (0, 1)):
                return Table(values, cells)

    return sample(*streams[1:3]), sample(*streams[3:5])

