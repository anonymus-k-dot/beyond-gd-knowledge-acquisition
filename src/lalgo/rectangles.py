"""Learn fourth-corner predictions from observed categorical triples."""
import numpy as np


def features(observed, classes):
    """Return one vector per pair, with counts of ordered three-corner contexts.

    The only permissible values are -1 (unknown) and integer class indices.
    Each middle corner (h,k) contributes once for every observed (i,k) and
    (h,j) with i != h and j != k, regardless of whether (i,j) is known.
    """
    if observed.ndim != 2 or observed.dtype.kind not in "iu":
        raise ValueError("expected a two-dimensional integer table")
    if classes < 1 or np.any((observed < -1) | (observed >= classes)):
        raise ValueError("invalid category")
    X = np.zeros((*observed.shape, classes**3), dtype=np.float32)
    known = observed >= 0
    rows = [np.flatnonzero(mask) for mask in known]
    cols = [np.flatnonzero(mask) for mask in known.T]
    for h, k in zip(*np.where(known)):
        i = cols[k][cols[k] != h][:, None]
        j = rows[h][rows[h] != k]
        t = (observed[i, k].astype(np.int64) * classes + int(observed[h, k])) * classes + observed[h, j]
        # Distinct query coordinates within each iteration, so += is safe here.
        X[i, j, t] += 1
    return X


def associate(contexts, labels, classes, power=0.0):
    """Return a triple-to-class weight matrix using only local counts."""
    counts = np.zeros((contexts.shape[1], classes), dtype=np.float32)
    for label, row in zip(labels, contexts, strict=True):
        if not 0 <= label < classes:
            raise ValueError("missing training label")
        counts[:, label] += row
    return counts / np.maximum(1, counts.sum(axis=1, keepdims=True)) ** power

