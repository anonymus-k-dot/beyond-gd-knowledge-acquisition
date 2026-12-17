"""Complete unobserved associations through equivalence of observed substitutions."""
import numpy as np
from scipy.sparse.csgraph import connected_components


def expand(associations):
    """Map [triple, answer] counts to binary completions. No query data needed."""
    if associations.ndim != 2:
        raise ValueError("expected a matrix")
    n = associations.shape[1]
    if associations.shape != (n**3, n) or np.any(associations < 0):
        raise ValueError("expected nonnegative counts for n**3 triples and n outputs")
    corners = (associations > 0).reshape((n,) * 4)

    def linked(order):
        # Group four axes into two ordered pairs. A co-occurrence is an
        # undirected edge connecting two substitutions on the same axis.
        edges = corners.transpose(order).reshape(n*n, n*n)
        _, group = connected_components(edges, directed=False)
        active = edges.any(0) | edges.any(1)
        same = group[:, None] == group[None, :]
        same &= active[:, None] & active[None, :]
        return same.reshape(corners.shape).transpose(np.argsort(order))

    # b -> a with c -> d, and b -> c with a -> d, in separate graphs.
    completed = linked((1, 0, 2, 3)) | linked((1, 2, 0, 3))
    return completed.reshape(associations.shape).astype(np.float32)

