"""Minimum-cost assignment (Hungarian algorithm), pure numpy.

SciPy is not installed in this project's venv, so this module provides the one
function we need from it. Same call shape as scipy.optimize.linear_sum_assignment.
Costs must be finite: use a large number, not inf, for forbidden pairs.
"""
import numpy as np


def linear_sum_assignment(cost):
    """Return (rows, cols) of the minimum-cost matching of a rectangular matrix.

    Every row is matched if rows <= cols, otherwise every column is matched.
    """
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2:
        raise ValueError("cost must be a 2-D matrix")
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost must be finite")
    n, m = cost.shape
    if n == 0 or m == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)

    transposed = n > m
    if transposed:
        cost = cost.T
        n, m = m, n

    inf = float("inf")
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    match = np.zeros(m + 1, dtype=int)  # match[j] = row (1-based) on column j
    way = np.zeros(m + 1, dtype=int)

    for i in range(1, n + 1):
        match[0] = i
        j0 = 0
        minv = np.full(m + 1, inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = match[j0]
            free = ~used[1:]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[match[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if match[j0] == 0:
                break
        while True:
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
            if j0 == 0:
                break

    cols = np.nonzero(match[1:])[0]
    rows = match[1:][cols] - 1
    if transposed:
        rows, cols = cols, rows
    order = np.argsort(rows)
    return rows[order].astype(int), cols[order].astype(int)


def _self_test(trials=300, seed=0):
    """Compare against brute force on small random matrices."""
    from itertools import permutations

    rng = np.random.default_rng(seed)
    for _ in range(trials):
        n, m = (int(x) for x in rng.integers(1, 7, size=2))
        cost = rng.random((n, m)) * 10
        if rng.random() < 0.3:
            cost = np.round(cost)  # ties
        r, c = linear_sum_assignment(cost)
        got = cost[r, c].sum()
        k = min(n, m)
        if n <= m:
            best = min(sum(cost[i, p[i]] for i in range(n)) for p in permutations(range(m), n))
        else:
            best = min(sum(cost[p[j], j] for j in range(m)) for p in permutations(range(n), m))
        assert len(r) == k and len(set(r)) == k and len(set(c)) == k, (r, c)
        assert abs(got - best) < 1e-9, (cost, got, best)
    return trials


if __name__ == "__main__":
    print(f"hungarian self-test: {_self_test()} random matrices OK")
