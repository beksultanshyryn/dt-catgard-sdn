"""Exact hypervolume for minimisation (convergence curve of fig. 3.11).

HV(A, r) is the Lebesgue measure of the region dominated by the set A and
bounded by the reference point r. The computation is exact: the coordinates of
the points cut the box below r into a grid over the first d − 1 objectives; a
point covers a whole grid cell or none of it, so the dominated region above a
cell is [min{a_d : a covers the cell}, r_d). That minimum is a prefix minimum
over the grid (a cumulative minimum along every axis), which costs O(n^(d−1))
for n points. Sets whose grid exceeds a cell budget are first sliced along the
last objective (HSO), which lowers the dimension by one.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

_CELL_BUDGET = 4_000_000     # grid cells per exact evaluation before slicing


def nondominated_mask(F: np.ndarray) -> np.ndarray:
    """Mask of points not weakly dominated by another point (duplicates keep the first copy)."""
    F = np.asarray(F, dtype=float)
    if F.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    le = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    lt = (F[:, None, :] < F[None, :, :]).any(axis=2)
    dominated = (le & lt).any(axis=0)
    duplicate = np.triu(le & le.T, k=1).any(axis=0)
    return ~dominated & ~duplicate


def hypervolume(points: Sequence[Sequence[float]], ref: Sequence[float]) -> float:
    """Exact hypervolume of ``points`` (minimisation) with respect to ``ref``."""
    r = np.asarray(ref, dtype=float).reshape(-1)
    P = np.asarray(points, dtype=float).reshape(-1, r.size)
    P = P[(P < r).all(axis=1)]
    if P.shape[0] == 0:
        return 0.0
    return _hv(P[nondominated_mask(P)], r)


def _hv(P: np.ndarray, r: np.ndarray) -> float:
    n, d = P.shape
    if d == 1:
        return float(r[0] - P[:, 0].min())
    if float(n) ** (d - 1) <= _CELL_BUDGET:
        return _hv_grid(P, r)
    # HSO: slices between consecutive values of the last objective
    P = P[np.argsort(P[:, -1], kind="stable")]
    z = np.append(P[:, -1], r[-1])
    total = 0.0
    for i in range(n):
        depth = z[i + 1] - z[i]
        if depth > 0:
            S = P[: i + 1, :-1]
            total += depth * _hv(S[nondominated_mask(S)], r[:-1])
    return float(total)


def _hv_grid(P: np.ndarray, r: np.ndarray) -> float:
    d = P.shape[1]
    widths, corner = [], []
    for k in range(d - 1):
        grid = np.unique(np.append(P[:, k], r[k]))        # sorted cell boundaries, r_k last
        widths.append(np.diff(grid))
        corner.append(np.searchsorted(grid, P[:, k]))     # cell index of the point's lower corner
    first = np.full([w.size for w in widths], np.inf)    # min a_d of the points with this lower corner
    np.minimum.at(first, tuple(corner), P[:, -1])
    for axis in range(d - 1):                             # prefix minimum = min over covering points
        np.minimum.accumulate(first, axis=axis, out=first)
    volume = widths[0]
    for w in widths[1:]:
        volume = np.multiply.outer(volume, w)
    height = np.where(np.isfinite(first), r[-1] - first, 0.0)
    return float((volume * height).sum())
