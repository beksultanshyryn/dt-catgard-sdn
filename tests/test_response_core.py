"""Tests of the response core: sorting, crowding, constraint-domination, hypervolume, knee (2.17)."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from dt_catgard.config import ResponseCfg
from dt_catgard.response.hypervolume import hypervolume, nondominated_mask
from dt_catgard.response.nsga2 import (bit_flip, constraint_dominates, crowding_distance, fast_nondominated_sort,
                                       knee_point, mutation_rate, survival, tournament, two_point_crossover)


# ------------------------------------------------------------- sorting
def test_fast_nondominated_sort_hand_made():
    F = np.array([[1, 5], [2, 3], [4, 1],      # front 0
                  [2, 6], [3, 4], [5, 2],      # front 1
                  [6, 6]], dtype=float)        # front 2
    assert fast_nondominated_sort(F).tolist() == [0, 0, 0, 1, 1, 1, 2]


def test_fast_nondominated_sort_duplicates_share_a_front():
    F = np.array([[1, 1], [1, 1], [2, 2]], dtype=float)
    assert fast_nondominated_sort(F).tolist() == [0, 0, 1]


def test_crowding_distance_hand_made():
    F = np.array([[0, 4], [1, 2], [2, 1], [4, 0]], dtype=float)
    cd = crowding_distance(F)
    assert np.isinf(cd[0]) and np.isinf(cd[3])
    # point 1: (2-0)/4 + (4-1)/4 = 1.25 ; point 2: (4-1)/4 + (2-0)/4 = 1.25
    assert cd[1] == pytest.approx(1.25) and cd[2] == pytest.approx(1.25)


def test_crowding_distance_two_points_are_boundary():
    assert np.isinf(crowding_distance(np.array([[0.0, 1.0], [1.0, 0.0]]))).all()


# --------------------------------------------------- constraint-domination
def test_constraint_domination_rules():
    good, bad = np.array([1.0, 1.0]), np.array([5.0, 5.0])
    # feasible beats infeasible even with worse objectives
    assert constraint_dominates(bad, good, 0.0, 0.3)
    assert not constraint_dominates(good, bad, 0.3, 0.0)
    # among infeasible the smaller violation wins
    assert constraint_dominates(bad, good, 0.1, 0.2)
    assert not constraint_dominates(good, bad, 0.2, 0.1)
    # among feasible: Pareto dominance
    assert constraint_dominates(good, bad, 0.0, 0.0)
    assert not constraint_dominates(np.array([1.0, 5.0]), np.array([5.0, 1.0]), 0.0, 0.0)


def test_sort_puts_infeasible_behind_feasible():
    F = np.array([[0.0, 0.0], [5.0, 5.0], [6.0, 1.0]])
    v = np.array([0.5, 0.0, 0.0])
    rank = fast_nondominated_sort(F, v)
    assert rank[1] == 0 and rank[2] == 0 and rank[0] == 1


def test_survival_keeps_first_front_and_extremes():
    F = np.array([[0, 4], [1, 2], [1.1, 1.9], [2, 1], [4, 0], [5, 5]], dtype=float)
    idx, rank, _ = survival(F, np.zeros(len(F)), 4)
    assert set(idx.tolist()) <= {0, 1, 2, 3, 4} and {0, 4} <= set(idx.tolist())
    assert (rank == 0).all()


def test_tournament_prefers_feasible():
    rng = np.random.default_rng(0)
    rank = np.array([0, 0])
    crowd = np.array([1.0, 1.0])
    winners = tournament(rank, crowd, np.array([0.0, 1.0]), 400, rng)
    # every tournament that contains index 0 is won by it, so index 1 wins only 1 vs 1 pairings (≈ 25 %)
    assert 0.6 < (winners == 0).mean() < 0.9


def test_variation_operators():
    rng = np.random.default_rng(1)
    P1 = np.zeros((50, 10), dtype=bool)
    P2 = np.ones((50, 10), dtype=bool)
    C1, C2 = two_point_crossover(P1, P2, 1.0, rng)
    assert (C1 ^ C2).all()                          # genes are exchanged, never lost
    assert (C1.sum(axis=1) <= 10).all()
    X = bit_flip(np.zeros((2000, 20), dtype=bool), mutation_rate("1/m", 20), rng)
    assert X.mean() == pytest.approx(1 / 20, abs=0.01)


# ---------------------------------------------------------- hypervolume
def _hv_inclusion_exclusion(P, r):
    P, r = np.asarray(P, float), np.asarray(r, float)
    total = 0.0
    for k in range(1, len(P) + 1):
        for c in itertools.combinations(range(len(P)), k):
            corner = P[list(c)].max(axis=0)
            total += (-1) ** (k + 1) * np.prod(np.maximum(r - corner, 0.0))
    return total


def test_hypervolume_known_values():
    assert hypervolume([[1.0, 2.0]], [3.0, 3.0]) == pytest.approx(2.0)            # single point: product
    assert hypervolume([[1.0, 2.0], [2.0, 1.0]], [3.0, 3.0]) == pytest.approx(3.0)
    assert hypervolume([[0.5, 0.5, 0.5]], [1.0, 1.0, 1.0]) == pytest.approx(0.125)
    assert hypervolume([[0.0, 0.0, 0.0, 0.0]], [1.1] * 4) == pytest.approx(1.1 ** 4)
    # two 3-D boxes: 1·1·2 + 2·1·1 − overlap 1·1·1 = 3
    assert hypervolume([[1, 1, 0], [0, 1, 1]], [2, 2, 2]) == pytest.approx(3.0)
    # dominated and out-of-box points add nothing
    assert hypervolume([[1, 1], [2, 2], [4, 0]], [3, 3]) == pytest.approx(4.0)
    assert hypervolume([], [1.0, 1.0]) == 0.0


@pytest.mark.parametrize("d", [2, 3, 4])
def test_hypervolume_matches_inclusion_exclusion(d):
    rng = np.random.default_rng(d)
    for _ in range(15):
        P = rng.random((int(rng.integers(1, 8)), d))
        assert hypervolume(P, np.full(d, 1.1)) == pytest.approx(_hv_inclusion_exclusion(P, np.full(d, 1.1)))


def test_nondominated_mask():
    F = np.array([[1, 2], [2, 1], [2, 2], [1, 2]], dtype=float)
    assert nondominated_mask(F).tolist() == [True, True, False, False]


# ---------------------------------------------------------------- knee
def test_knee_point_hand_made_front():
    # normalised front: (0,1), (0.1,0.1), (1,0); the middle one is the knee
    F = np.array([[0.0, 10.0], [1.0, 1.0], [10.0, 0.0], [9.0, 9.0]])
    feasible = np.array([True, True, True, True])
    assert knee_point(F, feasible, np.zeros(4), 0.1) == 1


def test_knee_point_uses_only_feasible_and_penalises_conflicts():
    F = np.array([[0.0, 10.0], [1.0, 1.0], [10.0, 0.0], [1.5, 0.8]])
    assert knee_point(F, np.ones(4, dtype=bool), np.zeros(4), 0.1) == 1
    # an infeasible knee is ignored
    assert knee_point(F, np.array([True, False, True, True]), np.zeros(4), 0.1) == 3
    # conflicts move the choice to another point of the Pareto set
    assert knee_point(F, np.ones(4, dtype=bool), np.array([0, 50, 0, 0]), 0.1) == 3
    # a dominated point is never chosen, whatever the penalties of the others
    G = np.array([[0.0, 10.0], [1.0, 1.0], [10.0, 0.0], [2.0, 2.0]])
    assert knee_point(G, np.ones(4, dtype=bool), np.array([50, 50, 50, 0]), 0.1) != 3
    # nothing feasible -> no automatic action
    assert knee_point(F, np.zeros(4, dtype=bool), np.zeros(4), 0.1) is None


def test_knee_resolution_floor():
    # the second objective differs by 1e-4 only: without a floor it gets the full unit range
    F = np.array([[0.0, 1.0001], [1.0, 1.0]])
    assert knee_point(F, np.ones(2, dtype=bool), np.zeros(2), 0.0, resolution=np.array([0.01, 0.01])) == 0


def test_mutation_rate_spec():
    assert mutation_rate("1/m", 25) == pytest.approx(0.04)
    assert mutation_rate(0.2, 25) == pytest.approx(0.2)
    assert ResponseCfg().mutation == "1/m"
