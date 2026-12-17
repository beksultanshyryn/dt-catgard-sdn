"""NSGA-III and MOEA/D for level-2 policy synthesis, and random search: the comparison of reviewer
question 3.7 ("why NSGA-II and not NSGA-III or MOEA/D?") at an equal budget of evaluations.

All three use the policy encoding, the variation operators and the constraint handling of nsga2.py
(binary policies over the candidate rules, two-point crossover with probability cfg.crossover, bit-flip
with 1/m per bit, constraint-domination), so that only the environmental selection differs:

  * NSGA-III (Deb, Jain 2014; constraints: Jain, Deb 2014): non-dominated sorting under
    constraint-domination, the last front is filled by niching on Das-Dennis reference directions in
    normalised objectives (ideal point, extreme points by the achievement scalarising function,
    hyperplane intercepts); mating by binary tournament on feasibility and violation;
  * MOEA/D (Zhang, Li 2007): one subproblem per weight vector (the same Das-Dennis directions),
    normalised Tchebycheff aggregation g = max_k w_k |f_k - z_k| / (z_nad,k - z_k), neighbourhood of
    T subproblems, parents from the neighbourhood with probability delta, at most nr replacements per
    offspring, comparison of an offspring with a subproblem's solution by constraint-domination
    (feasible first, then smaller violation, then smaller g);
  * random search: the same number of uniformly random policies.

Every method returns an NSGA2Result: final population, its evaluation, the feasible non-dominated set
and the knee chosen by the same rule (2.17), so that the benchmark scores them alike. The budget is the
number of evaluated policies of NSGA-II: population × (generations + 1).
"""
from __future__ import annotations

import itertools
import time
from typing import List, Optional

import numpy as np

from ..config import ResponseCfg
from .evaluator import Evaluation, PolicyEvaluator
from .nsga2 import NSGA2Result, _hv_norm, _select, bit_flip, fast_nondominated_sort, mutation_rate, two_point_crossover


def das_dennis(n_obj: int, partitions: int) -> np.ndarray:
    """Das-Dennis simplex-lattice reference directions (rows sum to 1)."""
    out = []
    for c in itertools.combinations(range(partitions + n_obj - 1), n_obj - 1):
        parts = np.diff(np.concatenate([[-1], np.array(c), [partitions + n_obj - 1]])) - 1
        out.append(parts / partitions)
    return np.asarray(out, dtype=float)


def directions_for(n_obj: int, population: int) -> np.ndarray:
    """The largest Das-Dennis set with at most `population` directions (4 objectives, 60: p = 5, 56)."""
    p, best = 1, das_dennis(n_obj, 1)
    while True:
        d = das_dennis(n_obj, p + 1)
        if len(d) > population:
            return best
        p, best = p + 1, d


def budget_of(cfg: ResponseCfg) -> int:
    return int(cfg.population) * (int(cfg.generations) + 1)


def _final(evaluator: PolicyEvaluator, cfg: ResponseCfg, X: np.ndarray, ev: Evaluation, evs: List[Evaluation],
           lo: np.ndarray, hi: np.ndarray, n_eval: int, n_replay: int, t0: float,
           knee_resolution: Optional[np.ndarray]) -> NSGA2Result:
    res = evaluator.resolution() if knee_resolution is None else knee_resolution
    feas = np.flatnonzero(ev.feasible)
    pareto = feas[fast_nondominated_sort(ev.F[feas]) == 0] if feas.size else feas
    if pareto.size:
        _, first = np.unique(X[pareto], axis=0, return_index=True)
        pareto = pareto[np.sort(first)]
    knee, r0, delta, n_adm, note = _select(evaluator, cfg, ev, pareto, res, X)   # the knee rule of NSGA-II
    return NSGA2Result(X=X, evaluation=ev, pareto_idx=pareto, knee=knee,
                       hv_history=[_hv_norm(e, lo, hi) for e in evs],
                       population_history=[e.F.copy() for e in evs], feasible_history=[e.feasible.copy() for e in evs],
                       norm_lo=lo, norm_hi=hi, n_evaluations=n_eval, n_replayed=n_replay,
                       elapsed_ms=1000.0 * (time.perf_counter() - t0), r0=r0, delta_r=delta, n_admissible=n_adm,
                       note=note)


def _feasibility_tournament(violation: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.integers(0, len(violation), n)
    b = rng.integers(0, len(violation), n)
    fa, fb = violation[a] <= 0, violation[b] <= 0
    a_wins = np.where(fa != fb, fa, np.where(~fa, violation[a] < violation[b], rng.random(n) < 0.5))
    return np.where(a_wins, a, b)


# ------------------------------------------------------------------ NSGA-III
def _normalise(F: np.ndarray, ideal: np.ndarray) -> np.ndarray:
    """Normalisation of NSGA-III: translate by the ideal point, intercepts of the hyperplane through the
    extreme points (achievement scalarising function); falls back to the per-objective maximum."""
    Fp = F - ideal
    M = F.shape[1]
    W = np.full((M, M), 1e-6) + np.eye(M) * (1.0 - 1e-6)
    asf = (Fp[None, :, :] / W[:, None, :]).max(axis=2)          # (M, n)
    ext = Fp[asf.argmin(axis=1)]                                  # (M, M) extreme points
    worst = np.maximum(Fp.max(axis=0), 1e-12)
    try:
        b = np.linalg.solve(ext, np.ones(M))
        a = 1.0 / b
        if not np.all(np.isfinite(a)) or np.any(a <= 1e-12):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        a = worst
    return Fp / np.maximum(a, 1e-12)


def _associate(Fn: np.ndarray, refs: np.ndarray):
    """(index of the nearest reference line, perpendicular distance) for every normalised point."""
    u = refs / np.linalg.norm(refs, axis=1, keepdims=True)
    proj = Fn @ u.T                                               # (n, R)
    d2 = (Fn ** 2).sum(axis=1, keepdims=True) - proj ** 2
    d = np.sqrt(np.maximum(d2, 0.0))
    j = d.argmin(axis=1)
    return j, d[np.arange(len(Fn)), j]


def nsga3_survival(F: np.ndarray, violation: np.ndarray, size: int, refs: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    rank = fast_nondominated_sort(F, violation)
    chosen: List[int] = []
    last = None
    for r in range(int(rank.max()) + 1 if len(rank) else 0):
        front = np.flatnonzero(rank == r)
        if len(chosen) + len(front) <= size:
            chosen.extend(front.tolist())
            if len(chosen) == size:
                return np.array(chosen, dtype=np.int64)
        else:
            last = front
            break
    if last is None:
        return np.array(chosen, dtype=np.int64)
    if np.any(violation[last] > 0):          # an infeasible last front: smallest violation first
        order = last[np.argsort(violation[last], kind="stable")]
        return np.array(chosen + order[: size - len(chosen)].tolist(), dtype=np.int64)
    pool = np.array(chosen + last.tolist(), dtype=np.int64)
    Fn = _normalise(F[pool], F[pool].min(axis=0))
    assoc, dist = _associate(Fn, refs)
    n_chosen = len(chosen)
    niche = np.bincount(assoc[:n_chosen], minlength=len(refs)).astype(float)
    cand = list(range(n_chosen, len(pool)))                       # positions in pool of the last front
    excluded = np.zeros(len(refs), dtype=bool)
    out = list(chosen)
    while len(out) < size and cand:
        avail = np.flatnonzero(~excluded)
        if not avail.size:
            break
        mins = avail[niche[avail] == niche[avail].min()]
        j = int(rng.choice(mins))
        members = [c for c in cand if assoc[c] == j]
        if not members:
            excluded[j] = True
            continue
        pick = min(members, key=lambda c: dist[c]) if niche[j] == 0 else int(rng.choice(members))
        out.append(int(pool[pick]))
        cand.remove(pick)
        niche[j] += 1
    return np.array(out, dtype=np.int64)


def run_nsga3(evaluator: PolicyEvaluator, cfg: ResponseCfg, seed: int = 0,
              knee_resolution: Optional[np.ndarray] = None) -> NSGA2Result:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m, mu = evaluator.m, int(cfg.population)
    if m == 0:
        from .nsga2 import run_nsga2
        return run_nsga2(evaluator, cfg, seed, knee_resolution=knee_resolution)
    refs = directions_for(4, mu)
    p_mut = mutation_rate(cfg.mutation, m)
    X = rng.random((mu, m)) < 0.5
    ev = evaluator.evaluate(X)
    n_eval, n_replay = mu, int(ev.replayed.sum())
    lo, hi = ev.F.min(axis=0), ev.F.max(axis=0)
    evs = [ev]
    for _ in range(int(cfg.generations)):
        parents = _feasibility_tournament(ev.violation, mu + (mu % 2), rng)
        C1, C2 = two_point_crossover(X[parents[0::2]], X[parents[1::2]], cfg.crossover, rng)
        Y = bit_flip(np.vstack([C1, C2])[:mu], p_mut, rng)
        ev_y = evaluator.evaluate(Y)
        n_eval += len(Y)
        n_replay += int(ev_y.replayed.sum())
        lo, hi = np.minimum(lo, ev_y.F.min(axis=0)), np.maximum(hi, ev_y.F.max(axis=0))
        XY = np.vstack([X, Y])
        ev_xy = Evaluation.concat([ev, ev_y])
        idx = nsga3_survival(ev_xy.F, ev_xy.violation, mu, refs, rng)
        X, ev = XY[idx], ev_xy.take(idx)
        evs.append(ev)
    return _final(evaluator, cfg, X, ev, evs, lo, hi, n_eval, n_replay, t0, knee_resolution)


# ------------------------------------------------------------------ MOEA/D
def run_moead(evaluator: PolicyEvaluator, cfg: ResponseCfg, seed: int = 0, neighbours: int = 10,
              delta: float = 0.9, nr: int = 2, knee_resolution: Optional[np.ndarray] = None) -> NSGA2Result:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m = evaluator.m
    if m == 0:
        from .nsga2 import run_nsga2
        return run_nsga2(evaluator, cfg, seed, knee_resolution=knee_resolution)
    W = directions_for(4, int(cfg.population))
    N = len(W)
    T = max(2, min(neighbours, N))
    dist = np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2)
    B = np.argsort(dist, axis=1)[:, :T]
    p_mut = mutation_rate(cfg.mutation, m)
    budget = budget_of(cfg)
    X = rng.random((N, m)) < 0.5
    ev = evaluator.evaluate(X)
    n_eval, n_replay = N, int(ev.replayed.sum())
    lo, hi = ev.F.min(axis=0), ev.F.max(axis=0)
    z = ev.F.min(axis=0)
    evs = [ev]
    Wd = np.maximum(W, 1e-6)
    while n_eval < budget:
        n_off = min(N, budget - n_eval)
        order = rng.permutation(N)[:n_off]
        pools = [B[i] if rng.random() < delta else np.arange(N) for i in order]
        pa = np.array([rng.choice(p) for p in pools])
        pb = np.array([rng.choice(p) for p in pools])
        C1, _ = two_point_crossover(X[pa], X[pb], cfg.crossover, rng)
        Y = bit_flip(C1, p_mut, rng)
        ev_y = evaluator.evaluate(Y)
        n_eval += len(Y)
        n_replay += int(ev_y.replayed.sum())
        lo, hi = np.minimum(lo, ev_y.F.min(axis=0)), np.maximum(hi, ev_y.F.max(axis=0))
        z = np.minimum(z, ev_y.F.min(axis=0))
        span = np.where(hi - z > 0, hi - z, 1.0)
        F_cur, v_cur = ev.F.copy(), ev.violation.copy()
        for k, i in enumerate(order):
            fy, vy = ev_y.F[k], ev_y.violation[k]
            nb = pools[k]              # the pool the parents came from is also the one updated
            replaced = 0
            for j in rng.permutation(nb):
                gy = np.max(Wd[j] * np.abs(fy - z) / span)
                gj = np.max(Wd[j] * np.abs(F_cur[j] - z) / span)
                fy_ok, fj_ok = vy <= 0, v_cur[j] <= 0
                better = (fy_ok and not fj_ok) or (not fy_ok and not fj_ok and vy < v_cur[j]) or \
                         (fy_ok and fj_ok and gy < gj)
                if better:
                    X[j] = Y[k]
                    F_cur[j], v_cur[j] = fy, vy
                    ev = _replace_row(ev, ev_y, j, k)
                    replaced += 1
                    if replaced >= nr:
                        break
        evs.append(ev)
    return _final(evaluator, cfg, X, ev, evs, lo, hi, n_eval, n_replay, t0, knee_resolution)


def _replace_row(ev: Evaluation, ev_y: Evaluation, j: int, k: int) -> Evaluation:
    out = ev.take(np.arange(len(ev)))
    for name in Evaluation.__dataclass_fields__:
        getattr(out, name)[j] = getattr(ev_y, name)[k]
    return out


# ------------------------------------------------------------------ random
def run_random(evaluator: PolicyEvaluator, cfg: ResponseCfg, seed: int = 0,
               knee_resolution: Optional[np.ndarray] = None) -> NSGA2Result:
    """Random search with the budget of NSGA-II; the result keeps the feasible non-dominated policies."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m = evaluator.m
    if m == 0:
        from .nsga2 import run_nsga2
        return run_nsga2(evaluator, cfg, seed, knee_resolution=knee_resolution)
    X = rng.random((budget_of(cfg), m)) < 0.5
    ev = evaluator.evaluate(X)
    lo, hi = ev.F.min(axis=0), ev.F.max(axis=0)
    feas = np.flatnonzero(ev.feasible)
    keep = feas[fast_nondominated_sort(ev.F[feas]) == 0] if feas.size else np.argsort(ev.violation)[:1]
    return _final(evaluator, cfg, X[keep], ev.take(keep), [ev.take(keep)], lo, hi, len(X), int(ev.replayed.sum()),
                  t0, knee_resolution)
