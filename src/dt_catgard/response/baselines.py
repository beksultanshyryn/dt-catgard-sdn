"""Baselines of table 3.5: greedy method and differential evolution.

Both search the same candidate list in the same twin evaluator as NSGA-II.

* Greedy: repeatedly add the candidate with the largest decrease of f1 until no
  rule decreases f1. It ignores ρ (respects only the physical capacity,
  fill ≤ 100 %) and ignores latency and throughput.
* DE/rand/1/bin on [0, 1]^m with bit = x > 0.5; the scalarised objective is the
  equal-weight sum of min-max normalised objectives plus a large penalty times
  the constraint violation; same population and generation budget as NSGA-II.

Each result is re-evaluated under the full constraint set of (2.16) (with packet
replay of borderline policies), so `feasible` is comparable across methods.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
import numpy as np

from ..config import ResponseCfg
from .evaluator import Evaluation, PolicyEvaluator

# ASSUMPTION: DE control parameters (common defaults; the dissertation gives none) and penalty weight
DE_F = 0.5
DE_CR = 0.9
DE_PENALTY = 1e3


@dataclass
class BaselineResult:
    bits: np.ndarray            # selected policy (m,)
    evaluation: Evaluation      # its evaluation under the full constraint set of (2.16)
    elapsed_ms: float
    n_evaluations: int

    @property
    def feasible(self) -> bool:
        return bool(self.evaluation.feasible[0])


def greedy(evaluator: PolicyEvaluator, cfg: ResponseCfg, physical_only: bool = True) -> BaselineResult:
    """physical_only=False (article protocol, R2): the same admissibility constraints (2.16) as NSGA-II."""
    t0 = time.perf_counter()
    m = evaluator.m
    x = np.zeros(m, dtype=bool)
    cur = evaluator.evaluate(x[None, :], replay=False, physical_only=physical_only)
    n_eval = 1
    f1 = cur.F[0, 0]
    while not x.all():
        free = np.flatnonzero(~x)
        X = np.repeat(x[None, :], free.size, axis=0)
        X[np.arange(free.size), free] = True
        ev = evaluator.evaluate(X, replay=False, physical_only=physical_only)
        n_eval += free.size
        gain = np.where(ev.feasible, f1 - ev.F[:, 0], -np.inf)
        best = int(np.argmax(gain))
        if not gain[best] > 1e-12:
            break
        x[free[best]] = True
        f1 = ev.F[best, 0]
    final = evaluator.evaluate(x[None, :], replay=True)
    return BaselineResult(x, final, 1000.0 * (time.perf_counter() - t0), n_eval + 1)


def differential_evolution(evaluator: PolicyEvaluator, cfg: ResponseCfg, seed: int = 0) -> BaselineResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m, n = evaluator.m, int(cfg.population)
    if m == 0:
        final = evaluator.evaluate(np.zeros((1, 0), dtype=bool))
        return BaselineResult(np.zeros(0, dtype=bool), final, 1000.0 * (time.perf_counter() - t0), 1)
    pop = rng.random((n, m))
    ev = evaluator.evaluate(pop > 0.5)
    n_eval = n
    lo, hi = ev.F.min(axis=0), ev.F.max(axis=0)

    resolution = evaluator.resolution()

    def fitness(e: Evaluation) -> np.ndarray:
        # ASSUMPTION: min-max bounds of all points evaluated so far (updated each generation), with the
        # same floor of the range as the knee rule (the twin's resolution of each objective)
        span = np.maximum(hi - lo, resolution)
        span = np.where(span > 0, span, 1.0)
        return ((e.F - lo) / span).sum(axis=1) + DE_PENALTY * e.violation

    for _ in range(int(cfg.generations)):
        idx = np.array([rng.choice(np.delete(np.arange(n), i), 3, replace=False) for i in range(n)])
        mutant = np.clip(pop[idx[:, 0]] + DE_F * (pop[idx[:, 1]] - pop[idx[:, 2]]), 0.0, 1.0)
        cross = rng.random((n, m)) < DE_CR
        cross[np.arange(n), rng.integers(0, m, n)] = True
        trial = np.where(cross, mutant, pop)
        ev_t = evaluator.evaluate(trial > 0.5)
        n_eval += n
        lo, hi = np.minimum(lo, ev_t.F.min(axis=0)), np.maximum(hi, ev_t.F.max(axis=0))
        better = fitness(ev_t) <= fitness(ev)            # one-to-one greedy selection of DE
        pop[better] = trial[better]
        keep = np.where(better, n + np.arange(n), np.arange(n))
        ev = Evaluation.concat([ev, ev_t]).take(keep)
    best = int(np.argmin(fitness(ev)))
    bits = pop[best] > 0.5
    return BaselineResult(bits, ev.take([best]), 1000.0 * (time.perf_counter() - t0), n_eval)

