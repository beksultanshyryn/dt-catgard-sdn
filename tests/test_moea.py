"""response/moea.py: NSGA-III, MOEA/D and random search with the operators and budget of NSGA-II."""
import numpy as np
import pytest

from dt_catgard.config import ResponseCfg
from dt_catgard.response import PolicyEvaluator, generate_candidates, make_context, run_nsga2
from dt_catgard.response.moea import (budget_of, das_dennis, directions_for, nsga3_survival, run_moead,
                                      run_nsga3, run_random)
from dt_catgard.topology import Topology


def test_das_dennis():
    d = das_dennis(4, 5)
    assert d.shape == (56, 4) and np.allclose(d.sum(axis=1), 1.0) and (d >= 0).all()
    assert len(np.unique(d, axis=0)) == 56
    assert len(directions_for(4, 60)) == 56 and len(directions_for(3, 60)) == 55


@pytest.mark.parametrize("cls", ["DDoS", "FlowTableSaturation", "ControlPlaneFlood", "PolicyViolation"])
def test_methods_same_budget_and_knee(cls):
    cfg = ResponseCfg(population=30, generations=8)
    ctx = make_context(Topology.fig3_1(), cls, np.random.default_rng(3))
    cands = generate_candidates(ctx)
    out = {}
    for name, fn in (("nsga2", run_nsga2), ("nsga3", run_nsga3), ("moead", run_moead), ("random", run_random)):
        ev = PolicyEvaluator(ctx, cands, cfg, seed=1)
        r = fn(ev, cfg, seed=1)
        out[name] = r
        assert r.n_evaluations <= budget_of(cfg) and r.n_evaluations >= budget_of(cfg) - cfg.population
        if r.knee is not None:            # the knee is a feasible point of the reported front
            assert r.evaluation.feasible[r.knee]
            assert np.isclose(r.evaluation.F[r.pareto_idx], r.evaluation.F[r.knee]).all(axis=1).any()
        F = r.evaluation.F[r.pareto_idx]
        # the reported set is non-dominated and feasible
        assert r.evaluation.feasible[r.pareto_idx].all()
        for a in F:
            assert not ((F <= a).all(axis=1) & (F < a).any(axis=1)).any()
    assert out["nsga2"].n_evaluations == budget_of(cfg)


def test_nsga3_survival_keeps_size_and_first_fronts():
    rng = np.random.default_rng(0)
    F = rng.random((40, 4))
    v = np.zeros(40)
    v[:5] = 1.0                                  # five infeasible
    idx = nsga3_survival(F, v, 20, das_dennis(4, 3), rng)
    assert len(idx) == 20 and len(set(idx.tolist())) == 20
    assert not set(range(5)) & set(idx.tolist())  # infeasible ones are not needed to fill 20
