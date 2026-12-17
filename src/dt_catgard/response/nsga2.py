"""NSGA-II policy synthesis in the digital twin (section 2.5, Algorithm 1) and knee selection (2.17).

Deb, Pratap, Agarwal, Meyarivan (2002): fast non-dominated sorting, crowding
distance, binary tournament with constraint-domination, elitist (μ+λ) survival.
Policies are binary vectors over m candidate rules; variation is two-point
crossover (probability 0.9) and bit-flip mutation with probability 1/m per bit
(section 3.5: population 60, 20 generations).

Constraint-domination: a feasible policy beats an infeasible one; of two
infeasible policies the smaller total violation wins; of two feasible policies
Pareto dominance (in the tournament: lower rank, then larger crowding distance).

The knee (2.17) is taken over the ADMISSIBLE policies of the final feasible
front: those whose predicted residual risk f1 lies below the risk of the empty
policy R0 = f1(∅) by more than the twin's resolution of f1 (``admissibility``;
the resolution is the floor of the knee normalisation, PolicyEvaluator.resolution).
On a front whose policies all leave the risk where it is -- a flat front -- (2.17)
would otherwise pick a policy without a predicted effect; with no admissible
policy the result carries no knee and the note "no admissible policy", and the
engine falls back to the level-1 template or alerts the operator.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..config import ResponseCfg
from .evaluator import Evaluation, PolicyEvaluator
from .hypervolume import hypervolume

HV_REF = 1.1   # reference point of the normalised hypervolume (every dimension)
NOTE_KNEE, NOTE_NO_FEASIBLE, NOTE_NO_ADMISSIBLE = "knee", "no feasible policy", "no admissible policy"


# ----------------------------------------------------------------- sorting
def fast_nondominated_sort(F: np.ndarray, violation: Optional[np.ndarray] = None) -> np.ndarray:
    """Rank (0 = first front) of every row of F under constraint-domination.

    Without ``violation`` this is the plain fast non-dominated sort of Deb et al.
    """
    F = np.asarray(F, dtype=float)
    n = F.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    v = np.zeros(n) if violation is None else np.asarray(violation, dtype=float)
    dom = constraint_dominates(F[:, None, :], F[None, :, :], v[:, None], v[None, :])   # dom[i, j]: i dominates j
    count = dom.sum(axis=0)
    rank = np.full(n, -1, dtype=np.int64)
    front = np.flatnonzero(count == 0)
    r = 0
    while front.size:
        rank[front] = r
        count = count - dom[front].sum(axis=0)
        count[rank >= 0] = -1
        front = np.flatnonzero(count == 0)
        r += 1
    return rank


def constraint_dominates(Fa: np.ndarray, Fb: np.ndarray, va: np.ndarray, vb: np.ndarray) -> np.ndarray:
    """Constraint-domination of a over b (broadcasting over leading dimensions)."""
    pareto = (Fa <= Fb).all(axis=-1) & (Fa < Fb).any(axis=-1)
    a_feas, b_feas = np.asarray(va) <= 0.0, np.asarray(vb) <= 0.0
    return (a_feas & ~b_feas) | (~a_feas & ~b_feas & (va < vb)) | (a_feas & b_feas & pareto)


def crowding_distance(F: np.ndarray) -> np.ndarray:
    """Crowding distance within one front (boundary points get +inf)."""
    F = np.asarray(F, dtype=float)
    n, d = F.shape
    dist = np.zeros(n)
    if n <= 2:
        dist[:] = np.inf
        return dist
    for k in range(d):
        order = np.argsort(F[:, k], kind="stable")
        fk = F[order, k]
        dist[order[0]] = dist[order[-1]] = np.inf
        span = fk[-1] - fk[0]
        if span > 0:
            dist[order[1:-1]] += (fk[2:] - fk[:-2]) / span
    return dist


def survival(F: np.ndarray, violation: np.ndarray, size: int):
    """Elitist (μ+λ) survival: fill by fronts, break the last front by crowding distance."""
    rank = fast_nondominated_sort(F, violation)
    crowd = np.zeros(len(rank))
    chosen: List[int] = []
    for r in range(int(rank.max()) + 1 if len(rank) else 0):
        front = np.flatnonzero(rank == r)
        cd = crowding_distance(F[front])
        crowd[front] = cd
        if len(chosen) + len(front) <= size:
            chosen.extend(front.tolist())
        else:
            order = np.argsort(-cd, kind="stable")
            chosen.extend(front[order[: size - len(chosen)]].tolist())
            break
    idx = np.array(chosen, dtype=np.int64)
    return idx, rank[idx], crowd[idx]


def tournament(rank: np.ndarray, crowd: np.ndarray, violation: np.ndarray, n: int,
               rng: np.random.Generator) -> np.ndarray:
    """Binary tournament with constraint-domination (feasible > infeasible; smaller
    violation; lower rank; larger crowding distance)."""
    a = rng.integers(0, len(rank), n)
    b = rng.integers(0, len(rank), n)
    fa, fb = violation[a] <= 0, violation[b] <= 0
    a_wins = np.where(fa != fb, fa,
                      np.where(~fa, violation[a] < violation[b],
                               np.where(rank[a] != rank[b], rank[a] < rank[b], crowd[a] >= crowd[b])))
    return np.where(a_wins, a, b)


def two_point_crossover(P1: np.ndarray, P2: np.ndarray, prob: float, rng: np.random.Generator):
    n, m = P1.shape
    C1, C2 = P1.copy(), P2.copy()
    if m < 2:
        return C1, C2
    do = rng.random(n) < prob
    cuts = np.sort(rng.integers(0, m + 1, size=(n, 2)), axis=1)
    pos = np.arange(m)[None, :]
    swap = do[:, None] & (pos >= cuts[:, :1]) & (pos < cuts[:, 1:])
    C1[swap], C2[swap] = P2[swap], P1[swap]
    return C1, C2


def bit_flip(X: np.ndarray, prob: float, rng: np.random.Generator) -> np.ndarray:
    return X ^ (rng.random(X.shape) < prob)


def mutation_rate(spec, m: int) -> float:
    """Per-bit mutation probability; "1/m" as in section 3.5."""
    if isinstance(spec, str):
        if spec.replace(" ", "") == "1/m":
            return 1.0 / max(m, 1)
        return float(spec)
    return float(spec)


# -------------------------------------------------------------- knee (2.17)
def restore_effect(evaluator: PolicyEvaluator, X: np.ndarray) -> np.ndarray:
    """(P,) bool: the policy removes the unauthorised installed rules (restore_policy) and the context has
    some. That effect the twin resolves whatever f1 says: an unauthorised rule may carry no traffic at the
    moment of the decision (a blackhole, the hijack of an idle service, a tunnel between two bursts), so f1
    stays flat although the policy is violated and its restoration is the response of the class."""
    X = np.asarray(X, dtype=bool)
    if X.size == 0 or not evaluator.is_restore.any() or all(r.authorised for r in evaluator.ctx.installed_rules):
        return np.zeros(X.shape[0], dtype=bool)
    return X[:, evaluator.is_restore].any(axis=1)


def admissibility(evaluator: PolicyEvaluator, F: np.ndarray, resolution: np.ndarray,
                  X: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float, float]:
    """(mask of the admissible policies among the rows of F, R0, delta_R): a policy is admissible when its
    predicted residual risk f1 is below the risk of the empty policy R0 = f1(∅) by more than the twin's
    resolution of f1, delta_R = resolution[0] (RESOLUTION_RISK_SHARE of the total risk): the twin predicts
    an effect it can resolve -- or, with the policies X given, when it restores the approved policy while
    unauthorised rules are installed (restore_effect). The evaluation of the empty policy is a reference,
    not counted in the budget."""
    F = np.asarray(F, dtype=float)
    r0 = float(evaluator.evaluate(np.zeros((1, evaluator.m), dtype=bool), replay=False).F[0, 0])
    delta = float(np.asarray(resolution, dtype=float)[0])
    adm = (r0 - F[:, 0] > delta) if F.size else np.zeros(0, dtype=bool)
    if X is not None and F.size:
        adm = adm | restore_effect(evaluator, X)
    return adm, r0, delta


def select_recovery_first(ev: Evaluation, feasible: np.ndarray, admissible: Optional[np.ndarray], eps: float,
                          margin: float = 0.0, X: Optional[np.ndarray] = None, is_meter: Optional[np.ndarray] = None,
                          prefer_deterministic: bool = True) -> Optional[int]:
    """(2.17'): recovery first, then legitimate throughput. Among the feasible (and admissible) policies whose
    predicted share of the targeted traffic left (Evaluation.attack_left) is at most eps - margin, the one with the
    most legitimate throughput, then the lowest TCAM fill, latency and number of rules; with prefer_deterministic a
    policy using a meter and lying within margin of the threshold goes after the others (the meter model is where
    the twin errs). If no policy is predicted to recover: the least targeted traffic left, then the most legitimate
    throughput (the edge of the front, as the greedy baseline). Returns the row of ev, or None."""
    ok = np.asarray(feasible, dtype=bool)
    if admissible is not None:
        ok = ok & np.asarray(admissible, dtype=bool)
    cand = np.flatnonzero(ok)
    if cand.size == 0 or ev.attack_left is None:
        return None
    left, legit = np.asarray(ev.attack_left, dtype=float), np.asarray(ev.legit_bps, dtype=float)
    n = len(left)
    nrules = np.asarray(X, dtype=bool).sum(axis=1) if X is not None else np.zeros(n)
    meters = ((np.asarray(X, dtype=bool) & np.asarray(is_meter, dtype=bool)[None, :]).any(axis=1)
              if (prefer_deterministic and X is not None and is_meter is not None and len(is_meter)) else np.zeros(n, dtype=bool))
    thr = float(eps) - float(margin)
    rec = cand[left[cand] <= thr]
    if rec.size:
        border = meters[rec] & (left[rec] > max(thr - float(margin), 0.0))
        order = np.lexsort((nrules[rec], ev.F[rec, 1], ev.F[rec, 2], -legit[rec], border.astype(int)))
        return int(rec[order[0]])
    order = np.lexsort((-legit[cand], left[cand]))
    return int(cand[order[0]])


def knee_point(F: np.ndarray, feasible: np.ndarray, conflicts: np.ndarray, lambda_c: float,
               resolution: Optional[np.ndarray] = None, admissible: Optional[np.ndarray] = None) -> Optional[int]:
    """π* = argmin over the FEASIBLE Pareto set of ‖f_norm(π) − z_ideal‖₂ + λ_c·Conflicts(π) (2.17).

    Objectives are normalised over the feasible Pareto set, f_norm = (f − z_ideal)/range,
    where z_ideal is the best value of each objective separately. ASSUMPTION: the range
    of an objective is floored at ``resolution`` (the twin's resolution of that
    objective), so that differences below it (e.g. one TCAM entry) do not get the
    full weight of a unit range; ``resolution=None`` gives plain min-max normalisation.
    ``admissible`` (bool mask, default: all) restricts the set to the admissible
    policies (``admissibility``): no inadmissible policy can dominate an admissible
    one (its f1 is not lower), so the non-dominated admissible policies are the
    admissible part of the feasible Pareto set, and the front is normalised over
    that part. Returns the row index into F, or None if no policy qualifies.
    """
    F = np.asarray(F, dtype=float)
    ok = np.asarray(feasible, dtype=bool)
    if admissible is not None:
        ok = ok & np.asarray(admissible, dtype=bool)
    cand = np.flatnonzero(ok)
    if cand.size == 0:
        return None
    front = cand[fast_nondominated_sort(F[cand]) == 0]
    Ff = F[front]
    z_ideal, worst = Ff.min(axis=0), Ff.max(axis=0)
    span = worst - z_ideal
    if resolution is not None:
        span = np.maximum(span, np.asarray(resolution, dtype=float))
    span = np.where(span > 0, span, 1.0)
    dist = np.linalg.norm((Ff - z_ideal) / span, axis=1) + lambda_c * np.asarray(conflicts, dtype=float)[front]
    return int(front[np.argmin(dist)])


# ------------------------------------------------------------------ result
@dataclass
class NSGA2Result:
    X: np.ndarray                 # final population (μ, m)
    evaluation: Evaluation        # its evaluation
    pareto_idx: np.ndarray        # rows of X on the feasible non-dominated set
    knee: Optional[int]           # row of X selected by (2.17) among the admissible policies; None = none
    hv_history: List[float]       # normalised HV of the feasible non-dominated set; [0] = initial population,
                                  # [g] = population after generation g
    population_history: List[np.ndarray] = field(default_factory=list)   # objectives per generation (same index)
    feasible_history: List[np.ndarray] = field(default_factory=list)
    norm_lo: Optional[np.ndarray] = None
    norm_hi: Optional[np.ndarray] = None
    n_evaluations: int = 0
    n_replayed: int = 0
    elapsed_ms: float = 0.0
    r0: Optional[float] = None    # predicted residual risk of the empty policy, f1(∅)
    delta_r: Optional[float] = None   # the twin's resolution of f1: admissible means f1 < r0 - delta_r
    n_admissible: int = 0         # admissible policies on the feasible non-dominated set
    note: str = ""                # NOTE_KNEE | NOTE_NO_FEASIBLE | NOTE_NO_ADMISSIBLE

    @property
    def pareto_F(self) -> np.ndarray:
        return self.evaluation.F[self.pareto_idx]


def _select(evaluator: PolicyEvaluator, cfg: ResponseCfg, ev: Evaluation, pareto: np.ndarray, res: np.ndarray,
            X: Optional[np.ndarray] = None):
    """(knee, r0, delta_r, n_admissible, note) of the final population X: the knee (2.17) over the admissible
    feasible policies."""
    adm, r0, delta = admissibility(evaluator, ev.F, res, X)
    selection = getattr(cfg, "selection", "knee")
    if selection == "recovery_first" and X is not None:
        knee = select_recovery_first(ev, ev.feasible, adm, getattr(cfg, "recovery_eps", 0.10), getattr(cfg, "recovery_margin", 0.0),
                                     X, evaluator.is_meter, getattr(cfg, "prefer_deterministic", True))
    elif selection == "knee_recovery" and ev.attack_left is not None:
        # (2.17') the knee among the admissible policies the twin predicts to recover (attack_left <= eps - margin);
        # none predicted to recover -> the knee of the admissible front as before
        thr = float(getattr(cfg, "recovery_eps", 0.10)) - float(getattr(cfg, "recovery_margin", 0.0))
        rec = adm & (np.asarray(ev.attack_left, dtype=float) <= thr)
        knee = knee_point(ev.F, ev.feasible, ev.soft_conflicts, cfg.lambda_c, res, admissible=rec if (rec & ev.feasible).any() else adm)
    else:
        knee = knee_point(ev.F, ev.feasible, ev.soft_conflicts, cfg.lambda_c, res, admissible=adm)
    n_adm = int(adm[pareto].sum()) if len(pareto) else 0
    note = NOTE_KNEE if knee is not None else (NOTE_NO_ADMISSIBLE if ev.feasible.any() else NOTE_NO_FEASIBLE)
    return knee, r0, delta, n_adm, note


# ---------------------------------------------------------------- NSGA-II
def run_nsga2(evaluator: PolicyEvaluator, cfg: ResponseCfg, seed: int = 0, record_population: bool = True,
              knee_resolution: Optional[np.ndarray] = None) -> NSGA2Result:
    """NSGA-II loop of Algorithm 1 (level 2): random init → evaluate in the twin →
    non-dominated sort + crowding → selection, crossover, mutation → elitist survival,
    for cfg.generations generations; the knee of the admissible part of the final feasible front
    is selected by (2.17) with ``knee_resolution`` (default: evaluator.resolution())."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    m, mu = evaluator.m, int(cfg.population)
    res = evaluator.resolution() if knee_resolution is None else knee_resolution
    if m == 0:
        X = np.zeros((1, 0), dtype=bool)
        ev = evaluator.evaluate(X)
        pareto = np.flatnonzero(ev.feasible)
        knee, r0, delta, n_adm, note = _select(evaluator, cfg, ev, pareto, res, X)
        hv = [_hv_norm(ev, ev.F.min(axis=0), ev.F.max(axis=0))]
        return NSGA2Result(X, ev, pareto, knee, hv, [ev.F.copy()], [ev.feasible.copy()],
                           ev.F.min(axis=0), ev.F.max(axis=0), 1, int(ev.replayed.sum()),
                           1000.0 * (time.perf_counter() - t0), r0, delta, n_adm, note)
    p_mut = mutation_rate(cfg.mutation, m)
    # ASSUMPTION: random initial policies with density 1/2 per bit (the text says only "random")
    X = rng.random((mu, m)) < 0.5
    ev = evaluator.evaluate(X)
    n_eval, n_replay = mu, int(ev.replayed.sum())
    lo, hi = ev.F.min(axis=0), ev.F.max(axis=0)
    idx, rank, crowd = survival(ev.F, ev.violation, mu)
    X, ev = X[idx], ev.take(idx)
    evs = [ev]
    for _ in range(int(cfg.generations)):
        parents = tournament(rank, crowd, ev.violation, mu + (mu % 2), rng)
        P1, P2 = X[parents[0::2]], X[parents[1::2]]
        C1, C2 = two_point_crossover(P1, P2, cfg.crossover, rng)
        Y = bit_flip(np.vstack([C1, C2])[:mu], p_mut, rng)
        ev_y = evaluator.evaluate(Y)
        n_eval += len(Y)
        n_replay += int(ev_y.replayed.sum())
        lo, hi = np.minimum(lo, ev_y.F.min(axis=0)), np.maximum(hi, ev_y.F.max(axis=0))
        XY = np.vstack([X, Y])
        ev_xy = Evaluation.concat([ev, ev_y])
        idx, rank, crowd = survival(ev_xy.F, ev_xy.violation, mu)
        X, ev = XY[idx], ev_xy.take(idx)
        evs.append(ev)
    # fixed normalisation per run: bounds of all evaluated points (parents and offspring)
    hv_hist = [_hv_norm(e, lo, hi) for e in evs]
    feas = np.flatnonzero(ev.feasible)
    pareto = feas[fast_nondominated_sort(ev.F[feas]) == 0] if feas.size else feas
    # one copy of each distinct policy on the front
    if pareto.size:
        _, first = np.unique(X[pareto], axis=0, return_index=True)
        pareto = pareto[np.sort(first)]
    knee, r0, delta, n_adm, note = _select(evaluator, cfg, ev, pareto, res, X)
    return NSGA2Result(
        X=X, evaluation=ev, pareto_idx=pareto, knee=knee, hv_history=hv_hist,
        population_history=[e.F.copy() for e in evs] if record_population else [],
        feasible_history=[e.feasible.copy() for e in evs] if record_population else [],
        norm_lo=lo, norm_hi=hi, n_evaluations=n_eval, n_replayed=n_replay,
        elapsed_ms=1000.0 * (time.perf_counter() - t0), r0=r0, delta_r=delta, n_admissible=n_adm, note=note)


def _hv_norm(ev: Evaluation, lo: np.ndarray, hi: np.ndarray) -> float:
    """Hypervolume of the feasible non-dominated set in [0, 1]-normalised objectives, reference 1.1."""
    feas = ev.F[ev.feasible]
    if feas.shape[0] == 0:
        return 0.0
    span = np.where(hi > lo, hi - lo, 1.0)
    Z = (feas - lo) / span
    return float(hypervolume(Z, np.full(Z.shape[1], HV_REF)))


def summarize(result: NSGA2Result) -> Dict[str, object]:
    """JSON-ready log of a run (fig. 3.10 Pareto set, fig. 3.11 convergence)."""
    ev = result.evaluation
    return {
        "hv_history": [float(h) for h in result.hv_history],
        "pareto": ev.F[result.pareto_idx].tolist(),
        "knee": None if result.knee is None else ev.F[result.knee].tolist(),
        "note": result.note,
        "r0": result.r0,
        "n_admissible": result.n_admissible,
        "population": [F.tolist() for F in result.population_history],
        "population_feasible": [f.astype(int).tolist() for f in result.feasible_history],
        "norm_lo": None if result.norm_lo is None else result.norm_lo.tolist(),
        "norm_hi": None if result.norm_hi is None else result.norm_hi.tolist(),
        "n_evaluations": result.n_evaluations,
        "n_replayed": result.n_replayed,
        "elapsed_ms": result.elapsed_ms,
    }
