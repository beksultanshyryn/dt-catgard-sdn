"""Response benchmark on the testbed's own twin states (table 3.5 on the stand; reviewer questions 3.4, 3.7,
3.8): greedy blocking, differential evolution, NSGA-II, NSGA-III, MOEA/D and random search on the same
contexts, at the same budget of evaluated policies, over many seeds.

Contexts: for every attack episode of the recorded runs of a series, the twin state
(response.stand_context.StandTwinState fed with the run's raw snapshots, snapshots.jsonl.gz) DELAY_S
after the start of the episode. The threat is given as the detection stage would give it (class and
victim of the episode: the benchmark compares the response methods on a known threat, not the detector);
risk 0.55 for the class (the band of level 2, as the synthetic benchmark), 0.02 for the others. The
suspicion of every aggregate is label-free (its novelty against a baseline learned on the ticks outside
the episodes, times its relevance to the class and victim). The episode's ground truth (which aggregates
are the attack, StandTwinState.label_aggregates) is used only to score the chosen policies.

For every context, method and seed: the chosen policy (greedy and DE: their result; NSGA-II, NSGA-III,
MOEA/D, random search: the knee of the final feasible front by (2.17)), its predicted objectives (twin)
and its ground-truth scores (evaluate_ground_truth), the synthesis time and, for the multi-objective
methods, the final feasible front. Afterwards, per context, the hypervolume of every front in objectives
normalised by the union of all fronts of the context (reference 1.1) and IGD+ to the non-dominated union.
Summary: medians and quartiles per method (and per class), the Friedman test over contexts (mean over
seeds per context) and Wilcoxon signed-rank tests of NSGA-II against each other method with Holm's
correction.

    dtcg response-stand --config configs/stand_offline.yaml --runs-dir runs/stand/v2 [--seeds 30] [--out ...]
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from ..config import Config, ResponseCfg
from ..response import PolicyEvaluator, differential_evolution, evaluate_ground_truth, generate_candidates, greedy
from ..response import policy_rules, run_nsga2
from ..response.hypervolume import hypervolume, nondominated_mask
from ..response.engine import level2_selection
from ..response.moea import run_moead, run_nsga3, run_random
from ..response.stand_context import StandTwinState
from ..schema import CLASSES
from ..utils.repro import environment, git_revision, write_json

DELAY_S = 5.0            # context time after the start of an episode (the detector has fired by then)
RISK_CLASS, RISK_OTHER = 0.55, 0.02
BASELINE_EVERY_S = 0.3   # baseline update period on ticks outside episodes
QUIET_AFTER_S = 12.0     # ... and not within this time after an episode (rules of the attack still expire)
METHODS = ("greedy", "de", "nsga2", "nsga3", "moead", "random")
# another point of the same NSGA-II front (not a run of its own): the feasible Pareto policy of least predicted
# residual risk (ties: most legitimate traffic) -- what the front offers besides the knee of (2.17)
SELECTIONS = ("nsga2_minrisk",)
ORDER = ("greedy", "greedy_c", "de", "nsga2", "nsga2_minrisk", "nsga3", "moead", "random")
MOEAS = ("nsga2", "nsga3", "moead", "random")
RUNNERS = {"nsga2": run_nsga2, "nsga3": run_nsga3, "moead": run_moead, "random": run_random}


def _open(path: str):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, "r", encoding="utf-8")


def _loads():
    try:
        import orjson
        return orjson.loads
    except ImportError:          # pragma: no cover
        return json.loads


def episodes_of(events: List[Dict]) -> List[Dict]:
    begin, out = {}, []
    for e in sorted(events, key=lambda x: x["t"]):
        if e["event"] == "attack_start":
            begin[e.get("id")] = e
        elif e["event"] == "attack_end" and e.get("id") in begin:
            st = dict(begin.pop(e.get("id")))
            st["t_end"] = e["t"]
            out.append(st)
    return out


def inventory_for(topology: str, tcam_capacity: int) -> Dict:
    from ..collector.inventory import build_inventory, topology_from_args
    return json.loads(json.dumps(build_inventory(topology_from_args(topology), tcam_capacity=tcam_capacity)))


def with_tcam_capacity(ctx, capacity: int):
    """The same context with the table capacity C_s of every switch set to `capacity` (offline sweep of the
    capacity axis, series v2x); the recorded occupancy O_s stays, so a context whose tables already hold more than
    rho * capacity is infeasible for every method and is reported as such."""
    for s in ctx.switches.values():
        s.tcam_capacity = int(capacity)
    return ctx


def contexts_of_run(run_dir: str, cfg: Config, delay_s: float = DELAY_S, suspicion_model: str = "class",
                    tcam_capacity: Optional[int] = None):
    """(context, meta) for every episode of one recorded run that lasts longer than delay_s (tcam_capacity: the
    table capacity of every switch instead of the recorded one)."""
    from ..data.build import make_topology
    events = [json.loads(l) for l in open(os.path.join(run_dir, "scenario.jsonl"), encoding="utf-8") if l.strip()]
    start = next((e for e in events if e["event"] == "run_start"), None)
    if start is None:
        return []
    topo_name = start.get("topology") or "fig3_1"
    topo = make_topology(topo_name)
    inv = inventory_for(topo_name, cfg.data.generator.tcam_capacity)
    eps = [e for e in episodes_of(events) if e["t_end"] - e["t"] > delay_s + 1.0]
    raw = os.path.join(run_dir, "snapshots.jsonl.gz")
    if not os.path.exists(raw) or not eps:
        return []
    state = StandTwinState(inv, topo)
    targets = sorted(((e["t"] + delay_s, e) for e in eps), key=lambda x: x[0])
    spans = [(e["t"] - 1.0, e["t_end"] + QUIET_AFTER_S) for e in episodes_of(events)]
    loads = _loads()
    out, i, last_b = [], 0, None
    with _open(raw) as fh:
        for line in fh:
            if not line.strip():
                continue
            d = loads(line)
            state.feed(d.get("snapshot", d))
            t = state.t
            if not state.ready():
                continue
            if not any(a <= t < b for a, b in spans) and (last_b is None or t - last_b >= BASELINE_EVERY_S):
                state.update_baseline()
                last_b = t
            while i < len(targets) and t >= targets[i][0]:
                ep = targets[i][1]
                i += 1
                cls = ep["class"]
                p = ep.get("params") or {}
                victim = ep.get("victim") or p.get("server")
                risks = {c: (RISK_CLASS if c == cls else RISK_OTHER) for c in CLASSES[1:]}
                ctx, aggs = state.context(risks, cls, victim, tick=int(round(t * 10)), episode=ep,
                                          suspicion_model=suspicion_model)
                if tcam_capacity:
                    with_tcam_capacity(ctx, tcam_capacity)
                meta = dict(run=os.path.basename(run_dir.rstrip("/")), episode=ep.get("id"), cls=cls,
                            kind=p.get("kind") or p.get("subtype"), t=t, t_start=ep["t"], victim=victim,
                            attackers=ep.get("attacker"), n_aggregates=len(aggs),
                            n_attack=int(sum(1 for a in aggs if a["is_attack"])),
                            attack_pps=float(sum(a["pkt_rate"] for a in aggs if a["is_attack"])),
                            total_pps=float(sum(a["pkt_rate"] for a in aggs)),
                            unauthorised=int(sum(1 for r in ctx.installed_rules if not r.authorised)),
                            variant=p.get("variant"), tcam_capacity=int(tcam_capacity) if tcam_capacity else None)
                out.append((ctx, meta))
            if i >= len(targets):
                break
    return out


def _front(res) -> List[List[float]]:
    return res.evaluation.F[res.pareto_idx].tolist() if len(res.pareto_idx) else []


def run_methods(ctx, meta: Dict, cfg: ResponseCfg, seeds: Sequence[int], methods: Sequence[str] = METHODS) -> List[Dict]:
    rows = []
    cands = generate_candidates(ctx, max_candidates=getattr(cfg, "max_candidates", 40))
    # legitimate traffic without any response (ground truth): the reference of the share kept
    none_legit = 1000.0 * evaluate_ground_truth([], ctx, cfg)["legit_gbps"]
    for method in methods:
        for seed in (seeds if method not in ("greedy", "greedy_c") else [0]):
            t0 = time.perf_counter()
            ev = PolicyEvaluator(ctx, cands, cfg, seed=seed)
            front: List[List[float]] = []
            n_eval = 0
            extra: Dict[str, Any] = {}
            if method in ("greedy", "greedy_c"):   # greedy_c: the constraints of NSGA-II (article, R2)
                r = greedy(ev, cfg, physical_only=(method == "greedy"))
                bits, feasible, n_eval = r.bits, r.feasible, r.n_evaluations
            elif method == "de":
                r = differential_evolution(ev, cfg, seed=seed)
                bits, feasible, n_eval = r.bits, r.feasible, r.n_evaluations
            else:
                r = RUNNERS[method](ev, cfg, seed=seed)
                # the selection of level 2 as the engine applies it: the knee of the admissible front, else the
                # verified level-1 template, else nothing (an alert); `feasible` = a policy is applied
                sel_rules, note, _, _, feasible = level2_selection(ctx, cfg, ev, r, cands, seed=seed, reverify=False)
                bits = None
                front, n_eval = _front(r), r.n_evaluations
                # for the figures: hypervolume by generation and the objectives of the knee (in front units)
                extra = dict(hv_history=[float(h) for h in r.hv_history],
                             knee_f=r.evaluation.F[r.knee].tolist() if r.knee is not None else None, note=note)
            ms = 1000.0 * (time.perf_counter() - t0)
            picks = [(method, policy_rules(bits, cands) if bits is not None else sel_rules, feasible, front)]
            if method == "nsga2" and len(r.pareto_idx):
                Fp = r.evaluation.F[r.pareto_idx]
                j = int(r.pareto_idx[np.lexsort((Fp[:, 3], Fp[:, 0]))[0]])
                picks.append(("nsga2_minrisk", policy_rules(ev.active_mask(r.X[j]), cands), True, []))
            for name, rules_, fz, fr in picks:
                row = _row(ctx, meta, cfg, name, seed, fz, cands, rules_, n_eval, ms, fr, none_legit)
                if name == method:
                    row.update(extra)
                rows.append(row)
    return rows


def _row(ctx, meta: Dict, cfg: ResponseCfg, method: str, seed: int, feasible: bool, cands, rules, n_eval: int,
         ms: float, front, none_legit: float) -> Dict:
    pred = PolicyEvaluator(ctx, rules, cfg, seed=seed).evaluate(np.ones((1, len(rules)), dtype=bool), replay=False)
    gt = evaluate_ground_truth(rules, ctx, cfg, synthesis_ms=ms)
    risk_sum = max(sum(ctx.risks.values()), 1e-12)
    return dict(meta, method=method, seed=int(seed), feasible=bool(feasible), n_candidates=len(cands),
                n_rules=len(rules), n_evaluations=int(n_eval), synthesis_ms=ms,
                pred_residual_risk_pct=float(100.0 * pred.F[0, 0] / risk_sum),
                pred_added_latency_ms=float(pred.F[0, 1] - ctx.base_latency_ms),
                pred_tcam_pct=float(100.0 * pred.F[0, 2]), pred_legit_mbps=float(pred.legit_bps[0] / 1e6),
                true_residual_risk_pct=gt["residual_risk_pct"], true_added_latency_ms=gt["added_latency_ms"],
                true_tcam_pct=gt["tcam_pct"], true_legit_mbps=1000.0 * gt["legit_gbps"],
                legit_demand_mbps=float(ctx.legit_demand_bps / 1e6), true_legit_none_mbps=none_legit,
                rules=[{"switch": x.switch, "match": x.match, "action": x.action, "priority": x.priority,
                        "rate": x.rate_limit_pps} for x in rules],
                front=front)


def _run_one(args) -> List[Dict]:
    run_dir, cfg, seeds, methods, suspicion_model, tcam_capacity = args
    rows = []
    for ctx, meta in contexts_of_run(run_dir, cfg, suspicion_model=suspicion_model, tcam_capacity=tcam_capacity):
        rows += run_methods(ctx, meta, cfg.response, seeds, methods)
    return rows


# ------------------------------------------------------------------ quality indicators
def igd_plus(A: np.ndarray, R: np.ndarray) -> float:
    """IGD+ (Ishibuchi et al. 2015) of set A to reference set R (minimisation, same normalisation)."""
    if len(A) == 0 or len(R) == 0:
        return float("nan")
    d = np.sqrt((np.maximum(A[None, :, :] - R[:, None, :], 0.0) ** 2).sum(axis=2))   # (|R|, |A|)
    return float(d.min(axis=1).mean())


def add_indicators(rows: List[Dict]) -> None:
    """hv and igd_plus of every multi-objective row, normalised per context by the union of its fronts."""
    by_ctx: Dict[tuple, List[Dict]] = {}
    for r in rows:
        by_ctx.setdefault((r["run"], r["episode"]), []).append(r)
    for _, rs in by_ctx.items():
        fronts = [np.asarray(r["front"], dtype=float).reshape(-1, 4) for r in rs if r["method"] in MOEAS and r["front"]]
        if not fronts:
            for r in rs:
                r["hv"], r["igd_plus"] = (0.0 if r["method"] in MOEAS else None), None
            continue
        U = np.vstack(fronts)
        lo, hi = U.min(axis=0), U.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        Un = (U - lo) / span
        ref_front = Un[nondominated_mask(Un)]
        for r in rs:
            if r["method"] not in MOEAS:
                r["hv"], r["igd_plus"] = None, None
                continue
            F = np.asarray(r["front"], dtype=float).reshape(-1, 4)
            if not len(F):
                r["hv"], r["igd_plus"] = 0.0, None
                continue
            Fn = (F - lo) / span
            r["hv"] = float(hypervolume(Fn, np.full(4, 1.1)))
            r["igd_plus"] = igd_plus(Fn, ref_front)


def _holm(p: Sequence[float]) -> List[float]:
    from .significance import holm
    return holm(p)


def summarize(rows: List[Dict]) -> Dict:
    from scipy.stats import friedmanchisquare, wilcoxon
    methods = [m for m in ORDER if any(r["method"] == m for r in rows)]
    keys = ["true_residual_risk_pct", "true_legit_mbps", "pred_tcam_pct", "pred_added_latency_ms", "n_rules",
            "synthesis_ms"]
    out: Dict[str, Any] = dict(methods={}, by_class={}, tests={})

    def q(v):
        v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
        if not len(v):
            return None
        return dict(median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                    mean=float(v.mean()), n=int(len(v)))

    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        out["methods"][m] = {k: q([r[k] for r in rs]) for k in keys + ["hv", "igd_plus"]}
        out["methods"][m]["feasible_pct"] = float(100.0 * np.mean([r["feasible"] for r in rs]))
        notes = [r.get("note") for r in rs if r.get("note")]
        if notes:
            out["methods"][m]["notes"] = {k: int(notes.count(k)) for k in sorted(set(notes))}
        # legitimate traffic kept, as a share of the legitimate traffic without any response (ground truth)
        out["methods"][m]["legit_share_pct"] = q([100.0 * r["true_legit_mbps"] / r["true_legit_none_mbps"]
                                                  for r in rs if r["true_legit_none_mbps"] > 0])
        for c in CLASSES[1:]:
            rc = [r for r in rs if r["cls"] == c]
            if rc:
                out["by_class"].setdefault(c, {})[m] = {k: q([r[k] for r in rc]) for k in
                                                        ("true_residual_risk_pct", "true_legit_mbps", "hv")}
    # per-context means over seeds -> paired tests over contexts
    ctx_ids = sorted({(r["run"], r["episode"]) for r in rows})

    def per_ctx(metric, m):
        vals = []
        for cid in ctx_ids:
            v = [r[metric] for r in rows if (r["run"], r["episode"]) == cid and r["method"] == m
                 and r.get(metric) is not None]
            vals.append(float(np.mean(v)) if v else np.nan)
        return np.asarray(vals)

    for metric in ("hv", "igd_plus", "true_residual_risk_pct", "true_legit_mbps"):
        ms = [m for m in methods if (metric not in ("hv", "igd_plus") or m in MOEAS)]
        if not ms:   # e.g. only greedy and greedy_c (article, R2): no front, no HV or IGD+
            continue
        mat = np.stack([per_ctx(metric, m) for m in ms])
        ok = np.isfinite(mat).all(axis=0)
        mat = mat[:, ok]
        res: Dict[str, Any] = dict(contexts=int(ok.sum()), methods=ms)
        if mat.shape[1] >= 3 and len(ms) >= 3:
            try:
                res["friedman_p"] = float(friedmanchisquare(*mat).pvalue)
            except ValueError:
                res["friedman_p"] = None
        if "nsga2" in ms:
            base = mat[ms.index("nsga2")]
            pairs, ps = [], []
            for m in ms:
                if m == "nsga2":
                    continue
                d = base - mat[ms.index(m)]
                try:
                    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                except ValueError:
                    p = 1.0
                pairs.append(dict(other=m, median_diff=float(np.median(d)), nsga2_better_share=None, p=p))
                ps.append(p)
            for pr, ph in zip(pairs, _holm(ps)):
                pr["p_holm"] = ph
            res["nsga2_vs"] = pairs
        out["tests"][metric] = res
    return out


def write_tables(summary: Dict, rows: List[Dict], path: Path, title: str) -> str:
    names = {"greedy": "жадная блокировка", "de": "дифференциальная эволюция", "nsga2": "NSGA-II (колено)",
             "nsga2_minrisk": "NSGA-II (мин. риск на фронте)", "nsga3": "NSGA-III (колено)", "moead": "MOEA/D (колено)",
             "random": "случайный поиск (колено)"}

    def cell(d, digits=1):
        if not d:
            return "—"
        return f"{d['median']:.{digits}f} [{d['q1']:.{digits}f}; {d['q3']:.{digits}f}]"

    n_ctx = len({(r["run"], r["episode"]) for r in rows})
    seeds = sorted({r["seed"] for r in rows if r["method"] == "nsga2"})
    L = [f"# Реагирование на стенде: {title}", "",
         f"Контекстов: {n_ctx} (эпизоды атак, состояние двойника через {DELAY_S:g} с после начала); seed: {len(seeds)}; "
         "бюджет каждого метода — число оценок NSGA-II (популяция × (поколений + 1)). Медиана [квартили] по "
         "контекстам и seed. Остаточный риск и легитимный трафик — по разметке эпизода (какие агрегаты — атака); "
         "TCAM и добавленная задержка — оценка двойника для выбранной политики.", "",
         "| Метод | остаточный риск, % | легитимный трафик, Мбит/с | сохранено легитимного, % | TCAM, % | доп. задержка, мс | "
         "правил | синтез, мс | допустимых, % | HV | IGD+ |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, d in summary["methods"].items():
        L.append(f"| {names.get(m, m)} | {cell(d['true_residual_risk_pct'])} | {cell(d['true_legit_mbps'])} | "
                 f"{cell(d.get('legit_share_pct'))} | {cell(d['pred_tcam_pct'], 2)} | {cell(d['pred_added_latency_ms'], 2)} | "
                 f"{cell(d['n_rules'], 0)} | {cell(d['synthesis_ms'], 0)} | {d['feasible_pct']:.1f} | "
                 f"{cell(d['hv'], 3)} | {cell(d['igd_plus'], 3)} |")
    for m, d in summary["methods"].items():
        if d.get("notes"):
            n = d["notes"]
            L.append(f"Выбор уровня 2 — {names.get(m, m)}: колено {n.get('knee', 0)}, шаблон уровня 1 "
                     f"{n.get('template fallback', 0)}, оповещение {n.get('no admissible policy', 0) + n.get('no feasible policy', 0)} "
                     f"(контекст × seed).")
    L += ["", "## По классам: остаточный риск, %", "", "| Класс | " + " | ".join(names.get(m, m) for m in summary["methods"]) + " |",
          "|---|" + "---|" * len(summary["methods"])]
    for c, d in summary["by_class"].items():
        L.append(f"| {c} | " + " | ".join(cell((d.get(m) or {}).get("true_residual_risk_pct")) for m in summary["methods"]) + " |")
    L += ["", "## Сравнение с NSGA-II по контекстам (среднее по seed в контексте)", "",
          "| Показатель | контекстов | Фридман p | метод | медиана (NSGA-II − метод) | p (Уилкоксон) | p_Holm |",
          "|---|---|---|---|---|---|---|"]
    for metric, t in summary["tests"].items():
        for pr in t.get("nsga2_vs", []):
            fp = t.get("friedman_p")
            L.append(f"| {metric} | {t['contexts']} | {'—' if fp is None else f'{fp:.2g}'} | {names.get(pr['other'], pr['other'])} | "
                     f"{pr['median_diff']:+.4g} | {pr['p']:.2g} | {pr['p_holm']:.2g} |")
    L += ["", "HV — гиперобъём фронта в целях, нормированных по объединению фронтов всех методов в контексте (точка "
          "отсчёта 1,1; больше — лучше); IGD+ — расстояние до недоминируемого объединения (меньше — лучше). "
          "«NSGA-II (мин. риск на фронте)» — не отдельный запуск, а другая точка того же фронта NSGA-II: допустимая "
          "политика с наименьшим прогнозным остаточным риском (при равенстве — с наибольшим легитимным трафиком); "
          "показывает, что фронт предлагает оператору помимо колена (2.17).", ""]
    text = "\n".join(L)
    path.write_text(text, encoding="utf-8")
    return text


def run_response_stand(cfg: Config, runs_dir: str, seeds: Sequence[int], log: Callable[[str], None] = print,
                       out: Optional[str] = None, jobs: Optional[int] = None, methods: Sequence[str] = METHODS,
                       suspicion_model: str = "class", tcam_capacity: Optional[int] = None) -> Dict:
    runs = sorted((os.path.dirname(p) for p in glob.glob(os.path.join(runs_dir, "*", "scenario.jsonl"))),
                  key=lambda d: (len(os.path.basename(d)), os.path.basename(d)))
    runs = [r for r in runs if os.path.exists(os.path.join(r, "snapshots.jsonl.gz"))]
    if not runs:
        raise SystemExit(f"no recorded runs with snapshots.jsonl.gz under {runs_dir}")
    series = os.path.basename(runs_dir.rstrip("/"))
    out_dir = Path(out or os.path.join(cfg.paths.results_dir, f"response_stand_{series}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = jobs or max(1, min(len(runs), (os.cpu_count() or 2) - 1))
    log(f"response on the stand: {len(runs)} runs of {runs_dir}, seeds {len(seeds)}, methods {', '.join(methods)}, "
        f"{jobs} processes")
    args = [(r, cfg, list(seeds), list(methods), suspicion_model, tcam_capacity) for r in runs]
    rows: List[Dict] = []
    t0 = time.time()
    with Pool(jobs) as pool:
        for k, part in enumerate(pool.imap_unordered(_run_one, args)):
            rows += part
            log(f"  {k + 1}/{len(runs)} runs done ({len(rows)} rows, {time.time() - t0:.0f} s)")
    add_indicators(rows)
    with gzip.open(out_dir / "rows.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    # the same rows without fronts and rules (small enough to send on with the results); the NSGA-II rows of
    # the first seed keep their front (figure of a front with its knee)
    first = min(seeds) if len(seeds) else 0
    with gzip.open(out_dir / "rows_compact.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in rows:
            keep = r["method"] == "nsga2" and r["seed"] == first
            fh.write(json.dumps({k: v for k, v in r.items() if k != "rules" and (k != "front" or keep)}) + "\n")
    summary = summarize(rows)   # after the rows are on disk: a failure here does not lose the computation
    write_json(str(out_dir / "summary.json"), dict(summary=summary, runs=[os.path.basename(r) for r in runs],
                                                   seeds=list(seeds), delay_s=DELAY_S, suspicion_model=suspicion_model,
                                                   tcam_capacity=tcam_capacity,
                                                   config=cfg.to_dict()["response"], environment=environment(),
                                                   code=git_revision()))
    text = write_tables(summary, rows, out_dir / "summary.md", series)
    log(f"saved {out_dir / 'summary.md'}")
    print(text)
    return summary
