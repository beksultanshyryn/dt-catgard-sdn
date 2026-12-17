#!/usr/bin/env python3
"""Selection rules on the same NSGA-II fronts, scored with the ground truth of the recorded contexts (offline
exploration for the author's decision; the deployed rule is the knee (2.17) with the admissibility guard).

For every context (episode state delay_s after the attack start, as `dtcg response-stand`) and seed, NSGA-II is run
once; then several rules pick a policy from its final population and every pick is scored with the simulation
ground truth (residual risk %, legitimate throughput kept %, and whether the residual attack share is at or below
10 % -- the recovery criterion of the resilience index (2.22)). Greedy and the level-1 template are scored on the
same contexts for reference.

    python stand/scripts/selection_rules_offline.py runs/stand/v2 --seeds 5 --jobs 8 --out results/selection_rules_v2.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

from dt_catgard.config import load_config  # noqa: E402
from dt_catgard.experiments.response_stand import DELAY_S, contexts_of_run  # noqa: E402
from dt_catgard.response import PolicyEvaluator, evaluate_ground_truth, generate_candidates, greedy, policy_rules, run_nsga2  # noqa: E402
from dt_catgard.response.nsga2 import knee_point  # noqa: E402
from dt_catgard.response.templates import select_template  # noqa: E402

RECOVERY = 0.10          # residual attack share counted as recovered (2.22)


def pick(rule: str, res, ev, cfg) -> int | None:
    """Row of res.X selected by the rule (None: nothing)."""
    F, feas = res.evaluation.F, res.evaluation.feasible
    r0 = res.r0 if res.r0 is not None else float(ev.risk_sum)
    legit = res.evaluation.legit_bps
    cand = np.flatnonzero(feas)
    if cand.size == 0:
        return None
    if rule == "knee":
        return res.knee
    if rule == "minrisk":
        return int(cand[np.lexsort((-legit[cand], F[cand, 0]))[0]])
    if rule.startswith("eps"):              # eps10: f1 <= 10 % of R0, then the most legitimate throughput
        share = float(rule[3:]) / 100.0
        ok = cand[F[cand, 0] <= share * r0]
        if ok.size == 0:
            return int(cand[np.lexsort((-legit[cand], F[cand, 0]))[0]])
        return int(ok[np.argmax(legit[ok])])
    if rule == "knee10":                     # the knee restricted to the recovered part of the front
        adm = (F[:, 0] <= RECOVERY * r0) & feas
        if not adm.any():
            return res.knee
        return knee_point(F, feas, res.evaluation.soft_conflicts, cfg.lambda_c, ev.resolution(), admissible=adm)
    if rule == "utility":                    # predicted NRI-like utility: recovery term + legitimate share
        none = float(legit.max()) if legit.size else 1.0
        u = 0.25 * (F[cand, 0] <= RECOVERY * r0) + 0.25 * (legit[cand] / max(none, 1e-9)) - 1e-6 * F[cand, 0] / max(r0, 1e-9)
        return int(cand[np.argmax(u)])
    raise ValueError(rule)


RULES = ("knee", "knee10", "eps10", "eps5", "minrisk", "utility")


def score(rules, ctx, cfg, none_legit):
    gt = evaluate_ground_truth(rules, ctx, cfg)
    return dict(residual=gt["residual_risk_pct"], legit_pct=100.0 * 1000.0 * gt["legit_gbps"] / max(none_legit, 1e-9),
                recovered=gt["residual_risk_pct"] <= 100.0 * RECOVERY, n_rules=len(rules))


def one_run(args):
    run_dir, cfg_path, seeds = args
    cfg = load_config(cfg_path)
    rows = []
    for ctx, meta in contexts_of_run(run_dir, cfg, DELAY_S):
        cands = generate_candidates(ctx)
        none_legit = 1000.0 * evaluate_ground_truth([], ctx, cfg.response)["legit_gbps"]
        base = dict(run=meta["run"], episode=meta["episode"], cls=meta["cls"], kind=meta["kind"])
        ev0 = PolicyEvaluator(ctx, cands, cfg.response, seed=0)
        g = greedy(ev0, cfg.response)
        rows.append(dict(base, rule="greedy", seed=0, **score(policy_rules(g.bits, cands), ctx, cfg.response, none_legit)))
        tpl = select_template(ctx, cfg.response)
        rows.append(dict(base, rule="template", seed=0, **score(list(tpl.rules) if tpl.verified else [], ctx, cfg.response, none_legit)))
        for seed in seeds:
            ev = PolicyEvaluator(ctx, cands, cfg.response, seed=seed)
            res = run_nsga2(ev, cfg.response, seed=seed, record_population=False)
            for rule in RULES:
                j = pick(rule, res, ev, cfg.response)
                rules = policy_rules(ev.active_mask(res.X[j]), cands) if j is not None else []
                rows.append(dict(base, rule=rule, seed=seed, **score(rules, ctx, cfg.response, none_legit)))
    return rows


def q(v):
    v = np.asarray(v, dtype=float)
    return f"{np.median(v):.1f} [{np.percentile(v, 25):.1f}; {np.percentile(v, 75):.1f}]" if v.size else "—"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs_dir")
    ap.add_argument("--config", default="configs/stand_offline.yaml")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    runs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.runs_dir, "*", "scenario.jsonl")))
    runs = [r for r in runs if os.path.exists(os.path.join(r, "snapshots.jsonl.gz"))]
    t0 = time.time()
    rows: List[Dict] = []
    with Pool(args.jobs) as pool:
        for k, part in enumerate(pool.imap_unordered(one_run, [(r, args.config, list(range(args.seeds))) for r in runs])):
            rows += part
            print(f"  {k + 1}/{len(runs)} runs ({len(rows)} rows, {time.time() - t0:.0f} s)", flush=True)
    order = ["greedy", "template"] + list(RULES)
    L = [f"# Правила выбора на фронте NSGA-II (записи {args.runs_dir}, {len(runs)} прогонов, {args.seeds} seed; истина по разметке эпизода)", "",
         "Один и тот же фронт NSGA-II, разные правила выбора: knee — (2.17) по допустимой части (как в движке); knee10 — колено только среди "
         "политик с прогнозом остаточного риска ≤ 10 %; eps10 / eps5 — максимум легитимного трафика при прогнозе остаточного риска ≤ 10 % / ≤ 5 % "
         "(нет таких — минимум риска); minrisk — минимум прогнозного риска; utility — максимум прогноза слагаемых (2.22) (восстановление ≤ 10 % + доля "
         "легитимного). Greedy и шаблон уровня 1 — для сравнения. «Восстановлено» — истинный остаточный риск ≤ 10 %.", "",
         "| Правило | остаточный риск, % (медиана [квартили]) | восстановлено, % | сохранено легитимного, % | правил |", "|---|---|---|---|---|"]
    for rule in order:
        rs = [r for r in rows if r["rule"] == rule]
        if not rs:
            continue
        L.append(f"| {rule} | {q([r['residual'] for r in rs])} | {100.0 * np.mean([r['recovered'] for r in rs]):.1f} | "
                 f"{q([r['legit_pct'] for r in rs])} | {np.median([r['n_rules'] for r in rs]):.0f} |")
    classes = sorted({r["cls"] for r in rows})
    L += ["", "## По классам: остаточный риск, % / восстановлено, % / сохранено легитимного, %", "",
          "| Правило | " + " | ".join(classes) + " |", "|---|" + "---|" * len(classes)]
    for rule in order:
        cells = []
        for c in classes:
            rs = [r for r in rows if r["rule"] == rule and r["cls"] == c]
            cells.append(f"{np.median([r['residual'] for r in rs]):.1f} / {100.0 * np.mean([r['recovered'] for r in rs]):.0f} / "
                         f"{np.median([r['legit_pct'] for r in rs]):.1f}" if rs else "—")
        L.append(f"| {rule} | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        open(args.out, "w", encoding="utf-8").write(text)
        with open(os.path.splitext(args.out)[0] + ".jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
