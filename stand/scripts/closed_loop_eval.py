"""Closed-loop live series v2cl (experiment 7 of ЗАПУСК.md): Algorithm 1 in the loop of the stand, every seed run
twice -- with the policies installed (arm "inst") and with the same loop deciding but installing nothing (arm "dry",
the control). Episodes are compared pairwise by (seed, episode id).

For every run the raw snapshots are replayed through the stand's twin state (as response_eval.py) and the measured
quantities of every episode are sampled every 0.5 s; the episode's labels only score the measurement, they never
reached the loop:
  * primary quantity of the class (response_eval.primary / fast_primary): attack traffic delivered to the victim
    (DDoS), Packet-In of the attackers' switches (flow-table saturation, control-plane flood), traffic of
    unapproved rules (policy violation) -- mean over the whole episode and over its second half;
  * legitimate throughput during the episode against the 3 s before it (loss);
  * recovery (arm inst): the first moment after which the primary quantity stays for 1 s at most a tenth of the
    dry arm's median level of the same episode.
From the loop's own logs (closed_loop.jsonl, closed_loop_decisions.csv.gz): the first acting decision (template,
NSGA-II or alert) and the first policy sent to the controller (REST install; in the dry arm: decided, not sent)
after the episode's start, and installs on normal traffic. An action belongs to an episode from 1 s before its
logged start (attack_start is logged right after the attack processes are started) to 5 s after its end.

Hypotheses (declared in ЗАПУСК.md п. 7 before the series): H5 primary quantity inst < dry over all episodes
(paired Wilcoxon, one-sided, α = 0.05); H6 median time to the first installed policy ≤ 2 s; H7 installs on
normal traffic ≤ 1 per run on average; H8 median extra legitimate loss (inst − dry) ≤ 10 p.p.

    python stand/scripts/closed_loop_eval.py runs/stand/v2cl --out results/closed_loop_v2cl.md [--jobs 4]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import sys
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

import response_eval as RE  # noqa: E402
from dt_catgard.config import load_config  # noqa: E402
from dt_catgard.data.build import make_topology  # noqa: E402
from dt_catgard.experiments.response_stand import episodes_of, inventory_for  # noqa: E402
from dt_catgard.response.stand_context import StandTwinState  # noqa: E402

SAMPLE_S = 0.5
PRE = (3.5, 0.5)
LEAD_S = 1.0          # actions from 1 s before the logged start belong to the episode
TAIL_S = 5.0          # ... and up to 5 s after its end
ACTING = ("template", "nsga2", "alert")
CLASSES = ("DDoS", "FlowTableSaturation", "ControlPlaneFlood", "PolicyViolation")
CLASS_NAMES = {"DDoS": "DDoS", "FlowTableSaturation": "переполнение таблиц", "ControlPlaneFlood": "флуд контроллера",
               "PolicyViolation": "нарушение политики"}


def read_events(run_dir: str) -> List[Dict]:
    return [json.loads(l) for l in open(os.path.join(run_dir, "scenario.jsonl"), encoding="utf-8") if l.strip()]


def replay_measures(run_dir: str) -> Dict[int, Dict]:
    """Per episode id: samples (t, primary, legit Mbit/s) from PRE[0] s before to TAIL_S s after the episode."""
    events = read_events(run_dir)
    start = next(e for e in events if e["event"] == "run_start")
    topo_name = start.get("topology") or "fig3_1"
    state = StandTwinState(inventory_for(topo_name, int(start.get("tcam_capacity") or 20000)), make_topology(topo_name))
    eps = {e["id"]: e for e in episodes_of(events)}
    out = {i: dict(ep=e, samples=[]) for i, e in eps.items()}
    spans = [(e["t"] - 1.0, e["t_end"] + 12.0) for e in eps.values()]
    last_b = None
    with gzip.open(os.path.join(run_dir, "snapshots.jsonl.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            state.feed(d.get("snapshot", d))
            t = state.t
            if not state.ready():
                continue
            if not any(a <= t < b for a, b in spans) and (last_b is None or t - last_b >= 0.3):
                state.update_baseline()
                last_b = t
            for x in out.values():
                e = x["ep"]
                if t < e["t"] - PRE[0] or t > e["t_end"] + TAIL_S:
                    continue
                if x["samples"] and t - x["samples"][-1][0] < SAMPLE_S:
                    continue
                m = RE.measure(state, e)
                x["samples"].append((t, RE.fast_primary(state, e, e["class"], m), m["legit_mbps"]))
    return out


def loop_logs(run_dir: str) -> Dict:
    ev, rows = [], []
    p = os.path.join(run_dir, "closed_loop.jsonl")
    if os.path.exists(p):
        ev = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    p = os.path.join(run_dir, "closed_loop_decisions.csv.gz")
    if os.path.exists(p):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    t0 = next((e["t"] for e in ev if e.get("event") == "run_start"), None)
    start = next((e for e in ev if e.get("event") == "closed_loop_start"), {})
    end = next((e for e in ev if e.get("event") == "closed_loop_end"), {})
    acts = []          # wall times of acting decisions
    for r in rows:
        if r.get("action") in ACTING and t0 is not None:
            t = r.get("t_wall")
            acts.append(float(t) if t not in (None, "") else t0 + (int(r["tick"]) + 1) * 0.1 + 0.05)
    installs = [e["t_sent"] for e in ev if e.get("event") == "rest" and e.get("op") == "install" and not e.get("error")]
    when = (lambda e: None if t0 is None or e.get("now") is None else t0 + float(e["now"]) + 0.15)
    releases_t = [when(e) for e in ev if e.get("event") == "release" and when(e) is not None]
    rollbacks_t = [when(e) for e in ev if e.get("event") == "rollback" and when(e) is not None]
    verdicts_t = [when(e) for e in ev if e.get("event") == "rollback_shadow" and when(e) is not None]
    lag = [float(r["lag_ms"]) for r in rows if r.get("lag_ms") not in (None, "")]
    return dict(t0=t0, dry_run=start.get("dry_run"), acts=sorted(acts), installs=sorted(installs),
                releases_t=sorted(releases_t), rollbacks_t=sorted(rollbacks_t), verdicts_t=sorted(verdicts_t),
                rollback_mode=start.get("rollback_checks"),
                verdicts=sum(1 for e in ev if e.get("event") == "rollback_shadow"),
                verdict_reasons=_reasons(ev),
                releases=sum(1 for e in ev if e.get("event") == "release"),
                rollbacks=sum(1 for e in ev if e.get("event") == "rollback"),
                rest_errors=sum(1 for e in ev if e.get("event") == "rest" and e.get("error")),
                step_errors=sum(1 for e in ev if e.get("event") == "step_error"),
                ticks=len(rows), lag_p95_ms=float(np.percentile(lag, 95)) if lag else None,
                lag_max_ms=float(max(lag)) if lag else None, ended=bool(end))


def _reasons(ev: List[Dict]) -> Dict[str, int]:
    """Counts of the rollback triggers (acted on or, in shadow mode, only logged) by kind."""
    out: Dict[str, int] = {}
    for e in ev:
        if e.get("event") in ("rollback", "rollback_shadow"):
            for r in e.get("reasons") or []:
                k = r.split(" (")[0].split(" <")[0].split(" >")[0].split(" 0")[0][:60]
                out[k] = out.get(k, 0) + 1
    return out


def run_pair(args) -> Dict:
    """Measurements and loop logs of one seed (both arms); run in a worker process."""
    run, di, dd = args
    return dict(run=run, mi=replay_measures(di), md=replay_measures(dd), li=loop_logs(di), ld=loop_logs(dd),
                ev=read_events(di), ev_dry=read_events(dd))


def recovery(win, thr: float, t_s: float) -> Optional[float]:
    """Time from t_s to the first sample after which the primary quantity stays at most thr until a sample at
    least 1 s later (samples come every ~0.5-0.6 s: the hold is checked up to the first sample ≥ 1 s on)."""
    for j, s in enumerate(win):
        if s[1] is None or s[1] > thr:
            continue
        for w in win[j:]:
            if w[1] is None or w[1] > thr:
                break
            if w[0] - s[0] >= 1.0 - 1e-6:
                return s[0] - t_s
    return None


def mean(samples, a, b, k) -> Optional[float]:
    v = [s[k] for s in samples if a <= s[0] <= b and s[k] is not None]
    return float(np.mean(v)) if v else None


def episode_row(run: str, i: int, x_inst: Dict, x_dry: Dict, li: Dict, ld: Dict) -> Dict:
    # every arm is measured on its own recording: the episode's times of that run (the arms were recorded at
    # different times of the day; the seed gives them the same scenario)
    e = x_inst["ep"]
    t_s, t_e = e["t"], e["t_end"]
    span = {"inst": (x_inst["ep"]["t"], x_inst["ep"]["t_end"]), "dry": (x_dry["ep"]["t"], x_dry["ep"]["t_end"])}
    out = dict(run=run, id=i, cls=e["class"], kind=(e.get("params") or {}).get("kind"), victim=e.get("victim"),
               duration_s=t_e - t_s)
    for arm, x in (("inst", x_inst), ("dry", x_dry)):
        s = x["samples"]
        t_s, t_e = span[arm]
        pre = mean(s, t_s - PRE[0], t_s - PRE[1], 2)
        during = mean(s, t_s, t_e, 2)
        out[f"primary_{arm}"] = mean(s, t_s, t_e, 1)
        out[f"primary2_{arm}"] = mean(s, (t_s + t_e) / 2, t_e, 1)
        out[f"legit_pre_{arm}"] = pre
        out[f"legit_loss_{arm}"] = (1.0 - during / pre) if (pre and during is not None and pre > 0) else None
    pd_, pi_ = out["primary_dry"], out["primary_inst"]
    out["reduction"] = (1.0 - pi_ / pd_) if (pd_ and pd_ > 0 and pi_ is not None) else None
    p2d, p2i = out["primary2_dry"], out["primary2_inst"]
    out["reduction_second_half"] = (1.0 - p2i / p2d) if (p2d and p2d > 0 and p2i is not None) else None
    li_, ld_ = out["legit_loss_inst"], out["legit_loss_dry"]
    out["extra_legit_loss"] = (li_ - ld_) if (li_ is not None and ld_ is not None) else None
    out["recovery_s"] = None
    (ds, de), (t_s, t_e) = span["dry"], span["inst"]
    dry_level = [s[1] for s in x_dry["samples"] if ds <= s[0] <= de and s[1] is not None]
    if dry_level and float(np.median(dry_level)) > 0:
        thr = 0.1 * float(np.median(dry_level))
        win = [s for s in x_inst["samples"] if t_s <= s[0] <= t_e]
        out["recovery_s"] = recovery(win, thr, t_s)
    for arm, lg in (("inst", li), ("dry", ld)):
        t_s, t_e = span[arm]
        a, b = t_s - LEAD_S, t_e + TAIL_S
        acts = [t for t in lg["acts"] if a <= t <= b]
        ins = [t for t in lg["installs"] if a <= t <= b]
        out[f"first_act_{arm}"] = None if not acts else acts[0] - t_s
        out[f"first_install_{arm}"] = None if not ins else ins[0] - t_s
        out[f"installs_{arm}"] = len(ins)
    # for the figures (time from the episode's start of each arm): measured series, the loop's actions in inst
    out["series"] = {arm: [[round(s[0] - span[arm][0], 2), None if s[1] is None else round(float(s[1]), 4),
                            None if s[2] is None else round(float(s[2]), 3)] for s in x["samples"]]
                     for arm, x in (("inst", x_inst), ("dry", x_dry))}
    t_s, t_e = span["inst"]
    a, b = t_s - LEAD_S, t_e + TAIL_S
    out["marks_inst"] = {k: [round(t - t_s, 2) for t in li[src] if a <= t <= b]
                         for k, src in (("install", "installs"), ("release", "releases_t"), ("rollback", "rollbacks_t"),
                                        ("verdict", "verdicts_t"))}
    return out


def normal_installs(events: List[Dict], lg: Dict) -> Dict:
    warm = next((e["t"] for e in events if e["event"] == "warmup_end"), None)
    end = next((e["t"] for e in events if e["event"] in ("run_end", "run_discarded")), None)
    if warm is None or end is None:
        return dict(installs=None, hours=None, times=[])
    spans = [(e["t"] - LEAD_S, e["t_end"] + TAIL_S) for e in episodes_of(events)]
    bad = [t for t in lg["installs"] if warm <= t <= end and not any(a <= t <= b for a, b in spans)]
    normal_s = (end - warm) - sum(min(b, end) - max(a, warm) for a, b in spans if b > warm and a < end)
    return dict(installs=len(bad), hours=normal_s / 3600.0, times=[round(t - warm, 1) for t in bad])


def q(v, scale=100.0, fmt="%.1f") -> str:
    v = np.asarray([x for x in v if x is not None], dtype=float)
    if not len(v):
        return "—"
    return (fmt + " [" + fmt + "; " + fmt + "]") % (scale * np.median(v), scale * np.percentile(v, 25),
                                                    scale * np.percentile(v, 75))


def main(argv=None) -> int:
    from multiprocessing import Pool
    from scipy import stats
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("series", help="runs/stand/v2cl (with inst/ and dry/)")
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "stand.yaml"))
    ap.add_argument("--out", default="results/closed_loop_v2cl.md")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--from-json", default=None,
                    help="rebuild the report from a saved evaluation (.json with the series of every episode)")
    a = ap.parse_args(argv)
    load_config(a.config)
    runs = sorted(r for r in set(os.listdir(os.path.join(a.series, "inst"))) & set(os.listdir(os.path.join(a.series, "dry")))
                  if re.fullmatch(r"r\d+", r))          # not the runs moved aside (r6NN.incomplete_*)
    checks, todo = {}, []
    for run in runs:
        di, dd = os.path.join(a.series, "inst", run), os.path.join(a.series, "dry", run)
        ver = []
        for d in (di, dd):
            p = os.path.join(d, "check.json")
            ver.append(json.load(open(p)).get("verdict", "?") if os.path.exists(p) else "—")
        checks[run] = ver
        if "FAIL" in ver or "—" in ver or not all(os.path.exists(os.path.join(d, "snapshots.jsonl.gz")) for d in (di, dd)):
            continue
        todo.append((run, di, dd))
    saved = None
    if a.from_json:
        saved = json.load(open(a.from_json, encoding="utf-8"))
        pairs = []
    else:
        with Pool(max(1, min(a.jobs, len(todo) or 1))) as pool:
            pairs = pool.map(run_pair, todo)
    rows, normals, loops = [], [], []
    if saved is not None:
        # recovery from the stored series (relative times: episode start = 0 in both arms)
        for r in saved["episodes"]:
            dry = [x for x in r["series"]["dry"] if 0.0 <= x[0] <= r["duration_s"] and x[1] is not None]
            r["recovery_s"] = None
            if dry and float(np.median([x[1] for x in dry])) > 0:
                thr = 0.1 * float(np.median([x[1] for x in dry]))
                win = [x for x in r["series"]["inst"] if 0.0 <= x[0] <= r["duration_s"]]
                r["recovery_s"] = recovery(win, thr, 0.0)
            rows.append(r)
        normals, loops = saved["normal"], saved["loops"]
        pairs = [None] * len(loops)
    for p in pairs if saved is None else []:
        ids = sorted(set(p["mi"]) & set(p["md"]))
        for i in ids:
            rows.append(episode_row(p["run"], i, p["mi"][i], p["md"][i], p["li"], p["ld"]))
        normals.append(dict(run=p["run"], inst=normal_installs(p["ev"], p["li"]), dry=normal_installs(p["ev_dry"], p["ld"])))
        loops.append(dict(run=p["run"], **{f"{k}_{arm}": lg[k] for arm, lg in (("inst", p["li"]), ("dry", p["ld"]))
                                           for k in ("releases", "rollbacks", "verdicts", "verdict_reasons", "rollback_mode",
                                                     "rest_errors", "step_errors", "ticks", "lag_p95_ms", "lag_max_ms",
                                                     "ended")}))
        print(f"{p['run']}: {len(ids)} episodes", flush=True)
    ok = [r for r in rows if r["primary_dry"] is not None and r["primary_inst"] is not None]
    L = ["# Алгоритм 1 в контуре живого стенда: серия v2cl (с установкой против того же контура без установки)", "",
         "Каждый seed записан дважды: с установкой политик (inst) и без неё (dry: тот же детектор и те же правила "
         "решения, ничего не ставится). Эпизоды сравниваются попарно; разметка эпизодов используется только для "
         "измерения, в контур она не попадала.", "",
         f"Пар прогонов: {len(pairs)} из {len(runs)}; эпизодов: {len(rows)}, с измерением в обеих ветвях: {len(ok)}.", ""]
    hyp = []
    if ok:
        diff = np.array([r["primary_dry"] - r["primary_inst"] for r in ok], dtype=float)
        w = stats.wilcoxon(diff, alternative="greater") if np.any(diff != 0) else None
        red = [r["reduction"] for r in ok]
        hyp.append(("H5: основная величина класса за эпизод, inst < dry (Уилкоксон, односторонний)",
                    f"снижение {q(red)} %, n = {len(ok)}", "—" if w is None else f"{w.pvalue:.2g}",
                    "да" if (w is not None and w.pvalue < 0.05) else "нет"))
    fi = [r["first_install_inst"] for r in rows if r["first_install_inst"] is not None]
    hyp.append(("H6: медиана времени до первой установленной политики ≤ 2 с", f"{q(fi, 1.0, '%.2f')} с, "
                f"эпизодов с установкой {len(fi)} из {len(rows)}", "описательно",
                "да" if fi and float(np.median(fi)) <= 2.0 else "нет"))
    ni = [n["inst"] for n in normals if n["inst"]["installs"] is not None]
    if ni:
        per_run = sum(n["installs"] for n in ni) / len(ni)
        hyp.append(("H7: установок на нормальном трафике ≤ 1 на прогон в среднем",
                    f"{sum(n['installs'] for n in ni)} за {sum(n['hours'] for n in ni):.2f} ч, {per_run:.2f} на прогон",
                    "описательно", "да" if per_run <= 1.0 else "нет"))
    ex = [r["extra_legit_loss"] for r in ok if r["extra_legit_loss"] is not None]
    if ex:
        hyp.append(("H8: дополнительная потеря легитимного трафика (inst − dry), медиана ≤ 10 п.т.",
                    f"{q(ex)} п.т.", "описательно", "да" if float(np.median(ex)) <= 0.10 else "нет"))
    L += ["## Гипотезы", "", "| Гипотеза | Результат | p | Подтверждена |", "|---|---|---|---|"]
    L += [f"| {h} | {r} | {p} | {c} |" for h, r, p, c in hyp]
    if ok:
        L += ["", f"- Снижение за вторую половину эпизода: {q([r['reduction_second_half'] for r in ok])} %.",
              f"- Восстановление (не больше 10 % уровня без установки не меньше 1 с): "
              f"{sum(1 for r in ok if r['recovery_s'] is not None)} из {len(ok)}; время от начала эпизода "
              f"{q([r['recovery_s'] for r in ok], 1.0)} с.",
              f"- Первое действие или оповещение после начала эпизода: inst {q([r['first_act_inst'] for r in rows], 1.0, '%.2f')} с, "
              f"dry {q([r['first_act_dry'] for r in rows], 1.0, '%.2f')} с.",
              f"- Потеря легитимного трафика во время эпизода: inst {q([r['legit_loss_inst'] for r in ok])} %, "
              f"dry {q([r['legit_loss_dry'] for r in ok])} %."]
    L += ["", "## По классам", "",
          "| Класс | эпизодов | снижение за эпизод, % | вторая половина, % | первая установка, с | восстановлено | "
          "потеря легитимного inst / dry, % |", "|---|---|---|---|---|---|---|"]
    for cls in CLASSES:
        sub = [r for r in ok if r["cls"] == cls]
        if not sub:
            continue
        L.append(f"| {CLASS_NAMES[cls]} | {len(sub)} | {q([r['reduction'] for r in sub])} | "
                 f"{q([r['reduction_second_half'] for r in sub])} | {q([r['first_install_inst'] for r in sub], 1.0, '%.2f')} | "
                 f"{sum(1 for r in sub if r['recovery_s'] is not None)} | {q([r['legit_loss_inst'] for r in sub])} / "
                 f"{q([r['legit_loss_dry'] for r in sub])} |")
    L += ["", "## Работа контура", "",
          "| Прогон | тактов inst / dry | снятий | откатов | ошибок REST / шага | запаздывание решения p95 / макс, мс | "
          "установок вне эпизодов inst (мин после прогрева) |", "|---|---|---|---|---|---|---|"]
    for lp, n in zip(loops, normals):
        L.append(f"| {lp['run']} | {lp['ticks_inst']} / {lp['ticks_dry']} | {lp['releases_inst']} / {lp['releases_dry']} | "
                 f"{lp['rollbacks_inst']} / {lp['rollbacks_dry']} | {lp['rest_errors_inst']} / {lp['step_errors_inst']} | "
                 f"{'—' if lp['lag_p95_ms_inst'] is None else '%.0f / %.0f' % (lp['lag_p95_ms_inst'], lp['lag_max_ms_inst'])} | "
                 f"{n['inst']['installs']} ({', '.join('%.1f' % (t / 60) for t in n['inst']['times']) or '—'}) |")
    reasons: Dict[str, int] = {}
    for lp in loops:
        for k, v in (lp.get("verdict_reasons_inst") or {}).items():
            reasons[k] = reasons.get(k, 0) + v
    modes = sorted({str(lp.get("rollback_mode_inst")) for lp in loops})
    L += ["", f"Проверки отката разд. 2.5 в ветви inst (режим: {', '.join(modes)}): откатов "
          f"{sum(lp['rollbacks_inst'] for lp in loops)}, вердиктов в режиме записи {sum(lp['verdicts_inst'] for lp in loops)}; "
          "условия: " + (", ".join(f"{k} — {v}" for k, v in sorted(reasons.items(), key=lambda x: -x[1])) or "—") + "."]
    L += ["", "Проверки записей (inst / dry): " + "; ".join(f"{r} {v[0]} / {v[1]}" for r, v in sorted(checks.items())), ""]
    text = "\n".join(L)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write(text)
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(dict(episodes=rows, normal=normals, loops=loops, checks=checks), fh, indent=1, default=str)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
