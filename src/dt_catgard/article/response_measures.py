"""Response section of the article, from the recorded response rows (no new runs, no new twin computation):
R3 (twin bias correction, docs/article_log.md 31.10 16:42), RAT and the TTM clock chain on v2p (19:00), and the
descriptive measures declared before their computation (31.10 evening): T1 bias in % of the level, T2 calibration line
and R2 of the prediction, T3 split-conformal coverage, T4 decision-level accuracy, CD-2 (legitimate loss beyond the
no-response arm) and the paired win shares.

Until 31.10 R3 and RAT/TTM were computed by code typed in the session; this module is that code and must reproduce
results/article/r3_twin_bias.json and r_rat_ttm_v2p.json number for number.

    python -m dt_catgard.article.response_measures [--out results/article]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

DEV = ("results/response_eval_v2r2.json",)
HELD = ("results/response_eval_v2p_greedy.json", "results/response_eval_v2p_nsga2.json")
LEGIT_BOUND = 0.8        # (2.16)


def q(x) -> str:
    return f"{np.median(x):.2f} [{np.percentile(x, 25):.2f}; {np.percentile(x, 75):.2f}]"


def responses(files):
    return [r for f in files for r in json.load(open(f)) if r["method"] != "none"]


def _ok(r, *keys):
    return all(r.get(k) is not None for k in keys)


def r3(r1_json: str):
    dev, held = responses(DEV), responses(HELD)

    def err(rs):
        return np.array([r["predicted_legit"] - r["legit_after"] for r in rs if _ok(r, "predicted_legit", "legit_after")])
    ed, eh = err(dev), err(held)
    b = float(np.median(ed))
    p = float(wilcoxon(np.abs(eh - b), np.abs(eh), alternative="less").pvalue)
    out = dict(dev_n=len(ed), held_n=len(eh), bias_b_mbps=b, dev_e=q(ed), held_e=q(eh), held_abs_e=q(np.abs(eh)),
               held_abs_e_corr=q(np.abs(eh - b)), p_one_sided=p, held_better=int((np.abs(eh - b) < np.abs(eh)).sum()),
               held_worse=int((np.abs(eh - b) > np.abs(eh)).sum()))

    def mit(rs):
        return np.array([100 * (r["predicted_mitigation"] - r["measured_mitigation"]) for r in rs
                         if _ok(r, "predicted_mitigation", "measured_mitigation")])
    out["mitigation_err_pp_dev"] = q(mit(dev))
    out["mitigation_abs_err_pp_dev"] = q(np.abs(mit(dev)))
    out["mitigation_err_pp_held"] = q(mit(held))
    out["mitigation_abs_err_pp_held"] = q(np.abs(mit(held)))
    r1 = json.load(open(r1_json))["cd_drop"]["wilcoxon_p_one_sided"]     # Holm over R1 and R3
    ps = sorted([("R1", r1), ("R3", p)], key=lambda x: x[1])
    adj, run = {}, 0
    for k, (n, pv) in enumerate(ps):
        run = max(run, min(1, (len(ps) - k) * pv))
        adj[n] = run
    out["holm"] = adj
    return out


def r3_md(d) -> str:
    L = ["# R3: поправка смещения двойника (протокол статьи)", "",
         "Определение — `docs/article_log.md`, запись до счёта (31.10.2026).", "",
         f"- Разработка: v2r2, {d['dev_n']} ответов с политикой. Ошибка легитимного трафика e = прогноз − измерение: медиана [квартили] {d['dev_e']} Мбит/с.",
         f"- Поправка b = медиана e на v2r2 = {d['bias_b_mbps']:.2f} Мбит/с.",
         f"- Отложенная проверка: v2p, {d['held_n']} ответов с политикой (Greedy и «колено»). e: {d['held_e']}.",
         f"  - |e| без поправки: {d['held_abs_e']} Мбит/с;",
         f"  - |e − b| с поправкой: {d['held_abs_e_corr']} Мбит/с;",
         f"  - лучше в {d['held_better']} ответах, хуже в {d['held_worse']}.",
         f"- R3 (Уилкоксон, одностороннее): p = {d['p_one_sided']:.1e}.",
         f"- Поправка Холма по семейству R: R1 p = {d['holm']['R1']:.1e}, R3 p = {d['holm']['R3']:.1e}. Подтверждены обе.",
         "",
         "Описательно — ошибка прогноза снижения трафика атаки (прогноз − измерение, п. п.):",
         f"- v2r2: {d['mitigation_err_pp_dev']}, по модулю {d['mitigation_abs_err_pp_dev']};",
         f"- v2p: {d['mitigation_err_pp_held']}, по модулю {d['mitigation_abs_err_pp_held']}."]
    return "\n".join(L) + "\n"


F = ("synthesis_ms", "install_ms", "visible_ms", "effect_ms", "recovery_ms")


def _stats(x):
    x = np.array([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return None
    return dict(n=int(len(x)), median=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)),
                p95=float(np.percentile(x, 95)), max=float(x.max()))


def rat_ttm():
    arms = {a: {(r["run"], r["id"]): r for r in json.load(open(f"results/response_eval_v2p_{a}.json"))}
            for a in ("greedy", "nsga2")}
    out = {"source": "results/response_eval_v2p_{greedy,nsga2}.json", "arms": {}}
    for a, rows in arms.items():
        rr = list(rows.values())
        by = collections.defaultdict(list)
        for r in rr:
            by[r["cls"]].append(r)

        def block(rs):
            d = {"RAT": _stats([1 - r["measured_effect"] if r["measured_effect"] is not None else None for r in rs])}
            for f in F:
                d[f] = _stats([r.get(f) for r in rs])
            d["no_effect_time"] = int(sum(r.get("effect_ms") is None for r in rs))
            d["no_recovery_time"] = int(sum(r.get("recovery_ms") is None for r in rs))
            return d
        out["arms"][a] = {"all": block(rr), **{c: block(v) for c, v in sorted(by.items())}}
    keys = sorted(set(arms["greedy"]) & set(arms["nsga2"]))
    g = np.array([1 - arms["greedy"][k]["measured_effect"] for k in keys])
    n = np.array([1 - arms["nsga2"][k]["measured_effect"] for k in keys])
    d = n - g
    out["rat_knee_minus_greedy"] = dict(pairs=len(keys), median_diff=float(np.median(d)), knee_lower=int((d < 0).sum()),
                                        equal=int((d == 0).sum()), knee_higher=int((d > 0).sum()),
                                        wilcoxon_p_two_sided=float(wilcoxon(n, g).pvalue))
    return out


def rat_ttm_md(out) -> str:
    L = ["# RAT и цепочка часов TTM, v2p (статья, описательно)", "",
         "Определения — `docs/article_log.md`, запись 19:00, сделана до счёта. Источник — `results/response_eval_v2p_{greedy,nsga2}.json` (64 ответа на метод).", "",
         "| Метод | Класс | RAT, медиана [квартили] | RAT p95 | синтез, мс | REST, мс | TTM, мс: медиана / p95 / max | до половины, мс: медиана / p95 | до десятой, мс: медиана / p95 | без времени эффекта / восстановления |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for a, name in (("greedy", "Greedy"), ("nsga2", "NSGA-II, колено")):
        for c, d0 in out["arms"][a].items():
            def f(s, k):
                return "—" if s is None else f"{s[k]:.0f}"
            R = d0["RAT"]
            L.append(f"| {name} | {c} | {100*R['median']:.1f} % [{100*R['q1']:.1f}; {100*R['q3']:.1f}] | {100*R['p95']:.1f} % | "
                     f"{f(d0['synthesis_ms'],'median')} | {f(d0['install_ms'],'median')} | {f(d0['visible_ms'],'median')} / {f(d0['visible_ms'],'p95')} / {f(d0['visible_ms'],'max')} | "
                     f"{f(d0['effect_ms'],'median')} / {f(d0['effect_ms'],'p95')} | {f(d0['recovery_ms'],'median')} / {f(d0['recovery_ms'],'p95')} | {d0['no_effect_time']} / {d0['no_recovery_time']} |")
    r = out["rat_knee_minus_greedy"]
    L += ["", f"RAT «колено» − Greedy, парно по {r['pairs']} эпизодам: медиана разности {100*r['median_diff']:+.2f} п. п.; у «колена» меньше в {r['knee_lower']}, равно в {r['equal']}, больше в {r['knee_higher']}; двусторонний Уилкоксон p = {r['wilcoxon_p_two_sided']:.3g} (описательно, вне семейства R)."]
    return "\n".join(L) + "\n"


# ---- descriptive measures declared 31.10 evening ----

def _qd(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), median=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)))


def _line(pred, meas):
    pred, meas = np.asarray(pred, float), np.asarray(meas, float)
    slope, icpt = np.polyfit(pred, meas, 1)
    r2 = 1 - np.sum((meas - pred) ** 2) / np.sum((meas - meas.mean()) ** 2)
    return dict(n=int(len(pred)), slope=float(slope), intercept=float(icpt), r2_prediction=float(r2))


def _conformal(dev_abs, held_abs, alpha):
    s = np.sort(np.asarray(dev_abs, float))
    k = math.ceil((len(s) + 1) * (1 - alpha))
    half = float(s[min(k, len(s)) - 1]) if k <= len(s) else float("inf")
    return dict(alpha=alpha, nominal=1 - alpha, half_width=half, coverage=float(np.mean(np.asarray(held_abs) <= half)),
                n_dev=int(len(s)), n_held=int(len(held_abs)))


def _wins(lower_better_a, b):
    a, b = np.asarray(lower_better_a, float), np.asarray(b, float)
    better, tie = float(np.mean(a < b)), float(np.mean(a == b))
    return dict(pairs=int(len(a)), knee_better=better, ties=tie, knee_worse=float(np.mean(a > b)),
                p_better_ties_half=better + tie / 2)


def descriptive(r3d):
    dev, held = responses(DEV), responses(HELD)
    b = r3d["bias_b_mbps"]
    out = {}
    # T1: bias in % of the measured level
    t1 = {}
    for name, rs in (("v2r2", dev), ("v2p", held)):
        rs = [r for r in rs if _ok(r, "predicted_legit", "legit_after") and r["legit_after"] > 0]
        e = np.array([r["predicted_legit"] - r["legit_after"] for r in rs])
        lv = np.array([r["legit_after"] for r in rs])
        t1[name] = dict(bias_pct=_qd(100 * e / lv), bias_pct_corrected=_qd(100 * (e - b) / lv))
    out["T1_bias_pct_of_level"] = t1
    # T2: calibration line and R2 of the prediction on v2p (legit traffic; reduction of the primary quantity)
    hl = [r for r in held if _ok(r, "predicted_legit", "legit_after")]
    pred = np.array([r["predicted_legit"] for r in hl])
    meas = np.array([r["legit_after"] for r in hl])
    de = [r for r in dev if _ok(r, "predicted_effect", "measured_effect")]
    he = [r for r in held if _ok(r, "predicted_effect", "measured_effect")]
    b_eff = float(np.median([r["predicted_effect"] - r["measured_effect"] for r in de]))
    pe = np.array([r["predicted_effect"] for r in he])
    me = np.array([r["measured_effect"] for r in he])
    out["T2_calibration_v2p"] = dict(legit=_line(pred, meas), legit_corrected=_line(pred - b, meas),
                                     effect=_line(pe, me), effect_corrected=_line(pe - b_eff, me), b_eff=b_eff)
    # T3: split-conformal coverage, fitted on v2r2, checked on v2p
    dl = [r for r in dev if _ok(r, "predicted_legit", "legit_after")]
    dev_abs = np.abs(np.array([r["predicted_legit"] - r["legit_after"] for r in dl]) - b)
    held_abs = np.abs((pred - meas) - b)
    dev_eabs = np.abs(np.array([r["predicted_effect"] - r["measured_effect"] for r in de]) - b_eff)
    held_eabs = np.abs((pe - me) - b_eff)
    out["T3_conformal"] = dict(legit_mbps=[_conformal(dev_abs, held_abs, a) for a in (0.1, 0.2)],
                               effect_share=[_conformal(dev_eabs, held_eabs, a) for a in (0.1, 0.2)])
    # T4: decision-level accuracy
    t4 = {}
    for name, rs in (("v2r2", dev), ("v2p", held)):
        for meth in sorted({r["method"] for r in rs}) + ["all"]:
            sel = [r for r in rs if meth == "all" or r["method"] == meth]
            lg = [r for r in sel if _ok(r, "predicted_legit", "legit_after", "legit_before") and r["legit_before"] > 0]
            appr = np.array([r["predicted_legit"] >= LEGIT_BOUND * r["legit_before"] for r in lg])
            adm = np.array([r["legit_after"] >= LEGIT_BOUND * r["legit_before"] for r in lg])
            ef = [r for r in sel if _ok(r, "predicted_effect", "measured_effect")]
            prom = np.array([r["predicted_effect"] >= 0.5 for r in ef])
            got = np.array([r["measured_effect"] >= 0.5 for r in ef])
            t4[f"{name}/{meth}"] = dict(n_legit=len(lg), approved=int(appr.sum()), admissible=int(adm.sum()),
                                        false_approval=int((appr & ~adm).sum()), false_rejection=int((~appr & adm).sum()),
                                        n_effect=len(ef), promised=int(prom.sum()), achieved=int(got.sum()),
                                        false_success=int((prom & ~got).sum()))
    out["T4_decisions"] = t4
    # CD-2: legitimate loss of a method beyond the no-response arm, per triple of v2p
    tri = json.load(open("results/paired_v2p.json"))["triples"]
    cd2 = {}
    for meth in ("greedy", "nsga2"):
        ok = [t for t in tri if t.get(meth) and t.get("none") and t[meth].get("legit_loss") is not None
              and t["none"].get("legit_loss") is not None]
        d = np.array([100 * (t[meth]["legit_loss"] - t["none"]["legit_loss"]) for t in ok])
        cd2[meth] = dict(all=_qd(d), by_class={c: _qd([100 * (t[meth]["legit_loss"] - t["none"]["legit_loss"])
                                                        for t in ok if t["cls"] == c])
                                               for c in sorted({t["cls"] for t in ok})})
    out["CD2_beyond_no_response_pp"] = cd2
    # paired win shares: CD (R1) and RAT, knee against Greedy (lower is better)
    r1 = json.load(open("results/article/r1_cd_v2p.json"))["episodes"]
    keys = sorted({k.split("/", 1)[1] for k in r1 if k.startswith("greedy/")} & {k.split("/", 1)[1] for k in r1 if k.startswith("nsga2/")})
    out["wins_cd_drop"] = _wins([r1["nsga2/" + k]["cd_drop"] for k in keys], [r1["greedy/" + k]["cd_drop"] for k in keys])
    arms = {a: {(r["run"], r["id"]): r for r in json.load(open(f"results/response_eval_v2p_{a}.json"))}
            for a in ("greedy", "nsga2")}
    ks = sorted(set(arms["greedy"]) & set(arms["nsga2"]))
    out["wins_rat"] = _wins([1 - arms["nsga2"][k]["measured_effect"] for k in ks],
                            [1 - arms["greedy"][k]["measured_effect"] for k in ks])
    return out


def descriptive_md(d) -> str:
    def qq(x, digits=1):
        return f"{x['median']:.{digits}f} [{x['q1']:.{digits}f}; {x['q3']:.{digits}f}]"
    L = ["# Реагирование: описательные меры (статья)", "",
         "Определения — `docs/article_log.md`, запись до счёта (31.10.2026, вечер). Вне семейства R, без поправок. "
         "Разработка — v2r2, отложенная проверка — v2p (ответы с политикой).", "",
         "## Т1. Смещение прогноза легитимного трафика, % от измеренного уровня", "",
         "| Серия | без поправки | с поправкой b |", "|---|---|---|"]
    for s, v in d["T1_bias_pct_of_level"].items():
        L.append(f"| {s} (n = {v['bias_pct']['n']}) | {qq(v['bias_pct'])} | {qq(v['bias_pct_corrected'])} |")
    t2 = d["T2_calibration_v2p"]
    L += ["", "## Т2. Калибровочная прямая на v2p (измерение ~ прогноз)", "",
          "| Величина | n | наклон | сдвиг | R² прогноза |", "|---|---|---|---|---|"]
    for k, name in (("legit", "легитимный трафик, Мбит/с"), ("legit_corrected", "то же с поправкой b"),
                    ("effect", "доля снижения основной величины"), ("effect_corrected", "то же с поправкой b_eff")):
        v = t2[k]
        L.append(f"| {name} | {v['n']} | {v['slope']:.3f} | {v['intercept']:.3f} | {v['r2_prediction']:.3f} |")
    L += ["", f"b_eff = {t2['b_eff']:.4f} (медиана ошибки доли снижения на v2r2).", "",
          "## Т3. Покрытие интервалов (split-conformal: ширина по v2r2, проверка на v2p)", "",
          "| Величина | номинал | полуширина | покрытие на v2p | n (v2r2 / v2p) |", "|---|---|---|---|---|"]
    for k, name, fmt in (("legit_mbps", "легитимный трафик, Мбит/с", "{:.2f}"), ("effect_share", "доля снижения", "{:.4f}")):
        for c in d["T3_conformal"][k]:
            L.append(f"| {name} | {100*c['nominal']:.0f} % | {fmt.format(c['half_width'])} | {100*c['coverage']:.1f} % | "
                     f"{c['n_dev']} / {c['n_held']} |")
    L += ["", "## Т4. Точность на уровне решений", "",
          "Допуск: двойник одобрил — прогноз ≥ 0,8 × легитимного трафика в момент выбора; стенд — измерение после ответа ≥ той же "
          "границы. Успех: двойник обещал снижение основной величины не меньше половины; стенд — измеренное снижение.", "",
          "| Серия / метод | n | одобрено | допустимо | ложных одобрений | ложных отказов | обещан успех | достигнут | ложных успехов |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in d["T4_decisions"].items():
        L.append(f"| {k} | {v['n_legit']} | {v['approved']} | {v['admissible']} | {v['false_approval']} | {v['false_rejection']} | "
                 f"{v['promised']} (из {v['n_effect']}) | {v['achieved']} | {v['false_success']} |")
    L += ["", "## CD-2. Потеря легитимного трафика сверх ветви без ответа, п. п. (тройки v2p)", "",
          "| Метод | все | " + " | ".join(sorted(next(iter(d["CD2_beyond_no_response_pp"].values()))["by_class"])) + " |",
          "|---|---|" + "---|" * len(next(iter(d["CD2_beyond_no_response_pp"].values()))["by_class"])]
    for m, v in d["CD2_beyond_no_response_pp"].items():
        L.append(f"| {'Greedy' if m == 'greedy' else 'NSGA-II, колено'} | {qq(v['all'])} (n = {v['all']['n']}) | "
                 + " | ".join(f"{qq(x)} (n = {x['n']})" for _, x in sorted(v["by_class"].items())) + " |")
    L += ["", "## Доля побед «колена» над Greedy (меньше — лучше)", "",
          "| Мера | пар | «колено» лучше | ничьи | хуже | P(лучше), ничьи пополам |", "|---|---|---|---|---|---|"]
    for k, name in (("wins_cd_drop", "точный CD (R1)"), ("wins_rat", "RAT")):
        v = d[k]
        L.append(f"| {name} | {v['pairs']} | {100*v['knee_better']:.1f} % | {100*v['ties']:.1f} % | {100*v['knee_worse']:.1f} % | "
                 f"{100*v['p_better_ties_half']:.1f} % |")
    return "\n".join(L) + "\n"


# ---- false installations per hour of normal traffic, attributed through the dry arm (protocol, section 3) ----

HOME = Path.home()
CL_SOURCES = (   # series, arm, result JSON of that arm (inst = the arm, dry = the dry arm of the same seeds)
    ("v2cl", "inst", HOME / "DT-CATGARD/results/closed_loop_v2cl.json"),
    ("v2cl2", "inst", HOME / "DT-CATGARD/results/closed_loop_v2cl2.json"),
    ("v3cl", "v2cl2", HOME / "DT-CATGARD/results/v3/closed_loop_v3cl_v2cl2.json"),
    ("v3cl", "v3", HOME / "DT-CATGARD/results/v3/closed_loop_v3cl_v3.json"),
    ("v3cl2", "NEW", HOME / "DT-CATGARD-v3h/results/v3/closed_loop_v3cl2_new.json"),
    ("v3cl2", "OLD", HOME / "DT-CATGARD-v3h/results/v3/closed_loop_v3cl2_old.json"),
    ("v3cl2", "OLD'", HOME / "DT-CATGARD-v3h/results/v3/closed_loop_v3cl2_old2.json"),
    ("v3cl3", "REL", HOME / "DT-CATGARD-v3w/results/v3/closed_loop_v3cl3_rel.json"),
    ("v3cl3", "HOLD", HOME / "DT-CATGARD-v3w/results/v3/closed_loop_v3cl3_hold.json"),
    ("v3cl3", "HOLD'", HOME / "DT-CATGARD-v3w/results/v3/closed_loop_v3cl3_hold2.json"),
)


def _rate_ci(inst, hours, n=10000, seed=0):
    inst, hours = np.asarray(inst, float), np.asarray(hours, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(inst), size=(n, len(inst)))
    r = inst[idx].sum(1) / hours[idx].sum(1)
    return float(inst.sum() / hours.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def _excess_ci(a, b, hours_a, hours_b, n=10000, seed=0):
    """rate(a) - rate(b), resampling runs (paired)."""
    a, b, ha, hb = (np.asarray(x, float) for x in (a, b, hours_a, hours_b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    r = a[idx].sum(1) / ha[idx].sum(1) - b[idx].sum(1) / hb[idx].sum(1)
    return float(a.sum() / ha.sum() - b.sum() / hb.sum()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def false_installs():
    import hashlib
    out = {"sources": {}, "rows": []}
    for series, arm, f in CL_SOURCES:
        out["sources"][f"{series}/{arm}"] = dict(file=str(f), sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        normal = [r for r in json.loads(f.read_text())["normal"]
                  if r["inst"].get("installs") is not None and r["dry"].get("installs") is not None]
        parts = {"all": normal}
        if series == "v3cl3":
            parts = {"main": [r for r in normal if int(r["run"][1:]) < 1100],
                     "stress": [r for r in normal if int(r["run"][1:]) >= 1100]}
        for part, rs in parts.items():
            ii = [r["inst"]["installs"] for r in rs]
            hi = [r["inst"]["hours"] for r in rs]
            di = [r["dry"]["installs"] for r in rs]
            hd = [r["dry"]["hours"] for r in rs]
            out["rows"].append(dict(series=series, arm=arm, part=part, runs=len(rs), installs=int(sum(ii)),
                                    normal_hours=float(sum(hi)), rate=_rate_ci(ii, hi), dry_installs=int(sum(di)),
                                    dry_hours=float(sum(hd)), dry_rate=_rate_ci(di, hd), excess=_excess_ci(ii, di, hi, hd)))
    return out


def false_installs_md(d) -> str:
    def c(t):
        return f"{t[0]:.1f} [{t[1]:.1f}; {t[2]:.1f}]"
    L = ["# Ложные установки на час нормы, с атрибуцией через сухую ветвь (статья, описательно)", "",
         "Определение — `docs/article_log.md`, запись до счёта (31.10.2026). Установка вне [начало эпизода − 1 с; конец + 5 с] "
         "после прогрева; знаменатель — время нормы прогона. Сухая ветвь — решения детектора без воздействия на сеть; избыток "
         "ставящей ветви над сухой — самонаведённые установки. Частота — Σ установок / Σ часов, 95 % интервал — бутстреп по "
         "прогонам.", "",
         "| Серия | ветвь | часть | прогонов | часов нормы | установок | в час [95 %] | сухая: установок | сухая: в час | избыток в час [95 %] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in d["rows"]:
        L.append(f"| {r['series']} | {r['arm']} | {r['part']} | {r['runs']} | {r['normal_hours']:.2f} | {r['installs']} | {c(r['rate'])} | "
                 f"{r['dry_installs']} | {c(r['dry_rate'])} | {c(r['excess'])} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/article")
    ap.add_argument("--r1", default="results/article/r1_cd_v2p.json")
    a = ap.parse_args()
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    d3 = r3(a.r1)
    json.dump(d3, open(o / "r3_twin_bias.json", "w"), indent=1, ensure_ascii=False)
    (o / "r3_twin_bias.md").write_text(r3_md(d3))
    rt = rat_ttm()
    json.dump(rt, open(o / "r_rat_ttm_v2p.json", "w"), indent=1)
    (o / "r_rat_ttm_v2p.md").write_text(rat_ttm_md(rt))
    fi = false_installs()
    (o / "false_installs.json").write_text(json.dumps(fi, indent=1, ensure_ascii=False))
    (o / "false_installs.md").write_text(false_installs_md(fi))
    dd = descriptive(d3)
    (o / "response_descriptive.json").write_text(json.dumps(dd, indent=1, ensure_ascii=False))
    (o / "response_descriptive.md").write_text(descriptive_md(dd))
    print(descriptive_md(dd))


if __name__ == "__main__":
    main()
