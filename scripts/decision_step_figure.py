"""Figure of the decision step of algorithm 1 for the text: freshness (2.3) with κ, the admission threshold F_min
(automatic action only if Freshness_t >= F_min), risk (2.12)-(2.13), the response levels with θ_R and θ_high, and the
stability rules (2.18) -- Kazakh and Russian labels, numbers taken from the configuration (the values the stand used).
With risk.rule = lower_bound (the default since 17.10.2026) the levels follow the lower bound R⁻ over the ensemble and
R⁻ < θ_R <= R goes to the operator; with risk.rule = product the figure of the earlier rule.

    python scripts/decision_step_figure.py [--config configs/stand.yaml] [--out results/figures_text]

Writes decision_step_kk.{png,pdf,svg} and decision_step_ru.{png,pdf,svg}; needs Graphviz (dot).
"""
import argparse
import math
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from dt_catgard.config import load_config  # noqa: E402


def num(x, digits=2):
    """Number with a decimal comma, without trailing zeros of the fraction (100 -> "100", 0.50 -> "0,5")."""
    s = f"{x:.{digits}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s.replace(".", ",")


def labels(cfg):
    tw, rk, rs = cfg.twin, cfg.risk, cfg.response
    tick = cfg.telemetry.tick_ms / 1000.0
    k = tw.kappa_s
    f = [math.exp(-(i * tick) / k) for i in (1, 2, 3)]
    age = k * math.log(1.0 / tw.freshness_min)
    v = dict(tick_ms=num(cfg.telemetry.tick_ms, 0), dl=num(tw.deadline_ms, 0), hold=tw.max_fill_ticks, kappa=num(k),
             f1=num(f[0]), f2=num(f[1]), f3=num(f[2]), fmin=num(tw.freshness_min), age=num(age), thr=num(rk.theta_r),
             thh=num(rk.theta_high), win=cfg.telemetry.window, pop=rs.population, gen=rs.generations,
             dwell=num(rs.dwell_s), sig=num(rs.hysteresis_sigma), chg=rs.max_changes_per_min)
    T = {
     "kk": dict(
      n1="<b>t тактісі ({tick_ms} мс)</b>: телеметрия хабарламасы",
      n2="Хабарламаны тексеру: реттік нөмір, уақыт белгісі, схема;<br/>такт аяқталғаннан кейін {dl} мс ішінде келсе қабылданады.<br/>Цифрлық егізді жаңарту (2.2); t<sub>last</sub> – соңғы қабылданған хабарлама уақыты",
      n3="<b>Күй өзектілігі (2.3)</b><br/>Freshness<sub>t</sub> = exp[ −max(0, t − t<sub>last</sub>) / κ ],   <b>κ = {kappa} с</b><br/>1, 2, 3 такт кешіккенде: {f1}; {f2}; {f3}",
      n4="W<sub>t</sub> терезесі ({win} такт) → DT-CATGARD:<br/>калибрленген ықтималдықтар p<sub>k</sub>, болжам қалдығы (ε шегі), белгісіздік u<sub>t</sub>",
      n5="<b>Тәуекел (2.12)–(2.13)</b><br/>R<sub>t</sub> = max<sub>k</sub> p<sub>k</sub> · I<sub>k</sub> · C<sub>asset</sub> · (1 + u<sub>t</sub>) · Freshness<sub>t</sub>",
      d1="R<sub>t</sub> ≥ θ<sub>R</sub> = {thr} ?",
      l0="<b>0-деңгей</b>: журналға жазу<br/>(аномалия белгісі болса –<br/>операторға ескерту)",
      d2="<b>Freshness<sub>t</sub> ≥ F<sub>min</sub> = {fmin} ?</b>",
      d2n="t − t<sub>last</sub> ≤ κ · ln(1/{fmin}) ≈ {age} с:<br/>қатарынан {hold} тактіден аспайтын кешігу",
      b="<b>Автоматты әрекет бұғатталады</b>:<br/>тек операторға ескерту;<br/>детектор жұмысын жалғастырады",
      d3="R<sub>t</sub> ≥ θ<sub>high</sub> = {thh} ?",
      l1="<b>1-деңгей</b>: алдын ала тексерілген<br/>шаблон (таңдау &lt; 1 мс)",
      l2="<b>2-деңгей</b>: цифрлық егіздегі NSGA-II<br/>(популяция {pop}, {gen} ұрпақ);<br/>Парето жиынынан (2.17) бойынша таңдау",
      s="<b>Тұрақтылық ережелері (2.18)</b>: саясатты кемінде {dwell} с ұстау;<br/>гистерезис θ<sub>off</sub> = θ<sub>R</sub> − {sig}σ<sub>R</sub>; минутына {chg} өзгерістен аспайды",
      a="Контроллер арқылы орнату (REST / OpenFlow);<br/>бақылау, жағдай нашарласа – кері қайтару",
      yes="иә", no="жоқ", nxt="келесі такт"),
     "ru": dict(
      n1="<b>Такт t ({tick_ms} мс)</b>: сообщение телеметрии",
      n2="Проверка сообщения: порядковый номер, метка времени, схема;<br/>принимается, если пришло не позже {dl} мс после конца такта.<br/>Обновление двойника (2.2); t<sub>last</sub> — время последнего принятого сообщения",
      n3="<b>Актуальность состояния (2.3)</b><br/>Freshness<sub>t</sub> = exp[ −max(0, t − t<sub>last</sub>) / κ ],   <b>κ = {kappa} с</b><br/>при отставании на 1, 2, 3 такта: {f1}; {f2}; {f3}",
      n4="Окно W<sub>t</sub> ({win} тактов) → DT-CATGARD:<br/>калиброванные вероятности p<sub>k</sub>, остаток прогноза (порог ε), неопределённость u<sub>t</sub>",
      n5="<b>Риск (2.12)–(2.13)</b><br/>R<sub>t</sub> = max<sub>k</sub> p<sub>k</sub> · I<sub>k</sub> · C<sub>asset</sub> · (1 + u<sub>t</sub>) · Freshness<sub>t</sub>",
      d1="R<sub>t</sub> ≥ θ<sub>R</sub> = {thr} ?",
      l0="<b>Уровень 0</b>: запись в журнал<br/>(при флаге аномалии —<br/>оповещение оператора)",
      d2="<b>Freshness<sub>t</sub> ≥ F<sub>min</sub> = {fmin} ?</b>",
      d2n="t − t<sub>last</sub> ≤ κ · ln(1/{fmin}) ≈ {age} с:<br/>не больше {hold} тактов подряд без сообщения",
      b="<b>Автоматическое действие блокируется</b>:<br/>только оповещение оператора;<br/>детектор продолжает работу",
      d3="R<sub>t</sub> ≥ θ<sub>high</sub> = {thh} ?",
      l1="<b>Уровень 1</b>: проверенный<br/>шаблон (выбор &lt; 1 мс)",
      l2="<b>Уровень 2</b>: NSGA-II в двойнике<br/>(популяция {pop}, {gen} поколений);<br/>выбор из множества Парето по (2.17)",
      s="<b>Правила устойчивости (2.18)</b>: удержание политики не менее {dwell} с;<br/>гистерезис θ<sub>off</sub> = θ<sub>R</sub> − {sig}σ<sub>R</sub>; не более {chg} смен политики в минуту",
      a="Установка через контроллер (REST / OpenFlow);<br/>контроль, при ухудшении — откат",
      yes="да", no="нет", nxt="следующий такт"),
    }
    if rk.rule == "lower_bound":
        rlow = "R<sup>−</sup><sub>t</sub>"
        T["kk"].update(
            n5="<b>Тәуекел (2.12)–(2.13)</b><br/>R<sub>t</sub> = max<sub>k</sub> p<sub>k</sub> · I<sub>k</sub> · C<sub>asset</sub>;"
               "   төменгі шекара " + rlow + " = (p<sub>k*</sub> − u<sub>t</sub>)<sup>+</sup> · I<sub>k*</sub> · C<sub>asset</sub>",
            d1b=rlow + " ≥ θ<sub>R</sub> ?",
            e="<b>Ансамбль модельдері келіспейді</b>:<br/>операторға ескерту,<br/>автоматты әрекет тағайындалмайды",
            d3=rlow + " ≥ θ<sub>high</sub> = {thh} ?",
            s="<b>Тұрақтылық ережелері (2.18)</b>: саясатты кемінде {dwell} с ұстау;<br/>гистерезис " + rlow +
              " бойынша θ<sub>off</sub> = θ<sub>R</sub> − {sig}σ<sub>R</sub>; минутына {chg} өзгерістен аспайды")
        T["ru"].update(
            n5="<b>Риск (2.12)–(2.13)</b><br/>R<sub>t</sub> = max<sub>k</sub> p<sub>k</sub> · I<sub>k</sub> · C<sub>asset</sub>;"
               "   нижняя граница " + rlow + " = (p<sub>k*</sub> − u<sub>t</sub>)<sup>+</sup> · I<sub>k*</sub> · C<sub>asset</sub>",
            d1b=rlow + " ≥ θ<sub>R</sub> ?",
            e="<b>Модели ансамбля расходятся</b>:<br/>оповещение оператора,<br/>автоматическое действие не назначается",
            d3=rlow + " ≥ θ<sub>high</sub> = {thh} ?",
            s="<b>Правила устойчивости (2.18)</b>: удержание политики не менее {dwell} с;<br/>гистерезис по " + rlow +
              ": θ<sub>off</sub> = θ<sub>R</sub> − {sig}σ<sub>R</sub>; не более {chg} смен политики в минуту")
    elif rk.rule != "product":
        raise SystemExit(f"unknown risk.rule {rk.rule!r}")
    return {lang: {key: text.format(**v) for key, text in d.items()} for lang, d in T.items()}


def dot(L):
    box = 'shape=box, style="rounded,filled", fillcolor="#f4f6f8", color="#4a5560", penwidth=1.1'
    dia = 'shape=diamond, style=filled, fillcolor="#fff7e0", color="#a07a12", penwidth=1.2, margin="0.02,0.02"'
    side = 'shape=box, style="rounded,filled", color="#7a4a4a", penwidth=1.0'
    if "d1b" in L:          # risk.rule = lower_bound: the level follows R⁻, R⁻ < θ_R <= R goes to the operator
        bound = (f'  d1b [{dia}, label=<{L["d1b"]}>];\n'
                 f'  e  [{side}, fillcolor="#fff1e0", color="#a0601a", label=<{L["e"]}>];\n'
                 f'  d1 -> d1b [label=<  {L["yes"]}>];\n'
                 f'  d1b -> e  [label=<  {L["no"]}>];\n'
                 f'  d1b -> d2 [label=<  {L["yes"]}>];\n'
                 '  {rank=same; d1b; e}')
    else:
        bound = f'  d1 -> d2 [label=<  {L["yes"]}>];'
    return f'''digraph G {{
  graph [rankdir=TB, nodesep=0.35, ranksep=0.28, fontname="DejaVu Sans", pad=0.15];
  node  [fontname="DejaVu Sans", fontsize=10.5];
  edge  [fontname="DejaVu Sans", fontsize=10, color="#4a5560", arrowsize=0.7];
  n1 [{box}, label=<{L["n1"]}>];
  n2 [{box}, label=<{L["n2"]}>];
  n3 [{box}, fillcolor="#e8f1fb", color="#2e6aa8", penwidth=1.6, label=<{L["n3"]}>];
  n4 [{box}, label=<{L["n4"]}>];
  n5 [{box}, label=<{L["n5"]}>];
  d1 [{dia}, label=<{L["d1"]}>];
  l0 [{side}, fillcolor="#f2f2f2", color="#666666", label=<{L["l0"]}>];
  d2 [{dia}, fillcolor="#e8f1fb", color="#2e6aa8", penwidth=1.8, label=<{L["d2"]}>];
  d2n [shape=note, style=filled, fillcolor="#ffffff", color="#2e6aa8", fontsize=9.5, label=<{L["d2n"]}>];
  b  [{side}, fillcolor="#fbeaea", label=<{L["b"]}>];
  d3 [{dia}, label=<{L["d3"]}>];
  l1 [{box}, fillcolor="#eaf5ea", color="#2f7a3a", label=<{L["l1"]}>];
  l2 [{box}, fillcolor="#eaf5ea", color="#2f7a3a", label=<{L["l2"]}>];
  s  [{box}, label=<{L["s"]}>];
  a  [{box}, label=<{L["a"]}>];
  n1 -> n2 -> n3 -> n4 -> n5 -> d1;
  d1 -> l0 [label=<  {L["no"]}>];
{bound}
  d2 -> d3 [label=<  {L["yes"]}>];
  d2 -> b  [label=<  {L["no"]}>];
  d2n -> d2 [style=dashed, arrowhead=none, color="#2e6aa8"];
  d3 -> l1 [label=<  {L["yes"]}>];
  d3 -> l2 [label=<  {L["no"]}>];
  l1 -> s; l2 -> s; s -> a;
  {{rank=same; d1; l0}}
  {{rank=same; d2; b; d2n}}
  {{rank=same; l1; l2}}
}}'''

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/stand.yaml")
    ap.add_argument("--out", default="results/figures_text")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    os.makedirs(args.out, exist_ok=True)
    for lang, L in labels(cfg).items():
        src = os.path.join(args.out, f"decision_step_{lang}.dot")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(dot(L))
        for fmt in ("png", "pdf", "svg"):
            cmd = ["dot", f"-T{fmt}", src, "-o", os.path.join(args.out, f"decision_step_{lang}.{fmt}")]
            if fmt == "png":
                cmd.insert(1, "-Gdpi=220")
            subprocess.run(cmd, check=True)
        print(os.path.join(args.out, f"decision_step_{lang}.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
