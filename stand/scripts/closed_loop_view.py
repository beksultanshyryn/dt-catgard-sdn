"""Readable live view of a closed-loop run for a demonstration: follows the run's scenario log (attacks, for the
audience only -- the loop never sees them) and the loop's event log (decisions, installed policies, releases,
rollbacks) and prints one line per event, with the time from the run's start.

    python stand/scripts/closed_loop_view.py runs/stand/demo/d01 [--lang ru|kk] [--once]

Without --once it waits for the run to start and follows it to the end (Ctrl-C to stop).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

CLS = {"ru": {"DDoS": "DDoS", "FlowTableSaturation": "переполнение таблиц", "ControlPlaneFlood": "флуд контроллера",
              "PolicyViolation": "нарушение политики"},
       "kk": {"DDoS": "DDoS", "FlowTableSaturation": "ағындар кестелерінің қанығуы",
              "ControlPlaneFlood": "басқару жазықтығына флуд", "PolicyViolation": "саясатты бұзу"}}
T = {"ru": dict(start="прогон начат", armed="контур включён (прогрев окончен)", attack="▶ атака", victim="цель",
                end="■ атака окончена", decide="решение", level="уровень", installed="поставлена версия",
                rules="правил", synth="синтез", not_applied="не поставлено", alert="оповещение оператора",
                release="◆ политика снята (гистерезис), действовала", rollback="◆ откат", run_end="прогон окончен",
                s="с", ms="мс", template="шаблон", knee="NSGA-II, колено"),
     "kk": dict(start="прогон басталды", armed="контур қосылды (қыздыру аяқталды)", attack="▶ шабуыл", victim="нысана",
                end="■ шабуыл аяқталды", decide="шешім", level="деңгей", installed="орнатылған нұсқа",
                rules="ереже", synth="синтез", not_applied="орнатылмады", alert="операторға хабарлама",
                release="◆ саясат алынды (гистерезис), әрекет етті", rollback="◆ кері қайтару", run_end="прогон аяқталды",
                s="с", ms="мс", template="үлгі", knee="NSGA-II, «иілім»")}


WHY = [("rate limit", {"ru": "не больше 6 смен политики в минуту (2.18)", "kk": "минутына 6 ауысымнан артық емес (2.18)"}),
       ("dwell", {"ru": "удержание политики 2 с (2.18)", "kk": "саясатты 2 с ұстау (2.18)"}),
       ("held", {"ru": "удержание политики 2 с (2.18)", "kk": "саясатты 2 с ұстау (2.18)"}),
       ("installation failed", {"ru": "контроллер не принял политику", "kk": "контроллер саясатты қабылдамады"}),
       ("empty", {"ru": "нет допустимых правил", "kk": "рұқсат етілген ереже жоқ"}),
       ("not armed", {"ru": "контур ещё не включён", "kk": "контур әлі қосылмаған"})]


def why(reason: str, lang: str) -> str:
    for key, text in WHY:
        if key in reason:
            return text[lang]
    return reason[-80:]


class Follower:
    def __init__(self, path):
        self.path, self.pos = path, 0

    def lines(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, "r", encoding="utf-8") as fh:
            fh.seek(self.pos)
            chunk = fh.read()
        cut = chunk.rfind("\n") + 1
        self.pos += len(chunk[:cut].encode("utf-8"))
        out = []
        for line in chunk[:cut].splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--lang", choices=("ru", "kk"), default="ru")
    ap.add_argument("--once", action="store_true", help="print what is there and stop")
    a = ap.parse_args(argv)
    L, C = T[a.lang], CLS[a.lang]
    scen = Follower(os.path.join(a.run_dir, "scenario.jsonl"))
    loop = Follower(os.path.join(a.run_dir, "closed_loop.jsonl"))
    t0 = None
    done = False
    pending = []
    while True:
        for e in scen.lines():
            ev = e.get("event")
            if ev == "run_start":
                t0 = e["t"]
                pending.append((e["t"], L["start"]))
            elif ev == "attack_start":
                pending.append((e["t"], f"{L['attack']}: {C.get(e['class'], e['class'])}"
                                + (f", {L['victim']} {e['victim']}" if e.get("victim") else "")))
            elif ev == "attack_end":
                pending.append((e["t"], f"{L['end']}: {C.get(e['class'], e['class'])}"))
            elif ev in ("run_end", "run_discarded"):
                pending.append((e["t"], L["run_end"]))
                done = True
        for e in loop.lines():
            ev = e.get("event")
            if t0 is None or ev in ("closed_loop_start", "run_start", "rest", "closed_loop_end"):
                continue
            t = t0 + float(e["now"]) + 0.15 if e.get("now") is not None else e.get("t", t0)
            if ev == "armed":
                pending.append((e.get("t_event") or e["t"], L["armed"]))
            elif ev == "response":
                how = L["template"] if e.get("level") == 1 else (L["knee"] if e.get("note") == "knee" else str(e.get("note")))
                head = (f"  {L['decide']}: {C.get(e.get('attack_class'), e.get('attack_class'))}"
                        + (f" ({e['victim']})" if e.get("victim") else "") + f", {L['level']} {e.get('level')}, {how}")
                if e.get("synthesis_ms") is not None:
                    head += f", {L['synth']} {e['synthesis_ms']:.0f} {L['ms']}"
                if e.get("applied"):
                    head += f" → {L['installed']} {e.get('version')} ({L['rules']}: {len(e.get('rules') or [])})"
                elif "alert" in str(e.get("note") or "") or "operator" in str(e.get("reason") or ""):
                    head += f" → {L['alert']}"
                else:
                    head += f" → {L['not_applied']}: {why(str(e.get('reason') or ''), a.lang)}"
                pending.append((t, head))
            elif ev == "release":
                held = e.get("held_s")
                pending.append((t, f"  {L['release']}" + ("" if held is None else f" {held:.1f} {L['s']}")))
            elif ev == "rollback":
                pending.append((t, f"  {L['rollback']}: {'; '.join(e.get('reasons') or [])}"))
        pending.sort(key=lambda x: x[0])
        for t, text in pending:
            print(f"[{t - t0:7.1f} {L['s']}] {text}" if t0 is not None else text, flush=True)
        pending = []
        if a.once or done:
            return 0
        time.sleep(0.3)


if __name__ == "__main__":
    sys.exit(main())
