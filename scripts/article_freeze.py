"""Step 3 of the article protocol (docs/article_protocol.md, sections 8 and 10): the freeze manifest of the one-time
evaluation on D-fresh. Lists every model the evaluation reads, checks that each is complete (weights, record.json with
its scaler, temperature and validation predictions), and writes results/article/freeze/manifest.json through
article.fresh_eval.freeze, with the sha256 of the data sets and of the code under src/. Nothing is applied or evaluated
here; the files of D-fresh are only hashed.

Models (docs/article_log.md, 31.10: 16:39, 16:44, 18:57, 19:05, 19:07):
  dtcatgard, ablation_R_no_twin, ablation_R_no_graph -- seeds 0-9;
  every baseline on the twin inputs (<model>_twin, rule_twin) -- seeds 0-4, the best baseline 0-9;
  the best baseline on traffic only (<best>_flow) -- seeds 0-9 (A3; none when the best is the rule tree);
  the traffic-only variants in the default configuration (<model>_flow_default) -- seeds 0-4, descriptive;
  the autoencoder ae_twin -- seeds 0-4;
  the three saved DT-CATGARD models of the dissertation (runs/stand_v2_fig3_1/dtcatgard) as dtcatgard_dissertation;
  LOACO of the dissertation (runs/loaco/<class>/stand_v2_fig3_1/dtcatgard) -- seeds 0-2, as loaco_<class>.

    python scripts/article_freeze.py --check     # what is missing; writes nothing
    python scripts/article_freeze.py             # the manifest (every model must be complete)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "src")
from dt_catgard.article.fresh_eval import FRESH, freeze, sha256  # noqa: E402

ROOT = Path("runs/article/stand_v2_fig3_1")
TWIN = ("cnn_lstm", "attention_lstm", "lstm", "cnn1d", "egraphsage", "stgcn", "random_forest", "hgb", "rule")
FLOW_DEFAULT = ("cnn_lstm", "attention_lstm", "lstm", "cnn1d", "egraphsage", "stgcn", "random_forest", "hgb")
LOACO = ("DDoS", "FlowTableSaturation", "ControlPlaneFlood", "PolicyViolation")
OUT = Path("results/article/freeze")


def twin_name(m: str) -> str:
    return "rule_twin" if m == "rule" else f"{m}_twin"


def plan(best: str | None) -> dict:
    s10, s5 = list(range(10)), list(range(5))
    g = {n: [ROOT / n / f"seed_{s:02d}" for s in s10] for n in ("dtcatgard", "ablation_R_no_twin", "ablation_R_no_graph")}
    for m in TWIN:
        g[twin_name(m)] = [ROOT / twin_name(m) / f"seed_{s:02d}" for s in (s10 if m == best else s5)]
    if best and best != "rule":
        g[f"{best}_flow"] = [ROOT / f"{best}_flow" / f"seed_{s:02d}" for s in s10]
    for m in FLOW_DEFAULT:
        g[f"{m}_flow_default"] = [ROOT / f"{m}_flow_default" / f"seed_{s:02d}" for s in s5]
    g["ae_twin"] = [ROOT / "ae_twin" / f"seed_{s:02d}" for s in s5]
    # the three saved models of the dissertation, a row of their own (protocol, section 4)
    g["dtcatgard_dissertation"] = [Path("runs/stand_v2_fig3_1/dtcatgard") / f"seed_{s:02d}" for s in range(3)]
    for c in LOACO:
        g[f"loaco_{c}"] = [Path("runs/loaco") / c / "stand_v2_fig3_1" / "dtcatgard" / f"seed_{s:02d}" for s in range(3)]
    return g


def missing(d: Path) -> list:
    out = []
    if not ((d / "model.pt").exists() or (d / "model.pkl").exists()):
        out.append("weights")
    for f in ("metrics.json", "val_predictions.csv", "record.json"):
        if not (d / f).exists():
            out.append(f)
    if (d / "record.json").exists():
        r = json.loads((d / "record.json").read_text())
        out += [k for k in ("scaler", "temperature") if k not in r]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    bb = Path("results/article/best_baseline.json")
    best = json.loads(bb.read_text())["chosen"] if bb.exists() else None
    if best is None:
        print("best baseline not chosen yet (results/article/best_baseline.json)")
    groups = plan(best)
    gaps = {str(d): m for ds in groups.values() for d in ds if (m := missing(d))}
    n = sum(len(v) for v in groups.values())
    print(f"{len(groups)} models, {n} runs; incomplete: {len(gaps)}")
    for d, m in gaps.items():
        print(f"  {d}: {', '.join(m)}")
    if a.check or gaps or best is None:
        return 0 if a.check else 2
    roles = dict(full="dtcatgard", no_twin="ablation_R_no_twin", no_graph="ablation_R_no_graph",
                 best_twin=twin_name(best), best_flow=(f"{best}_flow" if best != "rule" else None))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "groups.json").write_text(json.dumps({k: [str(d) for d in v] for k, v in groups.items()}, indent=1))
    (OUT / "roles.json").write_text(json.dumps(roles, indent=1))
    man = freeze(str(OUT / "manifest.json"), json.loads((OUT / "groups.json").read_text()), roles)
    man["best_baseline"] = json.loads(bb.read_text())
    man["data_sha256"] = {s: {f.name: sha256(f) for f in sorted(Path(d).iterdir()) if f.is_file()}
                          for s, d in FRESH.items()}
    man["code_sha256"] = {str(p): sha256(p) for p in sorted(Path("src").rglob("*.py"))}
    man["git_head_before_freeze_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                                          text=True).stdout.strip()
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"wrote {OUT / 'manifest.json'}: {n} runs, best baseline {best}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
