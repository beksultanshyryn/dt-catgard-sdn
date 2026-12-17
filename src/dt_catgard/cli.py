"""Command line interface: `dtcg <command> --config configs/demo.yaml`.

  generate        build the synthetic data set (runs -> twin -> ticks)
  build-dataset   build a data set from testbed recordings: one run (--telemetry, --scenario)
                  or every finished run under --runs-dir (runs/stand/main/r01, r02, ...; runs
                  whose check.json says FAIL are left out unless --include-failed)
  check-run       check one recorded testbed run before using it (messages, twin, attacks)
  train           train / calibrate / evaluate DT-CATGARD for N seeds
  baselines       Random Forest, 1D-CNN, LSTM, CNN-LSTM, Attention-LSTM (same split and seeds)
  ablation        ablation ladder (table 3.3)
  ablation-removal  one component removed from the full model at a time (no twin, no graph, neither,
                  lambda_z = 0); --models picks some of R_no_twin R_no_graph R_no_twin_no_graph
                  R_no_state_forecast
  latency         inference latency by topology scale (table 3.4)
  robustness      missing features and twin lag (table 3.7)
  response        response benchmark: greedy, DE, NSGA-II (table 3.5)
  online          algorithm 1 end to end on a replayed run (twin -> detector -> risk -> response)
  response-stand  response benchmark on the twin states of recorded stand runs (--runs-dir runs/stand/v2):
                  greedy, DE, NSGA-II, NSGA-III, MOEA/D, random search at one budget, --seeds seeds
  online-stand    algorithm 1 end to end on recorded stand runs (--runs-dir; --runs NAMES for chosen runs,
                  default the runs of the test part): detection, risk, response decisions (not installed)
  report          aggregate all runs into tables (mean and 95 % bootstrap CI)
  significance    paired differences between models with a hierarchical block bootstrap over test
                  episodes and seeds, Holm correction (results/<data set>/significance.md)
  figures         draw figures from the saved prediction files and logs
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional

from .config import load_config


def _log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _overrides(items: Optional[List[str]]) -> dict:
    out = {}
    for it in items or []:
        key, _, value = it.partition("=")
        import yaml
        out[key] = yaml.safe_load(value)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="dtcg", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", help="overrides, e.g. train.epochs=5 model.use_graph=false")
    ap.add_argument("--seeds", type=int, default=None, help="number of seeds (default: train.seeds)")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--tcam-capacity", type=int, default=None,
                    help="response-stand: table capacity of every switch in the twin instead of the recorded one "
                         "(offline sweep of the capacity axis, series v2x)")
    ap.add_argument("--run", type=int, default=None, help="run id for `online`")
    ap.add_argument("--runs", nargs="*", default=None, help="online-stand: names of the runs to replay (e.g. r33 r34)")
    ap.add_argument("--resummarise", action="store_true",
                    help="online-stand: summaries again from the saved decisions of --out, nothing replayed")
    ap.add_argument("--ticks", type=int, default=None)
    ap.add_argument("--telemetry", default=None)
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--topology", default="fig3_1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--runs-dir", default=None, help="build-dataset: directory with one sub-directory per run")
    ap.add_argument("--include-failed", action="store_true",
                    help="build-dataset --runs-dir: also use runs whose check.json has the verdict FAIL")
    ap.add_argument("--telemetry-name", default="run.jsonl",
                    help="build-dataset --runs-dir: telemetry file of each run (e.g. run_replay.jsonl)")
    ap.add_argument("--check-name", default="check.json",
                    help="build-dataset --runs-dir: check file of each run (e.g. check_replay.json)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, _overrides(args.set))
    seeds = list(range(args.seed_start, args.seed_start + (args.seeds or cfg.train.seeds)))
    cmd = args.command

    if cmd == "generate":
        from .data.build import build_synthetic, dataset_dir
        build_synthetic(cfg, out_dir=args.out or dataset_dir(cfg), log=_log)
    elif cmd == "build-dataset":
        from .data.stand import build_from_recording, build_from_runs
        if args.runs_dir:
            build_from_runs(cfg, args.runs_dir, args.topology, args.out, log=_log,
                            include_failed=args.include_failed, telemetry_name=args.telemetry_name,
                            check_name=args.check_name)
        else:
            build_from_recording(cfg, args.telemetry, args.scenario, args.topology, args.out, log=_log)
    elif cmd == "check-run":
        from .data.check import check_recording
        rep = check_recording(cfg, args.telemetry, args.scenario, args.topology, log=_log)
        if args.out:
            from .utils.repro import write_json
            write_json(args.out, rep)
        return 0 if rep["verdict"] != "FAIL" else 1
    elif cmd == "train":
        from .training.runner import prepare, run_seed
        prep = prepare(cfg, log=_log)
        for s in seeds:
            run_seed(prep, s, log=_log)
    elif cmd == "baselines":
        from .training.baselines import run_deep_baseline, run_random_forest
        from .training.runner import prepare
        prep = prepare(cfg, log=_log)
        models = args.models or ["random_forest", "cnn1d", "lstm", "cnn_lstm", "attention_lstm"]
        for s in seeds:
            for m in models:
                if m == "random_forest":
                    run_random_forest(prep, s, log=_log)
                else:
                    run_deep_baseline(prep, m, s, log=_log)
    elif cmd == "ablation":
        from .experiments.ablation import run_ablation
        run_ablation(cfg, seeds, log=_log)
    elif cmd == "ablation-removal":
        from .experiments.ablation import REMOVAL, run_ablation
        chosen = [v for v in REMOVAL if not args.models or v[0] in args.models]
        run_ablation(cfg, seeds, log=_log, variants=chosen)
    elif cmd == "latency":
        from .experiments.latency import run_latency
        run_latency(cfg, log=_log)
    elif cmd == "robustness":
        from .experiments.robustness import run_robustness
        run_robustness(cfg, seeds, log=_log)
    elif cmd == "response":
        from .experiments.response_bench import run_response_benchmark
        run_response_benchmark(cfg, seeds, log=_log)
    elif cmd == "response-stand":
        from .experiments.response_stand import METHODS, run_response_stand
        if not args.runs_dir:
            ap.error("response-stand needs --runs-dir (a series directory, e.g. runs/stand/v2)")
        run_response_stand(cfg, args.runs_dir, list(range(args.seed_start, args.seed_start + (args.seeds or 30))),
                           log=_log, out=args.out, methods=args.models or METHODS, tcam_capacity=args.tcam_capacity)
    elif cmd == "online-stand":
        from .experiments.online_stand import resummarise_online_stand, run_online_stand
        if not args.runs_dir:
            ap.error("online-stand needs --runs-dir (a series directory, e.g. runs/stand/v2)")
        if args.resummarise:
            resummarise_online_stand(cfg, args.runs_dir, out=args.out, log=_log)
        else:
            run_online_stand(cfg, args.runs_dir, runs=args.runs, out=args.out, log=_log)
    elif cmd == "online":
        from .pipeline.online import run_online_demo
        run_online_demo(cfg, run_id=args.run, n_ticks=args.ticks, log=_log)
    elif cmd == "report":
        from .experiments.report import write_report
        write_report(cfg, log=_log)
    elif cmd == "significance":
        from .experiments.significance import run_significance
        run_significance(cfg, log=_log)
    elif cmd == "figures":
        from .figures.plots import draw_all
        draw_all(cfg, log=_log)
    else:
        ap.error(f"unknown command {cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
