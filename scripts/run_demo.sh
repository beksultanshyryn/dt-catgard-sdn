#!/usr/bin/env bash
# Full demonstration pipeline on synthetic data (CPU is enough; a GPU is used if present).
# Every step writes its files under data/, runs/ and results/; see README.
set -euo pipefail
CFG=${1:-configs/demo.yaml}

dtcg generate   --config "$CFG"            # synthetic runs -> digital twin -> tick data set
dtcg train      --config "$CFG"            # DT-CATGARD, train.seeds seeds
dtcg baselines  --config "$CFG"            # RF, 1D-CNN, LSTM, CNN-LSTM, Attention-LSTM, same split and seeds
dtcg ablation   --config "$CFG" --seeds 1  # ablation ladder
dtcg robustness --config "$CFG"            # 10 % missing features, 300 ms twin lag
dtcg latency    --config "$CFG"            # decision-step latency by scale (table 2.4)
dtcg response   --config "$CFG"            # greedy vs DE vs NSGA-II on contexts from the generator
dtcg online     --config "$CFG"            # algorithm 1 end to end on the last run
dtcg report     --config "$CFG"            # tables (mean and 95 % bootstrap CI) from the saved files
dtcg figures    --config "$CFG"            # figures from the saved prediction files and logs
