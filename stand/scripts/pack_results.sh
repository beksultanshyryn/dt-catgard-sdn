#!/usr/bin/env bash
# One small archive with everything to look at after a series and its processing -- tables, summaries,
# checks and logs, no models, predictions or recordings -- to send on (e.g. to upload into a chat):
#
#   bash stand/scripts/pack_results.sh v2 stand_v2_fig3_1 [v2s stand_v2s_scaled_10x50 ...]
#
# Arguments: pairs of series (runs/stand/<series>) and data set (results/<data set>). Also packed: the
# leave-one-attack-class-out / leave-one-variant-out summaries of these data sets, the control split with
# shuffled windows (results/random_split/<data set>, stand/scripts/reviewer_controls.sh), the response results
# (results/<data set>/response_stand with its rows if under 20 MB -- rows_compact without fronts and rules --,
# results/response_eval_*), the decisions of
# algorithm 1 on the recorded runs (results/<data set>/online_stand*/decisions_*.csv.gz), episode signatures and attack catalogs
# (results/episode_signatures_*.md, results/attack_catalog_*.md), response timelines (results/timeline_*/*.png)
# and the logs runs/*.log. Writes
# ~/dtcg_results_<YYYYmmdd_HHMM>.tar.gz and prints its size; nothing is moved.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
[ $# -ge 2 ] || { sed -n 2,15p "$0"; exit 1; }
LIST=$(mktemp)
add() { for p in "$@"; do [ -e "$p" ] && echo "$p" >> "$LIST"; done; }
while [ $# -ge 2 ]; do
  SERIES=$1; DS=$2; shift 2
  add runs/stand/"$SERIES"/series_summary*.txt
  for r in runs/stand/"$SERIES"/*/; do
    add "$r"check.txt "$r"check_replay.txt "$r"check_stand_offline_replay.txt "$r"run_info.txt
  done
  [ -d "results/$DS" ] && find "results/$DS" -type f \( -name '*.md' -o -name '*.json' -o -name '*.png' -o -name '*.txt' \
      -o -name 'decisions_*.csv.gz' -o -name 'rows.jsonl.gz' -o -name 'rows_compact.jsonl.gz' \) -size -20M >> "$LIST"
  for d in results/loaco/"$DS" results/lovo/"$DS" results/random_split/"$DS"; do
    [ -d "$d" ] && find "$d" -type f \( -name '*.md' -o -name '*.json' \) >> "$LIST"
  done
done
add results/episode_signatures_*.md results/attack_catalog_*.md results/response_eval_*.md results/response_eval_*.json
for d in results/timeline_*; do [ -d "$d" ] && find "$d" -type f -name '*.png' >> "$LIST"; done
add runs/*.log
OUT=$HOME/dtcg_results_$(date +%Y%m%d_%H%M).tar.gz
sort -u "$LIST" | tar -czf "$OUT" -T -
rm -f "$LIST"
echo "$OUT: $(du -h "$OUT" | cut -f1), $(tar -tzf "$OUT" | wc -l) files"
