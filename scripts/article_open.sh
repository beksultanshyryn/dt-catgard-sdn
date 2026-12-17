#!/usr/bin/env bash
# Step 4 of the article protocol: the one-time opening of D-fresh (docs/article_protocol.md, section 8), after the
# freeze commit (scripts/article_freeze.py). Refuses to run when the manifest or the code under src/ differ from the
# last commit, or when the evaluation has already run. The models are applied in parallel processes on the GPU
# (fresh_eval run --predict-only --models ..., device decided before the freeze: docs/article_log.md, 31.10), then one
# process evaluates (10 000 bootstrap replicates) and writes results/article/fresh/summary.json.
#
#   bash scripts/article_open.sh            # first opening
#   RESUME=1 bash scripts/article_open.sh   # only after a crash of the prediction phase (record it in the log)
set -u
cd ~/DT-CATGARD || exit 1
M=results/article/freeze/manifest.json
OUT=results/article/fresh
LOG=runs/article/open_fresh.log
WORKERS=${WORKERS:-4}
E=".venv/bin/python -m dt_catgard.article.fresh_eval"

[ -f "$M" ] || { echo "no $M"; exit 1; }
git ls-files --error-unmatch "$M" >/dev/null 2>&1 || { echo "$M is not committed"; exit 1; }
[ -z "$(git status --porcelain -- "$M" src/ scripts/article_open.sh)" ] || { echo "uncommitted or untracked files in $M, src/ or this script"; exit 1; }
.venv/bin/python - "$M" <<'EOF' || exit 1
import hashlib, json, sys
from pathlib import Path
want = json.load(open(sys.argv[1])).get("code_sha256") or {}
have = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path("src").rglob("*.py"))}
bad = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
if not want or bad:
    print("the code under src/ differs from code_sha256 of the manifest:", bad[:10] or "no code_sha256")
    sys.exit(1)
EOF
[ -f "$OUT/summary.json" ] && { echo "$OUT/summary.json exists: D-fresh has been opened"; exit 1; }
if [ -d "$OUT/predictions" ] && [ "${RESUME:-0}" != 1 ]; then echo "$OUT/predictions exists (RESUME=1 to continue)"; exit 1; fi
mkdir -p "$OUT"
{
  echo "=== $(date '+%F %T %z') opening D-fresh; commit $(git rev-parse HEAD); manifest sha256 $(sha256sum $M | cut -c1-64)"
  # models in round-robin order of size (the DT-CATGARD kind first), one list per worker
  mapfile -t names < <(.venv/bin/python -c "
import json; m = json.load(open('$M'))['models']
big = [k for k in m if k == 'dtcatgard' or k.startswith(('ablation_', 'loaco_'))]
print('\n'.join(big + [k for k in m if k not in big]))")
  for w in $(seq 0 $((WORKERS - 1))); do
    part=(); for i in "${!names[@]}"; do [ $((i % WORKERS)) -eq $w ] && part+=("${names[$i]}"); done
    echo "--- worker $w: ${part[*]}"
    $E run "$M" "$OUT" --device cuda --predict-only --models "${part[@]}" > "runs/article/open_fresh_w$w.log" 2>&1 &
  done
  wait
  echo "=== $(date '+%F %T') predictions done; evaluation"
  $E run "$M" "$OUT" --device cuda
  echo "=== $(date '+%F %T') evaluation done ($?)"
} >> "$LOG" 2>&1
tail -n 40 "$LOG"
