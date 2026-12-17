#!/usr/bin/env bash
# Freeze the results of a stand data set, so that later experiments cannot change what was reported:
# one archive with the results (tables, figures), the models with their predictions and records,
# the data set, the per-run checks and logs, and a manifest (date, code revisions of the models,
# split digest, data set fingerprint, SHA-256 of the raw recordings, which stay where they are).
# Run from the repository root with the venv active (no root needed):
#
#   bash stand/scripts/freeze_results.sh stand_s2_full s2        # data set, series of runs
#
# Writes archive/<data set>_<YYYYmmdd_HHMM>.tar.gz (+ .sha256) and ..._MANIFEST.txt; moves nothing.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
DATASET=${1:?data set, e.g. stand_s2_full}; SERIES=${2:?series under runs/stand, e.g. s2}
PY=${DTCG_PYTHON:-python}
STAMP=$(date +%Y%m%d_%H%M); OUT=archive/${DATASET}_${STAMP}
mkdir -p archive
[ -d "results/$DATASET" ] || { echo "no results/$DATASET"; exit 1; }
{
  echo "frozen: $(date -Iseconds) on $(hostname)"
  dirty=""; git status --porcelain --untracked-files=no 2>/dev/null | grep -q . && dirty=" (local changes)"
  echo "repository HEAD: $(git rev-parse HEAD 2>/dev/null)$dirty"
  "$PY" - "$DATASET" <<'EOF'
import glob, json, sys
ds = sys.argv[1]
revs = {}
for p in sorted(glob.glob(f"runs/{ds}/*/seed_*/record.json")):
    c = json.load(open(p)).get("code", {})
    revs.setdefault((c.get("commit"), bool(c.get("dirty"))), set()).add(p.split("/")[2])
for (commit, dirty), models in sorted(revs.items(), key=lambda kv: str(kv[0])):
    print(f"code of the models: {commit}{' (local changes)' if dirty else ''} -- {', '.join(sorted(models))}")
try:
    s = json.load(open(f"runs/{ds}/common/split.json"))
    print(f"split digest {s.get('digest')}; data set fingerprint {s.get('dataset_fingerprint')}; "
          f"windows train/val/test {s.get('n_train')}/{s.get('n_val')}/{s.get('n_test')}")
except OSError:
    pass
try:
    m = json.load(open(f"data/{ds}/meta.json"))
    print("runs in the data set:", ", ".join(str(r).split("/")[-1] for r in m.get("run_dirs", [])))
except OSError:
    pass
EOF
  echo "raw recordings (SHA-256; not in the archive, keep them):"
  sha256sum runs/stand/"$SERIES"/*/snapshots.jsonl.gz 2>/dev/null || echo "  none found"
} > "${OUT}_MANIFEST.txt"
FILES=("results/$DATASET" "runs/$DATASET" "${OUT}_MANIFEST.txt")
[ -d "data/$DATASET" ] && FILES+=("data/$DATASET")
for f in runs/stand/"$SERIES"/series_summary*.txt runs/after_*.log; do [ -f "$f" ] && FILES+=("$f"); done
for r in runs/stand/"$SERIES"/*/; do
  for f in scenario.jsonl run_info.txt check.json check.txt check_*.json check_*.txt replay.log; do
    [ -f "$r$f" ] && FILES+=("$r$f")
  done
done
tar czf "$OUT.tar.gz" "${FILES[@]}" || { echo "tar failed"; exit 1; }
sha256sum "$OUT.tar.gz" > "$OUT.tar.gz.sha256"
echo "frozen: $OUT.tar.gz ($(du -h "$OUT.tar.gz" | cut -f1))"
cat "${OUT}_MANIFEST.txt" | head -8
cat "$OUT.tar.gz.sha256"
