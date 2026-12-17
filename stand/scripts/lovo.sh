#!/usr/bin/env bash
# Leave-one-variant-out: every attack kind in turn ("Class:kind", schema.VARIANTS) is left out of training
# and validation (data.split.exclude_variants: every window with a tick of that kind in its input or
# forecast target is dropped there), DT-CATGARD is trained and tested on the full test part. Its class is
# still trained on its other kinds, so the test asks whether an unseen kind of a known family is
# recognised -- as its family by the classifier, or as an anomaly by the forecasting branch.
# stand/scripts/lovo_summary.py then compares with the full model. Run from the repository root with the
# venv active (GPU; about 8 min per training; GPU_JOBS trainings at a time):
#
#   DATASET=stand_v2_fig3_1 bash stand/scripts/lovo.sh 2>&1 | tee runs/lovo_v2.log
#
# Environment (defaults in brackets): DATASET (required; a data set with attack kinds, built 15.10.2026
# or later), CONFIG [configs/stand_offline.yaml], SEEDS [3], VARIANTS [the newer kinds of every class, see
# below], ROOT [lovo], FULL [runs/$DATASET], STEPS [train summary], GPU_JOBS [3], EXTRA_SET.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
DATASET=${DATASET:?set DATASET, e.g. DATASET=stand_v2_fig3_1}
CONFIG=${CONFIG:-configs/stand_offline.yaml}; SEEDS=${SEEDS:-3}; ROOT=${ROOT:-lovo}
VARIANTS=${VARIANTS:-DDoS:http_flood DDoS:slow_http DDoS:pulse DDoS:reflection DDoS:udp_fixed FlowTableSaturation:keepalive ControlPlaneFlood:arp PolicyViolation:rewrite_tunnel PolicyViolation:acl_tamper PolicyViolation:mirror PolicyViolation:hijack PolicyViolation:blackhole}
FULL=${FULL:-runs/$DATASET}; STEPS=${STEPS:-train summary}; EXTRA_SET=${EXTRA_SET:-}; PY=${DTCG_PYTHON:-python}
command -v dtcg >/dev/null || { echo "activate the venv first: source .venv/bin/activate"; exit 1; }
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
echo "=== leave-one-variant-out on $DATASET: $VARIANTS; $SEEDS seeds; ${GPU_JOBS:-3} at a time; code $(git rev-parse --short HEAD 2>/dev/null)"
if has train; then
  CMDS=$(mktemp)
  for v in $VARIANTS; do
    d=${v/:/_}
    echo "dtcg train --config $CONFIG --seeds $SEEDS --set data.dataset=$DATASET data.split.exclude_variants=$v paths.runs_dir=runs/$ROOT/$d paths.results_dir=results/$ROOT/$d $EXTRA_SET" >> "$CMDS"
  done
  "$PY" stand/scripts/pjobs.py --jobs "${GPU_JOBS:-3}" --logs "runs/logs/$ROOT/$DATASET" --file "$CMDS"
  rm -f "$CMDS"
fi
if has summary; then
  "$PY" stand/scripts/lovo_summary.py --dataset "$DATASET" --root "runs/$ROOT" --full "$FULL" \
      --variants $VARIANTS --out "results/$ROOT/$DATASET/summary.md"
fi
echo "=== $(date +%H:%M:%S) done: results/$ROOT/$DATASET/summary.md"
