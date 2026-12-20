#!/usr/bin/env bash
# Scheduled re-training. Drop new monthly json files into $DATA_DIR and run this
# (nightly/weekly) e.g. with cron:
#   0 2 * * 0  cd /path/to/project && ./scripts/retrain.sh >> logs/retrain.out 2>&1
set -euo pipefail
URL=${API_URL:-http://localhost:8080}
DATA_DIR=${DATA_DIR:-data/cs-train}
curl -fsS -X POST "$URL/train" -H 'Content-Type: application/json' \
     -d "{\"data_dir\": \"$DATA_DIR\", \"tune\": ${TUNE:-false}}"
echo
