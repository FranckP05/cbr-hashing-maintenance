#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.."
CSV="exp_review/results/cnn_scaling_per_run.csv"
LOG="exp_review/results/cnn_100k.log"
while ! awk -F, 'NR > 1 && $1 == 100000 { found = 1 } END { exit !found }' "$CSV" 2>/dev/null; do
    ./venv/bin/python exp_review/scripts/cnn_scaling.py \
        --sizes 100000 --time-budget-s 900 >> "$LOG" 2>&1
    status=$?
    if [ "$status" -ne 0 ]; then
        printf 'cnn 100k wrapper stopped with status %s\n' "$status" >> "$LOG"
        exit "$status"
    fi
done
printf 'cnn 100k complete\n' >> "$LOG"
