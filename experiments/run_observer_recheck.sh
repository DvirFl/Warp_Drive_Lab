#!/bin/bash
# Finding 21 (PREREG_finding21.md). Resumable: if the sandbox kills it, run this script again (check first that no worker is alive).
cd "$(dirname "$0")/.."
python experiments/observer_recheck.py run --seed 9000 --per-family 30 >> /tmp/finding21_run.log 2>&1
echo "EXIT $?" >> /tmp/finding21_run.log
