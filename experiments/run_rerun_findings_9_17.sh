#!/bin/bash
# Finding 22 (PREREG_finding22.md). Resumable per (stream, seed): if the sandbox kills it, run this script again
# (check first that no worker is alive: pgrep -af rerun_findings_9_17).
cd "$(dirname "$0")/.."
python experiments/rerun_findings_9_17.py run --seeds 6 --seed-start 20000 --n 200 >> /tmp/finding22_run.log 2>&1
echo "EXIT $?" >> /tmp/finding22_run.log
