#!/bin/bash
# Finding 23 (PREREG_finding23.md). Resumable per (method, seed). Start it only after the finding-22 run has finished (one CPU core).
cd "$(dirname "$0")/.."
python experiments/constrained_optimiser.py run --seeds 6 --seed-start 30000 --n 300 >> /tmp/finding23_run.log 2>&1
echo "EXIT $?" >> /tmp/finding23_run.log
