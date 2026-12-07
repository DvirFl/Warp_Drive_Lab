#!/bin/bash
# Finding 20 (PREREG_finding20.md). Resumable: if the sandbox kills it, run this script again (check first that no worker is alive).
cd "$(dirname "$0")/.."
python experiments/constrained_energy_ftl.py run --seed 1800 --per-family 30 >> /tmp/finding20_run.log 2>&1
echo "EXIT $?" >> /tmp/finding20_run.log
