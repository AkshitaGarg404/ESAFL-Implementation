#!/usr/bin/env bash
# Diagnostics D1-D3 (see PROGRESS.md). Settings = iteration 03.
cd "$(dirname "$0")/.."
I=results/iterations; PY=/opt/anaconda3/bin/python
BASE="--set USE_EXTRA_PATHLOSS=false --set MOBILITY_UPLOAD_LOSS=false --set CPU_CYCLES_CALIBRATION=2e-4 --set AGE_CAP=4"
nohup $PY replicate.py run --iter D1_xi0 $BASE --set XI=0 > $I/D1_xi0.out 2>&1 &
nohup $PY replicate.py run --iter D3_seeds --seeds 42 43 44 $BASE > $I/D3_seeds.out 2>&1 &
mkdir -p $I/D2_fedcs_tau/logs
for tau in 2.0 3.0; do
  nohup $PY run.py --algo fedcs --dataset mnist $BASE --set FEDCS_DEADLINE=$tau \
    --set RESULTS_DIR=$I/D2_fedcs_tau/seed42 --tag tau$tau > $I/D2_fedcs_tau/logs/seed42_mnist_fedcs_tau$tau.log 2>&1 &
done
