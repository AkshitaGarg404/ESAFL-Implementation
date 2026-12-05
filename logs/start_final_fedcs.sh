#!/usr/bin/env bash
# FedCS (tau = 1.86 s) on seeds 43/44 for the final 3-seed confirmation. ESAFL/FedAvg for
# these seeds come from D3 (same settings; neither reads FEDCS_DEADLINE).
cd "$(dirname "$0")/.."
F=results/iterations/F_final_3seeds
for s in 43 44; do
  nohup /opt/anaconda3/bin/python run.py --algo fedcs --dataset mnist --set USE_EXTRA_PATHLOSS=false \
    --set MOBILITY_UPLOAD_LOSS=false --set CPU_CYCLES_CALIBRATION=2e-4 --set AGE_CAP=4 \
    --set FEDCS_DEADLINE=1.86 --set SEED=$s --set RESULTS_DIR=$F/seed$s > $F/logs/seed${s}_mnist_fedcs.log 2>&1 &
done
