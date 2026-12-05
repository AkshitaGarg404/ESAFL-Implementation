#!/usr/bin/env bash
cd "$(dirname "$0")/.."
/opt/anaconda3/bin/python replicate.py run --iter 05_fedcs_matched_tau \
  --set USE_EXTRA_PATHLOSS=false --set MOBILITY_UPLOAD_LOSS=false --set CPU_CYCLES_CALIBRATION=2e-4 \
  --set AGE_CAP=4 --set FEDCS_DEADLINE=1.86 > results/iterations/05_fedcs_matched_tau.out 2>&1
