#!/usr/bin/env bash
# Iteration 06: N_EXPECTED=35 (4 layers, as in Fig. 3) + FedCS tau = ESAFL mean round time (2.90 s).
cd "$(dirname "$0")/.."
/opt/anaconda3/bin/python replicate.py run --iter 06_fig3_layers \
  --set USE_EXTRA_PATHLOSS=false --set MOBILITY_UPLOAD_LOSS=false --set CPU_CYCLES_CALIBRATION=2e-4 \
  --set AGE_CAP=4 --set N_EXPECTED=35 --set FEDCS_DEADLINE=2.90 > results/iterations/06_fig3_layers.out 2>&1
