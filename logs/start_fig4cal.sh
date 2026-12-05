#!/usr/bin/env bash
# MNIST runs with delays calibrated to the paper's Fig. 4 (peak ~2 s, max ~10 s).
cd "$(dirname "$0")/.."
PY=/opt/anaconda3/bin/python
R=./results/fig4_calibrated
S="--set USE_EXTRA_PATHLOSS=false --set MOBILITY_UPLOAD_LOSS=false --set CPU_CYCLES_CALIBRATION=2e-4 --set RESULTS_DIR=$R"
for lam in 0.75 1.0 1.35; do
  $PY run.py --algo esafl --dataset mnist $S --set LAMBDA=$lam --tag lam$lam > logs/cal_mnist_esafl_lam$lam.log 2>&1 &
done
for a in fedavg fedcs; do
  $PY run.py --algo $a --dataset mnist $S > logs/cal_mnist_$a.log 2>&1 &
done
wait
cp $R/mnist_esafl_lam1.35.json $R/mnist_esafl.json
mkdir -p figures/fig4_calibrated
$PY -c "import plot; plot.plot_compare('mnist','$R','figures/fig4_calibrated'); plot.plot_lambda('mnist','$R','figures/fig4_calibrated')" > logs/summary_cal_mnist.txt 2>&1
echo CAL_DONE >> logs/summary_cal_mnist.txt
