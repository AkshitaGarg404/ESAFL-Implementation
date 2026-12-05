#!/usr/bin/env bash
# Run every experiment from the paper in parallel (one single-threaded process each),
# then draw all figures. Logs go to logs/, results to results/, figures to figures/.
#
#   bash run_all.sh                 # full paper settings (MNIST 2000 rounds, CIFAR-10 2500)
#   PY=python3 bash run_all.sh      # choose the python interpreter
#   EXTRA="--set ROUNDS=100" bash run_all.sh   # quick version
set -u
cd "$(dirname "$0")"
PY=${PY:-python}
EXTRA=${EXTRA:-}
mkdir -p logs

# Download both datasets once, up front (avoids parallel download races).
$PY -c "from torchvision import datasets as d; [c('./data', train=t, download=True) for c in (d.MNIST, d.CIFAR10) for t in (True, False)]"

$PY experiments.py delays > logs/fig4_delays.log 2>&1

for ds in mnist cifar10; do
  for algo in fedavg fedcs esafl; do
    $PY run.py --algo $algo --dataset $ds $EXTRA > logs/${ds}_${algo}.log 2>&1 &
  done
done
# Fig. 9 lambda sweep (MNIST), lambdas from LAMBDA_SWEEP in config.env
for lam in 0.75 1.0 1.35; do
  $PY run.py --algo esafl --dataset mnist --set LAMBDA=$lam --tag lam$lam $EXTRA > logs/mnist_esafl_lam$lam.log 2>&1 &
done
wait

$PY plot.py compare --dataset mnist   | tee logs/summary_mnist.txt
$PY plot.py compare --dataset cifar10 | tee logs/summary_cifar10.txt
$PY plot.py lambda  --dataset mnist   | tee logs/summary_lambda.txt
echo "ALL DONE"
