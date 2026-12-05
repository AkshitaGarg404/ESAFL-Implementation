#!/usr/bin/env bash
# Resume-download CIFAR-10 with curl (retries on stalls), verify it via torchvision's MD5
# check, then run the three CIFAR-10 experiments and plot.
cd "$(dirname "$0")/.."
PY=/opt/anaconda3/bin/python
URL=https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
OUT=data/cifar-10-python.tar.gz
for i in $(seq 1 50); do
  # -C - resumes; abort+retry if speed < 1 kB/s for 60 s (stalled connection)
  curl -sS -L -C - --speed-limit 1000 --speed-time 60 -o "$OUT" "$URL" && break
  echo "curl attempt $i failed, retrying" ; sleep 10
done
# torchvision verifies the MD5 and extracts; it re-downloads only if the file is corrupt.
$PY -c "from torchvision import datasets as d; [d.CIFAR10('./data', train=t, download=True) for t in (True, False)]" || { echo "CIFAR download failed" > logs/summary_cifar10.txt; exit 1; }
echo "CIFAR-10 ready"
for algo in fedavg fedcs esafl; do
  $PY run.py --algo $algo --dataset cifar10 > logs/cifar10_${algo}.log 2>&1 &
done
wait
$PY plot.py compare --dataset cifar10 > logs/summary_cifar10.txt 2>&1
echo CIFAR_DONE >> logs/summary_cifar10.txt
