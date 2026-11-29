#!/bin/bash
# Benchmarks the working tree on a Pi without touching the owner's ~/ml-runner.
# usage (from the repo root): claude_docs/scripts/pi_bench.sh <host> <label> <features...>
#   e.g. claude_docs/scripts/pi_bench.sh pi4 now default simd blas simd,parallel
# Needs the exported models in bench_work/. Clean up afterwards:
#   ssh <host> rm -rf ml-runner-claude-test
set -e
host=$1; label=$2; shift 2
dir=ml-runner-claude-test
models="LeNet300100 LeNet5 LSTMClassifier AlexNetLite SqueezeNetLite GRUClassifier ElmanRNNClassifier RNNoiseLike GatedMLP ResNet18Cifar"
ssh -o BatchMode=yes "$host" "mkdir -p $dir/bench_work"
rsync -az --delete -e "ssh -o BatchMode=yes" \
  --exclude target --exclude bench_work --exclude .git --exclude '*.onnx' --exclude '*.onnx.data' \
  --exclude tests --exclude python_fixtures --exclude benchmark_results --exclude img ./ "$host:$dir/"
for m in $models; do rsync -az -e "ssh -o BatchMode=yes" "bench_work/$m.json" "$host:$dir/bench_work/"; done
for f in "$@"; do
  ssh -o BatchMode=yes "$host" "bash -lc 'cd $dir && cargo build -q -r -F $f 2>&1 | tail -3; for m in $models; do it=60; [ \$m = ResNet18Cifar ] && it=8; printf \"$label $host $f %s \" \$m; ./target/release/ml_runner bench_work/\$m.json \$it | grep Median | cut -d\"|\" -f3; done'"
done
