#!/bin/bash
# Quick local medians: builds once with the given features, then runs each model.
# usage (from the repo root): claude_docs/scripts/bench_local.sh <features> <label> [models...]
# For A/B comparisons, copy target/release/ml_runner aside between variants and
# interleave the binaries - see claude_docs/benchmarking.md.
set -e
feat=$1; label=$2; shift 2
models=${*:-LeNet300100 LeNet5 ResNet18Cifar LSTMClassifier AlexNetLite SqueezeNetLite GRUClassifier ElmanRNNClassifier RNNoiseLike GatedMLP}
cargo build -q -r -F "$feat"
for m in $models; do
  it=200; [ "$m" = ResNet18Cifar ] && it=40
  med=$(./target/release/ml_runner "bench_work/$m.json" $it 2>&1 | grep Median | awk -F'|' '{print $3}')
  echo "$label $feat $m $med"
done
