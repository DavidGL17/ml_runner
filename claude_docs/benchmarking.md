# Benchmarking

## Machines

See the table in `docs/benchmarks.md` for the hardware. Short version:

| Name | CPU | Cache that matters | Notes |
| --- | --- | --- | --- |
| `local` | i5-10400, AVX2, 6c/12t | L2 256 KB/core, L3 12 MB | WSL2: noisy, other Windows load leaks in |
| `pi4` | 4x Cortex-A72, 1.8 GHz | L2 1 MB shared | SSH host `pi4` |
| `pi3` | 4x Cortex-A53, in-order, 1.4 GHz | L2 512 KB shared | SSH host `pi3`, 1 GB RAM: ResNet18Cifar JSON load is tight |

Both Pis run rustc 1.99.1 (checked 2026-11-29), same as local, so new std APIs
(`is_multiple_of`, `as_chunks`) are fine.

## Rules

- **Never touch `~/ml-runner` on the Pis**: that is the owner's checkout, used
  by `benchmark.py` (`benchmark_config.json` → `devices[].dir`). For ad-hoc runs
  rsync into a separate directory (e.g. `~/ml-runner-claude-test`) and delete
  it when done.
- **Local numbers need A/B, interleaved.** WSL noise is ±10–20% between runs
  minutes apart. Build both variants into separate binaries (copy
  `target/release/ml_runner` aside) and alternate them in one loop, two passes
  at least. A single before/after pair is not evidence.
- The Pis are much quieter (±2–3%), but still run two passes.
- The NEON code (`#[cfg(target_arch = "aarch64")]`) can only be compiled and
  tested on a Pi: there is no aarch64 target or cross linker installed locally.
  `cargo test -F simd` on `pi4` takes ~2 min to build.
- `bench_work/*.json` (untracked) are the exported benchmark models. They must
  be re-exported whenever the exporter output changes (format or graph passes):
  `benchmark.py` does it, or export the `.onnx` files there with `main.py`.
- ResNet18Cifar: use ~8–10 iterations on the Pis (~170 ms each), 40 locally.

## How to run

- Full suite (PyTorch vs every feature, all devices): `poetry run python benchmark.py`.
  Slow (tens of minutes with the Pis). Results land in `benchmark_results/`.
- One model, one build: `cargo run -r -F simd -- bench_work/GatedMLP.json 200`.
- Where the time goes: add `--profile` (per-node and per-layer-type medians).
- `scripts/bench_local.sh <feature> <label> [models...]`: builds once, prints
  one median per model, for quick local A/B loops.
- `scripts/pi_bench.sh <host> <label> <features...>`: rsyncs the working tree
  to `~/ml-runner-claude-test` on the host (code only, plus the
  `bench_work/*.json` models), builds each feature and prints medians. Run it
  from the repo root. Delete the remote directory afterwards.

## Feature sets to compare

`default`, `simd`, `blas`, `simd,parallel` (the CI and `benchmark_config.json`
list). `parallel` only kicks in above 2^24 multiply-adds per layer, so it only
changes ResNet18Cifar and (a little) AlexNetLite.
