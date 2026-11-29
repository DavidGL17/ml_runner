# Performance notes

All medians, from the `ml_runner` binary on `bench_work/*.json`.

## Current numbers (2026-11-29, uncommitted work after the roadmap steps 1–7)

Local x86 (`simd`, native flags), against the state before the roadmap work:

| Model | Before | Now | PyTorch (6 threads) |
| --- | --- | --- | --- |
| LeNet300100 | 66 µs | ~20 µs | |
| LSTMClassifier | 1.15 ms | ~330 µs | 0.61 ms |
| GRUClassifier | 707 µs | ~230 µs | |
| ElmanRNNClassifier | 628 µs | ~174 µs | |
| RNNoiseLike | 27 µs | ~18 µs | |
| GatedMLP | 2.44 ms | ~0.89 ms | 0.91 ms |
| AlexNetLite | 2.6 ms | 1.67 ms | |
| SqueezeNetLite | 845 µs | ~750 µs | |
| ResNet18Cifar | 32 ms | ~21.5 ms (1 thread), 14.2–14.6 ms (`simd,parallel`) | 12.9 ms |

Pi 4 and Pi 3, after the NEON dense fix:

| Model | Pi 4 default | Pi 4 simd | Pi 4 blas | Pi 4 simd,parallel | Pi 3 default | Pi 3 simd | Pi 3 blas | Pi 3 simd,parallel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LeNet300100 | 193 µs | ~180 µs | 169 µs | | 510 µs | ~540 µs | 652 µs | |
| LeNet5 | 273 µs | 235 µs | 231 µs | 230 µs | 817 µs | 743 µs | 710 µs | 771 µs |
| LSTMClassifier | 2.76 ms | 2.38 ms | 1.73 ms | | 7.28 ms | 6.68 ms | 4.94 ms | |
| AlexNetLite | 13.3 ms | 13.2 ms | 7.17 ms | 12.4 ms | 34.2 ms | 33.5 ms | 18.1 ms | 31.3 ms |
| SqueezeNetLite | 5.06 ms | 4.15 ms | 3.54 ms | 4.14 ms | 14.0 ms | 11.4 ms | 10.5 ms | 11.4 ms |
| GRUClassifier | 1.99 ms | 1.74 ms | 1.24 ms | | 5.38 ms | 4.94 ms | 3.63 ms | |
| ElmanRNNClassifier | 1.46 ms | 1.18 ms | 781 µs | | 3.94 ms | 3.24 ms | 2.41 ms | |
| RNNoiseLike | 101 µs | 84 µs | 85 µs | | 287 µs | 253 µs | 271 µs | |
| GatedMLP | 5.22 ms | 5.38 ms | 5.94 ms | | 10.2 ms | 10.3 ms | 12.6 ms | |
| ResNet18Cifar | 168 ms | 171 ms | 97 ms | 109 ms | 422 ms | 432 ms | 197 ms | 247 ms |

Blank `simd,parallel` cells: same as `simd` (below the parallel threshold).
Pi 22 Oct 2026 baselines (before the work), Pi 4 default: LSTMClassifier
4.14 ms, GRUClassifier 2.85 ms, ElmanRNNClassifier 2.49 ms, ResNet18Cifar 189 ms.

## Where the time goes

- **Conv models** (ResNet18Cifar, AlexNetLite, SqueezeNetLite): almost all in
  the conv GEMM (`conv/gemm.rs`, matrixmultiply's `general_mat_mul`). On the
  Pis OpenBLAS (`blas`) is ~1.7x faster than matrixmultiply; that gap is the
  biggest remaining lever for conv on ARM.
- **GatedMLP, LeNet300100**: dense matvecs whose weights don't fit in cache
  (GatedMLP has four 1024x1024 layers = 4 MB each). Memory-bandwidth bound:
  the kernel's job is to stream weights well, not to do more FLOPs.
- **RNN models**: the per-step `W_h · h` matvec (small, cache-resident) plus
  gate activations. The input projection is now one GEMM for the whole
  sequence.

## Kernel findings (keep these in mind before "optimising" again)

- **x86 with native flags is AVX2**: `wide::f32x8` is one register, so a single
  accumulator is a serial FMA chain. The x86 `dense_forward` computes 4 rows per
  pass with independent `mul_add` accumulators. When native flags were first
  turned on, GatedMLP regressed 2.44 → 3.1 ms until this was done.
- **NEON dense (`linear/simd.rs`)**: rows per pass is chosen by matrix size
  (`STREAMING_MIN_WEIGHTS` = 2^17 floats = 512 KB). Measured 2026-11-29:

  | Model | Pi 3, 1 / 2 / 4 rows | Pi 4, 1 / 2 / 4 rows |
  | --- | --- | --- |
  | GatedMLP | 10.3 / 13.7 / 20.6 ms | 5.2 / 5.1 / 6.0 ms |
  | LeNet300100 | 510–850 / 680 / 970 µs | 175 / 205 / 215 µs |
  | LSTMClassifier | 7.4 / 6.3 / 6.7 ms | 2.49 / 2.5–2.8 / 2.41 ms |
  | RNNoiseLike | 300 / 255 / 245 µs | 102 / 86 / 83 µs |

  Big matrices want one row (two sequential streams keep the A53/A72
  prefetchers ahead); small cache-resident ones want 4 rows (input loads reused).
  LSTM on the Pi 3 slightly prefers 2 rows; not worth a third mode.
- **matrixmultiply's own threading** (`std` + `threading` features) was slower
  than single-threaded at its default 4 threads locally. `parallel.rs` instead
  splits output rows across a crate-owned rayon pool, only above 2^24 MACs.
- **OpenBLAS threads help** on an idle machine (ResNet18Cifar local 14.5 ms vs
  20.3 ms single-threaded). Don't force `OPENBLAS_NUM_THREADS=1`; only
  recommend it when combining `blas` with `parallel`.
- **`gemm` crate (0.19) for conv**: local ResNet18Cifar 21.5 → 17.3 ms, but on
  the Pi 4 it was 3–12% *slower* than matrixmultiply on every conv model, and it
  takes the dependency tree from 24 to 45 crates. Dropped 2026-11-29.
- **Thread-local im2col buffer**: no measurable gain; reverted (comment left in
  `conv/gemm.rs`).
- **Fast math**: `activation/math.rs` exp/sigmoid/tanh are branch-free (Cephes
  expf scheme, degree-6 polynomial, exponent built from bits), ~1e-7 relative
  error. Tests comparing activations need a tolerance, not exact equality.
- **Executor**: freeing tensors after their last reader and handing them over by
  value (`forward_owned`) mostly helps small models (fewer copies/allocs) and
  peak memory; it is not where the big conv time goes.
- **Base64 weights**: ResNet18Cifar JSON 347 → 82 MB, export write 25.5 → 0.2 s,
  load 1.56 → 0.63 s, peak RSS 668 → 171 MB (local).
