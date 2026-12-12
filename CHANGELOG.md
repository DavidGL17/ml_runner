# Changelog

The Rust crate (`ml_runner` on crates.io) and the Python exporter (`ml-runner-exporter` on PyPI) are versioned separately, so each has its own section below. They share the JSON model format: see [docs/compatibility.md](docs/compatibility.md) for which versions go together. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and both packages use [semantic versioning](https://semver.org/).

## Rust crate (`ml_runner`)

### Unreleased

#### Added

- Convolutions with non-square kernels, different strides per axis and dilation: optional `kernel_shape`, `strides` and `dilations` on `conv2d`. (#29)
- Max and average pooling with non-square kernels, different strides per axis, per-side padding and ceil-mode output size: optional `kernel_shape`, `strides`, `pads` and `ceil_mode` on `maxpool` and `avgpool`. Ceil mode sizes the output and the average pool's divisor as PyTorch and ONNX Runtime do. (#29)
- Reads format version 3, the format these fields need. (#29)

### 2.0.0 (2026-12-11)

#### Breaking

- Fallible calls return `ml_runner::Error` instead of `String` (`validate_shapes`, `forward`, `forward_profiled`) or `serde_json::Error` (`from_json`). The enum implements `std::error::Error` and is `#[non_exhaustive]`. Code that only prints the error or uses `?` into `Box<dyn Error>` keeps working. (#3)
- `forward` returns `Error::InputShape` / `Error::OutputShape` for a tensor of the wrong shape, instead of panicking. (#3)
- `Model` has a new public field, `format_version`, so code building a `Model` with a struct literal needs to set it. (#4)
- Minimum supported Rust version is now declared: 1.88. (#6)

#### Added

- `format_version` in the model JSON and `ml_runner::FORMAT_VERSION`: `from_json` rejects models written in a newer format than the crate understands (`Error::UnsupportedFormat`) instead of silently ignoring fields it doesn't know. Models without the field still load. (#4)
- Asymmetric convolution padding: optional per-side `pads` on `conv2d`.
- `Model`, `Tensor`, `TensorShape`, `IoSpec` and `Error` re-exported at the crate root, crate-level docs with a runnable example.
- `examples/run_model.rs`, plus ONNX → Rust and PyTorch → Rust walkthroughs in the repository. (#5)
- crates.io keywords, categories and docs link. (#8)

#### Fixed

- The published package no longer includes `.claude/`, `.cargo/config.toml` or the README images. (#8)
- `serde` moved off the yanked 1.0.229. (#8)
- Clippy warnings.

### 1.4.0 (2026-11-30)

#### Breaking

- Weights, biases and constants must be base64 strings of little-endian `f32` bytes. JSON number lists are rejected: re-export older models with exporter 1.2.0 or later. Files are about 4x smaller and load several times faster.

#### Added

- `parallel` feature: splits large conv GEMMs and dense layers across a crate-owned thread pool (up to 4 threads, `RAYON_NUM_THREADS` overrides).
- Optional fused `activation` on dense, conv2d and add layers (written by the exporter).
- `--profile` mode in the benchmark binary: time per node and per layer type.

#### Changed

- Faster on every backend: NEON dense kernel on aarch64, recurrent layers compute the input projection for the whole sequence in one GEMM, sigmoid, tanh and softmax use branch-free vectorisable approximations (~1e-7 error), layers that can work in place reuse their input tensor, release builds use fat LTO.

### 1.3.0 (2026-10-20)

#### Added

- Layers: AvgPool, Mul, Reshape.

### 1.2.0 (2026-10-18)

#### Changed

- Convolution uses im2col + GEMM on every backend (faster than the direct SIMD kernel on x86 and on a Pi 4); faster SIMD dense layers.
- SIMD max pooling.

### 1.1.0 (2026-10-11)

First published version: dense, conv2d, flatten, max pool, RNN, GRU, LSTM, add, concat, expand, gather, identity, shape, squeeze, unsqueeze and transpose layers; relu, sigmoid, tanh and softmax activations; default, `simd` and `blas` backends.

## Python exporter (`ml-runner-exporter`)

### Unreleased

#### Added

- `Conv` with non-square kernels, per-axis strides and dilation; `MaxPool` / `AveragePool` with non-square kernels, per-axis strides, asymmetric padding, `auto_pad` and `ceil_mode=1`. (#29)
- `GlobalAveragePool` and `GlobalMaxPool` (PyTorch's `AdaptiveAvgPool2d(1)`), and `ReduceMean` / `ReduceMax` over both spatial axes, which is how `torch.onnx.export(dynamo=True)` writes them, exported as a pool over the whole input. (#29)
- ONNX from `torch.onnx.export(dynamo=True)`, PyTorch's default exporter since 2.9, is tested: every PyTorch fixture model is also exported that way. Constant `Slice` nodes are folded (the dynamo exporter slices stacked GRU/LSTM weights in the graph), and the Transpose + Reshape it writes after a GRU/LSTM is understood. `nn.RNN` still needs `dynamo=False`: the dynamo exporter unrolls it into per-step ops. (#29)

#### Changed

- Writes `format_version` 3 in every model, so crate 2.0.0 rejects models from this exporter: upgrade both. (#29)

#### Fixed

- Ceil-mode pools get the output size PyTorch and ONNX Runtime give them. ONNX's own shape inference (before opset 22) can declare one extra row or column. (#29)

### 1.3.0 (2026-12-11)

#### Added

- `ml-runner-export model.onnx -o model.json` command.
- Writes `format_version` (2) in every model. (#4)
- Asymmetric convolution padding, written as `pads`. Needs crate 2.0.0: crate 1.4.0 would ignore it and return wrong outputs.
- PyPI keywords, classifiers and project links. (#8)

#### Changed

- Runtime dependencies are only `onnx` and `numpy`; PyTorch and onnxruntime are no longer installed with the exporter.
- Python 3.11 or newer (was 3.14).

### 1.2.0 (2026-11-30)

#### Changed

- Weights, biases and constants written as base64 `f32` strings (needs crate 1.4.0).
- Graph clean-up at export: no-op Identity/Squeeze/Unsqueeze/Reshape/Flatten nodes are dropped, and relu/sigmoid/tanh are fused into the dense, conv or add layer before them.

### 1.1.1 (2026-10-20)

#### Fixed

- Packaging fix for PyPI.

### 1.1.0 (2026-10-20)

#### Added

- AveragePool, Mul and MatMul; general Reshape (1.0.0 only handled flatten-style reshapes).

### 1.0.0 (2026-10-11)

First published version: exports ONNX models (Gemm, Conv, MaxPool, Flatten, RNN, GRU, LSTM, Relu/Sigmoid/Tanh/Softmax, Add, Concat, Expand, Gather, Identity, Shape, Squeeze, Unsqueeze, Transpose) to the JSON format.
