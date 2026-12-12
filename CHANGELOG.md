# Changelog

The Rust crate (`ml_runner` on crates.io) and the Python exporter (`ml-runner-exporter` on PyPI) are versioned separately, so each has its own section below. They share the JSON model format: see [docs/compatibility.md](docs/compatibility.md) for which versions go together. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and both packages use [semantic versioning](https://semver.org/).

## Rust crate (`ml_runner`)

### Unreleased

#### Added

- Grouped and depthwise convolutions: optional `group` on `conv2d`. Depthwise convs (one input channel per group, as in MobileNet and EfficientNet) use a direct kernel, about 3x faster than a GEMM per group on MobileNetV1's depthwise layers; other grouped convs run im2col + GEMM per group. (#26)
- `batch_norm` layer: a per-channel scale and shift, for BatchNormalization the exporter can't fold into a conv or dense layer. It works in place. (#26)
- Format version 3 (`FORMAT_VERSION`), for the two additions above. (#26)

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

- Grouped and depthwise `Conv` (`group > 1`), written as `conv2d` with a `group` field. They used to stop the export with a `ValueError`. (#26)
- `BatchNormalization` (inference mode), which used to fail with "Unsupported layer type" whenever PyTorch's TorchScript exporter hadn't folded it into a conv: after a `Linear`, `torch.onnx.export(dynamo=True)` output, other frameworks. It is folded into the preceding conv or dense layer when that layer has no other reader, else written as a `batch_norm` layer. (#26)

#### Changed

- Models are written with `format_version` 3, so they need the crate release that reads it. (#26)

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
