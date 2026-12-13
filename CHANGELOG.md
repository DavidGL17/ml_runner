# Changelog

The Rust crate (`ml_runner` on crates.io) and the Python exporter (`ml-runner-exporter` on PyPI) are versioned separately, so each has its own section below. They share the JSON model format: see [docs/compatibility.md](docs/compatibility.md) for which versions go together. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and both packages use [semantic versioning](https://semver.org/).

## Rust crate (`ml_runner`)

### 2.1.0 (2026-12-13)

#### Added

- Grouped and depthwise convolutions: optional `group` on `conv2d`. Depthwise convs (one input channel per group, as in MobileNet and EfficientNet) use a direct kernel, about 3x faster than a GEMM per group on MobileNetV1's depthwise layers; other grouped convs run im2col + GEMM per group. (#26)
- `batch_norm` layer: a per-channel scale and shift, for BatchNormalization the exporter can't fold into a conv or dense layer. It works in place. (#26)
- Bidirectional and reverse RNN, GRU and LSTM layers (`direction`). A bidirectional layer's sequence output is `seq_len x 2 x hidden_size` and its final states `2 x hidden_size`, forward direction first, like ONNX's outputs without the batch axis. (#27)
- RNN and LSTM take optional initial states as extra node inputs, like GRU: `[x, h_0]`, or `[x, h_0, c_0]` for an LSTM, where `""` skips a state. (#27)
- `ml_runner::Node` re-exported at the crate root (the element type of `Model::nodes`), with documented fields and a `Node::layer_type()` accessor returning the layer's JSON `"type"` tag. (#25)
- `Error::InvalidLayer { node, reason }`: `Model::from_json` (and `validate_shapes`) now check every node's own parameters against what its kernel relies on, and return this error instead of the model panicking later in `forward`. The checks cover weight and bias lengths, kernel size and stride (at least 1, no larger than the padded input), pool padding smaller than the kernel, zero dimensions, softmax/concat/gather axes, gather indices, transpose permutations, broadcastable expand shapes, and element counts of reshape-like layers. Every model that passes them would otherwise have panicked. (#22)
- Convolutions with non-square kernels, different strides per axis and dilation: optional `kernel_shape`, `strides` and `dilations` on `conv2d`. (#29)
- Max and average pooling with non-square kernels, different strides per axis, per-side padding and ceil-mode output size: optional `kernel_shape`, `strides`, `pads` and `ceil_mode` on `maxpool` and `avgpool`. Ceil mode sizes the output and the average pool's divisor as PyTorch and ONNX Runtime do. (#29)

#### Changed

- Model format version 3 (`FORMAT_VERSION`), for grouped conv and `batch_norm` (#26), per-axis conv and pool geometry (#29), and for this: GRU and LSTM weights are packed into `weights_ih`, `weights_hh`, `bias_ih` and `bias_hh` in ONNX's gate order, so each timestep runs one recurrent matrix-vector product for all gates, and the input projection is one GEMM per direction. Models in formats 1 and 2 (one matrix per gate) still load. (#27)
- GRU and LSTM weight lengths are checked when the model is loaded: `from_json` returns an error instead of `forward` panicking. (#27)
- `Error::InitialStateSize` reports `num_directions * hidden_size` as the expected size. (#27)
- The benchmark binary (`src/main.rs`) now uses the library instead of re-declaring every module, so the crate's sources are compiled once instead of twice and the unit tests no longer run twice. (#25)
- `forward` checks each node's input shapes before running it, so a model whose graph is inconsistent returns `Error::ShapeMismatch` even when `validate_shapes` wasn't called. Input tensors that aren't in standard (row-major) layout are made contiguous instead of panicking in the kernels. (#22)
- On aarch64 (Raspberry Pi) without `blas`, large convolutions run on a GEMM of the crate's own with a NEON micro-kernel: the weights are packed once when the model is loaded, and im2col is fused into the packing of the input. ResNet18Cifar on a Pi 4 goes from 165 to 133 ms (default) and from 105 to 70 ms with `simd,parallel`, faster than 4-thread OpenBLAS (94 ms); AlexNetLite with `simd,parallel` from 11.2 to 7.3 ms (Pi 3: 27.9 to 18.1 ms). Small convs keep the previous path. Packed weights take a second copy of those layers' weights in memory. (#36)

#### Fixed

- Max pooling no longer panics when every value in a window is `-inf` (or `NaN`): that check only existed to catch windows lying entirely in the padding, which `from_json` now rejects. (#22)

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

### 1.4.0 (2026-12-13)

#### Added

- Grouped and depthwise `Conv` (`group > 1`), written as `conv2d` with a `group` field. They used to stop the export with a `ValueError`. (#26)
- `BatchNormalization` (inference mode), which used to fail with "Unsupported layer type" whenever PyTorch's TorchScript exporter hadn't folded it into a conv: after a `Linear`, `torch.onnx.export(dynamo=True)` output, other frameworks. It is folded into the preceding conv or dense layer when that layer has no other reader, else written as a `batch_norm` layer. (#26)
- Bidirectional and reverse RNN, GRU and LSTM (`direction="bidirectional"` / `"reverse"`), including what PyTorch exports around them: the `Transpose` + `Reshape` after a bidirectional layer, stacked bidirectional layers, and `torch.cat((h_n[-2], h_n[-1]), 1)`. (#27)
- Initial states computed in the graph or passed as graph inputs for RNN and LSTM (GRU already had them). Constant zero states are still dropped, and non-zero constant states are still rejected. (#27)
- `Conv` with non-square kernels, per-axis strides and dilation; `MaxPool` / `AveragePool` with non-square kernels, per-axis strides, asymmetric padding, `auto_pad` and `ceil_mode=1`. (#29)
- `GlobalAveragePool` and `GlobalMaxPool` (PyTorch's `AdaptiveAvgPool2d(1)`), and `ReduceMean` / `ReduceMax` over both spatial axes, which is how `torch.onnx.export(dynamo=True)` writes them, exported as a pool over the whole input. (#29)
- ONNX from `torch.onnx.export(dynamo=True)`, PyTorch's default exporter since 2.9, is tested: every PyTorch fixture model is also exported that way. Constant `Slice` nodes are folded (the dynamo exporter slices stacked GRU/LSTM weights in the graph), and the Transpose + Reshape it writes after a GRU/LSTM is understood. `nn.RNN` still needs `dynamo=False`: the dynamo exporter unrolls it into per-step ops. (#29)

#### Changed

- Writes format version 3 in every model: grouped/depthwise conv (`group`), the `batch_norm` layer, packed GRU/LSTM weights, a `direction` on every recurrent layer, and per-axis conv/pool geometry. Crate 2.0.0 rejects these models: upgrade both. (#26, #27, #29)

#### Fixed

- A graph output computed from a recurrent layer's output (e.g. its sequence after a `Squeeze`) is declared with the shape the Rust model really produces. (#27)
- A bidirectional layer's initial-state graph input is declared as `(2, hidden)`: the batch axis is dropped, not `num_directions`. (#27)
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
