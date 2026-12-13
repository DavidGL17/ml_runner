# ML_RUNNER

[![Crates.io](https://img.shields.io/crates/v/ml_runner)](https://crates.io/crates/ml_runner)
[![Crates.io downloads](https://img.shields.io/crates/d/ml_runner)](https://crates.io/crates/ml_runner)
[![docs.rs](https://img.shields.io/docsrs/ml_runner)](https://docs.rs/ml_runner)

[![PyPI](https://img.shields.io/pypi/v/ml-runner-exporter)](https://pypi.org/project/ml-runner-exporter/)
[![PyPI downloads](https://img.shields.io/pypi/dm/ml-runner-exporter)](https://pypi.org/project/ml-runner-exporter/)
[![Python versions](https://img.shields.io/pypi/pyversions/ml-runner-exporter)](https://pypi.org/project/ml-runner-exporter/)

[![License](https://img.shields.io/crates/l/ml_runner)](https://crates.io/crates/ml_runner)


Run neural networks trained in PyTorch (or anything that exports to ONNX) on embedded devices and other CPUs, in pure Rust.

- **[ml-runner-exporter](https://pypi.org/project/ml-runner-exporter)** (Python) converts an ONNX model into a JSON model file.
- **[ml_runner](https://crates.io/crates/ml_runner)** (Rust) loads that file and runs inference, with portable, SIMD (NEON / AVX), BLAS and multithreaded backends chosen by Cargo feature.

The goal is a small, device-agnostic runtime for embedded targets. It is benchmarked on Raspberry Pi 3 and 4 boards and on x86. It currently needs `std`; `no_std` support is on the [roadmap](#roadmap).

### Current state of performance of the library

![benchmark summary](https://raw.githubusercontent.com/DavidGL17/ml_runner/master/img/benchmark_summary.png)

See the [benchmark results](https://github.com/DavidGL17/ml_runner/blob/master/docs/benchmarks.md) for details.

## Why ml_runner

- **Pure Rust, small.** The default build has no C/C++ dependency and no runtime to install: `serde`, `serde_json` and `ndarray`. OpenBLAS (`blas`), `wide` (`simd`) and `rayon` (`parallel`) are opt-in.
- **Tuned for small ARM boards.** Kernels are measured on a Raspberry Pi 4 and a Pi 3, with NEON code paths for aarch64. On a Pi 4, LeNet-5 runs in 0.23 ms against 3.4 ms for PyTorch, and a 2-layer LSTM classifier in 1.5 ms against 6.1 ms (`blas`; see the [benchmarks](https://github.com/DavidGL17/ml_runner/blob/master/docs/benchmarks.md)). The gap is largest on small models, where PyTorch's per-call overhead dominates. On big convolution models PyTorch is in the same range (ResNet-18 on a Pi 4: 70 ms for ml_runner with `simd,parallel`, 122 ms for PyTorch) or faster (on x86).
- **A plain, inspectable model file.** Models are JSON with base64 weights, written by a Python exporter that only needs `onnx` and `numpy`. Graph clean-up (constant folding, dropping no-op reshapes, folding batch norms, fusing activations) happens at export time, so the runtime stays simple.

What it doesn't do: only `f32` models, tensors of rank 1 to 3 after the batch dimension, CPU only, and a [limited set of ops](#supported-operators).

How it compares, briefly:

- [tract](https://github.com/sonos/tract) is the closest alternative: also pure Rust ONNX inference aimed at embedded, with much broader op coverage and model formats. Choose it if your model uses ops ml_runner lacks. On our x86 benchmarks, single-threaded, the two are within 1.7x of each other on every model, each ahead on about half (e.g. RNNoiseLike 18 µs for ml_runner vs 26 µs, AlexNetLite 1.67 ms vs 1.27 ms for tract).
- [ort](https://github.com/pykeio/ort) wraps Microsoft's ONNX Runtime: the widest op coverage and GPU providers, at the cost of a large native library to build or ship for each target. On x86 it is much faster than ml_runner on convolution models (ResNet-18: 6.0 ms with 4 threads, 14.2 ms for ml_runner's best build), while ml_runner is ahead on small recurrent and dense models (RNNoiseLike: 18 µs vs 30 µs).
- [candle](https://github.com/huggingface/candle) and [burn](https://github.com/tracel-ai/burn) are full ML frameworks (tensors, GPU backends, burn also trains), aimed at bigger models. ml_runner only runs exported graphs, which keeps it much smaller.

## Usage

### 1. Export your model (Python)

```sh
pip install ml-runner-exporter
ml-runner-export model.onnx -o model.json
```

Or from Python:

```python
import json
from ml_runner_exporter import export_onnx

with open("model.json", "w") as f:
    json.dump(export_onnx("model.onnx"), f)
```

From PyTorch, first write the ONNX file with `torch.onnx.export(model, example_input, "model.onnx")`. Python 3.11 or newer is needed; the exporter only depends on `onnx` and `numpy`.

Weights, biases and constants are written as base64 strings of their little-endian `f32` bytes, which makes the file about 4x smaller and several times faster to load than plain number lists (ResNet18Cifar: 82 MB instead of 347 MB).

### 2. Run it (Rust)

```sh
cargo add ml_runner            # or: cargo add ml_runner -F simd
```

```rust
use std::collections::HashMap;
use ml_runner::{Model, Tensor};

let json = std::fs::read_to_string("model.json")?;
let model = Model::from_json(&json)?;
model.validate_shapes()?; // optional: checks the graph before running it

// One entry per model input, keyed by name. The data is flat and row-major,
// without the batch dimension. model.inputs lists the names and shapes.
let spec = &model.inputs[0];
let data: Vec<f32> = vec![0.0; spec.shape.total_size()];
let mut inputs = HashMap::new();
inputs.insert(spec.name.clone(), Tensor::new(data, spec.shape.clone()));

let outputs = model.forward(inputs)?; // HashMap<String, Tensor>, keyed by model.outputs names
let first = &outputs[&model.outputs[0].name];
println!("{:?}", first.data.as_slice().unwrap());
```

Every fallible call returns `ml_runner::Error`, an enum that implements `std::error::Error`, so `?` works in a function returning `Box<dyn Error>` or `anyhow::Result`, and you can match on variants such as `Error::MissingInput` or `Error::ShapeMismatch`.

### Examples

- [`examples/run_model.rs`](https://github.com/DavidGL17/ml_runner/blob/master/examples/run_model.rs): load a model, run it, print its outputs (`cargo run --example run_model -- model.json`), optionally checking them against reference data.
- [ONNX → Rust](https://github.com/DavidGL17/ml_runner/tree/master/examples/onnx_to_rust): you already have an `.onnx` file from any framework.
- [PyTorch → ONNX → JSON → Rust](https://github.com/DavidGL17/ml_runner/tree/master/examples/pytorch_to_rust): the full path from a PyTorch model, checked against PyTorch's output.

See the [API docs](https://docs.rs/ml_runner) for a self-contained example, and [main.rs](https://github.com/DavidGL17/ml_runner/blob/master/src/main.rs) (the benchmark binary) for a complete program.

### Version compatibility

The exporter and the crate share the JSON format, so use matching versions:

| ml-runner-exporter | ml_runner |
| :----------------: | :-------: |
|       1.4.0        |   2.1.0   |

Every exported model records the format version it was written in (`format_version`). The crate refuses a model in a newer format than it understands with `Error::UnsupportedFormat`, instead of running it with unknown fields ignored. Models without the field (exporter 1.2.0) still load. Older pairs and known breaks are listed in [docs/compatibility.md](https://github.com/DavidGL17/ml_runner/blob/master/docs/compatibility.md).

## Using it as a dependency

**Minimum Rust version:** 1.88 (`rust-version` in `Cargo.toml`).

**Pick a backend with Cargo features.** All are CPU only; `parallel` combines with any of the others.

| Target                                          | Suggested features                                                       | Why                                                                                    |
| :---------------------------------------------- | :----------------------------------------------------------------------- | :------------------------------------------------------------------------------------- |
| x86_64 desktop/server                           | `simd`, add `parallel` for big conv models                               | AVX2 kernels; `parallel` splits layers above ~16M multiply-adds across up to 4 threads |
| Raspberry Pi 4 / Pi 3, large conv models        | `simd,parallel`                                                          | Own NEON conv GEMM with weights packed at load; beats 4-thread OpenBLAS on ResNet-18   |
| Raspberry Pi 4 / Pi 3, recurrent models         | `blas` (needs system OpenBLAS: `apt install libopenblas-dev pkg-config`) | OpenBLAS's multithreaded GEMM is faster than the pure-Rust path on these boards        |
| Raspberry Pi, dense-only models, or no OpenBLAS | `simd` (Pi 4) or default (Pi 3)                                          | Large matrix-vector products are memory-bound; NEON helps on the Pi 4                  |
| Cross-compiling, minimal dependencies           | default or `simd`                                                        | No system libraries needed                                                             |

The [benchmarks](https://github.com/DavidGL17/ml_runner/blob/master/docs/benchmarks.md) have numbers per model, device and feature.

**Build flags.** For speed, add to your own `Cargo.toml`:

```toml
[profile.release]
lto = "fat"         # lets LLVM inline ml_runner's small kernels into your code
codegen-units = 1
```

and compile for your CPU, e.g. `RUSTFLAGS="-C target-cpu=native"` on the machine itself, or a specific CPU when cross-compiling (`-C target-cpu=cortex-a72` for a Pi 4, `cortex-a53` for a Pi 3). Without it, x86_64 builds only use SSE2, so `simd` runs at half width.

**Threads.** `parallel` uses its own pool of `min(CPUs, 4)` threads (`RAYON_NUM_THREADS` overrides it). With `blas`, OpenBLAS picks its own thread count (`OPENBLAS_NUM_THREADS`); set it to `1` when combining `blas` with `parallel`, or when running several models at once.

## Running from this repository

```sh
cargo run -r -F simd -- model.json 100              # time 100 runs of a model (any feature works)
cargo run -r -F simd -- --profile model.json 100    # plus a per-node / per-layer-type timing table
cargo test -F simd                                  # CI runs default, simd, blas and simd,parallel
```

The repository's `.cargo/config.toml` already builds with `-C target-cpu=native`.

## Benchmarks

See [docs/benchmarks.md](https://github.com/DavidGL17/ml_runner/blob/master/docs/benchmarks.md) for per-model results on x86, a Raspberry Pi 4 and a Pi 3, against PyTorch, and on x86 against tract and ONNX Runtime.

## Supported operators

Every operator below is supported end to end: the exporter converts it and every Rust backend runs it.

| ONNX op                                                  | Limits                                                                                                                                                                                                                                                                                                                     |
| :------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Gemm`, `MatMul`                                         | Dense layer: an activation times a constant weight matrix (no `transA`)                                                                                                                                                                                                                                                    |
| `Conv`                                                   | 2D, any kernel size, stride and dilation per axis, symmetric or asymmetric padding (`auto_pad` too). Grouped and depthwise convs (MobileNet, EfficientNet), with a direct kernel for square, undilated depthwise convs                                                                                                     |
| `BatchNormalization`                                     | Inference mode. Folded into the preceding conv or dense layer when it is that layer's only reader, else run as a per-channel scale and shift                                                                                                                                                                               |
| `MaxPool`, `AveragePool`                                 | 2D, any kernel size and stride per axis, any padding per side (`auto_pad` too), floor or ceil mode (`ceil_mode`). No dilation                                                                                                                                                                                              |
| `GlobalAveragePool`, `GlobalMaxPool`                     | Run as an average / max pool over the whole input. PyTorch's `AdaptiveAvgPool2d(1)` exports to `GlobalAveragePool`                                                                                                                                                                                                         |
| `ReduceMean`, `ReduceMax`                                | Only over both spatial axes of an image, keeping them (`keepdims=1`): a global pool, which is how `dynamo=True` exports `AdaptiveAvgPool2d(1)`                                                                                                                                                                             |
| `RNN`, `GRU`, `LSTM`                                     | Forward, reverse or bidirectional (both directions with the same activations). Outputs: the sequence (or last step), the final hidden state, and LSTM's final cell state. Initial states: zero, or computed tensors / graph inputs (not non-zero constants). No `clip`, `sequence_lens`, peepholes or batch-first `layout` |
| `Add`, `Mul`                                             | Between computed tensors (e.g. residual connections), or with constants                                                                                                                                                                                                                                                    |
| `Concat`                                                 | Any axis except the batch axis                                                                                                                                                                                                                                                                                             |
| `Relu`, `Sigmoid`, `Tanh`, `Softmax`                     | Fused into the preceding dense, conv or add layer when possible                                                                                                                                                                                                                                                            |
| `Flatten`, `Reshape`, `Squeeze`, `Unsqueeze`, `Identity` | Must keep the batch axis in front; dropped at export when they don't change the Rust-side shape                                                                                                                                                                                                                            |
| `Transpose`, `Expand`, `Gather`                          | Must not move or index the batch axis                                                                                                                                                                                                                                                                                      |
| `Shape`, `Constant`                                      | Constant-folded at export                                                                                                                                                                                                                                                                                                  |

Tensors have rank 1 to 3 once the batch dimension (always 1) is dropped, which covers images (C, H, W), sequences and flat vectors.

Both of PyTorch's ONNX exporters are tested: `torch.onnx.export(..., dynamo=True)`, the default since PyTorch 2.9, and the older TorchScript one (`dynamo=False`). With `dynamo=True`, a single-layer or stacked `nn.GRU` / `nn.LSTM` exports fine, but `nn.RNN` is unrolled into per-step ops ml_runner doesn't run: export models with `nn.RNN` with `dynamo=False`.

**Unsupported ops.** The exporter stops with `ValueError: Unsupported layer type: <op>`, naming the first op it can't convert. Please [request it](https://github.com/DavidGL17/ml_runner/issues/new?template=op_request.yml) with the op and, if you can, a small model that uses it.

## Changelog and contributing

What changed in each version is in [CHANGELOG.md](https://github.com/DavidGL17/ml_runner/blob/master/CHANGELOG.md). To report a bug, request an op or send a pull request, see [CONTRIBUTING.md](https://github.com/DavidGL17/ml_runner/blob/master/CONTRIBUTING.md).

## Roadmap

These are the next features that I would like to implement, in no specific order

- [x] Support multiple output layers and models
- [x] Add activation functions support in simd (vectorisable sigmoid/tanh/exp shared by every backend)
- [ ] `no_std` support, for microcontrollers and other targets without an operating system
- [ ] Add support to other optimization backends (cuda, ...)
- [ ] Add support for non float models (right now only float is supported, we should allow export and run of models in int)
- [ ] Implement parser for pytorch and tensorflow models
  - I will focus mainly on tensorflow support at first, since pytorch has a good onnx exporter