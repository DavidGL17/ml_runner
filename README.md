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

See the [benchmark results](https://github.com/DavidGL17/ml_runner/blob/master/benchmark.md) for details.

## Features

- A python library to parse ML models into an exported json format. Exports from : 
  - ONNX models
- A rust library to run the exported models on any platforms, with optimized functions depending on the platforms toolset

The library supports complex models with multiple inputs and outputs, and with multiple paths inside the model.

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
|       1.2.0        |   1.4.0   |

Every exported model records the format version it was written in (`format_version`). The crate refuses a model in a newer format than it understands with `Error::UnsupportedFormat`, instead of running it with unknown fields ignored. Models without the field (exporter 1.2.0) still load. Older pairs and known breaks are listed in [docs/compatibility.md](https://github.com/DavidGL17/ml_runner/blob/master/docs/compatibility.md).

### Running from this repository

To run the library, you can use one of the following targets : 

- `cargo run` to run the default target (no optimization)
- `cargo run --features simd` to run with SIMD optimizations (requires `wide` crate)
- `cargo run --features blas` to run with BLAS optimizations (requires specific software depending on your OS)
- add `parallel` to any of them (e.g. `cargo run -r --features simd,parallel`) to split large convolutions and dense layers across up to 4 threads (`RAYON_NUM_THREADS` overrides the count). Only layers above about 16M multiply-adds are split, so small models run as before
- with `blas`, OpenBLAS picks its own thread count; set `OPENBLAS_NUM_THREADS` to control it (e.g. `1` when combining with `parallel`, or when running several models at once). If you are using `OPENBLAS_NUM_THREADS > 1`, I don't recommend using the `parallel` feature, since the two might conflict.
- To compile in release mode, use `cargo run -r` (add the feature you want after) 
- Add `--profile` before the model path (`cargo run -r -F simd -- --profile model.json 100`) to print how long each node, and each layer type, takes. This can be helpful to debug what layer is slowing down your model execution.

#### Build flags

This repository's `.cargo/config.toml` builds with `-C target-cpu=native`, so the SIMD kernels can use AVX2/FMA on x86_64 (the default x86_64 target only has SSE2). When you use the crate as a dependency, set the equivalent yourself for the best speed, e.g. `RUSTFLAGS="-C target-cpu=native"`, or a specific CPU such as `-C target-cpu=cortex-a72` when cross-compiling for a Raspberry Pi 4.

#### Testing

To run the tests, you can use `cargo test --all-features` to run all tests

## Benchmarks 

See [benchmark.md](https://github.com/DavidGL17/ml_runner/blob/master/benchmark.md)

## Supported layers

Need a layer that is not yet supported ? Please open an issue describing your need.

### Supported layers in python library

|   layer   | ONNX support |
| :-------: | :----------: |
|  Linear   |      ✅       |
|  MatMul   |      ✅       |
|  Conv2D   |      ✅       |
|  Flatten  |      ✅       |
|  MaxPool  |      ✅       |
|  AvgPool  |      ✅       |
|    RNN    |      ✅       |
|    GRU    |      ✅       |
|   LSTM    |      ✅       |
|    Add    |      ✅       |
|    Mul    |      ✅       |
|  Concat   |      ✅       |
|  Expand   |      ✅       |
|  Gather   |      ✅       |
| Identity  |      ✅       |
|  Reshape  |      ✅       |
|   Shape   |      ✅       |
|  Squeeze  |      ✅       |
| Transpose |      ✅       |
| Unsqueeze |      ✅       |

#### Supported activation functions

| function | ONNX support |
| :------: | :----------: |
|   ReLU   |      ✅       |
| Sigmoid  |      ✅       |
|   Tanh   |      ✅       |
| Softmax  |      ✅       |
|  Linear  |      ✅       |

### Supported layers in Rust library

|   layer   | simple forward | BLAS  |               simd               |                         comment                         |
| :-------: | :------------: | :---: | :------------------------------: | :-----------------------------------------------------: |
|  Linear   |       ✅        |   ✅   |                ✅                 |                                                         |
|  Conv2D   |       ✅        |   ✅   |                ✅                 |                                                         |
|  Flatten  |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |
|  MaxPool  |       ✅        |   ✅   |                ✅                 |                                                         |
|  AvgPool  |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |
|    RNN    |       ✅        |   ✅   |                ✅                 |       outputs: sequence/last hidden, final hidden       |
|    GRU    |       ✅        |   ✅   |                ✅                 |       outputs: sequence/last hidden, final hidden       |
|   LSTM    |       ✅        |   ✅   |                ✅                 | outputs: sequence/last hidden, final hidden, final cell |
|    Add    |       ✅        |   ✅   |                ✅                 |                                                         |
|    Mul    |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |
|  Concat   |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |
|  Expand   |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |
|  Gather   |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |
| Identity  |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |
|  Reshape  |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |
|   Shape   |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |
|  Squeeze  |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |
| Transpose |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |
| Unsqueeze |       ✅        |   ✅   | <span style="color:red">✖</span> |                                                         |

#### Supported activation functions

| function | simple application | BLAS  |               simd               |
| :------: | :----------------: | :---: | :------------------------------: |
|   ReLU   |         ✅          |   ✅   | <span style="color:red">✖</span> |
| Sigmoid  |         ✅          |   ✅   | <span style="color:red">✖</span> |
|   Tanh   |         ✅          |   ✅   | <span style="color:red">✖</span> |
| Softmax  |         ✅          |   ✅   | <span style="color:red">✖</span> |
|  Linear  |         ✅          |   ✅   | <span style="color:red">✖</span> |


## Roadmap

These are the next features that I would like to implement, in no specific order

- [x] Support multiple output layers and models
- [x] Add activation functions support in simd (vectorisable sigmoid/tanh/exp shared by every backend)
- [ ] `no_std` support, for microcontrollers and other targets without an operating system
- [ ] Add support to other optimization backends (cuda, ...)
- [ ] Add support for non float models (right now only float is supported, we should allow export and run of models in int)
- [ ] Implement parser for pytorch and tensorflow models
  - I will focus mainly on tensorflow support at first, since pytorch has a good onnx exporter