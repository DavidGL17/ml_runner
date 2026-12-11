# PyTorch → ONNX → JSON → Rust

The full path from a PyTorch model to inference in Rust, with a check that
both give the same output.

```sh
pip install torch onnx ml-runner-exporter
python examples/pytorch_to_rust/export.py out/
cargo run --release --example run_model -- out/model.json out/reference.json
```

`export.py`:

1. defines a small CNN (`SmallCnn`: conv, batch norm, max pool, linear) and
   puts it in `eval()` mode;
2. exports it to ONNX with `torch.onnx.export` (opset 17), naming the input
   `image` and the output `scores`, which become the tensor names in Rust;
3. converts the ONNX file with `ml_runner_exporter.export_onnx`, the same
   function the `ml-runner-export` command uses;
4. saves one random input and PyTorch's output for it to `reference.json`.

`run_model` then loads `model.json`, feeds it that input and fails if any
output differs from PyTorch's by more than 1e-4:

```
Loaded out/model.json (7 nodes, format version 2)
scores [10]: [0.2239, -0.2163, 0.0721, 0.2205, 0.0076, -0.0705, -0.0593, -0.2238, ...]
Largest difference from the reference: 4.47e-8
Matches the reference.
```

Seven nodes are left: `torch.onnx.export` folds the batch norm into the
convolution before it (in `eval()` mode), and `ml-runner-exporter` fuses each
ReLU into the layer that feeds it.

## With your own model

Replace `SmallCnn()` with your model (load the trained weights, call
`.eval()`), and change `example` to an input of the right shape with a batch
dimension of 1. Inputs and outputs are flat, row-major arrays without the
batch dimension on the Rust side. See [`../run_model.rs`](../run_model.rs) for
the Rust code, and the main
[README](https://github.com/DavidGL17/ml_runner#usage) for using the crate in
your own project.
