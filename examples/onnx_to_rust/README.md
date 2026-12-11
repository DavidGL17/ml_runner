# ONNX → Rust

For when you already have an `.onnx` model, from PyTorch, TensorFlow (`tf2onnx`), scikit-learn (`skl2onnx`), Keras or anything else that writes ONNX. Only `f32` models with tensors of rank 1 to 3 (after the batch dimension is dropped) are supported; see the support table in the [README](https://github.com/DavidGL17/ml_runner#supported-layers).

## 1. Convert the ONNX model to JSON

```sh
pip install ml-runner-exporter
ml-runner-export model.onnx -o model.json
```

An op the exporter doesn't know stops the export with `ValueError: Unsupported layer type: <op>`.

## 2. Run it from Rust

```sh
cargo add ml_runner            # or: cargo add ml_runner -F simd
```

```rust
use std::collections::HashMap;
use ml_runner::{Model, Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Model::from_json(&std::fs::read_to_string("model.json")?)?;
    model.validate_shapes()?;

    // Inputs are keyed by the ONNX graph's input names; data is flat,
    // row-major, without the batch dimension.
    let spec = &model.inputs[0];
    let data = vec![0.0f32; spec.shape.total_size()];
    let mut inputs = HashMap::new();
    inputs.insert(spec.name.clone(), Tensor::new(data, spec.shape.clone()));

    let outputs = model.forward(inputs)?;
    println!("{:?}", outputs[&model.outputs[0].name].to_vec());
    Ok(())
}
```

## Try it without a model of your own

From the repository root, with the exporter's dependencies (`onnx`, `numpy`) installed:

```sh
python examples/onnx_to_rust/make_model.py out/        # builds out/model.onnx + out/reference.json
ml-runner-export out/model.onnx -o out/model.json
cargo run --example run_model -- out/model.json out/reference.json
```

`make_model.py` builds a small CNN (Conv → Relu → MaxPool → Flatten → Gemm → Softmax) with `onnx.helper` and computes its reference output in numpy. The last command runs the exported model on the same input and checks that the outputs match within 1e-4:

```
Loaded out/model.json (5 nodes, format version 2)
probs [3]: [0.8733, 0.0397, 0.0870]
Largest difference from the reference: 1.86e-8
Matches the reference.
```

`examples/run_model.rs` also runs any exported model on its own (`cargo run --example run_model -- model.json`), with a fixed ramp as input.
