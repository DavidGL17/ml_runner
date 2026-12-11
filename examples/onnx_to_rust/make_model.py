"""Build a small ONNX model with nothing but `onnx` and `numpy`, plus a
reference output computed in numpy, so the ONNX -> JSON -> Rust walkthrough
runs without PyTorch or onnxruntime.

The model takes a 1x8x8 image: Conv (4 filters, 3x3, padding 1) -> Relu ->
MaxPool 2x2 -> Flatten -> Gemm (64 -> 3) -> Softmax.

Usage: python make_model.py [output_dir]   (writes model.onnx and reference.json)

If you already have an .onnx file from another framework, skip this script
and go straight to `ml-runner-export` (see README.md in this directory).
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

rng = np.random.default_rng(0)
conv_w = rng.normal(0, 0.5, (4, 1, 3, 3)).astype(np.float32)
conv_b = rng.normal(0, 0.1, 4).astype(np.float32)
fc_w = rng.normal(0, 0.2, (3, 64)).astype(np.float32)
fc_b = rng.normal(0, 0.1, 3).astype(np.float32)


def build_model() -> onnx.ModelProto:
    nodes = [
        helper.make_node("Conv", ["x", "conv_w", "conv_b"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["r"]),
        helper.make_node("MaxPool", ["r"], ["p"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Flatten", ["p"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "fc_w", "fc_b"], ["logits"], transB=1),
        helper.make_node("Softmax", ["logits"], ["probs"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_cnn",
        inputs=[helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 8, 8])],
        outputs=[helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, 3])],
        initializer=[
            numpy_helper.from_array(conv_w, "conv_w"),
            numpy_helper.from_array(conv_b, "conv_b"),
            numpy_helper.from_array(fc_w, "fc_w"),
            numpy_helper.from_array(fc_b, "fc_b"),
        ],
    )
    # IR version 8 (opset 17) so older runtimes such as onnxruntime can open it too.
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model


def reference_forward(x: np.ndarray) -> np.ndarray:
    """The same network in plain numpy, for `x` of shape (1, 8, 8)."""
    padded = np.pad(x[0], 1)
    conv = np.empty((4, 8, 8), np.float32)
    for o in range(4):
        for i in range(8):
            for j in range(8):
                conv[o, i, j] = np.sum(padded[i : i + 3, j : j + 3] * conv_w[o, 0]) + conv_b[o]
    relu = np.maximum(conv, 0)
    pooled = relu.reshape(4, 4, 2, 4, 2).max(axis=(2, 4))
    logits = fc_w @ pooled.reshape(-1) + fc_b
    e = np.exp(logits - logits.max())
    return e / e.sum()


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path()
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx.save(build_model(), out_dir / "model.onnx")

    x = rng.normal(0, 1, (1, 8, 8)).astype(np.float32)
    reference = {
        "inputs": {"x": x.reshape(-1).tolist()},
        "outputs": {"probs": reference_forward(x).tolist()},
    }
    (out_dir / "reference.json").write_text(json.dumps(reference))
    print(f"Wrote {out_dir / 'model.onnx'} and {out_dir / 'reference.json'}")


if __name__ == "__main__":
    main()
