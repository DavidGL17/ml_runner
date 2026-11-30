from enum import Enum
from typing import Self

from onnx import NodeProto

from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.utils import dims_to_tensor_shape


class ActivationTypes(Enum):
    ReLU = 1
    Sigmoid = 2
    Tanh = 3
    Softmax = 4

    def to_rust_id(self) -> str:
        if self == ActivationTypes.ReLU:
            return "relu"
        if self == ActivationTypes.Sigmoid:
            return "sigmoid"
        if self == ActivationTypes.Tanh:
            return "tanh"
        if self == ActivationTypes.Softmax:
            return "softmax"
        raise ValueError(f"Unknown activation type: {self}")

    @classmethod
    def from_onnx_type(cls, activation_type: str) -> Self:
        if activation_type == "Relu":
            return ActivationTypes.ReLU
        if activation_type == "Sigmoid":
            return ActivationTypes.Sigmoid
        if activation_type == "Tanh":
            return ActivationTypes.Tanh
        if activation_type == "Softmax":
            return ActivationTypes.Softmax
        raise ValueError(f"Unknown activation type: {activation_type}")


class ActivationLayerParser(LayerParser):
    def __init__(self, activation_type: ActivationTypes, shape: dict, axis: int | None = None) -> None:
        super().__init__("activation")
        self.activation_type = activation_type
        self.shape = shape
        # Softmax only: the Rust-side axis to normalise along. None means the
        # whole tensor at once.
        self.axis = axis

    def to_dict(self) -> dict:
        out: dict = {
            "type": self.layer_type,
            "activation_type": self.activation_type.to_rust_id(),
            "shape": self.shape,
        }
        if self.axis is not None:
            out["axis"] = self.axis
        return out

    @classmethod
    def activation_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict) -> Self:
        # 1. Get the name of the input tensor to this activation
        input_tensor_name = node.input[0]

        # 2. Look up the shape in our tensor_shapes dictionary
        shape = tensor_shapes.get(input_tensor_name)
        if shape is None:
            raise ValueError(f"Could not determine input shape for activation node {node.name}; shape inference may have failed")

        # 3. Convert to TensorShape's representation (Flat after a Dense
        #    layer, D3 after a Conv2D layer) - same helper used for the
        #    model's overall input/output shape.
        layer_shape = dims_to_tensor_shape(tuple(shape[1:]))

        return cls(ActivationTypes.from_onnx_type(node.op_type), layer_shape)


def softmax_rust_axis(node: NodeProto, onnx_rank: int, phantom_axes: set[int], opset: int) -> int | None:
    """The Rust axis a Softmax normalises along, or None for the whole tensor.

    `phantom_axes` are the ONNX axes the Rust tensor doesn't have: the batch
    axis, plus a recurrent output's num_directions axis (see `rust_dims`).
    They all have size 1, so a Rust axis is the ONNX axis minus the phantom
    axes before it.

    Opset >= 13 normalises along `axis` (default -1). Before that, Softmax
    flattened the input to 2D at `axis` (default 1) and normalised each row,
    which only maps onto Rust when that row is the whole (batch-dropped)
    tensor or a single trailing axis.
    """
    attrs = {a.name: a for a in node.attribute}
    default_axis = -1 if opset >= 13 else 1
    axis = attrs["axis"].i if "axis" in attrs else default_axis
    if axis < 0:
        axis += onnx_rank
    if not 0 <= axis < onnx_rank:
        raise ValueError(f"Softmax node '{node.name}': axis {axis} is out of range for a rank-{onnx_rank} input")

    real_axes = [a for a in range(onnx_rank) if a not in phantom_axes]
    if opset < 13:
        trailing = [a for a in real_axes if a >= axis]
        if trailing == real_axes:
            return None  # every real axis is normalised together: the whole tensor
        if len(trailing) == 1:
            return real_axes.index(trailing[0])
        raise ValueError(
            f"Softmax node '{node.name}' (opset {opset}) normalises over flattened axes {trailing}; only the whole tensor or the last axis is supported"
        )

    if axis in phantom_axes:
        raise ValueError(f"Softmax node '{node.name}' normalises along size-1 axis {axis} (batch or num_directions), which always yields 1.0")
    return real_axes.index(axis)

