from typing import Self

from numpy import ndarray
from onnx import NodeProto

from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.layers.geometry import Geometry2D, parse_geometry
from ml_runner_exporter.utils import float_array


class Conv2DLayerParser(LayerParser):
    def __init__(
        self,
        geometry: Geometry2D,
        input_channels: int,
        output_channels: int,
        height: int,
        width: int,
        weights: list,
        bias: list,
        group: int = 1,
    ) -> None:
        super().__init__("conv2d")
        # Kernel, strides, dilations and padding, per axis. Written as the
        # scalar `kernel_size` / `stride` / `padding` plus, only when needed,
        # the Rust fields `kernel_shape`, `strides`, `dilations` and `pads`.
        self.geometry = geometry
        self.input_channels = input_channels
        self.output_channels = output_channels
        # ONNX's `group`: 1 for an ordinary conv, input_channels for a depthwise one.
        self.group = group
        self.height = height
        self.width = width
        # Expected shape: weights is (output_channels, input_channels / group, kh, kw),
        # matching ONNX's Conv weight tensor layout directly.
        self.weights = weights
        self.bias = bias

    def to_dict(self) -> dict:
        # Flatten (output_channels, input_channels / group, kh, kw) in row-major
        # order, the layout the Rust Conv2DLayer reads its weights in.
        flat_weights = float_array(self.weights)
        flat_bias = float_array(self.bias)

        geometry = self.geometry.to_fields()
        if any(d != 1 for d in self.geometry.dilations):
            geometry["dilations"] = list(self.geometry.dilations)
        return {
            "type": self.layer_type,
            **geometry,
            # Only written for grouped convs, so ordinary convs stay readable by
            # crates that predate the field (format version 3).
            **({"group": self.group} if self.group != 1 else {}),
            "input_channels": self.input_channels,
            "output_channels": self.output_channels,
            "height": self.height,
            "width": self.width,
            "weights": flat_weights,
            "bias": flat_bias,
        }

    @classmethod
    def conv2d_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict, weight_matrix: ndarray | None, bias_vector: ndarray | None) -> Self:
        if weight_matrix is None:
            raise ValueError(f"Conv node {node.name} is missing its weight tensor")

        attrs = {a.name: a for a in node.attribute}

        group = attrs["group"].i if "group" in attrs else 1

        input_tensor_name = node.input[0]
        input_shape = tensor_shapes.get(input_tensor_name)
        if input_shape is None or len(input_shape) != 4:
            raise ValueError(f"Could not determine a 4D (N, C, H, W) input shape for Conv node {node.name}")
        geometry = parse_geometry(node, "Conv", tuple(input_shape[2:]), kernel=[int(k) for k in weight_matrix.shape[2:]])

        _, in_channels, height, width = input_shape
        out_channels = weight_matrix.shape[0]
        if group < 1 or in_channels % group or out_channels % group or weight_matrix.shape[1] * group != in_channels:
            raise ValueError(
                f"Conv node {node.name} has group={group}, {in_channels} input channels, {out_channels} output channels "
                f"and weights of shape {weight_matrix.shape}; expected group to divide both channel counts "
                "and weights of shape (C_out, C_in / group, k, k)"
            )

        return cls(
            geometry=geometry,
            input_channels=in_channels,
            output_channels=out_channels,
            height=height,
            width=width,
            weights=weight_matrix.tolist(),
            bias=bias_vector.tolist() if bias_vector is not None else [0.0] * out_channels,
            group=group,
        )
