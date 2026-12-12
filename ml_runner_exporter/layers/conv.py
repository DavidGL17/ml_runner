from typing import Self

from numpy import ndarray
from onnx import NodeProto

from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.utils import float_array


class Conv2DLayerParser(LayerParser):
    def __init__(
        self,
        kernel_size: int,
        stride: int,
        padding: int | list[int],
        input_channels: int,
        output_channels: int,
        height: int,
        width: int,
        weights: list,
        bias: list,
        group: int = 1,
    ) -> None:
        super().__init__("conv2d")
        self.kernel_size = kernel_size
        self.stride = stride
        # Symmetric padding is one int. Anything else is ONNX's per-side
        # [top, left, bottom, right], written as the Rust field `pads`.
        self.padding = padding
        self.input_channels = input_channels
        self.output_channels = output_channels
        # ONNX's `group`: 1 for an ordinary conv, input_channels for a depthwise one.
        self.group = group
        self.height = height
        self.width = width
        # Expected shape: weights is (output_channels, input_channels / group, kernel_size, kernel_size),
        # matching ONNX's Conv weight tensor layout directly.
        self.weights = weights
        self.bias = bias

    def to_dict(self) -> dict:
        # Flatten (output_channels, input_channels / group, kernel_size, kernel_size) in row-major
        # order, the layout the Rust Conv2DLayer reads its weights in.
        flat_weights = float_array(self.weights)
        flat_bias = float_array(self.bias)

        padding: dict[str, int | list[int]] = (
            {"padding": self.padding}
            if isinstance(self.padding, int)
            else {"padding": 0, "pads": [int(p) for p in self.padding]}
        )
        return {
            "type": self.layer_type,
            "kernel_size": self.kernel_size,
            "stride": self.stride,
            **padding,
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

        kernel_shape = list(attrs["kernel_shape"].ints) if "kernel_shape" in attrs else list(weight_matrix.shape[2:])
        if len(set(kernel_shape)) != 1:
            raise ValueError(f"Conv node {node.name} has a non-square kernel {kernel_shape}; only square kernels are supported")

        dilations = list(attrs["dilations"].ints) if "dilations" in attrs else [1, 1]
        if any(d != 1 for d in dilations):
            raise ValueError(f"Conv node {node.name} uses dilations={dilations}; only dilation=1 is supported")
        strides = list(attrs["strides"].ints) if "strides" in attrs else [1, 1]
        if len(set(strides)) != 1:
            raise ValueError(f"Conv node {node.name} has non-uniform strides {strides}; only a single stride value is supported")

        input_tensor_name = node.input[0]
        input_shape = tensor_shapes.get(input_tensor_name)
        if input_shape is None or len(input_shape) != 4:
            raise ValueError(f"Could not determine a 4D (N, C, H, W) input shape for Conv node {node.name}")
        pads = _resolve_pads(node, attrs, input_shape[2:], kernel_shape[0], strides[0])
        if len(pads) != 4:
            raise ValueError(f"Conv node {node.name} has pads {pads}; expected [top, left, bottom, right]")

        _, in_channels, height, width = input_shape
        out_channels = weight_matrix.shape[0]
        if group < 1 or in_channels % group or out_channels % group or weight_matrix.shape[1] * group != in_channels:
            raise ValueError(
                f"Conv node {node.name} has group={group}, {in_channels} input channels, {out_channels} output channels "
                f"and weights of shape {weight_matrix.shape}; expected group to divide both channel counts "
                "and weights of shape (C_out, C_in / group, k, k)"
            )

        return cls(
            kernel_size=kernel_shape[0],
            stride=strides[0],
            padding=pads[0] if len(set(pads)) == 1 else pads,
            input_channels=in_channels,
            output_channels=out_channels,
            height=height,
            width=width,
            weights=weight_matrix.tolist(),
            bias=bias_vector.tolist() if bias_vector is not None else [0.0] * out_channels,
            group=group,
        )


def _resolve_pads(node: NodeProto, attrs: dict, spatial: tuple, kernel: int, stride: int) -> list[int]:
    """The explicit `[top, left, bottom, right]` padding of a Conv.

    `auto_pad` (used by TensorFlow exports) overrides `pads`: `VALID` means
    none, and `SAME_UPPER` / `SAME_LOWER` pad so that the output is
    `ceil(input / stride)` along each axis, putting the odd extra pixel at
    the end (UPPER) or start (LOWER). It used to be ignored, which silently
    exported a SAME conv as an unpadded one.
    """
    auto_pad = attrs["auto_pad"].s.decode() if "auto_pad" in attrs else "NOTSET"
    if auto_pad in ("NOTSET", ""):
        return list(attrs["pads"].ints) if "pads" in attrs else [0, 0, 0, 0]
    if auto_pad == "VALID":
        return [0, 0, 0, 0]
    if auto_pad not in ("SAME_UPPER", "SAME_LOWER"):
        raise ValueError(f"Conv node {node.name} has an unknown auto_pad={auto_pad!r}")

    begin, end = [], []
    for size in spatial:
        out = -(-size // stride)  # ceil(size / stride)
        total = max((out - 1) * stride + kernel - size, 0)
        small, large = total // 2, total - total // 2
        begin.append(small if auto_pad == "SAME_UPPER" else large)
        end.append(large if auto_pad == "SAME_UPPER" else small)
    return begin + end

