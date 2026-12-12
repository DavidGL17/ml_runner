from typing import Self

from onnx import NodeProto

from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.layers.geometry import Geometry2D, parse_geometry


class AvgPool2DLayerParser(LayerParser):
    def __init__(
        self,
        geometry: Geometry2D,
        channels: int,
        height: int,
        width: int,
        count_include_pad: bool,  # noqa: FBT001
    ) -> None:
        super().__init__("avgpool")
        self.geometry = geometry
        self.channels = channels
        self.height = height
        self.width = width
        self.count_include_pad = count_include_pad

    def to_dict(self) -> dict:
        ceil_mode = {"ceil_mode": True} if self.geometry.ceil_mode else {}
        return {
            "type": self.layer_type,
            **self.geometry.to_fields(),
            **ceil_mode,
            "channels": self.channels,
            "height": self.height,
            "width": self.width,
            "count_include_pad": self.count_include_pad,
        }

    @classmethod
    def avgpool_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict) -> Self:
        attrs = {a.name: a for a in node.attribute}

        input_shape = tensor_shapes.get(node.input[0])
        if input_shape is None or len(input_shape) != 4:
            raise ValueError(f"Could not determine a 4D (N, C, H, W) input shape for AveragePool node {node.name}")
        _, channels, height, width = input_shape

        geometry = parse_geometry(node, "AveragePool", (height, width))
        if any(d != 1 for d in geometry.dilations):
            raise ValueError(f"AveragePool node {node.name} uses dilations={geometry.dilations}; only dilation=1 is supported")

        count_include_pad = bool(attrs["count_include_pad"].i) if "count_include_pad" in attrs else False

        return cls(geometry=geometry, channels=channels, height=height, width=width, count_include_pad=count_include_pad)

    @classmethod
    def global_avgpool_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict) -> Self:
        """`GlobalAveragePool` (what PyTorch's `AdaptiveAvgPool2d(1)` exports
        to) is an average pool whose kernel covers the whole input."""
        input_shape = tensor_shapes.get(node.input[0])
        if input_shape is None or len(input_shape) != 4:
            raise ValueError(f"Could not determine a 4D (N, C, H, W) input shape for GlobalAveragePool node {node.name}")
        _, channels, height, width = input_shape
        geometry = Geometry2D(kernel=[height, width], strides=[1, 1], dilations=[1, 1], pads=[0, 0, 0, 0], ceil_mode=False)
        return cls(geometry=geometry, channels=channels, height=height, width=width, count_include_pad=False)
