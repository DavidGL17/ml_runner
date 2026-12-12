from typing import Self

from onnx import NodeProto

from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.layers.geometry import Geometry2D, parse_geometry


class MaxPool2DLayerParser(LayerParser):
    def __init__(
        self,
        geometry: Geometry2D,
        channels: int,
        height: int,
        width: int,
    ) -> None:
        super().__init__("maxpool")
        self.geometry = geometry
        self.channels = channels
        self.height = height
        self.width = width

    def to_dict(self) -> dict:
        ceil_mode = {"ceil_mode": True} if self.geometry.ceil_mode else {}
        return {
            "type": self.layer_type,
            **self.geometry.to_fields(),
            **ceil_mode,
            "channels": self.channels,
            "height": self.height,
            "width": self.width,
        }

    @classmethod
    def maxpool_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict) -> Self:
        attrs = {a.name: a for a in node.attribute}

        if "storage_order" in attrs and attrs["storage_order"].i != 0:
            raise ValueError(f"MaxPool node {node.name} uses storage_order={attrs['storage_order'].i}; only row-major (0) is supported")
        if len([o for o in node.output if o]) > 1:
            raise ValueError(f"MaxPool node {node.name} uses its Indices output, which isn't supported")

        input_shape = tensor_shapes.get(node.input[0])
        if input_shape is None or len(input_shape) != 4:
            raise ValueError(f"Could not determine a 4D (N, C, H, W) input shape for MaxPool node {node.name}")
        _, channels, height, width = input_shape

        geometry = parse_geometry(node, "MaxPool", (height, width))
        if any(d != 1 for d in geometry.dilations):
            raise ValueError(f"MaxPool node {node.name} uses dilations={geometry.dilations}; only dilation=1 is supported")

        return cls(geometry=geometry, channels=channels, height=height, width=width)

    @classmethod
    def global_maxpool_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict) -> Self:
        """`GlobalMaxPool` is a max pool whose kernel covers the whole input."""
        input_shape = tensor_shapes.get(node.input[0])
        if input_shape is None or len(input_shape) != 4:
            raise ValueError(f"Could not determine a 4D (N, C, H, W) input shape for GlobalMaxPool node {node.name}")
        _, channels, height, width = input_shape
        geometry = Geometry2D(kernel=[height, width], strides=[1, 1], dilations=[1, 1], pads=[0, 0, 0, 0], ceil_mode=False)
        return cls(geometry=geometry, channels=channels, height=height, width=width)
