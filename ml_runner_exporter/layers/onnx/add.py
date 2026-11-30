from typing import Self

import numpy as np
from numpy import ndarray

from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.utils import dims_to_tensor_shape, float_array


class AddLayerParser(LayerParser):
    def __init__(self, shape: tuple, constants: list[ndarray]) -> None:
        super().__init__("add")
        self.shape = dims_to_tensor_shape(tuple(shape[1:]))
        self.constants = constants

    def to_dict(self) -> dict:
        return {
            "type": self.layer_type,
            "shape": self.shape,
            "constants": self.constants,
        }

    @classmethod
    def add_layer_from_onnx(cls, node_weights: list[ndarray], output_shape: tuple) -> Self:
        """
        node_weights: The constant operands of the Add (initializers or folded constants).
        output_shape: The ONNX (batch-included) shape of the Add's output.

        The Rust `AddLayer` only takes full-size or scalar constants, so any
        other constant (e.g. a per-channel bias of shape (C, 1, 1) against a
        (1, C, H, W) activation) is broadcast to the output shape here,
        following ONNX's numpy-style broadcasting rules - the same as
        `MulLayerParser`.
        """
        constants = []
        for arr in node_weights:
            if arr.size == 1:
                constants.append(float_array(arr.flatten()[:1]))
            else:
                broadcast = np.broadcast_to(arr, output_shape)
                constants.append(float_array(broadcast))

        return cls(shape=output_shape, constants=constants)
