from typing import Self

import numpy as np
from numpy import ndarray
from onnx import NodeProto

from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.utils import dims_to_tensor_shape, float_array


class BatchNormLayerParser(LayerParser):
    """An inference-mode `BatchNormalization`, reduced to the per-channel
    affine map `y = x * scale + shift` the Rust `BatchNormLayer` applies.
    `graph_passes.fold_batch_norms` folds it into the conv/dense producing
    its input when it can; otherwise it is emitted as a `batch_norm` node.
    """

    def __init__(self, shape: dict, scale: ndarray, shift: ndarray) -> None:
        super().__init__("batch_norm")
        # TensorShape serde form; the channel axis is the first Rust axis.
        self.shape = shape
        self.scale = scale
        self.shift = shift

    def to_dict(self) -> dict:
        return {
            "type": self.layer_type,
            "shape": self.shape,
            "scale": float_array(self.scale),
            "shift": float_array(self.shift),
        }

    @classmethod
    def batch_norm_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict, weights: dict, rust_dims: dict) -> Self:
        """ONNX computes `(x - mean) / sqrt(var + epsilon) * scale + B` per
        channel (axis 1 of an (N, C, ...) input), which is
        `x * s + (B - mean * s)` with `s = scale / sqrt(var + epsilon)`.
        Only inference mode is supported: `training_mode=1` (opset 14+)
        computes batch statistics at run time.
        """
        attrs = {a.name: a for a in node.attribute}
        if "training_mode" in attrs and attrs["training_mode"].i != 0:
            raise ValueError(f"BatchNormalization node '{node.name}' uses training_mode=1; only inference mode is supported")
        if any(name for name in node.output[1:]):
            raise ValueError(f"BatchNormalization node '{node.name}' uses its running mean/var outputs; only inference mode is supported")
        epsilon = attrs["epsilon"].f if "epsilon" in attrs else 1e-5

        x_name, *param_names = node.input
        if len(param_names) != 4 or any(name not in weights for name in param_names):
            raise ValueError(f"BatchNormalization node '{node.name}' needs constant scale, B, mean and var inputs")
        if x_name in rust_dims:
            raise ValueError(f"BatchNormalization node '{node.name}' reads a recurrent layer's output; this isn't supported")
        gamma, beta, mean, var = (np.asarray(weights[name], dtype=np.float64).reshape(-1) for name in param_names)

        input_shape = tensor_shapes.get(x_name)
        if input_shape is None or not 2 <= len(input_shape) <= 4:
            raise ValueError(f"Could not determine a 2D to 4D (N, C, ...) input shape for BatchNormalization node '{node.name}'")
        channels = input_shape[1]
        if not gamma.size == beta.size == mean.size == var.size == channels:
            raise ValueError(f"BatchNormalization node '{node.name}' has parameters that don't match its {channels} channels")

        scale = gamma / np.sqrt(var + epsilon)
        shift = beta - mean * scale
        return cls(
            shape=dims_to_tensor_shape(tuple(input_shape[1:])),
            scale=scale.astype(np.float32),
            shift=shift.astype(np.float32),
        )
