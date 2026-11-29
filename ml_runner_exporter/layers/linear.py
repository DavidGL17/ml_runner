from typing import Self

import numpy as np
from numpy import ndarray
from onnx import NodeProto

from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.utils import float_array


class LinearLayerParser(LayerParser):

    def __init__(self, input_size: int, output_size: int, weights: list, bias: list) -> None:
        super().__init__("dense")
        self.input_size = input_size
        self.output_size = output_size
        # Expected shape: weights is (output_size, input_size), i.e.
        # weights[i][j] is the weight connecting input j to output i.
        self.weights = weights
        self.bias = bias

    def to_dict(self) -> dict:
        flat_weights = float_array(self.weights)
        flat_bias = float_array(self.bias)

        return {
            "type": self.layer_type,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "weights": flat_weights,
            "bias": flat_bias,
        }

    @classmethod
    def linear_layer_from_onnx(cls, node: NodeProto, weights: dict) -> Self:
        """A Gemm computes `Y = alpha * A' * B' + beta * C`, where `A'` / `B'`
        are A / B transposed when `transA` / `transB` is set. A is the
        (batch, in) activation, B a constant weight matrix and C an optional
        constant bias that broadcasts to (batch, out).

        PyTorch's `nn.Linear` exports `transB=1` (B is (out, in), the layout
        the Rust layer stores), but the ONNX default is `transB=0` (B is
        (in, out)), which TensorFlow/Keras exporters use. `alpha` and `beta`
        are folded into the stored weights and bias.
        """
        attrs = {a.name: a for a in node.attribute}
        trans_a = attrs["transA"].i if "transA" in attrs else 0
        trans_b = attrs["transB"].i if "transB" in attrs else 0
        alpha = attrs["alpha"].f if "alpha" in attrs else 1.0
        beta = attrs["beta"].f if "beta" in attrs else 1.0

        a_name, b_name = node.input[0], node.input[1]
        c_name = node.input[2] if len(node.input) > 2 else ""
        if a_name in weights:
            raise ValueError(f"Gemm node '{node.name}' has a constant A operand; only activation x constant-weight Gemms are supported")
        if trans_a:
            raise ValueError(f"Gemm node '{node.name}' uses transA=1; only an untransposed (batch, features) activation is supported")
        if b_name not in weights:
            raise ValueError(f"Gemm node '{node.name}' needs a constant B (weight) operand")
        b = np.asarray(weights[b_name], dtype=np.float32)
        if b.ndim != 2:
            raise ValueError(f"Gemm node '{node.name}' has a {b.ndim}D B operand; expected a 2D weight matrix")

        # Rust stores (out, in): that's B itself with transB=1, else B^T.
        w = (b if trans_b else b.T) * np.float32(alpha)
        output_size, input_size = w.shape

        if c_name:
            if c_name not in weights:
                raise ValueError(f"Gemm node '{node.name}' has a non-constant C (bias) operand")
            c = np.asarray(weights[c_name], dtype=np.float32)
            # C is unidirectionally broadcastable to (batch, out): a scalar,
            # (out,), (1, out) or (1, 1). Anything else (e.g. a per-batch
            # (batch, 1) column) can't be a per-output bias.
            if c.size not in (1, output_size) or (c.ndim == 2 and c.shape[-1] not in (1, output_size)):
                raise ValueError(f"Gemm node '{node.name}' has a C operand of shape {c.shape}; expected a scalar or one value per output ({output_size})")
            bias = np.broadcast_to(c.reshape(-1), (output_size,)) * np.float32(beta)
        else:
            bias = np.zeros(output_size, dtype=np.float32)

        return cls(
            input_size=int(input_size),
            output_size=int(output_size),
            weights=w.tolist(),
            bias=bias.tolist(),
        )

    @classmethod
    def linear_layer_from_onnx_matmul(cls, input_shape: tuple, weight_matrix: ndarray | None) -> Self:
        """A `MatMul` of a (batch, in) activation with a constant (in, out)
        matrix is a bias-less Dense layer (TensorFlow's `Tensordot` lowers
        to exactly this, with the bias as a separate `Add`).
        """
        if weight_matrix is None or weight_matrix.ndim != 2:
            raise ValueError("MatMul node needs a constant 2D right-hand operand to be exported as a dense layer")
        if len(input_shape) != 2:
            raise ValueError(f"MatMul node has a {len(input_shape)}D input {input_shape}; only a (batch, features) input is supported")
        weights = weight_matrix.T
        return cls(
            input_size=int(weights.shape[1]),
            output_size=int(weights.shape[0]),
            weights=weights.tolist(),
            bias=np.zeros(weights.shape[0], dtype=np.float32).tolist(),
        )
