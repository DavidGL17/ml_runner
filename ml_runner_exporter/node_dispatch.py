from ml_runner_exporter.dtos import NodeContext
from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.layers.activation import (
    ActivationLayerParser,
    softmax_rust_axis,
)
from ml_runner_exporter.layers.avgpool import AvgPool2DLayerParser
from ml_runner_exporter.layers.batchnorm import BatchNormLayerParser
from ml_runner_exporter.layers.conv import Conv2DLayerParser
from ml_runner_exporter.layers.flatten import FlattenLayerParser
from ml_runner_exporter.layers.linear import LinearLayerParser
from ml_runner_exporter.layers.maxpool import MaxPool2DLayerParser
from ml_runner_exporter.layers.onnx.add import AddLayerParser
from ml_runner_exporter.layers.onnx.concat import ConcatLayerParser
from ml_runner_exporter.layers.onnx.expand import ExpandLayerParser
from ml_runner_exporter.layers.onnx.gather import (
    GatherLayerParser,
    gather_on_phantom_axis,
)
from ml_runner_exporter.layers.onnx.identity import IdentityLayerParser
from ml_runner_exporter.layers.onnx.mul import MulLayerParser
from ml_runner_exporter.layers.onnx.reshape import ReshapeLayerParser
from ml_runner_exporter.layers.onnx.shape import ShapeLayerParser
from ml_runner_exporter.layers.onnx.squeeze import (
    SqueezeLayerParser,
    register_recurrent_output,
)
from ml_runner_exporter.layers.onnx.transpose import TransposeLayerParser
from ml_runner_exporter.layers.onnx.unsqueeze import UnsqueezeLayerParser
from ml_runner_exporter.layers.rnn import (
    GRULayerParser,
    LSTMLayerParser,
    RNNLayerParser,
)
from ml_runner_exporter.utils import dims_to_tensor_shape


def _propagate_elementwise(ctx: NodeContext) -> tuple | None:
    """An elementwise op (Add, Mul, activation, Identity) on tensors tracked
    in `rust_dims` (a recurrent output or anything derived from one) keeps
    their Rust shape and phantom axes, which plain "ONNX shape minus batch"
    gets wrong. Registers the output and returns its Rust dims, or None
    when no data input is tracked.
    """
    data_inputs = [name for name in ctx.node.input if name and name not in ctx.weights]
    entries = [ctx.rust_dims.get(name) for name in data_inputs]
    tracked = [entry for entry in entries if entry is not None]
    if not tracked:
        return None
    first = tracked[0]
    if len(tracked) != len(entries) or any(e["shape"] != first["shape"] or e["phantom_axes"] != first["phantom_axes"] for e in tracked):
        raise ValueError(f"{ctx.node.op_type} node '{ctx.node.name}': inputs have different runtime shapes")
    ctx.rust_dims[ctx.node.output[0]] = {"shape": first["shape"], "phantom_axes": set(first["phantom_axes"])}
    return first["shape"]


def _handle_add(ctx: NodeContext) -> LayerParser:
    output_shape = ctx.tensor_shapes.get(ctx.node.output[0], ())
    layer = AddLayerParser.add_layer_from_onnx(ctx.node_weights, output_shape)
    rust_shape = _propagate_elementwise(ctx)
    if rust_shape is not None:
        layer.shape = dims_to_tensor_shape(rust_shape)
    return layer


def _handle_mul(ctx: NodeContext) -> LayerParser:
    output_shape = ctx.tensor_shapes.get(ctx.node.output[0], ())
    layer = MulLayerParser.mul_layer_from_onnx(ctx.node_weights, output_shape)
    rust_shape = _propagate_elementwise(ctx)
    if rust_shape is not None:
        layer.shape = dims_to_tensor_shape(rust_shape)
    return layer


def _handle_concat(ctx: NodeContext) -> LayerParser:
    return ConcatLayerParser.concat_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _handle_expand(ctx: NodeContext) -> LayerParser:
    return ExpandLayerParser.expand_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.weights)


def _handle_transpose(ctx: NodeContext) -> LayerParser:
    return TransposeLayerParser.transpose_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _handle_squeeze(ctx: NodeContext) -> LayerParser:
    return SqueezeLayerParser.squeeze_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.weights, ctx.rust_dims)


def _handle_unsqueeze(ctx: NodeContext) -> LayerParser:
    return UnsqueezeLayerParser.unsqueeze_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _handle_shape(ctx: NodeContext) -> LayerParser:
    return ShapeLayerParser.shape_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _handle_gather(ctx: NodeContext) -> LayerParser:
    identity = gather_on_phantom_axis(ctx.node, ctx.weights, ctx.rust_dims)
    if identity is not None:
        return identity
    return GatherLayerParser.gather_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.weights, ctx.rust_dims)


def _handle_gemm(ctx: NodeContext) -> LayerParser:
    return LinearLayerParser.linear_layer_from_onnx(ctx.node, ctx.weights)


def _handle_matmul(ctx: NodeContext) -> LayerParser:
    if ctx.node.input[0] in ctx.weights or ctx.node.input[1] not in ctx.weights:
        raise ValueError(f"MatMul node '{ctx.node.name}' must multiply an activation by a constant matrix")
    input_shape = tuple(ctx.tensor_shapes.get(ctx.node.input[0], ()))
    return LinearLayerParser.linear_layer_from_onnx_matmul(input_shape, ctx.weight_matrix)


def _handle_conv(ctx: NodeContext) -> LayerParser:
    return Conv2DLayerParser.conv2d_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.weight_matrix, ctx.bias_vector)


def _handle_batch_norm(ctx: NodeContext) -> LayerParser:
    return BatchNormLayerParser.batch_norm_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.weights, ctx.rust_dims)


def _handle_maxpool(ctx: NodeContext) -> LayerParser:
    return MaxPool2DLayerParser.maxpool_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _handle_avgpool(ctx: NodeContext) -> LayerParser:
    return AvgPool2DLayerParser.avgpool_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _handle_flatten(ctx: NodeContext) -> LayerParser:
    return FlattenLayerParser.flatten_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.weights)


def _handle_reshape(ctx: NodeContext) -> LayerParser:
    # A (N, C, H, W) -> (N, C*H*W) Reshape is how torch.onnx.export lowers
    # nn.Flatten, so keep emitting it as a Flatten layer; anything else is
    # a general reshape.
    in_rank = len(ctx.tensor_shapes.get(ctx.node.input[0], ()))
    out_rank = len(ctx.tensor_shapes.get(ctx.node.output[0], ()))
    if in_rank == 4 and out_rank == 2:
        return FlattenLayerParser.flatten_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.weights)
    return ReshapeLayerParser.reshape_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.rust_dims)


def _handle_identity(ctx: NodeContext) -> LayerParser:
    rust_shape = _propagate_elementwise(ctx)
    if rust_shape is not None:
        return IdentityLayerParser(shape=dims_to_tensor_shape(rust_shape))
    return IdentityLayerParser.identity_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _handle_activation(ctx: NodeContext) -> LayerParser:
    layer = ActivationLayerParser.activation_layer_from_onnx(ctx.node, ctx.tensor_shapes)
    if ctx.node.op_type == "Softmax":
        entry = ctx.rust_dims.get(ctx.node.input[0])
        if entry is not None:
            phantom = set(entry["phantom_axes"])
            onnx_rank = len(entry["shape"]) + len(phantom)
        else:
            phantom = {0}  # just the batch axis
            onnx_rank = len(ctx.tensor_shapes.get(ctx.node.input[0], ()))
        layer.axis = softmax_rust_axis(ctx.node, onnx_rank, phantom, ctx.opset)
    rust_shape = _propagate_elementwise(ctx)
    if rust_shape is not None:
        layer.shape = dims_to_tensor_shape(rust_shape)
    return layer


def _handle_rnn(ctx: NodeContext) -> LayerParser:
    layer = RNNLayerParser.rnn_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.weights)
    y, y_h = [*list(ctx.node.output), "", ""][:2]
    register_recurrent_output(ctx.rust_dims, y, "Y", (layer.seq_len, layer.hidden_size))
    register_recurrent_output(ctx.rust_dims, y_h, "Y_h", (layer.hidden_size,))
    return layer


def _handle_gru(ctx: NodeContext) -> LayerParser:
    layer = GRULayerParser.gru_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.weights)
    y, y_h = [*list(ctx.node.output), "", ""][:2]
    register_recurrent_output(ctx.rust_dims, y, "Y", (layer.seq_len, layer.hidden_size))
    register_recurrent_output(ctx.rust_dims, y_h, "Y_h", (layer.hidden_size,))
    return layer


def _handle_lstm(ctx: NodeContext) -> LayerParser:
    layer = LSTMLayerParser.lstm_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.weights)
    y, y_h, y_c = [*list(ctx.node.output), "", "", ""][:3]
    register_recurrent_output(ctx.rust_dims, y, "Y", (layer.seq_len, layer.hidden_size))
    register_recurrent_output(ctx.rust_dims, y_h, "Y_h", (layer.hidden_size,))
    register_recurrent_output(ctx.rust_dims, y_c, "Y_c", (layer.hidden_size,))
    return layer


OP_HANDLERS = {
    "Add": _handle_add,
    "Mul": _handle_mul,
    "Concat": _handle_concat,
    "Expand": _handle_expand,
    "Transpose": _handle_transpose,
    "Unsqueeze": _handle_unsqueeze,
    "Squeeze": _handle_squeeze,
    "Shape": _handle_shape,
    "Gather": _handle_gather,
    "Gemm": _handle_gemm,
    "MatMul": _handle_matmul,
    "Conv": _handle_conv,
    "BatchNormalization": _handle_batch_norm,
    "MaxPool": _handle_maxpool,
    "AveragePool": _handle_avgpool,
    "Flatten": _handle_flatten,
    "Reshape": _handle_reshape,
    "Identity": _handle_identity,
    "Relu": _handle_activation,
    "Sigmoid": _handle_activation,
    "Tanh": _handle_activation,
    "Softmax": _handle_activation,
    "RNN": _handle_rnn,
    "GRU": _handle_gru,
    "LSTM": _handle_lstm,
}
