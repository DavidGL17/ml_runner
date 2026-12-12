from ml_runner_exporter.dtos import NodeContext
from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.layers.activation import (
    ActivationLayerParser,
    softmax_rust_axis,
)
from ml_runner_exporter.layers.avgpool import AvgPool2DLayerParser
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
    entry = ctx.rust_dims.get(ctx.node.input[0])
    if entry is not None:
        return _transpose_tracked(ctx, entry)
    return TransposeLayerParser.transpose_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _transpose_tracked(ctx: NodeContext, entry: dict) -> LayerParser:
    """A Transpose of a tensor tracked in `rust_dims` (e.g. a recurrent
    output): the phantom axes don't exist on the Rust side, so only the
    order of the real axes matters. The dynamo exporter moves a GRU/LSTM
    `Y`'s num_directions axis next to batch this way (perm [0, 2, 1, 3])
    before reshaping it away, which leaves the real axes in place: that is
    emitted as an Identity."""
    phantom = entry["phantom_axes"]
    rank = len(entry["shape"]) + len(phantom)
    perm = next((list(a.ints) for a in ctx.node.attribute if a.name == "perm"), list(reversed(range(rank))))
    real_axes = [a for a in range(rank) if a not in phantom]
    rust_perm = [real_axes.index(a) for a in perm if a not in phantom]
    rust_out = tuple(entry["shape"][p] for p in rust_perm)
    ctx.rust_dims[ctx.node.output[0]] = {"shape": rust_out, "phantom_axes": {i for i, a in enumerate(perm) if a in phantom}}
    rust_in = dims_to_tensor_shape(tuple(entry["shape"]))
    if rust_perm == sorted(rust_perm):
        return IdentityLayerParser(shape=rust_in)
    return TransposeLayerParser(input_shape=rust_in, perm=rust_perm)


def _relabel_phantom_axes(rust_shape: tuple, onnx_out: tuple) -> set[int] | None:
    """When reshaping a tracked tensor to `onnx_out` only adds or removes
    size-1 phantom axes (its real axes stay as they are), the output's
    phantom axes: the size-1 axes of `onnx_out` left over once the real
    axes are matched in order. None when the reshape changes real axes, or
    leaves no phantom axis: layers that don't consult `rust_dims` read the
    leading axis as the batch, so e.g. a 1-step (1, 1, 1, hidden) `Y`
    reshaped to (1, hidden) for a Gemm has to keep the general Reshape."""
    phantom, j = set(), 0
    for i, dim in enumerate(onnx_out):
        if j < len(rust_shape) and dim == rust_shape[j]:
            j += 1
        elif dim == 1:
            phantom.add(i)
        else:
            return None
    return phantom if phantom and j == len(rust_shape) else None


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


def _handle_maxpool(ctx: NodeContext) -> LayerParser:
    return MaxPool2DLayerParser.maxpool_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _handle_avgpool(ctx: NodeContext) -> LayerParser:
    return AvgPool2DLayerParser.avgpool_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _handle_global_maxpool(ctx: NodeContext) -> LayerParser:
    return MaxPool2DLayerParser.global_maxpool_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _handle_global_avgpool(ctx: NodeContext) -> LayerParser:
    return AvgPool2DLayerParser.global_avgpool_layer_from_onnx(ctx.node, ctx.tensor_shapes)


def _handle_spatial_reduce(ctx: NodeContext) -> LayerParser:
    """`ReduceMean` / `ReduceMax` over both spatial axes of an (N, C, H, W)
    tensor, keeping them as size 1, is a global average / max pool: this is
    what the dynamo exporter writes for `AdaptiveAvgPool2d(1)` /
    `AdaptiveMaxPool2d(1)`. Other reductions aren't supported."""
    node = ctx.node
    input_shape = tuple(ctx.tensor_shapes.get(node.input[0], ()))
    attrs = {a.name: a for a in node.attribute}
    if "axes" in attrs:
        axes = list(attrs["axes"].ints)
    elif len(node.input) > 1 and node.input[1] in ctx.weights:
        axes = [int(a) for a in ctx.weights[node.input[1]].flatten()]
    else:
        axes = []
    keepdims = attrs["keepdims"].i if "keepdims" in attrs else 1
    rank = len(input_shape)
    if rank != 4 or {a + rank if a < 0 else a for a in axes} != {2, 3} or keepdims != 1:
        raise ValueError(
            f"{node.op_type} node '{node.name}' reduces axes {axes} (keepdims={keepdims}) of shape {input_shape}; "
            "only a reduction over both spatial axes of an (N, C, H, W) tensor with keepdims=1 (a global pool) is supported"
        )
    if node.op_type == "ReduceMean":
        return AvgPool2DLayerParser.global_avgpool_layer_from_onnx(node, ctx.tensor_shapes)
    return MaxPool2DLayerParser.global_maxpool_layer_from_onnx(node, ctx.tensor_shapes)


def _handle_flatten(ctx: NodeContext) -> LayerParser:
    return FlattenLayerParser.flatten_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.weights)


def _handle_reshape(ctx: NodeContext) -> LayerParser:
    # A Reshape of a tracked tensor (e.g. a recurrent output) that only
    # moves phantom axes, like the dynamo exporter's (seq, 1, 1, hidden) ->
    # (seq, 1, hidden) after a GRU/LSTM, is a relabel on the Rust side.
    entry = ctx.rust_dims.get(ctx.node.input[0])
    if entry is not None:
        rust_shape = tuple(entry["shape"])
        phantom = _relabel_phantom_axes(rust_shape, tuple(ctx.tensor_shapes.get(ctx.node.output[0], ())))
        if phantom is not None:
            ctx.rust_dims[ctx.node.output[0]] = {"shape": rust_shape, "phantom_axes": phantom}
            return IdentityLayerParser(shape=dims_to_tensor_shape(rust_shape))
        # Its ONNX rank says nothing about its Rust shape, so not a Flatten.
        return ReshapeLayerParser.reshape_layer_from_onnx(ctx.node, ctx.tensor_shapes, ctx.rust_dims)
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
    "MaxPool": _handle_maxpool,
    "AveragePool": _handle_avgpool,
    "GlobalMaxPool": _handle_global_maxpool,
    "GlobalAveragePool": _handle_global_avgpool,
    "ReduceMean": _handle_spatial_reduce,
    "ReduceMax": _handle_spatial_reduce,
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
