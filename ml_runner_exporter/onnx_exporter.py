import copy
import sys

import numpy as np
import onnx
from onnx import (
    GraphProto,
    ModelProto,
    NodeProto,
    helper,
    numpy_helper,
    shape_inference,
)

from ml_runner_exporter.dtos import NodeContext
from ml_runner_exporter.graph_passes import (
    drop_noop_relabels,
    fold_batch_norms,
    fuse_activations,
)
from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.layers.geometry import parse_geometry
from ml_runner_exporter.layers.rnn import RecurrentLayerParser
from ml_runner_exporter.model import export_model
from ml_runner_exporter.node_dispatch import OP_HANDLERS
from ml_runner_exporter.utils import (
    dims_to_tensor_shape,
    encode_float_arrays,
)

_RECURRENT_OPS = ("RNN", "GRU", "LSTM")


_POOL_OPS = ("MaxPool", "AveragePool")


def _dims(value_info: onnx.ValueInfoProto) -> tuple:
    return tuple(d.dim_value for d in value_info.type.tensor_type.shape.dim)


def _floor_mode_end_pad(in_len: int, k: int, stride: int, pad_begin: int, pad_end: int) -> int:
    """A trailing pad that gives a floor-mode pool the output length of a
    ceil-mode one, sized as PyTorch and ONNX Runtime do: a last window that
    would start in the trailing padding is dropped."""
    out = -(-(in_len + pad_begin + pad_end - k) // stride) + 1
    if (out - 1) * stride >= in_len + pad_begin:
        out -= 1
    # Floor mode gives `out` for any end pad in [lowest, lowest + stride).
    return max((out - 1) * stride + k - in_len - pad_begin, 0)


def _infer_shapes(model: ModelProto) -> ModelProto:
    """ONNX shape inference, except that ceil-mode pools get the output size
    PyTorch and ONNX Runtime give them. Before opset 22, ONNX's inference
    keeps a last window that starts in the trailing padding, so it can
    declare one more row or column than the model really produces.

    Shapes are inferred on a copy where each ceil-mode pool (in graph
    order, once its input shape is known) is replaced by a floor-mode pool
    with the same output size; the resulting shapes are then attached to
    the original model, whose nodes are left as they are.
    """
    ceil_pools = [
        i
        for i, node in enumerate(model.graph.node)
        if node.op_type in _POOL_OPS and any(a.name == "ceil_mode" and a.i for a in node.attribute)
    ]
    if not ceil_pools:
        return shape_inference.infer_shapes(model)

    probe = copy.deepcopy(model)
    probe.graph.ClearField("value_info")
    for out in probe.graph.output:
        out.type.tensor_type.ClearField("shape")
    for i in ceil_pools:
        inferred = shape_inference.infer_shapes(probe)
        shapes = {v.name: _dims(v) for v in [*inferred.graph.input, *inferred.graph.value_info]}
        node = probe.graph.node[i]
        in_shape = shapes.get(node.input[0])
        if in_shape is None or len(in_shape) != 4:
            continue  # the pool's parser reports it
        geometry = parse_geometry(node, node.op_type, in_shape[2:])
        top, left, bottom, right = geometry.pads
        bottom = _floor_mode_end_pad(in_shape[2], geometry.kernel[0], geometry.strides[0], top, bottom)
        right = _floor_mode_end_pad(in_shape[3], geometry.kernel[1], geometry.strides[1], left, right)
        kept = [a for a in node.attribute if a.name not in ("ceil_mode", "pads", "auto_pad")]
        node.ClearField("attribute")
        node.attribute.extend([*kept, helper.make_attribute("pads", [top, left, bottom, right])])
    inferred = shape_inference.infer_shapes(probe)

    result = copy.deepcopy(model)
    result.graph.ClearField("value_info")
    result.graph.value_info.extend(inferred.graph.value_info)
    for out, inferred_out in zip(result.graph.output, inferred.graph.output, strict=True):
        out.type.CopyFrom(inferred_out.type)
    return result


def _compute_io_specs(graph: GraphProto) -> tuple[list[dict], list[dict]]:
    """Builds the model's IoSpec lists ({"name": ..., "shape": ...}),
    reusing the ONNX graph's own input/output tensor names - these are
    exactly the names `_build_nodes` uses for node wiring too, so a node
    consuming a graph input or producing a graph output lines up
    automatically without any extra bookkeeping.

    Whether a tensor uses the recurrent layout is decided per tensor, not
    per graph: a graph input is (seq_len, batch, features) only if an
    RNN/GRU/LSTM node reads it directly, and a graph output is a recurrent
    Y / Y_h only if such a node produces it. A graph input that is a
    recurrent node's initial state, (num_directions, batch, hidden), loses
    its batch axis (the second one). Anything else (e.g. the (batch,
    classes) output of a classifier head sitting after the LSTM) just has
    its leading batch dimension dropped. `export_onnx` later replaces an
    output's shape with the one tracked in `rust_dims`, when there is one.
    """
    recurrent_nodes = [n for n in graph.node if n.op_type in _RECURRENT_OPS]
    recurrent_inputs = {n.input[0] for n in recurrent_nodes}
    # initial_h (input 5) and LSTM's initial_c (input 6): (num_directions, batch, hidden)
    recurrent_states = {name for n in recurrent_nodes for name in n.input[5:7] if name}
    recurrent_outputs = {name for n in recurrent_nodes for name in n.output if name}

    inputs = []
    for inp in graph.input:
        shape = tuple(d.dim_value for d in inp.type.tensor_type.shape.dim)
        if inp.name in recurrent_inputs:
            seq_len, _batch, features = shape
            tensor_shape = dims_to_tensor_shape((seq_len, features))
        elif inp.name in recurrent_states:
            num_directions, _batch, hidden = shape
            tensor_shape = dims_to_tensor_shape((num_directions, hidden))
        else:
            tensor_shape = dims_to_tensor_shape(tuple(shape[1:]))
        inputs.append({"name": inp.name, "shape": tensor_shape})

    outputs = []
    for out in graph.output:
        shape = tuple(d.dim_value for d in out.type.tensor_type.shape.dim)
        if out.name in recurrent_outputs:
            if len(shape) == 4:
                # Y: (seq_len, num_directions, batch, hidden) -> return_sequences=True
                seq_len, _num_directions, _batch, hidden = shape
                tensor_shape = dims_to_tensor_shape((seq_len, hidden))
            else:
                # Y_h: (num_directions, batch, hidden) -> final hidden state only
                _num_directions, _batch, hidden = shape
                tensor_shape = dims_to_tensor_shape((hidden,))
        else:
            tensor_shape = dims_to_tensor_shape(tuple(shape[1:]) if len(shape) > 1 else shape)
        outputs.append({"name": out.name, "shape": tensor_shape})

    return inputs, outputs


def _prune_unused_outputs(graph: GraphProto, skip_node_names: set[str]) -> None:
    """Blanks out (`""`) every output of a multi-output node that nothing
    reads - no other emitted node consumes it and it isn't a graph output.

    ONNX represents an omitted optional output as an empty-string
    placeholder, but not every exporter does that: PyTorch's legacy
    TorchScript exporter names all of an LSTM's `Y`, `Y_h` and `Y_c` even
    when only one is used downstream. Normalizing them here means both the
    layer parsers (which decide e.g. `return_sequences` from which of
    `Y`/`Y_h` is present) and `_build_node` see only the outputs that are
    actually wired up.
    """

    def is_skipped(i: int, node: NodeProto) -> bool:
        return (node.name or f"node_{i}") in skip_node_names

    used = {out.name for out in graph.output}
    for i, node in enumerate(graph.node):
        if not is_skipped(i, node):
            used.update(name for name in node.input if name)

    for i, node in enumerate(graph.node):
        if is_skipped(i, node) or len(node.output) < 2:
            continue
        for j, name in enumerate(node.output):
            if name and name not in used:
                node.output[j] = ""


def _resolve_constant_nodes(graph: GraphProto, weights: dict, tensor_shapes: dict) -> set[str]:
    """A `Constant` node bakes a literal tensor value directly into the
    node itself (via a `value`-style attribute) instead of referencing a
    graph-level initializer. Tracing exporters emit these liberally for
    anything from a folded scalar to an entire computed tensor - e.g. a
    shape-manipulation constant feeding `Reshape`/`Gather`, or a scalar
    operand of an `Add`/`Mul`.

    Like a constant-wrapping `Identity` (see `_resolve_constant_identities`),
    a `Constant` node has no Rust-side `Layer` equivalent: it's not
    forward-pass computation, just a literal value. This decodes each
    node's value into an ndarray, registers it in `weights`/`tensor_shapes`
    under the node's output name exactly like a real initializer, and
    returns the node names to drop from the emitted graph.
    """
    skip_node_names = set()
    for i, node in enumerate(graph.node):
        if node.op_type != "Constant":
            continue

        attrs = {a.name: a for a in node.attribute}
        if "value" in attrs:
            array = numpy_helper.to_array(attrs["value"].t)
        elif "value_float" in attrs:
            array = np.array(attrs["value_float"].f, dtype=np.float32)
        elif "value_floats" in attrs:
            array = np.array(list(attrs["value_floats"].floats), dtype=np.float32)
        elif "value_int" in attrs:
            array = np.array(attrs["value_int"].i, dtype=np.int64)
        elif "value_ints" in attrs:
            array = np.array(list(attrs["value_ints"].ints), dtype=np.int64)
        else:
            raise ValueError(
                f"Constant node '{node.name or i}' uses an unsupported attribute variant "
                f"{sorted(attrs)}; only 'value'/'value_float(s)'/'value_int(s)' are supported"
            )

        dst = node.output[0]
        weights[dst] = array
        tensor_shapes[dst] = array.shape
        skip_node_names.add(node.name or f"node_{i}")

    return skip_node_names


def _resolve_constant_identities(graph: GraphProto, weights: dict, tensor_shapes: dict) -> set[str]:
    """Some exporters (notably PyTorch's legacy TorchScript-based ONNX
    exporter) emit `Identity` nodes that just re-wrap a constant/parameter
    under a new name - e.g. a frozen BatchNorm buffer folded during
    tracing - rather than passing an actual activation tensor through.

    Such a node has no Rust-side equivalent: it isn't real forward-pass
    computation, just a rename of something that's already in `weights`.
    Treating it like a genuine data-flow `Identity` (as `IdentityLayerParser`
    does) breaks, because a raw parameter's shape has no batch dimension
    to drop in the first place - e.g. a `(64,)` BatchNorm scale, not a
    `(N, 64, H, W)` activation.

    This registers each such alias back into `weights` (and `tensor_shapes`,
    when known) so any downstream node reading the alias is treated exactly
    like it read the original initializer, and returns the set of node
    names that should be dropped from the emitted graph entirely, since
    they don't correspond to any runtime `Layer`.
    """
    skip_node_names = set()
    for i, node in enumerate(graph.node):
        if node.op_type != "Identity":
            continue
        src = node.input[0]
        if src not in weights:
            continue  # a genuine data-flow Identity - let IdentityLayerParser handle it

        dst = node.output[0]
        weights[dst] = weights[src]
        if src in tensor_shapes:
            tensor_shapes[dst] = tensor_shapes[src]
        skip_node_names.add(node.name or f"node_{i}")

    return skip_node_names


def _resolve_unsqueeze_axes(node: NodeProto, weights: dict) -> list[int]:
    """`axes` is an attribute on opset < 13, or a second (constant) input
    tensor on opset >= 13 - handle either, matching how the rest of this
    exporter already reads dual-representation ONNX attributes (see e.g.
    Conv2DLayerParser's kernel_shape/strides/pads).
    """
    for attr in node.attribute:
        if attr.name == "axes":
            return list(attr.ints)
    if len(node.input) > 1 and node.input[1] in weights:
        return [int(a) for a in weights[node.input[1]].flatten()]
    raise ValueError(f"Unsqueeze node '{node.name}' has no constant 'axes' to fold")


def _resolve_constant_unsqueezes(graph: GraphProto, weights: dict, tensor_shapes: dict) -> set[str]:
    """Same idea as `_resolve_constant_identities`: some exporters wrap a
    constant/parameter in an `Unsqueeze` - e.g. reshaping a frozen
    buffer's rank to line up with a downstream op, or the classic
    `Shape -> Gather -> Unsqueeze -> Concat -> Reshape` dynamic-shape
    chain once the gathered value happens to be statically known - rather
    than only ever applying it to a genuine activation.

    Unsqueezing an already-known constant is a compile-time reshape, not
    real forward-pass computation, so it's resolved here (via
    `np.expand_dims`) into `weights`/`tensor_shapes` under the node's
    output name, and the node is dropped from the emitted graph - same as
    the other constant-folding passes.
    """
    skip_node_names = set()
    for i, node in enumerate(graph.node):
        if node.op_type != "Unsqueeze":
            continue
        src = node.input[0]
        if src not in weights:
            continue  # a genuine data-flow Unsqueeze - let UnsqueezeLayerParser handle it

        array = weights[src]
        for axis in sorted(_resolve_unsqueeze_axes(node, weights)):
            array = np.expand_dims(array, axis=axis)

        dst = node.output[0]
        weights[dst] = array
        tensor_shapes[dst] = array.shape
        skip_node_names.add(node.name or f"node_{i}")

    return skip_node_names


def _resolve_constant_concats(graph: GraphProto, weights: dict, tensor_shapes: dict) -> set[str]:
    """Same idea as the other constant-folding passes: if every real input
    to a `Concat` node is already a known constant - e.g. assembling a
    literal shape/config vector from several `Constant`-folded pieces, the
    tail end of a `Shape -> Gather -> Unsqueeze -> Concat -> Reshape`
    dynamic-shape chain when nothing in it actually turned out to be
    dynamic - joining them is a compile-time operation, not real
    forward-pass computation.

    This folds such a node (via `np.concatenate`) into `weights`/
    `tensor_shapes` under its output name and returns the node names to
    drop from the emitted graph. A `Concat` with even one genuine
    data-flow input (e.g. real channel-wise feature map concatenation) is
    left alone for `ConcatLayerParser` to handle.
    """
    skip_node_names = set()
    for i, node in enumerate(graph.node):
        if node.op_type != "Concat":
            continue
        if not all(name in weights for name in node.input):
            continue  # at least one genuine data-flow input - a real Concat

        axis = next((attr.i for attr in node.attribute if attr.name == "axis"), None)
        if axis is None:
            raise ValueError(f"Concat node '{node.name}' is missing the required 'axis' attribute")

        array = np.concatenate([weights[name] for name in node.input], axis=axis)

        dst = node.output[0]
        weights[dst] = array
        tensor_shapes[dst] = array.shape
        skip_node_names.add(node.name or f"node_{i}")

    return skip_node_names


def _resolve_constant_shapes(graph: GraphProto, weights: dict, tensor_shapes: dict) -> set[str]:
    """`Shape` of a tensor whose dims are statically known is a compile-time constant."""
    skip_node_names = set()
    for i, node in enumerate(graph.node):
        if node.op_type != "Shape":
            continue
        dims = tensor_shapes.get(node.input[0])
        if dims is None or any(d <= 0 for d in dims):
            continue  # unknown/dynamic dim - leave for ShapeLayerParser
        attrs = {a.name: a for a in node.attribute}
        start = attrs["start"].i if "start" in attrs else 0
        end = attrs["end"].i if "end" in attrs else len(dims)

        array = np.array(dims[start:end], dtype=np.int64)
        dst = node.output[0]
        weights[dst] = array
        tensor_shapes[dst] = array.shape
        skip_node_names.add(node.name or f"node_{i}")
    return skip_node_names


def _resolve_constant_gathers(graph: GraphProto, weights: dict, tensor_shapes: dict) -> set[str]:
    skip_node_names = set()
    for i, node in enumerate(graph.node):
        if node.op_type != "Gather":
            continue
        data, indices = node.input[0], node.input[1]
        if data not in weights or indices not in weights:
            continue
        axis = next((a.i for a in node.attribute if a.name == "axis"), 0)
        array = np.take(weights[data], weights[indices].astype(np.int64), axis=axis)

        dst = node.output[0]
        weights[dst] = array
        tensor_shapes[dst] = array.shape
        skip_node_names.add(node.name or f"node_{i}")
    return skip_node_names


def _resolve_constant_expands(graph: GraphProto, weights: dict, tensor_shapes: dict) -> set[str]:
    skip_node_names = set()
    for i, node in enumerate(graph.node):
        if node.op_type != "Expand":
            continue
        src, shape_name = node.input[0], node.input[1]
        if src not in weights or shape_name not in weights:
            continue
        target = tuple(int(d) for d in weights[shape_name].flatten())
        out_shape = np.broadcast_shapes(weights[src].shape, target)
        array = np.broadcast_to(weights[src], out_shape).copy()

        dst = node.output[0]
        weights[dst] = array
        tensor_shapes[dst] = array.shape
        skip_node_names.add(node.name or f"node_{i}")
    return skip_node_names


def _resolve_constant_slices(graph: GraphProto, weights: dict, tensor_shapes: dict) -> set[str]:
    """A `Slice` of a constant is a compile-time operation. The dynamo
    exporter slices a multi-layer GRU/LSTM's stacked weight matrices into
    per-gate blocks (and concatenates them back in ONNX's gate order) right
    in the graph."""
    skip_node_names = set()
    for i, node in enumerate(graph.node):
        if node.op_type != "Slice" or node.input[0] not in weights:
            continue
        attrs = {a.name: a for a in node.attribute}
        if "starts" in attrs:  # opset < 10: attributes
            starts, ends = list(attrs["starts"].ints), list(attrs["ends"].ints)
            axes = list(attrs["axes"].ints) if "axes" in attrs else list(range(len(starts)))
            steps = [1] * len(starts)
        else:
            params = [*node.input[1:], "", ""][:4]
            if not all(name in weights for name in params[:2]) or any(name and name not in weights for name in params[2:]):
                continue
            starts, ends = (weights[name].astype(np.int64).flatten().tolist() for name in params[:2])
            axes = weights[params[2]].astype(np.int64).flatten().tolist() if params[2] else list(range(len(starts)))
            steps = weights[params[3]].astype(np.int64).flatten().tolist() if params[3] else [1] * len(starts)

        array = weights[node.input[0]]
        index = [slice(None)] * array.ndim
        for start, end, axis, step in zip(starts, ends, axes, steps, strict=True):
            index[axis] = slice(start, end, step)
        array = array[tuple(index)]

        dst = node.output[0]
        weights[dst] = array
        tensor_shapes[dst] = array.shape
        skip_node_names.add(node.name or f"node_{i}")
    return skip_node_names


def _data_tensor_names(node: NodeProto, weights: dict) -> list[str]:
    """The subset of `node.input` that are actual data-flow tensors (an
    upstream node's output, or a graph input) rather than a weight/bias
    initializer that's already been folded into the parsed `LayerParser`
    (e.g. Gemm's W/B, Conv's weight/bias, RNN/GRU's W/R/B).
    """
    return [name for name in node.input if name and name not in weights]


def _data_output_names(node: NodeProto) -> list[str]:
    """The subset of `node.output` that are real produced tensors. ONNX
    represents an unused *optional* output (e.g. RNN/GRU's `Y` when only
    the final hidden state `Y_h` is consumed downstream) as an empty
    string placeholder occupying that position, rather than omitting the
    slot - so a plain `len(node.output)` overcounts for those ops.
    """
    return [name for name in node.output if name]


_MULTI_INPUT_LAYERS = ("add", "concat", "mul")
_RECURRENT_LAYERS = ("rnn", "gru", "lstm")


def _max_data_inputs(layer: LayerParser) -> int:
    """Mirrors `max_inputs` in the Rust `model.rs` (recurrent layers are
    wired by `_rust_input_names` instead)."""
    if layer.layer_type in _MULTI_INPUT_LAYERS:
        return sys.maxsize
    return 1


def _rust_input_names(node: NodeProto, layer: LayerParser, weights: dict) -> list[str]:
    """The Rust node's `inputs`, by position. A recurrent layer reads its
    sequence, then its data-flow initial states (`initial_h`, then LSTM's
    `initial_c`, with `""` for an omitted one; see `RecurrentLayerParser`).
    Every other layer reads its data-flow inputs, constants having been
    folded into the layer."""
    if isinstance(layer, RecurrentLayerParser):
        if node.input[0] in weights:
            raise ValueError(f"{node.op_type} node '{node.name}' runs over a constant sequence; not supported")
        return [node.input[0], *layer.state_inputs]
    return _data_tensor_names(node, weights)


def _rust_output_names(node: NodeProto, layer: LayerParser) -> list[str]:
    """The Rust node's `outputs`, by position. Most layers have exactly one
    output. A recurrent layer has its primary output first (`Y` if
    `return_sequences`, else the final hidden state), then the final hidden
    state `h_n`, then (LSTM only) the final cell state `c_n` - ONNX's
    `[Y, Y_h, Y_c]`, except that without `Y`, `Y_h` moves into the primary
    slot. Unused slots stay `""` and trailing ones are dropped.
    """
    if layer.layer_type not in _RECURRENT_LAYERS:
        return _data_output_names(node)
    y, y_h, y_c = [*node.output, "", "", ""][:3]
    names = [y, y_h, y_c] if y else [y_h, "", y_c]
    while names and not names[-1]:
        names.pop()
    return names


def _build_node(node: NodeProto, layer: LayerParser, weights: dict, index: int) -> dict:
    """Wraps a parsed `LayerParser` with the graph-wiring fields (`id`,
    `inputs`, `outputs`) the Rust `Node` struct expects.

    Every `Layer` variant on the Rust side is single-input except `add`,
    `mul` and `concat` (which can combine several real tensors, e.g. a
    residual connection `x + shortcut(x)`) and the recurrent layers (whose
    optional extra inputs are initial states, see `_rust_input_names`), and
    single-output except the
    recurrent layers (see `_rust_output_names`). Anything else with more
    than one real data input or output still raises, the same restriction
    `Model::validate_shapes` enforces at load time.
    """
    node_id = node.name or f"node_{index}"
    data_inputs = _rust_input_names(node, layer, weights)
    if layer.layer_type not in _RECURRENT_LAYERS and not 1 <= len(data_inputs) <= _max_data_inputs(layer):
        raise ValueError(
            f"Node '{node_id}' ({node.op_type}) has {len(data_inputs)} data inputs; "
            "only single-input layers (or a multi-input Add/Mul/Concat, or a recurrent layer with initial states) "
            "are supported by the Rust runtime so far"
        )

    outputs = _rust_output_names(node, layer)
    if layer.layer_type not in _RECURRENT_LAYERS and len(outputs) != 1:
        raise ValueError(
            f"Node '{node_id}' ({node.op_type}) has {len(outputs)} outputs; "
            "only RNN/GRU/LSTM layers can have several outputs in the Rust runtime so far"
        )

    return {
        "id": node_id,
        "inputs": data_inputs,
        "outputs": outputs,
        **layer.to_dict(),
    }


def _parse_node(node: NodeProto, tensor_shapes: dict, weights: dict, rust_dims: dict, opset: int) -> LayerParser:
    node_weights = [weights[inp] for inp in node.input if inp in weights]
    weight_matrix = node_weights[0] if node_weights else None
    bias_vector = node_weights[1] if len(node_weights) > 1 else None

    handler = OP_HANDLERS.get(node.op_type)
    if handler is None:
        raise ValueError(f"Unsupported layer type: {node.op_type}")

    ctx = NodeContext(
        node=node,
        tensor_shapes=tensor_shapes,
        weights=weights,
        node_weights=node_weights,
        weight_matrix=weight_matrix,
        bias_vector=bias_vector,
        rust_dims=rust_dims,
        opset=opset,
    )
    return handler(ctx)


def export_onnx(model_path: str) -> dict:
    """Exports an ONNX model to the ml_runner JSON format. Float arrays
    (weights, biases, constants) are written as base64 strings of their
    little-endian f32 bytes. The result records `format_version`
    (`FORMAT_VERSION`): a crate that only knows an older format version
    rejects the model (crate 1.4.0 predates this check)."""
    model = onnx.load(model_path)
    model = _infer_shapes(model)  # This populates graph.value_info
    onnx.checker.check_model(model)
    graph = model.graph

    tensor_shapes = {}
    for init in graph.initializer:
        tensor_shapes[init.name] = numpy_helper.to_array(init).shape
    for inp in graph.input:
        tensor_shapes[inp.name] = tuple(d.dim_value for d in inp.type.tensor_type.shape.dim)
    for info in graph.value_info:
        tensor_shapes[info.name] = tuple(d.dim_value for d in info.type.tensor_type.shape.dim)
    for out in graph.output:
        tensor_shapes[out.name] = tuple(d.dim_value for d in out.type.tensor_type.shape.dim)

    weights = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    inputs, outputs = _compute_io_specs(graph)

    skip_node_names: set[str] = set()
    passes = (
        _resolve_constant_nodes,
        _resolve_constant_identities,
        _resolve_constant_shapes,
        _resolve_constant_gathers,
        _resolve_constant_unsqueezes,
        _resolve_constant_concats,
        _resolve_constant_expands,
        _resolve_constant_slices,
    )
    while True:
        before = len(skip_node_names)
        for fold in passes:
            skip_node_names |= fold(graph, weights, tensor_shapes)
        if len(skip_node_names) == before:
            break

    _prune_unused_outputs(graph, skip_node_names)

    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 1)
    rust_dims: dict = {}
    nodes = [
        _build_node(node, _parse_node(node, tensor_shapes, weights, rust_dims, opset), weights, i)
        for i, node in enumerate(graph.node)
        if (node.name or f"node_{i}") not in skip_node_names
    ]

    # A graph output descended from a recurrent output (e.g. its Y after a
    # Squeeze) has a Rust shape that "ONNX shape minus batch" gets wrong.
    for out in outputs:
        entry = rust_dims.get(out["name"])
        if entry is not None:
            out["shape"] = dims_to_tensor_shape(tuple(entry["shape"]))

    graph_outputs = {out["name"] for out in outputs}
    nodes = drop_noop_relabels(nodes, graph_outputs)
    nodes = fold_batch_norms(nodes, graph_outputs)
    nodes = fuse_activations(nodes, graph_outputs)

    nodes = [encode_float_arrays(node) for node in nodes]

    return export_model(nodes, inputs, outputs)
