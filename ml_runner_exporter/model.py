# Version of the JSON model format this exporter writes. Bump it whenever the
# exporter starts writing something an older ml_runner crate would misread or
# silently ignore (a new layer field that changes results, a new encoding...),
# and keep it equal to `FORMAT_VERSION` in the Rust crate's `src/model.rs`.
#   1: base64 f32 weights (exporter 1.2.0, crate 1.4.0); written without the field
#   2: conv2d `pads` for asymmetric padding; first version with the field
#   3: packed GRU/LSTM weights (`weights_ih`/`weights_hh`/`bias_ih`/`bias_hh`
#      in ONNX gate order), recurrent `direction` (reverse, bidirectional),
#      initial-state inputs on RNN/LSTM; conv2d `group` for grouped /
#      depthwise convs, and the `batch_norm` layer;
#      conv2d `kernel_shape`/`strides`/`dilations`; maxpool/avgpool
#      `kernel_shape`/`strides`/`pads`/`ceil_mode`
FORMAT_VERSION = 3


def export_model(nodes: list[dict], inputs: list[dict], outputs: list[dict]) -> dict:
    """Build the JSON-serializable dict describing the whole model graph,
    matching the `Model` struct the Rust runtime deserializes via
    `Model::from_json`.

    `inputs`/`outputs` are lists of IoSpec dicts: {"name": ..., "shape": ...},
    where `shape` is already in TensorShape's serde representation (e.g.
    {"Flat": 10} or {"D3": {"dim1": 3, "dim2": 4, "dim3": 5}}).

    `nodes` are already-built graph node dicts (see `_build_nodes` in
    `onnx_exporter.py`): each has "id", "inputs", "outputs", plus whatever
    a `LayerParser.to_dict()` contributes (the "type" tag and the layer's
    own fields), matching the `Node` struct on the Rust side.
    """
    return {
        "format_version": FORMAT_VERSION,
        "inputs": inputs,
        "outputs": outputs,
        "nodes": nodes,
    }
