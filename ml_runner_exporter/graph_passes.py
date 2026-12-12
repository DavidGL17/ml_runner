"""Graph-level clean-ups run on the exported node list (dicts in the Rust
`Node` format), after every ONNX node has been parsed:

- `drop_noop_relabels` removes nodes that only relabel a tensor without
  changing its Rust shape (e.g. the Squeeze ONNX puts after every recurrent
  layer to drop num_directions, which the Rust layer never had), rewiring
  their readers to the original tensor.
- `fold_batch_norms` folds a `batch_norm` (an inference-mode
  BatchNormalization) into the conv or dense node producing its input, by
  scaling that node's weights and bias, so it costs nothing at run time.
- `fuse_activations` folds an elementwise activation into the dense, conv or
  Add node that produces its input, so the Rust layer applies it in place
  instead of running a separate node over a fresh copy.
"""

from collections import defaultdict

import numpy as np

# Activations that act elementwise, so they can run on a layer's output buffer
# as it is produced. Softmax normalises across elements and is never fused.
_FUSABLE_ACTIVATIONS = ("relu", "sigmoid", "tanh")
# Layers whose Rust struct has an `activation` field.
_FUSION_TARGETS = ("dense", "conv2d", "add")


def _readers(nodes: list[dict]) -> dict[str, list[int]]:
    readers: dict[str, list[int]] = defaultdict(list)
    for i, node in enumerate(nodes):
        for name in node["inputs"]:
            readers[name].append(i)
    return readers


def _is_noop_relabel(node: dict) -> bool:
    kind = node["type"]
    if kind == "identity":
        return True
    if kind in ("squeeze", "unsqueeze", "reshape"):
        return bool(node["input_shape"] == node["output_shape"])
    if kind == "flatten":
        # Flatten's `shape` is its input shape; flattening a Flat tensor is a no-op.
        return "Flat" in node["shape"]
    return False


def drop_noop_relabels(nodes: list[dict], graph_outputs: set[str]) -> list[dict]:
    """Removes relabel nodes whose Rust input and output shapes are equal,
    pointing every reader of the node's output at its input instead. A node
    producing a graph output is kept, so the model's output names don't
    change.
    """
    kept: list[dict] = []
    renamed: dict[str, str] = {}
    for node in nodes:
        node["inputs"] = [renamed.get(name, name) for name in node["inputs"]]
        output = node["outputs"][0] if len(node["outputs"]) == 1 else None
        if output and output not in graph_outputs and _is_noop_relabel(node):
            renamed[output] = node["inputs"][0]
            continue
        kept.append(node)
    return kept


# Layers a batch_norm can be folded into, and the field holding the number
# of output channels (the axis the batch_norm scales).
_BATCH_NORM_TARGETS = {"conv2d": "output_channels", "dense": "output_size"}


def fold_batch_norms(nodes: list[dict], graph_outputs: set[str]) -> list[dict]:
    """Folds each `batch_norm` into the conv2d/dense node producing its
    input, when that node has no fused activation yet (the BN applies
    before it) and the BN is the only reader of its output (which also
    isn't a graph output). `y = (W x + b) * scale + shift` becomes
    `(scale * W) x + (b * scale + shift)`, per output channel. The producer
    then writes the BN's output name directly; a BN that can't be folded
    stays as a `batch_norm` node.
    """
    producer = {name: i for i, node in enumerate(nodes) for name in node["outputs"] if name}
    readers = _readers(nodes)
    removed: set[int] = set()

    for i, node in enumerate(nodes):
        if node["type"] != "batch_norm":
            continue
        source = node["inputs"][0]
        p = producer.get(source)
        if p is None or p in removed:
            continue
        target = nodes[p]
        channels_field = _BATCH_NORM_TARGETS.get(target["type"])
        if (
            channels_field is None
            or target.get("activation") is not None
            or readers[source] != [i]
            or source in graph_outputs
            or target[channels_field] != len(node["scale"])
        ):
            continue
        scale, shift = node["scale"], node["shift"]
        channels = len(scale)
        target["weights"] = (target["weights"].reshape(channels, -1) * scale[:, None]).reshape(-1).astype(np.float32)
        target["bias"] = (target["bias"] * scale + shift).astype(np.float32)
        target["outputs"] = [node["outputs"][0] if name == source else name for name in target["outputs"]]
        producer[node["outputs"][0]] = p
        removed.add(i)

    return [node for i, node in enumerate(nodes) if i not in removed]


def fuse_activations(nodes: list[dict], graph_outputs: set[str]) -> list[dict]:
    """Folds each fusable activation into the node producing its input, when
    that node is a dense/conv/Add without an activation yet and the
    activation is the only reader of its output (which also isn't a graph
    output). The producer then writes the activation's output name directly.
    """
    producer = {name: i for i, node in enumerate(nodes) for name in node["outputs"] if name}
    readers = _readers(nodes)
    removed: set[int] = set()

    for i, node in enumerate(nodes):
        if node["type"] != "activation" or node["activation_type"] not in _FUSABLE_ACTIVATIONS:
            continue
        source = node["inputs"][0]
        p = producer.get(source)
        if p is None or p in removed:
            continue
        target = nodes[p]
        if (
            target["type"] not in _FUSION_TARGETS
            or target.get("activation") is not None
            or readers[source] != [i]
            or source in graph_outputs
        ):
            continue
        target["activation"] = node["activation_type"]
        target["outputs"] = [node["outputs"][0] if name == source else name for name in target["outputs"]]
        producer[node["outputs"][0]] = p
        removed.add(i)

    return [node for i, node in enumerate(nodes) if i not in removed]
