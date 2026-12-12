from onnx import NodeProto

from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.layers.onnx.identity import IdentityLayerParser
from ml_runner_exporter.utils import dims_to_tensor_shape


def _tracked_transpose(node: NodeProto, perm: list[int], rust_dims: dict) -> LayerParser | None:
    """A Transpose of a tensor tracked in `rust_dims` (a recurrent output or
    something derived from one), whose phantom axes (ONNX's batch and, for a
    single direction, `num_directions` axes) don't exist on the Rust side.
    Moving only those is an Identity on the Rust tensor - PyTorch transposes
    a bidirectional layer's `Y` from (seq, 2, batch, hidden) to (seq, batch,
    2, hidden) before reshaping it - and anything else becomes a Transpose
    of the real axes. Registers the output in `rust_dims` too. Returns None
    when the input isn't tracked."""
    entry = rust_dims.get(node.input[0])
    if entry is None:
        return None
    phantom = entry["phantom_axes"]
    rank = len(entry["shape"]) + len(phantom)
    perm = perm or list(reversed(range(rank)))

    def rust_axis(onnx_axis: int) -> int:
        return onnx_axis - sum(1 for p in phantom if p < onnx_axis)

    out_phantom = {i for i, src in enumerate(perm) if src in phantom}
    rust_perm = [rust_axis(src) for src in perm if src not in phantom]
    rust_out = tuple(entry["shape"][a] for a in rust_perm)
    if node.output and node.output[0]:
        rust_dims[node.output[0]] = {"shape": rust_out, "phantom_axes": out_phantom}
    if rust_perm == sorted(rust_perm):
        return IdentityLayerParser(shape=dims_to_tensor_shape(rust_out))
    return TransposeLayerParser(input_shape=dims_to_tensor_shape(entry["shape"]), perm=rust_perm)


class TransposeLayerParser(LayerParser):
    def __init__(self, input_shape: dict, perm: list[int]) -> None:
        super().__init__("transpose")
        self.input_shape = input_shape
        self.perm = perm

    def to_dict(self) -> dict:
        return {
            "type": self.layer_type,
            "input_shape": self.input_shape,
            "perm": self.perm,
        }

    @classmethod
    def transpose_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict, rust_dims: dict | None = None) -> LayerParser:
        """
        node: The ONNX node object (needed to access attributes like 'perm')
        tensor_shapes: The dictionary containing shapes of all tensors in the graph
        rust_dims: tracked Rust shapes (see `_tracked_transpose`)
        """
        perm = next((list(attr.ints) for attr in node.attribute if attr.name == "perm"), [])
        tracked = _tracked_transpose(node, perm, rust_dims if rust_dims is not None else {})
        if tracked is not None:
            return tracked

        # 1. Get the shape of the input tensor. Transpose always has exactly one input
        input_name = node.input[0]
        input_shape = dims_to_tensor_shape(tuple(tensor_shapes.get(input_name, ())[1:]))

        # 2. 'perm' (read above) is an attribute of the node, not a tensor in the graph.
        if perm and perm[0] != 0:
            raise ValueError(f"Transpose node {node.name} moves the batch axis (perm={perm}); not supported")
        adjusted_perm = [p - 1 for p in perm[1:]]

        # Note: If 'perm' is not provided in ONNX, it defaults to reversing the axes, but in most exported models, it is explicitly present.

        return cls(input_shape=input_shape, perm=adjusted_perm)
