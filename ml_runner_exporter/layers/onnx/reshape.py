from math import prod

from onnx import NodeProto

from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.utils import dims_to_tensor_shape


def _tracked_output(name: str, onnx_in: tuple, onnx_out: tuple, phantom: set[int]) -> tuple[tuple, set[int]]:
    """The Rust shape and phantom axes of a Reshape's output when its input
    is tracked in `rust_dims` (see squeeze.py). A phantom axis has size 1
    and sits at some offset in the row-major data (the product of the dims
    before it); an output axis of size 1 at the same offset is that phantom
    axis carried through. E.g. PyTorch reshapes a bidirectional layer's
    transposed `Y`, (seq, batch, 2, hidden) with batch phantom, into (seq,
    batch, 2*hidden): the Rust side goes from (seq, 2, hidden) to (seq,
    2*hidden)."""
    offsets = sorted(prod(onnx_in[:p]) for p in phantom)
    out_phantom = set()
    for axis, dim in enumerate(onnx_out):
        offset = prod(onnx_out[:axis])
        if dim == 1 and offset in offsets:
            offsets.remove(offset)
            out_phantom.add(axis)
    if offsets:
        raise ValueError(f"Reshape node '{name}' maps {onnx_in} -> {onnx_out}, which moves the batch axis of a recurrent output; not supported")
    rust_out = tuple(d for i, d in enumerate(onnx_out) if i not in out_phantom)
    return rust_out, out_phantom


class ReshapeLayerParser(LayerParser):
    def __init__(self, input_shape: tuple, output_shape: tuple) -> None:
        super().__init__("reshape")
        self.input_shape = input_shape
        self.output_shape = output_shape

    def to_dict(self) -> dict:
        return {
            "type": self.layer_type,
            "input_shape": dims_to_tensor_shape(self.input_shape),
            "output_shape": dims_to_tensor_shape(self.output_shape),
        }

    @classmethod
    def reshape_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict, rust_dims: dict) -> "ReshapeLayerParser":
        """A general row-major reshape. Like UnsqueezeLayerParser, the target
        shape is read from ONNX's own shape inference rather than the
        `shape` input (which may contain -1/0 placeholders).

        Only reshapes that keep the leading batch dimension in place are
        supported, since the batch dim is dropped on the Rust side. When an
        upstream recurrent layer registered the input in `rust_dims` (see
        squeeze.py), both shapes come from there instead (`_tracked_output`).
        """
        name = node.name or "Reshape"
        onnx_in = tuple(tensor_shapes.get(node.input[0], ()))
        onnx_out = tuple(tensor_shapes.get(node.output[0], ()))
        entry = rust_dims.get(node.input[0])
        if entry is not None:
            rust_out, out_phantom = _tracked_output(name, onnx_in, onnx_out, entry["phantom_axes"])
            rust_dims[node.output[0]] = {"shape": rust_out, "phantom_axes": out_phantom}
            return cls(tuple(entry["shape"]), rust_out)
        if len(onnx_in) < 2 or len(onnx_out) < 2:
            raise ValueError(f"Reshape node '{name}' maps {onnx_in} -> {onnx_out}; both sides need a leading batch dim")
        if onnx_in[0] != onnx_out[0]:
            raise ValueError(f"Reshape node '{name}' maps {onnx_in} -> {onnx_out}; reshapes that move the batch dim aren't supported")

        return cls(onnx_in[1:], onnx_out[1:])
