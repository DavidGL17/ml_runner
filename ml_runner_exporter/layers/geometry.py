"""Spatial attributes shared by Conv, MaxPool and AveragePool: kernel size,
strides, dilations, padding (including `auto_pad`) and `ceil_mode`, and how
they are written into the JSON.
"""

from dataclasses import dataclass

from onnx import NodeProto


@dataclass
class Geometry2D:
    """A 2D window's geometry, per axis: `kernel`, `strides` and `dilations`
    are `[height, width]`, `pads` is ONNX's `[top, left, bottom, right]`."""

    kernel: list[int]
    strides: list[int]
    dilations: list[int]
    pads: list[int]
    ceil_mode: bool

    def to_fields(self) -> dict:
        """The JSON fields of this geometry. The scalar `kernel_size`,
        `stride` and `padding` are always written (older crates require
        them); the per-axis `kernel_shape`, `strides` and `pads` only when
        the axes or sides differ, so models that don't need them export as
        before."""
        fields: dict = {
            "kernel_size": self.kernel[0],
            "stride": self.strides[0],
            "padding": self.pads[0] if len(set(self.pads)) == 1 else 0,
        }
        if len(set(self.kernel)) != 1:
            fields["kernel_shape"] = list(self.kernel)
        if len(set(self.strides)) != 1:
            fields["strides"] = list(self.strides)
        if len(set(self.pads)) != 1:
            fields["pads"] = list(self.pads)
        return fields


def _ints(attrs: dict, name: str, default: list[int]) -> list[int]:
    return [int(v) for v in attrs[name].ints] if name in attrs else list(default)


def parse_geometry(node: NodeProto, op_name: str, spatial: tuple, kernel: list[int] | None = None) -> Geometry2D:
    """Reads a 2D Conv/MaxPool/AveragePool node's geometry. `spatial` is the
    input's `(H, W)`; `kernel` the kernel size when the node may omit
    `kernel_shape` (Conv infers it from its weights)."""
    attrs = {a.name: a for a in node.attribute}
    if "kernel_shape" in attrs:
        kernel = _ints(attrs, "kernel_shape", [])
    if kernel is None:
        raise ValueError(f"{op_name} node {node.name} is missing required attribute 'kernel_shape'")
    strides = _ints(attrs, "strides", [1, 1])
    dilations = _ints(attrs, "dilations", [1, 1])
    for name, values in (("kernel_shape", kernel), ("strides", strides), ("dilations", dilations)):
        if len(values) != 2:
            raise ValueError(f"{op_name} node {node.name} has {name}={values}; only 2D (two spatial axes) is supported")
    pads = _resolve_pads(node, attrs, op_name, spatial, kernel, strides, dilations)
    if len(pads) != 4:
        raise ValueError(f"{op_name} node {node.name} has pads {pads}; expected [top, left, bottom, right]")
    ceil_mode = bool(attrs["ceil_mode"].i) if "ceil_mode" in attrs else False
    return Geometry2D(kernel=kernel, strides=strides, dilations=dilations, pads=pads, ceil_mode=ceil_mode)


def _resolve_pads(node: NodeProto, attrs: dict, op_name: str, spatial: tuple, kernel: list[int], strides: list[int], dilations: list[int]) -> list[int]:
    """The explicit `[top, left, bottom, right]` padding.

    `auto_pad` (used by TensorFlow exports) overrides `pads`: `VALID` means
    none, and `SAME_UPPER` / `SAME_LOWER` pad so that the output is
    `ceil(input / stride)` along each axis, putting the odd extra pixel at
    the end (UPPER) or start (LOWER).
    """
    auto_pad = attrs["auto_pad"].s.decode() if "auto_pad" in attrs else "NOTSET"
    if auto_pad in ("NOTSET", ""):
        return _ints(attrs, "pads", [0, 0, 0, 0])
    if auto_pad == "VALID":
        return [0, 0, 0, 0]
    if auto_pad not in ("SAME_UPPER", "SAME_LOWER"):
        raise ValueError(f"{op_name} node {node.name} has an unknown auto_pad={auto_pad!r}")

    begin, end = [], []
    for size, k, stride, dilation in zip(spatial, kernel, strides, dilations, strict=True):
        out = -(-size // stride)  # ceil(size / stride)
        total = max((out - 1) * stride + dilation * (k - 1) + 1 - size, 0)
        small, large = total // 2, total - total // 2
        begin.append(small if auto_pad == "SAME_UPPER" else large)
        end.append(large if auto_pad == "SAME_UPPER" else small)
    return begin + end
