import base64
from typing import Any

import numpy as np
from numpy import ndarray


def float_array(values: Any) -> ndarray:
    """A layer's float array (weights, bias, constants) as a flat float32
    ndarray, row-major. `to_dict` returns these; `encode_float_arrays` turns
    them into JSON at the end of the export."""
    return np.asarray(values, dtype=np.float32).reshape(-1)


def encode_float_arrays(value: Any) -> Any:
    """Recursively replaces every float32 ndarray in a node dict (or list of
    them) with its JSON form: the standard base64 encoding of its
    little-endian f32 bytes, which is what the Rust runtime's
    `src/weights.rs` decodes (it doesn't accept number lists)."""
    if isinstance(value, ndarray):
        return base64.b64encode(value.astype("<f4").tobytes()).decode("ascii")
    if isinstance(value, dict):
        return {k: encode_float_arrays(v) for k, v in value.items()}
    if isinstance(value, list):
        return [encode_float_arrays(v) for v in value]
    return value


def dims_to_tensor_shape(dims: tuple) -> dict:
    """Convert a (already batch-stripped) dims tuple into TensorShape's serde JSON representation.

    A single dim becomes {"Flat": n}; two dims (e.g. seq_len, features) become
    {"D2": {"dim1": .., "dim2": ..}}; three dims (e.g. C, H, W) become
    {"D3": {"dim1": .., "dim2": .., "dim3": ..}}.
    """
    if len(dims) == 1:
        return {"Flat": dims[0]}
    if len(dims) == 2:
        dim1, dim2 = dims
        return {"D2": {"dim1": dim1, "dim2": dim2}}
    if len(dims) == 3:
        dim1, dim2, dim3 = dims
        return {"D3": {"dim1": dim1, "dim2": dim2, "dim3": dim3}}
    m = f"Unsupported shape {dims}: expected 1, 2, or 3 dims (Flat, D2, or D3) after dropping the leading dimension(s)"
    raise ValueError(m)
