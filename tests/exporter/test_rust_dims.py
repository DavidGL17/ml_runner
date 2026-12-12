"""Rust-side shape tracking (`NodeContext.rust_dims`), checked end to end
through `export_onnx` on small ONNX graphs."""

import numpy as np
from helpers import ExportFn, lstm_initializers
from onnx import helper

SEQ, FEATURES, HIDDEN, CLASSES = 5, 3, 4, 2


def dense_head(src: str) -> tuple[list, dict[str, np.ndarray]]:
    gemm = helper.make_node("Gemm", [src, "Wd", "Bd"], ["out"], transB=1, name="dense")
    return [gemm], {"Wd": np.ones((CLASSES, HIDDEN), np.float32), "Bd": np.zeros(CLASSES, np.float32)}


def by_id(model: dict) -> dict[str, dict]:
    return {node["id"]: node for node in model["nodes"]}


def test_batch_dimension_is_dropped(export: ExportFn) -> None:
    gemm = helper.make_node("Gemm", ["x", "W", "B"], ["h"], transB=1, name="dense")
    relu = helper.make_node("Relu", ["h"], ["y"], name="relu")
    init = {"W": np.ones((4, 3), np.float32), "B": np.zeros(4, np.float32)}
    model = export([gemm, relu], {"x": (1, 3)}, {"y": (1, 4)}, init)
    assert model["inputs"] == [{"name": "x", "shape": {"Flat": 3}}]
    assert model["outputs"] == [{"name": "y", "shape": {"Flat": 4}}]
    # The relu is fused into the dense layer.
    assert [(n["type"], n.get("activation")) for n in model["nodes"]] == [("dense", "relu")]


def test_gather_on_a_phantom_axis_becomes_a_dropped_identity(export: ExportFn) -> None:
    # PyTorch's `h_n[0]`: Gather index 0 on Y_h's num_directions axis, which
    # the Rust LSTM never had.
    lstm = helper.make_node("LSTM", ["x", "W", "R", "B"], ["", "Y_h"], hidden_size=HIDDEN, name="lstm")
    gather = helper.make_node("Gather", ["Y_h", "i0"], ["hn"], axis=0, name="gather")
    head, head_init = dense_head("hn")
    init = lstm_initializers(FEATURES, HIDDEN) | head_init | {"i0": np.array(0)}
    model = export([lstm, gather, *head], {"x": (SEQ, 1, FEATURES)}, {"out": (1, CLASSES)}, init)

    nodes = by_id(model)
    assert list(nodes) == ["lstm", "dense"]
    assert nodes["lstm"]["return_sequences"] is False
    assert nodes["dense"]["inputs"] == nodes["lstm"]["outputs"][:1]
    assert nodes["dense"]["input_size"] == HIDDEN
    assert model["inputs"] == [{"name": "x", "shape": {"D2": {"dim1": SEQ, "dim2": FEATURES}}}]


def test_squeeze_of_num_directions_is_dropped_and_shape_propagates(export: ExportFn) -> None:
    # Y is (seq, num_directions, batch, hidden) in ONNX but (seq, hidden) in
    # Rust. The Squeeze of num_directions is a no-op there; the relu after it
    # must carry the Rust shape (seq, hidden), and the Gather of the last
    # step along the seq axis must be renumbered into Rust axes.
    lstm = helper.make_node("LSTM", ["x", "W", "R", "B"], ["Y"], hidden_size=HIDDEN, name="lstm")
    squeeze = helper.make_node("Squeeze", ["Y", "axes"], ["ys"], name="squeeze")
    relu = helper.make_node("Relu", ["ys"], ["r"], name="relu")
    last = helper.make_node("Gather", ["r", "last"], ["h"], axis=0, name="last_step")
    head, head_init = dense_head("h")
    init = lstm_initializers(FEATURES, HIDDEN) | head_init | {"axes": np.array([1]), "last": np.array(-1)}
    model = export([lstm, squeeze, relu, last, *head], {"x": (SEQ, 1, FEATURES)}, {"out": (1, CLASSES)}, init)

    nodes = by_id(model)
    assert list(nodes) == ["lstm", "relu", "last_step", "dense"]
    assert nodes["lstm"]["return_sequences"] is True
    assert nodes["relu"]["inputs"] == ["Y"]
    assert nodes["relu"]["shape"] == {"D2": {"dim1": SEQ, "dim2": HIDDEN}}
    assert nodes["last_step"]["input_shape"] == {"D2": {"dim1": SEQ, "dim2": HIDDEN}}
    assert nodes["last_step"]["output_shape"] == {"Flat": HIDDEN}
    assert nodes["last_step"]["axis"] == 0
