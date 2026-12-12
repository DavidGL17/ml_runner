"""`format_version`: written by the exporter and equal to the crate's."""

import re
from pathlib import Path

import numpy as np
from helpers import ExportFn
from onnx import helper

from ml_runner_exporter.model import FORMAT_VERSION, export_model

RUST_MODEL = Path(__file__).resolve().parents[2] / "src" / "model.rs"


def test_matches_the_rust_crate() -> None:
    match = re.search(r"pub const FORMAT_VERSION: u32 = (\d+);", RUST_MODEL.read_text())
    assert match is not None, f"FORMAT_VERSION not found in {RUST_MODEL}"
    assert int(match.group(1)) == FORMAT_VERSION


def test_export_model_writes_it() -> None:
    model = export_model([], [], [])
    assert model["format_version"] == FORMAT_VERSION
    assert list(model) == ["format_version", "inputs", "outputs", "nodes"]


def test_export_onnx_writes_it(export: ExportFn) -> None:
    gemm = helper.make_node("Gemm", ["x", "W", "B"], ["y"], transB=1, name="dense")
    init = {"W": np.ones((4, 3), np.float32), "B": np.zeros(4, np.float32)}
    model = export([gemm], {"x": (1, 3)}, {"y": (1, 4)}, init)
    assert model["format_version"] == FORMAT_VERSION
