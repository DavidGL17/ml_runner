"""Fixtures for the exporter tests: build small ONNX graphs with
`onnx.helper` (no torch needed) and run them through `export_onnx`."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnx
import pytest
from helpers import ExportFn
from onnx import NodeProto, TensorProto, helper, numpy_helper

from ml_runner_exporter.onnx_exporter import export_onnx


def _value_info(name: str, shape: Sequence[int]) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))


@pytest.fixture
def export(tmp_path: Path) -> ExportFn:
    """Returns `export(nodes, inputs, outputs, initializers)`: builds an
    opset-17 ONNX model from `nodes`, `inputs`/`outputs` as
    `{name: shape}` and `initializers` as `{name: ndarray}`, saves it and
    returns the exporter's dict."""

    def run(
        nodes: list[NodeProto],
        inputs: dict[str, Sequence[int]],
        outputs: dict[str, Sequence[int]],
        initializers: dict[str, np.ndarray] | None = None,
    ) -> dict:
        graph = helper.make_graph(
            nodes,
            "test",
            [_value_info(name, shape) for name, shape in inputs.items()],
            [_value_info(name, shape) for name, shape in outputs.items()],
            [numpy_helper.from_array(array, name) for name, array in (initializers or {}).items()],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        path = tmp_path / "model.onnx"
        onnx.save(model, str(path))
        return export_onnx(str(path))

    return run
