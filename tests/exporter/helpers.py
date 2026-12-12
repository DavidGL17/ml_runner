"""Helpers shared by the exporter tests (fixtures are in conftest.py)."""

from collections.abc import Callable

import numpy as np

# The type of the `export` fixture.
ExportFn = Callable[..., dict]


def lstm_initializers(input_size: int, hidden_size: int) -> dict[str, np.ndarray]:
    """W, R, B for a single-direction ONNX LSTM (4 gates)."""
    rng = np.random.default_rng(0)
    return {
        "W": rng.standard_normal((1, 4 * hidden_size, input_size)).astype(np.float32),
        "R": rng.standard_normal((1, 4 * hidden_size, hidden_size)).astype(np.float32),
        "B": rng.standard_normal((1, 8 * hidden_size)).astype(np.float32),
    }
