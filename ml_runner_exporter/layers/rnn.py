from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy import ndarray
from onnx import NodeProto

from ml_runner_exporter.layer import LayerParser
from ml_runner_exporter.utils import float_array

_DIRECTIONS = ("forward", "reverse", "bidirectional")

# ONNX activation name (any case) -> Rust `ActivationType` id.
_ACTIVATIONS = {"sigmoid": "sigmoid", "tanh": "tanh", "relu": "relu"}


@dataclass(frozen=True)
class _OpSpec:
    """What differs between ONNX's RNN, GRU and LSTM."""

    op: str
    layer_type: str
    gates: int
    # Rust field per ONNX activation slot (RNN: [f]; GRU: [f, g]; LSTM: [f, g, h]).
    activation_fields: tuple[str, ...]
    default_activations: tuple[str, ...]
    # How many initial states the op takes (initial_h; LSTM also initial_c).
    num_states: int


_RNN = _OpSpec("RNN", "rnn", 1, ("activation_type",), ("tanh",), 1)
_GRU = _OpSpec("GRU", "gru", 3, ("recurrent_activation_type", "activation_type"), ("sigmoid", "tanh"), 1)
_LSTM = _OpSpec(
    "LSTM",
    "lstm",
    4,
    ("recurrent_activation_type", "activation_type", "cell_activation_type"),
    ("sigmoid", "tanh", "tanh"),
    2,
)


def reject_unsupported_recurrent_options(op: str, node: NodeProto, attrs: dict) -> None:
    """Options shared by ONNX's RNN, GRU and LSTM that the Rust layers don't
    implement. Ignoring them would export a layer that runs but computes
    something else, so they're rejected instead.
    """
    if "clip" in attrs:
        raise ValueError(f"{op} node {node.name} uses clip; not supported")
    if "layout" in attrs and attrs["layout"].i != 0:
        raise ValueError(f"{op} node {node.name} uses layout=1 (batch-first); only layout=0 is supported")
    # Positional input 4 is sequence_lens ("" = omitted): the Rust layers
    # always run the full sequence.
    if len(node.input) > 4 and node.input[4]:
        raise ValueError(f"{op} node {node.name} uses sequence_lens; not supported")


def _activations(spec: _OpSpec, name: str, attrs: dict, num_directions: int) -> dict[str, str]:
    """The Rust activation fields. ONNX lists one set of activations per
    direction; the Rust layers have one set, so a bidirectional layer's two
    sets must match."""
    per_dir = len(spec.activation_fields)
    if "activations" in attrs and len(attrs["activations"].strings) > 0:
        names = [a.decode().lower() for a in attrs["activations"].strings]
        if len(names) != per_dir * num_directions:
            raise ValueError(f"{spec.op} node {name} has activations {names}; expected {per_dir} per direction")
        if names[:per_dir] != names[per_dir:] and num_directions == 2:
            raise ValueError(f"{spec.op} node {name} uses different activations per direction ({names}); not supported")
        names = names[:per_dir]
    else:
        names = list(spec.default_activations)
    unsupported = [a for a in names if a not in _ACTIVATIONS]
    if unsupported:
        raise ValueError(f"{spec.op} node {name} uses unsupported activation(s) {unsupported}; supported: {sorted(_ACTIVATIONS)}")
    return {field: _ACTIVATIONS[a] for field, a in zip(spec.activation_fields, names, strict=True)}


def _state_inputs(spec: _OpSpec, name: str, inputs: list[str], weights: dict) -> list[str]:
    """The Rust node's initial-state inputs after the sequence: ONNX's
    `initial_h` (input 5) and, for LSTM, `initial_c` (input 6). A state
    computed in the graph (or a graph input) is wired through; a constant
    zero state is the Rust default and is dropped (`""`, trailing ones
    removed). The Rust layers can't hold a non-zero constant state."""
    states = []
    for label, state_name in zip(("initial_h", "initial_c")[: spec.num_states], inputs[5 : 5 + spec.num_states], strict=True):
        if state_name in weights:
            if np.any(weights[state_name] != 0):
                raise ValueError(f"{spec.op} node {name} has a non-zero constant {label}; only zero or graph-computed initial states are supported")
            state_name = ""  # noqa: PLW2901
        states.append(state_name)
    while states and not states[-1]:
        states.pop()
    return states


class RecurrentLayerParser(LayerParser):
    """ONNX's RNN, GRU and LSTM. The weights are written the way ONNX stores
    them: every gate stacked in one matrix in ONNX's gate order (GRU `z, r,
    h`; LSTM `i, o, f, c`), the directions of a bidirectional layer stacked
    in front (forward first)."""

    def __init__(
        self,
        layer_type: str,
        seq_len: int,
        input_size: int,
        hidden_size: int,
        weights_ih: ndarray,
        weights_hh: ndarray,
        bias_ih: ndarray,
        bias_hh: ndarray,
        activations: dict[str, str],
        direction: str = "forward",
        return_sequences: bool = False,  # noqa: FBT001, FBT002
        state_inputs: list[str] | None = None,
    ) -> None:
        super().__init__(layer_type)
        self.seq_len = seq_len
        self.input_size = input_size
        self.hidden_size = hidden_size
        # (num_directions, gates*hidden, input), (num_directions, gates*hidden, hidden),
        # (num_directions, gates*hidden) twice.
        self.weights_ih = weights_ih
        self.weights_hh = weights_hh
        self.bias_ih = bias_ih
        self.bias_hh = bias_hh
        self.activations = activations
        self.direction = direction
        self.return_sequences = return_sequences
        # Data-flow initial states, wired after the sequence input (see `_state_inputs`).
        self.state_inputs = state_inputs or []

    @property
    def num_directions(self) -> int:
        return 2 if self.direction == "bidirectional" else 1

    def to_dict(self) -> dict:
        return {
            "type": self.layer_type,
            "seq_len": self.seq_len,
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "weights_ih": float_array(self.weights_ih),
            "weights_hh": float_array(self.weights_hh),
            "bias_ih": float_array(self.bias_ih),
            "bias_hh": float_array(self.bias_hh),
            **self.activations,
            "direction": self.direction,
            "return_sequences": self.return_sequences,
        }

    @classmethod
    def _from_onnx(cls, spec: _OpSpec, node: NodeProto, tensor_shapes: dict, weights: dict) -> Self:
        name = node.name or spec.op
        attrs = {a.name: a for a in node.attribute}

        direction = attrs["direction"].s.decode() if "direction" in attrs else "forward"
        if direction not in _DIRECTIONS:
            raise ValueError(f"{spec.op} node {name} has an unknown direction {direction!r}")
        num_directions = 2 if direction == "bidirectional" else 1
        if "hidden_size" not in attrs:
            raise ValueError(f"{spec.op} node {name} is missing the required hidden_size attribute")
        hidden_size = attrs["hidden_size"].i
        reject_unsupported_recurrent_options(spec.op, node, attrs)
        activations = _activations(spec, name, attrs, num_directions)

        # Positional inputs: X, W, R, B, sequence_lens, initial_h, (LSTM: initial_c, P); "" = omitted.
        inputs = list(node.input) + [""] * (8 - len(node.input))
        x_name, w_name, r_name, b_name = inputs[:4]
        if w_name not in weights or r_name not in weights:
            raise ValueError(f"{spec.op} node {name} needs constant W and R weight tensors")
        w = weights[w_name]  # (num_directions, gates*hidden, input)
        r = weights[r_name]  # (num_directions, gates*hidden, hidden)
        rows = spec.gates * hidden_size
        if w.shape[0] != num_directions or w.shape[1] != rows or r.shape != (num_directions, rows, hidden_size):
            raise ValueError(f"{spec.op} node {name} has W {w.shape} / R {r.shape}, which don't match direction={direction!r}, hidden_size={hidden_size}")

        if b_name:
            if b_name not in weights:
                raise ValueError(f"{spec.op} node {name} has a non-constant bias B")
            b = weights[b_name]  # (num_directions, 2*gates*hidden): [Wb, Rb] per direction
            bias_ih, bias_hh = b[:, :rows], b[:, rows:]
        else:
            bias_ih = bias_hh = np.zeros((num_directions, rows), dtype=np.float32)

        x_shape = tensor_shapes.get(x_name)
        if x_shape is None or len(x_shape) != 3:
            raise ValueError(f"Could not determine a 3D (seq_length, batch, input_size) input shape for {spec.op} node {name}")

        # Y is the first output (every timestep's hidden state); Y_h (and
        # LSTM's Y_c) follow. ONNX leaves an output name empty ("") when it
        # isn't consumed downstream (see `_rust_output_names`).
        return_sequences = len(node.output) > 0 and node.output[0] != ""

        return cls(
            spec.layer_type,
            seq_len=x_shape[0],
            input_size=w.shape[2],
            hidden_size=hidden_size,
            weights_ih=w,
            weights_hh=r,
            bias_ih=bias_ih,
            bias_hh=bias_hh,
            activations=activations,
            direction=direction,
            return_sequences=return_sequences,
            state_inputs=_state_inputs(spec, name, inputs, weights),
        )

    @classmethod
    def rnn_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict, weights: dict) -> Self:
        return cls._from_onnx(_RNN, node, tensor_shapes, weights)

    @classmethod
    def gru_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict, weights: dict) -> Self:
        # PyTorch's nn.GRU applies the reset gate after the hidden-side linear
        # transform (ONNX's linear_before_reset=1), which is what the Rust
        # layer computes. linear_before_reset=0 is different math.
        attrs = {a.name: a for a in node.attribute}
        linear_before_reset = attrs["linear_before_reset"].i if "linear_before_reset" in attrs else 0
        if linear_before_reset != 1:
            raise ValueError(
                f"GRU node {node.name} has linear_before_reset={linear_before_reset}; only linear_before_reset=1 (PyTorch's GRU semantics) is supported"
            )
        return cls._from_onnx(_GRU, node, tensor_shapes, weights)

    @classmethod
    def lstm_layer_from_onnx(cls, node: NodeProto, tensor_shapes: dict, weights: dict) -> Self:
        name = node.name or "LSTM"
        attrs = {a.name: a for a in node.attribute}
        if "input_forget" in attrs and attrs["input_forget"].i != 0:
            raise ValueError(f"LSTM node {name} uses input_forget; not supported")
        if len(node.input) > 7 and node.input[7]:
            raise ValueError(f"LSTM node {name} uses peephole weights (P); not supported")
        return cls._from_onnx(_LSTM, node, tensor_shapes, weights)
