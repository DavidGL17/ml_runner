import numpy as np
import torch
import onnx
from onnx import helper, numpy_helper, TensorProto


def _init_uniform(shape, hidden_size, rng):
    stdv = 1.0 / np.sqrt(hidden_size)
    return rng.uniform(-stdv, stdv, size=shape).astype(np.float32)


def _reorder_gru_gates(w: np.ndarray) -> np.ndarray:
    """PyTorch gate order [r, z, n] -> ONNX gate order [z, r, n]."""
    r, z, n = np.split(w, 3, axis=0)
    return np.concatenate([z, r, n], axis=0)


def _build_rnn_or_gru_model(op_type, weight_ih, weight_hh, bias_ih, bias_hh, seq_len, input_size, hidden_size, return_sequences):
    if op_type == "GRU":
        weight_ih = _reorder_gru_gates(weight_ih)
        weight_hh = _reorder_gru_gates(weight_hh)
        bias_ih = _reorder_gru_gates(bias_ih)
        bias_hh = _reorder_gru_gates(bias_hh)

    W = weight_ih[np.newaxis, :, :]
    R = weight_hh[np.newaxis, :, :]
    B = np.concatenate([bias_ih, bias_hh])[np.newaxis, :]

    initializers = [
        numpy_helper.from_array(W, name="W"),
        numpy_helper.from_array(R, name="R"),
        numpy_helper.from_array(B, name="B"),
    ]

    # No Squeeze node here: keep the RNN/GRU op's native output as-is and
    # use it directly as the graph output. That's exactly what
    # torch.onnx.export() would emit too (same underlying ONNX op), and
    # your exporter's node-type parser only knows RNN/GRU/etc, not Squeeze.
    # The extra num_directions axis on Y is harmless since test_input/
    # test_output get flattened before being written to the fixture.
    y_out = "Y" if return_sequences else ""
    yh_out = "" if return_sequences else "Y_h"
    node_kwargs = {"hidden_size": hidden_size, "name": op_type.lower()}
    if op_type == "RNN":
        node_kwargs["activations"] = ["Tanh"]
    else:
        node_kwargs["linear_before_reset"] = 1  # matches PyTorch's GRU formula

    main_node = helper.make_node(op_type, inputs=["X", "W", "R", "B"], outputs=[y_out, yh_out], **node_kwargs)
    nodes = [main_node]

    if return_sequences:
        out_shape = [seq_len, 1, 1, hidden_size]  # (seq_len, num_directions, batch, hidden)
        out_name = "Y"
    else:
        out_shape = [1, 1, hidden_size]  # (num_directions, batch, hidden)
        out_name = "Y_h"

    graph = helper.make_graph(
        nodes,
        f"{op_type.lower()}_model",
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, [seq_len, 1, input_size])],
        outputs=[helper.make_tensor_value_info(out_name, TensorProto.FLOAT, out_shape)],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def _random_rnn_weights(input_size, hidden_size, rng):
    return (
        _init_uniform((hidden_size, input_size), hidden_size, rng),
        _init_uniform((hidden_size, hidden_size), hidden_size, rng),
        _init_uniform((hidden_size,), hidden_size, rng),
        _init_uniform((hidden_size,), hidden_size, rng),
    )


def _random_gru_weights(input_size, hidden_size, rng):
    return (
        _init_uniform((3 * hidden_size, input_size), hidden_size, rng),
        _init_uniform((3 * hidden_size, hidden_size), hidden_size, rng),
        _init_uniform((3 * hidden_size,), hidden_size, rng),
        _init_uniform((3 * hidden_size,), hidden_size, rng),
    )


def make_simple_rnn_only_model(input_size, hidden_size, seq_len, seed=None):
    rng = np.random.default_rng(seed)
    weight_ih, weight_hh, bias_ih, bias_hh = _random_rnn_weights(input_size, hidden_size, rng)
    return _build_rnn_or_gru_model("RNN", weight_ih, weight_hh, bias_ih, bias_hh, seq_len, input_size, hidden_size, return_sequences=False)


def make_simple_rnn_return_sequences_model(input_size, hidden_size, seq_len, seed=None):
    rng = np.random.default_rng(seed)
    weight_ih, weight_hh, bias_ih, bias_hh = _random_rnn_weights(input_size, hidden_size, rng)
    return _build_rnn_or_gru_model("RNN", weight_ih, weight_hh, bias_ih, bias_hh, seq_len, input_size, hidden_size, return_sequences=True)


def make_simple_gru_only_model(input_size, hidden_size, seq_len, seed=None):
    rng = np.random.default_rng(seed)
    weight_ih, weight_hh, bias_ih, bias_hh = _random_gru_weights(input_size, hidden_size, rng)
    return _build_rnn_or_gru_model("GRU", weight_ih, weight_hh, bias_ih, bias_hh, seq_len, input_size, hidden_size, return_sequences=False)


def make_simple_gru_return_sequences_model(input_size, hidden_size, seq_len, seed=None):
    rng = np.random.default_rng(seed)
    weight_ih, weight_hh, bias_ih, bias_hh = _random_gru_weights(input_size, hidden_size, rng)
    return _build_rnn_or_gru_model("GRU", weight_ih, weight_hh, bias_ih, bias_hh, seq_len, input_size, hidden_size, return_sequences=True)


def _reorder_lstm_gates(w: np.ndarray) -> np.ndarray:
    """PyTorch gate order [i, f, g, o] -> ONNX gate order [i, o, f, c(=g)]."""
    i, f, g, o = np.split(w, 4, axis=0)
    return np.concatenate([i, o, f, g], axis=0)


def _build_lstm_model(seq_len, input_size, hidden_size, return_sequences, seed=None):
    rng = np.random.default_rng(seed)
    stdv = 1.0 / np.sqrt(hidden_size)

    def uniform(shape):
        return rng.uniform(-stdv, stdv, size=shape).astype(np.float32)

    # Drawn in PyTorch layout, then reordered, so the weights are equivalent
    # to an nn.LSTM's even though we never instantiate one.
    weight_ih = _reorder_lstm_gates(uniform((4 * hidden_size, input_size)))
    weight_hh = _reorder_lstm_gates(uniform((4 * hidden_size, hidden_size)))
    bias_ih = _reorder_lstm_gates(uniform((4 * hidden_size,)))
    bias_hh = _reorder_lstm_gates(uniform((4 * hidden_size,)))

    W = weight_ih[np.newaxis, :, :]
    R = weight_hh[np.newaxis, :, :]
    B = np.concatenate([bias_ih, bias_hh])[np.newaxis, :]

    initializers = [
        numpy_helper.from_array(W, name="W"),
        numpy_helper.from_array(R, name="R"),
        numpy_helper.from_array(B, name="B"),
    ]

    y_out = "Y" if return_sequences else ""
    yh_out = "" if return_sequences else "Y_h"
    # Default activations (sigmoid, tanh, tanh), no peepholes, input_forget=0
    # already match PyTorch's LSTM.
    node = helper.make_node(
        "LSTM",
        inputs=["X", "W", "R", "B"],
        outputs=[y_out, yh_out],
        hidden_size=hidden_size,
        name="lstm",
    )

    if return_sequences:
        out_name, out_shape = "Y", [seq_len, 1, 1, hidden_size]
    else:
        out_name, out_shape = "Y_h", [1, 1, hidden_size]

    graph = helper.make_graph(
        [node],
        "lstm_model",
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, [seq_len, 1, input_size])],
        outputs=[helper.make_tensor_value_info(out_name, TensorProto.FLOAT, out_shape)],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def make_simple_lstm_only_model(input_size, hidden_size, seq_len, seed=None):
    return _build_lstm_model(seq_len, input_size, hidden_size, return_sequences=False, seed=seed)


def make_simple_lstm_return_sequences_model(input_size, hidden_size, seq_len, seed=None):
    return _build_lstm_model(seq_len, input_size, hidden_size, return_sequences=True, seed=seed)


class RNNLastStepModel(torch.nn.Module):
    """nn.RNN followed by `output[-1]` and a Linear head: torch.onnx.export
    turns the indexing into a Gather on the RNN's Y output, which only
    exports if the RNN's recurrent outputs are tracked like GRU/LSTM's."""

    def __init__(self, input_size: int, hidden_size: int, out_features: int):
        super().__init__()
        self.rnn = torch.nn.RNN(input_size=input_size, hidden_size=hidden_size)
        self.fc = torch.nn.Linear(hidden_size, out_features)

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.fc(output[-1])


class LSTMHiddenAndCellModel(torch.nn.Module):
    """nn.LSTM whose final hidden and cell states (ONNX `Y_h` and `Y_c`)
    are both consumed, summed and fed to a Linear head: the LSTM node has
    to expose two outputs at once."""

    def __init__(self, input_size: int, hidden_size: int, out_features: int):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=input_size, hidden_size=hidden_size)
        self.fc = torch.nn.Linear(hidden_size, out_features)

    def forward(self, x):
        _, (h_n, c_n) = self.lstm(x)
        return self.fc(h_n[0] + c_n[0])


class GRUSequenceAndHiddenModel(torch.nn.Module):
    """nn.GRU whose full sequence (`Y`) and final hidden state (`Y_h`) are
    both consumed: the GRU node has to expose two outputs at once."""

    def __init__(self, input_size: int, hidden_size: int, out_features: int):
        super().__init__()
        self.gru = torch.nn.GRU(input_size=input_size, hidden_size=hidden_size)
        self.fc = torch.nn.Linear(hidden_size, out_features)

    def forward(self, x):
        output, h_n = self.gru(x)
        return self.fc(output[0] + h_n[0])


class LSTMCombinedStatesModel(torch.nn.Module):
    """nn.LSTM whose final hidden and cell states are combined (Add, then
    Tanh) before the num_directions axis is indexed away: the Gather sits
    after elementwise ops on the recurrent outputs, not directly on them."""

    def __init__(self, input_size: int, hidden_size: int, out_features: int):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=input_size, hidden_size=hidden_size)
        self.fc = torch.nn.Linear(hidden_size, out_features)

    def forward(self, x):
        _, (h_n, c_n) = self.lstm(x)
        return self.fc(torch.tanh(h_n + c_n)[0])


class StackedRecurrentModel(torch.nn.Module):
    """A 2-layer nn.GRU / nn.LSTM whose last step feeds a Linear head. The
    dynamo exporter slices each layer's stacked weights into gates and
    concatenates them back in ONNX's order in the graph, and reshapes each
    layer's `Y` with a Transpose + Reshape instead of a Squeeze."""

    def __init__(self, kind: str, input_size: int, hidden_size: int, out_features: int):
        super().__init__()
        rnn_class = {"gru": torch.nn.GRU, "lstm": torch.nn.LSTM}[kind]
        self.rnn = rnn_class(input_size=input_size, hidden_size=hidden_size, num_layers=2)
        self.fc = torch.nn.Linear(hidden_size, out_features)

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.fc(output[-1])
