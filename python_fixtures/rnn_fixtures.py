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


# ---- bidirectional, reverse and initial-state models ------------------------


class BiRNNSequenceModel(torch.nn.Module):
    """Bidirectional nn.RNN returning its whole output sequence: PyTorch
    exports a Transpose + Reshape after the RNN node to turn ONNX's
    (seq, 2, batch, hidden) Y into (seq, batch, 2 * hidden)."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.rnn = torch.nn.RNN(input_size=input_size, hidden_size=hidden_size, bidirectional=True)

    def forward(self, x):
        output, _ = self.rnn(x)
        return output


class BiGRUFinalStatesModel(torch.nn.Module):
    """Bidirectional nn.GRU whose two final hidden states are concatenated
    (`torch.cat((h_n[-2], h_n[-1]), 1)`, the usual classifier pattern) and
    fed to a Linear head."""

    def __init__(self, input_size: int, hidden_size: int, out_features: int):
        super().__init__()
        self.gru = torch.nn.GRU(input_size=input_size, hidden_size=hidden_size, bidirectional=True)
        self.fc = torch.nn.Linear(2 * hidden_size, out_features)

    def forward(self, x):
        _, h_n = self.gru(x)
        return self.fc(torch.cat((h_n[-2], h_n[-1]), dim=1))


class BiLSTMAllOutputsModel(torch.nn.Module):
    """Bidirectional nn.LSTM returning its output sequence and both final
    states: three graph outputs, two of them straight from the LSTM node."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=input_size, hidden_size=hidden_size, bidirectional=True)

    def forward(self, x):
        output, (h_n, c_n) = self.lstm(x)
        return output, h_n, c_n


class StackedBiLSTMClassifier(torch.nn.Module):
    """Two stacked bidirectional LSTM layers (the second reads the first's
    reshaped (seq, batch, 2 * hidden) output) and a Linear head on the last
    step."""

    def __init__(self, input_size: int, hidden_size: int, out_features: int):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=2, bidirectional=True)
        self.fc = torch.nn.Linear(2 * hidden_size, out_features)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[-1])


class LSTMInitialStateModel(torch.nn.Module):
    """nn.LSTM whose initial hidden and cell states are graph inputs (a
    streaming model carrying its state between calls), returning the
    sequence and both final states."""

    def __init__(self, input_size: int, hidden_size: int, bidirectional: bool = False):
        super().__init__()
        self.lstm = torch.nn.LSTM(input_size=input_size, hidden_size=hidden_size, bidirectional=bidirectional)

    def forward(self, x, h0, c0):
        output, (h_n, c_n) = self.lstm(x, (h0, c0))
        return output, h_n, c_n


class RNNInitialStateModel(torch.nn.Module):
    """nn.RNN whose initial hidden state is a graph input, with a Linear
    head on its final hidden state."""

    def __init__(self, input_size: int, hidden_size: int, out_features: int):
        super().__init__()
        self.rnn = torch.nn.RNN(input_size=input_size, hidden_size=hidden_size)
        self.fc = torch.nn.Linear(hidden_size, out_features)

    def forward(self, x, h0):
        _, h_n = self.rnn(x, h0)
        return self.fc(h_n[0])


def make_reverse_gru_model(input_size, hidden_size, seq_len, seed=None):
    """A GRU with direction="reverse" (PyTorch never exports one), returning
    its whole sequence. The reference output comes from onnxruntime."""
    rng = np.random.default_rng(seed)
    weight_ih, weight_hh, bias_ih, bias_hh = _random_gru_weights(input_size, hidden_size, rng)
    initializers = [
        numpy_helper.from_array(weight_ih[np.newaxis], name="W"),
        numpy_helper.from_array(weight_hh[np.newaxis], name="R"),
        numpy_helper.from_array(np.concatenate([bias_ih, bias_hh])[np.newaxis], name="B"),
    ]
    node = helper.make_node(
        "GRU", inputs=["X", "W", "R", "B"], outputs=["Y"], hidden_size=hidden_size, linear_before_reset=1, direction="reverse", name="gru"
    )
    graph = helper.make_graph(
        [node],
        "reverse_gru_model",
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, [seq_len, 1, input_size])],
        outputs=[helper.make_tensor_value_info("Y", TensorProto.FLOAT, [seq_len, 1, 1, hidden_size])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def make_lstm_initial_cell_only_model(input_size, hidden_size, seq_len, seed=None):
    """An LSTM whose initial_c is a graph input but initial_h is omitted
    (""): the Rust node's inputs are ["X", "", "c0"]. Final cell state
    output; reference from onnxruntime."""
    rng = np.random.default_rng(seed)
    stdv = 1.0 / np.sqrt(hidden_size)
    initializers = [
        numpy_helper.from_array(rng.uniform(-stdv, stdv, (1, 4 * hidden_size, input_size)).astype(np.float32), name="W"),
        numpy_helper.from_array(rng.uniform(-stdv, stdv, (1, 4 * hidden_size, hidden_size)).astype(np.float32), name="R"),
        numpy_helper.from_array(rng.uniform(-stdv, stdv, (1, 8 * hidden_size)).astype(np.float32), name="B"),
    ]
    node = helper.make_node("LSTM", inputs=["X", "W", "R", "B", "", "", "c0"], outputs=["", "", "Y_c"], hidden_size=hidden_size, name="lstm")
    graph = helper.make_graph(
        [node],
        "lstm_initial_cell_model",
        inputs=[
            helper.make_tensor_value_info("X", TensorProto.FLOAT, [seq_len, 1, input_size]),
            helper.make_tensor_value_info("c0", TensorProto.FLOAT, [1, 1, hidden_size]),
        ],
        outputs=[helper.make_tensor_value_info("Y_c", TensorProto.FLOAT, [1, 1, hidden_size])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model
