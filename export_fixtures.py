import json
import os
import sys
from typing import Union

import torch
import torch.nn as nn
import torch.onnx as torch_onnx

import onnxruntime as ort
import onnx

from ml_runner_exporter.onnx_exporter import export_onnx
from python_fixtures.dense_fixtures import SimpleLinearModel
from python_fixtures.conv_fixtures import SimpleConvOnlyModel, ConvFlattenModel, FullConvModel, MaxPoolOnlyModel, MaxPoolPaddedModel, ConvPoolModel, AvgPoolOnlyModel, AvgPoolPaddedModel, DepthwiseConvModel, GroupedConvModel, MobileNetLite, DenseBatchNormModel, UnfoldedBatchNormModel
from python_fixtures.activation_fixtures import ActivationModel
from python_fixtures.rnn_fixtures import (
    make_simple_rnn_only_model,
    make_simple_gru_only_model,
    make_simple_gru_return_sequences_model,
    make_simple_rnn_return_sequences_model,
    make_simple_lstm_only_model,
    make_simple_lstm_return_sequences_model,
    RNNLastStepModel,
    LSTMHiddenAndCellModel,
    LSTMCombinedStatesModel,
    GRUSequenceAndHiddenModel,
    BiRNNSequenceModel,
    BiGRUFinalStatesModel,
    BiLSTMAllOutputsModel,
    StackedBiLSTMClassifier,
    LSTMInitialStateModel,
    RNNInitialStateModel,
    make_reverse_gru_model,
    make_lstm_initial_cell_only_model,
)

from python_fixtures.tensor_op_fixtures import (
    ConcatModel,
    AddModel,
    TwoInputTwoOutputModel,
    MulModel,
    make_add_broadcast_model,
    make_add_constant_model,
    make_expand_model,
    make_gather_model,
    make_gather_scalar_index_model,
    make_gather_negative_index_model,
    make_squeeze_model,
    make_unsqueeze_model,
    make_transpose_model,
    make_mul_constant_model,
    make_reshape_model,
    make_matmul_model,
    make_add_per_channel_model,
    make_gemm_transb0_model,
    make_gemm_no_bias_model,
    make_softmax_axis_model,
    make_conv_same_upper_model,
    make_conv_same_upper_stride2_model,
    make_conv_asymmetric_pads_model,
    make_conv_batchnorm_unfolded_model,
    make_batchnorm_d2_model,
)

fixtures_path = "tests/fixtures"

if not os.path.exists(fixtures_path):
    os.makedirs(fixtures_path)


def make_dummy_input(input_shape):

    # input_shape is one of:
    #   int              -> flat feature count (dense-only models); batch
    #                        prepended as dim 0: (1, features)
    #   (C, H, W) tuple   -> conv models; batch prepended as dim 0:
    #                        (1, C, H, W)
    #   (seq_len, F) tuple -> RNN/GRU models; batch goes in the *middle*,
    #                        matching nn.RNN/nn.GRU's batch_first=False (and
    #                        the ONNX RNN/GRU op's own) layout: (seq_len, 1, F)
    if isinstance(input_shape, list):
        #   list -> exact tensor shape, used as-is (no batch dim added);
        #           for generic tensor-op models
        return torch.randn(*input_shape)
    if isinstance(input_shape, tuple) and len(input_shape) == 3:
        return torch.randn(1, *input_shape)
    if isinstance(input_shape, tuple) and len(input_shape) == 2:
        seq_len, feature_size = input_shape
        return torch.randn(seq_len, 1, feature_size)
    return torch.randn(1, input_shape)


def export_model(name: str, model: Union[nn.Module, onnx.ModelProto], input_shape):
    """`input_shape` is one shape (see `make_dummy_input`), or a dict of
    input name -> shape for a multi-input model (for an nn.Module, in its
    forward() argument order). A fixture with several inputs or outputs is
    written with `test_inputs` / `test_outputs` maps keyed by tensor name
    instead of the flat `test_input` / `test_output` arrays."""
    if isinstance(input_shape, dict):
        named_inputs = {n: make_dummy_input(shape) for n, shape in input_shape.items()}
        multi_input = True
    else:
        input_name = model.graph.input[0].name if isinstance(model, onnx.ModelProto) else "input"
        named_inputs = {input_name: make_dummy_input(input_shape)}
        multi_input = False
    export_model_with_inputs(name, model, named_inputs, multi_input)


def export_model_with_inputs(name, model, named_inputs, multi_input):
    tmp_model_path = "temporary_model.onnx"
    inputs = list(named_inputs.values())

    if isinstance(model, nn.Module):
        # Avoids the "exporting a model while it is in training mode"
        # warning; doesn't change behavior here since none of these models
        # use dropout/batchnorm, but it's the right default for exported
        # fixtures.
        model.eval()
        with torch.no_grad():
            result = model(*inputs)
        outputs = [t.numpy() for t in result] if isinstance(result, tuple) else [result.numpy()]
        # Readable tensor names for multi-I/O fixtures (the tests look the
        # outputs up by name). Single-I/O exports keep torch's defaults.
        export_kwargs = {}
        if multi_input:
            export_kwargs["input_names"] = list(named_inputs)
        if len(outputs) > 1:
            export_kwargs["output_names"] = [f"output_{i}" for i in range(len(outputs))]
        torch_onnx.export(model, tuple(inputs), tmp_model_path, export_params=True, opset_version=17, dynamo=False, **export_kwargs)
    else:
        # Already an ONNX model (e.g. hand-built via onnx.helper for ops
        # torch.onnx.export doesn't cover yet) - save it as-is and run it
        # through onnxruntime to get the reference output instead of a
        # PyTorch forward pass. From here on both paths are identical.
        onnx.save(model, tmp_model_path)
        sess = ort.InferenceSession(tmp_model_path)
        outputs = sess.run(None, {n: t.numpy() for n, t in named_inputs.items()})

    output_model = export_onnx(tmp_model_path)
    # Tensor::data on the Rust side is always flat (row-major) regardless
    # of TensorShape, so flatten both input and output fully here rather
    # than relying on tolist()[0], which would leave singleton/batch dims
    # in for conv and RNN/GRU shapes.
    model_output = {"model": output_model}
    if multi_input:
        model_output["test_inputs"] = {n: t.flatten().tolist() for n, t in named_inputs.items()}
    else:
        model_output["test_input"] = inputs[0].flatten().tolist()
    if len(outputs) > 1:
        # The exported model lists its outputs in the ONNX graph's order,
        # which is also the order PyTorch / onnxruntime return them in.
        names = [spec["name"] for spec in output_model["outputs"]]
        assert len(names) == len(outputs), f"{name}: {len(names)} exported outputs, {len(outputs)} reference outputs"
        model_output["test_outputs"] = {n: o.flatten().tolist() for n, o in zip(names, outputs)}
    else:
        model_output["test_output"] = outputs[0].flatten().tolist()

    with open(os.path.join(fixtures_path, name), "w") as f:
        print(f"Exporting model: {name}")
        json.dump(model_output, f, indent=2)


fixtures = [
    {
        "name": "dense_simple_model.json",
        "model": SimpleLinearModel(10, 5, 1),
        "input_shape": 10,
    },
    {
        "name": "dense_long_model.json",
        "model": SimpleLinearModel(10, 5, 20),
        "input_shape": 10,
    },
    {
        "name": "dense_large_model.json",
        "model": SimpleLinearModel(100, 100, 5),
        "input_shape": 100,
    },
    {
        "name": "activation_all_types_model.json",
        "model": ActivationModel(10, 5),
        "input_shape": 10,
    },
    {
        "name": "conv_simple_model.json",
        "model": SimpleConvOnlyModel(),
        "input_shape": (1, 4, 4),
    },
    {
        "name": "conv_flatten_model.json",
        "model": ConvFlattenModel(),
        "input_shape": (1, 4, 4),
    },
    {
        "name": "conv_flatten_dense_activation_model.json",
        "model": FullConvModel(5),
        "input_shape": (1, 4, 4),
    },
    {
        "name": "rnn_simple_model.json",
        "model": make_simple_rnn_only_model(input_size=3, hidden_size=5, seq_len=4),
        "input_shape": (4, 3),  # (seq_len, input_size)
    },
    {
        "name": "rnn_return_sequences_model.json",
        "model": make_simple_rnn_return_sequences_model(input_size=3, hidden_size=5, seq_len=4),
        "input_shape": (4, 3),
    },
    {
        "name": "rnn_last_step_model.json",
        "model": RNNLastStepModel(input_size=3, hidden_size=5, out_features=2),
        "input_shape": (4, 3),
    },
    {
        "name": "gru_simple_model.json",
        "model": make_simple_gru_only_model(input_size=3, hidden_size=5, seq_len=4),
        "input_shape": (4, 3),
    },
    {
        "name": "gru_return_sequences_model.json",
        "model": make_simple_gru_return_sequences_model(input_size=3, hidden_size=5, seq_len=4),
        "input_shape": (4, 3),
    },
    {
        "name": "lstm_simple_model.json",
        "model": make_simple_lstm_only_model(input_size=3, hidden_size=5, seq_len=4),
        "input_shape": (4, 3),
    },
    {
        "name": "lstm_return_sequences_model.json",
        "model": make_simple_lstm_return_sequences_model(input_size=3, hidden_size=5, seq_len=4),
        "input_shape": (4, 3),
    },
    {
        "name": "lstm_hidden_and_cell_model.json",
        "model": LSTMHiddenAndCellModel(input_size=3, hidden_size=5, out_features=2),
        "input_shape": (4, 3),
    },
    {
        "name": "lstm_combined_states_model.json",
        "model": LSTMCombinedStatesModel(input_size=3, hidden_size=5, out_features=2),
        "input_shape": (4, 3),
    },
    {
        "name": "gru_sequence_and_hidden_model.json",
        "model": GRUSequenceAndHiddenModel(input_size=3, hidden_size=5, out_features=2),
        "input_shape": (4, 3),
    },
    {
        "name": "rnn_bidirectional_sequence_model.json",
        "model": BiRNNSequenceModel(input_size=3, hidden_size=5),
        "input_shape": (4, 3),
    },
    {
        "name": "gru_bidirectional_final_states_model.json",
        "model": BiGRUFinalStatesModel(input_size=3, hidden_size=5, out_features=2),
        "input_shape": (4, 3),
    },
    {
        "name": "lstm_bidirectional_all_outputs_model.json",
        "model": BiLSTMAllOutputsModel(input_size=3, hidden_size=5),
        "input_shape": (4, 3),
    },
    {
        # seq_len above the GEMM threshold (8), so the input projection takes the GEMM path
        "name": "lstm_stacked_bidirectional_model.json",
        "model": StackedBiLSTMClassifier(input_size=3, hidden_size=6, out_features=2),
        "input_shape": (12, 3),
    },
    {
        "name": "lstm_initial_state_model.json",
        "model": LSTMInitialStateModel(input_size=3, hidden_size=5),
        "input_shape": {"x": (4, 3), "h0": [1, 1, 5], "c0": [1, 1, 5]},
    },
    {
        "name": "lstm_bidirectional_initial_state_model.json",
        "model": LSTMInitialStateModel(input_size=3, hidden_size=5, bidirectional=True),
        "input_shape": {"x": (4, 3), "h0": [2, 1, 5], "c0": [2, 1, 5]},
    },
    {
        "name": "rnn_initial_state_model.json",
        "model": RNNInitialStateModel(input_size=3, hidden_size=5, out_features=2),
        "input_shape": {"x": (4, 3), "h0": [1, 1, 5]},
    },
    {
        "name": "gru_reverse_model.json",
        "model": make_reverse_gru_model(input_size=3, hidden_size=5, seq_len=4),
        "input_shape": (4, 3),
    },
    {
        "name": "lstm_initial_cell_only_model.json",
        "model": make_lstm_initial_cell_only_model(input_size=3, hidden_size=5, seq_len=4),
        "input_shape": {"X": (4, 3), "c0": [1, 1, 5]},
    },
    {"name": "add_model.json", "model": AddModel(10), "input_shape": 10},
    {
        "name": "two_input_two_output_model.json",
        "model": TwoInputTwoOutputModel(10),
        "input_shape": {"x": 10, "y": 10},
    },
    {"name": "add_constant_model.json", "model": make_add_constant_model(), "input_shape": [1, 10]},
    {"name": "add_broadcast_model.json", "model": make_add_broadcast_model(), "input_shape": [1, 10]},
    {"name": "concat_model.json", "model": ConcatModel(10, 5), "input_shape": 10},
    {"name": "expand_model.json", "model": make_expand_model(), "input_shape": [1, 3, 1]},
    {"name": "gather_model.json", "model": make_gather_model(), "input_shape": [1, 5, 3]},
    {"name": "gather_scalar_index_model.json", "model": make_gather_scalar_index_model(), "input_shape": [1, 5, 3]},
    {"name": "gather_negative_index_model.json", "model": make_gather_negative_index_model(), "input_shape": [1, 5, 3]},
    {"name": "squeeze_model.json", "model": make_squeeze_model(), "input_shape": [1, 3, 1, 4]},
    {"name": "unsqueeze_model.json", "model": make_unsqueeze_model(), "input_shape": [1, 3, 4]},
    {"name": "transpose_model.json", "model": make_transpose_model(), "input_shape": [1, 2, 3, 4]},
    {"name": "mul_model.json", "model": MulModel(10), "input_shape": 10},
    {"name": "mul_constant_model.json", "model": make_mul_constant_model(), "input_shape": [1, 1, 10]},
    {"name": "reshape_model.json", "model": make_reshape_model(), "input_shape": [1, 2, 6]},
    {"name": "matmul_model.json", "model": make_matmul_model(), "input_shape": [1, 10]},
    {"name": "add_per_channel_model.json", "model": make_add_per_channel_model(), "input_shape": [1, 3, 2, 2]},
    {"name": "gemm_transb0_model.json", "model": make_gemm_transb0_model(), "input_shape": [1, 6]},
    {"name": "gemm_no_bias_model.json", "model": make_gemm_no_bias_model(), "input_shape": [1, 6]},
    {"name": "softmax_axis_-1_model.json", "model": make_softmax_axis_model(-1), "input_shape": [1, 3, 4]},
    {"name": "softmax_axis_1_model.json", "model": make_softmax_axis_model(1), "input_shape": [1, 3, 4]},
    {"name": "conv_same_upper_model.json", "model": make_conv_same_upper_model(), "input_shape": [1, 2, 5, 5]},
    {"name": "conv_same_upper_stride2_model.json", "model": make_conv_same_upper_stride2_model(), "input_shape": [1, 2, 6, 6]},
    {"name": "conv_asymmetric_pads_model.json", "model": make_conv_asymmetric_pads_model(), "input_shape": [1, 2, 5, 4]},
    {
        "name": "maxpool_simple_model.json",
        "model": MaxPoolOnlyModel(),
        "input_shape": (2, 4, 4),
    },
    {
        "name": "maxpool_padded_model.json",
        "model": MaxPoolPaddedModel(),
        "input_shape": (2, 6, 6),
    },
    {
        "name": "avgpool_simple_model.json",
        "model": AvgPoolOnlyModel(),
        "input_shape": (2, 4, 4),
    },
    {
        "name": "avgpool_padded_model.json",
        "model": AvgPoolPaddedModel(count_include_pad=True),
        "input_shape": (2, 6, 6),
    },
    {
        "name": "avgpool_padded_exclude_pad_model.json",
        "model": AvgPoolPaddedModel(count_include_pad=False),
        "input_shape": (2, 6, 6),
    },
    {
        "name": "conv_maxpool_flatten_dense_model.json",
        "model": ConvPoolModel(5),
        "input_shape": (1, 4, 4),
    },
    {"name": "conv_depthwise_model.json", "model": DepthwiseConvModel(), "input_shape": (4, 7, 6)},
    {"name": "conv_grouped_model.json", "model": GroupedConvModel(), "input_shape": (4, 5, 5)},
    {"name": "mobilenet_lite_model.json", "model": MobileNetLite(10), "input_shape": (3, 32, 32)},
    {"name": "batchnorm_dense_model.json", "model": DenseBatchNormModel(), "input_shape": 10},
    {"name": "batchnorm_unfolded_model.json", "model": UnfoldedBatchNormModel(), "input_shape": (3, 6, 6)},
    {"name": "batchnorm_d2_model.json", "model": make_batchnorm_d2_model(), "input_shape": [1, 3, 4]},
    {"name": "conv_batchnorm_unfolded_model.json", "model": make_conv_batchnorm_unfolded_model(), "input_shape": [1, 4, 5, 5]},
]


# `python export_fixtures.py [name ...]` regenerates only the named fixtures
# (with or without the .json suffix); with no arguments, all of them. Every
# export draws fresh random weights and inputs, so regenerating everything
# rewrites every fixture file.
wanted = {name.removesuffix(".json") for name in sys.argv[1:]}
unknown = wanted - {f["name"].removesuffix(".json") for f in fixtures}
if unknown:
    sys.exit(f"Unknown fixture(s): {', '.join(sorted(unknown))}")

for fixture in fixtures:
    if not wanted or fixture["name"].removesuffix(".json") in wanted:
        export_model(fixture["name"], fixture["model"], fixture["input_shape"])
