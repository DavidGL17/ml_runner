mod test_utils;
use approx::assert_abs_diff_eq;
use ml_runner::model::Model;
use test_utils::FixtureModelInput;
use test_utils::FloatVec;

#[test]
fn run_rnn_simple_model() {
    let fixture_input = FixtureModelInput::load_json("rnn_simple_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_rnn_return_sequences_model() {
    let fixture_input = FixtureModelInput::load_json("rnn_return_sequences_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_gru_simple_model() {
    let fixture_input = FixtureModelInput::load_json("gru_simple_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_gru_return_sequences_model() {
    let fixture_input = FixtureModelInput::load_json("gru_return_sequences_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_lstm_simple_model() {
    let fixture_input = FixtureModelInput::load_json("lstm_simple_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_lstm_return_sequences_model() {
    let fixture_input = FixtureModelInput::load_json("lstm_return_sequences_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}
#[test]
fn run_rnn_last_step_model() {
    let fixture_input = FixtureModelInput::load_json("rnn_last_step_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

/// The LSTM node wires its final hidden and cell states as two outputs.
#[test]
fn run_lstm_hidden_and_cell_model() {
    let fixture_input = FixtureModelInput::load_json("lstm_hidden_and_cell_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

/// The GRU node wires its full sequence and final hidden state as two outputs.
#[test]
fn run_gru_sequence_and_hidden_model() {
    let fixture_input = FixtureModelInput::load_json("gru_sequence_and_hidden_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

/// The LSTM's hidden and cell states go through Add and Tanh before the
/// num_directions axis is indexed away.
#[test]
fn run_lstm_combined_states_model() {
    let fixture_input = FixtureModelInput::load_json("lstm_combined_states_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

/// 2-layer GRU: the second layer reads the first one's full sequence.
#[test]
fn run_gru_two_layer_model() {
    let fixture_input = FixtureModelInput::load_json("gru_two_layer_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

/// 2-layer LSTM: the second layer reads the first one's full sequence.
#[test]
fn run_lstm_two_layer_model() {
    let fixture_input = FixtureModelInput::load_json("lstm_two_layer_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

/// Loads a fixture, checks its shapes and compares every output with the
/// PyTorch / onnxruntime reference.
fn check_fixture(name: &str) -> Model {
    let fixture_input = FixtureModelInput::load_json(name);
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    fixture_input.assert_outputs_match(&model, 1e-4);
    model
}

/// Fixtures written by exporter 1.3.0 (format 2, one weight matrix per
/// GRU/LSTM gate) still load: the gates are packed at load time.
#[test]
fn run_format2_per_gate_fixtures() {
    for name in ["gru_return_sequences_model_format2.json", "lstm_hidden_and_cell_model_format2.json"] {
        let model = check_fixture(name);
        assert_eq!(model.format_version, 2, "{name}");
    }
}

/// A bidirectional RNN's (seq, 2, hidden) output, reshaped to
/// (seq, 2 * hidden) the way PyTorch exports it.
#[test]
fn run_rnn_bidirectional_sequence_model() {
    check_fixture("rnn_bidirectional_sequence_model.json");
}

/// `torch.cat((h_n[-2], h_n[-1]), 1)` on a bidirectional GRU.
#[test]
fn run_gru_bidirectional_final_states_model() {
    check_fixture("gru_bidirectional_final_states_model.json");
}

/// A bidirectional LSTM's sequence and both (2, hidden) final states.
#[test]
fn run_lstm_bidirectional_all_outputs_model() {
    check_fixture("lstm_bidirectional_all_outputs_model.json");
}

/// Two stacked bidirectional LSTM layers over a sequence long enough to
/// take the GEMM input projection.
#[test]
fn run_lstm_stacked_bidirectional_model() {
    check_fixture("lstm_stacked_bidirectional_model.json");
}

/// A GRU with ONNX direction="reverse".
#[test]
fn run_gru_reverse_model() {
    check_fixture("gru_reverse_model.json");
}

/// Initial hidden and cell states as graph inputs.
#[test]
fn run_lstm_initial_state_model() {
    check_fixture("lstm_initial_state_model.json");
}

/// Initial states of both directions of a bidirectional LSTM.
#[test]
fn run_lstm_bidirectional_initial_state_model() {
    check_fixture("lstm_bidirectional_initial_state_model.json");
}

/// An RNN's initial hidden state as a graph input.
#[test]
fn run_rnn_initial_state_model() {
    check_fixture("rnn_initial_state_model.json");
}

/// Only the initial cell state is given: the node's inputs are
/// `["X", "", "c0"]`.
#[test]
fn run_lstm_initial_cell_only_model() {
    let model = check_fixture("lstm_initial_cell_only_model.json");
    assert_eq!(model.nodes[0].inputs, ["X", "", "c0"]);
}
