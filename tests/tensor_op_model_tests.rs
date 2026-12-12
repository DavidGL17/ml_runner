mod test_utils;
use approx::assert_abs_diff_eq;
use ml_runner::model::Model;
use test_utils::FixtureModelInput;
use test_utils::FloatVec;

#[test]
fn run_add_model() {
    let fixture_input = FixtureModelInput::load_json("add_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_add_constant_model() {
    let fixture_input = FixtureModelInput::load_json("add_constant_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_add_broadcast_model() {
    let fixture_input = FixtureModelInput::load_json("add_broadcast_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_concat_model() {
    let fixture_input = FixtureModelInput::load_json("concat_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_expand_model() {
    let fixture_input = FixtureModelInput::load_json("expand_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_gather_model() {
    let fixture_input = FixtureModelInput::load_json("gather_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_gather_scalar_index_model() {
    let fixture_input = FixtureModelInput::load_json("gather_scalar_index_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_gather_negative_index_model() {
    let fixture_input = FixtureModelInput::load_json("gather_negative_index_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_squeeze_model() {
    let fixture_input = FixtureModelInput::load_json("squeeze_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_unsqueeze_model() {
    let fixture_input = FixtureModelInput::load_json("unsqueeze_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_transpose_model() {
    let fixture_input = FixtureModelInput::load_json("transpose_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_mul_model() {
    let fixture_input = FixtureModelInput::load_json("mul_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_mul_constant_model() {
    let fixture_input = FixtureModelInput::load_json("mul_constant_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_reshape_model() {
    let fixture_input = FixtureModelInput::load_json("reshape_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_add_per_channel_model() {
    let fixture_input = FixtureModelInput::load_json("add_per_channel_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_two_input_two_output_model() {
    // Multi-I/O fixture: inputs `x`, `y`; outputs `output_0` (linear(x) + y)
    // and `output_1` (sigmoid(output_0) * x).
    let fixture_input = FixtureModelInput::load_json("two_input_two_output_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    assert_eq!(fixture_input.inputs.len(), 2);
    assert_eq!(fixture_input.expected.len(), 2);
    fixture_input.assert_outputs_match(&model, 1e-4);
}

/// A BN on a (C, L) tensor: per-row scale and shift.
#[test]
fn run_batchnorm_d2_model() {
    let fixture_input = FixtureModelInput::load_json("batchnorm_d2_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    let types: Vec<&str> = model.nodes.iter().map(|n| n.op.type_name()).collect();
    assert_eq!(types, ["batch_norm"]);
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}
