mod test_utils;
use approx::assert_abs_diff_eq;
use ml_runner::model::Model;
use test_utils::FixtureModelInput;
use test_utils::FloatVec;

#[test]
fn run_conv_simple_model() {
    let fixture_input = FixtureModelInput::load_json("conv_simple_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_conv_flatten_model() {
    let fixture_input = FixtureModelInput::load_json("conv_flatten_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_conv_flatten_dense_activation_model() {
    let fixture_input = FixtureModelInput::load_json("conv_flatten_dense_activation_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_maxpool_simple_model() {
    let fixture_input = FixtureModelInput::load_json("maxpool_simple_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_maxpool_padded_model() {
    let fixture_input = FixtureModelInput::load_json("maxpool_padded_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_conv_maxpool_flatten_dense_model() {
    let fixture_input = FixtureModelInput::load_json("conv_maxpool_flatten_dense_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}
#[test]
fn run_avgpool_simple_model() {
    let fixture_input = FixtureModelInput::load_json("avgpool_simple_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_avgpool_padded_model() {
    let fixture_input = FixtureModelInput::load_json("avgpool_padded_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_avgpool_padded_exclude_pad_model() {
    let fixture_input = FixtureModelInput::load_json("avgpool_padded_exclude_pad_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_conv_same_upper_model() {
    let fixture_input = FixtureModelInput::load_json("conv_same_upper_model.json");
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
fn run_conv_same_upper_stride2_model() {
    let fixture_input = FixtureModelInput::load_json("conv_same_upper_stride2_model.json");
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
fn run_conv_asymmetric_pads_model() {
    let fixture_input = FixtureModelInput::load_json("conv_asymmetric_pads_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

/// Loads a single-output fixture, checks its declared shapes and compares
/// the model's output with the reference one.
fn check_fixture(name: &str) {
    let fixture_input = FixtureModelInput::load_json(name);
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    assert_abs_diff_eq!(
        FloatVec(fixture_input.run(&model)),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

#[test]
fn run_maxpool_ceil_mode_model() {
    check_fixture("maxpool_ceil_mode_model.json");
}

#[test]
fn run_avgpool_ceil_mode_model() {
    check_fixture("avgpool_ceil_mode_model.json");
}

#[test]
fn run_avgpool_ceil_mode_exclude_pad_model() {
    check_fixture("avgpool_ceil_mode_exclude_pad_model.json");
}

#[test]
fn run_maxpool_ceil_mode_dense_model() {
    check_fixture("maxpool_ceil_mode_dense_model.json");
}

#[test]
fn run_maxpool_non_square_model() {
    check_fixture("maxpool_non_square_model.json");
}

#[test]
fn run_avgpool_non_square_model() {
    check_fixture("avgpool_non_square_model.json");
}

#[test]
fn run_maxpool_same_upper_model() {
    check_fixture("maxpool_same_upper_model.json");
}

#[test]
fn run_avgpool_asymmetric_pads_model() {
    check_fixture("avgpool_asymmetric_pads_model.json");
}

#[test]
fn run_avgpool_asymmetric_pads_exclude_pad_model() {
    check_fixture("avgpool_asymmetric_pads_exclude_pad_model.json");
}

#[test]
fn run_conv_non_square_model() {
    check_fixture("conv_non_square_model.json");
}

#[test]
fn run_conv_dilated_model() {
    check_fixture("conv_dilated_model.json");
}

#[test]
fn run_conv_dilated_strided_model() {
    check_fixture("conv_dilated_strided_model.json");
}

#[test]
fn run_global_avgpool_model() {
    check_fixture("global_avgpool_model.json");
}

#[test]
fn run_global_maxpool_model() {
    check_fixture("global_maxpool_model.json");
}

#[test]
fn run_global_maxpool_onnx_model() {
    check_fixture("global_maxpool_onnx_model.json");
}
