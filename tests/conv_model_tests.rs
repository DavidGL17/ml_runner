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

#[test]
fn run_conv_depthwise_model() {
    let fixture_input = FixtureModelInput::load_json("conv_depthwise_model.json");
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
fn run_conv_grouped_model() {
    let fixture_input = FixtureModelInput::load_json("conv_grouped_model.json");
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
fn run_mobilenet_lite_model() {
    let fixture_input = FixtureModelInput::load_json("mobilenet_lite_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

/// Conv -> BatchNormalization -> Relu with the BN as its own ONNX node
/// (as `dynamo=True` exports it): the exporter folds the BN into the
/// conv's weights and fuses the Relu, leaving a single node.
#[test]
fn run_conv_batchnorm_unfolded_model() {
    let fixture_input = FixtureModelInput::load_json("conv_batchnorm_unfolded_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    let types: Vec<&str> = model.nodes.iter().map(|n| n.op.type_name()).collect();
    assert_eq!(types, ["conv2d"]);
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}

/// BNs with no conv/dense before them stay as `batch_norm` nodes.
#[test]
fn run_batchnorm_unfolded_model() {
    let fixture_input = FixtureModelInput::load_json("batchnorm_unfolded_model.json");
    let model = Model::from_json(fixture_input.model_json.as_str()).unwrap();
    model.validate_shapes().unwrap();
    let types: Vec<&str> = model.nodes.iter().map(|n| n.op.type_name()).collect();
    assert_eq!(types, ["batch_norm", "conv2d", "maxpool", "batch_norm"]);
    let model_output = fixture_input.run(&model);

    assert_abs_diff_eq!(
        FloatVec(model_output),
        FloatVec(fixture_input.test_output()),
        epsilon = 1e-4
    );
}
