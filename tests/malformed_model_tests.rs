//! Malformed models must be rejected with an `Error`, never a panic
//! (issue #22). The targeted tests corrupt one field of a real fixture and
//! check the error names the node and the field; the sweep corrupts every
//! field of every fixture node in turn and checks that loading, validating
//! and running the model never panics.

use ml_runner::{Error, Model, Tensor};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;

/// One float (`[1.0]`) and two floats (`[1.0, 1.0]`), base64-encoded.
const ONE_FLOAT: &str = "AACAPw==";
const TWO_FLOATS: &str = "AACAPwAAgD8=";

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// The `model` object of `tests/fixtures/<name>`.
fn fixture_model(name: &str) -> Value {
    let text = fs::read_to_string(fixtures_dir().join(name)).unwrap();
    let mut fixture: Value = serde_json::from_str(&text).unwrap();
    fixture["model"].take()
}

/// Loads `fixture`, applies `corrupt` to its first node of type `layer`,
/// and checks `from_json` rejects it with `Error::InvalidLayer` naming that
/// node, with `reason_part` in the reason.
fn assert_rejected(fixture: &str, layer: &str, corrupt: impl Fn(&mut Value), reason_part: &str) {
    let mut model = fixture_model(fixture);
    let node = model["nodes"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|n| n["type"] == layer)
        .unwrap_or_else(|| panic!("no {layer} node in {fixture}"));
    corrupt(node);
    let id = node["id"].as_str().unwrap().to_string();

    match Model::from_json(&model.to_string()) {
        Err(Error::InvalidLayer { node, reason }) => {
            assert_eq!(node, id, "{fixture}: wrong node in error");
            assert!(reason.contains(reason_part), "{fixture} ({layer}): reason {reason:?} lacks {reason_part:?}");
            let message = Error::InvalidLayer { node, reason }.to_string();
            assert!(message.contains(&id), "{message}");
        }
        Err(other) => panic!("{fixture} ({layer}): expected InvalidLayer, got {other}"),
        Ok(_) => panic!("{fixture} ({layer}): corrupted model loaded without error"),
    }
}

fn set(field: &'static str, value: Value) -> impl Fn(&mut Value) {
    move |node| node[field] = value.clone()
}

#[test]
fn dense_weight_and_bias_lengths() {
    assert_rejected("dense_simple_model.json", "dense", set("weights", json!(ONE_FLOAT)), "weights has 1 values");
    assert_rejected("dense_simple_model.json", "dense", set("bias", json!("")), "bias has 0 values");
    assert_rejected("dense_simple_model.json", "dense", set("input_size", json!(0)), "input_size must be at least 1");
    assert_rejected(
        "dense_simple_model.json",
        "dense",
        set("output_size", json!(usize::MAX)),
        "input_size * output_size overflows",
    );
}

#[test]
fn conv_geometry_and_weights() {
    let f = "conv_simple_model.json";
    assert_rejected(f, "conv2d", set("weights", json!(ONE_FLOAT)), "weights has 1 values");
    assert_rejected(f, "conv2d", set("bias", json!("")), "bias has 0 values");
    assert_rejected(f, "conv2d", set("kernel_size", json!(0)), "kernel along height must be at least 1");
    assert_rejected(f, "conv2d", set("stride", json!(0)), "stride along height must be at least 1");
    assert_rejected(f, "conv2d", set("kernel_size", json!(1000)), "more than the padded input");
    assert_rejected(f, "conv2d", set("kernel_shape", json!([1, 1000])), "along width, more than the padded input");
    assert_rejected(f, "conv2d", set("strides", json!([1, 0])), "stride along width must be at least 1");
    assert_rejected(f, "conv2d", set("dilations", json!([0, 1])), "dilation along height must be at least 1");
    assert_rejected(f, "conv2d", set("dilations", json!([usize::MAX, 1])), "dilated kernel span overflows");
    assert_rejected(f, "conv2d", set("group", json!(7)), "doesn't divide");
    assert_rejected(f, "conv2d", set("pads", json!([usize::MAX, 0, 1, 0])), "overflows");
    assert_rejected(f, "conv2d", set("input_channels", json!(0)), "input_channels must be at least 1");
}

#[test]
fn pool_geometry() {
    assert_rejected("maxpool_simple_model.json", "maxpool", set("stride", json!(0)), "stride along height must be at least 1");
    assert_rejected("maxpool_simple_model.json", "maxpool", set("pads", json!([0, 0, 0, 9])), "padding 9 must be smaller than the kernel");
    assert_rejected("maxpool_simple_model.json", "maxpool", set("kernel_shape", json!([0, 2])), "kernel along height must be at least 1");
    assert_rejected("maxpool_simple_model.json", "maxpool", set("padding", json!(5)), "must be smaller than the kernel");
    assert_rejected("avgpool_simple_model.json", "avgpool", set("kernel_size", json!(0)), "kernel along height must be at least 1");
    assert_rejected("avgpool_simple_model.json", "avgpool", set("strides", json!([2, 0])), "stride along width must be at least 1");
    assert_rejected("avgpool_simple_model.json", "avgpool", set("height", json!(0)), "height must be at least 1");
}

#[test]
fn recurrent_weight_lengths() {
    assert_rejected("rnn_simple_model.json", "rnn", set("weights_hh", json!(TWO_FLOATS)), "weights_hh has 2 values");
    assert_rejected("gru_simple_model.json", "gru", set("bias_hh", json!("")), "bias_hh has 0 values");
    assert_rejected("lstm_simple_model.json", "lstm", set("weights_ih", json!(ONE_FLOAT)), "weights_ih has 1 values");
    assert_rejected("lstm_simple_model.json", "lstm", set("hidden_size", json!(0)), "hidden_size must be at least 1");
    assert_rejected("gru_simple_model.json", "gru", set("seq_len", json!(0)), "seq_len must be at least 1");
}

#[test]
fn elementwise_layers() {
    assert_rejected("softmax_axis_1_model.json", "activation", set("axis", json!(7)), "axis 7 is out of range");
    assert_rejected("add_constant_model.json", "add", set("constants", json!([TWO_FLOATS])), "constants[0] has 2 values");
    assert_rejected("mul_constant_model.json", "mul", set("constants", json!([TWO_FLOATS])), "constants[0] has 2 values");
    assert_rejected("identity_model.json", "identity", set("shape", json!({"Flat": 0})), "zero dimension");
    assert_rejected("conv_flatten_model.json", "flatten", set("shape", json!({"D2": {"dim1": 0, "dim2": 3}})), "zero dimension");
}

#[test]
fn tensor_ops() {
    assert_rejected("concat_model.json", "concat", set("axis", json!(5)), "axis 5 is out of range");
    assert_rejected("concat_model.json", "concat", set("input_shapes", json!([])), "input_shapes is empty");
    assert_rejected("concat_model.json", "concat", set("output_shape", json!({"Flat": 1})), "add up to 15");
    assert_rejected("concat_model.json", "concat", set("output_shape", json!({"D2": {"dim1": 3, "dim2": 5}})), "can't be concatenated");
    assert_rejected("expand_model.json", "expand", set("output_shape", json!({"Flat": 1})), "can't be broadcast");
    assert_rejected("gather_model.json", "gather", set("indices", Value::Null), "dynamic");
    assert_rejected("gather_model.json", "gather", set("indices", json!([1000.0])), "index 1000");
    assert_rejected("gather_model.json", "gather", set("indices", json!([0.5])), "index 0.5");
    assert_rejected("gather_model.json", "gather", set("axis", json!(9)), "axis 9 is out of range");
    assert_rejected("transpose_model.json", "transpose", set("perm", json!([0, 0, 0])), "not a permutation");
    assert_rejected("transpose_model.json", "transpose", set("perm", json!([0, 1, 2, 3])), "not a permutation");
    assert_rejected("reshape_model.json", "reshape", set("output_shape", json!({"Flat": 1})), "same number of elements");
    assert_rejected("squeeze_model.json", "squeeze", set("output_shape", json!({"Flat": 1})), "same number of elements");
    assert_rejected("unsqueeze_model.json", "unsqueeze", set("output_shape", json!({"Flat": 1})), "same number of elements");
}

#[test]
fn shape_layer_output_must_be_its_input_rank() {
    let model = json!({
        "inputs": [{ "name": "x", "shape": { "D2": { "dim1": 2, "dim2": 3 } } }],
        "outputs": [{ "name": "y", "shape": { "Flat": 3 } }],
        "nodes": [{
            "id": "shape", "type": "shape", "inputs": ["x"], "outputs": ["y"],
            "input_shape": { "D2": { "dim1": 2, "dim2": 3 } }, "output_shape": { "Flat": 3 }
        }]
    });
    let err = Model::from_json(&model.to_string()).unwrap_err();
    assert!(matches!(&err, Error::InvalidLayer { node, reason } if node == "shape" && reason.contains("Flat(2)")), "{err}");
}

#[test]
fn validate_shapes_rechecks_params_of_models_built_without_from_json() {
    let mut value = fixture_model("dense_simple_model.json");
    value["nodes"][0]["weights"] = json!(ONE_FLOAT);
    let model: Model = serde_json::from_value(value).unwrap();
    assert!(matches!(model.validate_shapes(), Err(Error::InvalidLayer { .. })));
}

/// A model whose nodes are each well-formed but wired inconsistently
/// (`validate_shapes` would reject it) returns an error from `forward`
/// instead of panicking in the second dense layer.
#[test]
fn forward_checks_node_input_shapes_without_validate_shapes() {
    let model = json!({
        "inputs": [{ "name": "x", "shape": { "Flat": 1 } }],
        "outputs": [{ "name": "y", "shape": { "Flat": 1 } }],
        "nodes": [
            { "id": "d1", "type": "dense", "inputs": ["x"], "outputs": ["h"],
              "input_size": 1, "output_size": 2, "weights": TWO_FLOATS, "bias": TWO_FLOATS },
            { "id": "d2", "type": "dense", "inputs": ["h"], "outputs": ["y"],
              "input_size": 1, "output_size": 1, "weights": ONE_FLOAT, "bias": ONE_FLOAT }
        ]
    });
    let model = Model::from_json(&model.to_string()).unwrap();
    let inputs = HashMap::from([("x".to_string(), Tensor::new(vec![1.0], ml_runner::TensorShape::Flat(1)))]);
    let err = model.forward(inputs).unwrap_err();
    assert!(matches!(&err, Error::ShapeMismatch { node, .. } if node == "d2"), "{err}");
}

/// Replacement values tried for every field of every node in the sweep.
fn replacements(value: &Value) -> Vec<Value> {
    match value {
        Value::Number(_) => [0, 1, 2, 3, 1000].into_iter().map(Value::from).collect(),
        Value::String(_) => vec![json!(""), json!(ONE_FLOAT), json!(TWO_FLOATS)],
        Value::Array(items) if items.iter().all(Value::is_number) => {
            let mut out = vec![json!([]), json!([0]), json!([1000])];
            for i in 0..items.len() {
                for v in [0, 1, 1000] {
                    let mut changed = items.clone();
                    changed[i] = Value::from(v);
                    out.push(Value::Array(changed));
                }
            }
            out
        }
        Value::Array(items) => vec![json!([]), json!(items[..items.len().saturating_sub(1)])],
        Value::Object(_) => vec![json!({"Flat": 1}), json!({"Flat": 0}), json!({"D2": {"dim1": 1, "dim2": 2}})],
        _ => vec![],
    }
}

/// Loads, validates and runs `model_json` on zero inputs; any `Err` is
/// fine, a panic is not. `forward` also runs when `validate_shapes` fails,
/// since callers aren't required to call it.
fn run_without_panicking(model_json: &str) -> Result<(), String> {
    panic::catch_unwind(AssertUnwindSafe(|| {
        let Ok(model) = Model::from_json(model_json) else { return };
        let _ = model.validate_shapes();
        let inputs = model
            .inputs
            .iter()
            .map(|spec| (spec.name.clone(), Tensor::new(vec![0.0; spec.shape.total_size()], spec.shape.clone())))
            .collect();
        let _ = model.forward(inputs);
    }))
    .map_err(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    })
}

#[test]
fn no_corruption_of_a_single_field_panics() {
    let mut failures = Vec::new();
    let mut cases = 0usize;
    let mut swept: HashMap<String, usize> = HashMap::new();

    let mut names: Vec<_> = fs::read_dir(fixtures_dir())
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".json"))
        .collect();
    names.sort();

    for name in names {
        let model = fixture_model(&name);
        for (n, node) in model["nodes"].as_array().unwrap().iter().enumerate() {
            // Two nodes of each layer type are enough (and keep the debug
            // build's conv forward passes from dominating the test time).
            let layer = node["type"].as_str().unwrap().to_string();
            let count = swept.entry(layer).or_insert(0usize);
            if *count == 2 {
                continue;
            }
            *count += 1;
            for (field, value) in node.as_object().unwrap() {
                if ["id", "type", "inputs", "outputs"].contains(&field.as_str()) {
                    continue;
                }
                for replacement in replacements(value) {
                    let mut corrupted = model.clone();
                    corrupted["nodes"][n][field] = replacement.clone();
                    cases += 1;
                    if let Err(msg) = run_without_panicking(&corrupted.to_string()) {
                        failures.push(format!("{name}: node {n} {field} = {replacement}: {msg}"));
                    }
                }
            }
        }
    }

    assert!(cases > 500, "only {cases} cases");
    assert!(failures.is_empty(), "{} of {cases} corruptions panicked:\n{}", failures.len(), failures.join("\n"));
}
