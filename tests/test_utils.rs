// Every integration-test binary compiles this module, and not every one
// uses every helper (only multi-output tests call assert_outputs_match).
#![allow(dead_code)]

use approx::AbsDiffEq;
use core::panic;
use ml_runner::tensor::{Tensor, TensorShape};
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

/// A fixture from `tests/fixtures`: the model plus reference inputs and
/// outputs. Single-input/single-output fixtures store flat `test_input` /
/// `test_output` arrays; fixtures with several inputs or outputs store
/// `test_inputs` / `test_outputs` maps keyed by tensor name instead (see
/// `export_fixtures.py`). Both are read into the same named form here.
pub struct FixtureModelInput {
    pub model_json: String,
    /// Each model input by name, shaped as the model declares it.
    pub inputs: HashMap<String, Tensor>,
    /// The expected value of each model output, flat (row-major), in the
    /// order the model declares its outputs.
    pub expected: Vec<(String, Vec<f32>)>,
}

impl FixtureModelInput {
    pub fn load_json(name: &str) -> FixtureModelInput {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        let path_str = path.display().to_string();

        let json_content = fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("Error reading fixture '{path_str}': '{e}'"));

        let json_value: Value = serde_json::from_str(&json_content)
            .unwrap_or_else(|e| panic!("Error parsing JSON '{path_str}': '{e}'"));

        let model_value = &json_value["model"];
        let model_json = model_value.to_string();

        let specs = |key: &str| -> &Vec<Value> {
            model_value[key].as_array().unwrap_or_else(|| {
                panic!("Fixture '{path_str}': model has no '{key}' array - is this an old-format fixture?")
            })
        };
        let spec_name = |spec: &Value| -> String {
            spec["name"]
                .as_str()
                .unwrap_or_else(|| panic!("Fixture '{path_str}': IO spec missing 'name'"))
                .to_string()
        };

        // The reference value of each declared tensor: from the named map
        // when the fixture has one, else from the flat array, which is only
        // allowed when the model has exactly one such tensor.
        let values = |specs: &Vec<Value>, single_key: &str, map_key: &str| -> Vec<(String, Vec<f32>)> {
            let names: Vec<String> = specs.iter().map(spec_name).collect();
            if let Some(map) = json_value[map_key].as_object() {
                assert_eq!(
                    map.len(),
                    names.len(),
                    "Fixture '{path_str}': '{map_key}' has {} entries, the model declares {}",
                    map.len(),
                    names.len()
                );
                names
                    .into_iter()
                    .map(|n| {
                        let v = map
                            .get(&n)
                            .unwrap_or_else(|| panic!("Fixture '{path_str}': '{map_key}' has no entry for '{n}'"));
                        let flat = flat_f32(v, &path_str, &n);
                        (n, flat)
                    })
                    .collect()
            } else {
                assert_eq!(
                    names.len(),
                    1,
                    "Fixture '{path_str}': the model has {} tensors here, so the fixture needs a '{map_key}' map, not '{single_key}'",
                    names.len()
                );
                let flat = flat_f32(&json_value[single_key], &path_str, single_key);
                vec![(names.into_iter().next().unwrap(), flat)]
            }
        };

        let input_specs = specs("inputs");
        let inputs = values(input_specs, "test_input", "test_inputs")
            .into_iter()
            .zip(input_specs)
            .map(|((name, data), spec)| {
                let shape: TensorShape = serde_json::from_value(spec["shape"].clone()).unwrap_or_else(|e| {
                    panic!("Error parsing the shape of input '{name}' in fixture '{path_str}': '{e}'")
                });
                // Tensor::new's debug_assert_eq on numel() will panic with a
                // clear message if the shape and the flat array disagree on
                // size, so no separate validation is needed here.
                (name, Tensor::new(data, shape))
            })
            .collect();
        let expected = values(specs("outputs"), "test_output", "test_outputs");

        FixtureModelInput {
            model_json,
            inputs,
            expected,
        }
    }

    /// The expected output of a single-output fixture.
    pub fn test_output(&self) -> Vec<f32> {
        self.single_expected().1.clone()
    }

    /// Runs `model` on this fixture's inputs and returns every output
    /// declared by the fixture, flat, by name.
    pub fn run_all(&self, model: &ml_runner::model::Model) -> HashMap<String, Vec<f32>> {
        let outputs = model
            .forward(self.inputs.clone())
            .unwrap_or_else(|e| panic!("Error running fixture model forward pass: {}", e));
        self.expected
            .iter()
            .map(|(name, _)| {
                let tensor = outputs
                    .get(name)
                    .unwrap_or_else(|| panic!("Model forward returned no output named '{name}'"));
                (name.clone(), tensor.to_vec())
            })
            .collect()
    }

    /// Runs `model` on this fixture's inputs and returns the output of a
    /// single-output fixture, flat.
    pub fn run(&self, model: &ml_runner::model::Model) -> Vec<f32> {
        let name = self.single_expected().0.clone();
        self.run_all(model).remove(&name).expect("run_all returns every expected output")
    }

    /// Runs `model` and checks every output against the fixture's
    /// reference values, within `epsilon`.
    pub fn assert_outputs_match(&self, model: &ml_runner::model::Model, epsilon: f32) {
        let got = self.run_all(model);
        for (name, expected) in &self.expected {
            let actual = &got[name];
            assert_eq!(actual.len(), expected.len(), "output '{name}': length differs");
            for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (a - e).abs() <= epsilon,
                    "output '{name}', index {i}: got {a}, expected {e} (epsilon {epsilon})"
                );
            }
        }
    }

    fn single_expected(&self) -> &(String, Vec<f32>) {
        assert_eq!(
            self.expected.len(),
            1,
            "this fixture has {} outputs: use run_all / assert_outputs_match",
            self.expected.len()
        );
        &self.expected[0]
    }
}

fn flat_f32(value: &Value, fixture: &str, what: &str) -> Vec<f32> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("Fixture '{fixture}': '{what}' is not an array"))
        .iter()
        .map(|v| v.as_f64().unwrap_or_else(|| panic!("Fixture '{fixture}': non-number in '{what}'")) as f32)
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct FloatVec(pub Vec<f32>);

impl AbsDiffEq for FloatVec {
    type Epsilon = f32;

    fn default_epsilon() -> f32 {
        f32::default_epsilon()
    }

    fn abs_diff_eq(&self, other: &Self, epsilon: f32) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(other.0.iter())
                .all(|(a, b)| f32::abs_diff_eq(a, b, epsilon))
    }
}
