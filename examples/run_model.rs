//! Load an `ml_runner` model, run it once, and print its outputs.
//!
//! ```sh
//! cargo run --example run_model                        # built-in tiny model
//! cargo run --example run_model -- model.json          # your exported model, zero inputs
//! cargo run --example run_model -- model.json ref.json # check against reference data
//! ```
//!
//! `ref.json` holds `{"inputs": {name: [f32, ...]}, "outputs": {name: [f32, ...]}}`,
//! flat and row-major without the batch dimension. The walkthroughs in
//! `examples/onnx_to_rust/` and `examples/pytorch_to_rust/` write one next to
//! the exported model. With it, the example feeds those inputs and fails if
//! any output differs from the reference by more than 1e-4.

use std::collections::HashMap;
use std::error::Error;

use ml_runner::{Model, Tensor};

/// A two-layer MLP (4 -> 3 -> 2, ReLU in between), used when no model path
/// is given. Weights are base64 little-endian `f32`, as the exporter writes.
const TINY_MODEL: &str = r#"{
  "format_version": 2,
  "inputs":  [{ "name": "x", "shape": { "Flat": 4 } }],
  "outputs": [{ "name": "y", "shape": { "Flat": 2 } }],
  "nodes": [
    { "id": "fc1", "type": "dense", "inputs": ["x"], "outputs": ["h"],
      "input_size": 4, "output_size": 3, "activation": "relu",
      "weights": "zczMPc3MTD6amZk+zczMPs3MzL3NzEy+mpmZvs3MzL4AAAA/AAAAAAAAAL8AAIA/",
      "bias": "AAAAAM3MzD0AAAAA" },
    { "id": "fc2", "type": "dense", "inputs": ["h"], "outputs": ["y"],
      "input_size": 3, "output_size": 2,
      "weights": "AACAPwAAAD8AAAA/AAAAAAAAgD8AAAA/",
      "bias": "AAAAAAAAAAA=" }
  ]
}"#;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let model_path = args.next();
    let reference_path = args.next();

    let json = match &model_path {
        Some(path) => std::fs::read_to_string(path)?,
        None => TINY_MODEL.to_string(),
    };
    let model = Model::from_json(&json)?;
    model.validate_shapes()?;
    println!(
        "Loaded {} ({} nodes, format version {})",
        model_path.as_deref().unwrap_or("the built-in tiny model"),
        model.nodes.len(),
        model.format_version
    );

    let reference = match &reference_path {
        Some(path) => Some(Reference::load(path)?),
        None => None,
    };

    // One tensor per declared input: the reference data if we have it,
    // otherwise a fixed ramp (0.0, 0.1, 0.2, ...) so the output isn't trivial.
    let mut inputs = HashMap::new();
    for spec in &model.inputs {
        let size = spec.shape.total_size();
        let data = match &reference {
            Some(r) => r.get(&r.inputs, &spec.name, size)?,
            None => (0..size).map(|i| (i % 10) as f32 / 10.0).collect(),
        };
        inputs.insert(spec.name.clone(), Tensor::new(data, spec.shape.clone()));
    }

    let outputs = model.forward(inputs)?;

    let mut worst = 0.0f32;
    for spec in &model.outputs {
        let values = outputs[&spec.name].to_vec();
        let shown: Vec<String> = values.iter().take(8).map(|v| format!("{v:.4}")).collect();
        let more = if values.len() > 8 { ", ..." } else { "" };
        println!("{} {:?}: [{}{}]", spec.name, spec.shape.dims(), shown.join(", "), more);

        if let Some(r) = &reference {
            let expected = r.get(&r.outputs, &spec.name, values.len())?;
            for (got, want) in values.iter().zip(&expected) {
                worst = worst.max((got - want).abs());
            }
        }
    }

    if reference.is_some() {
        println!("Largest difference from the reference: {worst:.2e}");
        if worst > 1e-4 {
            return Err(format!("outputs differ from the reference by {worst:.2e} (> 1e-4)").into());
        }
        println!("Matches the reference.");
    }
    Ok(())
}

/// Reference inputs and outputs written by the walkthrough scripts.
struct Reference {
    inputs: HashMap<String, Vec<f32>>,
    outputs: HashMap<String, Vec<f32>>,
}

impl Reference {
    fn load(path: &str) -> Result<Self, Box<dyn Error>> {
        let value: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let section = |key: &str| -> Result<HashMap<String, Vec<f32>>, Box<dyn Error>> {
            let map = value[key].as_object().ok_or(format!("{path}: no \"{key}\" object"))?;
            map.iter()
                .map(|(name, list)| {
                    let values = list
                        .as_array()
                        .ok_or(format!("{path}: {key}.{name} is not a list"))?
                        .iter()
                        .map(|v| v.as_f64().map(|f| f as f32).ok_or("non-numeric value"))
                        .collect::<Result<Vec<f32>, _>>()?;
                    Ok((name.clone(), values))
                })
                .collect()
        };
        Ok(Reference { inputs: section("inputs")?, outputs: section("outputs")? })
    }

    fn get(&self, map: &HashMap<String, Vec<f32>>, name: &str, size: usize) -> Result<Vec<f32>, Box<dyn Error>> {
        let values = map.get(name).ok_or(format!("reference has no tensor '{name}'"))?;
        if values.len() != size {
            return Err(format!("reference '{name}' has {} values, model expects {size}", values.len()).into());
        }
        Ok(values.clone())
    }
}
