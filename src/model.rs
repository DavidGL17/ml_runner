use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::error::Error;
use crate::layers::{IoSpec, Layer, Node};
use crate::tensor::{Tensor, TensorShape};
use serde::{Deserialize, Serialize};

/// A model loaded from the `ml_runner` JSON format (written by the
/// `ml-runner-exporter` Python package). See the [crate docs](crate) for
/// a complete example.
/// The newest JSON model format version this crate understands. The
/// exporter writes the version of the format it produced as
/// `format_version`; [`Model::from_json`] refuses anything newer, so a model
/// that relies on fields this crate doesn't know fails loudly instead of
/// running with those fields silently ignored. Keep in sync with
/// `FORMAT_VERSION` in `ml_runner_exporter/model.py`.
///
/// - 1: base64 `f32` weights (exporter 1.2.0). Models without the field are
///   treated as version 1.
/// - 2: conv2d `pads` for asymmetric padding (exporter 1.3.0).
/// - 3: packed GRU/LSTM weights (`weights_ih`, ... in ONNX gate order),
///   a `direction` on recurrent layers (reverse, bidirectional), and
///   initial-state inputs on RNN/LSTM. Per-gate GRU/LSTM weights from
///   formats 1-2 still load. Also conv2d `group` for grouped / depthwise
///   convs, and the `batch_norm` layer. Also conv2d `kernel_shape` /
///   `strides` / `dilations`, and maxpool / avgpool `kernel_shape` /
///   `strides` / `pads` / `ceil_mode`.
pub const FORMAT_VERSION: u32 = 3;

fn legacy_format_version() -> u32 {
    1
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Model {
    /// The model format version the file was written in (see
    /// [`FORMAT_VERSION`]). Missing in models from exporter 1.2.0, which
    /// count as version 1.
    #[serde(default = "legacy_format_version")]
    pub format_version: u32,
    /// The tensors [`forward`](Model::forward) expects, by name and shape.
    pub inputs: Vec<IoSpec>,
    /// The tensors [`forward`](Model::forward) returns, by name and shape.
    pub outputs: Vec<IoSpec>,
    /// The graph's nodes, in topological order.
    pub nodes: Vec<Node>,
}

/// The largest number of input tensors `op` may read. `Add`, `Mul` and
/// `Concat` are the exceptions to the single-input rule: a residual/skip
/// connection (`x + shortcut(x)`) sums two real computed tensors rather
/// than one tensor plus baked-in constants, and joining feature maps needs
/// every operand at once. The recurrent layers take optional initial
/// states after their sequence input (see `Layer::initial_states`). Every
/// other variant is strictly single-input.
fn max_inputs(op: &Layer) -> usize {
    match op {
        Layer::Add(_) | Layer::Mul(_) | Layer::Concat(_) => usize::MAX,
        _ => 1 + op.initial_states().map_or(0, |(_, count)| count),
    }
}

/// Rejects a node whose input/output count doesn't fit its layer type
/// (see `max_inputs` and `Layer::output_shapes`). A node lists its outputs
/// by position and may leave a slot it doesn't use as `""` (ONNX's
/// convention for an omitted optional output) or drop trailing ones, but
/// it has to name at least one. Likewise, a recurrent layer may leave an
/// initial-state input `""` (an LSTM given only `c_0`); no other input may
/// be empty. Shared by `validate_shapes` and `forward`.
fn check_arity(node: &Node) -> Result<(), Error> {
    let bad_empty_input = node.inputs.iter().enumerate().any(|(i, name)| {
        name.is_empty() && (i == 0 || node.op.initial_states().is_none())
    });
    if node.inputs.is_empty()
        || bad_empty_input
        || node.inputs.len() > max_inputs(&node.op)
        || node.outputs.len() > node.op.output_shapes().len()
        || node.outputs.iter().all(|name| name.is_empty())
    {
        return Err(Error::Arity {
            node: node.id.clone(),
            inputs: node.inputs.len(),
            outputs: node.outputs.len(),
        });
    }
    Ok(())
}

fn unknown(node: &Node, tensor: &str) -> Error {
    Error::UnknownTensor { node: node.id.clone(), tensor: tensor.to_string() }
}

fn mismatch(node: &Node, tensor: &str, expected: &TensorShape, got: &TensorShape) -> Error {
    Error::ShapeMismatch {
        node: node.id.clone(),
        tensor: tensor.to_string(),
        expected: expected.clone(),
        got: got.clone(),
    }
}

/// Checks that the tensor feeding input `position` of `node` has the shape
/// its layer declares for that input. `Concat`'s operands each have their
/// own declared shape, and a recurrent layer's optional initial states
/// (inputs 1 and up) only have to hold `num_directions * hidden_size`
/// elements; every other input must match
/// `Layer::input_shape`. Shared by `validate_shapes` and `forward`.
fn check_input(node: &Node, position: usize, got: &TensorShape) -> Result<(), Error> {
    let tensor = &node.inputs[position];
    match &node.op {
        Layer::Concat(concat) => {
            if concat.input_shapes.len() != node.inputs.len() {
                return Err(Error::ConcatInputs {
                    node: node.id.clone(),
                    declared: concat.input_shapes.len(),
                    wired: node.inputs.len(),
                });
            }
            let expected = &concat.input_shapes[position];
            if got != expected {
                return Err(mismatch(node, tensor, expected, got));
            }
        }
        op if position >= 1 && op.initial_states().is_some() => {
            let (state_size, _) = op.initial_states().expect("checked by the guard");
            if got.total_size() != state_size {
                return Err(Error::InitialStateSize {
                    node: node.id.clone(),
                    tensor: tensor.clone(),
                    expected: state_size,
                    got: got.clone(),
                });
            }
        }
        op => {
            let expected = op.input_shape();
            if *got != expected {
                return Err(mismatch(node, tensor, &expected, got));
            }
        }
    }
    Ok(())
}

impl Model {
    /// Parses a model from the JSON produced by `ml-runner-exporter`, and
    /// checks each node's own parameters (weight lengths, kernel geometry,
    /// axes, ...); call [`validate_shapes`](Model::validate_shapes) to check
    /// how the nodes are wired together too.
    ///
    /// Returns [`Error::UnsupportedFormat`] if the model was written in a
    /// newer format than this crate supports (see [`FORMAT_VERSION`]), and
    /// [`Error::InvalidLayer`] for a node whose parameters are inconsistent.
    pub fn from_json(json_str: &str) -> Result<Self, Error> {
        let model: Model = serde_json::from_str(json_str)?;
        model.check_format_version()?;
        model.check_layer_params()?;
        for node in &model.nodes {
            node.op.prepare();
        }
        Ok(model)
    }

    /// Fails with [`Error::InvalidLayer`] on the first node whose layer
    /// parameters break an invariant its forward pass relies on.
    fn check_layer_params(&self) -> Result<(), Error> {
        for node in &self.nodes {
            node.op
                .validate_params()
                .map_err(|reason| Error::InvalidLayer { node: node.id.clone(), reason })?;
        }
        Ok(())
    }

    /// Fails if `format_version` is outside `1..=FORMAT_VERSION`.
    fn check_format_version(&self) -> Result<(), Error> {
        if (1..=FORMAT_VERSION).contains(&self.format_version) {
            Ok(())
        } else {
            Err(Error::UnsupportedFormat { found: self.format_version, supported: FORMAT_VERSION })
        }
    }

    /// Walks the graph and checks that each node's declared input shapes
    /// match what upstream tensors actually produce. This only looks at
    /// declared shapes, not real data, so it's cheap enough to run right
    /// after loading a model - catching a misconfigured graph (wrong size,
    /// a typo'd tensor name, a conv layer feeding straight into a dense
    /// layer without a Flatten) before any forward pass runs.
    ///
    /// Every `Layer` variant is single-input except `Add`, `Mul`, `Concat`
    /// and the recurrent layers (see `max_inputs`), and single-output except the recurrent
    /// layers (see `Layer::output_shapes`) - a node with any other arity is
    /// rejected here rather than silently truncated. `Add`/`Mul`
    /// operands all share one declared shape, so they're validated through
    /// the generic per-input loop below like any single-input layer;
    /// `Concat`'s operands generally differ, and a recurrent layer's optional
    /// initial states only have to hold `num_directions * hidden_size`
    /// elements, so those get their
    /// own per-position checks instead.
    pub fn validate_shapes(&self) -> Result<(), Error> {
        // Repeated here for models deserialized without `from_json`.
        self.check_format_version()?;
        self.check_layer_params()?;
        let mut shapes: HashMap<String, TensorShape> = self
            .inputs
            .iter()
            .map(|s| (s.name.clone(), s.shape.clone()))
            .collect();

        for node in &self.nodes {
            check_arity(node)?;

            for (position, in_name) in node.inputs.iter().enumerate() {
                // An empty name is an omitted optional input (see `check_arity`).
                if in_name.is_empty() {
                    continue;
                }
                let in_shape = shapes.get(in_name).ok_or_else(|| unknown(node, in_name))?;
                check_input(node, position, in_shape)?;
            }

            for (out_name, out_shape) in node.outputs.iter().zip(node.op.output_shapes()) {
                if !out_name.is_empty() {
                    shapes.insert(out_name.clone(), out_shape);
                }
            }
        }

        for spec in &self.outputs {
            match shapes.get(&spec.name) {
                Some(s) if *s == spec.shape => {}
                Some(s) => {
                    return Err(Error::OutputShape {
                        name: spec.name.clone(),
                        expected: spec.shape.clone(),
                        got: s.clone(),
                    });
                }
                None => return Err(Error::MissingOutput { name: spec.name.clone() }),
            }
        }

        Ok(())
    }

    /// Runs the model. `inputs` maps each name in [`Model::inputs`] to a
    /// tensor of the declared shape. The result maps each name in
    /// [`Model::outputs`] to its tensor.
    ///
    /// Returns an error if an input is missing or has the wrong shape, or
    /// if the graph is malformed.
    pub fn forward(
        &self,
        inputs: HashMap<String, Tensor>,
    ) -> Result<HashMap<String, Tensor>, Error> {
        self.forward_impl(inputs, |_, _| {})
    }

    /// Like `forward`, but also returns how long each node took, indexed
    /// like `self.nodes`. Used by the benchmark binary's `--profile` mode.
    pub fn forward_profiled(
        &self,
        inputs: HashMap<String, Tensor>,
    ) -> Result<(HashMap<String, Tensor>, Vec<Duration>), Error> {
        let mut timings = vec![Duration::ZERO; self.nodes.len()];
        let outputs = self.forward_impl(inputs, |i, d| timings[i] = d)?;
        Ok((outputs, timings))
    }

    /// The shared forward pass. `on_node(index, elapsed)` is called after
    /// each node runs; the plain `forward` passes a no-op. The clock read
    /// per node stays either way (tens of nanoseconds, against
    /// microseconds for even the cheapest node).
    fn forward_impl(
        &self,
        mut inputs: HashMap<String, Tensor>,
        mut on_node: impl FnMut(usize, Duration),
    ) -> Result<HashMap<String, Tensor>, Error> {
        // The index of the last node reading each tensor, so a tensor can be
        // freed as soon as nothing else needs it (keeping peak memory near
        // the largest few live activations, not the sum of all of them), and
        // so a node that is its last reader can take it over by value.
        // Model outputs are never freed.
        let mut last_use: HashMap<&str, usize> = HashMap::new();
        for (index, node) in self.nodes.iter().enumerate() {
            for name in &node.inputs {
                last_use.insert(name.as_str(), index);
            }
        }
        for spec in &self.outputs {
            last_use.insert(spec.name.as_str(), usize::MAX);
        }

        // Sanity-check the caller handed us exactly what the graph declares.
        let mut env: HashMap<&str, Tensor> = HashMap::with_capacity(self.inputs.len() + self.nodes.len());
        for spec in &self.inputs {
            let t = inputs
                .remove(&spec.name)
                .ok_or_else(|| Error::MissingInput { name: spec.name.clone() })?;
            let got = t.shape();
            if got != spec.shape {
                return Err(Error::InputShape {
                    name: spec.name.clone(),
                    expected: spec.shape.clone(),
                    got,
                });
            }
            // Kernels read their input as one contiguous row-major slice.
            let t = if t.data.is_standard_layout() {
                t
            } else {
                Tensor::from_array(t.data.as_standard_layout().into_owned())
            };
            env.insert(spec.name.as_str(), t);
        }


        for (index, node) in self.nodes.iter().enumerate() {
            check_arity(node)?;
            let start = Instant::now();

            // The kernels assert their input shapes; check them here so a
            // model that skipped `validate_shapes` gets an error, not a panic.
            for (position, name) in node.inputs.iter().enumerate() {
                if name.is_empty() {
                    continue;
                }
                let tensor = env.get(name.as_str()).ok_or_else(|| unknown(node, name))?;
                check_input(node, position, &tensor.shape())?;
            }

            // Hand the first input over by value when this node is its last
            // reader (and doesn't read it twice), so layers that can work in
            // place (activations, Add, Mul, reshapes) skip copying it.
            let first = node.inputs[0].as_str();
            let take_first = node.op.supports_owned_input()
                && last_use.get(first) == Some(&index)
                && !node.inputs[1..].iter().any(|name| name == first);

            let outs = if take_first {
                let first_tensor = env.remove(first).ok_or_else(|| unknown(node, first))?;
                let rest: Vec<&Tensor> = node.inputs[1..]
                    .iter()
                    .map(|name| env.get(name.as_str()).ok_or_else(|| unknown(node, name)))
                    .collect::<Result<_, _>>()?;
                vec![node.op.forward_owned(first_tensor, &rest)]
            } else {
                // An empty name is an omitted optional input (see `check_arity`).
                let in_tensors: Vec<Option<&Tensor>> = node
                    .inputs
                    .iter()
                    .map(|name| match name.as_str() {
                        "" => Ok(None),
                        name => env.get(name).map(Some).ok_or_else(|| unknown(node, name)),
                    })
                    .collect::<Result<_, _>>()?;
                node.op.forward_all(&in_tensors)
            };

            for name in &node.inputs {
                if last_use.get(name.as_str()) == Some(&index) {
                    env.remove(name.as_str());
                }
            }
            // Keep only outputs something reads (or that the model returns).
            for (out_name, out) in node.outputs.iter().zip(outs) {
                if last_use.contains_key(out_name.as_str()) {
                    env.insert(out_name.as_str(), out);
                }
            }
            on_node(index, start.elapsed());
        }

        self.outputs
            .iter()
            .map(|spec| {
                let t = env
                    .remove(spec.name.as_str())
                    .ok_or_else(|| Error::MissingOutput { name: spec.name.clone() })?;
                let got = t.shape();
                if got != spec.shape {
                    return Err(Error::OutputShape {
                        name: spec.name.clone(),
                        expected: spec.shape.clone(),
                        got,
                    });
                }
                Ok((spec.name.clone(), t))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn json_with_version(version: Option<&str>) -> String {
        let field = version.map(|v| format!(r#""format_version": {v},"#)).unwrap_or_default();
        format!(
            r#"{{ {field} "inputs": [{{ "name": "x", "shape": {{ "Flat": 1 }} }}],
                "outputs": [{{ "name": "x", "shape": {{ "Flat": 1 }} }}], "nodes": [] }}"#
        )
    }

    #[test]
    fn format_version_missing_is_legacy_and_loads() {
        let model = Model::from_json(&json_with_version(None)).unwrap();
        assert_eq!(model.format_version, 1);
        model.validate_shapes().unwrap();
    }

    #[test]
    fn format_version_current_loads() {
        let model = Model::from_json(&json_with_version(Some(&FORMAT_VERSION.to_string()))).unwrap();
        assert_eq!(model.format_version, FORMAT_VERSION);
    }

    #[test]
    fn format_version_newer_is_rejected() {
        let newer = (FORMAT_VERSION + 1).to_string();
        let err = Model::from_json(&json_with_version(Some(&newer))).unwrap_err();
        assert!(
            matches!(err, Error::UnsupportedFormat { found, supported }
                if found == FORMAT_VERSION + 1 && supported == FORMAT_VERSION),
            "{err}"
        );
        assert!(err.to_string().contains("upgrade the ml_runner crate"), "{err}");
    }

    #[test]
    fn format_version_zero_is_rejected() {
        let err = Model::from_json(&json_with_version(Some("0"))).unwrap_err();
        assert!(matches!(err, Error::UnsupportedFormat { found: 0, .. }), "{err}");
    }

    #[test]
    fn format_version_checked_by_validate_shapes_too() {
        let newer = (FORMAT_VERSION + 1).to_string();
        let model: Model = serde_json::from_str(&json_with_version(Some(&newer))).unwrap();
        assert!(matches!(model.validate_shapes(), Err(Error::UnsupportedFormat { .. })));
    }

    #[test]
    fn format_version_round_trips() {
        let model = Model::from_json(&json_with_version(None)).unwrap();
        let back = serde_json::to_string(&model).unwrap();
        assert!(back.contains(r#""format_version":1"#), "{back}");
    }

    #[test]
    fn test_model_from_json() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 1 } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
            "nodes": [
                {
                    "id": "dense1",
                    "inputs": ["input"],
                    "outputs": ["output"],
                    "type": "dense",
                    "input_size": 1,
                    "output_size": 1,
                    "weights": "AAAAQA==",
                    "bias": "AACAPw=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        assert_eq!(model.inputs.len(), 1);
        assert_eq!(model.inputs[0].name, "input");
        assert_eq!(model.inputs[0].shape, TensorShape::Flat(1));
        assert_eq!(model.outputs.len(), 1);
        assert_eq!(model.outputs[0].name, "output");
        assert_eq!(model.outputs[0].shape, TensorShape::Flat(1));
        assert_eq!(model.nodes.len(), 1);
    }

    #[test]
    fn test_model_forward_single_dense() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 1 } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
            "nodes": [
                {
                    "id": "dense1",
                    "inputs": ["input"],
                    "outputs": ["output"],
                    "type": "dense",
                    "input_size": 1,
                    "output_size": 1,
                    "weights": "AAAAQA==",
                    "bias": "AACAPw=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        let mut inputs = HashMap::new();
        inputs.insert(
            "input".to_string(),
            Tensor::new(vec![0.5], TensorShape::Flat(1)),
        );
        let outputs = model.forward(inputs).unwrap();
        // (0.5 * 2.0) + 1.0 = 2.0
        assert_eq!(outputs["output"].to_vec(), vec![2.0]);
    }

    #[test]
    fn test_model_forward_multi_layer() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 2 } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
            "nodes": [
                {
                    "id": "dense1",
                    "inputs": ["input"],
                    "outputs": ["hidden"],
                    "type": "dense",
                    "input_size": 2,
                    "output_size": 2,
                    "weights": "AAAAPwAAAD8AAAA/AAAAPw==",
                    "bias": "AAAAAAAAAAA="
                },
                {
                    "id": "dense2",
                    "inputs": ["hidden"],
                    "outputs": ["output"],
                    "type": "dense",
                    "input_size": 2,
                    "output_size": 1,
                    "weights": "AACAPwAAgD8=",
                    "bias": "AAAAPw=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        let mut inputs = HashMap::new();
        inputs.insert(
            "input".to_string(),
            Tensor::new(vec![1.0, 1.0], TensorShape::Flat(2)),
        );
        let outputs = model.forward(inputs).unwrap();
        // Layer 1: [0.5*1 + 0.5*1, 0.5*1 + 0.5*1] = [1.0, 1.0]
        // Layer 2: [1.0*1 + 1.0*1 + 0.5] = [2.5]
        assert_eq!(outputs["output"].to_vec(), vec![2.5]);
    }

    #[test]
    fn test_model_forward_with_activation() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 2 } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
            "nodes": [
                {
                    "id": "dense1",
                    "inputs": ["input"],
                    "outputs": ["hidden"],
                    "type": "dense",
                    "input_size": 2,
                    "output_size": 2,
                    "weights": "AAAAPwAAAD8AAAA/AAAAPw==",
                    "bias": "AAAAAAAAAAA="
                },
                {
                    "id": "relu1",
                    "inputs": ["hidden"],
                    "outputs": ["hidden_act"],
                    "type": "activation",
                    "activation_type": "relu",
                    "shape": { "Flat": 2 }
                },
                {
                    "id": "dense2",
                    "inputs": ["hidden_act"],
                    "outputs": ["output"],
                    "type": "dense",
                    "input_size": 2,
                    "output_size": 1,
                    "weights": "AACAPwAAgD8=",
                    "bias": "AAAAPw=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        let mut inputs = HashMap::new();
        inputs.insert(
            "input".to_string(),
            Tensor::new(vec![1.0, 1.0], TensorShape::Flat(2)),
        );
        let outputs = model.forward(inputs).unwrap();
        // Layer 1: [1.0, 1.0]; ReLU: no change; Layer 3: 1+1+0.5 = 2.5
        assert_eq!(outputs["output"].to_vec(), vec![2.5]);
    }

    /// Graph whose input is D3 (a Conv2D node first), goes through Flatten
    /// via a named intermediate tensor, and finishes as a flat output.
    #[test]
    fn test_model_forward_conv_then_flatten() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "D3": { "dim1": 1, "dim2": 2, "dim3": 2 } } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
            "nodes": [
                {
                    "id": "conv1",
                    "inputs": ["input"],
                    "outputs": ["conv_out"],
                    "type": "conv2d",
                    "kernel_size": 2,
                    "stride": 1,
                    "padding": 0,
                    "input_channels": 1,
                    "output_channels": 1,
                    "height": 2,
                    "width": 2,
                    "weights": "AACAPwAAgD8AAIA/AACAPw==",
                    "bias": "AAAAAA=="
                },
                {
                    "id": "flatten1",
                    "inputs": ["conv_out"],
                    "outputs": ["output"],
                    "type": "flatten",
                    "shape": { "D3": { "dim1": 1, "dim2": 1, "dim3": 1 } }
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        assert!(model.validate_shapes().is_ok());

        let mut inputs = HashMap::new();
        inputs.insert(
            "input".to_string(),
            Tensor::new(
                vec![1.0, 2.0, 3.0, 4.0],
                TensorShape::D3 {
                    dim1: 1,
                    dim2: 2,
                    dim3: 2,
                },
            ),
        );
        let outputs = model.forward(inputs).unwrap();
        // conv2d sums the whole 2x2 window with an all-ones kernel: 1+2+3+4 = 10
        assert_eq!(outputs["output"].to_vec(), vec![10.0]);
    }

    /// Two independent single-input/single-output chains sharing one
    /// `Model`, each with its own named model input and output. No merge
    /// layer involved - this exercises the actual capability this change
    /// adds at the graph level (multiple named inputs/outputs), without
    /// needing any individual `Layer` to become multi-input.
    #[test]
    fn test_model_forward_multiple_independent_branches() {
        let json = r#"
        {
            "inputs": [
                { "name": "input_a", "shape": { "Flat": 1 } },
                { "name": "input_b", "shape": { "Flat": 1 } }
            ],
            "outputs": [
                { "name": "output_a", "shape": { "Flat": 1 } },
                { "name": "output_b", "shape": { "Flat": 1 } }
            ],
            "nodes": [
                {
                    "id": "branch_a",
                    "inputs": ["input_a"],
                    "outputs": ["output_a"],
                    "type": "dense",
                    "input_size": 1,
                    "output_size": 1,
                    "weights": "AAAAQA==",
                    "bias": "AAAAAA=="
                },
                {
                    "id": "branch_b",
                    "inputs": ["input_b"],
                    "outputs": ["output_b"],
                    "type": "dense",
                    "input_size": 1,
                    "output_size": 1,
                    "weights": "AAAgQQ==",
                    "bias": "AACAPw=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        assert!(model.validate_shapes().is_ok());

        let mut inputs = HashMap::new();
        inputs.insert(
            "input_a".to_string(),
            Tensor::new(vec![3.0], TensorShape::Flat(1)),
        );
        inputs.insert(
            "input_b".to_string(),
            Tensor::new(vec![3.0], TensorShape::Flat(1)),
        );

        let outputs = model.forward(inputs).unwrap();
        assert_eq!(outputs["output_a"].to_vec(), vec![6.0]); // 3*2 + 0
        assert_eq!(outputs["output_b"].to_vec(), vec![31.0]); // 3*10 + 1
    }

    #[test]
    fn test_model_forward_missing_input_returns_err() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 1 } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
            "nodes": []
        }
        "#;
        let model = Model::from_json(json).unwrap();
        let err = model.forward(HashMap::new()).unwrap_err();
        assert!(matches!(err, Error::MissingInput { ref name } if name == "input"), "{err}");
    }

    #[test]
    fn test_model_forward_wrong_input_shape_returns_err() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 2 } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
            "nodes": [
                {
                    "id": "dense1",
                    "inputs": ["input"],
                    "outputs": ["output"],
                    "type": "dense",
                    "input_size": 2,
                    "output_size": 1,
                    "weights": "AACAPwAAgD8=",
                    "bias": "AAAAAA=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        let mut inputs = HashMap::new();
        inputs.insert(
            "input".to_string(),
            Tensor::new(vec![1.0], TensorShape::Flat(1)), // wrong size
        );
        let err = model.forward(inputs).unwrap_err();
        assert!(matches!(err, Error::InputShape { ref name, .. } if name == "input"), "{err}");
    }

    #[test]
    fn test_model_forward_wrong_output_shape_returns_err() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 1 } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 2 } }],
            "nodes": [
                {
                    "id": "dense1",
                    "inputs": ["input"],
                    "outputs": ["output"],
                    "type": "dense",
                    "input_size": 1,
                    "output_size": 1,
                    "weights": "AACAPw==",
                    "bias": "AAAAAA=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        let mut inputs = HashMap::new();
        inputs.insert(
            "input".to_string(),
            Tensor::new(vec![1.0], TensorShape::Flat(1)),
        );
        let err = model.forward(inputs).unwrap_err();
        assert!(matches!(err, Error::OutputShape { ref name, .. } if name == "output"), "{err}");
    }

    #[test]
    fn test_validate_shapes_ok() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 2 } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
            "nodes": [
                {
                    "id": "dense1",
                    "inputs": ["input"],
                    "outputs": ["output"],
                    "type": "dense",
                    "input_size": 2,
                    "output_size": 1,
                    "weights": "AACAPwAAgD8=",
                    "bias": "AAAAAA=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        assert!(model.validate_shapes().is_ok());
    }

    #[test]
    fn test_validate_shapes_catches_mismatched_node_chain() {
        // dense1 outputs size 2, but dense2 expects size 3 - this would
        // previously only be caught mid-forward-pass via a panic.
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 2 } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
            "nodes": [
                {
                    "id": "dense1",
                    "inputs": ["input"],
                    "outputs": ["hidden"],
                    "type": "dense",
                    "input_size": 2,
                    "output_size": 2,
                    "weights": "AACAPwAAgD8AAIA/AACAPw==",
                    "bias": "AAAAAAAAAAA="
                },
                {
                    "id": "dense2",
                    "inputs": ["hidden"],
                    "outputs": ["output"],
                    "type": "dense",
                    "input_size": 3,
                    "output_size": 1,
                    "weights": "AACAPwAAgD8AAIA/",
                    "bias": "AAAAAA=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        assert!(model.validate_shapes().is_err());
    }

    #[test]
    fn test_validate_shapes_catches_undefined_input_tensor() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 1 } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
            "nodes": [
                {
                    "id": "dense1",
                    "inputs": ["typo_input"],
                    "outputs": ["output"],
                    "type": "dense",
                    "input_size": 1,
                    "output_size": 1,
                    "weights": "AACAPw==",
                    "bias": "AAAAAA=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        let err = model.validate_shapes().unwrap_err();
        assert!(matches!(err, Error::UnknownTensor { ref tensor, .. } if tensor == "typo_input"), "{err}");
    }

    #[test]
    fn test_validate_shapes_catches_output_never_produced() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 1 } }],
            "outputs": [{ "name": "missing_output", "shape": { "Flat": 1 } }],
            "nodes": [
                {
                    "id": "dense1",
                    "inputs": ["input"],
                    "outputs": ["output"],
                    "type": "dense",
                    "input_size": 1,
                    "output_size": 1,
                    "weights": "AACAPw==",
                    "bias": "AAAAAA=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        let err = model.validate_shapes().unwrap_err();
        assert!(matches!(err, Error::MissingOutput { ref name } if name == "missing_output"), "{err}");
    }

    /// A node with more than one input still isn't supported by any
    /// `Layer` variant except `Add` - `dense` here should fail loudly at
    /// validation time rather than silently dropping extra tensor names.
    #[test]
    fn test_validate_shapes_rejects_multi_input_node_for_non_add_layer() {
        let json = r#"
        {
            "inputs": [
                { "name": "a", "shape": { "Flat": 1 } },
                { "name": "b", "shape": { "Flat": 1 } }
            ],
            "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
            "nodes": [
                {
                    "id": "merge",
                    "inputs": ["a", "b"],
                    "outputs": ["output"],
                    "type": "dense",
                    "input_size": 1,
                    "output_size": 1,
                    "weights": "AACAPw==",
                    "bias": "AAAAAA=="
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        let err = model.validate_shapes().unwrap_err();
        assert!(matches!(err, Error::Arity { .. }), "{err}");
    }

    /// The motivating case: a residual/skip connection, where an `Add`
    /// node reads two real upstream tensors of the same shape rather than
    /// one tensor plus baked-in constants.
    #[test]
    fn test_validate_shapes_and_forward_accept_two_input_add() {
        let json = r#"
        {
            "inputs": [{ "name": "input", "shape": { "Flat": 2 } }],
            "outputs": [{ "name": "output", "shape": { "Flat": 2 } }],
            "nodes": [
                {
                    "id": "branch",
                    "inputs": ["input"],
                    "outputs": ["branch_out"],
                    "type": "dense",
                    "input_size": 2,
                    "output_size": 2,
                    "weights": "AACAPwAAAAAAAAAAAACAPw==",
                    "bias": "AAAAAAAAAAA="
                },
                {
                    "id": "residual_add",
                    "inputs": ["input", "branch_out"],
                    "outputs": ["output"],
                    "type": "add",
                    "shape": { "Flat": 2 },
                    "constants": []
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        assert!(model.validate_shapes().is_ok());

        let mut inputs = HashMap::new();
        inputs.insert(
            "input".to_string(),
            Tensor::new(vec![3.0, 4.0], TensorShape::Flat(2)),
        );

        let outputs = model.forward(inputs).unwrap();
        // branch_out = identity(input) = [3, 4]; output = input + branch_out = [6, 8]
        assert_eq!(outputs["output"].to_vec(), vec![6.0, 8.0]);
    }

    /// A 3+-input `Add` node is also accepted, even though real ONNX
    /// graphs only ever emit binary `Add`s - the arity check is `> 1`,
    /// not `== 2`, so this documents it isn't artificially capped there.
    #[test]
    fn test_validate_shapes_accepts_three_input_add() {
        let json = r#"
        {
            "inputs": [
                { "name": "a", "shape": { "Flat": 2 } },
                { "name": "b", "shape": { "Flat": 2 } },
                { "name": "c", "shape": { "Flat": 2 } }
            ],
            "outputs": [{ "name": "output", "shape": { "Flat": 2 } }],
            "nodes": [
                {
                    "id": "sum3",
                    "inputs": ["a", "b", "c"],
                    "outputs": ["output"],
                    "type": "add",
                    "shape": { "Flat": 2 },
                    "constants": []
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        assert!(model.validate_shapes().is_ok());
    }

    /// The motivating case for `Concat`: operands with *different* shapes
    /// (unlike `Add`, where every operand must match one declared shape).
    #[test]
    fn test_validate_shapes_and_forward_accept_concat_with_differently_shaped_inputs() {
        let json = r#"
        {
            "inputs": [
                { "name": "a", "shape": { "Flat": 2 } },
                { "name": "b", "shape": { "Flat": 1 } }
            ],
            "outputs": [{ "name": "output", "shape": { "Flat": 3 } }],
            "nodes": [
                {
                    "id": "join",
                    "inputs": ["a", "b"],
                    "outputs": ["output"],
                    "type": "concat",
                    "axis": 0,
                    "input_shapes": [{ "Flat": 2 }, { "Flat": 1 }],
                    "output_shape": { "Flat": 3 }
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        assert!(model.validate_shapes().is_ok());

        let mut inputs = HashMap::new();
        inputs.insert(
            "a".to_string(),
            Tensor::new(vec![1.0, 2.0], TensorShape::Flat(2)),
        );
        inputs.insert("b".to_string(), Tensor::new(vec![3.0], TensorShape::Flat(1)));

        let outputs = model.forward(inputs).unwrap();
        assert_eq!(outputs["output"].to_vec(), vec![1.0, 2.0, 3.0]);
    }

    /// `Concat` validates each input position against its *own* declared
    /// shape rather than one shared shape - a mismatch on just the second
    /// operand should still be caught.
    #[test]
    fn test_validate_shapes_catches_concat_operand_shape_mismatch() {
        let json = r#"
        {
            "inputs": [
                { "name": "a", "shape": { "Flat": 2 } },
                { "name": "b", "shape": { "Flat": 5 } }
            ],
            "outputs": [{ "name": "output", "shape": { "Flat": 3 } }],
            "nodes": [
                {
                    "id": "join",
                    "inputs": ["a", "b"],
                    "outputs": ["output"],
                    "type": "concat",
                    "axis": 0,
                    "input_shapes": [{ "Flat": 2 }, { "Flat": 1 }],
                    "output_shape": { "Flat": 3 }
                }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        let err = model.validate_shapes().unwrap_err();
        assert!(matches!(err, Error::ShapeMismatch { ref tensor, .. } if tensor == "b"), "{err}");
    }

    fn gru_with_state_json(state_size: usize) -> String {
        format!(
            r#"{{
            "inputs": [
                {{ "name": "x", "shape": {{ "D2": {{ "dim1": 1, "dim2": 1 }} }} }},
                {{ "name": "h0", "shape": {{ "Flat": {state_size} }} }}
            ],
            "outputs": [{{ "name": "h", "shape": {{ "Flat": 1 }} }}],
            "nodes": [{{
                "id": "gru", "inputs": ["x", "h0"], "outputs": ["h"], "type": "gru",
                "seq_len": 1, "input_size": 1, "hidden_size": 1,
                "weights_ir": "AAAAAA==", "weights_hr": "AAAAAA==", "bias_ir": "AAAAAA==", "bias_hr": "AAAAAA==",
                "weights_iz": "AAAAAA==", "weights_hz": "AAAAAA==", "bias_iz": "AAAAAA==", "bias_hz": "AAAAAA==",
                "weights_in": "AAAAAA==", "weights_hn": "AAAAAA==", "bias_in": "AAAAAA==", "bias_hn": "AAAAAA=="
            }}]
        }}"#
        )
    }

    /// A GRU's optional second input is its initial hidden state.
    #[test]
    fn test_gru_initial_state_input() {
        let model = Model::from_json(&gru_with_state_json(1)).unwrap();
        model.validate_shapes().unwrap();

        let mut inputs = HashMap::new();
        inputs.insert("x".to_string(), Tensor::new(vec![1.0], TensorShape::D2 { dim1: 1, dim2: 1 }));
        inputs.insert("h0".to_string(), Tensor::new(vec![3.0], TensorShape::Flat(1)));
        // all-zero weights: h_1 = 0.5 * 0 + 0.5 * h_0
        assert_eq!(model.forward(inputs).unwrap()["h"].to_vec(), vec![1.5]);
    }

    #[test]
    fn test_validate_shapes_rejects_wrong_gru_initial_state_size() {
        let model = Model::from_json(&gru_with_state_json(2)).unwrap();
        let err = model.validate_shapes().unwrap_err();
        assert!(matches!(err, Error::InitialStateSize { ref tensor, .. } if tensor == "h0"), "{err}");
    }

    /// A one-unit, two-step LSTM with every weight zero and only the
    /// candidate bias set, so each gate is sigmoid(0) = 0.5 and the
    /// candidate is tanh(1). `outputs` is spliced in as the node's JSON
    /// `outputs` list, `model_outputs` as the model's.
    fn lstm_json(return_sequences: bool, outputs: &str, model_outputs: &str) -> String {
        format!(
            r#"{{
            "inputs": [{{ "name": "x", "shape": {{ "D2": {{ "dim1": 2, "dim2": 1 }} }} }}],
            "outputs": [{model_outputs}],
            "nodes": [{{
                "id": "lstm", "inputs": ["x"], "outputs": [{outputs}], "type": "lstm",
                "seq_len": 2, "input_size": 1, "hidden_size": 1, "return_sequences": {return_sequences},
                "weights_ii": "AAAAAA==", "weights_hi": "AAAAAA==", "bias_ii": "AAAAAA==", "bias_hi": "AAAAAA==",
                "weights_if": "AAAAAA==", "weights_hf": "AAAAAA==", "bias_if": "AAAAAA==", "bias_hf": "AAAAAA==",
                "weights_ig": "AAAAAA==", "weights_hg": "AAAAAA==", "bias_ig": "AACAPw==", "bias_hg": "AAAAAA==",
                "weights_io": "AAAAAA==", "weights_ho": "AAAAAA==", "bias_io": "AAAAAA==", "bias_ho": "AAAAAA=="
            }}]
        }}"#
        )
    }

    fn lstm_input() -> HashMap<String, Tensor> {
        let mut inputs = HashMap::new();
        inputs.insert("x".to_string(), Tensor::new(vec![0.0, 0.0], TensorShape::D2 { dim1: 2, dim2: 1 }));
        inputs
    }

    /// A recurrent node can wire its sequence output, final hidden state
    /// and final cell state all at once.
    #[test]
    fn test_lstm_exposes_sequence_hidden_and_cell_outputs() {
        let json = lstm_json(
            true,
            r#""y", "y_h", "y_c""#,
            r#"{ "name": "y", "shape": { "D2": { "dim1": 2, "dim2": 1 } } },
               { "name": "y_h", "shape": { "Flat": 1 } },
               { "name": "y_c", "shape": { "Flat": 1 } }"#,
        );
        let model = Model::from_json(&json).unwrap();
        model.validate_shapes().unwrap();
        let outputs = model.forward(lstm_input()).unwrap();

        // c_t = 0.5 * c_{t-1} + 0.5 * tanh(1), h_t = 0.5 * tanh(c_t)
        let g = 1.0f32.tanh();
        let c1 = 0.5 * g;
        let c2 = 0.5 * c1 + 0.5 * g;
        let (h1, h2) = (0.5 * c1.tanh(), 0.5 * c2.tanh());
        assert_abs_diff_eq!(outputs["y"].to_vec().as_slice(), [h1, h2].as_slice(), epsilon = 1e-6);
        assert_abs_diff_eq!(outputs["y_h"].to_vec()[0], h2, epsilon = 1e-6);
        assert_abs_diff_eq!(outputs["y_c"].to_vec()[0], c2, epsilon = 1e-6);
    }

    /// Unused output slots can be left as "" - here only the final cell
    /// state is wired.
    #[test]
    fn test_lstm_skips_empty_output_slots() {
        let json = lstm_json(false, r#""", "", "y_c""#, r#"{ "name": "y_c", "shape": { "Flat": 1 } }"#);
        let model = Model::from_json(&json).unwrap();
        model.validate_shapes().unwrap();
        let outputs = model.forward(lstm_input()).unwrap();
        assert_eq!(outputs.len(), 1);
        let g = 1.0f32.tanh();
        assert_abs_diff_eq!(outputs["y_c"].to_vec()[0], 0.75 * g, epsilon = 1e-6);
    }

    #[test]
    fn test_validate_shapes_rejects_extra_outputs() {
        let json = lstm_json(false, r#""a", "b", "c", "d""#, r#"{ "name": "a", "shape": { "Flat": 1 } }"#);
        let err = Model::from_json(&json).unwrap().validate_shapes().unwrap_err();
        assert!(matches!(err, Error::Arity { .. }), "{err}");
    }

    #[test]
    fn test_validate_shapes_rejects_node_with_no_named_output() {
        let json = lstm_json(false, r#""", """#, r#"{ "name": "a", "shape": { "Flat": 1 } }"#);
        let err = Model::from_json(&json).unwrap().validate_shapes().unwrap_err();
        assert!(matches!(err, Error::Arity { .. }), "{err}");
    }

    /// The extra output's declared shape (`Flat(hidden)`) is what
    /// `validate_shapes` checks downstream consumers against.
    #[test]
    fn test_validate_shapes_checks_extra_output_shape() {
        let json = lstm_json(
            true,
            r#""y", "y_h""#,
            r#"{ "name": "y_h", "shape": { "D2": { "dim1": 2, "dim2": 1 } } }"#,
        );
        let err = Model::from_json(&json).unwrap().validate_shapes().unwrap_err();
        assert!(matches!(err, Error::OutputShape { ref name, .. } if name == "y_h"), "{err}");
    }

    /// `a` is read by an in-place-capable layer (`tanh`) and again later by
    /// the Add, and is also a model output: the executor must not hand it
    /// over by value to `tanh`, nor free it.
    #[test]
    fn test_forward_keeps_tensors_still_needed_later() {
        let json = r#"
        {
            "inputs": [{ "name": "x", "shape": { "Flat": 3 } }],
            "outputs": [
                { "name": "out", "shape": { "Flat": 3 } },
                { "name": "a", "shape": { "Flat": 3 } }
            ],
            "nodes": [
                { "id": "relu", "inputs": ["x"], "outputs": ["a"], "type": "activation",
                  "activation_type": "relu", "shape": { "Flat": 3 } },
                { "id": "tanh", "inputs": ["a"], "outputs": ["b"], "type": "activation",
                  "activation_type": "tanh", "shape": { "Flat": 3 } },
                { "id": "sum", "inputs": ["a", "b"], "outputs": ["out"], "type": "add",
                  "shape": { "Flat": 3 }, "constants": [] }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        model.validate_shapes().unwrap();
        let mut inputs = HashMap::new();
        inputs.insert("x".to_string(), Tensor::new(vec![-1.0, 0.5, 2.0], TensorShape::Flat(3)));
        let outputs = model.forward(inputs).unwrap();

        let a = [0.0f32, 0.5, 2.0];
        assert_eq!(outputs["a"].to_vec(), a.to_vec());
        for (got, x) in outputs["out"].to_vec().iter().zip(a) {
            assert_abs_diff_eq!(*got, x + x.tanh(), epsilon = 1e-6);
        }
    }

    /// A node reading the same tensor twice (`x * x`) can't take it over by
    /// value even when it is that tensor's last reader.
    #[test]
    fn test_forward_same_tensor_twice_in_one_node() {
        let json = r#"
        {
            "inputs": [{ "name": "x", "shape": { "Flat": 2 } }],
            "outputs": [{ "name": "y", "shape": { "Flat": 2 } }],
            "nodes": [
                { "id": "square", "inputs": ["x", "x"], "outputs": ["y"], "type": "mul",
                  "shape": { "Flat": 2 }, "constants": [] }
            ]
        }
        "#;
        let model = Model::from_json(json).unwrap();
        let mut inputs = HashMap::new();
        inputs.insert("x".to_string(), Tensor::new(vec![3.0, -2.0], TensorShape::Flat(2)));
        assert_eq!(model.forward(inputs).unwrap()["y"].to_vec(), vec![9.0, 4.0]);
    }

    /// A one-unit, one-step bidirectional LSTM in the packed format 3
    /// layout, every weight zero, so each gate is sigmoid(0) = 0.5 and the
    /// candidate tanh(0) = 0: c_1 = 0.5 * c_0 and h_1 = 0.5 * tanh(c_1) per
    /// direction. `inputs` is spliced in as the node's JSON `inputs` list.
    fn packed_bilstm_json(inputs: &str, state_size: usize) -> String {
        let zeros = crate::weights::encode_base64(&[0.0; 8]);
        format!(
            r#"{{
            "format_version": 3,
            "inputs": [
                {{ "name": "x", "shape": {{ "D2": {{ "dim1": 1, "dim2": 1 }} }} }},
                {{ "name": "h0", "shape": {{ "Flat": {state_size} }} }},
                {{ "name": "c0", "shape": {{ "D2": {{ "dim1": 2, "dim2": 1 }} }} }}
            ],
            "outputs": [{{ "name": "y_c", "shape": {{ "D2": {{ "dim1": 2, "dim2": 1 }} }} }}],
            "nodes": [{{
                "id": "lstm", "inputs": [{inputs}], "outputs": ["", "", "y_c"], "type": "lstm",
                "seq_len": 1, "input_size": 1, "hidden_size": 1, "direction": "bidirectional",
                "weights_ih": "{zeros}", "weights_hh": "{zeros}", "bias_ih": "{zeros}", "bias_hh": "{zeros}"
            }}]
        }}"#
        )
    }

    fn bilstm_inputs(h0_size: usize) -> HashMap<String, Tensor> {
        let mut inputs = HashMap::new();
        inputs.insert("x".to_string(), Tensor::new(vec![0.0], TensorShape::D2 { dim1: 1, dim2: 1 }));
        inputs.insert("h0".to_string(), Tensor::new(vec![0.0; h0_size], TensorShape::Flat(h0_size)));
        inputs.insert("c0".to_string(), Tensor::new(vec![2.0, -4.0], TensorShape::D2 { dim1: 2, dim2: 1 }));
        inputs
    }

    /// An LSTM's initial hidden and cell states are its second and third
    /// inputs; each holds `num_directions * hidden_size` values.
    #[test]
    fn test_lstm_initial_state_inputs() {
        let model = Model::from_json(&packed_bilstm_json(r#""x", "h0", "c0""#, 2)).unwrap();
        model.validate_shapes().unwrap();
        assert_eq!(model.forward(bilstm_inputs(2)).unwrap()["y_c"].to_vec(), vec![1.0, -2.0]);
    }

    /// `""` skips the initial hidden state and keeps `c_0` in the third slot.
    #[test]
    fn test_lstm_omitted_initial_hidden_state() {
        let model = Model::from_json(&packed_bilstm_json(r#""x", "", "c0""#, 2)).unwrap();
        model.validate_shapes().unwrap();
        assert_eq!(model.forward(bilstm_inputs(2)).unwrap()["y_c"].to_vec(), vec![1.0, -2.0]);
    }

    #[test]
    fn test_validate_shapes_rejects_wrong_lstm_initial_state_size() {
        // h0 holds 1 value; a bidirectional LSTM needs 2
        let model = Model::from_json(&packed_bilstm_json(r#""x", "h0", "c0""#, 1)).unwrap();
        let err = model.validate_shapes().unwrap_err();
        assert!(matches!(err, Error::InitialStateSize { ref tensor, expected: 2, .. } if tensor == "h0"), "{err}");
    }

    #[test]
    fn test_empty_input_names_only_allowed_for_recurrent_states() {
        for inputs in [r#""", "h0", "c0""#, r#""x", "h0", "c0", "c0""#] {
            let model = Model::from_json(&packed_bilstm_json(inputs, 2)).unwrap();
            assert!(matches!(model.validate_shapes(), Err(Error::Arity { .. })), "{inputs}");
            assert!(matches!(model.forward(bilstm_inputs(2)), Err(Error::Arity { .. })), "{inputs}");
        }
        let json = r#"{
            "inputs": [{ "name": "x", "shape": { "Flat": 1 } }],
            "outputs": [{ "name": "y", "shape": { "Flat": 1 } }],
            "nodes": [{ "id": "add", "inputs": ["x", ""], "outputs": ["y"], "type": "add",
                        "shape": { "Flat": 1 }, "constants": [] }]
        }"#;
        let model = Model::from_json(json).unwrap();
        assert!(matches!(model.validate_shapes(), Err(Error::Arity { .. })));
    }
}
