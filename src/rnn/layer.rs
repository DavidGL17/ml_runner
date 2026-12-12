//! Vanilla (Elman) RNN, GRU and LSTM layers: fields, declared shapes and
//! input validation. The forward passes live in `forward.rs`.
//!
//! All three process a fixed-length sequence timestep by timestep, starting
//! from a zero hidden state (or initial states given as extra node inputs),
//! and - depending on `return_sequences` - output either every timestep's
//! hidden state or just the final one. Their final hidden state (and an
//! LSTM's final cell state) are also available as extra outputs - see each
//! layer's `output_shapes`.
//!
//! Weights are packed the way ONNX stores them: every gate's matrix stacked
//! in one `weights_ih` / `weights_hh` (ONNX gate order: GRU `z, r, n`, LSTM
//! `i, o, f, c`), with the directions of a bidirectional layer stacked in
//! front of that (forward first). Biases follow the same layout. Models
//! written in formats 1 and 2 hold one matrix per GRU/LSTM gate
//! (`weights_ir`, `weights_ii`, ...); those still load, packed at load time
//! (see `GruJson` / `LstmJson`).
//!
//! `TensorShape` is fully static - `Model::validate_shapes` relies on that
//! to check a layer chain without running any data through it - so unlike
//! most RNN implementations, the sequence length here is a fixed part of
//! each layer's config (`seq_len`), not something inferred per call.

use crate::activation::ActivationType;
use crate::tensor::{Tensor, TensorShape};
use crate::validate::{self, Check};
use serde::{Deserialize, Serialize};

fn default_recurrent_activation() -> ActivationType {
    ActivationType::Sigmoid
}

fn default_candidate_activation() -> ActivationType {
    ActivationType::Tanh
}

/// Which way a recurrent layer runs over its sequence (ONNX's `direction`).
/// A bidirectional layer runs a forward and a reverse pass, each with its
/// own weights, and outputs both: its sequence output is
/// `seq_len x 2 x hidden_size` and its final states `2 x hidden_size`
/// (ONNX's layout minus the batch axis, forward direction first).
#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    #[default]
    Forward,
    Reverse,
    Bidirectional,
}

impl Direction {
    pub fn num_directions(self) -> usize {
        match self {
            Direction::Bidirectional => 2,
            Direction::Forward | Direction::Reverse => 1,
        }
    }

    /// Whether pass `d` (0 or 1) walks the sequence from its last step.
    pub(super) fn is_reversed(self, d: usize) -> bool {
        match self {
            Direction::Forward => false,
            Direction::Reverse => true,
            Direction::Bidirectional => d == 1,
        }
    }

    fn is_forward(&self) -> bool {
        *self == Direction::Forward
    }
}

/// The shapes shared by all three layers: the sequence input, the primary
/// output and the final state outputs.
fn sequence_shape(seq_len: usize, width: usize) -> TensorShape {
    TensorShape::D2 { dim1: seq_len, dim2: width }
}

fn state_shape(direction: Direction, hidden_size: usize) -> TensorShape {
    match direction.num_directions() {
        1 => TensorShape::Flat(hidden_size),
        nd => TensorShape::D2 { dim1: nd, dim2: hidden_size },
    }
}

fn primary_shape(seq_len: usize, direction: Direction, hidden_size: usize, return_sequences: bool) -> TensorShape {
    if !return_sequences {
        return state_shape(direction, hidden_size);
    }
    match direction.num_directions() {
        1 => sequence_shape(seq_len, hidden_size),
        nd => TensorShape::D3 { dim1: seq_len, dim2: nd, dim3: hidden_size },
    }
}

/// Checks the sizes and every packed weight/bias length of a layer with
/// `gates` gates (see `crate::validate::recurrent`).
fn check_packed(p: Packed<'_>, gates: usize) -> Check {
    validate::recurrent(
        p.seq_len,
        p.input_size,
        p.hidden_size,
        p.direction.num_directions() * gates,
        p.weights_ih,
        p.weights_hh,
        p.bias_ih,
        p.bias_hh,
    )
}

/// Borrowed view of the fields `check_packed` needs.
#[derive(Clone, Copy)]
struct Packed<'a> {
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    direction: Direction,
    weights_ih: &'a [f32],
    weights_hh: &'a [f32],
    bias_ih: &'a [f32],
    bias_hh: &'a [f32],
}

fn check_input(layer: &str, input: &Tensor, expected: TensorShape) {
    assert_eq!(
        input.shape(),
        expected,
        "Shape mismatch in {layer}: expected {:?}, got {:?}",
        expected,
        input.shape()
    );
}

/// The starting state of every direction (`num_directions * hidden_size`
/// values): zeros, or a copy of an initial-state input (ONNX's
/// `initial_h` / `initial_c`). Only its element count is checked, since
/// the exporter may hand it over with ONNX's leftover size-1 axes.
pub(super) fn initial_state(layer: &str, state: Option<&Tensor>, size: usize) -> Vec<f32> {
    match state {
        None => vec![0.0; size],
        Some(s) => {
            assert_eq!(
                s.shape().total_size(),
                size,
                "{layer} initial state has {} elements, expected num_directions * hidden_size = {size}",
                s.shape().total_size(),
            );
            s.to_vec()
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct RNNLayer {
    pub seq_len: usize,
    pub input_size: usize,
    pub hidden_size: usize,
    /// Input-to-hidden weights, flattened (num_directions x hidden_size x input_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_ih: Vec<f32>,
    /// Hidden-to-hidden weights, flattened (num_directions x hidden_size x hidden_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_hh: Vec<f32>,
    /// (num_directions x hidden_size)
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_ih: Vec<f32>,
    /// (num_directions x hidden_size)
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_hh: Vec<f32>,
    pub activation_type: ActivationType,
    /// Forward (the default), reverse or bidirectional.
    #[serde(default, skip_serializing_if = "Direction::is_forward")]
    pub direction: Direction,
    /// If true, the output is every timestep's hidden state (a `seq_len x hidden_size` D2 tensor,
    /// `seq_len x 2 x hidden_size` D3 if bidirectional).
    /// If false (the default), the output is just the final hidden state (see `output_shapes`).
    #[serde(default)]
    pub return_sequences: bool,
}

impl RNNLayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        sequence_shape(self.seq_len, self.input_size)
    }

    /// The shape this layer produces, given a matching input shape.
    pub fn output_shape(&self) -> TensorShape {
        primary_shape(self.seq_len, self.direction, self.hidden_size, self.return_sequences)
    }

    /// Every output this layer produces, in order: the primary output
    /// (`output_shape`), then the final hidden state `h_n` (`Flat(hidden_size)`,
    /// or `D2 { 2, hidden_size }` if bidirectional). A node may wire any subset of them.
    pub fn output_shapes(&self) -> Vec<TensorShape> {
        vec![self.output_shape(), state_shape(self.direction, self.hidden_size)]
    }

    /// Elements of an initial-state input (`num_directions * hidden_size`).
    pub fn state_size(&self) -> usize {
        self.direction.num_directions() * self.hidden_size
    }

    /// The primary output only, from a zero initial state (see
    /// `output_shapes`). Test-only: the `Layer` dispatch goes through `forward_all`.
    #[cfg(test)]
    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.forward_all(input, None).swap_remove(0)
    }

    fn packed(&self) -> Packed<'_> {
        Packed {
            seq_len: self.seq_len,
            input_size: self.input_size,
            hidden_size: self.hidden_size,
            direction: self.direction,
            weights_ih: &self.weights_ih,
            weights_hh: &self.weights_hh,
            bias_ih: &self.bias_ih,
            bias_hh: &self.bias_hh,
        }
    }

    /// Checks the input shape and every weight/bias length.
    pub(super) fn validate(&self, input: &Tensor) {
        check_input("RNNLayer", input, self.input_shape());
        if let Err(e) = self.validate_params() {
            panic!("RNNLayer: {e}");
        }
    }

    /// Checks the fields the forward pass relies on (see `crate::validate`).
    pub(crate) fn validate_params(&self) -> Check {
        check_packed(self.packed(), 1)
    }
}

/// A GRU (Gated Recurrent Unit) layer.
///
/// At each timestep t:
/// ```text
/// z_t = recurrent_activation(W_iz . x_t + b_iz + W_hz . h_{t-1} + b_hz)   // update gate
/// r_t = recurrent_activation(W_ir . x_t + b_ir + W_hr . h_{t-1} + b_hr)   // reset gate
/// n_t = activation(W_in . x_t + b_in + r_t * (W_hn . h_{t-1} + b_hn))    // candidate state
/// h_t = (1 - z_t) * n_t + z_t * h_{t-1}
/// ```
/// with `h_0` the zero vector (or an optional second input tensor) and `*`
/// elementwise multiplication: PyTorch's GRU, ONNX's with
/// `linear_before_reset = 1`. `recurrent_activation` defaults to sigmoid
/// and `activation` to tanh - the conventional GRU - but both are
/// configurable per layer.
///
/// The weights are packed in ONNX's gate order `z, r, n`: `weights_ih` is
/// `num_directions x 3*hidden_size x input_size`, row-major.
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(try_from = "GruJson", into = "GruJson")]
pub struct GRULayer {
    pub seq_len: usize,
    pub input_size: usize,
    pub hidden_size: usize,
    /// (num_directions x 3*hidden_size x input_size), gates `z, r, n`.
    pub weights_ih: Vec<f32>,
    /// (num_directions x 3*hidden_size x hidden_size), gates `z, r, n`.
    pub weights_hh: Vec<f32>,
    /// (num_directions x 3*hidden_size), gates `z, r, n`.
    pub bias_ih: Vec<f32>,
    /// (num_directions x 3*hidden_size), gates `z, r, n`.
    pub bias_hh: Vec<f32>,
    /// Activation for the reset and update gates. Defaults to sigmoid.
    pub recurrent_activation_type: ActivationType,
    /// Activation for the candidate hidden state. Defaults to tanh.
    pub activation_type: ActivationType,
    pub direction: Direction,
    /// If true, the output is every timestep's hidden state (see `RNNLayer::return_sequences`).
    pub return_sequences: bool,
}

impl GRULayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        sequence_shape(self.seq_len, self.input_size)
    }

    /// The shape this layer produces, given a matching input shape.
    pub fn output_shape(&self) -> TensorShape {
        primary_shape(self.seq_len, self.direction, self.hidden_size, self.return_sequences)
    }

    /// Every output this layer produces, in order: the primary output
    /// (`output_shape`), then the final hidden state `h_n`. A node may wire any subset of them.
    pub fn output_shapes(&self) -> Vec<TensorShape> {
        vec![self.output_shape(), state_shape(self.direction, self.hidden_size)]
    }

    /// Elements of an initial-state input (`num_directions * hidden_size`).
    pub fn state_size(&self) -> usize {
        self.direction.num_directions() * self.hidden_size
    }

    /// Runs the layer from a zero initial hidden state. Test-only: the
    /// `Layer` dispatch goes through `forward_all`.
    #[cfg(test)]
    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.forward_with_state(input, None)
    }

    /// The primary output only (see `output_shapes`). Test-only.
    #[cfg(test)]
    pub fn forward_with_state(&self, input: &Tensor, initial_state: Option<&Tensor>) -> Tensor {
        self.forward_all(input, initial_state).swap_remove(0)
    }

    fn packed(&self) -> Packed<'_> {
        Packed {
            seq_len: self.seq_len,
            input_size: self.input_size,
            hidden_size: self.hidden_size,
            direction: self.direction,
            weights_ih: &self.weights_ih,
            weights_hh: &self.weights_hh,
            bias_ih: &self.bias_ih,
            bias_hh: &self.bias_hh,
        }
    }

    /// Checks the input shape and every weight/bias length.
    pub(super) fn validate(&self, input: &Tensor) {
        check_input("GRULayer", input, self.input_shape());
        if let Err(e) = self.validate_params() {
            panic!("GRULayer: {e}");
        }
    }

    /// Checks the fields the forward pass relies on (see `crate::validate`).
    pub(crate) fn validate_params(&self) -> Check {
        check_packed(self.packed(), 3)
    }
}

/// An LSTM (Long Short-Term Memory) layer.
///
/// At each timestep t:
/// ```text
/// i_t = recurrent_activation(W_ii . x_t + b_ii + W_hi . h_{t-1} + b_hi)   // input gate
/// o_t = recurrent_activation(W_io . x_t + b_io + W_ho . h_{t-1} + b_ho)   // output gate
/// f_t = recurrent_activation(W_if . x_t + b_if + W_hf . h_{t-1} + b_hf)   // forget gate
/// g_t = activation(W_ig . x_t + b_ig + W_hg . h_{t-1} + b_hg)             // candidate cell state
/// c_t = f_t * c_{t-1} + i_t * g_t
/// h_t = o_t * cell_activation(c_t)
/// ```
/// with `h_0` and `c_0` the zero vector (or optional second and third input
/// tensors) and `*` elementwise multiplication. `recurrent_activation`
/// defaults to sigmoid, and `activation` and `cell_activation` to tanh -
/// the conventional LSTM - but all three are configurable per layer (they
/// correspond to ONNX's `f`, `g` and `h` activations respectively).
///
/// The weights are packed in ONNX's gate order `i, o, f, c` (`c` being the
/// candidate `g` above): `weights_ih` is
/// `num_directions x 4*hidden_size x input_size`, row-major.
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(try_from = "LstmJson", into = "LstmJson")]
pub struct LSTMLayer {
    pub seq_len: usize,
    pub input_size: usize,
    pub hidden_size: usize,
    /// (num_directions x 4*hidden_size x input_size), gates `i, o, f, c`.
    pub weights_ih: Vec<f32>,
    /// (num_directions x 4*hidden_size x hidden_size), gates `i, o, f, c`.
    pub weights_hh: Vec<f32>,
    /// (num_directions x 4*hidden_size), gates `i, o, f, c`.
    pub bias_ih: Vec<f32>,
    /// (num_directions x 4*hidden_size), gates `i, o, f, c`.
    pub bias_hh: Vec<f32>,
    /// Activation for the input, forget and output gates. Defaults to sigmoid.
    pub recurrent_activation_type: ActivationType,
    /// Activation for the candidate cell state. Defaults to tanh.
    pub activation_type: ActivationType,
    /// Activation applied to the cell state before the output gate. Defaults to tanh.
    pub cell_activation_type: ActivationType,
    pub direction: Direction,
    /// If true, the output is every timestep's hidden state (see `RNNLayer::return_sequences`).
    pub return_sequences: bool,
}

impl LSTMLayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        sequence_shape(self.seq_len, self.input_size)
    }

    /// The shape this layer produces, given a matching input shape.
    pub fn output_shape(&self) -> TensorShape {
        primary_shape(self.seq_len, self.direction, self.hidden_size, self.return_sequences)
    }

    /// Every output this layer produces, in order: the primary output
    /// (`output_shape`), then the final hidden state `h_n` and the final cell state `c_n`. A node may wire any subset of them.
    pub fn output_shapes(&self) -> Vec<TensorShape> {
        let state = state_shape(self.direction, self.hidden_size);
        vec![self.output_shape(), state.clone(), state]
    }

    /// Elements of an initial-state input (`num_directions * hidden_size`).
    pub fn state_size(&self) -> usize {
        self.direction.num_directions() * self.hidden_size
    }

    /// The primary output only, from zero initial states (see
    /// `output_shapes`). Test-only: the `Layer` dispatch goes through `forward_all`.
    #[cfg(test)]
    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.forward_all(input, None, None).swap_remove(0)
    }

    fn packed(&self) -> Packed<'_> {
        Packed {
            seq_len: self.seq_len,
            input_size: self.input_size,
            hidden_size: self.hidden_size,
            direction: self.direction,
            weights_ih: &self.weights_ih,
            weights_hh: &self.weights_hh,
            bias_ih: &self.bias_ih,
            bias_hh: &self.bias_hh,
        }
    }

    /// Checks the input shape and every weight/bias length.
    pub(super) fn validate(&self, input: &Tensor) {
        check_input("LSTMLayer", input, self.input_shape());
        if let Err(e) = self.validate_params() {
            panic!("LSTMLayer: {e}");
        }
    }

    /// Checks the fields the forward pass relies on (see `crate::validate`).
    pub(crate) fn validate_params(&self) -> Check {
        check_packed(self.packed(), 4)
    }
}

// ---- JSON forms -----------------------------------------------------------
//
// Format 3 writes the packed `weights_ih` / `weights_hh` / `bias_ih` /
// `bias_hh`; formats 1 and 2 wrote one matrix per gate. Both deserialize
// into these structs, which `try_from` turns into the packed layer. Lengths
// are checked by `validate_params` when `Model::from_json` loads the model,
// so a malformed one returns `Error::InvalidLayer` naming the node. Serializing always writes the packed form.

/// Concatenates per-gate arrays in the given order, failing on a missing one.
fn pack_gates<const N: usize>(layer: &str, gates: [(&str, Option<Vec<f32>>); N]) -> Result<Vec<f32>, String> {
    let mut packed = Vec::new();
    for (field, values) in gates {
        let values = values.ok_or_else(|| format!("{layer} is missing `{field}` (and has no packed weights)"))?;
        packed.extend_from_slice(&values);
    }
    Ok(packed)
}

/// `weights_ih`, `weights_hh`, `bias_ih`, `bias_hh`.
type PackedArrays = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Takes the four packed arrays if they are all present, or `None` if none
/// is (the per-gate fields are used then).
fn take_packed(
    layer: &str,
    weights_ih: Option<Vec<f32>>,
    weights_hh: Option<Vec<f32>>,
    bias_ih: Option<Vec<f32>>,
    bias_hh: Option<Vec<f32>>,
) -> Result<Option<PackedArrays>, String> {
    match (weights_ih, weights_hh, bias_ih, bias_hh) {
        (Some(a), Some(b), Some(c), Some(d)) => Ok(Some((a, b, c, d))),
        (None, None, None, None) => Ok(None),
        _ => Err(format!("{layer} needs all of weights_ih, weights_hh, bias_ih and bias_hh")),
    }
}

#[derive(Serialize, Deserialize)]
struct GruJson {
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_ih: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_hh: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_ih: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_hh: Option<Vec<f32>>,
    #[serde(flatten)]
    legacy: LegacyGruGates,
    #[serde(default = "default_recurrent_activation")]
    recurrent_activation_type: ActivationType,
    #[serde(default = "default_candidate_activation")]
    activation_type: ActivationType,
    #[serde(default, skip_serializing_if = "Direction::is_forward")]
    direction: Direction,
    #[serde(default)]
    return_sequences: bool,
}

/// Formats 1-2: one matrix per gate (always a single forward direction).
#[derive(Serialize, Deserialize, Default)]
struct LegacyGruGates {
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_ir: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_hr: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_ir: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_hr: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_iz: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_hz: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_iz: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_hz: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_in: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_hn: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_in: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_hn: Option<Vec<f32>>,
}

impl TryFrom<GruJson> for GRULayer {
    type Error = String;

    fn try_from(j: GruJson) -> Result<Self, String> {
        let (weights_ih, weights_hh, bias_ih, bias_hh) =
            match take_packed("GRULayer", j.weights_ih, j.weights_hh, j.bias_ih, j.bias_hh)? {
                Some(packed) => packed,
                None => {
                    let g = j.legacy;
                    // Packed order is ONNX's z, r, n.
                    (
                        pack_gates("GRULayer", [("weights_iz", g.weights_iz), ("weights_ir", g.weights_ir), ("weights_in", g.weights_in)])?,
                        pack_gates("GRULayer", [("weights_hz", g.weights_hz), ("weights_hr", g.weights_hr), ("weights_hn", g.weights_hn)])?,
                        pack_gates("GRULayer", [("bias_iz", g.bias_iz), ("bias_ir", g.bias_ir), ("bias_in", g.bias_in)])?,
                        pack_gates("GRULayer", [("bias_hz", g.bias_hz), ("bias_hr", g.bias_hr), ("bias_hn", g.bias_hn)])?,
                    )
                }
            };
        Ok(GRULayer {
            seq_len: j.seq_len,
            input_size: j.input_size,
            hidden_size: j.hidden_size,
            weights_ih,
            weights_hh,
            bias_ih,
            bias_hh,
            recurrent_activation_type: j.recurrent_activation_type,
            activation_type: j.activation_type,
            direction: j.direction,
            return_sequences: j.return_sequences,
        })
    }
}

impl From<GRULayer> for GruJson {
    fn from(l: GRULayer) -> Self {
        GruJson {
            seq_len: l.seq_len,
            input_size: l.input_size,
            hidden_size: l.hidden_size,
            weights_ih: Some(l.weights_ih),
            weights_hh: Some(l.weights_hh),
            bias_ih: Some(l.bias_ih),
            bias_hh: Some(l.bias_hh),
            legacy: LegacyGruGates::default(),
            recurrent_activation_type: l.recurrent_activation_type,
            activation_type: l.activation_type,
            direction: l.direction,
            return_sequences: l.return_sequences,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct LstmJson {
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_ih: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_hh: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_ih: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_hh: Option<Vec<f32>>,
    #[serde(flatten)]
    legacy: LegacyLstmGates,
    #[serde(default = "default_recurrent_activation")]
    recurrent_activation_type: ActivationType,
    #[serde(default = "default_candidate_activation")]
    activation_type: ActivationType,
    #[serde(default = "default_candidate_activation")]
    cell_activation_type: ActivationType,
    #[serde(default, skip_serializing_if = "Direction::is_forward")]
    direction: Direction,
    #[serde(default)]
    return_sequences: bool,
}

/// Formats 1-2: one matrix per gate (always a single forward direction).
#[derive(Serialize, Deserialize, Default)]
struct LegacyLstmGates {
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_ii: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_hi: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_ii: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_hi: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_if: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_hf: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_if: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_hf: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_ig: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_hg: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_ig: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_hg: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_io: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    weights_ho: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_io: Option<Vec<f32>>,
    #[serde(default, with = "crate::weights::f32_vec_opt", skip_serializing_if = "Option::is_none")]
    bias_ho: Option<Vec<f32>>,
}

impl TryFrom<LstmJson> for LSTMLayer {
    type Error = String;

    fn try_from(j: LstmJson) -> Result<Self, String> {
        let (weights_ih, weights_hh, bias_ih, bias_hh) =
            match take_packed("LSTMLayer", j.weights_ih, j.weights_hh, j.bias_ih, j.bias_hh)? {
                Some(packed) => packed,
                None => {
                    let g = j.legacy;
                    // Packed order is ONNX's i, o, f, c (= g).
                    (
                        pack_gates("LSTMLayer", [("weights_ii", g.weights_ii), ("weights_io", g.weights_io), ("weights_if", g.weights_if), ("weights_ig", g.weights_ig)])?,
                        pack_gates("LSTMLayer", [("weights_hi", g.weights_hi), ("weights_ho", g.weights_ho), ("weights_hf", g.weights_hf), ("weights_hg", g.weights_hg)])?,
                        pack_gates("LSTMLayer", [("bias_ii", g.bias_ii), ("bias_io", g.bias_io), ("bias_if", g.bias_if), ("bias_ig", g.bias_ig)])?,
                        pack_gates("LSTMLayer", [("bias_hi", g.bias_hi), ("bias_ho", g.bias_ho), ("bias_hf", g.bias_hf), ("bias_hg", g.bias_hg)])?,
                    )
                }
            };
        Ok(LSTMLayer {
            seq_len: j.seq_len,
            input_size: j.input_size,
            hidden_size: j.hidden_size,
            weights_ih,
            weights_hh,
            bias_ih,
            bias_hh,
            recurrent_activation_type: j.recurrent_activation_type,
            activation_type: j.activation_type,
            cell_activation_type: j.cell_activation_type,
            direction: j.direction,
            return_sequences: j.return_sequences,
        })
    }
}

impl From<LSTMLayer> for LstmJson {
    fn from(l: LSTMLayer) -> Self {
        LstmJson {
            seq_len: l.seq_len,
            input_size: l.input_size,
            hidden_size: l.hidden_size,
            weights_ih: Some(l.weights_ih),
            weights_hh: Some(l.weights_hh),
            bias_ih: Some(l.bias_ih),
            bias_hh: Some(l.bias_hh),
            legacy: LegacyLstmGates::default(),
            recurrent_activation_type: l.recurrent_activation_type,
            activation_type: l.activation_type,
            cell_activation_type: l.cell_activation_type,
            direction: l.direction,
            return_sequences: l.return_sequences,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn rnn(seq_len: usize, input_size: usize, hidden_size: usize, w_ih: Vec<f32>, w_hh: Vec<f32>, b_ih: Vec<f32>) -> RNNLayer {
        let b_hh = vec![0.0; b_ih.len()];
        RNNLayer {
            seq_len,
            input_size,
            hidden_size,
            weights_ih: w_ih,
            weights_hh: w_hh,
            bias_ih: b_ih,
            bias_hh: b_hh,
            activation_type: ActivationType::Linear,
            direction: Direction::Forward,
            return_sequences: false,
        }
    }

    /// seq_len = 1 means the hidden-to-hidden term is multiplied by the
    /// zero initial state, so this reduces to a single Dense-like step:
    /// h_1 = 1*1 + 1*2 + 0 = 3.
    #[test]
    fn test_single_step_matches_dense_like_computation() {
        let layer = rnn(1, 2, 1, vec![1.0, 1.0], vec![0.0], vec![0.0]);
        let input = Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 1, dim2: 2 });
        let output = layer.forward(&input);

        assert_eq!(output.shape(), TensorShape::Flat(1));
        assert_eq!(output.to_vec(), vec![3.0]);
    }

    /// seq_len = 2, scalar input/hidden, all weights = 1, all biases = 0:
    /// h_1 = 1*x_0 + 1*h_0 = 1, h_2 = 1*x_1 + 1*h_1 = 3.
    #[test]
    fn test_hidden_state_carries_over_return_sequences() {
        let mut layer = rnn(2, 1, 1, vec![1.0], vec![1.0], vec![0.0]);
        layer.return_sequences = true;
        let input = Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 });
        let output = layer.forward(&input);

        assert_eq!(output.shape(), TensorShape::D2 { dim1: 2, dim2: 1 });
        assert_eq!(output.to_vec(), vec![1.0, 3.0]);
    }

    /// Same layer, return_sequences = false: only the final hidden state.
    #[test]
    fn test_hidden_state_carries_over_final_only() {
        let layer = rnn(2, 1, 1, vec![1.0], vec![1.0], vec![0.0]);
        let input = Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 });
        let output = layer.forward(&input);

        assert_eq!(output.shape(), TensorShape::Flat(1));
        assert_eq!(output.to_vec(), vec![3.0]);
    }

    /// A reverse RNN walks the sequence from the end: h after x_1 = 2, then
    /// h after x_0 = 1 + 2 = 3. Its sequence output keeps timestep order.
    #[test]
    fn test_reverse_direction_walks_backwards() {
        let mut layer = rnn(2, 1, 1, vec![1.0], vec![1.0], vec![0.0]);
        layer.direction = Direction::Reverse;
        layer.return_sequences = true;
        let input = Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 });
        let outs = layer.forward_all(&input, None);

        assert_eq!(outs[0].to_vec(), vec![3.0, 2.0]);
        assert_eq!(outs[1].to_vec(), vec![3.0]);
    }

    /// A bidirectional RNN stacks both directions' weights. Forward weights
    /// are all 1 (h: 1, 3), reverse ones scale the input by 10 and keep
    /// half the state (h after x_1 = 20, after x_0 = 10 + 10 = 20).
    #[test]
    fn test_bidirectional_outputs_both_directions() {
        let mut layer = rnn(2, 1, 1, vec![1.0, 10.0], vec![1.0, 0.5], vec![0.0, 0.0]);
        layer.direction = Direction::Bidirectional;
        layer.return_sequences = true;
        assert_eq!(layer.output_shape(), TensorShape::D3 { dim1: 2, dim2: 2, dim3: 1 });
        assert_eq!(layer.output_shapes()[1], TensorShape::D2 { dim1: 2, dim2: 1 });

        let input = Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 });
        let outs = layer.forward_all(&input, None);
        // (seq, direction, hidden): [fwd_0, bwd_0, fwd_1, bwd_1]
        assert_eq!(outs[0].to_vec(), vec![1.0, 20.0, 3.0, 20.0]);
        // final states: forward after the last step, reverse after the first
        assert_eq!(outs[1].to_vec(), vec![3.0, 20.0]);
    }

    /// Each direction starts from its own half of the initial state.
    #[test]
    fn test_bidirectional_initial_state_is_split_by_direction() {
        let mut layer = rnn(1, 1, 1, vec![0.0, 0.0], vec![1.0, 2.0], vec![0.0, 0.0]);
        layer.direction = Direction::Bidirectional;
        let input = Tensor::new(vec![5.0], TensorShape::D2 { dim1: 1, dim2: 1 });
        let h0 = Tensor::new(vec![3.0, 4.0], TensorShape::D2 { dim1: 2, dim2: 1 });
        assert_eq!(layer.forward_all(&input, Some(&h0))[1].to_vec(), vec![3.0, 8.0]);
    }

    /// Exercises a non-linear activation and a bias-only layer (zero
    /// weights) so the expected value is just activation(bias).
    #[test]
    fn test_tanh_activation() {
        let mut layer = rnn(1, 1, 1, vec![0.0], vec![0.0], vec![0.5]);
        layer.activation_type = ActivationType::Tanh;
        let input = Tensor::new(vec![100.0], TensorShape::D2 { dim1: 1, dim2: 1 });
        let output = layer.forward(&input);

        // The layers use the fast `activation::math::tanh`, within 1e-6 of libm's.
        assert!((output.to_vec()[0] - 0.5f32.tanh()).abs() < 1e-6);
    }

    /// Identity weights_ih, zero bias and state: h_1 = x_0.
    #[test]
    fn test_multi_dimensional_hidden_and_input() {
        let layer = rnn(1, 2, 2, vec![1.0, 0.0, 0.0, 1.0], vec![0.0; 4], vec![0.0; 2]);
        let input = Tensor::new(vec![3.0, 4.0], TensorShape::D2 { dim1: 1, dim2: 2 });
        assert_eq!(layer.forward(&input).to_vec(), vec![3.0, 4.0]);
    }

    #[test]
    fn test_input_output_shapes() {
        let mut layer = rnn(5, 3, 4, vec![0.0; 12], vec![0.0; 16], vec![0.0; 4]);
        assert_eq!(layer.input_shape(), TensorShape::D2 { dim1: 5, dim2: 3 });
        assert_eq!(layer.output_shape(), TensorShape::Flat(4));
        layer.return_sequences = true;
        assert_eq!(layer.output_shape(), TensorShape::D2 { dim1: 5, dim2: 4 });
    }

    #[test]
    #[should_panic(expected = "Shape mismatch in RNNLayer")]
    fn test_forward_rejects_wrong_input_shape() {
        let layer = rnn(2, 3, 1, vec![0.0; 3], vec![0.0], vec![0.0]);
        let _ = layer.forward(&Tensor::new(vec![0.0; 4], TensorShape::Flat(4)));
    }

    #[test]
    #[should_panic(expected = "RNNLayer: weights_hh has 3 values, expected 4")]
    fn test_forward_rejects_bad_weight_length() {
        let layer = rnn(1, 1, 2, vec![0.0; 2], vec![0.0; 3], vec![0.0; 2]);
        let _ = layer.forward(&Tensor::new(vec![0.0], TensorShape::D2 { dim1: 1, dim2: 1 }));
    }

    #[test]
    #[should_panic(expected = "RNNLayer initial state has 3 elements")]
    fn test_forward_rejects_wrong_initial_state_size() {
        let layer = rnn(1, 1, 2, vec![0.0; 2], vec![0.0; 4], vec![0.0; 2]);
        let input = Tensor::new(vec![0.0], TensorShape::D2 { dim1: 1, dim2: 1 });
        let _ = layer.forward_all(&input, Some(&Tensor::new(vec![0.0; 3], TensorShape::Flat(3))));
    }

    /// A scalar GRU (input_size = hidden_size = 1). Gates are packed z, r, n.
    fn scalar_gru(seq_len: usize, w_ih: [f32; 3], w_hh: [f32; 3]) -> GRULayer {
        GRULayer {
            seq_len,
            input_size: 1,
            hidden_size: 1,
            weights_ih: w_ih.to_vec(),
            weights_hh: w_hh.to_vec(),
            bias_ih: vec![0.0; 3],
            bias_hh: vec![0.0; 3],
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            direction: Direction::Forward,
            return_sequences: false,
        }
    }

    /// seq_len = 1, all weights/biases zero except W_in = 1, so:
    /// r = z = sigmoid(0) = 0.5, n = tanh(1*2.0), h_1 = 0.5*tanh(2.0)
    #[test]
    fn test_gru_single_step_matches_manual_computation() {
        let layer = scalar_gru(1, [0.0, 0.0, 1.0], [0.0; 3]);
        let output = layer.forward(&Tensor::new(vec![2.0], TensorShape::D2 { dim1: 1, dim2: 1 }));

        assert_eq!(output.shape(), TensorShape::Flat(1));
        assert_eq!(output.to_vec(), vec![0.5 * 2.0f32.tanh()]);
    }

    /// seq_len = 2, r and z held at 0.5, W_in = W_hn = 1:
    /// n_0 = tanh(x_0 + 0.5*h_0) = tanh(1), h_1 = 0.5*n_0
    /// n_1 = tanh(x_1 + 0.5*h_1), h_2 = 0.5*n_1 + 0.5*h_1
    #[test]
    fn test_gru_hidden_state_carries_over() {
        let mut layer = scalar_gru(2, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
        layer.return_sequences = true;
        let output = layer.forward(&Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 }));

        let h1 = 0.5 * 1.0f32.tanh();
        let n1 = (2.0 + 0.5 * h1).tanh();
        let h2 = 0.5 * n1 + 0.5 * h1;

        assert_eq!(output.shape(), TensorShape::D2 { dim1: 2, dim2: 1 });
        let got = output.to_vec();
        assert_abs_diff_eq!(got[0], h1, epsilon = 1e-6);
        assert_abs_diff_eq!(got[1], h2, epsilon = 1e-6);
    }

    /// The packed gate order is z, r, n: saturating the first gate's bias
    /// (z ~ 1) keeps the hidden state unchanged.
    #[test]
    fn test_gru_first_packed_gate_is_update() {
        let mut layer = scalar_gru(1, [0.0, 0.0, 1.0], [0.0; 3]);
        layer.bias_ih = vec![100.0, 0.0, 0.0];
        let input = Tensor::new(vec![2.0], TensorShape::D2 { dim1: 1, dim2: 1 });
        let h0 = Tensor::new(vec![0.25], TensorShape::Flat(1));
        assert_abs_diff_eq!(layer.forward_with_state(&input, Some(&h0)).to_vec()[0], 0.25, epsilon = 1e-6);
    }

    #[test]
    fn test_gru_forward_with_initial_state() {
        let mut layer = scalar_gru(1, [0.0; 3], [0.0; 3]);
        layer.hidden_size = 2;
        layer.weights_ih = vec![0.0; 6];
        layer.weights_hh = vec![0.0; 12];
        layer.bias_ih = vec![0.0; 6];
        layer.bias_hh = vec![0.0; 6];
        let input = Tensor::new(vec![1.0], layer.input_shape());
        // initial state may keep ONNX's leftover size-1 axes: only its size matters
        let h0 = Tensor::new(vec![4.0, -2.0], TensorShape::D2 { dim1: 1, dim2: 2 });
        // all-zero weights: r = z = 0.5, n = 0, so h_1 = 0.5 * h_0
        assert_eq!(layer.forward_with_state(&input, Some(&h0)).to_vec(), vec![2.0, -1.0]);
    }

    #[test]
    #[should_panic(expected = "GRULayer initial state has 3 elements")]
    fn test_gru_forward_rejects_wrong_initial_state_size() {
        let layer = scalar_gru(1, [0.0; 3], [0.0; 3]);
        let input = Tensor::new(vec![1.0], layer.input_shape());
        let _ = layer.forward_with_state(&input, Some(&Tensor::new(vec![0.0; 3], TensorShape::Flat(3))));
    }

    #[test]
    fn test_gru_input_output_shapes() {
        let mut layer = scalar_gru(5, [0.0; 3], [0.0; 3]);
        assert_eq!(layer.input_shape(), TensorShape::D2 { dim1: 5, dim2: 1 });
        assert_eq!(layer.output_shape(), TensorShape::Flat(1));
        layer.return_sequences = true;
        assert_eq!(layer.output_shape(), TensorShape::D2 { dim1: 5, dim2: 1 });
    }

    #[test]
    #[should_panic(expected = "Shape mismatch in GRULayer")]
    fn test_gru_forward_rejects_wrong_input_shape() {
        let layer = scalar_gru(2, [0.0; 3], [0.0; 3]);
        let _ = layer.forward(&Tensor::new(vec![0.0; 4], TensorShape::Flat(4)));
    }

    #[test]
    fn test_gru_packed_json_defaults() {
        let json = r#"{
            "seq_len": 1, "input_size": 1, "hidden_size": 1,
            "weights_ih": "AAAAAAAAAAAAAIA/", "weights_hh": "AAAAAAAAAAAAAAAA",
            "bias_ih": "AAAAAAAAAAAAAAAA", "bias_hh": "AAAAAAAAAAAAAAAA"
        }"#;
        let layer: GRULayer = serde_json::from_str(json).unwrap();
        assert_eq!(layer.weights_ih, vec![0.0, 0.0, 1.0]);
        assert_eq!(layer.recurrent_activation_type, ActivationType::Sigmoid);
        assert_eq!(layer.activation_type, ActivationType::Tanh);
        assert_eq!(layer.direction, Direction::Forward);
        assert!(!layer.return_sequences);
    }

    /// Formats 1-2 stored one matrix per gate (r, z, n field names); they
    /// are packed in ONNX's z, r, n order at load time.
    #[test]
    fn test_gru_legacy_per_gate_json_is_packed() {
        // r = 1.0, z = 2.0, n = 3.0 in every field of that gate
        let (one, two, three) = ("AACAPw==", "AAAAQA==", "AABAQA==");
        let json = format!(
            r#"{{ "seq_len": 1, "input_size": 1, "hidden_size": 1,
            "weights_ir": "{one}", "weights_hr": "{one}", "bias_ir": "{one}", "bias_hr": "{one}",
            "weights_iz": "{two}", "weights_hz": "{two}", "bias_iz": "{two}", "bias_hz": "{two}",
            "weights_in": "{three}", "weights_hn": "{three}", "bias_in": "{three}", "bias_hn": "{three}" }}"#
        );
        let layer: GRULayer = serde_json::from_str(&json).unwrap();
        for packed in [&layer.weights_ih, &layer.weights_hh, &layer.bias_ih, &layer.bias_hh] {
            assert_eq!(*packed, vec![2.0, 1.0, 3.0]);
        }
        // and it serializes back in the packed form
        let back = serde_json::to_string(&layer).unwrap();
        assert!(back.contains("\"weights_ih\"") && !back.contains("weights_ir"), "{back}");
    }

    #[test]
    fn test_gru_json_with_bad_length_fails_validation() {
        let json = r#"{ "seq_len": 1, "input_size": 1, "hidden_size": 1,
            "weights_ih": "AACAPw==", "weights_hh": "AAAAAAAAAAAAAAAA",
            "bias_ih": "AAAAAAAAAAAAAAAA", "bias_hh": "AAAAAAAAAAAAAAAA" }"#;
        let layer: GRULayer = serde_json::from_str(json).unwrap();
        let err = layer.validate_params().unwrap_err();
        assert!(err.contains("weights_ih has 1 values, expected 3"), "{err}");
    }

    #[test]
    fn test_gru_json_missing_weights_fails_to_load() {
        let json = r#"{ "seq_len": 1, "input_size": 1, "hidden_size": 1, "weights_ih": "AACAPw==" }"#;
        let err = serde_json::from_str::<GRULayer>(json).unwrap_err().to_string();
        assert!(err.contains("needs all of weights_ih"), "{err}");
        let json = r#"{ "seq_len": 1, "input_size": 1, "hidden_size": 1, "weights_ir": "AACAPw==" }"#;
        let err = serde_json::from_str::<GRULayer>(json).unwrap_err().to_string();
        assert!(err.contains("missing `weights_iz`"), "{err}");
    }

    /// A scalar LSTM where every weight and bias is zero except the
    /// candidate gate's (packed order i, o, f, c: index 3), so each test
    /// only spells out the parts it cares about.
    fn scalar_lstm(seq_len: usize, weights_ig: f32, weights_hg: f32, return_sequences: bool) -> LSTMLayer {
        LSTMLayer {
            seq_len,
            input_size: 1,
            hidden_size: 1,
            weights_ih: vec![0.0, 0.0, 0.0, weights_ig],
            weights_hh: vec![0.0, 0.0, 0.0, weights_hg],
            bias_ih: vec![0.0; 4],
            bias_hh: vec![0.0; 4],
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            cell_activation_type: ActivationType::Tanh,
            direction: Direction::Forward,
            return_sequences,
        }
    }

    /// seq_len = 1, all zero except W_ig = 1: i = f = o = 0.5,
    /// g = tanh(2), c_1 = 0.5*tanh(2), h_1 = 0.5*tanh(c_1)
    #[test]
    fn test_lstm_single_step_matches_manual_computation() {
        let layer = scalar_lstm(1, 1.0, 0.0, false);
        let output = layer.forward(&Tensor::new(vec![2.0], TensorShape::D2 { dim1: 1, dim2: 1 }));

        let c1 = 0.5 * 2.0f32.tanh();
        assert_eq!(output.shape(), TensorShape::Flat(1));
        assert_abs_diff_eq!(output.to_vec()[0], 0.5 * c1.tanh(), epsilon = 1e-6);
    }

    /// seq_len = 2, i/f/o held at 0.5, W_ig = W_hg = 1:
    /// g_1 = tanh(x_0 + h_0), c_1 = 0.5*g_1, h_1 = 0.5*tanh(c_1)
    /// g_2 = tanh(x_1 + h_1), c_2 = 0.5*c_1 + 0.5*g_2, h_2 = 0.5*tanh(c_2)
    #[test]
    fn test_lstm_cell_and_hidden_state_carry_over() {
        let layer = scalar_lstm(2, 1.0, 1.0, true);
        let output = layer.forward(&Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 }));

        let c1 = 0.5 * 1.0f32.tanh();
        let h1 = 0.5 * c1.tanh();
        let g2 = (2.0 + h1).tanh();
        let c2 = 0.5 * c1 + 0.5 * g2;
        let h2 = 0.5 * c2.tanh();

        assert_eq!(output.shape(), TensorShape::D2 { dim1: 2, dim2: 1 });
        let got = output.to_vec();
        assert_abs_diff_eq!(got[0], h1, epsilon = 1e-6);
        assert_abs_diff_eq!(got[1], h2, epsilon = 1e-6);
    }

    /// Each gate reads its own packed rows: saturating only the forget gate
    /// (index 2, bias 100 -> f ~ 1) makes the cell state accumulate.
    #[test]
    fn test_lstm_forget_gate_uses_its_own_weights() {
        let mut layer = scalar_lstm(2, 1.0, 0.0, true);
        layer.bias_ih = vec![0.0, 0.0, 100.0, 0.0];
        let output = layer.forward(&Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 }));

        // f ~ 1, i = o = 0.5, g_t = tanh(x_t)
        let c1 = 0.5 * 1.0f32.tanh();
        let c2 = c1 + 0.5 * 2.0f32.tanh();
        let got = output.to_vec();
        assert_abs_diff_eq!(got[0], 0.5 * c1.tanh(), epsilon = 1e-6);
        assert_abs_diff_eq!(got[1], 0.5 * c2.tanh(), epsilon = 1e-6);
    }

    #[test]
    fn test_lstm_custom_cell_activation() {
        let mut layer = scalar_lstm(1, 1.0, 0.0, false);
        layer.cell_activation_type = ActivationType::Linear;
        let output = layer.forward(&Tensor::new(vec![2.0], TensorShape::D2 { dim1: 1, dim2: 1 }));

        // h_1 = o * c_1 = 0.5 * (0.5 * tanh(2.0))
        assert_abs_diff_eq!(output.to_vec()[0], 0.25 * 2.0f32.tanh(), epsilon = 1e-6);
    }

    /// Initial states: with zero weights every gate is 0.5 and g = 0, so
    /// c_1 = 0.5*c_0 and h_1 = 0.5*tanh(c_1), whatever h_0 is.
    #[test]
    fn test_lstm_initial_states() {
        let layer = scalar_lstm(1, 0.0, 0.0, false);
        let input = Tensor::new(vec![0.0], TensorShape::D2 { dim1: 1, dim2: 1 });
        let h0 = Tensor::new(vec![9.0], TensorShape::Flat(1));
        let c0 = Tensor::new(vec![2.0], TensorShape::Flat(1));
        let outs = layer.forward_all(&input, Some(&h0), Some(&c0));
        assert_abs_diff_eq!(outs[2].to_vec()[0], 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(outs[1].to_vec()[0], 0.5 * 1.0f32.tanh(), epsilon = 1e-6);
        // c_0 alone (h_0 omitted) gives the same result here
        let outs = layer.forward_all(&input, None, Some(&c0));
        assert_abs_diff_eq!(outs[2].to_vec()[0], 1.0, epsilon = 1e-6);
    }

    #[test]
    fn test_lstm_packed_json_defaults() {
        let json = r#"{
            "seq_len": 1, "input_size": 1, "hidden_size": 1,
            "weights_ih": "AAAAAAAAAAAAAAAAAACAPw==", "weights_hh": "AAAAAAAAAAAAAAAAAAAAAA==",
            "bias_ih": "AAAAAAAAAAAAAAAAAAAAAA==", "bias_hh": "AAAAAAAAAAAAAAAAAAAAAA==",
            "direction": "bidirectional"
        }"#;
        // 4 values but bidirectional needs 8
        let layer: LSTMLayer = serde_json::from_str(json).unwrap();
        let err = layer.validate_params().unwrap_err();
        assert!(err.contains("weights_ih has 4 values, expected 8"), "{err}");

        let layer: LSTMLayer = serde_json::from_str(&json.replace(r#""direction": "bidirectional""#, r#""direction": "forward""#)).unwrap();
        assert_eq!(layer.weights_ih, vec![0.0, 0.0, 0.0, 1.0]);
        assert_eq!(layer.recurrent_activation_type, ActivationType::Sigmoid);
        assert_eq!(layer.activation_type, ActivationType::Tanh);
        assert_eq!(layer.cell_activation_type, ActivationType::Tanh);
        assert!(!layer.return_sequences);
    }

    /// Formats 1-2: per-gate fields, packed in ONNX's i, o, f, c order.
    #[test]
    fn test_lstm_legacy_per_gate_json_is_packed() {
        // i = 1.0, f = 2.0, g = 3.0, o = 4.0 in every field of that gate
        let v = |x: f32| crate::weights::encode_base64(&[x]);
        let mut fields = Vec::new();
        for (gate, x) in [("i", 1.0), ("f", 2.0), ("g", 3.0), ("o", 4.0)] {
            for prefix in ["weights_i", "weights_h", "bias_i", "bias_h"] {
                fields.push(format!(r#""{prefix}{gate}": "{}""#, v(x)));
            }
        }
        let json = format!(r#"{{ "seq_len": 1, "input_size": 1, "hidden_size": 1, {} }}"#, fields.join(", "));
        let layer: LSTMLayer = serde_json::from_str(&json).unwrap();
        for packed in [&layer.weights_ih, &layer.weights_hh, &layer.bias_ih, &layer.bias_hh] {
            assert_eq!(*packed, vec![1.0, 4.0, 2.0, 3.0]);
        }
    }

    #[test]
    fn test_lstm_input_output_shapes() {
        let mut layer = scalar_lstm(5, 0.0, 0.0, true);
        assert_eq!(layer.input_shape(), TensorShape::D2 { dim1: 5, dim2: 1 });
        assert_eq!(layer.output_shape(), TensorShape::D2 { dim1: 5, dim2: 1 });
        layer.return_sequences = false;
        assert_eq!(layer.output_shape(), TensorShape::Flat(1));
        layer.direction = Direction::Bidirectional;
        assert_eq!(layer.output_shape(), TensorShape::D2 { dim1: 2, dim2: 1 });
        assert_eq!(layer.state_size(), 2);
    }

    #[test]
    #[should_panic(expected = "Shape mismatch in LSTMLayer")]
    fn test_lstm_forward_rejects_wrong_input_shape() {
        let layer = scalar_lstm(2, 0.0, 0.0, false);
        let _ = layer.forward(&Tensor::new(vec![0.0; 4], TensorShape::Flat(4)));
    }
}
