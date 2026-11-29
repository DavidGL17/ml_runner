//! Vanilla (Elman) RNN, GRU and LSTM layers: fields, declared shapes and
//! input validation. The forward passes live in a sibling module -
//! `scalar.rs` by default, or `simd.rs` with the `simd` Cargo feature - see
//! `rnn/mod.rs`.
//!
//! All three process a fixed-length sequence timestep by timestep, starting
//! from a zero hidden state, and - depending on `return_sequences` -
//! output either every timestep's hidden state or just the final one.
//! Their final hidden state (and an LSTM's final cell state) are also
//! available as extra outputs - see each layer's `output_shapes`.
//!
//! `TensorShape` is fully static - `Model::validate_shapes` relies on that
//! to check a layer chain without running any data through it - so unlike
//! most RNN implementations, the sequence length here is a fixed part of
//! each layer's config (`seq_len`), not something inferred per call.

use crate::activation::ActivationType;
use crate::tensor::{Tensor, TensorShape};
use serde::{Deserialize, Serialize};

fn default_recurrent_activation() -> ActivationType {
    ActivationType::Sigmoid
}

fn default_candidate_activation() -> ActivationType {
    ActivationType::Tanh
}

/// Panics with a descriptive message if a weight/bias vector has the wrong
/// length. Shared by every layer's `validate` so both forward backends can
/// assume well-formed fields.
fn check_len(layer: &str, field: &str, actual: usize, expected: usize, desc: &str) {
    assert_eq!(
        actual, expected,
        "{layer} {field} length doesn't match {desc}"
    );
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct RNNLayer {
    pub seq_len: usize,
    pub input_size: usize,
    pub hidden_size: usize,
    /// Input-to-hidden weights, flattened (hidden_size x input_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_ih: Vec<f32>,
    /// Hidden-to-hidden weights, flattened (hidden_size x hidden_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_hh: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_ih: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_hh: Vec<f32>,
    pub activation_type: ActivationType,
    /// If true, the output is every timestep's hidden state (a `seq_len x hidden_size` D2 tensor). 
    /// If false (the default), the output is just the final hidden state (a `hidden_size` Flat tensor)
    #[serde(default)]
    pub return_sequences: bool,
}

impl RNNLayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        TensorShape::D2 {
            dim1: self.seq_len,
            dim2: self.input_size,
        }
    }

    /// The shape this layer produces, given a matching input shape.
    pub fn output_shape(&self) -> TensorShape {
        if self.return_sequences {
            TensorShape::D2 {
                dim1: self.seq_len,
                dim2: self.hidden_size,
            }
        } else {
            TensorShape::Flat(self.hidden_size)
        }
    }

    /// Every output this layer produces, in order: the primary output
    /// (`output_shape`), then the final hidden state `h_n`. A node may wire any subset of them.
    pub fn output_shapes(&self) -> Vec<TensorShape> {
        vec![self.output_shape(), TensorShape::Flat(self.hidden_size)]
    }

    /// The primary output only (see `output_shapes`).
    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.forward_all(input).swap_remove(0)
    }

    /// Checks the input shape and every weight/bias length.
    pub(super) fn validate(&self, input: &Tensor) {
        assert_eq!(
            input.shape(),
            self.input_shape(),
            "Shape mismatch in RNNLayer: expected {:?}, got {:?}",
            self.input_shape(),
            input.shape()
        );

        let ih = self.hidden_size * self.input_size;
        let hh = self.hidden_size * self.hidden_size;
        check_len("RNNLayer", "weights_ih", self.weights_ih.len(), ih, "hidden_size * input_size");
        check_len("RNNLayer", "weights_hh", self.weights_hh.len(), hh, "hidden_size * hidden_size");
        check_len("RNNLayer", "bias_ih", self.bias_ih.len(), self.hidden_size, "hidden_size");
        check_len("RNNLayer", "bias_hh", self.bias_hh.len(), self.hidden_size, "hidden_size");
    }
}

/// A GRU (Gated Recurrent Unit) layer.
///
/// At each timestep t:
/// ```text
/// r_t = recurrent_activation(W_ir . x_t + b_ir + W_hr . h_{t-1} + b_hr)   // reset gate
/// z_t = recurrent_activation(W_iz . x_t + b_iz + W_hz . h_{t-1} + b_hz)   // update gate
/// n_t = activation(W_in . x_t + b_in + r_t * (W_hn . h_{t-1} + b_hn))    // candidate state
/// h_t = (1 - z_t) * n_t + z_t * h_{t-1}
/// ```
/// with `h_0` the zero vector (or an optional second input tensor, see
/// `forward_with_state`) and `*` elementwise multiplication.
/// `recurrent_activation` defaults to sigmoid and `activation` to tanh -
/// the conventional GRU - but both are configurable per layer.
///
/// Unlike `RNNLayer`'s combined `weights_ih`/`weights_hh`, each gate gets
/// its own explicit weight matrices and biases rather than one matrix
/// stacked across gates: there's no fixed external weight-import format
/// to match here, and explicit per-gate fields are far easier to hand-write
/// correct JSON for than guessing a stacking convention.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct GRULayer {
    pub seq_len: usize,
    pub input_size: usize,
    pub hidden_size: usize,

    /// Reset gate: input-to-hidden weights, flattened (hidden_size x input_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_ir: Vec<f32>,
    /// Reset gate: hidden-to-hidden weights, flattened (hidden_size x hidden_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_hr: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_ir: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_hr: Vec<f32>,

    /// Update gate: input-to-hidden weights, flattened (hidden_size x input_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_iz: Vec<f32>,
    /// Update gate: hidden-to-hidden weights, flattened (hidden_size x hidden_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_hz: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_iz: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_hz: Vec<f32>,

    /// Candidate state: input-to-hidden weights, flattened (hidden_size x input_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_in: Vec<f32>,
    /// Candidate state: hidden-to-hidden weights, flattened (hidden_size x hidden_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_hn: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_in: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_hn: Vec<f32>,

    /// Activation for the reset and update gates. Defaults to sigmoid.
    #[serde(default = "default_recurrent_activation")]
    pub recurrent_activation_type: ActivationType,
    /// Activation for the candidate hidden state. Defaults to tanh.
    #[serde(default = "default_candidate_activation")]
    pub activation_type: ActivationType,

    /// If true, the output is every timestep's hidden state (a `seq_len x hidden_size` D2 tensor). 
    /// If false (the default), the output is just the final hidden state (a `hidden_size` Flat tensor).
    #[serde(default)]
    pub return_sequences: bool,
}

impl GRULayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        TensorShape::D2 {
            dim1: self.seq_len,
            dim2: self.input_size,
        }
    }

    /// The shape this layer produces, given a matching input shape.
    pub fn output_shape(&self) -> TensorShape {
        if self.return_sequences {
            TensorShape::D2 {
                dim1: self.seq_len,
                dim2: self.hidden_size,
            }
        } else {
            TensorShape::Flat(self.hidden_size)
        }
    }

    /// Every output this layer produces, in order: the primary output
    /// (`output_shape`), then the final hidden state `h_n`. A node may wire any subset of them.
    pub fn output_shapes(&self) -> Vec<TensorShape> {
        vec![self.output_shape(), TensorShape::Flat(self.hidden_size)]
    }

    /// Checks the input shape and every weight/bias length.
    pub(super) fn validate(&self, input: &Tensor) {
        assert_eq!(
            input.shape(),
            self.input_shape(),
            "Shape mismatch in GRULayer: expected {:?}, got {:?}",
            self.input_shape(),
            input.shape()
        );

        let ih = self.hidden_size * self.input_size;
        let hh = self.hidden_size * self.hidden_size;
        for (field, w) in [
            ("weights_ir", &self.weights_ir),
            ("weights_iz", &self.weights_iz),
            ("weights_in", &self.weights_in),
        ] {
            check_len("GRULayer", field, w.len(), ih, "hidden_size * input_size");
        }
        for (field, w) in [
            ("weights_hr", &self.weights_hr),
            ("weights_hz", &self.weights_hz),
            ("weights_hn", &self.weights_hn),
        ] {
            check_len("GRULayer", field, w.len(), hh, "hidden_size * hidden_size");
        }
        for (field, b) in [
            ("bias_ir", &self.bias_ir),
            ("bias_hr", &self.bias_hr),
            ("bias_iz", &self.bias_iz),
            ("bias_hz", &self.bias_hz),
            ("bias_in", &self.bias_in),
            ("bias_hn", &self.bias_hn),
        ] {
            check_len("GRULayer", field, b.len(), self.hidden_size, "hidden_size");
        }
    }

    /// Runs the layer from a zero initial hidden state. Test-only: the
    /// `Layer` dispatch always goes through `forward_all_with_state`.
    #[cfg(test)]
    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.forward_with_state(input, None)
    }

    /// The primary output only (see `output_shapes`).
    pub fn forward_with_state(&self, input: &Tensor, initial_state: Option<&Tensor>) -> Tensor {
        self.forward_all_with_state(input, initial_state).swap_remove(0)
    }

    /// The starting hidden state `h_0`: the zero vector, or a copy of
    /// `initial_state` (ONNX's `initial_h`). Only its element count is
    /// checked, since the exporter may hand it over as `Flat(hidden)` or
    /// with ONNX's leftover size-1 `num_directions`/batch axes.
    pub(super) fn initial_hidden(&self, initial_state: Option<&Tensor>) -> Vec<f32> {
        match initial_state {
            None => vec![0.0; self.hidden_size],
            Some(h0) => {
                assert_eq!(
                    h0.shape().total_size(),
                    self.hidden_size,
                    "GRULayer initial state has {} elements, expected hidden_size = {}",
                    h0.shape().total_size(),
                    self.hidden_size
                );
                h0.to_vec()
            }
        }
    }
}

/// An LSTM (Long Short-Term Memory) layer.
///
/// At each timestep t:
/// ```text
/// i_t = recurrent_activation(W_ii . x_t + b_ii + W_hi . h_{t-1} + b_hi)   // input gate
/// f_t = recurrent_activation(W_if . x_t + b_if + W_hf . h_{t-1} + b_hf)   // forget gate
/// g_t = activation(W_ig . x_t + b_ig + W_hg . h_{t-1} + b_hg)             // candidate cell state
/// o_t = recurrent_activation(W_io . x_t + b_io + W_ho . h_{t-1} + b_ho)   // output gate
/// c_t = f_t * c_{t-1} + i_t * g_t
/// h_t = o_t * cell_activation(c_t)
/// ```
/// with `h_0` and `c_0` the zero vector and `*` elementwise multiplication.
/// `recurrent_activation` defaults to sigmoid, and `activation` and
/// `cell_activation` to tanh - the conventional LSTM - but all three are
/// configurable per layer (they correspond to ONNX's `f`, `g` and `h`
/// activations respectively).
///
/// Like `GRULayer`, each gate gets its own explicit weight matrices and
/// biases rather than one matrix stacked across gates, which also means
/// the gate order used by any given exporter (ONNX stacks `i, o, f, c`;
/// PyTorch stacks `i, f, g, o`) is the exporter's concern, not this layer's.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct LSTMLayer {
    pub seq_len: usize,
    pub input_size: usize,
    pub hidden_size: usize,

    /// Input gate: input-to-hidden weights, flattened (hidden_size x input_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_ii: Vec<f32>,
    /// Input gate: hidden-to-hidden weights, flattened (hidden_size x hidden_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_hi: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_ii: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_hi: Vec<f32>,

    /// Forget gate: input-to-hidden weights, flattened (hidden_size x input_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_if: Vec<f32>,
    /// Forget gate: hidden-to-hidden weights, flattened (hidden_size x hidden_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_hf: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_if: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_hf: Vec<f32>,

    /// Candidate cell state: input-to-hidden weights, flattened (hidden_size x input_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_ig: Vec<f32>,
    /// Candidate cell state: hidden-to-hidden weights, flattened (hidden_size x hidden_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_hg: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_ig: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_hg: Vec<f32>,

    /// Output gate: input-to-hidden weights, flattened (hidden_size x input_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_io: Vec<f32>,
    /// Output gate: hidden-to-hidden weights, flattened (hidden_size x hidden_size), row-major.
    #[serde(with = "crate::weights::f32_vec")]
    pub weights_ho: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_io: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias_ho: Vec<f32>,

    /// Activation for the input, forget and output gates. Defaults to sigmoid.
    #[serde(default = "default_recurrent_activation")]
    pub recurrent_activation_type: ActivationType,
    /// Activation for the candidate cell state. Defaults to tanh.
    #[serde(default = "default_candidate_activation")]
    pub activation_type: ActivationType,
    /// Activation applied to the cell state before the output gate. Defaults to tanh.
    #[serde(default = "default_candidate_activation")]
    pub cell_activation_type: ActivationType,

    /// If true, the output is every timestep's hidden state (a `seq_len x hidden_size` D2 tensor).
    /// If false (the default), the output is just the final hidden state (a `hidden_size` Flat tensor).
    #[serde(default)]
    pub return_sequences: bool,
}

impl LSTMLayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        TensorShape::D2 {
            dim1: self.seq_len,
            dim2: self.input_size,
        }
    }

    /// The shape this layer produces, given a matching input shape.
    pub fn output_shape(&self) -> TensorShape {
        if self.return_sequences {
            TensorShape::D2 {
                dim1: self.seq_len,
                dim2: self.hidden_size,
            }
        } else {
            TensorShape::Flat(self.hidden_size)
        }
    }

    /// Every output this layer produces, in order: the primary output
    /// (`output_shape`), then the final hidden state `h_n` and the final cell state `c_n`. A node may wire any subset of them.
    pub fn output_shapes(&self) -> Vec<TensorShape> {
        vec![self.output_shape(), TensorShape::Flat(self.hidden_size), TensorShape::Flat(self.hidden_size)]
    }

    /// The primary output only (see `output_shapes`).
    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.forward_all(input).swap_remove(0)
    }

    /// Checks the input shape and every weight/bias length.
    pub(super) fn validate(&self, input: &Tensor) {
        assert_eq!(
            input.shape(),
            self.input_shape(),
            "Shape mismatch in LSTMLayer: expected {:?}, got {:?}",
            self.input_shape(),
            input.shape()
        );

        let ih = self.hidden_size * self.input_size;
        let hh = self.hidden_size * self.hidden_size;
        for (field, w) in [
            ("weights_ii", &self.weights_ii),
            ("weights_if", &self.weights_if),
            ("weights_ig", &self.weights_ig),
            ("weights_io", &self.weights_io),
        ] {
            check_len("LSTMLayer", field, w.len(), ih, "hidden_size * input_size");
        }
        for (field, w) in [
            ("weights_hi", &self.weights_hi),
            ("weights_hf", &self.weights_hf),
            ("weights_hg", &self.weights_hg),
            ("weights_ho", &self.weights_ho),
        ] {
            check_len("LSTMLayer", field, w.len(), hh, "hidden_size * hidden_size");
        }
        for (field, b) in [
            ("bias_ii", &self.bias_ii),
            ("bias_hi", &self.bias_hi),
            ("bias_if", &self.bias_if),
            ("bias_hf", &self.bias_hf),
            ("bias_ig", &self.bias_ig),
            ("bias_hg", &self.bias_hg),
            ("bias_io", &self.bias_io),
            ("bias_ho", &self.bias_ho),
        ] {
            check_len("LSTMLayer", field, b.len(), self.hidden_size, "hidden_size");
        }
    }
}

// `forward` is provided by whichever backend is compiled in, so these tests
// exercise the active backend: run them with and without `--features simd`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::activation::ActivationType;
    use approx::assert_abs_diff_eq;

    /// seq_len = 1 means the hidden-to-hidden term is multiplied by the
    /// zero initial state, so this reduces to a single Dense-like step:
    /// h_1 = 1*1 + 1*2 + 0 = 3.
    #[test]
    fn test_single_step_matches_dense_like_computation() {
        let layer = RNNLayer {
            seq_len: 1,
            input_size: 2,
            hidden_size: 1,
            weights_ih: vec![1.0, 1.0],
            weights_hh: vec![0.0],
            bias_ih: vec![0.0],
            bias_hh: vec![0.0],
            activation_type: ActivationType::Linear,
            return_sequences: false,
        };
        let input = Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 1, dim2: 2 });
        let output = layer.forward(&input);

        assert_eq!(output.shape(), TensorShape::Flat(1));
        assert_eq!(output.to_vec(), vec![3.0]);
    }

    /// seq_len = 2, scalar input/hidden, all weights = 1, all biases = 0:
    /// h_0 = 0
    /// h_1 = 1*x_0 + 1*h_0 = 1*1 + 1*0 = 1
    /// h_2 = 1*x_1 + 1*h_1 = 1*2 + 1*1 = 3
    #[test]
    fn test_hidden_state_carries_over_return_sequences() {
        let layer = RNNLayer {
            seq_len: 2,
            input_size: 1,
            hidden_size: 1,
            weights_ih: vec![1.0],
            weights_hh: vec![1.0],
            bias_ih: vec![0.0],
            bias_hh: vec![0.0],
            activation_type: ActivationType::Linear,
            return_sequences: true,
        };
        let input = Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 });
        let output = layer.forward(&input);

        assert_eq!(output.shape(), TensorShape::D2 { dim1: 2, dim2: 1 });
        assert_eq!(output.to_vec(), vec![1.0, 3.0]);
    }

    /// Same layer as above but return_sequences = false: only the final
    /// hidden state (3.0) should come back, as a Flat(1) tensor.
    #[test]
    fn test_hidden_state_carries_over_final_only() {
        let layer = RNNLayer {
            seq_len: 2,
            input_size: 1,
            hidden_size: 1,
            weights_ih: vec![1.0],
            weights_hh: vec![1.0],
            bias_ih: vec![0.0],
            bias_hh: vec![0.0],
            activation_type: ActivationType::Linear,
            return_sequences: false,
        };
        let input = Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 });
        let output = layer.forward(&input);

        assert_eq!(output.shape(), TensorShape::Flat(1));
        assert_eq!(output.to_vec(), vec![3.0]);
    }

    /// Exercises a non-linear activation and a bias-only layer (zero
    /// weights) so the expected value is just activation(bias) at every
    /// step, independent of the input or hidden state.
    #[test]
    fn test_tanh_activation() {
        let layer = RNNLayer {
            seq_len: 1,
            input_size: 1,
            hidden_size: 1,
            weights_ih: vec![0.0],
            weights_hh: vec![0.0],
            bias_ih: vec![0.5],
            bias_hh: vec![0.0],
            activation_type: ActivationType::Tanh,
            return_sequences: false,
        };
        let input = Tensor::new(vec![100.0], TensorShape::D2 { dim1: 1, dim2: 1 });
        let output = layer.forward(&input);

        // The layers use the fast `activation::math::tanh`, within 1e-6 of libm's.
        assert!((output.to_vec()[0] - 0.5f32.tanh()).abs() < 1e-6);
    }

    #[test]
    fn test_multi_dimensional_hidden_and_input() {
        // input_size = 2, hidden_size = 2, seq_len = 1.
        // weights_ih row-major (hidden_size x input_size):
        //   [1, 0]
        //   [0, 1]
        // so with zero bias and zero initial hidden state, h_1 = x_0.
        let layer = RNNLayer {
            seq_len: 1,
            input_size: 2,
            hidden_size: 2,
            weights_ih: vec![1.0, 0.0, 0.0, 1.0],
            weights_hh: vec![0.0, 0.0, 0.0, 0.0],
            bias_ih: vec![0.0, 0.0],
            bias_hh: vec![0.0, 0.0],
            activation_type: ActivationType::Linear,
            return_sequences: false,
        };
        let input = Tensor::new(vec![3.0, 4.0], TensorShape::D2 { dim1: 1, dim2: 2 });
        let output = layer.forward(&input);

        assert_eq!(output.to_vec(), vec![3.0, 4.0]);
    }

    #[test]
    fn test_input_output_shape_return_sequences() {
        let layer = RNNLayer {
            seq_len: 5,
            input_size: 3,
            hidden_size: 4,
            weights_ih: vec![0.0; 4 * 3],
            weights_hh: vec![0.0; 4 * 4],
            bias_ih: vec![0.0; 4],
            bias_hh: vec![0.0; 4],
            activation_type: ActivationType::Linear,
            return_sequences: true,
        };

        assert_eq!(layer.input_shape(), TensorShape::D2 { dim1: 5, dim2: 3 });
        assert_eq!(layer.output_shape(), TensorShape::D2 { dim1: 5, dim2: 4 });
    }

    #[test]
    fn test_input_output_shape_final_only() {
        let layer = RNNLayer {
            seq_len: 5,
            input_size: 3,
            hidden_size: 4,
            weights_ih: vec![0.0; 4 * 3],
            weights_hh: vec![0.0; 4 * 4],
            bias_ih: vec![0.0; 4],
            bias_hh: vec![0.0; 4],
            activation_type: ActivationType::Linear,
            return_sequences: false,
        };

        assert_eq!(layer.input_shape(), TensorShape::D2 { dim1: 5, dim2: 3 });
        assert_eq!(layer.output_shape(), TensorShape::Flat(4));
    }

    #[test]
    #[should_panic(expected = "Shape mismatch in RNNLayer")]
    fn test_forward_rejects_wrong_input_shape() {
        let layer = RNNLayer {
            seq_len: 2,
            input_size: 3,
            hidden_size: 1,
            weights_ih: vec![0.0; 3],
            weights_hh: vec![0.0],
            bias_ih: vec![0.0],
            bias_hh: vec![0.0],
            activation_type: ActivationType::Linear,
            return_sequences: false,
        };
        let wrong_input = Tensor::new(vec![0.0; 4], TensorShape::Flat(4));
        let _ = layer.forward(&wrong_input);
    }

    #[test]
    #[should_panic(expected = "RNNLayer weights_hh length doesn't match")]
    fn test_forward_rejects_bad_weight_length() {
        let layer = RNNLayer {
            seq_len: 1,
            input_size: 1,
            hidden_size: 2,
            weights_ih: vec![0.0; 2],
            weights_hh: vec![0.0; 3], // should be 4
            bias_ih: vec![0.0; 2],
            bias_hh: vec![0.0; 2],
            activation_type: ActivationType::Linear,
            return_sequences: false,
        };
        let input = Tensor::new(vec![0.0], TensorShape::D2 { dim1: 1, dim2: 1 });
        let _ = layer.forward(&input);
    }

    /// seq_len = 1, all weights/biases zero except weights_in = [1.0], so:
    /// r = sigmoid(0) = 0.5, z = sigmoid(0) = 0.5, hn_term = 0
    /// n = tanh(1*2.0 + 0.5*0) = tanh(2.0)
    /// h_1 = (1 - 0.5)*tanh(2.0) + 0.5*0 = 0.5*tanh(2.0)
    #[test]
    fn test_gru_single_step_matches_manual_computation() {
        let layer = GRULayer {
            seq_len: 1,
            input_size: 1,
            hidden_size: 1,
            weights_ir: vec![0.0],
            weights_hr: vec![0.0],
            bias_ir: vec![0.0],
            bias_hr: vec![0.0],
            weights_iz: vec![0.0],
            weights_hz: vec![0.0],
            bias_iz: vec![0.0],
            bias_hz: vec![0.0],
            weights_in: vec![1.0],
            weights_hn: vec![0.0],
            bias_in: vec![0.0],
            bias_hn: vec![0.0],
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            return_sequences: false,
        };
        let input = Tensor::new(vec![2.0], TensorShape::D2 { dim1: 1, dim2: 1 });
        let output = layer.forward(&input);

        assert_eq!(output.shape(), TensorShape::Flat(1));
        assert_eq!(output.to_vec(), vec![0.5 * 2.0f32.tanh()]);
    }

    /// seq_len = 2, r and z gates held at a constant 0.5 (all their
    /// weights/biases are zero), weights_in = weights_hn = [1.0]:
    /// h_0 = 0
    /// n_0 = tanh(1*x_0 + 0.5*(1*h_0)) = tanh(1.0)
    /// h_1 = 0.5*n_0 + 0.5*h_0 = 0.5*tanh(1.0)
    /// n_1 = tanh(1*x_1 + 0.5*(1*h_1)) = tanh(2 + 0.5*h_1)
    /// h_2 = 0.5*n_1 + 0.5*h_1
    #[test]
    fn test_gru_hidden_state_carries_over() {
        let layer = GRULayer {
            seq_len: 2,
            input_size: 1,
            hidden_size: 1,
            weights_ir: vec![0.0],
            weights_hr: vec![0.0],
            bias_ir: vec![0.0],
            bias_hr: vec![0.0],
            weights_iz: vec![0.0],
            weights_hz: vec![0.0],
            bias_iz: vec![0.0],
            bias_hz: vec![0.0],
            weights_in: vec![1.0],
            weights_hn: vec![1.0],
            bias_in: vec![0.0],
            bias_hn: vec![0.0],
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            return_sequences: true,
        };
        let input = Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 });
        let output = layer.forward(&input);

        let h1 = 0.5 * 1.0f32.tanh();
        let n1 = (2.0 + 0.5 * h1).tanh();
        let h2 = 0.5 * n1 + 0.5 * h1;

        assert_eq!(output.shape(), TensorShape::D2 { dim1: 2, dim2: 1 });
        let got = output.to_vec();
        assert_abs_diff_eq!(got[0], h1, epsilon = 1e-6);
        assert_abs_diff_eq!(got[1], h2, epsilon = 1e-6);
    }

    #[test]
    fn test_gru_recurrent_and_candidate_activations_default() {
        let json = r#"
        {
            "seq_len": 1,
            "input_size": 1,
            "hidden_size": 1,
            "weights_ir": "AAAAAA==", "weights_hr": "AAAAAA==", "bias_ir": "AAAAAA==", "bias_hr": "AAAAAA==",
            "weights_iz": "AAAAAA==", "weights_hz": "AAAAAA==", "bias_iz": "AAAAAA==", "bias_hz": "AAAAAA==",
            "weights_in": "AACAPw==", "weights_hn": "AAAAAA==", "bias_in": "AAAAAA==", "bias_hn": "AAAAAA=="
        }
        "#;
        let layer: GRULayer = serde_json::from_str(json).unwrap();

        assert_eq!(layer.recurrent_activation_type, ActivationType::Sigmoid);
        assert_eq!(layer.activation_type, ActivationType::Tanh);
        assert!(!layer.return_sequences);
    }

    #[test]
    fn test_gru_input_output_shape_return_sequences() {
        let layer = GRULayer {
            seq_len: 5,
            input_size: 3,
            hidden_size: 4,
            weights_ir: vec![0.0; 4 * 3],
            weights_hr: vec![0.0; 4 * 4],
            bias_ir: vec![0.0; 4],
            bias_hr: vec![0.0; 4],
            weights_iz: vec![0.0; 4 * 3],
            weights_hz: vec![0.0; 4 * 4],
            bias_iz: vec![0.0; 4],
            bias_hz: vec![0.0; 4],
            weights_in: vec![0.0; 4 * 3],
            weights_hn: vec![0.0; 4 * 4],
            bias_in: vec![0.0; 4],
            bias_hn: vec![0.0; 4],
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            return_sequences: true,
        };

        assert_eq!(layer.input_shape(), TensorShape::D2 { dim1: 5, dim2: 3 });
        assert_eq!(layer.output_shape(), TensorShape::D2 { dim1: 5, dim2: 4 });
    }

    #[test]
    fn test_gru_input_output_shape_final_only() {
        let layer = GRULayer {
            seq_len: 5,
            input_size: 3,
            hidden_size: 4,
            weights_ir: vec![0.0; 4 * 3],
            weights_hr: vec![0.0; 4 * 4],
            bias_ir: vec![0.0; 4],
            bias_hr: vec![0.0; 4],
            weights_iz: vec![0.0; 4 * 3],
            weights_hz: vec![0.0; 4 * 4],
            bias_iz: vec![0.0; 4],
            bias_hz: vec![0.0; 4],
            weights_in: vec![0.0; 4 * 3],
            weights_hn: vec![0.0; 4 * 4],
            bias_in: vec![0.0; 4],
            bias_hn: vec![0.0; 4],
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            return_sequences: false,
        };

        assert_eq!(layer.input_shape(), TensorShape::D2 { dim1: 5, dim2: 3 });
        assert_eq!(layer.output_shape(), TensorShape::Flat(4));
    }

    #[test]
    #[should_panic(expected = "Shape mismatch in GRULayer")]
    fn test_gru_forward_rejects_wrong_input_shape() {
        let layer = GRULayer {
            seq_len: 2,
            input_size: 3,
            hidden_size: 1,
            weights_ir: vec![0.0; 3],
            weights_hr: vec![0.0],
            bias_ir: vec![0.0],
            bias_hr: vec![0.0],
            weights_iz: vec![0.0; 3],
            weights_hz: vec![0.0],
            bias_iz: vec![0.0],
            bias_hz: vec![0.0],
            weights_in: vec![0.0; 3],
            weights_hn: vec![0.0],
            bias_in: vec![0.0],
            bias_hn: vec![0.0],
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            return_sequences: false,
        };
        let wrong_input = Tensor::new(vec![0.0; 4], TensorShape::Flat(4));
        let _ = layer.forward(&wrong_input);
    }

    /// Builds an `LSTMLayer` with scalar input/hidden (input_size = hidden_size = 1)
    /// where every weight and bias is zero except the ones passed in, so each
    /// test only has to spell out the parts it cares about.
    fn scalar_lstm(seq_len: usize, weights_ig: f32, weights_hg: f32, return_sequences: bool) -> LSTMLayer {
        LSTMLayer {
            seq_len,
            input_size: 1,
            hidden_size: 1,
            weights_ii: vec![0.0],
            weights_hi: vec![0.0],
            bias_ii: vec![0.0],
            bias_hi: vec![0.0],
            weights_if: vec![0.0],
            weights_hf: vec![0.0],
            bias_if: vec![0.0],
            bias_hf: vec![0.0],
            weights_ig: vec![weights_ig],
            weights_hg: vec![weights_hg],
            bias_ig: vec![0.0],
            bias_hg: vec![0.0],
            weights_io: vec![0.0],
            weights_ho: vec![0.0],
            bias_io: vec![0.0],
            bias_ho: vec![0.0],
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            cell_activation_type: ActivationType::Tanh,
            return_sequences,
        }
    }

    /// seq_len = 1, all weights/biases zero except weights_ig = [1.0], so:
    /// i = f = o = sigmoid(0) = 0.5
    /// g = tanh(1*2.0) = tanh(2.0)
    /// c_1 = 0.5*0 + 0.5*tanh(2.0)
    /// h_1 = 0.5 * tanh(c_1)
    #[test]
    fn test_lstm_single_step_matches_manual_computation() {
        let layer = scalar_lstm(1, 1.0, 0.0, false);
        let input = Tensor::new(vec![2.0], TensorShape::D2 { dim1: 1, dim2: 1 });
        let output = layer.forward(&input);

        let c1 = 0.5 * 2.0f32.tanh();
        assert_eq!(output.shape(), TensorShape::Flat(1));
        assert_abs_diff_eq!(output.to_vec()[0], 0.5 * c1.tanh(), epsilon = 1e-6);
    }

    /// seq_len = 2, i/f/o held at a constant 0.5, weights_ig = weights_hg = [1.0]:
    /// g_1 = tanh(x_0 + h_0)   = tanh(1.0)
    /// c_1 = 0.5*c_0 + 0.5*g_1 = 0.5*tanh(1.0)
    /// h_1 = 0.5*tanh(c_1)
    /// g_2 = tanh(x_1 + h_1)
    /// c_2 = 0.5*c_1 + 0.5*g_2      <- the cell state carries over
    /// h_2 = 0.5*tanh(c_2)
    #[test]
    fn test_lstm_cell_and_hidden_state_carry_over() {
        let layer = scalar_lstm(2, 1.0, 1.0, true);
        let input = Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 });
        let output = layer.forward(&input);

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

    /// Each gate reads its *own* fields: saturating only the forget gate
    /// (bias_if = 100 -> f ~ 1) makes the cell state accumulate instead of
    /// decaying by half each step, which would be indistinguishable from the
    /// test above if the gates were wired to the wrong weights.
    #[test]
    fn test_lstm_forget_gate_uses_its_own_weights() {
        let mut layer = scalar_lstm(2, 1.0, 0.0, true);
        layer.bias_if = vec![100.0];
        let input = Tensor::new(vec![1.0, 2.0], TensorShape::D2 { dim1: 2, dim2: 1 });
        let output = layer.forward(&input);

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
        let input = Tensor::new(vec![2.0], TensorShape::D2 { dim1: 1, dim2: 1 });
        let output = layer.forward(&input);

        // h_1 = o * c_1 = 0.5 * (0.5 * tanh(2.0))
        assert_abs_diff_eq!(output.to_vec()[0], 0.25 * 2.0f32.tanh(), epsilon = 1e-6);
    }

    #[test]
    fn test_lstm_activations_default() {
        let json = r#"
        {
            "seq_len": 1,
            "input_size": 1,
            "hidden_size": 1,
            "weights_ii": "AAAAAA==", "weights_hi": "AAAAAA==", "bias_ii": "AAAAAA==", "bias_hi": "AAAAAA==",
            "weights_if": "AAAAAA==", "weights_hf": "AAAAAA==", "bias_if": "AAAAAA==", "bias_hf": "AAAAAA==",
            "weights_ig": "AACAPw==", "weights_hg": "AAAAAA==", "bias_ig": "AAAAAA==", "bias_hg": "AAAAAA==",
            "weights_io": "AAAAAA==", "weights_ho": "AAAAAA==", "bias_io": "AAAAAA==", "bias_ho": "AAAAAA=="
        }
        "#;
        let layer: LSTMLayer = serde_json::from_str(json).unwrap();

        assert_eq!(layer.recurrent_activation_type, ActivationType::Sigmoid);
        assert_eq!(layer.activation_type, ActivationType::Tanh);
        assert_eq!(layer.cell_activation_type, ActivationType::Tanh);
        assert!(!layer.return_sequences);
    }

    #[test]
    fn test_lstm_input_output_shape_return_sequences() {
        let mut layer = scalar_lstm(5, 0.0, 0.0, true);
        layer.input_size = 3;
        layer.hidden_size = 4;

        assert_eq!(layer.input_shape(), TensorShape::D2 { dim1: 5, dim2: 3 });
        assert_eq!(layer.output_shape(), TensorShape::D2 { dim1: 5, dim2: 4 });
    }

    #[test]
    fn test_lstm_input_output_shape_final_only() {
        let mut layer = scalar_lstm(5, 0.0, 0.0, false);
        layer.input_size = 3;
        layer.hidden_size = 4;

        assert_eq!(layer.input_shape(), TensorShape::D2 { dim1: 5, dim2: 3 });
        assert_eq!(layer.output_shape(), TensorShape::Flat(4));
    }

    #[test]
    #[should_panic(expected = "Shape mismatch in LSTMLayer")]
    fn test_lstm_forward_rejects_wrong_input_shape() {
        let layer = scalar_lstm(2, 0.0, 0.0, false);
        let wrong_input = Tensor::new(vec![0.0; 4], TensorShape::Flat(4));
        let _ = layer.forward(&wrong_input);
    }

    /// A GRU with every weight and bias zero: r = z = sigmoid(0) = 0.5 and
    /// n = tanh(0) = 0, so each step just halves the hidden state.
    fn zero_gru(hidden_size: usize) -> GRULayer {
        let hh = hidden_size * hidden_size;
        GRULayer {
            seq_len: 1,
            input_size: 1,
            hidden_size,
            weights_ir: vec![0.0; hidden_size],
            weights_hr: vec![0.0; hh],
            bias_ir: vec![0.0; hidden_size],
            bias_hr: vec![0.0; hidden_size],
            weights_iz: vec![0.0; hidden_size],
            weights_hz: vec![0.0; hh],
            bias_iz: vec![0.0; hidden_size],
            bias_hz: vec![0.0; hidden_size],
            weights_in: vec![0.0; hidden_size],
            weights_hn: vec![0.0; hh],
            bias_in: vec![0.0; hidden_size],
            bias_hn: vec![0.0; hidden_size],
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            return_sequences: false,
        }
    }

    #[test]
    fn test_gru_forward_with_initial_state() {
        let layer = zero_gru(2);
        let input = Tensor::new(vec![1.0], layer.input_shape());
        // initial state may keep ONNX's leftover size-1 axes: only its size matters
        let h0 = Tensor::new(vec![4.0, -2.0], TensorShape::D2 { dim1: 1, dim2: 2 });
        let output = layer.forward_with_state(&input, Some(&h0));
        // h_1 = (1 - 0.5) * 0 + 0.5 * h_0
        assert_eq!(output.to_vec(), vec![2.0, -1.0]);
    }

    #[test]
    #[should_panic(expected = "GRULayer initial state has 3 elements")]
    fn test_gru_forward_rejects_wrong_initial_state_size() {
        let layer = zero_gru(2);
        let input = Tensor::new(vec![1.0], layer.input_shape());
        let h0 = Tensor::new(vec![0.0; 3], TensorShape::Flat(3));
        let _ = layer.forward_with_state(&input, Some(&h0));
    }
}
