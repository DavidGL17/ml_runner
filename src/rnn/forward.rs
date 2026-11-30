//! Forward passes for `RNNLayer`, `GRULayer` and `LSTMLayer`, shared by every
//! Cargo feature. Input and weight validation lives in each layer's
//! `validate` (`rnn/layer.rs`).
//!
//! A timestep's gate pre-activation is `W_x . x_t + b_x + W_h . h_{t-1} +
//! b_h`. Only the `W_h . h` half depends on the previous step, so:
//!
//!   1. Before the time loop, every gate's input projection for the whole
//!      sequence is computed as one matrix multiply, `X (seq x in) . W_x^T`,
//!      with both biases folded in (`input_projection`). That goes through
//!      `ndarray`'s `.dot()`: `matrixmultiply`'s blocked GEMM (pure Rust, so
//!      the `simd` feature still links nothing), or BLAS `sgemm` with the
//!      `blas` feature. PyTorch and onnxruntime do the same.
//!   2. Each step then only needs one matrix-vector product per gate,
//!      `out = W_h . h + xw[t]` (`matvec_add`): BLAS/`ndarray`'s gemv by
//!      default, or the hand-written multi-row NEON/AVX kernel from
//!      `linear/simd.rs` with the `simd` feature.
//!
//! Every buffer is allocated once per call; the time loop allocates nothing.

use super::{GRULayer, LSTMLayer, RNNLayer};
use crate::tensor::{Tensor, TensorShape};
use ndarray::{Array2, ArrayView2, Axis, Ix2};

/// `X . W^T + b1 (+ b2)` for a whole sequence: row `t` of the result is
/// `W . x_t + b1 + b2`, i.e. one gate's input-side pre-activation (with the
/// recurrent-side bias folded in when `b2` is given) at timestep `t`.
///
/// Short sequences use one `matvec_add` per timestep instead of a GEMM: the
/// GEMM repacks `W` on every call, which only pays off once it is spread
/// over enough rows (a per-frame model like RNNoise runs one step a call).
fn input_projection(x: &ArrayView2<f32>, w: &[f32], b1: &[f32], b2: Option<&[f32]>) -> Array2<f32> {
    let hidden = b1.len();
    let bias: Vec<f32> = match b2 {
        Some(b2) => b1.iter().zip(b2).map(|(a, b)| a + b).collect(),
        None => b1.to_vec(),
    };

    if x.nrows() <= GEMM_MIN_SEQ_LEN {
        let mut xw = Array2::zeros((x.nrows(), hidden));
        for (x_t, mut out) in x.outer_iter().zip(xw.outer_iter_mut()) {
            let x_t = x_t.to_slice().expect("sequence rows are contiguous");
            matvec_add(w, x_t, &bias, out.as_slice_mut().expect("projection rows are contiguous"));
        }
        return xw;
    }

    let w = ArrayView2::from_shape((hidden, x.ncols()), w).expect("gate weights are hidden x input");
    let mut xw = x.dot(&w.t());
    for mut row in xw.axis_iter_mut(Axis(0)) {
        for (o, b) in row.iter_mut().zip(&bias) {
            *o += b;
        }
    }
    xw
}

/// Sequences up to this many steps compute their input projection with
/// per-step matvecs rather than one GEMM (see `input_projection`).
const GEMM_MIN_SEQ_LEN: usize = 8;

/// `out = W . h + base`, with `W` row-major `(out.len() x h.len())`.
#[cfg(feature = "simd")]
fn matvec_add(w: &[f32], h: &[f32], base: &[f32], out: &mut [f32]) {
    crate::linear::dense_forward(h, w, base, h.len(), out.len(), out);
}

/// `out = W . h + base`, with `W` row-major `(out.len() x h.len())`.
#[cfg(not(feature = "simd"))]
fn matvec_add(w: &[f32], h: &[f32], base: &[f32], out: &mut [f32]) {
    use ndarray::{ArrayView1, ArrayViewMut1};
    let w = ArrayView2::from_shape((out.len(), h.len()), w).expect("recurrent weights are hidden x hidden");
    out.copy_from_slice(base);
    let mut y = ArrayViewMut1::from(out);
    ndarray::linalg::general_mat_vec_mul(1.0, &w, &ArrayView1::from(h), 1.0, &mut y);
}

fn sequence_view<'a>(input: &'a Tensor, layer: &str) -> ArrayView2<'a, f32> {
    input
        .data
        .view()
        .into_dimensionality::<Ix2>()
        .unwrap_or_else(|_| panic!("{layer} input is not 2-D"))
}

fn row(xw: &Array2<f32>, t: usize) -> &[f32] {
    xw.row(t).to_slice().expect("projection rows are contiguous")
}

/// The layer's outputs from its per-step hidden states: the primary output
/// (every step, or just the last one), then the final hidden state.
fn recurrent_outputs(hidden: Vec<f32>, outputs: Vec<f32>, return_sequences: bool, sequence_shape: TensorShape) -> Vec<Tensor> {
    let hidden_size = hidden.len();
    let final_hidden = Tensor::new(hidden, TensorShape::Flat(hidden_size));
    let primary = if return_sequences {
        Tensor::new(outputs, sequence_shape)
    } else {
        final_hidden.clone()
    };
    vec![primary, final_hidden]
}

impl RNNLayer {
    pub fn forward_all(&self, input: &Tensor) -> Vec<Tensor> {
        self.validate(input);

        let x = sequence_view(input, "RNNLayer");
        let xw = input_projection(&x, &self.weights_ih, &self.bias_ih, Some(&self.bias_hh));

        let n_h = self.hidden_size;
        let mut hidden = vec![0.0f32; n_h];
        let mut next = vec![0.0f32; n_h];
        let mut outputs = Vec::with_capacity(if self.return_sequences { self.seq_len * n_h } else { 0 });

        for t in 0..self.seq_len {
            matvec_add(&self.weights_hh, &hidden, row(&xw, t), &mut next);
            self.activation_type.apply_slice(&mut next);
            std::mem::swap(&mut hidden, &mut next);

            if self.return_sequences {
                outputs.extend_from_slice(&hidden);
            }
        }

        recurrent_outputs(hidden, outputs, self.return_sequences, self.output_shape())
    }
}

impl GRULayer {
    pub fn forward_all_with_state(&self, input: &Tensor, initial_state: Option<&Tensor>) -> Vec<Tensor> {
        self.validate(input);

        let x = sequence_view(input, "GRULayer");
        // The reset and update gates add both biases outside any product, so
        // they fold into the projection. The candidate's recurrent bias b_hn
        // sits inside `r * (W_hn . h + b_hn)`, so only b_in folds in here.
        let xw_r = input_projection(&x, &self.weights_ir, &self.bias_ir, Some(&self.bias_hr));
        let xw_z = input_projection(&x, &self.weights_iz, &self.bias_iz, Some(&self.bias_hz));
        let xw_n = input_projection(&x, &self.weights_in, &self.bias_in, None);

        let n_h = self.hidden_size;
        let mut hidden = self.initial_hidden(initial_state);
        let mut r = vec![0.0f32; n_h];
        let mut z = vec![0.0f32; n_h];
        let mut hn = vec![0.0f32; n_h];
        let mut outputs = Vec::with_capacity(if self.return_sequences { self.seq_len * n_h } else { 0 });

        for t in 0..self.seq_len {
            matvec_add(&self.weights_hr, &hidden, row(&xw_r, t), &mut r);
            self.recurrent_activation_type.apply_slice(&mut r);

            matvec_add(&self.weights_hz, &hidden, row(&xw_z, t), &mut z);
            self.recurrent_activation_type.apply_slice(&mut z);

            // n = activation(xw_n[t] + r * (W_hn . h + b_hn)), built in `hn`.
            matvec_add(&self.weights_hn, &hidden, &self.bias_hn, &mut hn);
            for ((n, r), xn) in hn.iter_mut().zip(&r).zip(row(&xw_n, t)) {
                *n = xn + r * *n;
            }
            self.activation_type.apply_slice(&mut hn);

            // h_t = (1 - z) * n + z * h_{t-1}   (each k is independent, so in place)
            for ((h, z), n) in hidden.iter_mut().zip(&z).zip(&hn) {
                *h = (1.0 - z) * n + z * *h;
            }

            if self.return_sequences {
                outputs.extend_from_slice(&hidden);
            }
        }

        recurrent_outputs(hidden, outputs, self.return_sequences, self.output_shape())
    }
}

impl LSTMLayer {
    pub fn forward_all(&self, input: &Tensor) -> Vec<Tensor> {
        self.validate(input);

        let x = sequence_view(input, "LSTMLayer");
        let xw_i = input_projection(&x, &self.weights_ii, &self.bias_ii, Some(&self.bias_hi));
        let xw_f = input_projection(&x, &self.weights_if, &self.bias_if, Some(&self.bias_hf));
        let xw_g = input_projection(&x, &self.weights_ig, &self.bias_ig, Some(&self.bias_hg));
        let xw_o = input_projection(&x, &self.weights_io, &self.bias_io, Some(&self.bias_ho));

        let n_h = self.hidden_size;
        let mut hidden = vec![0.0f32; n_h];
        let mut cell = vec![0.0f32; n_h];
        let mut i_gate = vec![0.0f32; n_h];
        let mut f_gate = vec![0.0f32; n_h];
        let mut g_gate = vec![0.0f32; n_h];
        let mut o_gate = vec![0.0f32; n_h];
        let mut outputs = Vec::with_capacity(if self.return_sequences { self.seq_len * n_h } else { 0 });

        for t in 0..self.seq_len {
            matvec_add(&self.weights_hi, &hidden, row(&xw_i, t), &mut i_gate);
            self.recurrent_activation_type.apply_slice(&mut i_gate);

            matvec_add(&self.weights_hf, &hidden, row(&xw_f, t), &mut f_gate);
            self.recurrent_activation_type.apply_slice(&mut f_gate);

            matvec_add(&self.weights_hg, &hidden, row(&xw_g, t), &mut g_gate);
            self.activation_type.apply_slice(&mut g_gate);

            matvec_add(&self.weights_ho, &hidden, row(&xw_o, t), &mut o_gate);
            self.recurrent_activation_type.apply_slice(&mut o_gate);

            // c_t = f * c_{t-1} + i * g
            for (((c, f), i), g) in cell.iter_mut().zip(&f_gate).zip(&i_gate).zip(&g_gate) {
                *c = f * *c + i * g;
            }

            // h_t = o * cell_activation(c_t), with the activated cell built in
            // `hidden` (h_{t-1} isn't needed past the four matvecs above).
            hidden.copy_from_slice(&cell);
            self.cell_activation_type.apply_slice(&mut hidden);
            for (h, o) in hidden.iter_mut().zip(&o_gate) {
                *h *= o;
            }

            if self.return_sequences {
                outputs.extend_from_slice(&hidden);
            }
        }

        let mut outs = recurrent_outputs(hidden, outputs, self.return_sequences, self.output_shape());
        outs.push(Tensor::new(cell, TensorShape::Flat(n_h)));
        outs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::activation::ActivationType;
    use approx::assert_abs_diff_eq;

    // ---- naive references, independent of the code under test ---------

    fn matvec(w: &[f32], b: &[f32], v: &[f32]) -> Vec<f32> {
        let cols = v.len();
        (0..b.len())
            .map(|i| (0..cols).map(|j| w[i * cols + j] * v[j]).sum::<f32>() + b[i])
            .collect()
    }

    fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(x, y)| x + y).collect()
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        // Small deterministic values so gates don't saturate.
        (0..n)
            .map(|i| {
                let v = ((i as u32).wrapping_mul(2654435761).wrapping_add(seed * 7919)) >> 20;
                ((v % 17) as f32 / 16.0 - 0.5) * 0.5
            })
            .collect()
    }

    // Sizes chosen to hit both the SIMD body and the scalar tail of the
    // matvec kernels (input 11 = 8 + 3, hidden 10 = 8 + 2), and a hidden
    // size that isn't a multiple of the 4-row blocking.
    const SEQ: usize = 4;
    const N_IN: usize = 11;
    const N_H: usize = 10;

    fn check_outputs(got: &[f32], expected: &[f32]) {
        assert_eq!(got.len(), expected.len());
        for (a, b) in got.iter().zip(expected) {
            assert_abs_diff_eq!(*a, *b, epsilon = 1e-4);
        }
    }

    #[test]
    fn rnn_matches_reference_with_tails() {
        let layer = RNNLayer {
            seq_len: SEQ,
            input_size: N_IN,
            hidden_size: N_H,
            weights_ih: pseudo(N_H * N_IN, 1),
            weights_hh: pseudo(N_H * N_H, 2),
            bias_ih: pseudo(N_H, 3),
            bias_hh: pseudo(N_H, 4),
            activation_type: ActivationType::Tanh,
            return_sequences: true,
        };
        let data = pseudo(SEQ * N_IN, 9);

        let mut h = vec![0.0f32; N_H];
        let mut expected = Vec::new();
        for t in 0..SEQ {
            let x_t = &data[t * N_IN..(t + 1) * N_IN];
            let z = add(
                &matvec(&layer.weights_ih, &layer.bias_ih, x_t),
                &matvec(&layer.weights_hh, &layer.bias_hh, &h),
            );
            h = z.iter().map(|v| v.tanh()).collect();
            expected.extend_from_slice(&h);
        }

        let got = layer
            .forward(&Tensor::new(data, layer.input_shape()))
            .to_vec();
        check_outputs(&got, &expected);
    }

    #[test]
    fn gru_matches_reference_with_tails() {
        let mut s = 0u32;
        let mut w = |n: usize| {
            s += 1;
            pseudo(n, s)
        };
        let layer = GRULayer {
            seq_len: SEQ,
            input_size: N_IN,
            hidden_size: N_H,
            weights_ir: w(N_H * N_IN),
            weights_hr: w(N_H * N_H),
            bias_ir: w(N_H),
            bias_hr: w(N_H),
            weights_iz: w(N_H * N_IN),
            weights_hz: w(N_H * N_H),
            bias_iz: w(N_H),
            bias_hz: w(N_H),
            weights_in: w(N_H * N_IN),
            weights_hn: w(N_H * N_H),
            bias_in: w(N_H),
            bias_hn: w(N_H),
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            return_sequences: true,
        };
        let data = pseudo(SEQ * N_IN, 99);

        let mut h = vec![0.0f32; N_H];
        let mut expected = Vec::new();
        for t in 0..SEQ {
            let x_t = &data[t * N_IN..(t + 1) * N_IN];
            let r: Vec<f32> = add(
                &matvec(&layer.weights_ir, &layer.bias_ir, x_t),
                &matvec(&layer.weights_hr, &layer.bias_hr, &h),
            )
            .into_iter()
            .map(sigmoid)
            .collect();
            let z: Vec<f32> = add(
                &matvec(&layer.weights_iz, &layer.bias_iz, x_t),
                &matvec(&layer.weights_hz, &layer.bias_hz, &h),
            )
            .into_iter()
            .map(sigmoid)
            .collect();
            let xin = matvec(&layer.weights_in, &layer.bias_in, x_t);
            let hn = matvec(&layer.weights_hn, &layer.bias_hn, &h);
            let n: Vec<f32> = (0..N_H).map(|k| (xin[k] + r[k] * hn[k]).tanh()).collect();
            h = (0..N_H).map(|k| (1.0 - z[k]) * n[k] + z[k] * h[k]).collect();
            expected.extend_from_slice(&h);
        }

        let got = layer
            .forward(&Tensor::new(data, layer.input_shape()))
            .to_vec();
        check_outputs(&got, &expected);
    }

    #[test]
    fn lstm_matches_reference_with_tails() {
        let mut s = 0u32;
        let mut w = |n: usize| {
            s += 1;
            pseudo(n, s)
        };
        let layer = LSTMLayer {
            seq_len: SEQ,
            input_size: N_IN,
            hidden_size: N_H,
            weights_ii: w(N_H * N_IN),
            weights_hi: w(N_H * N_H),
            bias_ii: w(N_H),
            bias_hi: w(N_H),
            weights_if: w(N_H * N_IN),
            weights_hf: w(N_H * N_H),
            bias_if: w(N_H),
            bias_hf: w(N_H),
            weights_ig: w(N_H * N_IN),
            weights_hg: w(N_H * N_H),
            bias_ig: w(N_H),
            bias_hg: w(N_H),
            weights_io: w(N_H * N_IN),
            weights_ho: w(N_H * N_H),
            bias_io: w(N_H),
            bias_ho: w(N_H),
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            cell_activation_type: ActivationType::Tanh,
            return_sequences: true,
        };
        let data = pseudo(SEQ * N_IN, 77);

        let mut h = vec![0.0f32; N_H];
        let mut c = vec![0.0f32; N_H];
        let mut expected = Vec::new();
        for t in 0..SEQ {
            let x_t = &data[t * N_IN..(t + 1) * N_IN];
            let i: Vec<f32> = add(
                &matvec(&layer.weights_ii, &layer.bias_ii, x_t),
                &matvec(&layer.weights_hi, &layer.bias_hi, &h),
            )
            .into_iter()
            .map(sigmoid)
            .collect();
            let f: Vec<f32> = add(
                &matvec(&layer.weights_if, &layer.bias_if, x_t),
                &matvec(&layer.weights_hf, &layer.bias_hf, &h),
            )
            .into_iter()
            .map(sigmoid)
            .collect();
            let g: Vec<f32> = add(
                &matvec(&layer.weights_ig, &layer.bias_ig, x_t),
                &matvec(&layer.weights_hg, &layer.bias_hg, &h),
            )
            .into_iter()
            .map(|v| v.tanh())
            .collect();
            let o: Vec<f32> = add(
                &matvec(&layer.weights_io, &layer.bias_io, x_t),
                &matvec(&layer.weights_ho, &layer.bias_ho, &h),
            )
            .into_iter()
            .map(sigmoid)
            .collect();
            c = (0..N_H).map(|k| f[k] * c[k] + i[k] * g[k]).collect();
            h = (0..N_H).map(|k| o[k] * c[k].tanh()).collect();
            expected.extend_from_slice(&h);
        }

        let got = layer
            .forward(&Tensor::new(data, layer.input_shape()))
            .to_vec();
        check_outputs(&got, &expected);
    }

    #[test]
    fn final_only_returns_last_timestep_of_sequence() {
        // return_sequences = false must equal the last row of the full run.
        let make = |return_sequences| RNNLayer {
            seq_len: SEQ,
            input_size: N_IN,
            hidden_size: N_H,
            weights_ih: pseudo(N_H * N_IN, 1),
            weights_hh: pseudo(N_H * N_H, 2),
            bias_ih: pseudo(N_H, 3),
            bias_hh: pseudo(N_H, 4),
            activation_type: ActivationType::Tanh,
            return_sequences,
        };
        let data = pseudo(SEQ * N_IN, 9);
        let full = make(true);
        let last = make(false);

        let all = full
            .forward(&Tensor::new(data.clone(), full.input_shape()))
            .to_vec();
        let final_h = last
            .forward(&Tensor::new(data, last.input_shape()))
            .to_vec();

        assert_eq!(final_h, all[(SEQ - 1) * N_H..].to_vec());
    }

    #[test]
    fn long_sequences_take_the_gemm_path_and_match_the_matvec_path() {
        // seq_len above GEMM_MIN_SEQ_LEN uses the GEMM projection; running the
        // same weights one step at a time (always the matvec path, carrying
        // the state through `initial_state`) must give the same sequence.
        let seq = GEMM_MIN_SEQ_LEN + 3;
        let mut s = 100u32;
        let mut w = |n: usize| {
            s += 1;
            pseudo(n, s)
        };
        let mut make = |seq_len| GRULayer {
            seq_len,
            input_size: N_IN,
            hidden_size: N_H,
            weights_ir: w(N_H * N_IN),
            weights_hr: w(N_H * N_H),
            bias_ir: w(N_H),
            bias_hr: w(N_H),
            weights_iz: w(N_H * N_IN),
            weights_hz: w(N_H * N_H),
            bias_iz: w(N_H),
            bias_hz: w(N_H),
            weights_in: w(N_H * N_IN),
            weights_hn: w(N_H * N_H),
            bias_in: w(N_H),
            bias_hn: w(N_H),
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            return_sequences: true,
        };
        let long = make(seq);
        let step = GRULayer { seq_len: 1, ..long.clone() };
        let data = pseudo(seq * N_IN, 5);

        let all = long.forward(&Tensor::new(data.clone(), long.input_shape())).to_vec();

        let mut h = Tensor::new(vec![0.0; N_H], TensorShape::Flat(N_H));
        let mut stepped = Vec::new();
        for t in 0..seq {
            let x_t = Tensor::new(data[t * N_IN..(t + 1) * N_IN].to_vec(), step.input_shape());
            let out = step.forward_with_state(&x_t, Some(&h)).to_vec();
            stepped.extend_from_slice(&out);
            h = Tensor::new(out, TensorShape::Flat(N_H));
        }
        check_outputs(&all, &stepped);
    }
}
