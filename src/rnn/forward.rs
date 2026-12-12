//! Forward passes for `RNNLayer`, `GRULayer` and `LSTMLayer`, shared by every
//! Cargo feature. Input and weight validation lives in each layer's
//! `validate` (`rnn/layer.rs`).
//!
//! A timestep's gate pre-activations are `W_x . x_t + b_x + W_h . h_{t-1} +
//! b_h`, with every gate's rows packed into one matrix (`rnn/layer.rs`).
//! Only the `W_h . h` half depends on the previous step, so, for each
//! direction:
//!
//!   1. Before the time loop, every gate's input projection for the whole
//!      sequence is computed as one matrix multiply, `X (seq x in) . W_x^T`
//!      (`W_x` being `gates*hidden x in`), with the biases folded in
//!      (`input_projection`). That goes through `ndarray`'s `.dot()`:
//!      `matrixmultiply`'s blocked GEMM (pure Rust, so the `simd` feature
//!      still links nothing), or BLAS `sgemm` with the `blas` feature.
//!      PyTorch and onnxruntime do the same.
//!   2. Each step then needs one matrix-vector product for all gates,
//!      `out = W_h . h + base` (`matvec_add`): BLAS/`ndarray`'s gemv by
//!      default, or the hand-written multi-row NEON/AVX kernel from
//!      `linear/simd.rs` with the `simd` feature.
//!
//! A bidirectional layer runs the second direction over the sequence
//! backwards with its own weights, writing its outputs next to the first
//! direction's (`(seq, direction, hidden)` order, like ONNX's `Y`).
//!
//! Every buffer is allocated once per direction; the time loop allocates nothing.

use super::layer::{initial_state, Direction};
use super::{GRULayer, LSTMLayer, RNNLayer};
use crate::tensor::{Tensor, TensorShape};
use ndarray::{Array2, ArrayView2, Axis, Ix2};

/// `X . W^T + b1 (+ b2)` for a whole sequence: row `t` of the result is
/// `W . x_t + b1 + b2`, i.e. the input-side pre-activations of every gate
/// (with recurrent-side biases folded in when `b2` is given) at timestep `t`.
///
/// Short sequences use one `matvec_add` per timestep instead of a GEMM: the
/// GEMM repacks `W` on every call, which only pays off once it is spread
/// over enough rows (a per-frame model like RNNoise runs one step a call).
fn input_projection(x: &ArrayView2<f32>, w: &[f32], b1: &[f32], b2: Option<&[f32]>) -> Array2<f32> {
    let rows = b1.len();
    let bias: Vec<f32> = match b2 {
        Some(b2) => b1.iter().zip(b2).map(|(a, b)| a + b).collect(),
        None => b1.to_vec(),
    };

    if x.nrows() <= GEMM_MIN_SEQ_LEN {
        let mut xw = Array2::zeros((x.nrows(), rows));
        for (x_t, mut out) in x.outer_iter().zip(xw.outer_iter_mut()) {
            let x_t = x_t.to_slice().expect("sequence rows are contiguous");
            matvec_add(w, x_t, &bias, out.as_slice_mut().expect("projection rows are contiguous"));
        }
        return xw;
    }

    let w = ArrayView2::from_shape((rows, x.ncols()), w).expect("gate weights are gates*hidden x input");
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
    let w = ArrayView2::from_shape((out.len(), h.len()), w).expect("recurrent weights are gates*hidden x hidden");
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

/// One direction's slice of the packed weights: `rows = gates * hidden`.
struct DirWeights<'a> {
    w_ih: &'a [f32],
    w_hh: &'a [f32],
    b_ih: &'a [f32],
    b_hh: &'a [f32],
}

fn dir_weights<'a>(
    d: usize,
    rows: usize,
    input_size: usize,
    hidden_size: usize,
    (w_ih, w_hh, b_ih, b_hh): (&'a [f32], &'a [f32], &'a [f32], &'a [f32]),
) -> DirWeights<'a> {
    DirWeights {
        w_ih: &w_ih[d * rows * input_size..(d + 1) * rows * input_size],
        w_hh: &w_hh[d * rows * hidden_size..(d + 1) * rows * hidden_size],
        b_ih: &b_ih[d * rows..(d + 1) * rows],
        b_hh: &b_hh[d * rows..(d + 1) * rows],
    }
}

/// Where each direction's per-step hidden states go: the `(seq, direction,
/// hidden)` sequence output, if the layer returns it.
struct SequenceOutput {
    data: Vec<f32>,
    num_directions: usize,
    hidden_size: usize,
}

impl SequenceOutput {
    fn new(return_sequences: bool, seq_len: usize, num_directions: usize, hidden_size: usize) -> Self {
        let len = if return_sequences { seq_len * num_directions * hidden_size } else { 0 };
        SequenceOutput { data: vec![0.0; len], num_directions, hidden_size }
    }

    fn write(&mut self, t: usize, d: usize, hidden: &[f32]) {
        if !self.data.is_empty() {
            let start = (t * self.num_directions + d) * self.hidden_size;
            self.data[start..start + self.hidden_size].copy_from_slice(hidden);
        }
    }
}

/// The timestep processed at iteration `i` of direction `d`.
fn step(direction: Direction, d: usize, seq_len: usize, i: usize) -> usize {
    if direction.is_reversed(d) { seq_len - 1 - i } else { i }
}

/// The layer's outputs: the primary output (every step, or the final
/// hidden states), then the final hidden states.
fn recurrent_outputs(
    final_hidden: Vec<f32>,
    sequence: SequenceOutput,
    return_sequences: bool,
    primary_shape: TensorShape,
    state_shape: TensorShape,
) -> Vec<Tensor> {
    let final_hidden = Tensor::new(final_hidden, state_shape);
    let primary = if return_sequences {
        Tensor::new(sequence.data, primary_shape)
    } else {
        final_hidden.clone()
    };
    vec![primary, final_hidden]
}

impl RNNLayer {
    /// Every output (see `output_shapes`), starting from `initial_h` or zeros.
    pub fn forward_all(&self, input: &Tensor, initial_h: Option<&Tensor>) -> Vec<Tensor> {
        self.validate(input);

        let x = sequence_view(input, "RNNLayer");
        let n_h = self.hidden_size;
        let nd = self.direction.num_directions();
        let mut final_hidden = initial_state("RNNLayer", initial_h, nd * n_h);
        let mut sequence = SequenceOutput::new(self.return_sequences, self.seq_len, nd, n_h);
        let packed = (&self.weights_ih[..], &self.weights_hh[..], &self.bias_ih[..], &self.bias_hh[..]);

        for d in 0..nd {
            let w = dir_weights(d, n_h, self.input_size, n_h, packed);
            let xw = input_projection(&x, w.w_ih, w.b_ih, Some(w.b_hh));
            let mut hidden = final_hidden[d * n_h..(d + 1) * n_h].to_vec();
            let mut next = vec![0.0f32; n_h];

            for i in 0..self.seq_len {
                let t = step(self.direction, d, self.seq_len, i);
                matvec_add(w.w_hh, &hidden, row(&xw, t), &mut next);
                self.activation_type.apply_slice(&mut next);
                std::mem::swap(&mut hidden, &mut next);
                sequence.write(t, d, &hidden);
            }
            final_hidden[d * n_h..(d + 1) * n_h].copy_from_slice(&hidden);
        }

        let state_shape = self.output_shapes().swap_remove(1);
        recurrent_outputs(final_hidden, sequence, self.return_sequences, self.output_shape(), state_shape)
    }
}

impl GRULayer {
    /// Every output (see `output_shapes`), starting from `initial_h` or zeros.
    pub fn forward_all(&self, input: &Tensor, initial_h: Option<&Tensor>) -> Vec<Tensor> {
        self.validate(input);

        let x = sequence_view(input, "GRULayer");
        let n_h = self.hidden_size;
        let nd = self.direction.num_directions();
        let mut final_hidden = initial_state("GRULayer", initial_h, nd * n_h);
        let mut sequence = SequenceOutput::new(self.return_sequences, self.seq_len, nd, n_h);
        let packed = (&self.weights_ih[..], &self.weights_hh[..], &self.bias_ih[..], &self.bias_hh[..]);

        for d in 0..nd {
            let w = dir_weights(d, 3 * n_h, self.input_size, n_h, packed);
            // Gates are packed z, r, n. The update and reset gates add both
            // biases outside any product, so those fold into the projection.
            // The candidate's recurrent bias b_hn sits inside
            // `r * (W_hn . h + b_hn)`, so only b_in folds in for it.
            let mut folded = w.b_hh.to_vec();
            folded[2 * n_h..].fill(0.0);
            let xw = input_projection(&x, w.w_ih, w.b_ih, Some(&folded));

            let mut hidden = final_hidden[d * n_h..(d + 1) * n_h].to_vec();
            // `base` is the matvec's addend: xw's z/r part (refreshed each
            // step), then b_hn (fixed).
            let mut base = vec![0.0f32; 3 * n_h];
            base[2 * n_h..].copy_from_slice(&w.b_hh[2 * n_h..]);
            let mut gates = vec![0.0f32; 3 * n_h];

            for i in 0..self.seq_len {
                let t = step(self.direction, d, self.seq_len, i);
                let xw_t = row(&xw, t);
                base[..2 * n_h].copy_from_slice(&xw_t[..2 * n_h]);
                matvec_add(w.w_hh, &hidden, &base, &mut gates);

                let (zr, hn) = gates.split_at_mut(2 * n_h);
                self.recurrent_activation_type.apply_slice(zr);
                let (z, r) = zr.split_at(n_h);

                // n = activation(xw_n[t] + r * (W_hn . h + b_hn)), built in `hn`.
                for ((n, r), xn) in hn.iter_mut().zip(r).zip(&xw_t[2 * n_h..]) {
                    *n = xn + r * *n;
                }
                self.activation_type.apply_slice(hn);

                // h_t = (1 - z) * n + z * h_{t-1}   (each k is independent, so in place)
                for ((h, z), n) in hidden.iter_mut().zip(z).zip(hn.iter()) {
                    *h = (1.0 - z) * n + z * *h;
                }
                sequence.write(t, d, &hidden);
            }
            final_hidden[d * n_h..(d + 1) * n_h].copy_from_slice(&hidden);
        }

        let state_shape = self.output_shapes().swap_remove(1);
        recurrent_outputs(final_hidden, sequence, self.return_sequences, self.output_shape(), state_shape)
    }
}

impl LSTMLayer {
    /// Every output (see `output_shapes`), starting from `initial_h` /
    /// `initial_c` or zeros.
    pub fn forward_all(&self, input: &Tensor, initial_h: Option<&Tensor>, initial_c: Option<&Tensor>) -> Vec<Tensor> {
        self.validate(input);

        let x = sequence_view(input, "LSTMLayer");
        let n_h = self.hidden_size;
        let nd = self.direction.num_directions();
        let mut final_hidden = initial_state("LSTMLayer", initial_h, nd * n_h);
        let mut final_cell = initial_state("LSTMLayer", initial_c, nd * n_h);
        let mut sequence = SequenceOutput::new(self.return_sequences, self.seq_len, nd, n_h);
        let packed = (&self.weights_ih[..], &self.weights_hh[..], &self.bias_ih[..], &self.bias_hh[..]);

        for d in 0..nd {
            let w = dir_weights(d, 4 * n_h, self.input_size, n_h, packed);
            let xw = input_projection(&x, w.w_ih, w.b_ih, Some(w.b_hh));

            let mut hidden = final_hidden[d * n_h..(d + 1) * n_h].to_vec();
            let mut cell = final_cell[d * n_h..(d + 1) * n_h].to_vec();
            let mut gates = vec![0.0f32; 4 * n_h];

            for i in 0..self.seq_len {
                let t = step(self.direction, d, self.seq_len, i);
                matvec_add(w.w_hh, &hidden, row(&xw, t), &mut gates);

                // Gates are packed i, o, f, c: the first three share the
                // recurrent activation, the candidate c (= g) has its own.
                let (iof, g) = gates.split_at_mut(3 * n_h);
                self.recurrent_activation_type.apply_slice(iof);
                self.activation_type.apply_slice(g);
                let (i_gate, of) = iof.split_at(n_h);
                let (o_gate, f_gate) = of.split_at(n_h);

                // c_t = f * c_{t-1} + i * g
                for (((c, f), i), g) in cell.iter_mut().zip(f_gate).zip(i_gate).zip(g.iter()) {
                    *c = f * *c + i * g;
                }

                // h_t = o * cell_activation(c_t), with the activated cell built in
                // `hidden` (h_{t-1} isn't needed past the matvec above).
                hidden.copy_from_slice(&cell);
                self.cell_activation_type.apply_slice(&mut hidden);
                for (h, o) in hidden.iter_mut().zip(o_gate) {
                    *h *= o;
                }
                sequence.write(t, d, &hidden);
            }
            final_hidden[d * n_h..(d + 1) * n_h].copy_from_slice(&hidden);
            final_cell[d * n_h..(d + 1) * n_h].copy_from_slice(&cell);
        }

        let state_shape = self.output_shapes().swap_remove(1);
        let mut outs = recurrent_outputs(final_hidden, sequence, self.return_sequences, self.output_shape(), state_shape.clone());
        outs.push(Tensor::new(final_cell, state_shape));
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

    /// Gate `g` of `G` (rows `g*h..(g+1)*h`) of direction `d`'s slice.
    fn gate(packed: &[f32], d: usize, g: usize, gates: usize, h: usize, cols: usize) -> &[f32] {
        let start = (d * gates + g) * h * cols;
        &packed[start..start + h * cols]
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

    /// Runs `cell(d, x_t, state)` over the sequence for each direction
    /// (direction 1 backwards) and returns the `(seq, direction, hidden)`
    /// outputs plus each direction's final state.
    fn reference_run(
        data: &[f32],
        seq: usize,
        nd: usize,
        h0: Vec<Vec<f32>>,
        mut cell: impl FnMut(usize, &[f32], &mut Vec<f32>),
    ) -> (Vec<f32>, Vec<f32>) {
        let mut out = vec![0.0; seq * nd * N_H];
        let mut finals = Vec::new();
        for (d, mut state) in h0.into_iter().enumerate().take(nd) {
            for i in 0..seq {
                let t = if d == 1 { seq - 1 - i } else { i };
                cell(d, &data[t * N_IN..(t + 1) * N_IN], &mut state);
                out[(t * nd + d) * N_H..(t * nd + d + 1) * N_H].copy_from_slice(&state[..N_H]);
            }
            finals.extend_from_slice(&state[..N_H]);
        }
        (out, finals)
    }

    fn rnn_layer(direction: Direction) -> RNNLayer {
        let nd = direction.num_directions();
        RNNLayer {
            seq_len: SEQ,
            input_size: N_IN,
            hidden_size: N_H,
            weights_ih: pseudo(nd * N_H * N_IN, 1),
            weights_hh: pseudo(nd * N_H * N_H, 2),
            bias_ih: pseudo(nd * N_H, 3),
            bias_hh: pseudo(nd * N_H, 4),
            activation_type: ActivationType::Tanh,
            direction,
            return_sequences: true,
        }
    }

    #[test]
    fn rnn_matches_reference_with_tails() {
        for direction in [Direction::Forward, Direction::Bidirectional] {
            let layer = rnn_layer(direction);
            let nd = direction.num_directions();
            let data = pseudo(SEQ * N_IN, 9);
            let (expected, expected_final) = reference_run(&data, SEQ, nd, vec![vec![0.0; N_H]; 2], |d, x_t, h| {
                let z = add(
                    &matvec(gate(&layer.weights_ih, d, 0, 1, N_H, N_IN), &layer.bias_ih[d * N_H..(d + 1) * N_H], x_t),
                    &matvec(gate(&layer.weights_hh, d, 0, 1, N_H, N_H), &layer.bias_hh[d * N_H..(d + 1) * N_H], h),
                );
                *h = z.iter().map(|v| v.tanh()).collect();
            });

            let outs = layer.forward_all(&Tensor::new(data, layer.input_shape()), None);
            check_outputs(&outs[0].to_vec(), &expected);
            check_outputs(&outs[1].to_vec(), &expected_final);
        }
    }

    fn gru_layer(direction: Direction, seq_len: usize, seed: u32) -> GRULayer {
        let nd = direction.num_directions();
        GRULayer {
            seq_len,
            input_size: N_IN,
            hidden_size: N_H,
            weights_ih: pseudo(nd * 3 * N_H * N_IN, seed),
            weights_hh: pseudo(nd * 3 * N_H * N_H, seed + 1),
            bias_ih: pseudo(nd * 3 * N_H, seed + 2),
            bias_hh: pseudo(nd * 3 * N_H, seed + 3),
            recurrent_activation_type: ActivationType::Sigmoid,
            activation_type: ActivationType::Tanh,
            direction,
            return_sequences: true,
        }
    }

    #[test]
    fn gru_matches_reference_with_tails() {
        for direction in [Direction::Forward, Direction::Reverse, Direction::Bidirectional] {
            let layer = gru_layer(direction, SEQ, 1);
            let nd = direction.num_directions();
            let data = pseudo(SEQ * N_IN, 99);
            let reversed = direction == Direction::Reverse;
            // A reverse layer is the reference's direction 1 with direction 0's weights.
            let cell = |d: usize, x_t: &[f32], h: &mut Vec<f32>| {
                let d = if reversed { 0 } else { d };
                let w_i = |g| gate(&layer.weights_ih, d, g, 3, N_H, N_IN);
                let w_h = |g| gate(&layer.weights_hh, d, g, 3, N_H, N_H);
                let b_i = |g: usize| &layer.bias_ih[(d * 3 + g) * N_H..(d * 3 + g + 1) * N_H];
                let b_h = |g: usize| &layer.bias_hh[(d * 3 + g) * N_H..(d * 3 + g + 1) * N_H];
                // packed z, r, n
                let z: Vec<f32> = add(&matvec(w_i(0), b_i(0), x_t), &matvec(w_h(0), b_h(0), h)).into_iter().map(sigmoid).collect();
                let r: Vec<f32> = add(&matvec(w_i(1), b_i(1), x_t), &matvec(w_h(1), b_h(1), h)).into_iter().map(sigmoid).collect();
                let xin = matvec(w_i(2), b_i(2), x_t);
                let hn = matvec(w_h(2), b_h(2), h);
                let n: Vec<f32> = (0..N_H).map(|k| (xin[k] + r[k] * hn[k]).tanh()).collect();
                *h = (0..N_H).map(|k| (1.0 - z[k]) * n[k] + z[k] * h[k]).collect();
            };
            let (expected, expected_final) = if reversed {
                // run "direction 1" only: pad a dummy direction 0 and drop it
                let (out, fin) = reference_run(&data, SEQ, 2, vec![vec![0.0; N_H]; 2], cell);
                let out: Vec<f32> = out.chunks(N_H).skip(1).step_by(2).flatten().copied().collect();
                (out, fin[N_H..].to_vec())
            } else {
                reference_run(&data, SEQ, nd, vec![vec![0.0; N_H]; 2], cell)
            };

            let outs = layer.forward_all(&Tensor::new(data, layer.input_shape()), None);
            check_outputs(&outs[0].to_vec(), &expected);
            check_outputs(&outs[1].to_vec(), &expected_final);
        }
    }

    #[test]
    fn lstm_matches_reference_with_tails() {
        for direction in [Direction::Forward, Direction::Bidirectional] {
            let nd = direction.num_directions();
            let layer = LSTMLayer {
                seq_len: SEQ,
                input_size: N_IN,
                hidden_size: N_H,
                weights_ih: pseudo(nd * 4 * N_H * N_IN, 1),
                weights_hh: pseudo(nd * 4 * N_H * N_H, 2),
                bias_ih: pseudo(nd * 4 * N_H, 3),
                bias_hh: pseudo(nd * 4 * N_H, 4),
                recurrent_activation_type: ActivationType::Sigmoid,
                activation_type: ActivationType::Tanh,
                cell_activation_type: ActivationType::Tanh,
                direction,
                return_sequences: true,
            };
            let data = pseudo(SEQ * N_IN, 77);
            let h0 = pseudo(nd * N_H, 5);
            let c0 = pseudo(nd * N_H, 6);
            // state = [h; c]
            let start: Vec<Vec<f32>> = (0..2)
                .map(|d| {
                    let d = d.min(nd - 1);
                    [&h0[d * N_H..(d + 1) * N_H], &c0[d * N_H..(d + 1) * N_H]].concat()
                })
                .collect();
            let mut final_cells = vec![0.0; nd * N_H];
            let (expected, expected_final) = reference_run(&data, SEQ, nd, start, |d, x_t, state| {
                let pre = |g: usize| {
                    let b = |b: &[f32]| b[(d * 4 + g) * N_H..(d * 4 + g + 1) * N_H].to_vec();
                    add(
                        &matvec(gate(&layer.weights_ih, d, g, 4, N_H, N_IN), &b(&layer.bias_ih), x_t),
                        &matvec(gate(&layer.weights_hh, d, g, 4, N_H, N_H), &b(&layer.bias_hh), &state[..N_H]),
                    )
                };
                // packed i, o, f, c
                let i: Vec<f32> = pre(0).into_iter().map(sigmoid).collect();
                let o: Vec<f32> = pre(1).into_iter().map(sigmoid).collect();
                let f: Vec<f32> = pre(2).into_iter().map(sigmoid).collect();
                let g: Vec<f32> = pre(3).into_iter().map(|v| v.tanh()).collect();
                let c: Vec<f32> = (0..N_H).map(|k| f[k] * state[N_H + k] + i[k] * g[k]).collect();
                let h: Vec<f32> = (0..N_H).map(|k| o[k] * c[k].tanh()).collect();
                final_cells[d * N_H..(d + 1) * N_H].copy_from_slice(&c);
                *state = [h, c].concat();
            });

            let h0 = Tensor::new(h0.clone(), TensorShape::Flat(nd * N_H));
            let c0 = Tensor::new(c0.clone(), TensorShape::Flat(nd * N_H));
            let outs = layer.forward_all(&Tensor::new(data, layer.input_shape()), Some(&h0), Some(&c0));
            check_outputs(&outs[0].to_vec(), &expected);
            check_outputs(&outs[1].to_vec(), &expected_final);
            check_outputs(&outs[2].to_vec(), &final_cells);
        }
    }

    #[test]
    fn final_only_returns_last_timestep_of_sequence() {
        // return_sequences = false must equal the last row of the full run.
        let full = rnn_layer(Direction::Forward);
        let last = RNNLayer { return_sequences: false, ..full.clone() };
        let data = pseudo(SEQ * N_IN, 9);

        let all = full.forward(&Tensor::new(data.clone(), full.input_shape())).to_vec();
        let final_h = last.forward(&Tensor::new(data, last.input_shape())).to_vec();

        assert_eq!(final_h, all[(SEQ - 1) * N_H..].to_vec());
    }

    #[test]
    fn long_sequences_take_the_gemm_path_and_match_the_matvec_path() {
        // seq_len above GEMM_MIN_SEQ_LEN uses the GEMM projection; running the
        // same weights one step at a time (always the matvec path, carrying
        // the state through `initial_state`) must give the same sequence.
        let seq = GEMM_MIN_SEQ_LEN + 3;
        let long = gru_layer(Direction::Forward, seq, 101);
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
