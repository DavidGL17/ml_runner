//! SIMD-accelerated forward-pass implementation for `LinearLayer`, via the
//! `wide` crate, which picks portable SIMD instructions (SSE/AVX on
//! x86_64, NEON on aarch64, etc.) at compile time based on the build's
//! target features - no runtime CPU detection involved. Only compiled in
//! when the `simd` Cargo feature is enabled.
//!
//! Unlike the default backend (`dense/scalar.rs`), this doesn't route
//! through `ndarray`'s `.dot()`/BLAS at all, so nothing needs to be linked
//! at build time - this is the option for embedded/microcontroller
//! targets that support SIMD instructions but have no BLAS port available.
//!
//! On aarch64 the `wide` kernel is replaced by hand-written NEON
//! intrinsics (`core::arch::aarch64`, NEON being baseline there). NEON
//! registers are 128-bit, so `wide`'s `f32x8` is emulated as two `f32x4`
//! halves with a single dependency chain; the NEON kernel instead uses 8
//! independent fused multiply-add accumulators, spread over 4 output rows
//! per pass (each input load reused across the rows) for cache-resident
//! matrices, or over a single row for large ones that stream from RAM.

use super::LinearLayer;
use crate::activation::ActivationType;
use crate::parallel::for_row_chunks;
use crate::tensor::Tensor;
#[cfg(not(target_arch = "aarch64"))]
use wide::f32x8;

#[cfg(not(target_arch = "aarch64"))]
const LANES: usize = 8;

/// Output rows computed per pass of the `wide` kernel.
#[cfg(not(target_arch = "aarch64"))]
const ROWS_X: usize = 4;

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn load8(s: &[f32], base: usize) -> f32x8 {
    f32x8::from(<[f32; LANES]>::try_from(&s[base..base + LANES]).unwrap())
}

/// Computes `out = weights * input + bias` for a fully connected layer.
///
/// Like the NEON kernel below, it computes `ROWS_X` output rows per pass:
/// each 8-float chunk of the input is loaded once and reused across the
/// rows, and every row has its own accumulator, so there are `ROWS_X`
/// independent FMA chains instead of one. With AVX enabled a single
/// `f32x8` accumulator per row is one serial dependency chain, which made
/// this kernel slower than ndarray's dot on large layers.
#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn dense_forward(
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    input_size: usize,
    output_size: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(input.len(), input_size);
    debug_assert_eq!(bias.len(), output_size);
    debug_assert_eq!(weights.len(), input_size * output_size);
    debug_assert_eq!(out.len(), output_size);

    let n = input_size;
    let chunks = n / LANES;
    let tail = chunks * LANES;

    let blocked = output_size / ROWS_X * ROWS_X;
    for i in (0..blocked).step_by(ROWS_X) {
        let rows: [&[f32]; ROWS_X] =
            std::array::from_fn(|r| &weights[(i + r) * n..(i + r + 1) * n]);
        let mut acc = [f32x8::ZERO; ROWS_X];
        for c in 0..chunks {
            let base = c * LANES;
            let x = load8(input, base);
            for r in 0..ROWS_X {
                acc[r] = load8(rows[r], base).mul_add(x, acc[r]);
            }
        }
        for r in 0..ROWS_X {
            let mut sum = acc[r].reduce_add();
            for j in tail..n {
                sum += input[j] * rows[r][j];
            }
            out[i + r] = sum + bias[i + r];
        }
    }

    for i in blocked..output_size {
        let row = &weights[i * n..(i + 1) * n];
        // Two accumulators: half the dependency chain of one.
        let (mut a0, mut a1) = (f32x8::ZERO, f32x8::ZERO);
        let mut c = 0;
        while c + 2 <= chunks {
            let base = c * LANES;
            a0 = load8(row, base).mul_add(load8(input, base), a0);
            a1 = load8(row, base + LANES).mul_add(load8(input, base + LANES), a1);
            c += 2;
        }
        if c < chunks {
            let base = c * LANES;
            a0 = load8(row, base).mul_add(load8(input, base), a0);
        }
        let mut sum = (a0 + a1).reduce_add();
        for j in tail..n {
            sum += input[j] * row[j];
        }
        out[i] = sum + bias[i];
    }
}

/// Weight matrices with at least this many floats (512 KB) don't stay in a
/// Pi's L2 cache between calls, so the NEON kernel is bound by streaming them
/// from RAM. It then reads one row at a time: two sequential streams
/// (input + row) keep the Cortex-A53/A72 prefetchers ahead, where four
/// interleaved row streams halved throughput on a Pi 3 (GatedMLP 20.6 ms
/// vs 10.3 ms) and cost ~15% on a Pi 4. Smaller, cache-resident matrices
/// (the recurrent layers' `W_h`) are compute-bound and keep 4 rows per pass,
/// reusing each input load across rows.
#[cfg(target_arch = "aarch64")]
const STREAMING_MIN_WEIGHTS: usize = 1 << 17;

/// NEON version of `dense_forward` (same contract): 1 or 4 output rows per
/// pass depending on the matrix size (see `STREAMING_MIN_WEIGHTS`).
#[cfg(target_arch = "aarch64")]
pub(crate) fn dense_forward(
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    input_size: usize,
    output_size: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(input.len(), input_size);
    debug_assert_eq!(bias.len(), output_size);
    debug_assert_eq!(weights.len(), input_size * output_size);
    debug_assert_eq!(out.len(), output_size);
    if weights.len() >= STREAMING_MIN_WEIGHTS {
        dense_rows::<1>(input, weights, bias, input_size, output_size, out);
    } else {
        dense_rows::<4>(input, weights, bias, input_size, output_size, out);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dense_rows<const R: usize>(
    input: &[f32],
    weights: &[f32],
    bias: &[f32],
    n: usize,
    output_size: usize,
    out: &mut [f32],
) {
    let blocked = output_size / R * R;
    for i in (0..blocked).step_by(R) {
        let sums = dot_rows::<R>(input, &weights[i * n..(i + R) * n]);
        for r in 0..R {
            out[i + r] = sums[r] + bias[i + r];
        }
    }
    for i in blocked..output_size {
        out[i] = dot_rows::<1>(input, &weights[i * n..(i + 1) * n])[0] + bias[i];
    }
}

/// Dot products of `x` with each of the `R` consecutive rows packed in `w`
/// (row-major, `R x x.len()`), with `8 / R` (at least 2) independent
/// accumulators per row. `R` is 1 or 4 (or anything up to 8).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_rows<const R: usize>(x: &[f32], w: &[f32]) -> [f32; R] {
    use core::arch::aarch64::*;
    const LANES: usize = 4;

    let n = x.len();
    // A real assert rather than a debug one: it's what keeps the raw
    // pointer reads below in bounds.
    assert_eq!(w.len(), R * n);
    let acc_per_row = (8 / R).max(2);
    let step = acc_per_row * LANES;

    let mut sums = [0.0f32; R];
    let mut k = 0;
    // SAFETY: every load reads 4 floats at offset `k + a * 4` of `x` or of
    // row `r` (`w[r * n..(r + 1) * n]`) with `k + step <= n` (or
    // `k + 4 <= n`), so all reads stay inside `x` and `w`.
    unsafe {
        let xp = x.as_ptr();
        let wp = w.as_ptr();
        let zero = vdupq_n_f32(0.0);
        let mut acc = [[zero; 8]; R];
        while k + step <= n {
            for a in 0..acc_per_row {
                let xv = vld1q_f32(xp.add(k + a * LANES));
                for r in 0..R {
                    acc[r][a] = vfmaq_f32(acc[r][a], vld1q_f32(wp.add(r * n + k + a * LANES)), xv);
                }
            }
            k += step;
        }
        while k + LANES <= n {
            let xv = vld1q_f32(xp.add(k));
            for r in 0..R {
                acc[r][0] = vfmaq_f32(acc[r][0], vld1q_f32(wp.add(r * n + k)), xv);
            }
            k += LANES;
        }
        for r in 0..R {
            let mut v = acc[r][0];
            for a in 1..acc_per_row {
                v = vaddq_f32(v, acc[r][a]);
            }
            sums[r] = vaddvq_f32(v);
        }
    }

    // Scalar tail for input sizes that aren't a multiple of 4.
    for j in k..n {
        for (r, s) in sums.iter_mut().enumerate() {
            *s += x[j] * w[r * n + j];
        }
    }
    sums
}

/// `activation(weights . input + bias)`, with `weights` row-major
/// `(bias.len() x input.len())`. Shared by `LinearLayer` and convs with a
/// single output position.
pub(crate) fn matvec_bias(input: &[f32], weights: &[f32], bias: &[f32], activation: Option<ActivationType>) -> Vec<f32> {
    assert_eq!(
        weights.len(),
        input.len() * bias.len(),
        "LinearLayer weights length doesn't match input_size * output_size"
    );
    let n = input.len();
    let mut output = vec![0.0; bias.len()];
    for_row_chunks(&mut output, bias.len(), weights.len(), |first, chunk| {
        let rows = chunk.len();
        dense_forward(input, &weights[first * n..(first + rows) * n], &bias[first..first + rows], n, rows, chunk);
    });
    if let Some(activation) = activation {
        activation.apply_slice(&mut output);
    }
    output
}

impl LinearLayer {
    pub fn forward(&self, input: &Tensor) -> Tensor {
        assert_eq!(
            input.shape(),
            self.input_shape(),
            "Shape mismatch in LinearLayer: expected {:?}, got {:?}",
            self.input_shape(),
            input.shape()
        );
        let input = input.data.as_slice().expect("LinearLayer input must be a contiguous 1-D tensor");
        assert_eq!(self.bias.len(), self.output_size, "LinearLayer bias length doesn't match output_size");
        Tensor::new(matvec_bias(input, &self.weights, &self.bias, self.activation), self.output_shape())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::TensorShape;

    #[test]
    fn matches_expected_output_small() {
        let input = vec![1.0, 2.0];
        let weights = vec![0.5, 0.5];
        let bias = vec![0.1];
        let mut out = vec![0.0; 1];
        dense_forward(&input, &weights, &bias, 2, 1, &mut out);
        assert_eq!(out, vec![1.6]);
    }

    #[test]
    fn matches_expected_output_wider_than_one_simd_register() {
        // input_size = 10 exercises both the SIMD chunk (8 lanes) and the
        // scalar tail (2 leftover elements).
        let input: Vec<f32> = (1..=10).map(|x| x as f32).collect();
        let weights = vec![1.0; 10];
        let bias = vec![0.0];
        let mut out = vec![0.0; 1];
        dense_forward(&input, &weights, &bias, 10, 1, &mut out);
        let expected: f32 = input.iter().sum();
        assert_eq!(out, vec![expected]);
    }

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s % 2000) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn matches_naive_reference_across_row_blocks_and_tails() {
        // Covers every `output_size % 4` leftover and every input tail
        // (multiples of 8, an extra 4-chunk, scalar leftovers, < 4 wide,
        // the 16-wide single-row loop), plus a LeNet300100-sized layer.
        // (784, 300) and (1029, 128) are large enough for the NEON kernel's
        // one-row streaming path; 1029 leaves a 4-chunk plus a scalar tail.
        let shapes = (1..=21)
            .flat_map(|i| (1..=9).map(move |o| (i, o)))
            .chain([(784, 300), (300, 100), (100, 10), (1029, 128)]);
        for (seed, (in_n, out_n)) in shapes.enumerate() {
            let input = pseudo(in_n, seed as u32);
            let weights = pseudo(in_n * out_n, seed as u32 + 1000);
            let bias = pseudo(out_n, seed as u32 + 2000);

            let mut out = vec![0.0; out_n];
            dense_forward(&input, &weights, &bias, in_n, out_n, &mut out);

            for o in 0..out_n {
                let row = &weights[o * in_n..(o + 1) * in_n];
                let expected: f32 = row.iter().zip(&input).map(|(w, x)| w * x).sum::<f32>() + bias[o];
                assert!(
                    (out[o] - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                    "({in_n} -> {out_n}) row {o}: got {}, expected {expected}",
                    out[o]
                );
            }
        }
    }

    #[test]
    fn test_dense_layer_forward() {
        let layer = LinearLayer {
            input_size: 2,
            output_size: 1,
            weights: vec![0.5, 0.5],
            bias: vec![0.1],
            activation: None,
        };
        let input = Tensor::new(vec![1.0, 2.0], TensorShape::Flat(2));
        let output = layer.forward(&input);
        // (1.0 * 0.5) + (2.0 * 0.5) + 0.1 = 1.6
        assert_eq!(output.to_vec(), vec![1.6]);
        assert_eq!(output.shape(), TensorShape::Flat(1));
    }

    #[test]
    fn test_dense_layer_forward_multi_output() {
        let layer = LinearLayer {
            input_size: 2,
            output_size: 2,
            // row 0: [1.0, 0.0], row 1: [0.0, 1.0] -> identity-ish
            weights: vec![1.0, 0.0, 0.0, 1.0],
            bias: vec![0.0, 100.0],
            activation: None,
        };
        let input = Tensor::new(vec![3.0, 4.0], TensorShape::Flat(2));
        let output = layer.forward(&input);
        assert_eq!(output.to_vec(), vec![3.0, 104.0]);
    }

    #[test]
    #[should_panic(expected = "Shape mismatch in LinearLayer")]
    fn test_dense_layer_wrong_input_shape() {
        let layer = LinearLayer {
            input_size: 2,
            output_size: 1,
            weights: vec![0.5, 0.5],
            bias: vec![0.1],
            activation: None,
        };
        let input = Tensor::new(vec![1.0], TensorShape::Flat(1));
        let _ = layer.forward(&input);
    }
}
