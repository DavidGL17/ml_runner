//! Default forward-pass implementation for `LinearLayer`, via `ndarray`'s
//! `.dot()`. Weights/bias stay as flat `Vec<f32>` fields on `LinearLayer`
//! (so the JSON model format is unaffected) but are borrowed here as
//! `ndarray` views - no copying - for the matrix-vector multiply.
//!
//! `.dot()` resolves to a BLAS `sgemv` call when this crate is built with
//! the `blas` feature, or to `ndarray`'s own portable
//! `matrixmultiply`-backed implementation otherwise. Compiled in whenever
//! the `simd` feature is *not* enabled - see `dense/simd.rs` for the
//! alternative, BLAS-free backend.

use super::LinearLayer;
use crate::tensor::Tensor;
use crate::activation::ActivationType;
use crate::parallel::for_row_chunks;
use ndarray::{ArrayView1, ArrayView2, ArrayViewMut1};

/// `activation(weights . input + bias)`, with `weights` row-major
/// `(bias.len() x input.len())`. Shared by `LinearLayer` and convs with a
/// single output position.
pub(crate) fn matvec_bias(input: &[f32], weights: &[f32], bias: &[f32], activation: Option<ActivationType>) -> Vec<f32> {
    let weights = ArrayView2::from_shape((bias.len(), input.len()), weights)
        .expect("LinearLayer weights length doesn't match input_size * output_size");
    let x = ArrayView1::from(input);
    let mut output = bias.to_vec();
    for_row_chunks(&mut output, bias.len(), weights.len(), |first, chunk| {
        let w = weights.slice(ndarray::s![first..first + chunk.len(), ..]);
        ndarray::linalg::general_mat_vec_mul(1.0, &w, &x, 1.0, &mut ArrayViewMut1::from(chunk));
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
