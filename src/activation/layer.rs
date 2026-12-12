//! Activation functions for neural network layers.
//!
//! This module provides various activation functions that can be applied to
//! layer outputs to introduce non-linearity into the model.

use crate::validate::{self, Check};
use super::math;
use crate::tensor::{Tensor, TensorShape};
use ndarray::{ArrayD, ArrayViewMut, ArrayViewMut1, Axis, Dimension};
use serde::{Deserialize, Serialize};

/// Available activation functions.
#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq)]
pub enum ActivationType {
    #[serde(rename = "relu")]
    ReLU,
    #[serde(rename = "sigmoid")]
    Sigmoid,
    #[serde(rename = "tanh")]
    Tanh,
    #[serde(rename = "softmax")]
    Softmax,
    #[serde(rename = "linear")]
    Linear,
}

impl ActivationType {
    /// Apply the activation function to a single value.
    ///
    /// Test-only scalar reference: the layers use the slice/array versions
    /// below, which match on the activation once per call, not per element.
    #[cfg(test)]
    pub fn apply(&self, x: f32) -> f32 {
        match self {
            ActivationType::ReLU => x.max(0.0),
            ActivationType::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            ActivationType::Tanh => x.tanh(),
            ActivationType::Linear => x,
            ActivationType::Softmax => {
                panic!(
                    "Softmax is not an element-wise operation; call apply_array or apply_slice instead"
                )
            }
        }
    }

    /// Apply the activation function to an `ndarray` array in place, using
    /// `ndarray`'s own elementwise and reduction operations rather than a
    /// hand-rolled loop.
    ///
    /// The `match` is done once, outside the loop, so each arm's loop body is
    /// a single expression the compiler can vectorise.
    pub fn apply_array(&self, x: &mut ArrayD<f32>) {
        match self {
            ActivationType::ReLU => x.mapv_inplace(|v| v.max(0.0)),
            ActivationType::Sigmoid => x.mapv_inplace(math::sigmoid),
            ActivationType::Tanh => x.mapv_inplace(math::tanh),
            ActivationType::Linear => {}
            ActivationType::Softmax => Self::softmax_in_place(x.view_mut()),
        }
    }

    /// Like `apply_array`, on a plain slice (softmax normalises the whole
    /// slice). Used by the recurrent layers on their gate buffers.
    pub fn apply_slice(&self, x: &mut [f32]) {
        match self {
            ActivationType::ReLU => x.iter_mut().for_each(|v| *v = v.max(0.0)),
            ActivationType::Sigmoid => x.iter_mut().for_each(|v| *v = math::sigmoid(*v)),
            ActivationType::Tanh => x.iter_mut().for_each(|v| *v = math::tanh(*v)),
            ActivationType::Linear => {}
            ActivationType::Softmax => Self::softmax_in_place(ArrayViewMut1::from(x)),
        }
    }

    /// Like `apply_array`, but a softmax normalises each lane along `axis`
    /// separately (e.g. per row with `axis = 1` on a 2D tensor) instead of
    /// the whole array. Elementwise activations ignore `axis`.
    pub fn apply_array_along(&self, x: &mut ArrayD<f32>, axis: Option<usize>) {
        match (self, axis) {
            (ActivationType::Softmax, Some(axis)) => {
                for lane in x.lanes_mut(Axis(axis)) {
                    Self::softmax_in_place(lane);
                }
            }
            _ => self.apply_array(x),
        }
    }

    /// Numerically stable softmax over every element of `x`, in place.
    fn softmax_in_place<D: Dimension>(mut x: ArrayViewMut<f32, D>) {
        if x.is_empty() {
            return;
        }

        // Subtract max for numerical stability (prevents overflow in exp()).
        let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        x.mapv_inplace(|v| math::exp(v - max));
        let sum = x.sum();
        x.mapv_inplace(|v| v / sum);
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ActivationLayer {
    pub activation_type: ActivationType,
    pub shape: TensorShape,
    /// Softmax only: the axis to normalise along (ONNX's `axis`, with the
    /// batch dimension dropped). Absent means the whole tensor at once,
    /// which is what models exported before this field existed expect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<usize>,
}

impl ActivationLayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        self.shape.clone()
    }

    /// Activations are element-wise (or, for softmax, shape-preserving),
    /// so output shape always matches input shape.
    pub fn output_shape(&self) -> TensorShape {
        self.input_shape()
    }

    /// Borrowing version of `forward_owned` (one copy of the input).
    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.forward_owned(input.clone())
    }

    /// Runs the layer on an input it may reuse: the executor hands a tensor
    /// over by value when this node is its last reader, so no copy is made.
    pub fn forward_owned(&self, input: Tensor) -> Tensor {
        assert_eq!(
            input.shape(),
            self.input_shape(),
            "Shape mismatch in ActivationLayer: expected {:?}, got {:?}",
            self.input_shape(),
            input.shape()
        );

        if let Some(axis) = self.axis {
            assert!(
                axis < input.data.ndim(),
                "ActivationLayer: softmax axis {} is out of range for a {}-D tensor",
                axis,
                input.data.ndim()
            );
        }

        let mut data = input.data;
        self.activation_type.apply_array_along(&mut data, self.axis);
        Tensor::from_array(data)
    }
}

impl ActivationLayer {
    /// Checks the fields the forward pass relies on (see `crate::validate`).
    pub(crate) fn validate_params(&self) -> Check {
        validate::shape("shape", &self.shape)?;
        match self.axis {
            Some(axis) if axis >= self.shape.dims().len() => {
                Err(format!("axis {axis} is out of range for shape {:?}", self.shape))
            }
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_relu_activation() {
        let activation = ActivationType::ReLU;
        assert_eq!(activation.apply(-1.0), 0.0);
        assert_eq!(activation.apply(0.0), 0.0);
        assert_eq!(activation.apply(1.0), 1.0);
    }

    #[test]
    fn test_sigmoid_activation() {
        let activation = ActivationType::Sigmoid;
        assert_eq!(activation.apply(0.0), 0.5);
        assert!(activation.apply(10.0) > 0.999);
        assert!(activation.apply(-10.0) < 0.001);
    }

    #[test]
    fn test_tanh_activation() {
        let activation = ActivationType::Tanh;
        assert_eq!(activation.apply(0.0), 0.0);
        assert_eq!(activation.apply(10.0), 1.0);
        assert_eq!(activation.apply(-10.0), -1.0);
    }

    #[test]
    fn test_linear_activation() {
        let activation = ActivationType::Linear;
        assert_eq!(activation.apply(0.0), 0.0);
        assert_eq!(activation.apply(1.0), 1.0);
        assert_eq!(activation.apply(-1.0), -1.0);
    }

    #[test]
    #[should_panic]
    fn test_softmax_apply_single_panics() {
        ActivationType::Softmax.apply(1.0);
    }

    #[test]
    fn test_activation_layer_forward() {
        let layer = ActivationLayer {
            activation_type: ActivationType::ReLU,
            axis: None,
            shape: TensorShape::Flat(3),
        };
        let input = Tensor::new(vec![-1.0, 0.0, 1.0], TensorShape::Flat(3));
        let output = layer.forward(&input);
        // ReLU: [-1.0, 0.0, 1.0] -> [0.0, 0.0, 1.0]
        assert_eq!(output.to_vec(), vec![0.0, 0.0, 1.0]);
    }

    /// Same as above, but sitting between conv layers on D3 data - this is
    /// the case that motivated storing a full TensorShape instead of assuming
    /// Flat.
    #[test]
    fn test_activation_layer_forward_d3() {
        let layer = ActivationLayer {
            activation_type: ActivationType::ReLU,
            axis: None,
            shape: TensorShape::D3 {
                dim1: 1,
                dim2: 2,
                dim3: 2,
            },
        };
        let input = Tensor::new(
            vec![-1.0, 0.0, 1.0, 2.0],
            TensorShape::D3 {
                dim1: 1,
                dim2: 2,
                dim3: 2,
            },
        );
        let output = layer.forward(&input);

        assert_eq!(
            output.shape(),
            TensorShape::D3 {
                dim1: 1,
                dim2: 2,
                dim3: 2,
            }
        );
        assert_eq!(output.to_vec(), vec![0.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    #[should_panic(expected = "Shape mismatch in ActivationLayer")]
    fn test_activation_layer_wrong_shape() {
        let layer = ActivationLayer {
            activation_type: ActivationType::ReLU,
            axis: None,
            shape: TensorShape::Flat(3),
        };
        let input = Tensor::new(vec![-1.0, 0.0], TensorShape::Flat(2));
        let _ = layer.forward(&input);
    }

    #[test]
    fn test_softmax_along_axis_normalises_each_lane() {
        let shape = TensorShape::D2 { dim1: 2, dim2: 3 };
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0], shape.clone());

        let per_row = ActivationLayer {
            activation_type: ActivationType::Softmax,
            shape: shape.clone(),
            axis: Some(1),
        }
        .forward(&input)
        .to_vec();
        // Each row sums to 1 on its own; the all-zero row is uniform.
        assert!((per_row[0..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        for v in &per_row[3..6] {
            assert!((v - 1.0 / 3.0).abs() < 1e-6);
        }

        let per_column = ActivationLayer {
            activation_type: ActivationType::Softmax,
            shape: shape.clone(),
            axis: Some(0),
        }
        .forward(&input)
        .to_vec();
        // Column j holds (input[0][j], input[1][j]); each column sums to 1.
        for j in 0..3 {
            assert!((per_column[j] + per_column[3 + j] - 1.0).abs() < 1e-6);
        }

        let whole = ActivationLayer { activation_type: ActivationType::Softmax, shape, axis: None }
            .forward(&input)
            .to_vec();
        assert!((whole.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
