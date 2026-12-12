use crate::validate::{self, Check};
use crate::tensor::{Tensor, TensorShape};
use serde::{Deserialize, Serialize};

/// A general row-major reshape - the Rust-side counterpart of ONNX's
/// `Reshape` when it isn't the `(batch, -1)` flatten pattern handled by
/// `FlattenLayer`. Like `SqueezeLayer`/`UnsqueezeLayer` it only changes the
/// declared shape, never the data order, so both shapes are stored
/// explicitly and just have to hold the same number of elements.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ReshapeLayer {
    pub input_shape: TensorShape,
    pub output_shape: TensorShape,
}

impl ReshapeLayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        self.input_shape.clone()
    }

    /// The shape this layer produces, given a matching input shape.
    pub fn output_shape(&self) -> TensorShape {
        self.output_shape.clone()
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
            "Shape mismatch in ReshapeLayer: expected {:?}, got {:?}",
            self.input_shape(),
            input.shape()
        );

        assert_eq!(
            self.input_shape.total_size(),
            self.output_shape.total_size(),
            "ReshapeLayer: input shape {:?} and output shape {:?} don't hold the same number of elements",
            self.input_shape,
            self.output_shape
        );

        input.into_reshaped(&self.output_shape())
    }
}

impl ReshapeLayer {
    /// Checks the fields the forward pass relies on (see `crate::validate`).
    pub(crate) fn validate_params(&self) -> Check {
        validate::shape("input_shape", &self.input_shape)?;
        validate::shape("output_shape", &self.output_shape)?;
        validate::same_size(&self.input_shape, &self.output_shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_forward_keeps_row_major_order() {
        let layer = ReshapeLayer {
            input_shape: TensorShape::D2 { dim1: 2, dim2: 3 },
            output_shape: TensorShape::D3 { dim1: 3, dim2: 2, dim3: 1 },
        };
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], layer.input_shape());
        let output = layer.forward(&input);
        assert_eq!(output.shape(), TensorShape::D3 { dim1: 3, dim2: 2, dim3: 1 });
        assert_eq!(output.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_forward_to_flat() {
        let layer = ReshapeLayer {
            input_shape: TensorShape::D2 { dim1: 1, dim2: 4 },
            output_shape: TensorShape::Flat(4),
        };
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], layer.input_shape());
        let output = layer.forward(&input);
        assert_eq!(output.shape(), TensorShape::Flat(4));
        assert_eq!(output.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    #[should_panic(expected = "Shape mismatch")]
    fn test_forward_rejects_wrong_input_shape() {
        let layer = ReshapeLayer {
            input_shape: TensorShape::D2 { dim1: 1, dim2: 4 },
            output_shape: TensorShape::Flat(4),
        };
        layer.forward(&Tensor::new(vec![0.0; 3], TensorShape::Flat(3)));
    }

    #[test]
    #[should_panic(expected = "don't hold the same number of elements")]
    fn test_forward_rejects_size_changing_shapes() {
        let layer = ReshapeLayer {
            input_shape: TensorShape::D2 { dim1: 1, dim2: 4 },
            output_shape: TensorShape::Flat(3),
        };
        layer.forward(&Tensor::new(vec![0.0; 4], layer.input_shape()));
    }
}
