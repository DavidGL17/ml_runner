use crate::tensor::{Tensor, TensorShape};
use crate::validate::{self, Check};
use serde::{Deserialize, Serialize};

/// An inference-mode batch normalization, as a per-channel affine map:
/// `y = x * scale[c] + shift[c]`, where `c` is the index along the first
/// (channel) axis - the features of a `Flat` tensor, the rows of a `D2`
/// `(C, L)` tensor, the planes of a `D3` `(C, H, W)` tensor.
///
/// The exporter folds ONNX's `BatchNormalization` (`gamma`, `beta`, running
/// `mean` and `var`, `epsilon`) into `scale = gamma / sqrt(var + epsilon)`
/// and `shift = beta - mean * scale`, and folds that into the preceding
/// conv or dense layer whenever it can; this layer is what's left when it
/// can't (e.g. a BN right after the model input, an `Add` or a pool).
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct BatchNormLayer {
    pub shape: TensorShape,
    /// One factor per channel.
    #[serde(with = "crate::weights::f32_vec")]
    pub scale: Vec<f32>,
    /// One offset per channel.
    #[serde(with = "crate::weights::f32_vec")]
    pub shift: Vec<f32>,
}

impl BatchNormLayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        self.shape.clone()
    }

    /// The shape this layer produces: the same as its input.
    pub fn output_shape(&self) -> TensorShape {
        self.shape.clone()
    }

    /// Checks the fields the forward pass relies on (see `crate::validate`).
    pub(crate) fn validate_params(&self) -> Check {
        validate::shape("shape", &self.shape)?;
        let channels = self.shape.dims()[0];
        validate::length("scale", self.scale.len(), channels, "one per channel (first axis of shape)")?;
        validate::length("shift", self.shift.len(), channels, "one per channel (first axis of shape)")
    }

    /// Borrowing version of `forward_owned` (one copy of the input).
    pub fn forward(&self, input: &Tensor) -> Tensor {
        self.forward_owned(input.clone())
    }

    /// Applies the affine map in place on an input the executor handed
    /// over by value.
    pub fn forward_owned(&self, input: Tensor) -> Tensor {
        assert_eq!(
            input.shape(),
            self.input_shape(),
            "Shape mismatch in BatchNormLayer: expected {:?}, got {:?}",
            self.input_shape(),
            input.shape()
        );
        let channels = self.shape.dims()[0];
        assert!(
            self.scale.len() == channels && self.shift.len() == channels,
            "BatchNormLayer has {} scales and {} shifts for {channels} channels",
            self.scale.len(),
            self.shift.len()
        );

        let mut data = if input.data.is_standard_layout() {
            input.data
        } else {
            input.data.as_standard_layout().into_owned()
        };
        let flat = data.as_slice_mut().expect("standard layout is contiguous");
        let inner = flat.len() / channels;
        for ((block, &scale), &shift) in flat.chunks_exact_mut(inner).zip(&self.scale).zip(&self.shift) {
            for v in block {
                *v = *v * scale + shift;
            }
        }
        Tensor::from_array(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_forward_flat_is_per_feature() {
        let layer = BatchNormLayer {
            shape: TensorShape::Flat(3),
            scale: vec![1.0, 2.0, -1.0],
            shift: vec![0.0, 1.0, 0.5],
        };
        let output = layer.forward(&Tensor::new(vec![1.0, 2.0, 3.0], layer.input_shape()));
        assert_eq!(output.to_vec(), vec![1.0, 5.0, -2.5]);
    }

    #[test]
    fn test_forward_d3_is_per_plane() {
        let layer = BatchNormLayer {
            shape: TensorShape::D3 { dim1: 2, dim2: 1, dim3: 2 },
            scale: vec![2.0, 0.5],
            shift: vec![1.0, -1.0],
        };
        let output = layer.forward(&Tensor::new(vec![1.0, 2.0, 4.0, 6.0], layer.input_shape()));
        assert_eq!(output.shape(), layer.output_shape());
        assert_eq!(output.to_vec(), vec![3.0, 5.0, 1.0, 2.0]);
    }

    #[test]
    fn test_forward_d2_is_per_row() {
        let layer = BatchNormLayer {
            shape: TensorShape::D2 { dim1: 2, dim2: 3 },
            scale: vec![1.0, 10.0],
            shift: vec![0.0, 0.0],
        };
        let output = layer.forward(&Tensor::new(vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0], layer.input_shape()));
        assert_eq!(output.to_vec(), vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0]);
    }

    #[test]
    #[should_panic(expected = "Shape mismatch")]
    fn test_forward_rejects_wrong_shape() {
        let layer = BatchNormLayer {
            shape: TensorShape::Flat(2),
            scale: vec![1.0; 2],
            shift: vec![0.0; 2],
        };
        layer.forward(&Tensor::new(vec![0.0; 3], TensorShape::Flat(3)));
    }
}
