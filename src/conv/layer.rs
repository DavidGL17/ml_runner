//! The `Conv2DLayer` type itself: fields and declared shapes only. The
//! forward pass lives in `gemm.rs`, shared by every Cargo feature - see
//! `conv/mod.rs`.

use crate::activation::ActivationType;
use crate::tensor::TensorShape;
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Conv2DLayer {
    /// Square kernel side. Ignored when `kernel_shape` is present.
    pub kernel_size: usize,
    /// Stride along both axes. Ignored when `strides` is present.
    pub stride: usize,
    /// Kernel size `[height, width]`, for non-square kernels. The exporter
    /// only writes it for those; absent, the kernel is `kernel_size` square.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_shape: Option<[usize; 2]>,
    /// Stride `[vertical, horizontal]`, when the two differ. Absent, both
    /// axes use `stride`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strides: Option<[usize; 2]>,
    /// Dilation `[vertical, horizontal]`: the spacing between kernel taps
    /// (1 = a plain conv). Absent, the conv is not dilated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dilations: Option<[usize; 2]>,
    /// Zero padding on every side. Ignored when `pads` is present.
    pub padding: usize,
    /// Per-side zero padding `[top, left, bottom, right]` (ONNX's `pads`
    /// order), for convs whose padding isn't the same on every side (e.g.
    /// TensorFlow `SAME` with an even kernel). The exporter only writes it
    /// for such convs; absent, every side uses `padding`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pads: Option<[usize; 4]>,
    pub input_channels: usize,
    pub output_channels: usize,
    pub height: usize,
    pub width: usize,
    #[serde(with = "crate::weights::f32_vec")]
    pub weights: Vec<f32>, // (C_out, C_in, kh, kw)
    #[serde(with = "crate::weights::f32_vec")]
    pub bias: Vec<f32>,    // (C_out)
    /// An activation fused into this layer by the exporter (it replaces a
    /// separate activation node reading only this layer's output), applied
    /// in place right after the layer's own computation. Absent in models
    /// exported before fusion existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activation: Option<ActivationType>,
}

impl Conv2DLayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        TensorShape::D3 {
            dim1: self.input_channels,
            dim2: self.height,
            dim3: self.width,
        }
    }

    /// Effective padding `[top, left, bottom, right]`.
    pub(super) fn pads(&self) -> [usize; 4] {
        self.pads.unwrap_or([self.padding; 4])
    }

    /// Effective kernel size `[kh, kw]`.
    pub(super) fn kernel_hw(&self) -> [usize; 2] {
        self.kernel_shape.unwrap_or([self.kernel_size; 2])
    }

    /// Effective stride `[sh, sw]`.
    pub(super) fn stride_hw(&self) -> [usize; 2] {
        self.strides.unwrap_or([self.stride; 2])
    }

    /// Effective dilation `[dh, dw]`.
    pub(super) fn dilation_hw(&self) -> [usize; 2] {
        self.dilations.unwrap_or([1; 2])
    }

    /// Spatial output size `(out_h, out_w)`.
    pub(super) fn output_hw(&self) -> (usize, usize) {
        let [top, left, bottom, right] = self.pads();
        let [kh, kw] = self.kernel_hw();
        let [sh, sw] = self.stride_hw();
        let [dh, dw] = self.dilation_hw();
        // A dilated kernel spans `d * (k - 1) + 1` input pixels.
        (
            (self.height + top + bottom - (dh * (kh - 1) + 1)) / sh + 1,
            (self.width + left + right - (dw * (kw - 1) + 1)) / sw + 1,
        )
    }

    /// The shape this layer produces, given a matching input shape.
    pub fn output_shape(&self) -> TensorShape {
        let (out_h, out_w) = self.output_hw();
        TensorShape::D3 {
            dim1: self.output_channels,
            dim2: out_h,
            dim3: out_w,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_conv2d_layer_output_shape() {
        let layer = Conv2DLayer {
            kernel_size: 3,
            stride: 1,
            kernel_shape: None,
            strides: None,
            dilations: None,
            padding: 1,
            pads: None,
            input_channels: 3,
            output_channels: 3,
            height: 224,
            width: 224,
            weights: vec![0.0; 3 * 3 * 3 * 3],
            bias: vec![0.0; 3],
            activation: None,
        };

        assert_eq!(
            layer.output_shape(),
            TensorShape::D3 {
                dim1: 3,
                dim2: 224,
                dim3: 224,
            }
        );
    }
}