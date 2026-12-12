use crate::maxpool::pool_output_len;
use crate::validate::{self, Check};
use crate::tensor::{Tensor, TensorShape};
use serde::{Deserialize, Serialize};

/// 2D average pooling over a (C, H, W) tensor - the Rust-side counterpart
/// of ONNX's `AveragePool` (and of `GlobalAveragePool`, exported as a
/// kernel covering the whole input). Same geometry fields as
/// `MaxPool2DLayer`. `count_include_pad` picks the divisor for windows
/// overlapping the padding: the window's size within the padded input when
/// true (PyTorch's default), or only the in-bounds element count when false
/// (ONNX's default). Either way, the part of a ceil-mode window that hangs
/// past the trailing padding is never counted, as in PyTorch and ONNX
/// Runtime.
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct AvgPool2DLayer {
    /// Square kernel side. Ignored when `kernel_shape` is present.
    pub kernel_size: usize,
    /// Stride along both axes. Ignored when `strides` is present.
    pub stride: usize,
    /// Padding on every side. Ignored when `pads` is present.
    pub padding: usize,
    /// Kernel size `[height, width]`, for non-square kernels. The exporter
    /// only writes the optional geometry fields when a model needs them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_shape: Option<[usize; 2]>,
    /// Stride `[vertical, horizontal]`, when the two differ.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strides: Option<[usize; 2]>,
    /// Per-side padding `[top, left, bottom, right]`, when the sides differ.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pads: Option<[usize; 4]>,
    /// Ceil-mode output size, see `MaxPool2DLayer::ceil_mode`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ceil_mode: bool,
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    #[serde(default)]
    pub count_include_pad: bool,
}

impl AvgPool2DLayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        TensorShape::D3 {
            dim1: self.channels,
            dim2: self.height,
            dim3: self.width,
        }
    }

    fn kernel_hw(&self) -> [usize; 2] {
        self.kernel_shape.unwrap_or([self.kernel_size; 2])
    }

    fn stride_hw(&self) -> [usize; 2] {
        self.strides.unwrap_or([self.stride; 2])
    }

    fn pads(&self) -> [usize; 4] {
        self.pads.unwrap_or([self.padding; 4])
    }

    /// Spatial output size `(out_h, out_w)`.
    fn output_hw(&self) -> (usize, usize) {
        let [kh, kw] = self.kernel_hw();
        let [sh, sw] = self.stride_hw();
        let [top, left, bottom, right] = self.pads();
        (
            pool_output_len(self.height, kh, sh, top, bottom, self.ceil_mode),
            pool_output_len(self.width, kw, sw, left, right, self.ceil_mode),
        )
    }

    /// The shape this layer produces, given a matching input shape.
    pub fn output_shape(&self) -> TensorShape {
        let (out_h, out_w) = self.output_hw();
        TensorShape::D3 {
            dim1: self.channels,
            dim2: out_h,
            dim3: out_w,
        }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        assert_eq!(
            input.shape(),
            self.input_shape(),
            "Shape mismatch in AvgPool2DLayer: expected {:?}, got {:?}",
            self.input_shape(),
            input.shape()
        );

        let (out_h, out_w) = self.output_hw();
        let data = input.data.as_standard_layout();
        let x = data.as_slice().expect("standard layout is contiguous");
        let (h, w) = (self.height, self.width);
        let ([kh, kw], [sh, sw]) = (self.kernel_hw(), self.stride_hw());
        let [top, left, bottom, right] = self.pads();
        let mut out = Vec::with_capacity(self.channels * out_h * out_w);
        for c in 0..self.channels {
            let plane = &x[c * h * w..(c + 1) * h * w];
            for oh in 0..out_h {
                // Window rows in padded coordinates: `h0..h_pad_end` within
                // the padded input (what count_include_pad divides by), and
                // `h_start..h_end` within the real input.
                let h0 = oh * sh;
                let h_pad_end = (h0 + kh).min(h + top + bottom);
                let (h_start, h_end) = (h0.max(top) - top, h_pad_end.min(h + top).max(top) - top);
                for ow in 0..out_w {
                    let w0 = ow * sw;
                    let w_pad_end = (w0 + kw).min(w + left + right);
                    let (w_start, w_end) = (w0.max(left) - left, w_pad_end.min(w + left).max(left) - left);
                    let mut sum = 0.0f32;
                    for ih in h_start..h_end {
                        for iw in w_start..w_end {
                            sum += plane[ih * w + iw];
                        }
                    }
                    let count = if self.count_include_pad {
                        (h_pad_end - h0) * (w_pad_end - w0)
                    } else {
                        (h_end.saturating_sub(h_start)) * (w_end.saturating_sub(w_start))
                    };
                    out.push(sum / count as f32);
                }
            }
        }
        Tensor::new(out, self.output_shape())
    }
}

impl AvgPool2DLayer {
    /// Checks the fields the forward pass relies on (see `crate::validate`).
    /// Padding smaller than the kernel along each axis (as ONNX requires)
    /// guarantees every window overlaps at least one real input element;
    /// a ceil-mode window that would start in the trailing padding is
    /// dropped by `pool_output_len`.
    pub(crate) fn validate_params(&self) -> Check {
        validate::positive("channels", self.channels)?;
        let [kh, kw] = self.kernel_hw();
        let [top, left, bottom, right] = self.pads();
        validate::window_2d([kh, kw], self.stride_hw(), [1, 1], self.height, self.width, [top, left, bottom, right])?;
        for (pad, k) in [(top, kh), (bottom, kh), (left, kw), (right, kw)] {
            if pad >= k {
                return Err(format!("padding {pad} must be smaller than the kernel ({k}) along its axis"));
            }
        }
        validate::product("input element count", &[self.channels, self.height, self.width]).map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(kernel_size: usize, stride: usize, padding: usize, count_include_pad: bool) -> AvgPool2DLayer {
        AvgPool2DLayer {
            kernel_size,
            stride,
            padding,
            kernel_shape: None,
            strides: None,
            pads: None,
            ceil_mode: false,
            channels: 1,
            height: 2,
            width: 2,
            count_include_pad,
        }
    }

    #[test]
    fn test_forward_simple() {
        let layer = layer(2, 2, 0, false);
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 6.0], layer.input_shape());
        let output = layer.forward(&input);
        assert_eq!(output.shape(), TensorShape::D3 { dim1: 1, dim2: 1, dim3: 1 });
        assert_eq!(output.to_vec(), vec![3.0]);
    }

    #[test]
    fn test_forward_kernel_one_is_identity() {
        let layer = layer(1, 1, 0, false);
        let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], layer.input_shape());
        assert_eq!(layer.forward(&input).to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_forward_padding_divisor() {
        // Top-left window of a padded 2x2 input only covers input[0][0].
        let excluded = layer(2, 1, 1, false);
        let included = layer(2, 1, 1, true);
        let input = Tensor::new(vec![4.0, 0.0, 0.0, 0.0], excluded.input_shape());
        assert_eq!(excluded.forward(&input).to_vec()[0], 4.0);
        assert_eq!(included.forward(&input).to_vec()[0], 1.0);
    }

    #[test]
    fn test_forward_ceil_mode_overhang_is_not_counted() {
        // 3x3 input, k 2, s 2, ceil mode: 2x2 output whose right/bottom
        // windows hang over the input. The overhang isn't padding, so it
        // is left out of the divisor even with count_include_pad.
        for count_include_pad in [false, true] {
            let layer = AvgPool2DLayer {
                kernel_size: 2,
                stride: 2,
                padding: 0,
                kernel_shape: None,
                strides: None,
                pads: None,
                ceil_mode: true,
                channels: 1,
                height: 3,
                width: 3,
                count_include_pad,
            };
            let input = Tensor::new((1..=9).map(|v| v as f32).collect(), layer.input_shape());
            let output = layer.forward(&input);
            assert_eq!(output.shape(), TensorShape::D3 { dim1: 1, dim2: 2, dim3: 2 });
            assert_eq!(output.to_vec(), vec![3.0, 4.5, 7.5, 9.0]);
        }
    }

    #[test]
    fn test_forward_non_square_asymmetric() {
        // 2x4 input, kernel [1, 3], strides [1, 2], pads left 1 / right 0:
        // per row, windows cover columns {pad, 0, 1} and {1, 2, 3}.
        let make = |count_include_pad| AvgPool2DLayer {
            kernel_size: 1,
            stride: 1,
            padding: 0,
            kernel_shape: Some([1, 3]),
            strides: Some([1, 2]),
            pads: Some([0, 1, 0, 0]),
            ceil_mode: false,
            channels: 1,
            height: 2,
            width: 4,
            count_include_pad,
        };
        let data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let excluded = make(false);
        let input = Tensor::new(data.clone(), excluded.input_shape());
        assert_eq!(excluded.output_shape(), TensorShape::D3 { dim1: 1, dim2: 2, dim3: 2 });
        assert_eq!(excluded.forward(&input).to_vec(), vec![1.5, 3.0, 5.5, 7.0]);
        assert_eq!(make(true).forward(&input).to_vec(), vec![1.0, 3.0, 11.0 / 3.0, 7.0]);
    }
}
