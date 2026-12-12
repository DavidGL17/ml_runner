//! The `MaxPool2DLayer` type itself: fields, declared shapes and input
//! validation. The forward pass lives in a sibling module - `scalar.rs` by
//! default, or `simd.rs` with the `simd` Cargo feature - see
//! `maxpool/mod.rs`.

use crate::validate::{self, Check};
use crate::tensor::{Tensor, TensorShape};
use serde::{Deserialize, Serialize};

/// Output length of a pooling window along one axis: input length `in_len`,
/// kernel `k`, stride `stride`, padding `pad_begin` / `pad_end`. Floor mode
/// keeps only windows that fit inside the padded input. Ceil mode rounds up
/// instead, so a last window may hang over the end, but, as in PyTorch and
/// ONNX, it is dropped when it would start past the input (in the trailing
/// padding). Shared with `AvgPool2DLayer`.
pub(crate) fn pool_output_len(in_len: usize, k: usize, stride: usize, pad_begin: usize, pad_end: usize, ceil_mode: bool) -> usize {
    let span = in_len + pad_begin + pad_end - k;
    if !ceil_mode {
        return span / stride + 1;
    }
    let out = span.div_ceil(stride) + 1;
    if (out - 1) * stride >= in_len + pad_begin { out - 1 } else { out }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct MaxPool2DLayer {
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
    /// Per-side padding `[top, left, bottom, right]` (ONNX's `pads` order),
    /// when the sides differ.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pads: Option<[usize; 4]>,
    /// Ceil-mode output size (ONNX `ceil_mode=1`, PyTorch `ceil_mode=True`):
    /// a last, partial window is kept, unless it would start in the
    /// trailing padding. See [`pool_output_len`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ceil_mode: bool,
    pub channels: usize,
    pub height: usize,
    pub width: usize,
}

impl MaxPool2DLayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        TensorShape::D3 {
            dim1: self.channels,
            dim2: self.height,
            dim3: self.width,
        }
    }

    /// Effective kernel size `[kh, kw]`.
    pub(super) fn kernel_hw(&self) -> [usize; 2] {
        self.kernel_shape.unwrap_or([self.kernel_size; 2])
    }

    /// Effective stride `[sh, sw]`.
    pub(super) fn stride_hw(&self) -> [usize; 2] {
        self.strides.unwrap_or([self.stride; 2])
    }

    /// Effective padding `[top, left, bottom, right]`.
    pub(super) fn pads(&self) -> [usize; 4] {
        self.pads.unwrap_or([self.padding; 4])
    }

    /// Spatial output size `(out_h, out_w)`.
    pub(super) fn output_hw(&self) -> (usize, usize) {
        let [kh, kw] = self.kernel_hw();
        let [sh, sw] = self.stride_hw();
        let [top, left, bottom, right] = self.pads();
        (
            pool_output_len(self.height, kh, sh, top, bottom, self.ceil_mode),
            pool_output_len(self.width, kw, sw, left, right, self.ceil_mode),
        )
    }

    /// The shape this layer produces, given a matching input shape.
    /// Channel count is unchanged - pooling only downsamples spatially.
    pub fn output_shape(&self) -> TensorShape {
        let (out_h, out_w) = self.output_hw();
        TensorShape::D3 {
            dim1: self.channels,
            dim2: out_h,
            dim3: out_w,
        }
    }

    /// Checks the input shape. Shared by both forward backends so they
    /// panic identically.
    pub(super) fn validate(&self, input: &Tensor) {
        assert_eq!(
            input.shape(),
            self.input_shape(),
            "Shape mismatch in MaxPool2DLayer: expected {:?}, got {:?}",
            self.input_shape(),
            input.shape()
        );
    }
}

// `forward` is provided by whichever backend is compiled in, so these tests
// exercise the active backend: run them with and without `--features simd`.
impl MaxPool2DLayer {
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

    #[test]
    fn test_maxpool2d_layer_output_shape() {
        let layer = MaxPool2DLayer {
            kernel_size: 2,
            stride: 2,
            padding: 0,
            kernel_shape: None,
            strides: None,
            pads: None,
            ceil_mode: false,
            channels: 3,
            height: 224,
            width: 224,
        };

        assert_eq!(
            layer.output_shape(),
            TensorShape::D3 {
                dim1: 3,
                dim2: 112,
                dim3: 112,
            }
        );
    }

    #[test]
    fn test_forward_basic_2x2_no_padding() {
        let layer = MaxPool2DLayer {
            kernel_size: 2,
            stride: 2,
            padding: 0,
            kernel_shape: None,
            strides: None,
            pads: None,
            ceil_mode: false,
            channels: 1,
            height: 4,
            width: 4,
        };

        #[rustfmt::skip]
        let input = Tensor::new(
            vec![
                1.0,  3.0,  2.0,  4.0,
                5.0,  6.0,  1.0,  0.0,
                9.0,  2.0,  8.0,  7.0,
                1.0,  1.0,  3.0,  4.0,
            ],
            layer.input_shape(),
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
        // top-left window max(1,3,5,6)=6, top-right max(2,4,1,0)=4
        // bottom-left max(9,2,1,1)=9, bottom-right max(8,7,3,4)=8
        assert_eq!(output.to_vec(), vec![6.0, 4.0, 9.0, 8.0]);
    }

    #[test]
    fn test_forward_overlapping_windows_stride_less_than_kernel() {
        let layer = MaxPool2DLayer {
            kernel_size: 2,
            stride: 1,
            padding: 0,
            kernel_shape: None,
            strides: None,
            pads: None,
            ceil_mode: false,
            channels: 1,
            height: 3,
            width: 3,
        };

        #[rustfmt::skip]
        let input = Tensor::new(
            vec![
                1.0, 2.0, 3.0,
                4.0, 5.0, 6.0,
                7.0, 8.0, 9.0,
            ],
            layer.input_shape(),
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
        // window maxes: max(1,2,4,5)=5, max(2,3,5,6)=6, max(4,5,7,8)=8, max(5,6,8,9)=9
        assert_eq!(output.to_vec(), vec![5.0, 6.0, 8.0, 9.0]);
    }

    #[test]
    fn test_forward_with_padding_ignores_padded_cells() {
        // A single 3x3 window over a 2x2 input, padded by 1 on each side.
        // If padding were (incorrectly) treated as zero, a window of all
        // negative real values would report 0.0 as the max instead of the
        // true (negative) maximum.
        let layer = MaxPool2DLayer {
            kernel_size: 3,
            stride: 1,
            padding: 1,
            kernel_shape: None,
            strides: None,
            pads: None,
            ceil_mode: false,
            channels: 1,
            height: 2,
            width: 2,
        };

        #[rustfmt::skip]
        let input = Tensor::new(
            vec![
                -5.0, -2.0,
                -8.0, -1.0,
            ],
            layer.input_shape(),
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
        // Every output window covers the whole 2x2 input (plus ignored
        // padding), so every position reports the same true max: -1.0.
        assert_eq!(output.to_vec(), vec![-1.0, -1.0, -1.0, -1.0]);
    }

    #[test]
    fn test_forward_multi_channel_independent() {
        let layer = MaxPool2DLayer {
            kernel_size: 2,
            stride: 2,
            padding: 0,
            kernel_shape: None,
            strides: None,
            pads: None,
            ceil_mode: false,
            channels: 2,
            height: 2,
            width: 2,
        };

        #[rustfmt::skip]
        let input = Tensor::new(
            vec![
                // channel 0
                1.0, 2.0,
                3.0, 4.0,
                // channel 1
                40.0, 30.0,
                20.0, 10.0,
            ],
            layer.input_shape(),
        );

        let output = layer.forward(&input);

        assert_eq!(output.to_vec(), vec![4.0, 40.0]);
    }

    #[test]
    #[should_panic(expected = "Shape mismatch")]
    fn test_forward_rejects_wrong_input_shape() {
        let layer = MaxPool2DLayer {
            kernel_size: 2,
            stride: 2,
            padding: 0,
            kernel_shape: None,
            strides: None,
            pads: None,
            ceil_mode: false,
            channels: 3,
            height: 224,
            width: 224,
        };
        let wrong_input = Tensor::new(vec![0.0; 10], TensorShape::Flat(10));
        layer.forward(&wrong_input);
    }

    #[test]
    fn test_pool_output_len() {
        // Floor mode: windows that fit.
        assert_eq!(pool_output_len(5, 2, 2, 0, 0, false), 2);
        // Ceil mode keeps the partial last window...
        assert_eq!(pool_output_len(5, 2, 2, 0, 0, true), 3);
        // ...and changes nothing when the windows tile exactly.
        assert_eq!(pool_output_len(6, 2, 2, 0, 0, true), 3);
        // A last window that would start in the trailing padding is
        // dropped: in 4 + pads 1/1, k 2, s 3 -> ceil(4/3)+1 = 3, but window
        // 2 would start at 6 >= 4 + 1.
        assert_eq!(pool_output_len(4, 2, 3, 1, 1, true), 2);
        assert_eq!(pool_output_len(7, 3, 2, 1, 1, true), 4);
    }

    /// Naive reference over the effective geometry: skips cells outside the
    /// input, whether padding or a ceil-mode overhang.
    fn reference(layer: &MaxPool2DLayer, input: &[f32]) -> Vec<f32> {
        let (out_h, out_w) = layer.output_hw();
        let ([kh, kw], [sh, sw], [top, left, _, _]) = (layer.kernel_hw(), layer.stride_hw(), layer.pads());
        let mut out = Vec::new();
        for c in 0..layer.channels {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut m = f32::NEG_INFINITY;
                    for i in 0..kh {
                        for j in 0..kw {
                            let ih = (oh * sh + i) as isize - top as isize;
                            let iw = (ow * sw + j) as isize - left as isize;
                            if ih >= 0 && iw >= 0 && (ih as usize) < layer.height && (iw as usize) < layer.width {
                                m = m.max(input[(c * layer.height + ih as usize) * layer.width + iw as usize]);
                            }
                        }
                    }
                    out.push(m);
                }
            }
        }
        out
    }

    #[test]
    fn test_forward_per_axis_and_ceil_mode_match_reference() {
        // ([kh, kw], [sh, sw], [top, left, bottom, right], ceil_mode, channels, h, w, expected (out_h, out_w))
        let cases = [
            ([2, 2], [2, 2], [0, 0, 0, 0], true, 2, 5, 5, (3, 3)),
            ([3, 3], [2, 2], [1, 1, 1, 1], true, 1, 6, 20, (4, 11)),
            ([1, 3], [1, 2], [0, 1, 0, 1], false, 2, 4, 19, (4, 10)),
            ([3, 2], [2, 1], [1, 0, 0, 0], true, 3, 8, 21, (4, 20)),
            ([2, 3], [3, 2], [0, 0, 1, 1], false, 1, 9, 30, (3, 15)),
            ([3, 3], [3, 3], [0, 0, 0, 0], true, 2, 10, 26, (4, 9)),
        ];
        for (seed, &(k, s, pads, ceil_mode, channels, h, w, expected_hw)) in cases.iter().enumerate() {
            let layer = MaxPool2DLayer {
                kernel_size: k[0],
                stride: s[0],
                padding: 0,
                kernel_shape: Some(k),
                strides: Some(s),
                pads: Some(pads),
                ceil_mode,
                channels,
                height: h,
                width: w,
            };
            assert_eq!(layer.output_hw(), expected_hw, "case {seed}");
            let data: Vec<f32> = (0..channels * h * w)
                .map(|i| ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed as u32) >> 20) as f32 % 31.0 - 15.0)
                .collect();
            let got = layer.forward(&Tensor::new(data.clone(), layer.input_shape())).to_vec();
            assert_eq!(got, reference(&layer, &data), "case {seed}");
        }
    }

    /// kernel 1 with padding 1: the corner output windows would lie
    /// entirely in the padding, so `validate_params` rejects it.
    #[test]
    fn test_validate_params_rejects_window_entirely_in_padding() {
        let layer = MaxPool2DLayer {
            kernel_size: 1,
            stride: 1,
            padding: 1,
            kernel_shape: None,
            strides: None,
            pads: None,
            ceil_mode: false,
            channels: 1,
            height: 2,
            width: 2,
        };
        let err = layer.validate_params().unwrap_err();
        assert!(err.contains("padding 1 must be smaller than the kernel (1)"), "{err}");
    }

    /// An input of -inf is valid data: the max of a window of -inf is -inf.
    #[test]
    fn test_forward_accepts_negative_infinity() {
        let layer = MaxPool2DLayer {
            kernel_shape: None,
            strides: None,
            pads: None,
            ceil_mode: false,
            kernel_size: 2,
            stride: 2,
            padding: 0,
            channels: 1,
            height: 2,
            width: 2,
        };
        let input = Tensor::new(vec![f32::NEG_INFINITY; 4], layer.input_shape());
        assert_eq!(layer.forward(&input).to_vec(), vec![f32::NEG_INFINITY]);
    }
}