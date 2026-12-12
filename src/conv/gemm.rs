//! Forward-pass implementation for `Conv2DLayer`: im2col followed by a
//! single matrix multiply. Used with every Cargo feature - see
//! `conv/mod.rs`.
//!
//! The input is unrolled into a `(C_in * k * k) x (out_h * out_w)` column
//! matrix (zeros where the kernel overlaps the padding), so the whole
//! convolution becomes `weights (C_out x C_in*k*k) . cols + bias`. That
//! product goes through `ndarray`'s `.dot()`: a BLAS `sgemm` with the
//! `blas` feature, or `matrixmultiply`'s blocked GEMM otherwise - the same
//! split as `linear/scalar.rs`. The column matrix costs `k * k` times the
//! input's memory; a 1x1, stride-1, unpadded conv skips it, since its
//! input already is that matrix.

use super::Conv2DLayer;
use crate::linear::matvec_bias;
use crate::tensor::Tensor;
use crate::parallel::for_row_chunks;
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayView1, ArrayView2, ArrayView3, ArrayViewMut2, Axis, Ix3};


impl Conv2DLayer {
    pub fn forward(&self, input: &Tensor) -> Tensor {
        assert_eq!(
            input.shape(),
            self.input_shape(),
            "Shape mismatch in Conv2DLayer: expected {:?}, got {:?}",
            self.input_shape(),
            input.shape()
        );

        let (out_h, out_w) = self.output_hw();
        let input_view: ArrayView3<f32> = input
            .data
            .view()
            .into_dimensionality::<Ix3>()
            .expect("Conv2DLayer input is not 3-D");
        let input_std = input_view.as_standard_layout();
        let input_flat = input_std.as_slice().expect("standard layout is contiguous");

        if self.group != 1 {
            return self.forward_grouped(input_flat, out_h, out_w);
        }

        let [kh, kw] = self.kernel_hw();
        let patch = self.input_channels * kh * kw;

        let weights = ArrayView2::from_shape((self.output_channels, patch), &self.weights).expect(
            "Conv2DLayer weights length doesn't match output_channels * input_channels * kh * kw",
        );
        let bias = ArrayView1::from(&self.bias);

        // A conv with a single output position (e.g. a kernel as large as its
        // input, used as a learned global pool) is a matrix-vector product:
        // GEMM kernels handle a one-column right-hand side poorly, so it goes
        // through the dense layer's matvec instead, with the bias and any
        // fused activation applied there.
        if out_h * out_w == 1 {
            return self.forward_single_position(input_flat);
        }

        // (C_out x C_in*kh*kw) . (C_in*kh*kw x out_h*out_w), bias broadcast per row.
        let mut output = if [kh, kw] == [1, 1] && self.stride_hw() == [1, 1] && self.pads() == [0; 4] {
            let cols = input_std
                .view()
                .into_shape_with_order((self.input_channels, out_h * out_w))
                .expect("standard-layout input reshapes to (C_in, H * W)");
            gemm(&weights, &cols)
        } else {
            // A buffer reused across calls (thread-local) was tried here and
            // measured no faster: once the executor frees each tensor after
            // its last use, the allocator hands this memory straight back.
            let mut buffer = Vec::new();
            self.im2col(input_flat, self.input_channels, out_h, out_w, &mut buffer);
            let cols = ArrayView2::from_shape((patch, out_h * out_w), &buffer[..])
                .expect("im2col fills exactly rows * n elements");
            gemm(&weights, &cols)
        };
        output += &bias.insert_axis(Axis(1));
        if let Some(activation) = &self.activation {
            let flat = output.as_slice_mut().expect("GEMM output is in standard layout");
            activation.apply_slice(flat);
        }

        let output = output
            .into_shape_with_order((self.output_channels, out_h, out_w))
            .expect("conv GEMM output reshapes to (C_out, out_h, out_w)");
        Tensor::from_array(output.into_dyn())
    }

    /// `forward` for a conv whose output is `(C_out, 1, 1)`: one column of
    /// im2col (the patch under the single kernel position) times the
    /// weights, as a matrix-vector product.
    fn forward_single_position(&self, input: &[f32]) -> Tensor {
        let mut patch = Vec::new();
        self.im2col(input, self.input_channels, 1, 1, &mut patch);
        let out = matvec_bias(&patch, &self.weights, &self.bias, self.activation);
        Tensor::new(out, self.output_shape())
    }

    /// Unrolls a `(channels, H, W)` input (row-major) into the column
    /// matrix: row `(ic * kh + i) * kw + j`, column `oh * out_w + ow` holds
    /// the input pixel that kernel tap `(i, j)` multiplies for that output
    /// pixel: `(oh * sh + i * dh - pad_top, ow * sw + j * dw - pad_left)`.
    /// `channels` is `input_channels`, or one group's share of them.
    ///
    /// Every element is written exactly once, in order: for each tap the
    /// range of output columns that lands inside the input is worked out
    /// up front (`tap_range`), so only the borders are zero-filled and the
    /// in-bounds stretch is a straight copy when the horizontal stride is 1.
    ///
    /// Fills `cols` (cleared first) in row-major order.
    pub(super) fn im2col(&self, input: &[f32], channels: usize, out_h: usize, out_w: usize, cols: &mut Vec<f32>) {
        let [kh, kw] = self.kernel_hw();
        let [sh, sw] = self.stride_hw();
        let [dh, dw] = self.dilation_hw();
        // Only the leading pads place the input; the trailing ones only
        // set out_h / out_w, which the callers already worked out.
        let [pad_top, pad_left, _, _] = self.pads();
        let rows = channels * kh * kw;
        let n = out_h * out_w;

        cols.clear();
        cols.reserve(rows * n);
        for ic in 0..channels {
            let plane = &input[ic * self.height * self.width..(ic + 1) * self.height * self.width];
            for i in 0..kh {
                let (oh_lo, oh_hi) = tap_range(i * dh, pad_top, sh, self.height, out_h);
                for j in 0..kw {
                    let (ow_lo, ow_hi) = tap_range(j * dw, pad_left, sw, self.width, out_w);

                    // Output rows whose input row is padding: all zeros.
                    cols.resize(cols.len() + oh_lo * out_w, 0.0);
                    for oh in oh_lo..oh_hi {
                        // A tap that only ever reads padding along this axis
                        // (possible with stride > 1) copies nothing; its
                        // `iw_lo` would point past the end of the row.
                        if ow_lo == ow_hi {
                            cols.resize(cols.len() + out_w, 0.0);
                            continue;
                        }
                        let ih = oh * sh + i * dh - pad_top;
                        let src_row = &plane[ih * self.width..(ih + 1) * self.width];
                        let iw_lo = ow_lo * sw + j * dw - pad_left;

                        cols.resize(cols.len() + ow_lo, 0.0);
                        if sw == 1 {
                            cols.extend_from_slice(&src_row[iw_lo..iw_lo + (ow_hi - ow_lo)]);
                        } else {
                            cols.extend(src_row[iw_lo..].iter().step_by(sw).take(ow_hi - ow_lo));
                        }
                        cols.resize(cols.len() + (out_w - ow_hi), 0.0);
                    }
                    cols.resize(cols.len() + (out_h - oh_hi) * out_w, 0.0);
                }
            }
        }
        debug_assert_eq!(cols.len(), rows * n, "im2col fills exactly rows * n elements");
    }
}

/// `weights . cols`, split by output channel (rows of `weights`) across
/// threads with the `parallel` feature (see `crate::parallel`).
fn gemm(weights: &ArrayView2<f32>, cols: &ArrayView2<f32>) -> Array2<f32> {
    let (rows, n) = (weights.nrows(), cols.ncols());
    let mut out = vec![0.0f32; rows * n];
    gemm_into(weights, cols, &mut out);
    Array2::from_shape_vec((rows, n), out).expect("output holds rows * n values")
}

/// `gemm`, writing the `weights.nrows() x cols.ncols()` product into `out`.
pub(super) fn gemm_into(weights: &ArrayView2<f32>, cols: &ArrayView2<f32>, out: &mut [f32]) {
    let (rows, n) = (weights.nrows(), cols.ncols());
    debug_assert_eq!(out.len(), rows * n);
    for_row_chunks(out, rows, rows * weights.ncols() * n, |first, chunk| {
        let chunk_rows = chunk.len() / n;
        let w = weights.slice(s![first..first + chunk_rows, ..]);
        let mut o = ArrayViewMut2::from_shape((chunk_rows, n), chunk).expect("chunk holds whole rows");
        general_mat_mul(1.0, &w, cols, 0.0, &mut o);
    });
}

/// For a kernel tap at offset `t` along one axis (`tap * dilation`), the
/// range `lo..hi` of output positions `o` whose input index
/// `o * stride + t - pad` falls inside `0..in_len` (`pad` is the leading
/// padding along that axis). Empty (`lo == hi`) when the tap only ever
/// reads padding.
pub(super) fn tap_range(t: usize, pad: usize, stride: usize, in_len: usize, out_len: usize) -> (usize, usize) {
    // o * stride + t >= pad  <=>  o >= ceil((pad - t) / stride)
    let lo = pad.saturating_sub(t).div_ceil(stride).min(out_len);
    // o * stride + t < in_len + pad  <=>  o < ceil((in_len + pad - t) / stride)
    let hi = (in_len + pad).saturating_sub(t).div_ceil(stride).min(out_len);
    (lo, hi.max(lo))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::TensorShape;

    /// Naive direct convolution (the previous implementation, extended to
    /// groups), as an independent reference for the im2col + GEMM path and
    /// the grouped kernels.
    fn reference(layer: &Conv2DLayer, input: &[f32]) -> Vec<f32> {
        let in_per_group = layer.input_channels / layer.group;
        let out_per_group = layer.output_channels / layer.group;
        let (out_h, out_w) = layer.output_hw();
        let [kh, kw] = layer.kernel_hw();
        let [sh, sw] = layer.stride_hw();
        let [dh, dw] = layer.dilation_hw();
        let [top, left, _, _] = layer.pads();
        let (pad_top, pad_left) = (top as isize, left as isize);
        let (h, w) = (layer.height as isize, layer.width as isize);
        let mut out = vec![0.0; layer.output_channels * out_h * out_w];
        for oc in 0..layer.output_channels {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut acc = layer.bias[oc];
                    for gic in 0..in_per_group {
                        let ic = (oc / out_per_group) * in_per_group + gic;
                        for i in 0..kh {
                            for j in 0..kw {
                                let ih = (oh * sh + i * dh) as isize - pad_top;
                                let iw = (ow * sw + j * dw) as isize - pad_left;
                                if ih < 0 || ih >= h || iw < 0 || iw >= w {
                                    continue;
                                }
                                let x = input[(ic * layer.height + ih as usize) * layer.width + iw as usize];
                                let wi = ((oc * in_per_group + gic) * kh + i) * kw + j;
                                acc += x * layer.weights[wi];
                            }
                        }
                    }
                    out[(oc * out_h + oh) * out_w + ow] = acc;
                }
            }
        }
        out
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
    fn test_forward_matches_direct_reference() {
        // (k, stride, padding, in_c, out_c, h, w): includes the 1x1 fast
        // path, a 1x1 conv that can't take it (stride 2), non-square
        // inputs, and padding wider than the stride.
        let cases = [
            (1, 1, 0, 4, 3, 5, 6),
            (1, 2, 0, 3, 2, 6, 5),
            (3, 1, 1, 3, 4, 7, 9),
            (3, 2, 1, 2, 5, 8, 8),
            (5, 1, 2, 2, 3, 6, 4),
            (2, 2, 0, 3, 3, 9, 7),
            (3, 3, 2, 1, 2, 10, 11),
            (1, 1, 1, 2, 3, 4, 5),
            (2, 3, 1, 2, 2, 9, 10),
            // Single output position (the matvec path): kernel as large as
            // the input, and a strided/padded one that also lands on 1x1.
            (3, 1, 0, 3, 5, 3, 3),
            (3, 4, 1, 2, 3, 2, 2),
        ];
        for (seed, &(k, stride, padding, in_c, out_c, h, w)) in cases.iter().enumerate() {
            let layer = Conv2DLayer {
                kernel_size: k,
                stride,
                kernel_shape: None,
                strides: None,
                dilations: None,
                padding,
                pads: None,
                group: 1,
                input_channels: in_c,
                output_channels: out_c,
                height: h,
                width: w,
                weights: pseudo(out_c * in_c * k * k, seed as u32),
                bias: pseudo(out_c, seed as u32 + 100),
                activation: None,
            };
            let input_data = pseudo(in_c * h * w, seed as u32 + 200);
            let got = layer.forward(&Tensor::new(input_data.clone(), layer.input_shape())).to_vec();
            let expected = reference(&layer, &input_data);
            assert_eq!(got.len(), expected.len());
            for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!((g - e).abs() <= 1e-4, "case {seed}, index {i}: got {g}, expected {e}");
            }
        }
    }

    #[test]
    fn test_forward_asymmetric_pads_match_reference() {
        // (k, stride, [top, left, bottom, right], in_c, out_c, h, w):
        // TF SAME with an even kernel or stride 2 (extra pixel at the end),
        // SAME_LOWER (extra pixel at the start), a 1x1 conv padded on one
        // side only (can't take the 1x1 fast path), and one landing on the
        // single-position matvec path.
        let cases = [
            (2, 1, [0, 0, 1, 1], 3, 4, 6, 7),
            (3, 2, [0, 0, 1, 1], 2, 3, 8, 8),
            (4, 1, [2, 1, 1, 2], 2, 2, 7, 5),
            (3, 2, [1, 1, 0, 0], 3, 2, 9, 6),
            (1, 1, [0, 1, 0, 0], 2, 3, 4, 5),
            (3, 1, [1, 0, 0, 1], 2, 3, 2, 2),
        ];
        for (seed, &(k, stride, pads, in_c, out_c, h, w)) in cases.iter().enumerate() {
            let layer = Conv2DLayer {
                kernel_size: k,
                stride,
                kernel_shape: None,
                strides: None,
                dilations: None,
                padding: 0,
                pads: Some(pads),
                group: 1,
                input_channels: in_c,
                output_channels: out_c,
                height: h,
                width: w,
                weights: pseudo(out_c * in_c * k * k, seed as u32 + 50),
                bias: pseudo(out_c, seed as u32 + 150),
                activation: None,
            };
            let input_data = pseudo(in_c * h * w, seed as u32 + 250);
            let got = layer.forward(&Tensor::new(input_data.clone(), layer.input_shape())).to_vec();
            let expected = reference(&layer, &input_data);
            assert_eq!(got.len(), expected.len(), "case {seed}");
            for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!((g - e).abs() <= 1e-4, "case {seed}, index {i}: got {g}, expected {e}");
            }
        }
    }

    #[test]
    fn test_forward_per_axis_geometry_matches_reference() {
        // ([kh, kw], [sh, sw], [dh, dw], [top, left, bottom, right], in_c, out_c, h, w):
        // non-square kernels, per-axis strides, dilation (alone, with
        // stride, with asymmetric padding), a 1x1 kernel with per-axis
        // strides (can't take the 1x1 fast path), a 1xk audio-style kernel,
        // and a dilated kernel landing on the single-position matvec path.
        let cases = [
            ([1, 3], [1, 1], [1, 1], [0, 1, 0, 1], 2, 3, 5, 6),
            ([3, 2], [2, 1], [1, 1], [1, 0, 1, 1], 3, 2, 7, 6),
            ([3, 3], [1, 1], [2, 2], [2, 2, 2, 2], 2, 3, 8, 9),
            ([3, 3], [2, 3], [2, 1], [0, 0, 0, 0], 2, 2, 11, 12),
            ([2, 3], [1, 2], [3, 2], [1, 2, 0, 1], 3, 4, 9, 10),
            ([1, 1], [2, 1], [1, 1], [0, 0, 0, 0], 3, 2, 6, 5),
            ([1, 5], [1, 2], [1, 3], [0, 0, 0, 0], 1, 2, 3, 20),
            ([3, 3], [1, 1], [2, 2], [0, 0, 0, 0], 2, 3, 5, 5),
        ];
        for (seed, &([kh, kw], strides, dilations, pads, in_c, out_c, h, w)) in cases.iter().enumerate() {
            let layer = Conv2DLayer {
                group: 1,
                kernel_size: kh,
                stride: strides[0],
                kernel_shape: Some([kh, kw]),
                strides: Some(strides),
                dilations: Some(dilations),
                padding: 0,
                pads: Some(pads),
                input_channels: in_c,
                output_channels: out_c,
                height: h,
                width: w,
                weights: pseudo(out_c * in_c * kh * kw, seed as u32 + 70),
                bias: pseudo(out_c, seed as u32 + 170),
                activation: None,
            };
            let input_data = pseudo(in_c * h * w, seed as u32 + 270);
            let got = layer.forward(&Tensor::new(input_data.clone(), layer.input_shape())).to_vec();
            let expected = reference(&layer, &input_data);
            assert_eq!(got.len(), expected.len(), "case {seed}");
            for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!((g - e).abs() <= 1e-4, "case {seed}, index {i}: got {g}, expected {e}");
            }
        }
    }

    #[test]
    fn test_dilated_output_shape() {
        // 3x3 kernel with dilation 2 spans 5x5: 8x9 -> 4x5 unpadded.
        let layer = Conv2DLayer {
            group: 1,
            kernel_size: 3,
            stride: 1,
            kernel_shape: None,
            strides: None,
            dilations: Some([2, 2]),
            padding: 0,
            pads: None,
            input_channels: 1,
            output_channels: 1,
            height: 8,
            width: 9,
            weights: vec![0.0; 9],
            bias: vec![0.0],
            activation: None,
        };
        assert_eq!(layer.output_shape(), TensorShape::D3 { dim1: 1, dim2: 4, dim3: 5 });
    }

    #[test]
    fn test_grouped_forward_matches_direct_reference() {
        // (k, stride, [top, left, bottom, right], group, in_c, out_c, h, w):
        // depthwise (group == in_c) with and without a channel multiplier,
        // strided and padded, asymmetric pads, a tap that only reads padding
        // (stride 3, pad 2), a single output position; then grouped convs
        // with several channels per group, including the 1x1 direct path.
        let cases = [
            (3, 1, [1, 1, 1, 1], 4, 4, 4, 7, 9),
            (3, 2, [1, 1, 1, 1], 3, 3, 3, 8, 8),
            (3, 1, [0, 0, 0, 0], 2, 2, 6, 6, 5),
            (5, 2, [2, 2, 2, 2], 3, 3, 3, 11, 10),
            (3, 2, [0, 0, 1, 1], 4, 4, 8, 8, 7),
            (2, 3, [2, 2, 2, 2], 2, 2, 2, 5, 6),
            (3, 1, [0, 0, 0, 0], 3, 3, 3, 3, 3),
            (1, 1, [0, 0, 0, 0], 5, 5, 5, 4, 3),
            (3, 1, [1, 1, 1, 1], 2, 4, 6, 6, 7),
            (3, 2, [1, 0, 0, 1], 2, 6, 4, 9, 8),
            (1, 1, [0, 0, 0, 0], 4, 8, 4, 5, 5),
            (1, 2, [0, 0, 0, 0], 2, 4, 2, 6, 6),
            (3, 1, [0, 0, 0, 0], 2, 4, 2, 3, 3),
        ];
        for (seed, &(k, stride, pads, group, in_c, out_c, h, w)) in cases.iter().enumerate() {
            let layer = Conv2DLayer {
                kernel_shape: None,
                strides: None,
                dilations: None,
                kernel_size: k,
                stride,
                padding: 0,
                pads: Some(pads),
                group,
                input_channels: in_c,
                output_channels: out_c,
                height: h,
                width: w,
                weights: pseudo(out_c * (in_c / group) * k * k, seed as u32 + 300),
                bias: pseudo(out_c, seed as u32 + 400),
                activation: None,
            };
            let input_data = pseudo(in_c * h * w, seed as u32 + 500);
            let got = layer.forward(&Tensor::new(input_data.clone(), layer.input_shape())).to_vec();
            let expected = reference(&layer, &input_data);
            assert_eq!(got.len(), expected.len(), "case {seed}");
            for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!((g - e).abs() <= 1e-4, "case {seed}, index {i}: got {g}, expected {e}");
            }
        }
    }

    #[test]
    fn test_grouped_per_axis_geometry_matches_reference() {
        // Grouped and depthwise convs with non-square kernels, per-axis
        // strides or dilation: the direct depthwise kernel only takes square,
        // undilated ones, so these go through the per-group GEMM.
        // ([kh, kw], [sh, sw], [dh, dw], pads, group, in_c, out_c, h, w)
        let cases = [
            ([3, 3], [1, 1], [2, 2], [2, 2, 2, 2], 4, 4, 4, 9, 8),
            ([1, 3], [1, 2], [1, 1], [0, 1, 0, 1], 3, 3, 6, 5, 9),
            ([3, 3], [2, 1], [1, 1], [1, 1, 1, 1], 4, 4, 4, 8, 7),
            ([3, 2], [1, 1], [2, 3], [1, 2, 0, 1], 2, 4, 6, 9, 10),
        ];
        for (seed, &([kh, kw], strides, dilations, pads, group, in_c, out_c, h, w)) in cases.iter().enumerate() {
            let layer = Conv2DLayer {
                kernel_size: kh,
                stride: strides[0],
                kernel_shape: Some([kh, kw]),
                strides: Some(strides),
                dilations: Some(dilations),
                padding: 0,
                pads: Some(pads),
                group,
                input_channels: in_c,
                output_channels: out_c,
                height: h,
                width: w,
                weights: pseudo(out_c * (in_c / group) * kh * kw, seed as u32 + 700),
                bias: pseudo(out_c, seed as u32 + 800),
                activation: None,
            };
            let input_data = pseudo(in_c * h * w, seed as u32 + 900);
            let got = layer.forward(&Tensor::new(input_data.clone(), layer.input_shape())).to_vec();
            let expected = reference(&layer, &input_data);
            assert_eq!(got.len(), expected.len(), "case {seed}");
            for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!((g - e).abs() <= 1e-4, "case {seed}, index {i}: got {g}, expected {e}");
            }
        }
    }

    #[test]
    fn test_depthwise_large_matches_reference() {
        // Above the `parallel` threshold (2^24 multiply-adds), so with that
        // feature the output channels are split across threads; with 4
        // threads, 66 channels make 17-channel chunks, so with the channel
        // multiplier of 2 a chunk starts on an input plane's second output.
        let (k, in_c, out_c, h, w) = (3, 33, 66, 172, 172);
        let layer = Conv2DLayer {
            kernel_shape: None,
            strides: None,
            dilations: None,
            kernel_size: k,
            stride: 1,
            padding: 1,
            pads: None,
            group: in_c,
            input_channels: in_c,
            output_channels: out_c,
            height: h,
            width: w,
            weights: pseudo(out_c * k * k, 600),
            bias: pseudo(out_c, 601),
            activation: None,
        };
        let input_data = pseudo(in_c * h * w, 602);
        let got = layer.forward(&Tensor::new(input_data.clone(), layer.input_shape())).to_vec();
        let expected = reference(&layer, &input_data);
        for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
            assert!((g - e).abs() <= 1e-4, "index {i}: got {g}, expected {e}");
        }
    }

    #[test]
    fn test_grouped_forward_applies_activation() {
        let layer = Conv2DLayer {
            kernel_shape: None,
            strides: None,
            dilations: None,
            kernel_size: 1,
            stride: 1,
            padding: 0,
            pads: None,
            group: 2,
            input_channels: 2,
            output_channels: 2,
            height: 1,
            width: 2,
            weights: vec![1.0, -1.0],
            bias: vec![0.5, 0.0],
            activation: Some(crate::activation::ActivationType::ReLU),
        };
        let input = Tensor::new(vec![1.0, -2.0, 3.0, 4.0], layer.input_shape());
        // channel 0: [1, -2] + 0.5 -> relu [1.5, 0]; channel 1: -[3, 4] -> relu [0, 0]
        assert_eq!(layer.forward(&input).to_vec(), vec![1.5, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_group_defaults_to_one_when_absent() {
        let json = r#"{"kernel_size": 1, "stride": 1, "padding": 0, "input_channels": 1,
            "output_channels": 1, "height": 1, "width": 1, "weights": "AACAPw==", "bias": "AAAAAA=="}"#;
        let layer: Conv2DLayer = serde_json::from_str(json).unwrap();
        assert_eq!(layer.group, 1);
        assert!(!serde_json::to_string(&layer).unwrap().contains("group"));
    }

    #[test]
    fn test_forward_no_padding_sum_kernel() {
        let layer = Conv2DLayer {
            kernel_size: 2,
            stride: 1,
            kernel_shape: None,
            strides: None,
            dilations: None,
            padding: 0,
            pads: None,
            group: 1,
            input_channels: 1,
            output_channels: 1,
            height: 3,
            width: 3,
            weights: vec![1.0; 4],
            bias: vec![0.0],
            activation: None,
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
            TensorShape::D3 { dim1: 1, dim2: 2, dim3: 2 }
        );
        assert_eq!(output.to_vec(), vec![12.0, 16.0, 24.0, 28.0]);
    }

    #[test]
    fn test_forward_bias_is_added() {
        let layer = Conv2DLayer {
            kernel_size: 2,
            stride: 1,
            kernel_shape: None,
            strides: None,
            dilations: None,
            padding: 0,
            pads: None,
            group: 1,
            input_channels: 1,
            output_channels: 1,
            height: 3,
            width: 3,
            weights: vec![1.0; 4],
            bias: vec![10.0],
            activation: None,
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
        assert_eq!(output.to_vec(), vec![22.0, 26.0, 34.0, 38.0]);
    }

    #[test]
    fn test_forward_with_padding() {
        let layer = Conv2DLayer {
            kernel_size: 3,
            stride: 1,
            kernel_shape: None,
            strides: None,
            dilations: None,
            padding: 1,
            pads: None,
            group: 1,
            input_channels: 1,
            output_channels: 1,
            height: 3,
            width: 3,
            weights: vec![1.0; 9],
            bias: vec![0.0],
            activation: None,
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

        #[rustfmt::skip]
        let expected = vec![
            12.0, 21.0, 16.0,
            27.0, 45.0, 33.0,
            24.0, 39.0, 28.0,
        ];
        assert_eq!(output.to_vec(), expected);
    }

    #[test]
    fn test_forward_with_stride() {
        let layer = Conv2DLayer {
            kernel_size: 2,
            stride: 2,
            kernel_shape: None,
            strides: None,
            dilations: None,
            padding: 0,
            pads: None,
            group: 1,
            input_channels: 1,
            output_channels: 1,
            height: 4,
            width: 4,
            weights: vec![1.0; 4],
            bias: vec![0.0],
            activation: None,
        };

        #[rustfmt::skip]
        let input = Tensor::new(
            vec![
                1.0,  2.0,  3.0,  4.0,
                5.0,  6.0,  7.0,  8.0,
                9.0,  10.0, 11.0, 12.0,
                13.0, 14.0, 15.0, 16.0,
            ],
            layer.input_shape(),
        );

        let output = layer.forward(&input);
        assert_eq!(output.to_vec(), vec![14.0, 22.0, 46.0, 54.0]);
    }

    #[test]
    fn test_forward_multi_input_channel() {
        let layer = Conv2DLayer {
            kernel_size: 1,
            stride: 1,
            kernel_shape: None,
            strides: None,
            dilations: None,
            padding: 0,
            pads: None,
            group: 1,
            input_channels: 2,
            output_channels: 1,
            height: 2,
            width: 2,
            weights: vec![2.0, 3.0],
            bias: vec![1.0],
            activation: None,
        };

        #[rustfmt::skip]
        let input = Tensor::new(
            vec![
                1.0, 2.0,
                3.0, 4.0,
                5.0, 6.0,
                7.0, 8.0,
            ],
            layer.input_shape(),
        );

        let output = layer.forward(&input);
        assert_eq!(output.to_vec(), vec![18.0, 23.0, 28.0, 33.0]);
    }

    #[test]
    fn test_forward_multi_output_channel() {
        let layer = Conv2DLayer {
            kernel_size: 1,
            stride: 1,
            kernel_shape: None,
            strides: None,
            dilations: None,
            padding: 0,
            pads: None,
            group: 1,
            input_channels: 1,
            output_channels: 2,
            height: 2,
            width: 2,
            weights: vec![5.0, 10.0],
            bias: vec![0.0, 100.0],
            activation: None,
        };

        let input = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], layer.input_shape());
        let output = layer.forward(&input);

        assert_eq!(
            output.to_vec(),
            vec![5.0, 10.0, 15.0, 20.0, 110.0, 120.0, 130.0, 140.0]
        );
    }

    #[test]
    #[should_panic(expected = "Shape mismatch")]
    fn test_forward_rejects_wrong_input_shape() {
        let layer = Conv2DLayer {
            kernel_size: 3,
            stride: 1,
            kernel_shape: None,
            strides: None,
            dilations: None,
            padding: 1,
            pads: None,
            group: 1,
            input_channels: 3,
            output_channels: 3,
            height: 224,
            width: 224,
            weights: vec![0.0; 3 * 3 * 3 * 3],
            bias: vec![0.0; 3],
            activation: None,
        };
        let wrong_input = Tensor::new(vec![0.0; 10], TensorShape::Flat(10));
        layer.forward(&wrong_input);
    }
}