//! Forward pass for grouped convs (`group > 1`), used with every Cargo
//! feature like the rest of `conv/`.
//!
//! The input channels are split into `group` contiguous slices of
//! `C_in / group` planes, the output channels likewise, and output slice
//! `g` is an ordinary conv over input slice `g`. The weights are ONNX's
//! `(C_out, C_in / group, k, k)`, so group `g`'s weights are simply rows
//! `g * C_out / group ..` of a `(C_out, C_in / group * k * k)` matrix.
//!
//! - **Depthwise** (`group == C_in`, MobileNet's 3x3 convs): each output
//!   plane reads one input plane, so a per-group GEMM would be a single
//!   row times a `k * k`-row column matrix, with im2col copying the input
//!   `k * k` times for nine multiply-adds per pixel. `depthwise` instead
//!   accumulates the kernel taps straight into each output row from a
//!   padded copy of the input plane. On MobileNetV1 (224x224, local x86,
//!   2026-12-12) its 13 depthwise layers take ~5 ms against ~17 ms through
//!   the per-group GEMM path, with `simd` and with the default backend.
//! - **Other grouped convs** (e.g. ResNeXt's 32 groups): im2col over the
//!   group's input planes and one GEMM per group into its output rows, the
//!   same as `gemm.rs` does for the whole conv.

use super::gemm::gemm_into;
use super::Conv2DLayer;
use crate::parallel::for_row_chunks;
use crate::tensor::Tensor;
use ndarray::ArrayView2;

impl Conv2DLayer {
    /// `forward` for `group > 1`, on a row-major `(C_in, H, W)` input.
    pub(super) fn forward_grouped(&self, input: &[f32], out_h: usize, out_w: usize) -> Tensor {
        let group = self.group;
        assert!(
            group > 0 && self.input_channels.is_multiple_of(group) && self.output_channels.is_multiple_of(group),
            "Conv2DLayer group {group} doesn't divide input_channels {} and output_channels {}",
            self.input_channels,
            self.output_channels
        );
        let [kh, kw] = self.kernel_hw();
        assert_eq!(
            self.weights.len(),
            self.output_channels * (self.input_channels / group) * kh * kw,
            "Conv2DLayer weights length doesn't match output_channels * input_channels / group * kh * kw"
        );

        let n = out_h * out_w;
        let mut out = vec![0.0f32; self.output_channels * n];
        // The direct depthwise kernel handles square kernels with one stride
        // for both axes and no dilation, which covers MobileNet-style convs;
        // anything else goes through the per-group GEMM.
        let square = kh == kw && self.stride_hw()[0] == self.stride_hw()[1] && self.dilation_hw() == [1, 1];
        if group == self.input_channels && square {
            // Writes the bias and the activation itself.
            self.depthwise(input, out_h, out_w, &mut out);
            return Tensor::new(out, self.output_shape());
        }

        self.grouped_gemm(input, out_h, out_w, &mut out);
        for (plane, &b) in out.chunks_exact_mut(n).zip(&self.bias) {
            plane.iter_mut().for_each(|v| *v += b);
        }
        if let Some(activation) = &self.activation {
            activation.apply_slice(&mut out);
        }
        Tensor::new(out, self.output_shape())
    }

    /// Depthwise conv: output channel `oc` reads input plane
    /// `oc / multiplier` (`multiplier = C_out / C_in`, usually 1) with its
    /// own `k x k` kernel. Writes all of `out` (`(C_out, out_h, out_w)`),
    /// bias and fused activation included.
    ///
    /// Each input plane is first copied into a zero-padded buffer, split by
    /// column phase when `stride > 1` (`buf[p][r][j]` = padded column
    /// `j * stride + p` of padded row `r`). Then the input pixels kernel tap
    /// `(kh, kw)` reads for one output row are a contiguous slice (phase
    /// `kw % stride`, offset `kw / stride`), with no bounds to work out per
    /// tap, and the taps are plain vectorisable multiply-adds over the row.
    /// For 3x3 kernels, each pass over the output row adds a whole kernel
    /// row (three taps), which measured ~20% faster than one tap per pass.
    /// Summing all nine taps in one pass was ~3x slower (the compiler
    /// didn't vectorise it), as was a per-element strided scatter.
    fn depthwise(&self, input: &[f32], out_h: usize, out_w: usize, out: &mut [f32]) {
        // Square kernel and one stride (checked by `forward_grouped`).
        let k = self.kernel_hw()[0];
        let stride = self.stride_hw()[0];
        let (h, w) = (self.height, self.width);
        let [pad_top, pad_left, pad_bottom, pad_right] = self.pads();
        let padded_h = h + pad_top + pad_bottom;
        let phase_w = (w + pad_left + pad_right).div_ceil(stride);
        let multiplier = self.output_channels / self.input_channels;
        let n = out_h * out_w;

        // Where tap `t = kh * k + kw` starts reading in `buf` for output row 0.
        let tap_offsets: Vec<usize> = (0..k * k)
            .map(|t| {
                let (kh, kw) = (t / k, t % k);
                ((kw % stride) * padded_h + kh) * phase_w + kw / stride
            })
            .collect();

        let work = self.output_channels * k * k * n;
        for_row_chunks(out, self.output_channels, work, |first, chunk| {
            // Only the interior is rewritten per plane: the padding (and
            // any phase column past the end) stays zero.
            let mut buf = vec![0.0f32; stride * padded_h * phase_w];
            let mut loaded = None;
            for (i, out_plane) in chunk.chunks_exact_mut(n).enumerate() {
                let oc = first + i;
                let ic = oc / multiplier;
                if loaded != Some(ic) {
                    let plane = &input[ic * h * w..][..h * w];
                    for (r, in_row) in plane.chunks_exact(w).enumerate() {
                        let r = r + pad_top;
                        if stride == 1 {
                            buf[r * phase_w + pad_left..][..w].copy_from_slice(in_row);
                        } else {
                            for p in 0..stride {
                                // The first input column whose padded column is in phase p.
                                let c0 = (p + stride - pad_left % stride) % stride;
                                if c0 >= w {
                                    continue;
                                }
                                let dst = &mut buf[(p * padded_h + r) * phase_w + (c0 + pad_left) / stride..];
                                for (d, &x) in dst.iter_mut().zip(in_row[c0..].iter().step_by(stride)) {
                                    *d = x;
                                }
                            }
                        }
                    }
                    loaded = Some(ic);
                }

                let kernel = &self.weights[oc * k * k..][..k * k];
                let bias = self.bias[oc];
                // The slice of `buf` tap `t` reads for output row `oh`.
                let tap = |oh: usize, t: usize| -> &[f32] { &buf[oh * stride * phase_w + tap_offsets[t]..][..out_w] };
                for (oh, out_row) in out_plane.chunks_exact_mut(out_w).enumerate() {
                    out_row.fill(bias);
                    if k == 3 {
                        // Three taps (one kernel row) per pass over the output row.
                        for (kh, kw3) in kernel.as_chunks::<3>().0.iter().enumerate() {
                            let (s0, s1, s2) = (tap(oh, kh * 3), tap(oh, kh * 3 + 1), tap(oh, kh * 3 + 2));
                            for (((d, &a), &b), &c) in out_row.iter_mut().zip(s0).zip(s1).zip(s2) {
                                *d += kw3[0] * a + kw3[1] * b + kw3[2] * c;
                            }
                        }
                    } else {
                        for (t, &weight) in kernel.iter().enumerate() {
                            for (d, &x) in out_row.iter_mut().zip(tap(oh, t)) {
                                *d += weight * x;
                            }
                        }
                    }
                }
                if let Some(activation) = &self.activation {
                    activation.apply_slice(out_plane);
                }
            }
        });
    }

    /// A grouped conv with several input channels per group: im2col over
    /// each group's input planes, then one GEMM into its output rows.
    fn grouped_gemm(&self, input: &[f32], out_h: usize, out_w: usize, out: &mut [f32]) {
        let [kh, kw] = self.kernel_hw();
        let in_per_group = self.input_channels / self.group;
        let out_per_group = self.output_channels / self.group;
        let patch = in_per_group * kh * kw;
        let plane = self.height * self.width;
        let n = out_h * out_w;
        let weights = ArrayView2::from_shape((self.output_channels, patch), &self.weights)
            .expect("weights length checked by forward_grouped");
        let direct = [kh, kw] == [1, 1] && self.stride_hw() == [1, 1] && self.pads() == [0; 4];

        let mut buffer = Vec::new();
        for g in 0..self.group {
            let group_input = &input[g * in_per_group * plane..][..in_per_group * plane];
            let cols = if direct {
                // A 1x1, stride-1, unpadded conv: the input already is the column matrix.
                ArrayView2::from_shape((in_per_group, n), group_input)
            } else {
                self.im2col(group_input, in_per_group, out_h, out_w, &mut buffer);
                ArrayView2::from_shape((patch, n), &buffer[..])
            }
            .expect("im2col fills exactly patch * n elements");
            let group_weights = weights.slice(ndarray::s![g * out_per_group..(g + 1) * out_per_group, ..]);
            gemm_into(&group_weights, &cols, &mut out[g * out_per_group * n..][..out_per_group * n]);
        }
    }
}

