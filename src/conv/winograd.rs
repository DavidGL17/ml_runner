//! STUDY PROTOTYPE (conv GEMM on ARM): Winograd F(2x2, 3x3) for 3x3,
//! stride-1 convs.
//!
//! Each 2x2 output tile comes from a 4x4 input tile. With
//! `U = G g G^T` (weights, 4x4 per (oc, ic), computed once) and
//! `V = B^T d B` (input tile), the 16 element-wise products summed over
//! input channels become 16 independent GEMMs
//! `M[xi] (C_out x T) = U[xi] (C_out x C_in) . V[xi] (C_in x T)`,
//! and the output tile is `Y = A^T M A`. 16 multiplies per tile instead of
//! 36, i.e. 2.25x fewer MACs, at the cost of the transforms and of 16/9 the
//! weight memory.

use super::Conv2DLayer;
use super::packed;
use crate::parallel::for_row_chunks;
use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, ArrayViewMut2};

impl Conv2DLayer {
    /// Whether this conv can (and should) take the Winograd path.
    pub(super) fn winograd_eligible(&self, out_h: usize, out_w: usize) -> bool {
        self.kernel_size == 3
            && self.stride == 1
            && out_h * out_w >= min_hw()
            && self.input_channels >= min_cin()
            && winograd_enabled()
    }

    /// `U[xi][oc][ic]`: the weights transformed by `G g G^T`.
    fn winograd_weights(&self) -> &[f32] {
        self.winograd_u.get_or_init(|| {
            let (co, ci) = (self.output_channels, self.input_channels);
            let mut u = vec![0.0f32; 16 * co * ci];
            for oc in 0..co {
                for ic in 0..ci {
                    let g = &self.weights[(oc * ci + ic) * 9..(oc * ci + ic) * 9 + 9];
                    // t = G g (4x3), G = [[1,0,0],[.5,.5,.5],[.5,-.5,.5],[0,0,1]]
                    let mut t = [[0.0f32; 3]; 4];
                    for c in 0..3 {
                        let (g0, g1, g2) = (g[c], g[3 + c], g[6 + c]);
                        t[0][c] = g0;
                        t[1][c] = 0.5 * (g0 + g1 + g2);
                        t[2][c] = 0.5 * (g0 - g1 + g2);
                        t[3][c] = g2;
                    }
                    // U = t G^T (4x4)
                    for r in 0..4 {
                        let (t0, t1, t2) = (t[r][0], t[r][1], t[r][2]);
                        let row = [t0, 0.5 * (t0 + t1 + t2), 0.5 * (t0 - t1 + t2), t2];
                        for (c, v) in row.into_iter().enumerate() {
                            u[((r * 4 + c) * co + oc) * ci + ic] = v;
                        }
                    }
                }
            }
            if super::gemm::use_packed() {
                // Each U[xi] packed into the GEMM's MR-row panels.
                let mut packed_u = Vec::new();
                for xi in 0..16 {
                    packed_u.extend(packed::pack_weights(&u[xi * co * ci..(xi + 1) * co * ci], co, ci));
                }
                packed_u
            } else {
                u
            }
        })
    }

    /// Winograd forward over a standard-layout `(C_in, H, W)` input; returns
    /// `(C_out, out_h, out_w)` row-major, bias and activation applied.
    pub(super) fn forward_winograd(&self, input: &[f32], out_h: usize, out_w: usize) -> Vec<f32> {
        let (co, ci, h, w) = (self.output_channels, self.input_channels, self.height, self.width);
        let [pad_top, pad_left, _, _] = self.pads();
        let (th, tw) = (out_h.div_ceil(2), out_w.div_ceil(2));
        let t = th * tw;

        // Input transform: V[xi][ic][tile].
        let mut v = vec![0.0f32; 16 * ci * t];
        for ic in 0..ci {
            let plane = &input[ic * h * w..(ic + 1) * h * w];
            for ty in 0..th {
                for tx in 0..tw {
                    let mut d = [[0.0f32; 4]; 4];
                    for (r, drow) in d.iter_mut().enumerate() {
                        let iy = (2 * ty + r) as isize - pad_top as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        let src = &plane[iy as usize * w..(iy as usize + 1) * w];
                        for (c, dv) in drow.iter_mut().enumerate() {
                            let ix = (2 * tx + c) as isize - pad_left as isize;
                            if ix >= 0 && ix < w as isize {
                                *dv = src[ix as usize];
                            }
                        }
                    }
                    // s = B^T d, B^T = [[1,0,-1,0],[0,1,1,0],[0,-1,1,0],[0,1,0,-1]]
                    let mut s = [[0.0f32; 4]; 4];
                    for c in 0..4 {
                        s[0][c] = d[0][c] - d[2][c];
                        s[1][c] = d[1][c] + d[2][c];
                        s[2][c] = d[2][c] - d[1][c];
                        s[3][c] = d[1][c] - d[3][c];
                    }
                    let tile = ty * tw + tx;
                    for r in 0..4 {
                        let row = [s[r][0] - s[r][2], s[r][1] + s[r][2], s[r][2] - s[r][1], s[r][1] - s[r][3]];
                        for (c, val) in row.into_iter().enumerate() {
                            v[((r * 4 + c) * ci + ic) * t + tile] = val;
                        }
                    }
                }
            }
        }

        // 16 GEMMs: M[xi] = U[xi] . V[xi]
        let u = self.winograd_weights();
        let mut m = vec![0.0f32; 16 * co * t];
        if super::gemm::use_packed() {
            let panels = co.div_ceil(packed::MR);
            let ustride = panels * packed::MR * ci;
            let mut mbuf = vec![0.0f32; panels * packed::MR * t];
            for xi in 0..16 {
                mbuf.fill(0.0);
                let up = &u[xi * ustride..(xi + 1) * ustride];
                let src = packed::BSource::Matrix(&v[xi * ci * t..(xi + 1) * ci * t]);
                for_row_chunks(&mut mbuf, panels, co * ci * t, |first, chunk| {
                    let np = chunk.len() / (packed::MR * t);
                    packed::gemm_packed(up, ci, &src, t, first, np, chunk);
                });
                m[xi * co * t..(xi + 1) * co * t].copy_from_slice(&mbuf[..co * t]);
            }
        }
        for xi in 0..16 {
            if super::gemm::use_packed() {
                break;
            }
            let ux = ArrayView2::from_shape((co, ci), &u[xi * co * ci..(xi + 1) * co * ci]).unwrap();
            let vx = ArrayView2::from_shape((ci, t), &v[xi * ci * t..(xi + 1) * ci * t]).unwrap();
            let mx = &mut m[xi * co * t..(xi + 1) * co * t];
            for_row_chunks(mx, co, co * ci * t, |first, chunk| {
                let rows = chunk.len() / t;
                let mut o = ArrayViewMut2::from_shape((rows, t), chunk).unwrap();
                general_mat_mul(1.0, &ux.slice(ndarray::s![first..first + rows, ..]), &vx, 0.0, &mut o);
            });
        }

        // Output transform: Y = A^T M A, A^T = [[1,1,1,0],[0,1,-1,-1]]
        let mut out = vec![0.0f32; co * out_h * out_w];
        for oc in 0..co {
            let b = self.bias[oc];
            for ty in 0..th {
                for tx in 0..tw {
                    let tile = ty * tw + tx;
                    let mut mm = [[0.0f32; 4]; 4];
                    for r in 0..4 {
                        for c in 0..4 {
                            mm[r][c] = m[((r * 4 + c) * co + oc) * t + tile];
                        }
                    }
                    let mut s = [[0.0f32; 4]; 2];
                    for c in 0..4 {
                        s[0][c] = mm[0][c] + mm[1][c] + mm[2][c];
                        s[1][c] = mm[1][c] - mm[2][c] - mm[3][c];
                    }
                    for (dy, srow) in s.iter().enumerate() {
                        let y = [srow[0] + srow[1] + srow[2], srow[1] - srow[2] - srow[3]];
                        let oy = 2 * ty + dy;
                        if oy >= out_h {
                            continue;
                        }
                        for (dx, val) in y.into_iter().enumerate() {
                            let ox = 2 * tx + dx;
                            if ox < out_w {
                                out[(oc * out_h + oy) * out_w + ox] = val + b;
                            }
                        }
                    }
                }
            }
        }
        if let Some(activation) = &self.activation {
            activation.apply_slice(&mut out);
        }
        out
    }
}

/// STUDY PROTOTYPE switch: `MLR_WINO=0` disables the Winograd path.
fn winograd_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MLR_WINO").map_or(true, |v| v != "0"))
}

/// STUDY PROTOTYPE switch: only convs with at least `MLR_WINO_MIN_HW`
/// output positions (default 0 = all) take the Winograd path.
fn min_hw() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MLR_WINO_MIN_HW").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// STUDY PROTOTYPE switch: only convs with at least `MLR_WINO_MIN_CIN`
/// input channels (default 64) take the Winograd path; below that the 16
/// GEMMs are too thin (the RGB stem conv got 10x slower, SqueezeNetLite's
/// 16- and 32-channel 3x3 convs slower too).
fn min_cin() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MLR_WINO_MIN_CIN").ok().and_then(|v| v.parse().ok()).unwrap_or(64))
}
