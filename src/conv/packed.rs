//! The conv GEMM used on aarch64 (without `blas`): a small blocked GEMM
//! whose left operand, the weights, is packed once into `MR`-row panels
//! when the model is loaded, and whose right operand is packed straight
//! from the conv input, with im2col fused into the packing (no column
//! matrix is built). The micro-kernel is the NEON one in `neon_kernel.rs`.
//! See issue #36 for the measurements: on a Pi 4 / Pi 3 this matches
//! single-threaded OpenBLAS on ResNet18Cifar and beats 4-thread OpenBLAS
//! with `parallel`, where matrixmultiply re-packs the weights on every
//! call and under `parallel` re-packs B on every thread.
//!
//! The code is compiled on every target, so the packing and blocking can be
//! tested anywhere: elsewhere it runs a plain-Rust kernel (about 2x slower
//! than matrixmultiply), and `gemm.rs` only takes this path on aarch64.
//!
//! Packed weights: panel `p` (rows `p*MR .. p*MR+MR`, zero padded past
//! `M`), then `k`, then the `MR` row values, so a `KC` slice of a panel is
//! contiguous.
//!
//! Loop order (per call, per thread): for each `NC`-column block of B, for
//! each `KC`-row block of B, pack that block into `NR`-column panels
//! (L2-resident), then for each weight panel (an L1-resident `MR x KC`
//! slice), run the micro-kernel against each B panel and add the `MR x NR`
//! tile into C. C starts out holding the bias.

use std::fmt;
use std::sync::OnceLock;

pub(super) const MR: usize = 12;
pub(super) const NR: usize = 8;
const KC: usize = 256;
const NC: usize = 256;

/// A conv layer's weights in the packed panel layout, filled when the model
/// is loaded (`Model::from_json`) or, for a model built some other way, on
/// the first forward pass. Not serialized.
#[derive(Default, Clone)]
pub(crate) struct PackedWeights(OnceLock<Vec<f32>>);

impl fmt::Debug for PackedWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackedWeights").field("packed", &self.0.get().is_some()).finish()
    }
}

impl PackedWeights {
    /// The packed form of the row-major `m x k` matrix `w`, packing it on
    /// first use.
    pub(super) fn get_or_pack(&self, w: &[f32], m: usize, k: usize) -> &[f32] {
        self.0.get_or_init(|| pack_weights(w, m, k))
    }
}

/// Packs a row-major `m x k` weight matrix into `MR`-row panels.
pub(super) fn pack_weights(w: &[f32], m: usize, k: usize) -> Vec<f32> {
    let panels = m.div_ceil(MR);
    let mut out = vec![0.0f32; panels * MR * k];
    for (r, src) in w.chunks_exact(k).take(m).enumerate() {
        let (p, i) = (r / MR, r % MR);
        for (kk, &v) in src.iter().enumerate() {
            out[(p * k + kk) * MR + i] = v;
        }
    }
    out
}

/// One row of the conv's patch matrix: which input plane it reads and the
/// kernel tap's offset from an output pixel's top-left input pixel
/// (`i * dilation - pad`, per axis).
#[derive(Clone, Copy)]
pub(super) struct Tap {
    pub plane: usize,
    pub dh: isize,
    pub dw: isize,
}

/// Where the GEMM's right operand comes from.
pub(super) enum BSource<'a> {
    /// A row-major `k x n` matrix (the input itself, for a 1x1, stride-1,
    /// unpadded conv).
    Matrix(&'a [f32]),
    /// The conv input itself, gathered per patch row (`taps`) and output
    /// pixel: im2col fused into the packing.
    Conv { input: &'a [f32], h: usize, w: usize, sh: usize, sw: usize, out_w: usize, taps: Vec<Tap> },
}

impl BSource<'_> {
    fn pack(&self, n: usize, k0: usize, kc: usize, j0: usize, nc: usize, out: &mut [f32]) {
        match self {
            BSource::Matrix(b) => pack_b(b, n, k0, kc, j0, nc, out),
            BSource::Conv { input, h, w, sh, sw, out_w, taps } => {
                let geometry = ConvGeometry { h: *h as isize, w: *w as isize, sh: *sh, sw: *sw, out_w: *out_w };
                pack_b_conv(input, &geometry, &taps[k0..k0 + kc], j0, nc, out)
            }
        }
    }
}

struct ConvGeometry {
    h: isize,
    w: isize,
    sh: usize,
    sw: usize,
    out_w: usize,
}

/// Packs patch rows `taps` (a `KC` block), output columns `j0..j0+nc`, of
/// the conv's patch matrix into `NR`-column panels (`[panel][kk][NR]`,
/// zero padded), reading the input directly.
fn pack_b_conv(input: &[f32], g: &ConvGeometry, taps: &[Tap], j0: usize, nc: usize, out: &mut [f32]) {
    let kc = taps.len();
    for q in 0..nc.div_ceil(NR) {
        let c0 = j0 + q * NR;
        let wd = NR.min(j0 + nc - c0);
        let panel = &mut out[q * kc * NR..(q + 1) * kc * NR];
        let mut ihs = [0isize; NR];
        let mut iws = [0isize; NR];
        for j in 0..wd {
            ihs[j] = ((c0 + j) / g.out_w * g.sh) as isize;
            iws[j] = ((c0 + j) % g.out_w * g.sw) as isize;
        }
        // The panel's columns are NR consecutive pixels of one output row:
        // each tap reads one input row, at evenly spaced columns.
        let one_row = wd == NR && (c0 % g.out_w) + NR <= g.out_w;
        let span = ((NR - 1) * g.sw) as isize;
        for (tap, dst) in taps.iter().zip(panel.as_chunks_mut::<NR>().0) {
            if one_row {
                let ih = ihs[0] + tap.dh;
                if ih < 0 || ih >= g.h {
                    dst.fill(0.0);
                    continue;
                }
                let iw = iws[0] + tap.dw;
                if iw >= 0 && iw + span < g.w {
                    let row = &input[tap.plane + (ih * g.w + iw) as usize..];
                    if g.sw == 1 {
                        dst.copy_from_slice(&row[..NR]);
                    } else {
                        for (d, &x) in dst.iter_mut().zip(row.iter().step_by(g.sw)) {
                            *d = x;
                        }
                    }
                    continue;
                }
            }
            for (j, d) in dst.iter_mut().enumerate() {
                *d = if j < wd {
                    let ih = ihs[j] + tap.dh;
                    let iw = iws[j] + tap.dw;
                    if ih >= 0 && ih < g.h && iw >= 0 && iw < g.w { input[tap.plane + (ih * g.w + iw) as usize] } else { 0.0 }
                } else {
                    0.0
                };
            }
        }
    }
}

/// Packs rows `k0..k0+kc`, columns `j0..j0+nc` of the row-major `? x n`
/// matrix `b` into `NR`-column panels (`[panel][kk][NR]`, zero padded).
fn pack_b(b: &[f32], n: usize, k0: usize, kc: usize, j0: usize, nc: usize, out: &mut [f32]) {
    for q in 0..nc.div_ceil(NR) {
        let c0 = j0 + q * NR;
        let w = NR.min(j0 + nc - c0);
        let panel = &mut out[q * kc * NR..(q + 1) * kc * NR];
        for (kk, dst) in panel.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
            let src = &b[(k0 + kk) * n + c0..][..w];
            dst[..w].copy_from_slice(src);
            dst[w..].fill(0.0);
        }
    }
}

/// Adds the `MR x NR` product of an `MR x kc` A panel and a `kc x NR` B
/// panel into `c` (row stride `ldc`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn kernel(kc: usize, a: &[f32], b: &[f32], c: &mut [f32], ldc: usize) {
    assert!(a.len() >= kc * MR && b.len() >= kc * NR && c.len() >= (MR - 1) * ldc + NR);
    // SAFETY: the slice lengths checked above are what the kernel reads and writes.
    unsafe { super::neon_kernel::kernel(kc, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc) }
}

/// Plain-Rust version of the micro-kernel, for other targets (tests).
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn kernel(kc: usize, a: &[f32], b: &[f32], c: &mut [f32], ldc: usize) {
    let mut acc = [[0.0f32; NR]; MR];
    for (av, bv) in a[..kc * MR].as_chunks::<MR>().0.iter().zip(b[..kc * NR].as_chunks::<NR>().0) {
        for (row, &x) in acc.iter_mut().zip(av) {
            for (v, &y) in row.iter_mut().zip(bv) {
                *v = x.mul_add(y, *v);
            }
        }
    }
    for (i, row) in acc.iter().enumerate() {
        for (dst, v) in c[i * ldc..i * ldc + NR].iter_mut().zip(row) {
            *dst += v;
        }
    }
}

/// `C += A_packed . B` for weight panels `panel0 .. panel0 + npanels`.
/// `c` holds `npanels * MR` rows of `n` values (rows past the weight
/// matrix's last row are padding the caller drops), already holding the
/// bias. `k` is the patch length (rows of B).
pub(super) fn gemm_packed(a_packed: &[f32], k: usize, b: &BSource, n: usize, panel0: usize, npanels: usize, c: &mut [f32]) {
    debug_assert_eq!(c.len(), npanels * MR * n);
    let mut bpack = vec![0.0f32; KC.min(k) * NC.min(n).div_ceil(NR) * NR];
    let mut j0 = 0;
    while j0 < n {
        let nc = NC.min(n - j0);
        let mut k0 = 0;
        while k0 < k {
            let kc = KC.min(k - k0);
            b.pack(n, k0, kc, j0, nc, &mut bpack);
            for p in 0..npanels {
                let a_off = ((panel0 + p) * k + k0) * MR;
                let a = &a_packed[a_off..a_off + kc * MR];
                for (q, bq) in bpack[..nc.div_ceil(NR) * kc * NR].chunks_exact(kc * NR).enumerate() {
                    let col0 = j0 + q * NR;
                    let cols = NR.min(n - col0);
                    let c_tile = &mut c[p * MR * n + col0..];
                    if cols == NR {
                        kernel(kc, a, bq, c_tile, n);
                    } else {
                        // The last, partial column panel: through a scratch tile.
                        let mut tmp = [0.0f32; MR * NR];
                        kernel(kc, a, bq, &mut tmp, NR);
                        for (i, row) in tmp.as_chunks::<NR>().0.iter().enumerate() {
                            for (dst, v) in c_tile[i * n..i * n + cols].iter_mut().zip(row) {
                                *dst += v;
                            }
                        }
                    }
                }
            }
            k0 += kc;
        }
        j0 += nc;
    }
}
