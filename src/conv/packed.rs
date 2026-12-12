//! STUDY PROTOTYPE (conv GEMM on ARM): a small blocked GEMM for the conv
//! layer whose left operand (the weights) is packed once, at first use, into
//! `MR`-row panels, so each call only packs the right operand (the im2col
//! columns).
//!
//! Layout of the packed weights: panel `p` (rows `p*MR .. p*MR+MR`, zero
//! padded past `M`), then `k`, then the `MR` row values. A `KC` slice of a
//! panel is contiguous, so the blocked loop never re-lays it out.
//!
//! Loop order (per call, per thread): for each `NC`-column block of B, for
//! each `KC`-row block of B: pack that block into `NR`-column panels
//! (L2-resident), then for each weight panel (L1-resident `MR x KC`), run
//! the micro-kernel against each B panel and add the `MR x NR` tile into C.
//! C starts out holding the bias.

pub(super) const MR: usize = 12;
pub(super) const NR: usize = 8;
const KC: usize = 256;
const NC: usize = 256;

/// Packs a row-major `m x k` weight matrix into `MR`-row panels.
pub(super) fn pack_weights(w: &[f32], m: usize, k: usize) -> Vec<f32> {
    let panels = m.div_ceil(MR);
    let mut out = vec![0.0f32; panels * MR * k];
    for p in 0..panels {
        for i in 0..MR {
            let r = p * MR + i;
            if r >= m {
                break;
            }
            let src = &w[r * k..(r + 1) * k];
            for (kk, &v) in src.iter().enumerate() {
                out[(p * k + kk) * MR + i] = v;
            }
        }
    }
    out
}

/// Packs rows `k0..k0+kc`, columns `j0..j0+nc` of the row-major `? x n`
/// matrix `b` into `NR`-column panels (`[panel][kk][NR]`, zero padded).
fn pack_b(b: &[f32], n: usize, k0: usize, kc: usize, j0: usize, nc: usize, out: &mut [f32]) {
    for q in 0..nc.div_ceil(NR) {
        let c0 = j0 + q * NR;
        let w = NR.min(j0 + nc - c0);
        let panel = &mut out[q * kc * NR..(q + 1) * kc * NR];
        if w == NR {
            for kk in 0..kc {
                let src = &b[(k0 + kk) * n + c0..(k0 + kk) * n + c0 + NR];
                panel[kk * NR..kk * NR + NR].copy_from_slice(src);
            }
        } else {
            for kk in 0..kc {
                let src = &b[(k0 + kk) * n + c0..(k0 + kk) * n + c0 + w];
                let dst = &mut panel[kk * NR..kk * NR + NR];
                dst[..w].copy_from_slice(src);
                dst[w..].fill(0.0);
            }
        }
    }
}

/// `MR x NR` outer-product accumulation over `kc` steps. `a` is a `kc x MR`
/// panel slice, `b` a `kc x NR` panel.
#[inline(always)]
fn kernel(kc: usize, a: &[f32], b: &[f32]) -> [[f32; NR]; MR] {
    #[cfg(target_arch = "aarch64")]
    if neon_enabled() {
        assert!(a.len() >= kc * MR && b.len() >= kc * NR);
        // SAFETY: lengths checked above; NEON is baseline on aarch64.
        return unsafe { super::neon_kernel::kernel(kc, a.as_ptr(), b.as_ptr()) };
    }
    kernel_portable(kc, a, b)
}

/// STUDY PROTOTYPE switch: `MLR_NEON=0` uses the portable kernel instead.
#[cfg(target_arch = "aarch64")]
fn neon_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MLR_NEON").map_or(true, |v| v != "0"))
}

/// Plain Rust micro-kernel, left to LLVM's auto-vectoriser.
#[inline(always)]
fn kernel_portable(kc: usize, a: &[f32], b: &[f32]) -> [[f32; NR]; MR] {
    let mut acc = [[0.0f32; NR]; MR];
    let a = &a[..kc * MR];
    let b = &b[..kc * NR];
    for (av, bv) in a.chunks_exact(MR).zip(b.chunks_exact(NR)) {
        let av: &[f32; MR] = av.try_into().unwrap();
        let bv: &[f32; NR] = bv.try_into().unwrap();
        for i in 0..MR {
            for j in 0..NR {
                acc[i][j] = av[i].mul_add(bv[j], acc[i][j]);
            }
        }
    }
    acc
}

/// `C[panels] += A_packed[panels] . B` for weight panels
/// `panel0 .. panel0 + npanels`; `c` holds `npanels * MR` rows of `n`
/// values (already initialised, e.g. with the bias). `b` is row-major
/// `k x n`.
pub(super) fn gemm_packed(
    a_packed: &[f32],
    k: usize,
    b: &[f32],
    n: usize,
    panel0: usize,
    npanels: usize,
    c: &mut [f32],
) {
    let mut bpack = vec![0.0f32; KC.min(k) * NC.min(n).div_ceil(NR) * NR];
    let mut j0 = 0;
    while j0 < n {
        let nc = NC.min(n - j0);
        let qn = nc.div_ceil(NR);
        let mut k0 = 0;
        while k0 < k {
            let kc = KC.min(k - k0);
            pack_b(b, n, k0, kc, j0, nc, &mut bpack);
            for p in 0..npanels {
                let a_off = ((panel0 + p) * k + k0) * MR;
                let a = &a_packed[a_off..a_off + kc * MR];
                for q in 0..qn {
                    let bq = &bpack[q * kc * NR..(q + 1) * kc * NR];
                    let acc = kernel(kc, a, bq);
                    let col0 = j0 + q * NR;
                    let cols = NR.min(n - col0);
                    for (i, row_acc) in acc.iter().enumerate() {
                        let row = &mut c[(p * MR + i) * n + col0..(p * MR + i) * n + col0 + cols];
                        for (dst, v) in row.iter_mut().zip(row_acc) {
                            *dst += v;
                        }
                    }
                }
            }
            k0 += kc;
        }
        j0 += nc;
    }
}
