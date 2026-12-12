//! Hand-written NEON `12 x 8` micro-kernel for the packed conv GEMM
//! (`packed.rs`), aarch64 only. 24 accumulator registers (12 rows x two
//! `float32x4_t`), three A vectors and two B vectors per `k` step: 5 loads
//! for 24 `fmla` (by element), and a prefetch of the A panel. It adds its
//! tile into C, which starts out holding the bias. Measured in #36: on a
//! Pi 4 it matches single-threaded OpenBLAS on ResNet18Cifar, where
//! LLVM's auto-vectorised version of the same loop was ~2x slower than
//! matrixmultiply.

use core::arch::aarch64::*;

use super::packed::{MR, NR};

/// Adds the `MR x NR` product tile into `c` (row stride `ldc`).
///
/// # Safety
/// `a` must point to `kc * MR` readable floats, `b` to `kc * NR`, and `c`
/// to `MR` rows of `NR` writable floats spaced `ldc` apart.
#[inline(always)]
pub(super) unsafe fn kernel(kc: usize, a: *const f32, b: *const f32, c_out: *mut f32, ldc: usize) {
    unsafe {
        let z = vdupq_n_f32(0.0);
        let mut c = [[z; 2]; MR];
        let mut a = a;
        let mut b = b;
        macro_rules! step {
            () => {{
                let b0 = vld1q_f32(b);
                let b1 = vld1q_f32(b.add(4));
                let a0 = vld1q_f32(a);
                let a1 = vld1q_f32(a.add(4));
                let a2 = vld1q_f32(a.add(8));
                c[0][0] = vfmaq_laneq_f32::<0>(c[0][0], b0, a0);
                c[0][1] = vfmaq_laneq_f32::<0>(c[0][1], b1, a0);
                c[1][0] = vfmaq_laneq_f32::<1>(c[1][0], b0, a0);
                c[1][1] = vfmaq_laneq_f32::<1>(c[1][1], b1, a0);
                c[2][0] = vfmaq_laneq_f32::<2>(c[2][0], b0, a0);
                c[2][1] = vfmaq_laneq_f32::<2>(c[2][1], b1, a0);
                c[3][0] = vfmaq_laneq_f32::<3>(c[3][0], b0, a0);
                c[3][1] = vfmaq_laneq_f32::<3>(c[3][1], b1, a0);
                c[4][0] = vfmaq_laneq_f32::<0>(c[4][0], b0, a1);
                c[4][1] = vfmaq_laneq_f32::<0>(c[4][1], b1, a1);
                c[5][0] = vfmaq_laneq_f32::<1>(c[5][0], b0, a1);
                c[5][1] = vfmaq_laneq_f32::<1>(c[5][1], b1, a1);
                c[6][0] = vfmaq_laneq_f32::<2>(c[6][0], b0, a1);
                c[6][1] = vfmaq_laneq_f32::<2>(c[6][1], b1, a1);
                c[7][0] = vfmaq_laneq_f32::<3>(c[7][0], b0, a1);
                c[7][1] = vfmaq_laneq_f32::<3>(c[7][1], b1, a1);
                c[8][0] = vfmaq_laneq_f32::<0>(c[8][0], b0, a2);
                c[8][1] = vfmaq_laneq_f32::<0>(c[8][1], b1, a2);
                c[9][0] = vfmaq_laneq_f32::<1>(c[9][0], b0, a2);
                c[9][1] = vfmaq_laneq_f32::<1>(c[9][1], b1, a2);
                c[10][0] = vfmaq_laneq_f32::<2>(c[10][0], b0, a2);
                c[10][1] = vfmaq_laneq_f32::<2>(c[10][1], b1, a2);
                c[11][0] = vfmaq_laneq_f32::<3>(c[11][0], b0, a2);
                c[11][1] = vfmaq_laneq_f32::<3>(c[11][1], b1, a2);
                a = a.add(MR);
                b = b.add(NR);
            }};
        }
        let mut i = 0;
        while i + 4 <= kc {
            // Prefetch the A panel a few steps ahead (B is L2/L1 resident).
            core::arch::asm!("prfm pldl1keep, [{0}, #384]", in(reg) a, options(nostack, readonly, preserves_flags));
            step!();
            step!();
            step!();
            step!();
            i += 4;
        }
        while i < kc {
            step!();
            i += 1;
        }
        for (r, cr) in c.iter().enumerate() {
            let p = c_out.add(r * ldc);
            vst1q_f32(p, vaddq_f32(vld1q_f32(p), cr[0]));
            vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), cr[1]));
        }
    }
}
