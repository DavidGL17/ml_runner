//! STUDY PROTOTYPE: hand-written NEON `12 x 8` micro-kernel for the packed
//! conv GEMM (`packed.rs`). 24 accumulator registers (12 rows x two
//! `float32x4_t`), three A vectors and two B vectors per `k` step:
//! 5 loads for 24 `fmla` (by element).

use core::arch::aarch64::*;

use super::packed::{MR, NR};

/// # Safety
/// `a` must point to `kc * MR` readable floats and `b` to `kc * NR`.
#[inline(always)]
pub(super) unsafe fn kernel(kc: usize, a: *const f32, b: *const f32) -> [[f32; NR]; MR] {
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
        let mut out = [[0.0f32; NR]; MR];
        for r in 0..MR {
            vst1q_f32(out[r].as_mut_ptr(), c[r][0]);
            vst1q_f32(out[r].as_mut_ptr().add(4), c[r][1]);
        }
        out
    }
}
