//! Fast, branch-free `exp`, `sigmoid` and `tanh` for `f32`.
//!
//! `f32::exp`/`f32::tanh` call into libm one element at a time, and in the
//! recurrent layers (several gate activations per timestep) they were about
//! half the run time. These versions are straight-line arithmetic plus a
//! clamp, a floor and a bit cast, so a loop over a slice auto-vectorises
//! (AVX/NEON) and stays deterministic across Cargo features.
//!
//! `exp` is the classic Cephes `expf` scheme: split `x = n ln2 + r` with
//! `|r| <= ln2 / 2`, approximate `e^r` with a degree-6 polynomial, and
//! scale by `2^n` by building the float's exponent bits directly. Its
//! relative error is about 1e-7 (a couple of ulp), far inside the 1e-4
//! tolerance the model tests use.

const LOG2_E: f32 = std::f32::consts::LOG2_E;
// ln 2 split into a part exactly representable in a few bits (so `n * LN2_HI`
// is exact) plus the remainder, to keep the range reduction accurate.
const LN2_HI: f32 = 0.693_359_4;
const LN2_LO: f32 = -2.121_944_4e-4;
// Inputs outside this range overflow to inf / underflow to 0 in f32.
const EXP_MAX: f32 = 88.37;
const EXP_MIN: f32 = -87.33;

/// `e^x`, accurate to about 1e-7 relative error. Inputs are clamped to
/// roughly `[-87.3, 88.4]`, so the result is always finite and positive.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(EXP_MIN, EXP_MAX);
    let n = (x * LOG2_E + 0.5).floor();
    let r = x - n * LN2_HI - n * LN2_LO;

    let mut p = 1.987_569_1e-4;
    p = p * r + 1.398_199_9e-3;
    p = p * r + 8.333_452e-3;
    p = p * r + 4.166_579_6e-2;
    p = p * r + 1.666_666_5e-1;
    p = p * r + 0.5;
    let er = p * r * r + r + 1.0;

    // 2^n, by writing n + 127 into the exponent field. n is in [-126, 127]
    // thanks to the clamp above, so this is always a normal float.
    let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
    er * scale
}

/// The logistic function `1 / (1 + e^-x)`.
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// `tanh(x) = (e^2x - 1) / (e^2x + 1)`. Absolute error about 1e-7; past
/// |x| ~ 44 the clamp in `exp` saturates the result to exactly +-1.
#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    let e = exp(2.0 * x);
    (e - 1.0) / (e + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Evenly spaced points over `[lo, hi]`, endpoints included.
    fn sweep(lo: f32, hi: f32, n: usize) -> impl Iterator<Item = f32> {
        (0..=n).map(move |i| lo + (hi - lo) * i as f32 / n as f32)
    }

    #[test]
    fn exp_matches_std_within_relative_tolerance() {
        for x in sweep(-87.0, 88.0, 200_000) {
            let (got, want) = (exp(x), x.exp());
            assert!(((got - want) / want).abs() < 5e-7, "exp({x}) = {got}, std gives {want}");
        }
    }

    #[test]
    fn exp_saturates_without_inf_or_nan() {
        for x in [-1e30, -1000.0, -88.0, 89.0, 1000.0, 1e30] {
            let y = exp(x);
            assert!(y.is_finite() && y >= 0.0, "exp({x}) = {y}");
        }
        assert_eq!(exp(0.0), 1.0);
    }

    #[test]
    fn sigmoid_and_tanh_match_std() {
        for x in sweep(-60.0, 60.0, 200_000) {
            let s = 1.0 / (1.0 + (-x).exp());
            assert!((sigmoid(x) - s).abs() < 1e-6, "sigmoid({x}) = {}, expected {s}", sigmoid(x));
            assert!((tanh(x) - x.tanh()).abs() < 1e-6, "tanh({x}) = {}, expected {}", tanh(x), x.tanh());
        }
        for x in [-1e30, -100.0, 100.0, 1e30] {
            assert!(sigmoid(x).is_finite() && tanh(x).is_finite());
        }
        assert_eq!(tanh(100.0), 1.0);
        assert_eq!(tanh(-100.0), -1.0);
    }
}
