//! The `Conv2DLayer` type (fields + declared shapes in `layer.rs`). Unlike
//! the other compute-heavy layers, conv has a single forward pass for every
//! Cargo feature, in `gemm.rs`: im2col + one matrix multiply through
//! `ndarray`'s `.dot()` (BLAS `sgemm` with the `blas` feature, the pure-Rust,
//! SIMD-using `matrixmultiply` crate otherwise - so the `simd` feature still
//! needs nothing linked). It replaced a direct `wide`-based convolution that
//! benchmarked 1.5-7x slower on both x86_64 and a Raspberry Pi 4; that
//! kernel's trade-off was using no extra memory, whereas im2col needs a
//! column buffer `k * k` times the size of the input.
//!
//! Grouped convs (`group > 1`) are in `grouped.rs`: a depthwise conv (one
//! input channel per group) uses a direct kernel, since its per-group GEMM
//! would be a single row; other grouped convs run im2col + GEMM per group.
//!
//! On aarch64 without `blas`, large ungrouped convs instead go through
//! `packed.rs`: a blocked GEMM with the weights packed once at load, im2col
//! fused into the packing of the input, and the NEON micro-kernel in
//! `neon_kernel.rs` (issue #36). matrixmultiply re-packs the weights on
//! every call, which dominates on the late, weight-heavy layers.

mod gemm;
mod grouped;
mod layer;
#[cfg(target_arch = "aarch64")]
mod neon_kernel;
pub(crate) mod packed;

pub use layer::Conv2DLayer;
