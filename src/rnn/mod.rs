//! The `RNNLayer`, `GRULayer` and `LSTMLayer` types (fields, declared
//! shapes and validation in `layer.rs`). Their forward passes live in
//! `forward.rs`, shared by every Cargo feature: the input projection is one
//! `ndarray` GEMM per gate, and only the per-step recurrent matrix-vector
//! product switches backend (`ndarray`/BLAS gemv by default, the
//! `linear/simd.rs` kernel with `simd`).

mod forward;
mod layer;

pub use layer::{GRULayer, LSTMLayer, RNNLayer};
