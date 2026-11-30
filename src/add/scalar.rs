//! Default forward-pass implementation for `AddLayer`: a copy of the first
//! input, then the shared in-place sum (`AddLayer::forward_owned`, in
//! `add/layer.rs`). Compiled in whenever the `simd` feature is *not*
//! enabled - see `add/simd.rs` for the alternative.

use super::AddLayer;
use crate::tensor::Tensor;

impl AddLayer {
    pub fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert!(!inputs.is_empty(), "AddLayer requires at least one tensor input");
        self.forward_owned(inputs[0].clone(), &inputs[1..])
    }
}
