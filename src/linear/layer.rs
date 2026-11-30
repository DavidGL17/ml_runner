//! The `LinearLayer` type itself: fields and declared shapes only. The
//! forward pass lives in a sibling module - `scalar.rs` by default, or
//! `simd.rs` with the `simd` Cargo feature - see `dense/mod.rs`.

use crate::activation::ActivationType;
use crate::tensor::TensorShape;
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct LinearLayer {
    pub input_size: usize,
    pub output_size: usize,
    #[serde(with = "crate::weights::f32_vec")]
    pub weights: Vec<f32>,
    #[serde(with = "crate::weights::f32_vec")]
    pub bias: Vec<f32>,
    /// An activation fused into this layer by the exporter (it replaces a
    /// separate activation node reading only this layer's output), applied
    /// in place right after the layer's own computation. Absent in models
    /// exported before fusion existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activation: Option<ActivationType>,
}

impl LinearLayer {
    /// The shape this layer expects to receive.
    pub fn input_shape(&self) -> TensorShape {
        TensorShape::Flat(self.input_size)
    }

    /// The shape this layer produces, given a matching input shape.
    pub fn output_shape(&self) -> TensorShape {
        TensorShape::Flat(self.output_size)
    }
}