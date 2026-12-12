//! Run neural networks exported from PyTorch / ONNX on CPUs, from desktop
//! machines down to embedded boards, in pure Rust.
//!
//! The workflow has two halves:
//!
//! 1. Export an ONNX model to the `ml_runner` JSON format with the Python
//!    package [`ml-runner-exporter`](https://pypi.org/project/ml-runner-exporter/)
//!    (`pip install ml-runner-exporter`, then
//!    `ml-runner-export model.onnx -o model.json`).
//! 2. Load that JSON with [`Model::from_json`] and run it with
//!    [`Model::forward`].
//!
//! # Example
//!
//! ```
//! use std::collections::HashMap;
//! use ml_runner::{Model, Tensor, TensorShape};
//!
//! // Normally: let json = std::fs::read_to_string("model.json")?;
//! // This one is a single dense layer computing y = 2x + 1.
//! let json = r#"{
//!     "format_version": 2,
//!     "inputs":  [{ "name": "input",  "shape": { "Flat": 1 } }],
//!     "outputs": [{ "name": "output", "shape": { "Flat": 1 } }],
//!     "nodes": [{
//!         "id": "dense1", "type": "dense",
//!         "inputs": ["input"], "outputs": ["output"],
//!         "input_size": 1, "output_size": 1,
//!         "weights": "AAAAQA==", "bias": "AACAPw=="
//!     }]
//! }"#;
//!
//! let model = Model::from_json(json).expect("invalid model JSON");
//! model.validate_shapes().expect("inconsistent graph");
//!
//! // Inputs are keyed by the names in `model.inputs`; data is flat and
//! // row-major, without the batch dimension.
//! let mut inputs = HashMap::new();
//! inputs.insert("input".to_string(), Tensor::new(vec![3.0], TensorShape::Flat(1)));
//!
//! let outputs = model.forward(inputs).expect("forward pass failed");
//! let y = outputs["output"].data.as_slice().unwrap();
//! assert_eq!(y, &[7.0]);
//! ```
//!
//! # Errors
//!
//! [`Model::from_json`], [`Model::validate_shapes`] and [`Model::forward`]
//! return [`Error`], which implements [`std::error::Error`] (so `?` works
//! into `Box<dyn Error>` or `anyhow`). Match on its variants to tell a
//! missing input from a wrong shape or a malformed graph:
//!
//! ```
//! # use std::collections::HashMap;
//! # use ml_runner::{Error, Model};
//! # let model = Model::from_json(r#"{"inputs": [{"name": "input", "shape": {"Flat": 1}}],
//! #     "outputs": [{"name": "input", "shape": {"Flat": 1}}], "nodes": []}"#).unwrap();
//! match model.forward(HashMap::new()) {
//!     Err(Error::MissingInput { name }) => eprintln!("forgot input {name}"),
//!     Err(e) => eprintln!("forward failed: {e}"),
//!     Ok(outputs) => println!("{} outputs", outputs.len()),
//! }
//! ```
//!
//! # Backends
//!
//! Pick a compute backend with Cargo features (all of them CPU-only):
//!
//! - default: portable Rust, using `ndarray` / `matrixmultiply`;
//! - `simd`: hand-written kernels (NEON on aarch64, `wide` elsewhere);
//! - `blas`: matrix products through the system OpenBLAS;
//! - `parallel`: combines with any of the above and splits large layers
//!   across up to 4 threads.
//!
//! Only `f32` models are supported, and tensors have 1 to 3 dimensions
//! (after the batch dimension is dropped). The crate currently needs `std`;
//! `no_std` support is a goal.

mod activation;
mod add;
mod avgpool;
mod batchnorm;
mod concat;
mod conv;
mod error;
mod linear;
mod expand;
mod flatten;
mod gather;
mod identity;
mod layers;
mod maxpool;
mod mul;
mod parallel;
mod reshape;
mod rnn;
mod shape;
mod squeeze;
mod transpose;
mod unsqueeze;
mod validate;
mod weights;

pub mod model;
pub mod tensor;

pub use error::Error;
pub use layers::{IoSpec, Node};
pub use model::{FORMAT_VERSION, Model};
pub use tensor::{Tensor, TensorShape};
