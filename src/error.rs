use std::fmt;

use crate::tensor::TensorShape;

/// Everything that can go wrong when loading, checking or running a
/// [`Model`](crate::Model).
///
/// Match on the variant to react to a specific failure, or just print it:
/// the [`Display`](fmt::Display) output names the node and tensor
/// involved. New variants may be added in minor releases.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The JSON is malformed or doesn't match the model format (for
    /// example a misspelt layer `type` or weights stored as number lists).
    Parse(serde_json::Error),
    /// The model's `format_version` is newer than this crate supports (or
    /// invalid). Upgrade `ml_runner`, or export with a matching
    /// `ml-runner-exporter` (see `docs/compatibility.md`).
    UnsupportedFormat {
        /// The `format_version` the model declares.
        found: u32,
        /// The newest version this crate reads, [`FORMAT_VERSION`](crate::FORMAT_VERSION).
        supported: u32,
    },
    /// [`Model::forward`](crate::Model::forward) wasn't given a tensor for
    /// one of the model's declared inputs.
    MissingInput {
        /// The input's name, from [`Model::inputs`](crate::Model::inputs).
        name: String,
    },
    /// An input tensor passed to `forward` doesn't have its declared shape.
    InputShape {
        /// The input's name.
        name: String,
        /// The shape declared in [`Model::inputs`](crate::Model::inputs).
        expected: TensorShape,
        /// The shape of the tensor passed in.
        got: TensorShape,
    },
    /// A node reads a tensor that no earlier node (or model input)
    /// produces: a typo'd name, or nodes that aren't in topological order.
    UnknownTensor {
        /// The reading node's id.
        node: String,
        /// The tensor name it reads.
        tensor: String,
    },
    /// A node has more inputs or outputs than its layer type accepts, or
    /// names no input or no output at all.
    Arity {
        /// The node's id.
        node: String,
        /// How many inputs the node lists.
        inputs: usize,
        /// How many outputs the node lists.
        outputs: usize,
    },
    /// A tensor feeding a node doesn't have the shape the node's layer
    /// declares for that input.
    ShapeMismatch {
        /// The node's id.
        node: String,
        /// The input tensor's name.
        tensor: String,
        /// The shape the layer declares.
        expected: TensorShape,
        /// The shape the graph actually produces for that tensor.
        got: TensorShape,
    },
    /// A `concat` node declares a different number of input shapes than
    /// it has inputs.
    ConcatInputs {
        /// The node's id.
        node: String,
        /// How many input shapes the layer declares.
        declared: usize,
        /// How many inputs the node lists.
        wired: usize,
    },
    /// A recurrent node's initial state input doesn't hold
    /// `num_directions * hidden_size` elements.
    InitialStateSize {
        /// The node's id.
        node: String,
        /// The initial-state tensor's name.
        tensor: String,
        /// The elements it must hold: `num_directions * hidden_size`.
        expected: usize,
        /// The shape the graph produces for that tensor.
        got: TensorShape,
    },
    /// A node's layer parameters are inconsistent: a weight or bias
    /// vector of the wrong length, a zero kernel size or stride, an axis
    /// out of range, a declared shape the layer can't produce, and so on.
    /// Reported by [`Model::from_json`](crate::Model::from_json) (and
    /// [`Model::validate_shapes`](crate::Model::validate_shapes)), so a
    /// malformed model never reaches the compute kernels.
    InvalidLayer {
        /// The node's id.
        node: String,
        /// What is wrong, naming the offending field.
        reason: String,
    },
    /// A declared model output is never produced by any node.
    MissingOutput {
        /// The output's name, from [`Model::outputs`](crate::Model::outputs).
        name: String,
    },
    /// A model output is produced with a different shape than declared.
    OutputShape {
        /// The output's name.
        name: String,
        /// The shape declared in [`Model::outputs`](crate::Model::outputs).
        expected: TensorShape,
        /// The shape the graph produces.
        got: TensorShape,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Parse(e) => write!(f, "invalid model JSON: {e}"),
            Error::UnsupportedFormat { found, supported } if found > supported => write!(
                f,
                "model uses format version {found}, but this ml_runner only reads versions 1 to \
                 {supported}: upgrade the ml_runner crate (or export with an older ml-runner-exporter)"
            ),
            Error::UnsupportedFormat { found, supported } => {
                write!(f, "invalid model format version {found} (supported: 1 to {supported})")
            }
            Error::MissingInput { name } => write!(f, "missing model input '{name}'"),
            Error::InputShape { name, expected, got } => {
                write!(f, "input '{name}' has shape {got:?}, model declares {expected:?}")
            }
            Error::UnknownTensor { node, tensor } => write!(
                f,
                "node '{node}' reads tensor '{tensor}', which no earlier node or model input produces"
            ),
            Error::Arity { node, inputs, outputs } => write!(
                f,
                "node '{node}': unsupported input/output arity for this layer type \
                 (got {inputs} inputs, {outputs} outputs)"
            ),
            Error::ShapeMismatch { node, tensor, expected, got } => write!(
                f,
                "node '{node}': tensor '{tensor}' has shape {got:?}, layer expects {expected:?}"
            ),
            Error::ConcatInputs { node, declared, wired } => write!(
                f,
                "node '{node}': Concat declares {declared} input shape(s) but the graph wires {wired} input(s)"
            ),
            Error::InitialStateSize { node, tensor, expected, got } => write!(
                f,
                "node '{node}': initial state '{tensor}' has shape {got:?}, \
                 expected {expected} elements (num_directions * hidden_size)"
            ),
            Error::InvalidLayer { node, reason } => write!(f, "node '{node}': invalid layer: {reason}"),
            Error::MissingOutput { name } => write!(f, "declared output '{name}' is never produced"),
            Error::OutputShape { name, expected, got } => {
                write!(f, "output '{name}': graph produces {got:?}, model declares {expected:?}")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Parse(e) => Some(e),
            _ => None,
        }
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Parse(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;

    #[test]
    fn parse_error_wraps_serde_and_exposes_source() {
        let err = Model::from_json("{ not json").unwrap_err();
        assert!(matches!(err, Error::Parse(_)));
        assert!(std::error::Error::source(&err).is_some());
        assert!(err.to_string().starts_with("invalid model JSON"), "{err}");
    }

    #[test]
    fn works_with_question_mark_into_box_dyn_error() {
        fn load() -> Result<Model, Box<dyn std::error::Error + Send + Sync>> {
            Ok(Model::from_json("[]")?)
        }
        assert!(load().is_err());
    }

    #[test]
    fn display_names_node_and_tensor() {
        let err = Error::ShapeMismatch {
            node: "conv1".into(),
            tensor: "x".into(),
            expected: TensorShape::Flat(3),
            got: TensorShape::Flat(2),
        };
        let msg = err.to_string();
        assert!(msg.contains("conv1") && msg.contains("'x'"), "{msg}");
    }
}
