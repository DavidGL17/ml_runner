//! Helpers for the per-layer `validate_params` checks, which run when a
//! model is loaded ([`Model::from_json`](crate::Model::from_json)) so that a
//! malformed model returns [`Error::InvalidLayer`](crate::Error::InvalidLayer)
//! instead of panicking inside a kernel. Each check returns a message saying
//! what is wrong; `Model` adds the node id.

use crate::tensor::TensorShape;

pub(crate) type Check = Result<(), String>;

/// `value` must be at least 1.
pub(crate) fn positive(field: &str, value: usize) -> Check {
    if value == 0 { Err(format!("{field} must be at least 1")) } else { Ok(()) }
}

/// The product of `factors`, or an error if it overflows `usize`.
pub(crate) fn product(what: &str, factors: &[usize]) -> Result<usize, String> {
    factors
        .iter()
        .try_fold(1usize, |acc, &f| acc.checked_mul(f))
        .ok_or_else(|| format!("{what} overflows usize"))
}

/// `a + b`, or an error if it overflows `usize`.
pub(crate) fn sum(what: &str, a: usize, b: usize) -> Result<usize, String> {
    a.checked_add(b).ok_or_else(|| format!("{what} overflows usize"))
}

/// A float array field must hold exactly `expected` values.
pub(crate) fn length(field: &str, actual: usize, expected: usize, desc: &str) -> Check {
    if actual == expected {
        Ok(())
    } else {
        Err(format!("{field} has {actual} values, expected {expected} ({desc})"))
    }
}

/// Every dimension of a declared shape must be at least 1, and their
/// product must fit in `usize` (so `total_size` can't overflow).
pub(crate) fn shape(field: &str, shape: &TensorShape) -> Check {
    let dims = shape.dims();
    if dims.contains(&0) {
        return Err(format!("{field} {shape:?} has a zero dimension"));
    }
    product(&format!("{field} {shape:?} element count"), &dims).map(|_| ())
}

/// Two declared shapes must hold the same number of elements (both already
/// checked with [`shape`]).
pub(crate) fn same_size(input: &TensorShape, output: &TensorShape) -> Check {
    if input.total_size() == output.total_size() {
        Ok(())
    } else {
        Err(format!(
            "input_shape {input:?} and output_shape {output:?} don't hold the same number of elements"
        ))
    }
}

/// Square-kernel window geometry shared by conv and the pools: kernel and
/// stride at least 1, and the kernel no larger than the padded input along
/// each axis (`pads` is `[top, left, bottom, right]`).
pub(crate) fn window(kernel_size: usize, stride: usize, height: usize, width: usize, pads: [usize; 4]) -> Check {
    positive("kernel_size", kernel_size)?;
    positive("stride", stride)?;
    positive("height", height)?;
    positive("width", width)?;
    let [top, left, bottom, right] = pads;
    let padded_h = sum("padded height", height, sum("padding", top, bottom)?)?;
    let padded_w = sum("padded width", width, sum("padding", left, right)?)?;
    if kernel_size > padded_h || kernel_size > padded_w {
        return Err(format!(
            "kernel_size {kernel_size} is larger than the padded input ({padded_h} x {padded_w})"
        ));
    }
    Ok(())
}

/// Add/Mul constants: each holds one value per element of `shape`, or a
/// single scalar to broadcast.
pub(crate) fn constants(constants: &[Vec<f32>], shape: &TensorShape) -> Check {
    let total = shape.total_size();
    for (i, constant) in constants.iter().enumerate() {
        if constant.len() != total && constant.len() != 1 {
            return Err(format!(
                "constants[{i}] has {} values, expected {total} (shape {shape:?}) or 1 (a scalar)",
                constant.len()
            ));
        }
    }
    Ok(())
}

/// Recurrent layers: sizes at least 1 and every packed weight/bias vector
/// of the right length. `rows` is `num_directions * gates`: the packed
/// `weights_ih` is `rows * hidden_size x input_size`, `weights_hh`
/// `rows * hidden_size x hidden_size`, and each bias `rows * hidden_size`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn recurrent(
    seq_len: usize,
    input_size: usize,
    hidden_size: usize,
    rows: usize,
    weights_ih: &[f32],
    weights_hh: &[f32],
    bias_ih: &[f32],
    bias_hh: &[f32],
) -> Check {
    positive("seq_len", seq_len)?;
    positive("input_size", input_size)?;
    positive("hidden_size", hidden_size)?;
    product("seq_len * input_size", &[seq_len, input_size])?;
    product("seq_len * num_directions * hidden_size", &[seq_len, rows, hidden_size])?;
    let bias = product("num_directions * gates * hidden_size", &[rows, hidden_size])?;
    let ih = product("num_directions * gates * hidden_size * input_size", &[bias, input_size])?;
    let hh = product("num_directions * gates * hidden_size * hidden_size", &[bias, hidden_size])?;
    length("weights_ih", weights_ih.len(), ih, "num_directions * gates * hidden_size * input_size")?;
    length("weights_hh", weights_hh.len(), hh, "num_directions * gates * hidden_size * hidden_size")?;
    length("bias_ih", bias_ih.len(), bias, "num_directions * gates * hidden_size")?;
    length("bias_hh", bias_hh.len(), bias, "num_directions * gates * hidden_size")?;
    Ok(())
}
