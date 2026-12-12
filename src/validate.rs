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

/// Per-axis window geometry (conv and the pools, with `kernel_shape`,
/// `strides`, `dilations` and per-side `pads` `[top, left, bottom, right]`):
/// every size at least 1, and the dilated kernel (`d * (k - 1) + 1` input
/// pixels) no larger than the padded input along each axis. Checked
/// arithmetic, so `output_hw` can't overflow afterwards.
pub(crate) fn window_2d(kernel: [usize; 2], stride: [usize; 2], dilation: [usize; 2], height: usize, width: usize, pads: [usize; 4]) -> Check {
    positive("height", height)?;
    positive("width", width)?;
    let [top, left, bottom, right] = pads;
    for (axis, k, s, d, len, before, after) in
        [("height", kernel[0], stride[0], dilation[0], height, top, bottom), ("width", kernel[1], stride[1], dilation[1], width, left, right)]
    {
        positive(&format!("kernel along {axis}"), k)?;
        positive(&format!("stride along {axis}"), s)?;
        positive(&format!("dilation along {axis}"), d)?;
        let span = sum("dilated kernel span", product("dilated kernel span", &[d, k - 1])?, 1)?;
        let padded = sum(&format!("padded {axis}"), len, sum("padding", before, after)?)?;
        if span > padded {
            return Err(format!("kernel spans {span} along {axis}, more than the padded input ({padded})"));
        }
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
