import numpy as np
import onnx
import torch
import torch.nn as nn
from onnx import helper, numpy_helper, TensorProto

# ---------------------------------------------------------------------------
# PyTorch modules (traced export gives exactly the node we want)
# ---------------------------------------------------------------------------


# Residual connection: Gemm(x) + x -> Add with two dynamic inputs.
class AddModel(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.linear = nn.Linear(size, size)

    def forward(self, x):
        return self.linear(x) + x


# Two inputs and two outputs, to exercise the multi-I/O fixture format:
# `a` is read both as an output and by the second output's computation.
class TwoInputTwoOutputModel(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.linear = nn.Linear(size, size)

    def forward(self, x, y):
        a = self.linear(x) + y
        return a, torch.sigmoid(a) * x


# Concat of the raw input with a transformed copy along the feature axis.
# Output features = input_size + output_size.
class ConcatModel(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)

    def forward(self, x):
        return torch.cat([x, self.linear(x)], dim=1)


# Gated product of two computed tensors: Mul with two dynamic inputs.
class MulModel(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.linear = nn.Linear(size, size)

    def forward(self, x):
        return torch.sigmoid(self.linear(x)) * x


# ---------------------------------------------------------------------------
# Hand-built ONNX models
# ---------------------------------------------------------------------------


def _int64(name, values):
    return numpy_helper.from_array(np.asarray(values, dtype=np.int64), name=name)


def _build_single_node_model(name, node, in_shape, out_shape, initializers=(), out_type=TensorProto.FLOAT):
    graph = helper.make_graph(
        [node],
        name,
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, in_shape)],
        outputs=[helper.make_tensor_value_info("Y", out_type, out_shape)],
        initializer=list(initializers),
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


# (1, 10) + constant of shape (1, 10): same-shape constant add.
def make_add_constant_model():
    rng = np.random.default_rng()
    const = rng.standard_normal((1, 10)).astype(np.float32)
    node = helper.make_node("Add", ["X", "C"], ["Y"], name="add")
    return _build_single_node_model(
        "add_constant_model",
        node,
        [1, 10],
        [1, 10],
        [numpy_helper.from_array(const, name="C")],
    )


# (1, 10) + constant of shape (10,): constant broadcast over the batch dim.
def make_add_broadcast_model():
    rng = np.random.default_rng()
    const = rng.standard_normal((10,)).astype(np.float32)
    node = helper.make_node("Add", ["X", "C"], ["Y"], name="add")
    return _build_single_node_model(
        "add_broadcast_model",
        node,
        [1, 10],
        [1, 10],
        [numpy_helper.from_array(const, name="C")],
    )


# (1, 3, 1) -> (1, 3, 4)
def make_expand_model():
    node = helper.make_node("Expand", ["X", "shape"], ["Y"], name="expand")
    return _build_single_node_model("expand_model", node, [1, 3, 1], [1, 3, 4], [_int64("shape", [1, 3, 4])])


def _make_gather_model(name, indices, out_shape):
    node = helper.make_node("Gather", ["X", "indices"], ["Y"], axis=1, name="gather")
    return _build_single_node_model(
        name,
        node,
        [1, 5, 3],
        out_shape,
        [numpy_helper.from_array(np.asarray(indices, dtype=np.int64), name="indices")],
    )


def make_gather_model():
    return _make_gather_model("gather_model", [4, 0, 2], [1, 3, 3])


def make_gather_scalar_index_model():
    return _make_gather_model("gather_scalar_index_model", 2, [1, 3])


def make_gather_negative_index_model():
    return _make_gather_model("gather_negative_index_model", -1, [1, 3])


# (1, 3, 1, 4) -> (1, 3, 4)
def make_squeeze_model():
    node = helper.make_node("Squeeze", ["X", "axes"], ["Y"], name="squeeze")
    return _build_single_node_model("squeeze_model", node, [1, 3, 1, 4], [1, 3, 4], [_int64("axes", [2])])


# (1, 3, 4) -> (1, 3, 1, 4)
def make_unsqueeze_model():
    node = helper.make_node("Unsqueeze", ["X", "axes"], ["Y"], name="unsqueeze")
    return _build_single_node_model("unsqueeze_model", node, [1, 3, 4], [1, 3, 1, 4], [_int64("axes", [2])])


# (1, 2, 3, 4) with perm [0, 3, 1, 2] -> (1, 4, 2, 3).
def make_transpose_model():
    node = helper.make_node("Transpose", ["X"], ["Y"], perm=[0, 3, 1, 2], name="transpose")
    return _build_single_node_model("transpose_model", node, [1, 2, 3, 4], [1, 4, 2, 3])


# (1, 1, 10) * constant of shape (10,): a frozen BatchNorm-style scale,
# broadcast over the leading dims.
def make_mul_constant_model():
    rng = np.random.default_rng()
    const = rng.standard_normal((10,)).astype(np.float32)
    node = helper.make_node("Mul", ["X", "C"], ["Y"], name="mul")
    return _build_single_node_model(
        "mul_constant_model",
        node,
        [1, 1, 10],
        [1, 1, 10],
        [numpy_helper.from_array(const, name="C")],
    )


# (1, 2, 6) -> (1, 3, 4): a general reshape that isn't a flatten.
def make_reshape_model():
    node = helper.make_node("Reshape", ["X", "shape"], ["Y"], name="reshape")
    return _build_single_node_model("reshape_model", node, [1, 2, 6], [1, 3, 4], [_int64("shape", [1, 3, -1])])


# (1, 10) @ constant (10, 5): TensorFlow's bias-less Dense lowering.
def make_matmul_model():
    rng = np.random.default_rng()
    weights = rng.standard_normal((10, 5)).astype(np.float32)
    node = helper.make_node("MatMul", ["X", "W"], ["Y"], name="matmul")
    return _build_single_node_model(
        "matmul_model",
        node,
        [1, 10],
        [1, 5],
        [numpy_helper.from_array(weights, name="W")],
    )


# (1, 3, 2, 2) + constant of shape (3, 1, 1): a per-channel bias that has to
# be broadcast over H and W (it used to export with only 3 elements).
def make_add_per_channel_model():
    rng = np.random.default_rng()
    const = rng.standard_normal((3, 1, 1)).astype(np.float32)
    node = helper.make_node("Add", ["X", "C"], ["Y"], name="add")
    return _build_single_node_model(
        "add_per_channel_model",
        node,
        [1, 3, 2, 2],
        [1, 3, 2, 2],
        [numpy_helper.from_array(const, name="C")],
    )


# ---------------------------------------------------------------------------
# Exporter edge cases for other layer types (hand-built so the exact ONNX
# attributes are under test, not whatever torch.onnx.export picks)
# ---------------------------------------------------------------------------


# Gemm with the ONNX defaults TensorFlow exporters use: transB=0, so B is
# (in, out), plus non-default alpha/beta that must be folded into the layer.
def make_gemm_transb0_model():
    rng = np.random.default_rng()
    b = rng.standard_normal((6, 4)).astype(np.float32)
    c = rng.standard_normal((4,)).astype(np.float32)
    node = helper.make_node("Gemm", ["X", "B", "C"], ["Y"], name="gemm", alpha=0.5, beta=2.0)
    return _build_single_node_model(
        "gemm_transb0_model",
        node,
        [1, 6],
        [1, 4],
        [numpy_helper.from_array(b, name="B"), numpy_helper.from_array(c, name="C")],
    )


# Gemm with transB=1 (PyTorch's layout) and no C operand: zero bias.
def make_gemm_no_bias_model():
    rng = np.random.default_rng()
    b = rng.standard_normal((4, 6)).astype(np.float32)
    node = helper.make_node("Gemm", ["X", "B"], ["Y"], name="gemm", transB=1)
    return _build_single_node_model("gemm_no_bias_model", node, [1, 6], [1, 4], [numpy_helper.from_array(b, name="B")])


# Softmax over a (1, 3, 4) input along `axis`: -1 normalises each of the 3
# rows (Rust axis 1), 1 normalises each of the 4 columns (Rust axis 0).
def make_softmax_axis_model(axis):
    node = helper.make_node("Softmax", ["X"], ["Y"], name="softmax", axis=axis)
    return _build_single_node_model(f"softmax_axis_{axis}_model", node, [1, 3, 4], [1, 3, 4])


# Conv with auto_pad=SAME_UPPER (TensorFlow's padding="same"): a 3x3 kernel
# pads 1 on every side, so the 5x5 input keeps its size.
def make_conv_same_upper_model():
    rng = np.random.default_rng()
    w = rng.standard_normal((3, 2, 3, 3)).astype(np.float32)
    b = rng.standard_normal((3,)).astype(np.float32)
    node = helper.make_node("Conv", ["X", "W", "B"], ["Y"], name="conv", kernel_shape=[3, 3], auto_pad="SAME_UPPER")
    return _build_single_node_model(
        "conv_same_upper_model",
        node,
        [1, 2, 5, 5],
        [1, 3, 5, 5],
        [numpy_helper.from_array(w, name="W"), numpy_helper.from_array(b, name="B")],
    )



def make_conv_same_upper_stride2_model():
    """TF-style SAME, stride 2, even input: pads are [0, 0, 1, 1] (bottom/right only)."""
    rng = np.random.default_rng()
    w = rng.standard_normal((3, 2, 3, 3)).astype(np.float32)
    b = rng.standard_normal((3,)).astype(np.float32)
    node = helper.make_node("Conv", ["X", "W", "B"], ["Y"], name="conv", kernel_shape=[3, 3], strides=[2, 2], auto_pad="SAME_UPPER")
    return _build_single_node_model(
        "conv_same_upper_stride2_model",
        node,
        [1, 2, 6, 6],
        [1, 3, 3, 3],
        [numpy_helper.from_array(w, name="W"), numpy_helper.from_array(b, name="B")],
    )


def make_conv_asymmetric_pads_model():
    """Explicit pads that differ on every side: [top, left, bottom, right] = [1, 0, 2, 1]."""
    rng = np.random.default_rng()
    w = rng.standard_normal((4, 2, 2, 2)).astype(np.float32)
    b = rng.standard_normal((4,)).astype(np.float32)
    node = helper.make_node("Conv", ["X", "W", "B"], ["Y"], name="conv", kernel_shape=[2, 2], pads=[1, 0, 2, 1])
    return _build_single_node_model(
        "conv_asymmetric_pads_model",
        node,
        [1, 2, 5, 4],
        [1, 4, 7, 4],
        [numpy_helper.from_array(w, name="W"), numpy_helper.from_array(b, name="B")],
    )

def make_maxpool_same_upper_model():
    """TF-style SAME max pool, kernel 3, stride 2: pads [1, 0, 1, 1]-style
    asymmetric padding resolved from auto_pad."""
    node = helper.make_node("MaxPool", ["X"], ["Y"], name="pool", kernel_shape=[3, 3], strides=[2, 2], auto_pad="SAME_UPPER")
    return _build_single_node_model("maxpool_same_upper_model", node, [1, 2, 7, 6], [1, 2, 4, 3], [])


def make_avgpool_asymmetric_pads_model(count_include_pad):
    """Average pool with a non-square kernel, per-axis strides and pads that
    differ on every side: [top, left, bottom, right] = [1, 0, 0, 2]."""
    node = helper.make_node(
        "AveragePool", ["X"], ["Y"], name="pool",
        kernel_shape=[2, 3], strides=[2, 1], pads=[1, 0, 0, 2], count_include_pad=count_include_pad,
    )
    return _build_single_node_model("avgpool_asymmetric_pads_model", node, [1, 2, 5, 6], [1, 2, 3, 6], [])


def make_global_maxpool_model():
    """GlobalMaxPool, which PyTorch never writes (AdaptiveMaxPool2d(1)
    becomes a whole-input MaxPool or a ReduceMax)."""
    node = helper.make_node("GlobalMaxPool", ["X"], ["Y"], name="pool")
    return _build_single_node_model("global_maxpool_onnx_model", node, [1, 3, 4, 5], [1, 3, 1, 1], [])


def make_conv_batchnorm_unfolded_model():
    """Conv (2 groups) -> BatchNormalization -> Relu, with the BN left as its
    own node, the way `torch.onnx.export(dynamo=True)` and other exporters
    write it. The exporter folds the BN into the conv and fuses the Relu."""
    rng = np.random.default_rng()
    w = rng.standard_normal((6, 2, 3, 3)).astype(np.float32)
    b = rng.standard_normal((6,)).astype(np.float32)
    gamma = rng.uniform(0.5, 1.5, 6).astype(np.float32)
    beta = rng.uniform(-0.5, 0.5, 6).astype(np.float32)
    mean = rng.uniform(-0.5, 0.5, 6).astype(np.float32)
    var = rng.uniform(0.5, 2.0, 6).astype(np.float32)
    nodes = [
        helper.make_node("Conv", ["X", "W", "B"], ["c"], name="conv", kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=2),
        helper.make_node("BatchNormalization", ["c", "gamma", "beta", "mean", "var"], ["n"], name="bn", epsilon=1e-3),
        helper.make_node("Relu", ["n"], ["Y"], name="relu"),
    ]
    initializers = [
        numpy_helper.from_array(a, name=n)
        for n, a in (("W", w), ("B", b), ("gamma", gamma), ("beta", beta), ("mean", mean), ("var", var))
    ]
    graph = helper.make_graph(
        nodes,
        "conv_batchnorm_unfolded_model",
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 5, 5])],
        outputs=[helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 6, 5, 5])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def make_batchnorm_d2_model():
    """A BatchNormalization on a (N, C, L) tensor straight from the input:
    a D2 (C, L) batch_norm node on the Rust side, per row."""
    rng = np.random.default_rng()
    params = [
        rng.uniform(0.5, 1.5, 3),
        rng.uniform(-0.5, 0.5, 3),
        rng.uniform(-0.5, 0.5, 3),
        rng.uniform(0.5, 2.0, 3),
    ]
    names = ["gamma", "beta", "mean", "var"]
    node = helper.make_node("BatchNormalization", ["X", *names], ["Y"], name="bn")
    return _build_single_node_model(
        "batchnorm_d2_model",
        node,
        [1, 3, 4],
        [1, 3, 4],
        [numpy_helper.from_array(p.astype(np.float32), name=n) for n, p in zip(names, params)],
    )
