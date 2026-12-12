import torch
import torch.nn as nn


# Two conv layers stacked directly, no activation or flatten in between -
# isolates conv-to-conv chaining (D3 -> D3 -> D3) on its own.
class SimpleConvOnlyModel(nn.Module):
    def __init__(self):
        super(SimpleConvOnlyModel, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=4, out_channels=2, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


# Conv -> ReLU (D3 activation) -> Flatten, with no dense layer after -
# isolates the D3 -> Flat transition on its own.
class ConvFlattenModel(nn.Module):
    def __init__(self):
        super(ConvFlattenModel, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=3, stride=1, padding=1)
        self.act_relu = nn.ReLU()
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.conv1(x)
        x = self.act_relu(x)
        x = self.flatten(x)
        return x


# The full pipeline: Conv2d -> ReLU -> Conv2d -> ReLU -> Flatten -> Linear ->
# Sigmoid -> Linear -> Tanh -> Linear -> Softmax. Exercises every layer type
# and activation together in one model.
class FullConvModel(nn.Module):
    def __init__(self, output_size):
        super(FullConvModel, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=3, stride=1, padding=1)
        self.act1_relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=4, out_channels=8, kernel_size=3, stride=1, padding=1)
        self.act2_relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(8 * 4 * 4, 20)
        self.act3_sigmoid = nn.Sigmoid()
        self.linear2 = nn.Linear(20, 15)
        self.act4_tanh = nn.Tanh()
        self.linear3 = nn.Linear(15, output_size)
        self.act5_softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.act1_relu(x)
        x = self.conv2(x)
        x = self.act2_relu(x)
        x = self.flatten(x)
        x = self.linear1(x)
        x = self.act3_sigmoid(x)
        x = self.linear2(x)
        x = self.act4_tanh(x)
        x = self.linear3(x)
        x = self.act5_softmax(x)
        return x


# MaxPool alone on a multi-channel input: kernel 2, stride 2, no padding.
# (2, 4, 4) -> (2, 2, 2). Checks that pooling is per-channel.
class MaxPoolOnlyModel(nn.Module):
    def __init__(self):
        super(MaxPoolOnlyModel, self).__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(x)


# Overlapping/padded pooling: kernel 3, stride 2, padding 1.
# (2, 6, 6) -> (2, 3, 3). Padding must behave as -inf (never wins the max),
# and pads in the ONNX node are [top, left, bottom, right].
class MaxPoolPaddedModel(nn.Module):
    def __init__(self):
        super(MaxPoolPaddedModel, self).__init__()
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.pool(x)


# AvgPool alone: kernel 2, stride 2, no padding. (2, 4, 4) -> (2, 2, 2).
class AvgPoolOnlyModel(nn.Module):
    def __init__(self):
        super(AvgPoolOnlyModel, self).__init__()
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.pool(x)


# Padded AvgPool: kernel 3, stride 2, padding 1. (2, 6, 6) -> (2, 3, 3).
# count_include_pad picks whether border windows divide by 9 (PyTorch's
# default) or only by the number of real input elements they cover.
class AvgPoolPaddedModel(nn.Module):
    def __init__(self, count_include_pad):
        super(AvgPoolPaddedModel, self).__init__()
        self.pool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1, count_include_pad=count_include_pad)

    def forward(self, x):
        return self.pool(x)


# Pipeline: Conv2d -> ReLU -> MaxPool2d -> Flatten -> Linear -> Softmax.
# (1, 4, 4) -> conv (4, 4, 4) -> pool (4, 2, 2) -> flatten 16 -> output_size.
class ConvPoolModel(nn.Module):
    def __init__(self, output_size):
        super(ConvPoolModel, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=3, stride=1, padding=1)
        self.act_relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(4 * 2 * 2, output_size)
        self.act_softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.act_relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.linear(x)
        x = self.act_softmax(x)
        return x


# A single pooling layer, for the geometry fixtures below (ceil mode,
# non-square kernels, per-axis strides).
class PoolModel(nn.Module):
    def __init__(self, pool):
        super(PoolModel, self).__init__()
        self.pool = pool

    def forward(self, x):
        return self.pool(x)


# A single conv layer, for the geometry fixtures below (non-square kernels,
# per-axis strides, dilation).
class ConvGeometryModel(nn.Module):
    def __init__(self, in_channels, out_channels, **conv_kwargs):
        super(ConvGeometryModel, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, **conv_kwargs)

    def forward(self, x):
        return self.conv(x)


# Conv -> ReLU -> AdaptiveAvgPool2d(1) / AdaptiveMaxPool2d(1) -> Flatten ->
# Linear: the usual CNN classifier head. The adaptive pool exports to
# GlobalAveragePool / GlobalMaxPool.
class GlobalPoolModel(nn.Module):
    def __init__(self, pool, output_size):
        super(GlobalPoolModel, self).__init__()
        self.conv = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=3, padding=1)
        self.act_relu = nn.ReLU()
        self.pool = pool
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(6, output_size)

    def forward(self, x):
        x = self.act_relu(self.conv(x))
        x = self.flatten(self.pool(x))
        return self.linear(x)


# Ceil-mode MaxPool -> Flatten -> Linear, on an input where the last
# ceil-mode column would start in the right padding and is dropped
# ((2, 6, 7) -> (2, 4, 4)): the layers after the pool must see that size,
# not the (2, 4, 5) that ONNX's shape inference declares before opset 22.
class CeilPoolHeadModel(nn.Module):
    def __init__(self, output_size):
        super(CeilPoolHeadModel, self).__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=1, ceil_mode=True)
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(2 * 4 * 4, output_size)

    def forward(self, x):
        return self.linear(self.flatten(self.pool(x)))


def _randomize_batch_norms(module):
    """Fresh BatchNorm layers have mean 0, var 1, weight 1 and bias 0, which
    would make folding them a no-op; give them random statistics and
    affine parameters so the fixtures check the arithmetic."""
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.5, 2.0)
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.5, 0.5)
    return module


# Depthwise convs only (groups == in_channels): a 3x3 stride-1 padded one,
# then a stride-2 one with a channel multiplier of 2 (8 outputs from 4
# input planes).
class DepthwiseConvModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dw1 = nn.Conv2d(4, 4, kernel_size=3, stride=1, padding=1, groups=4)
        self.dw2 = nn.Conv2d(4, 8, kernel_size=3, stride=2, padding=1, groups=4)

    def forward(self, x):
        return self.dw2(self.dw1(x))


# Grouped convs with several channels per group: a 3x3 conv with 2 groups,
# then a 1x1 conv with 3 groups (the 1x1 path that skips im2col).
class GroupedConvModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 6, kernel_size=3, padding=1, groups=2)
        self.conv2 = nn.Conv2d(6, 6, kernel_size=1, groups=3)

    def forward(self, x):
        return self.conv2(self.conv1(x))


# A small MobileNet: a strided stem conv, depthwise-separable blocks
# (depthwise 3x3 + BN + ReLU, pointwise 1x1 + BN + ReLU), one inverted
# residual block with a skip connection (MobileNetV2), then an average
# pool over the whole map and a classifier. ReLU stands in for ReLU6,
# which exports as Clip. TorchScript folds every BN into its conv.
class MobileNetLite(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        def conv_bn(c_in, c_out, k, stride, groups=1):
            return [nn.Conv2d(c_in, c_out, k, stride, k // 2, groups=groups, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]

        def separable(c_in, c_out, stride):
            return conv_bn(c_in, c_in, 3, stride, groups=c_in) + conv_bn(c_in, c_out, 1, 1)

        self.stem = nn.Sequential(*conv_bn(3, 8, 3, 2))
        self.blocks = nn.Sequential(*separable(8, 16, 1), *separable(16, 24, 2))
        # Inverted residual: expand 1x1, depthwise 3x3, linear project 1x1.
        self.expand = nn.Sequential(*conv_bn(24, 48, 1, 1), *conv_bn(48, 48, 3, 1, groups=48))
        self.project = nn.Sequential(nn.Conv2d(48, 24, 1, bias=False), nn.BatchNorm2d(24))
        self.head = nn.Sequential(*separable(24, 32, 2))
        self.pool = nn.AvgPool2d(4)
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(32, num_classes)
        _randomize_batch_norms(self)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = x + self.project(self.expand(x))
        x = self.head(x)
        return self.classifier(self.flatten(self.pool(x)))


# BatchNorm1d after a Linear: TorchScript leaves a BatchNormalization node
# (it only folds BN into convs), which the exporter folds into the dense
# layer; the ReLU after it is then fused too.
class DenseBatchNormModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(10, 16)
        self.bn = nn.BatchNorm1d(16)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(16, 4)
        _randomize_batch_norms(self)

    def forward(self, x):
        return self.linear2(self.relu(self.bn(self.linear1(x))))


# BatchNorms with nothing to fold into: one right on the model input, one
# after a max pool. Both stay as batch_norm nodes.
class UnfoldedBatchNormModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn_in = nn.BatchNorm2d(3)
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.bn_pool = nn.BatchNorm2d(4)
        _randomize_batch_norms(self)

    def forward(self, x):
        return self.bn_pool(self.pool(self.conv(self.bn_in(x))))
