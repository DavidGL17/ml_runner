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
