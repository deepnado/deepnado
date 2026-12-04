"""
Derived from file at https://github.com/mit-ll/tornet/blob/main/tornet/models/torch/cnn_baseline.py
"""

import math
from typing import Dict, List, Tuple, Any
import numpy as np

import torch
from torch import nn

from deepnado.models.coordconv import CoordConv2D
from deepnado.common.constants import CHANNEL_MIN_MAX, ALL_VARIABLES


class TornadoLikelihood(nn.Module):
    """
    Produces 2D tornado likelihood field
    """

    def __init__(
        self,
        shape: Tuple[int] = (2, 120, 240),  # (tilt, az, rng): channels first
        c_shape: Tuple[int] = (2, 120, 240),  # (coord channels, az, rng)
        input_variables: List[str] = ALL_VARIABLES,
        start_filters: int = 48,
        background_flag: float = -3.0,
        include_range_folded: bool = True,
        drop_rate: float = 0.1,
    ):
        super(TornadoLikelihood, self).__init__()
        self.input_shape = shape
        self.n_sweeps = shape[0]
        self.c_shape = c_shape
        self.input_variables = input_variables
        self.start_filters = start_filters
        self.background_flag = background_flag
        self.include_range_folded = include_range_folded

        # Set up normalizers
        self.input_norm_layers = {}
        for v in input_variables:
            min_max = np.array(CHANNEL_MIN_MAX[v])  # [2,]
            scale = 1 / (min_max[1] - min_max[0])
            offset = min_max[0]
            self.input_norm_layers[v] = NormalizeVariable(scale, offset)

        # Processing blocks
        in_channels = (len(input_variables) + int(self.include_range_folded)) * self.n_sweeps
        in_coords = self.c_shape[0]
        self.blk1 = VggBlock(
            in_channels, in_coords, start_filters, kernel_size=3, n_convs=2, drop_rate=drop_rate
        )  # (60,120)
        self.blk2 = VggBlock(
            start_filters,
            in_coords,
            2 * start_filters,
            kernel_size=3,
            n_convs=2,
            drop_rate=drop_rate,
        )  # (30,60)
        self.blk3 = VggBlock(
            2 * start_filters,
            in_coords,
            4 * start_filters,
            kernel_size=3,
            n_convs=3,
            drop_rate=drop_rate,
        )  # (15,30)
        self.blk4 = VggBlock(
            4 * start_filters,
            in_coords,
            8 * start_filters,
            kernel_size=3,
            n_convs=3,
            drop_rate=drop_rate,
        )  # (7,15)

        self.head = nn.Sequential(
            nn.Conv2d(in_channels=8 * start_filters, out_channels=512, kernel_size=(1, 1)),
            nn.ReLU(),
            nn.Conv2d(in_channels=512, out_channels=256, kernel_size=(1, 1)),
            nn.ReLU(),
        )
        self.conv_out = nn.Conv2d(in_channels=256, out_channels=1, kernel_size=(1, 1))

    def _normalize_inputs(self, data):
        normed_data = {}
        for v in self.input_variables:
            normed_data[v] = self.input_norm_layers[v](data[v])
        return normed_data

    def stack_inputs(self, data: Dict[str, Any]) -> torch.Tensor:
        """
        Normalizes the radar variables, replaces NaN with the background flag and concatenates
        them (and the range-folded mask) along the channel axis. Each input is [..., tilt, az, rng]
        (e.g. [batch, tilt, az, rng], or [batch, time, tilt, az, rng] for several frames), and the
        result is [..., channels, az, rng] with channels = tilt * (variables + mask).
        """
        x = self._normalize_inputs({v: data[v] for v in self.input_variables})
        x = torch.cat([x[v] for v in self.input_variables], dim=-3)
        x = torch.where(torch.isnan(x), self.background_flag, x)
        if self.include_range_folded:
            x = torch.cat((x, data["range_folded_mask"]), dim=-3)
        return x

    @property
    def blocks(self):
        return (self.blk1, self.blk2, self.blk3, self.blk4)

    def encode(self, x, c, upto_block: int = 4):
        """Runs blocks 1..upto_block on image x [batch, channels, az, rng] and coordinates c."""
        for blk in self.blocks[:upto_block]:
            x, c = blk((x, c))
        return x, c

    def decode(self, x, c, from_block: int = 5):
        """Runs blocks from_block..4, then the head: returns the [batch, 1, h, w] likelihood map."""
        for blk in self.blocks[from_block - 1 :]:
            x, c = blk((x, c))
        x = self.head(x)
        return self.conv_out(x)  # single-channel heatmap for the likelihood field

    def forward(self, data: Dict[str, Any]):
        """
        Assumes data contains radar variables on [batch,tilt,az,rng]
        and coordinate tensor
        """
        x = self.stack_inputs(data)  # [batch, tilt*(len(input_variables)+1), az, rng]
        x, c = self.encode(x, data["coordinates"])
        return self.decode(x, c)


class NormalizeVariable(nn.Module):
    """
    Normalize input tensor as (X-offset)*scale
    """

    def __init__(self, scale, offset):
        super(NormalizeVariable, self).__init__()
        self.register_buffer("scale", torch.tensor(scale))
        self.register_buffer("offset", torch.tensor(offset))

    def forward(self, x):
        return (x - self.offset) * self.scale


def maxpool2d_same(x, kernel_size, stride=1, dilation=1):
    # TF-style "same" padding: output size is ceil(input / stride), so the padding must be
    # computed from the output size (computing it from the input size made stride-2 pooling
    # pad by the full input and never downsample).
    out_h = math.ceil(x.size(2) / stride)
    out_w = math.ceil(x.size(3) / stride)
    pad_h = max((out_h - 1) * stride + (kernel_size - 1) * dilation + 1 - x.size(2), 0)
    pad_w = max((out_w - 1) * stride + (kernel_size - 1) * dilation + 1 - x.size(3), 0)
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    # Apply padding and pooling
    x = torch.nn.functional.pad(x, (pad_left, pad_right, pad_top, pad_bottom))
    return nn.functional.max_pool2d(x, kernel_size, stride, dilation=dilation)


class VggBlock(nn.Module):
    """
    Processing block based on VGG19, with coord conv layers
    """

    def __init__(
        self,
        input_image_channels,
        input_coordinate_channels,
        n_output_channels,
        kernel_size=3,
        n_convs=3,
        drop_rate=0.1,
    ):
        super(VggBlock, self).__init__()
        self.input_image_channels = input_image_channels
        self.input_coordinate_channels = input_coordinate_channels
        self.n_output_channels = n_output_channels
        self.kernel_size = kernel_size
        self.n_convs = n_convs
        self.drop_rate = drop_rate

        self.steps = []
        for k in range(n_convs):
            if k == 0:
                in_channels = input_image_channels
            else:
                in_channels = n_output_channels
            self.steps.append(
                CoordConv2D(
                    in_image_channels=in_channels,
                    in_coord_channels=input_coordinate_channels,
                    out_channels=n_output_channels,
                    kernel_size=kernel_size,
                    padding="same",
                    activation="relu",
                )
            )
        self.conv_block = nn.Sequential(*self.steps)
        # self.mx=nn.MaxPool2d(2, stride=2)
        # self.mc=nn.MaxPool2d(2, stride=2)
        if drop_rate > 0:
            self.drop = nn.Dropout(p=drop_rate)
        else:
            self.drop = None

    def forward(self, inputs):
        x, c = inputs
        x, c = self.conv_block((x, c))
        # x=self.mx(x)
        # c=self.mc(c)
        x = maxpool2d_same(x, kernel_size=2, stride=2)
        c = maxpool2d_same(c, kernel_size=2, stride=2)
        if self.drop:
            x = self.drop(x)
        return x, c
