import numbers

import torch
import torch.nn as nn
from mmcv.cnn import NORM_LAYERS


@NORM_LAYERS.register_module(name='DyT')
class DyT(nn.Module):
    """Dynamic Tanh (DyT) normalization replacement.

    This module is intended as a lightweight alternative to LayerNorm:

        y = tanh(alpha * x) * weight + bias

    It removes mean/variance reduction while preserving learnable affine
    parameters with LayerNorm-compatible names (`weight`, `bias`).
    """

    def __init__(self,
                 normalized_shape,
                 eps=1e-6,
                 elementwise_affine=True,
                 alpha_init=0.5,
                 per_channel_alpha=True):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.per_channel_alpha = per_channel_alpha

        alpha_shape = self.normalized_shape if per_channel_alpha else (1,)
        self.alpha = nn.Parameter(torch.full(alpha_shape, float(alpha_init)))

        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))
            self.bias = nn.Parameter(torch.zeros(self.normalized_shape))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x):
        x = torch.tanh(x * self.alpha)
        if self.elementwise_affine:
            x = x * self.weight + self.bias
        return x

    def extra_repr(self):
        return (f'normalized_shape={self.normalized_shape}, eps={self.eps}, '
                f'elementwise_affine={self.elementwise_affine}, '
                f'per_channel_alpha={self.per_channel_alpha}')
