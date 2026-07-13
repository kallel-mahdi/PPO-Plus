"""Helpers with identical contracts across the PyTorch paper baselines."""

from __future__ import annotations

import numpy as np
import torch.nn as nn


def layer_init(
    layer: nn.Module,
    std: float = np.sqrt(2),
    bias_const: float = 0.0,
) -> nn.Module:
    """Initialize a linear layer with the shared baseline convention."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer
