"""Camera-Z depth input shared by video and dense mapping."""
from math import isfinite

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def load_depth(path, depth_scale=1.0):
    if path.suffix.lower() == '.npy':
        depth = torch.from_numpy(np.load(path, allow_pickle=False))
    elif path.suffix.lower() == '.pt':
        depth = torch.load(path, weights_only=True, map_location='cpu')
    else:
        with Image.open(path) as image:
            depth = torch.from_numpy(np.array(image))
    if not isinstance(depth, torch.Tensor) or depth.ndim != 2:
        raise ValueError(f'{path} must contain a single H×W camera-Z depth map')
    depth = depth.double()
    if depth_scale != 1.0:
        if not isfinite(depth_scale) or depth_scale <= 0:
            raise ValueError('depth_scale must be positive and finite')
        depth = depth * depth_scale
    return depth


def smooth_depth(depth, max_relative_depth_range=.10):
    """Reject invalid samples and local depth steps before sampling depth."""
    valid = depth.isfinite() & (depth > 0)
    if max_relative_depth_range is None:
        return valid
    z = depth.masked_fill(~valid, 0.)[:, None]
    high = F.max_pool2d(z, 3, 1, 1)
    low = -F.max_pool2d(-z, 3, 1, 1)
    mean = F.avg_pool2d(z, 3, 1, 1, count_include_pad=False)
    return ((low > 0) & (high - low < max_relative_depth_range * mean))[:, 0]
