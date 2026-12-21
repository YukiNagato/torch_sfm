"""Track admission and density-balanced seeds on the refinement grid.

Locations use the TorchSfM pixel convention: the first pixel center is (.5, .5).
History and salient detections stay on CPU. Dense sampling runs on the flow device.
"""
from math import sqrt

import numpy as np
import torch
import torch.nn.functional as F


def _normalized(xy, shape):
    return (xy - .5) / (xy.new_tensor(shape[::-1]) - 1).clamp_min(1) * 2 - 1


def _density(xy, sigma, *, neighbors=None, blind=0.):
    """Gaussian KDE with a blind spot for nearby duplicates. Bound scratch memory."""
    reference = xy if neighbors is None else neighbors
    density = xy.new_empty(len(xy))
    for start in range(0, len(xy), 1024):
        distance = torch.cdist(xy[start:start+1024], reference)
        duplicate = (distance > 1e-7) & (distance < blind) if blind else None
        weights = distance.square_().div_(-2 * sigma**2).exp_()
        if duplicate is not None:
            weights[duplicate] = 0
        density[start:start+len(weights)] = weights.sum(1)
    return density


def _balanced(xy, occupied, shape, cfg, count, generator, *, salient):
    if not count:
        return torch.empty(0, dtype=torch.long)
    # ALIKED uses a larger neighborhood when the remaining budget is small.
    scale = min(3., max(1., sqrt(2000 / count))) if salient else 1.
    sigma = .1 * scale if salient else cfg.sampling_density_std * sqrt(1500 / cfg.max_keypoints)
    dtype = torch.float64 if salient else torch.float32
    if salient:
        query = _normalized(xy.to(dtype), shape)
    else:
        # Draw on the same normalized grid as the dense matcher.
        h, w = shape
        x, y = xy.long().T
        query = torch.stack([torch.linspace(-1, 1, w, device=xy.device)[x],
                             torch.linspace(-1, 1, h, device=xy.device)[y]], -1)
    density = _density(query, sigma, blind=2 * cfg.nms_radius / max(shape))
    if len(occupied):
        density += _density(query, sigma, neighbors=_normalized(occupied.to(dtype), shape))
    probability = (1 / (1 + density)) ** scale
    # Suppress isolated predictions unsupported by neighboring features.
    probability[density < (2. if salient else max(1., len(xy) / 2000))] = 1e-7
    return torch.multinomial(probability, count, generator=generator)


def separated(xy, occupied, radius):
    if not len(occupied) or not len(xy):
        return torch.ones(len(xy), dtype=torch.bool)
    from scipy.spatial import cKDTree
    distance = cKDTree(occupied.numpy()).query(xy.numpy())[0]
    return torch.from_numpy(distance > radius)


def greedy_nms(xy, priority, radius):
    """Keep long tracks first, without letting suppressed points veto other tracks."""
    from scipy.spatial import cKDTree
    order = np.argsort(-priority.numpy())
    tree = cKDTree(xy[order].numpy())
    keep = np.ones(len(xy), dtype=bool)
    for i, neighbors in enumerate(tree.query_ball_tree(tree, radius)):
        if keep[i]:
            for j in neighbors:
                if j > i:
                    keep[j] = False
    return torch.from_numpy(order[keep].copy()).sort().values


def temporal_filter(rows, target, history, cfg):
    """Intersect the epipolar inliers from every available older source."""
    if len(rows) < cfg.tvg_min_inliers or not history:
        return rows
    import poselib

    options = {'min_iterations': cfg.tvg_min_iterations, 'max_iterations': cfg.tvg_max_iterations,
               'max_epipolar_error': cfg.tvg_max_epipolar_error}
    for previous, _ in reversed(history):
        if len(rows) < cfg.tvg_min_inliers:
            break
        source = previous[rows]
        known = (source >= 0).all(1)
        if int(known.sum()) < cfg.tvg_min_inliers:
            continue
        _, info = poselib.estimate_fundamental(
            source[known].double().numpy(), target[rows[known]].double().numpy(),
            options, {'max_iterations': 0})
        keep = ~known
        keep[known] = torch.as_tensor(info['inliers'], dtype=torch.bool)
        rows = rows[keep]
    return rows


def continuing_tracks(xy, age, target, confidence, history, shape, cfg, rng):
    if not len(xy):
        return torch.empty(0, dtype=torch.long)
    rows = greedy_nms(xy, age, cfg.nms_radius)
    rows = rows[confidence[rows] > cfg.min_confidence]
    rows = temporal_filter(rows, target, history, cfg)
    if cfg.density_thin_k and len(rows):
        density = _density(_normalized(target[rows].double() + .5, shape),
                           cfg.density_thin_std * sqrt(1500 / cfg.max_keypoints))
        probability = torch.exp(-cfg.density_thin_k * (density - 1))
        rows = rows[torch.from_numpy(rng.rand(len(rows))) < probability]
    return rows


def dense_seeds(confidence, occupied, cfg, generator):
    """Draw four times the budget by confidence, then resample by inverse density."""
    room = cfg.max_keypoints - len(occupied)
    if room <= 0:
        return occupied[:0].cpu()
    h, w = confidence.shape
    occupied = occupied.to(confidence.device)
    weights = confidence.masked_fill(~(confidence > cfg.min_confidence), 0)
    weights[[0, -1]] = 0
    weights[:, [0, -1]] = 0
    if len(occupied):
        x, y = (occupied - .5).round().long().T
        grid = torch.zeros_like(weights)
        grid[y.clamp(0, h-1), x.clamp(0, w-1)] = 1
        radius = round(cfg.nms_radius)
        weights[F.max_pool2d(grid[None], 2*radius+1, 1, radius)[0] > 0] = 0
    count = min(4 * cfg.max_keypoints, int(weights.count_nonzero()))
    if not count:
        return occupied[:0].cpu()
    indices = torch.multinomial(weights.flatten(), count, generator=generator)
    candidates = torch.stack([indices % w, indices // w], -1).float() + .5
    choice = _balanced(candidates, occupied, (h, w), cfg, min(count, room), generator, salient=False)
    order = weights.flatten()[indices[choice]].argsort(descending=True)
    samples = candidates[choice[order]]
    # Dense NMS compares each point with all higher-scoring samples.
    close = torch.cdist(samples - .5, samples - .5) < cfg.nms_radius
    return samples[~close.triu_(1).any(0)].cpu()


def new_seeds(detections, occupied, confidence, cfg, generator, index):
    h, w = confidence.shape
    x, y = detections.long().T
    valid = separated(detections, occupied, cfg.nms_radius)
    valid &= confidence[y.clamp(0, h-1), x.clamp(0, w-1)].cpu() > cfg.min_confidence
    pool = torch.where(valid)[0]
    count = min(len(pool), (cfg.max_keypoints - len(occupied)) // 2)
    # Independent random streams keep GPU sampling independent of CPU draws.
    cpu = generator if confidence.device.type == 'cpu' else torch.Generator()
    if count:
        cpu.manual_seed(42 + index)
        generator.manual_seed(42 + index)
    chosen = _balanced(detections[pool], occupied, (h, w), cfg, count, cpu, salient=True)
    used = torch.zeros(len(detections), dtype=torch.bool)
    used[pool[chosen]] = True
    salient = detections[used]
    dense = dense_seeds(confidence, torch.cat([occupied, salient]), cfg, generator)
    return torch.cat([salient, dense]), detections[~used]
