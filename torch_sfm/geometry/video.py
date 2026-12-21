"""Depth-aided global positioning and bundle adjustment for an ordered sequence."""
import math
from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F
import torchls as tls

from ..core.storage import ObservationIndex
from .averaging import build_tracks
from .bundle_adjustment import (
    BundleAdjustmentResult,
    _pose_reprojection_residual,
    _PoseVar,
)
from .dense_ba import CauchyLoss
from .video_ba import AnnealedBAConfig, VideoRefiner, solve_video_problem


@dataclass
class VideoBAConfig:
    positioning_iterations: int = 20  # per pass, rotations fixed
    max_iterations: int = 30  # per BA round
    thresholds_px: tuple[float, ...] = (12., 4.)
    depth_sigma: float = .15  # relative depth uncertainty
    scale_sigma: float = .05  # prior on each log depth multiplier
    motion_sigma: float = .05  # world units per input frame, zero disables
    loop_weight: float = .25
    cost_tolerance: float = 1e-5
    pcg_iterations: int = 100
    annealing: AnnealedBAConfig = field(default_factory=AnnealedBAConfig)

    def __post_init__(self):
        if min(self.positioning_iterations, self.max_iterations, self.pcg_iterations) < 1:
            raise ValueError('Iteration budgets must be positive')
        if not self.thresholds_px or not all(math.isfinite(x) and x > 0 for x in
                (*self.thresholds_px, self.depth_sigma, self.scale_sigma, self.cost_tolerance)):
            raise ValueError('Expected positive finite thresholds, depth uncertainties and tolerance')
        if not 0 <= self.loop_weight <= 1 or not math.isfinite(self.motion_sigma) or self.motion_sigma < 0:
            raise ValueError('Invalid loop weight or motion uncertainty')


def _split_edges(rotations, temporal, loop_masks=None):
    """Split verified edges without assigning a whole mixed pair to either source."""
    edges, loops = {}, []
    for pair, edge in rotations.edges.items():
        matches = edge.matches
        if loop_masks is None:
            if pair in temporal:
                edges[pair] = edge
            else:
                loops.append((pair, matches))
            continue
        mask = loop_masks.get(pair)
        if mask is None:
            edges[pair] = edge
            continue
        loop = replace(matches, indices=matches.indices[mask], scores=matches.scores[mask])
        loops.append((pair, loop))
        if len(loop.indices) < len(matches.indices):
            sequential = replace(matches, indices=matches.indices[~mask], scores=matches.scores[~mask])
            edges[pair] = replace(edge, matches=sequential)
    return edges, loops


def video_tracks(frames, rotations, temporal):
    """Connect only verified temporal edges. Each propagated ID is unique within a frame."""
    return _video_tracks(frames, rotations, *_split_edges(rotations, temporal))


def _video_tracks(frames, rotations, edges, loops):
    active = torch.where(rotations.registered)[0].tolist()
    device = rotations.rotations.device
    views = [replace(f, keypoints_2d=f.keypoints_2d.to(device)) for f in frames]
    tracks = build_tracks(edges, active, min_views=2, frames=views, strategy='colmap')
    if not len(tracks):
        raise ValueError('No verified sequential tracks in the rotation component')
    if not loops:
        return tracks, torch.zeros(len(tracks), dtype=torch.bool, device=device)

    # A match between two tracks adds a cross-observation to each. Neither
    # track changes ownership of the other endpoint in the exported model.
    index = ObservationIndex.from_frames(views)
    offsets = tracks.new_tensor(index.frame_offsets)
    owner = tracks.new_full((len(index.xy),), -1)
    owner[offsets[tracks[:, 1]] + tracks[:, 2]] = tracks[:, 0]
    pairs = tracks.new_tensor([pair for pair, _ in loops])
    counts = tracks.new_tensor([len(m.indices) for _, m in loops])
    matches = torch.cat([m.indices for _, m in loops]).to(device)
    endpoints = matches + offsets[pairs].repeat_interleave(counts, dim=0, output_size=len(matches))
    scores = torch.cat([m.scores for _, m in loops]).to(device).repeat(2)
    a, b = endpoints.T
    source, target = torch.cat((a, b)), torch.cat((b, a))
    extra = torch.stack((owner[source], index.frame_id[target], index.feature_id[target]), 1)
    # Sequential observations take priority, then the most confident loop per (track, view).
    order = scores.argsort(descending=True, stable=True)
    extra = extra[order]
    rows = torch.cat((tracks, extra[extra[:, 0] >= 0]))
    keys = rows[:, 0] * len(frames) + rows[:, 1]
    order = keys.argsort(stable=True)
    first = torch.ones_like(keys, dtype=torch.bool)
    first[order[1:]] = keys[order[1:]] != keys[order[:-1]]
    loop = torch.arange(len(rows), device=device) >= len(tracks)
    return rows[first], loop[first]


def _ray_error(pose, point, ray, distance):
    offset = pose[:3] @ (point - pose[3])
    return (offset - ray * (ray @ offset)) / distance


def _bearing_error(pose, point, ray):
    return F.normalize(pose[:3] @ (point - pose[3]), dim=0) - ray


def _relative_depth(pose, point, log_scale, depth):
    return ((pose[2] @ (point - pose[3])) / depth - log_scale.exp())


def _log_depth(pose, point, log_scale, depth):
    z = pose[2] @ (point - pose[3])
    return (z.clamp_min(1e-8) / depth).log() - log_scale


def _velocity_change(a, b, c, dt):
    return (c[3] - b[3]) / dt[1] - (b[3] - a[3]) / dt[0]


def _scale_prior(log_scale):
    return log_scale


def _solve(poses, points, scales, observations, loop, pixels, depths, intrinsics, times, cfg,
           *, stage, threshold=None):
    """Start with linear point-to-ray distances, then bearings, then pixel residuals."""
    p, i, _ = observations.T
    nodes = i.unique()
    poses = poses.clone()
    poses[:, 4:] = 0
    poses[nodes[1:], 5] = 1
    if stage == 'ba':
        poses[nodes[1:], 4] = 1
    problem = tls.Problem({'poses': poses, 'points': points, 'scales': scales}, manifolds={'poses': _PoseVar})
    weights = torch.where(loop, points.new_tensor(cfg.loop_weight), points.new_tensor(1.))
    camera, point = ('poses', i), ('points', p)
    k = intrinsics[i]
    valid = depths.isfinite() & (depths > 0)
    if not valid.any():
        raise ValueError('No valid depth on verified tracks')
    if stage == 'ba':
        calibrated = torch.cat((k[:, :2].log(), k[:, 2:]), dim=-1)
        problem.add_residual(_pose_reprojection_residual, camera, point, calibrated[:, None], pixels,
                             weights=weights, loss=CauchyLoss(threshold / 2))
    else:
        rays = F.normalize(F.pad((pixels - k[:, 2:]) / k[:, :2], (0, 1), value=1.), dim=-1)
        if stage == 'linear':
            distance = torch.where(valid, depths, depths[valid].median()) / rays[:, 2]
            problem.add_residual(_ray_error, camera, point, rays, distance[:, None],
                                 weights=weights / .02**2, loss=tls.HuberLoss(.05))
        else:
            problem.add_residual(_bearing_error, camera, point, rays,
                                 weights=weights / .01**2, loss=tls.HuberLoss(.02))
    problem.add_residual(_relative_depth if stage == 'linear' else _log_depth,
                         ('poses', i[valid]), ('points', p[valid]), ('scales', i[valid]),
                         depths[valid, None], weights=weights[valid] / cfg.depth_sigma**2,
                         loss=tls.HuberLoss(cfg.depth_sigma) if stage == 'linear' else CauchyLoss(cfg.depth_sigma))
    problem.add_residual(_scale_prior, ('scales', nodes), weights=cfg.scale_sigma**-2)
    if cfg.motion_sigma and len(nodes) >= 3:
        # Never penalize acceleration across a missing keyframe or a cut in the trajectory.
        left = nodes[:-2][nodes[2:] - nodes[:-2] == 2]
        if len(left):
            dt = times.diff().unfold(0, 2, 1)[left]
            problem.add_residual(_velocity_change, ('poses', left), ('poses', left + 1),
                                 ('poses', left + 2), dt, weights=cfg.motion_sigma**-2,
                                 loss=tls.HuberLoss(cfg.motion_sigma))
    steps = cfg.max_iterations if stage == 'ba' else cfg.positioning_iterations
    solution, summary = solve_video_problem(problem, cfg, steps=steps, tolerance=cfg.cost_tolerance, stage=stage)
    return solution['poses'], solution['points'], solution['scales'], summary


@torch.no_grad()
def optimize_video(frames, rotations, temporal, intrinsics, depth_samples, cfg, *, loop_masks=None):
    """All image indices here are local to the selected keyframes."""
    sequential, loops = _split_edges(rotations, temporal, loop_masks)
    if not cfg.loop_weight:
        # Retriangulation must not reintroduce disabled loop matches.
        rotations = replace(rotations, edges=sequential)
        loops = []
    obs, loop = _video_tracks(frames, rotations, sequential, loops)
    times = intrinsics.new_tensor([frame.frame_idx for frame in frames])
    if not (times.diff() > 0).all():
        raise ValueError('Expected strictly increasing source frame indices')
    offsets = obs.new_tensor([0] + [len(f.keypoints_2d) for f in frames]).cumsum(0)
    flat = offsets[obs[:, 1]] + obs[:, 2]
    pixels = torch.cat([f.keypoints_2d for f in frames]).to(intrinsics)[flat]
    depths = torch.cat(depth_samples).to(intrinsics)[flat]
    poses = intrinsics.new_zeros(len(frames), 6, 3)
    poses[:, :3] = rotations.rotations.to(intrinsics)
    scales = intrinsics.new_zeros(len(frames), 1)
    points = intrinsics.new_zeros(int(obs[:, 0].max()) + 1, 3)
    summaries = []
    stages = [('linear', None), ('bearing', None)]
    if not cfg.annealing.enabled:
        stages.extend(('ba', t) for t in cfg.thresholds_px)
    for stage, threshold in stages:
        poses, points, scales, summary = _solve(poses, points, scales, obs, loop, pixels, depths,
                                               intrinsics, times, cfg, stage=stage, threshold=threshold)
        summaries.append(summary)
        if stage == 'linear' and cfg.annealing.enabled:
            first_centers = poses[:, 3].clone()
        p, i, _ = obs.T
        local = (poses[i, :3] @ (points[p] - poses[i, 3])[..., None]).squeeze(-1)
        errors = (intrinsics[i, :2] * local[:, :2] / local[:, 2:] + intrinsics[i, 2:] - pixels).norm(dim=-1)
        keep = (local[:, 2] > 1e-8) & errors.isfinite()
        if threshold is not None:
            keep &= errors <= threshold
        # A loop match may reference a feature already owned by another point.
        # It is an optimization constraint only, never a second COLMAP observation.
        if len(summaries) == len(stages):
            keep &= ~loop
        counts = torch.bincount(p[keep & ~loop], minlength=len(points))
        keep &= counts[p] >= 2
        if not keep.any():
            raise ValueError(f'No sequential tracks survived {stage} filtering')
        obs, loop, pixels, depths, errors = (x[keep] for x in (obs, loop, pixels, depths, errors))
        points = points[counts >= 2]
        obs[:, 0] = (counts >= 2).long().cumsum(0)[obs[:, 0]] - 1
    if cfg.annealing.enabled:
        refiner = VideoRefiner(frames, rotations, intrinsics, depth_samples, first_centers, cfg)
        poses, points, scales, obs, errors = refiner.run(poses, points, obs)
        summaries.extend(refiner.summaries)
    registered = torch.zeros_like(rotations.registered)
    registered[obs[:, 1]] = True
    poses[~registered] = torch.nan
    result = BundleAdjustmentResult(poses[:, :3], poses[:, 3], points, obs, registered, intrinsics,
                                    errors, summaries=summaries)
    return result, scales[:, 0].exp().masked_fill(~registered, torch.nan)
