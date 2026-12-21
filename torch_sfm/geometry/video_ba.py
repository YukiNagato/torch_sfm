"""VidMap-style refinement of a calibrated keyframe sequence after global positioning."""
import math
from dataclasses import dataclass, replace

import torch
import torchls as tls

from .averaging import _check_solution
from .bundle_adjustment import _compact, _pose_reprojection_residual, _PoseVar
from .dense_ba import CauchyLoss
from .track_angles import triangulation_mask
from .triangulation import TriangulationConfig
from .triangulation_tensor import TensorTriangulator


@dataclass
class AnnealedBAConfig:
    """Optional calibrated VidMap schedule. Round counts are upper limits."""

    enabled: bool = False
    normal_rounds: int = 3
    annealed_rounds: int = 3
    refine_points: bool = True
    max_iterations: int = 50
    cost_tolerance: float = 1e-6
    depth_sigma: float = .05
    motion_weight: float = 42.
    point_budget: int = 1500  # normalizes the motion prior, does not cap observations

    def __post_init__(self):
        if min(self.normal_rounds, self.annealed_rounds, self.max_iterations, self.point_budget) < 1:
            raise ValueError('Annealed BA requires positive round, iteration and point budgets')
        if not all(math.isfinite(x) and x > 0 for x in (self.depth_sigma, self.cost_tolerance)):
            raise ValueError('Annealed BA requires positive finite depth sigma and cost tolerance')
        if not math.isfinite(self.motion_weight) or self.motion_weight < 0:
            raise ValueError('Motion weight must be nonnegative and finite')


@dataclass(frozen=True)
class _SoftL1(tls.Loss):
    scale: float

    def value(self, squared_norm):
        return 2 * squared_norm / ((1 + squared_norm / self.scale**2).sqrt() + 1)

    def evaluate(self, squared_norm):
        first = (1 + squared_norm / self.scale**2).rsqrt()
        return self.value(squared_norm), first, -.5 * first**3 / self.scale**2

    def _linearize(self, residual, blocks, squared_norm, evaluation):
        weight = evaluation[1].sqrt().to(residual.dtype)
        return residual * weight[:, None], tuple(block * weight[:, None, None] for block in blocks)


def solve_video_problem(problem, cfg, *, steps, tolerance, stage):
    backend = 'warp' if problem.parameters['points'].is_cuda else 'torch'
    solution, summary = problem.solve(
        linear_solver='conjugate_gradient', jacobi_scaling=True, return_summary=True,
        conjugate_gradient=tls.ConjugateGradientConfig(backend=backend, normal_matvec=backend,
                                                       max_iterations=cfg.pcg_iterations, rtol=1e-4),
        trust_region=tls.TrustRegionConfig(strategy='adaptive', damping_mode='diagonal', lambda_initial=1e-4),
        termination=tls.TerminationConfig(max_iterations=steps, cost_tolerance=tolerance))
    _check_solution(summary, 'Video ' + stage)
    return solution, summary


def _depth_error(pose, point, log_scale, depth):
    z = pose[2] @ (point - pose[3])
    return torch.where(z > 0, z.clamp_min(1e-12).log() - depth.log() - log_scale, 0.)


def _scale_prior(log_scale):
    return log_scale


def _acceleration(a, b, c, dead_zone):
    delta = (a[3] - 2 * b[3] + c[3])
    return delta * (1 - dead_zone / delta.norm().clamp_min(1e-12)).clamp_min(0) / 3


def _motion_scales(centers):
    """Freeze the median of the six outer steps of each nine-keyframe window."""
    scales = centers.new_zeros(len(centers))
    if len(centers) >= 9:
        steps = centers.diff(dim=0).norm(dim=-1).unfold(0, 8, 1)
        outer = torch.cat((steps[:, :3], steps[:, -3:]), 1)
        scales[4:-4] = outer.sort(dim=1).values[:, 2:4].mean(1).nan_to_num()
    return scales


def _median(values):
    ordered = values.sort().values
    return (ordered[(len(ordered) - 1) // 2] + ordered[len(ordered) // 2]) * .5


def _log_scales(images, residuals, previous):
    """Segmented median of log(projected Z / sampled Z), keeping empty frames unchanged."""
    order = residuals.argsort()
    order = order[images[order].argsort(stable=True)]
    counts = torch.bincount(images, minlength=len(previous))
    end = counts.cumsum(0)
    active = counts > 0
    scales = previous.clone()
    middle = end[active] - 1 - counts[active] // 2
    other = end[active] - (counts[active] + 1) // 2
    scales[active, 0] = .5 * (residuals[order[middle]] + residuals[order[other]])
    return scales


def _mad_multiplier(log_errors, sigma):
    if not len(log_errors):
        return 1.
    errors = log_errors / sigma
    return max(.1, 1.4826 * float(_median((errors - _median(errors)).abs())))


class VideoRefiner:
    """Own the observation graph and refresh the active tracks before each BA solve."""

    def __init__(self, frames, rotations, intrinsics, depth_samples, first_centers, cfg):
        self.cfg = cfg
        self.options = cfg.annealing
        self.k = intrinsics
        self.depth = torch.cat(depth_samples).to(intrinsics)
        views = [replace(f, keypoints_2d=f.keypoints_2d.to(intrinsics)) for f in frames]
        self.tri = TensorTriangulator(views, rotations.edges, rotations.registered, TriangulationConfig(
            implementation='tensor', min_angle=.001, ignore_two_view_tracks=False,
            create_max_angle_error=3., re_max_angle_error=3., re_min_ratio=1.))
        self.offsets = torch.tensor(self.tri.storage.frame_offsets, device=intrinsics.device)
        # Temporal priors require both consecutive edges to survive verification.
        edges = rotations.edges
        self.connected = torch.tensor(
            [(i - 1, i) in edges and (i, i + 1) in edges for i in range(len(views))],
            device=intrinsics.device, dtype=torch.bool)
        self.motion = _motion_scales(first_centers)
        self.scales = intrinsics.new_zeros(len(views), 1)
        self.summaries = []

    def _measure(self):
        p, i, j = self.obs.T
        flat = self.offsets[i] + j
        pixels = self.tri.storage.xy[flat].to(self.k)
        local = (self.poses[i, :3] @ (self.points[p] - self.poses[i, 3])[..., None]).squeeze(-1)
        return pixels, local, self.depth[flat]

    def _errors(self):
        pixels, local, _ = self._measure()
        k = self.k[self.obs[:, 1]]
        predicted = k[:, :2] * local[:, :2] / local[:, 2:].clamp_min(1e-12) + k[:, 2:]
        return (predicted - pixels).norm(dim=1).masked_fill(local[:, 2] <= 0, torch.inf)

    def _filter(self, threshold):
        before = len(self.obs)
        self.points, self.obs = _compact(self.points, self.obs, self._errors() <= threshold, 2)
        return before - len(self.obs)

    def _refresh(self, multiplier):
        self._filter(16.)
        tri = self.tri
        stable = triangulation_mask(self.poses[:, 3], self.points, self.obs, tri.config.min_angle)
        if not stable.all():
            self.points, self.obs = _compact(self.points, self.obs, stable[self.obs[:, 0]], 2)
        tri.config = replace(tri.config, create_max_angle_error=3. * multiplier,
                             complete_max_reproj_error=4. * multiplier, merge_max_reproj_error=4. * multiplier)
        tri.update_geometry(self.poses[:, :3], self.poses[:, 3], self.k)
        tri.load(self.points, self.obs)
        tri.retriangulate_all()
        tri.complete_and_merge()
        self.points, self.obs = tri.export()
        if not len(self.obs):
            raise ValueError('No tracks survived video retriangulation')

    def _prepare_depth(self, stage, i, projected, depth):
        """Estimate log scales before gating. The final pass reuses the last MAD."""
        opts = self.options
        annealed = stage in ('anneal', 'final')
        good = depth.isfinite() & (depth > 0) & (projected > 0)
        z = projected[good]
        d = depth[good]
        residual = z.clamp_min(1e-6).log() - d.clamp_min(1e-6).log()
        self.scales = _log_scales(i[good], residual, self.scales)
        if stage == 'anneal':
            self.mad = _mad_multiplier(residual, opts.depth_sigma)
        factor = (.125 if stage == 'final' else .25) * self.mad if annealed else 1.
        cutoff = factor * opts.depth_sigma
        if annealed:
            # VidMap gates raw depths before applying the fixed per-image scale.
            keep = residual.abs() < 2 * cutoff
            if stage == 'final':
                keep &= (z.log().clamp_min(1e-6) - d.log().clamp_min(1e-6)).abs() < 2 * opts.depth_sigma * d
            good[torch.where(good)[0]] = keep
        return good, cutoff

    def _solve(self, stage, *, multiplier=2):
        annealed = stage in ('anneal', 'final')
        fixed = stage == 'points'
        opts = self.options
        self._refresh(multiplier)
        pixels, local, depth = self._measure()
        p, i, _ = self.obs.T
        nodes = i.unique()
        poses = self.poses.clone()
        poses[:, 4:] = 0
        if not fixed:
            poses[nodes[1:], 5] = 1
            if stage != 'translation':
                poses[nodes[1:], 4] = 1

        good, cutoff = self._prepare_depth(stage, i, local[:, 2], depth)
        params = {'points': self.points}
        if not fixed:
            params['poses'] = poses
        variable_scale = not (annealed or fixed) and bool(good.any())
        if variable_scale:
            params['scales'] = self.scales
        problem = tls.Problem(params, manifolds={} if fixed else {'poses': _PoseVar})
        camera = poses[i] if fixed else ('poses', i)
        k = self.k[i]
        calibration = torch.cat((k[:, :2].log(), k[:, 2:]), dim=-1)
        sigma = .5 if annealed else 2.
        problem.add_residual(_pose_reprojection_residual, camera, ('points', p), calibration[:, None], pixels,
                             weights=sigma**-2, loss=_SoftL1(1.5 * sigma))

        if annealed:
            robust = good
        else:
            long_track = torch.bincount(p, minlength=len(self.points)) >= 3
            stable = triangulation_mask(poses[:, 3], self.points, self.obs, 1.)
            robust = good & (long_track & stable)[p]
        weight = (.25 if annealed else 1.) / opts.depth_sigma**2
        for mask, loss in ((robust, CauchyLoss(cutoff)), (good & ~robust, None)):
            if not mask.any():
                continue
            idx = i[mask]
            camera = poses[idx] if fixed else ('poses', idx)
            scale = ('scales', idx) if variable_scale else self.scales[idx]
            problem.add_residual(_depth_error, camera, ('points', p[mask]), scale, depth[mask, None],
                                 weights=weight, loss=loss)
        if variable_scale:
            counts = torch.bincount(i[good], minlength=len(poses))
            idx = torch.where(counts > 0)[0]
            problem.add_residual(_scale_prior, ('scales', idx), weights=counts[idx], loss=_SoftL1(1.))
        if not fixed and opts.motion_weight and len(nodes) > 2:
            mid = nodes[1:-1][nodes[2:] - nodes[:-2] == 2]
            mid = mid[self.connected[mid]]
            if len(mid):
                problem.add_residual(_acceleration, ('poses', mid - 1), ('poses', mid), ('poses', mid + 1),
                                     3 * self.motion[mid], weights=opts.motion_weight * opts.point_budget)
        result, summary = solve_video_problem(problem, self.cfg, steps=opts.max_iterations,
                                              tolerance=opts.cost_tolerance, stage=stage)
        self.summaries.append(summary)
        self.poses = result.get('poses', poses)
        self.points = result['points']
        self.scales = result.get('scales', self.scales)

    @torch.no_grad()
    def run(self, poses, points, observations):
        self.poses, self.points, self.obs = poses, points, observations
        self._solve('translation', multiplier=4)
        remaining = self.options.normal_rounds
        while remaining:
            self._solve('normal', multiplier=4 if remaining == self.options.normal_rounds else 2)
            # Tighten the threshold without re-solving until enough observations change.
            filtered = 0
            while remaining:
                filtered += self._filter(4. * remaining)
                remaining -= 1
                if filtered > .001 * len(self.points):
                    break
        for step in range(self.options.annealed_rounds):
            self._solve('anneal', multiplier=4 if step == 0 else 2)
            if self._filter(8.) < .001 * len(self.points):
                break
        self._solve('final')
        if self.options.refine_points:
            self._solve('points')
        self._filter(4.)
        if not len(self.obs):
            raise ValueError('No tracks survived annealed BA')
        return self.poses, self.points, self.scales, self.obs, self._errors()
