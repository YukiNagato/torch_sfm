"""Dense flow proposals and sparse, identity-preserving video tracks."""
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .base import Matches
from .video import motion_score
from .video_keyframes import point_flow, read_mask, video_image
from .video_sampling import continuing_tracks, greedy_nms, new_seeds, separated


class FlowMatcher:
    """Decode coarse flow with FlexGlue and refine with RoMa v2's convolutional heads."""

    def __init__(self, tracking, config, layers):
        from flexglue import FlexGlue
        from flexglue.refiner import RoMav2Refiner

        kwargs = {} if config.weights is None else {'weights': config.weights}
        self.model = FlexGlue(n_layers=layers, refine=False, **kwargs).eval().cuda()
        self.refiner = RoMav2Refiner().eval().cuda()
        self.options = self.model.resolve_conf({'n_layers': layers, 'min_covisibility': config.min_covisibility,
                                                'early_stop_decay': config.early_stop_decay})
        self.protected = self.model.resolve_conf({'n_layers': layers, 'min_covisibility': 0.,
                                                  'early_stop_decay': None})
        self.shape = (config.feature_resize,) * 2
        self.resolution = tracking.detection_resize
        self.cache = OrderedDict()

    def _features(self, frame, fine):
        key = frame.frame_idx
        if key not in self.cache:
            image = video_image(frame, long_side=self.resolution).cuda()
            size = image.shape[-2:]
            dense = self.model.descriptor({'image': image}, resize=self.shape)['features']
            self.cache[key] = {'image': image, 'features': dense, 'image_size': image.new_tensor([size[::-1]])}
        data = self.cache[key]
        self.cache.move_to_end(key)
        if fine and 'fine' not in data:
            data['fine'] = self.refiner.features(data['image'])
        return data

    def redundant(self, a, b, intrinsics, cfg):
        first, second = self._features(a, False), self._features(b, False)
        context = self.model.decode_pair(first, second, self.protected)
        predict = point_flow(self.model, context.layer, context.direction(0), a.image_size, b.image_size, read_mask(b))
        xy, valid = predict(a.keypoints_2d)
        return bool(valid.any()) and motion_score(a.keypoints_2d, xy, valid, intrinsics[a.frame_idx],
            intrinsics[b.frame_idx], cfg.motion_threshold) <= cfg.keyframe_threshold

    def field(self, a, b, protect=False):
        first, second = self._features(a, False), self._features(b, False)
        if first['image'].shape != second['image'].shape:
            raise ValueError('Multiflow requires equal resized dimensions for the two frames')
        options = self.protected if protect else self.options
        context = self.model.decode_pair(first, second, options)
        if not protect and context.covisibility_score.item() < options.min_covisibility:
            return None
        coarse = self.model.grid_correspondences(context, 0, first, second, options)
        warp, logits = self.refiner(self._features(a, True)['fine'], self._features(b, True)['fine'],
                                    coarse['dense_p2di_nj'], torch.logit(coarse['dense_confidencei'], eps=1e-6))
        # tr(P^-1) = tr(P) / det(P) for the predicted 2x2 precision matrix.
        h, w = warp.shape[1:3]
        wh = warp.new_tensor([w, h])
        target = (warp[0] + 1) * .5 * wh
        logit, p, q, r = logits[0].float().unbind(-1)
        variance = (p + r) / (p * r - q.square()).clamp_min(1e-8)
        confidence = logit.sigmoid()
        valid = torch.ones_like(confidence, dtype=torch.bool)
        src, dst = read_mask(a), read_mask(b)
        if src is not None:
            valid &= F.interpolate(src[None, None].float().cuda(), (h, w), mode='nearest-exact')[0, 0].bool()
        if dst is not None:
            grid = warp.float()
            valid &= F.grid_sample(dst[None, None].float().cuda(), grid, mode='nearest', align_corners=False)[0, 0].bool()
        return DenseFlow(target.float(), confidence.masked_fill_(~valid, 0), variance)

    def predict(self, a, b, xy):
        flow = self.field(a, b)
        return None if flow is None else flow.sample(xy, a.image_size, b.image_size)


@dataclass
class DenseFlow:
    target: torch.Tensor
    confidence: torch.Tensor
    variance: torch.Tensor

    def for_tracking(self):
        # Sparse propagation needs valid targets. Loop assignment samples the raw field.
        wh = self.target.new_tensor(self.confidence.shape[::-1])
        valid = ((self.target >= 0) & (self.target < wh - 1)).all(-1)
        return DenseFlow(self.target, self.confidence.masked_fill(~valid, 0), self.variance)

    def nearest(self, points):
        h, w = self.confidence.shape
        x, y = points.to(self.target.device).long().T
        x, y = x.clamp(0, w-1), y.clamp(0, h-1)
        return tuple(v[y, x].cpu() for v in (self.target, self.confidence, self.variance))

    def sample(self, points, source_size, target_size):
        # The input and output use original image pixels, with centers at i + .5.
        wh = self.target.new_tensor(self.confidence.shape[::-1])
        pixel = points.to(self.target) / (self.target.new_tensor(source_size[::-1]) / wh) - .5
        grid = pixel / (wh - 1).clamp_min(1) * 2 - 1
        data = torch.cat([self.target, self.confidence[..., None]], -1)
        samples = F.grid_sample(data.permute(2, 0, 1)[None], grid[None, None], align_corners=True)[0, :, 0].T
        scale = samples.new_tensor(target_size[::-1]) / samples.new_tensor(self.confidence.shape[::-1])
        return (samples[:, :2] * scale).cpu(), samples[:, 2].cpu()


@dataclass
class FlowProposals:
    predictions: dict = field(default_factory=dict)
    tracked_counts: list[int] = field(default_factory=list)


def prune_candidates(candidates, matcher, intrinsics, cfg):
    if not cfg.lookahead or cfg.max_interval == 1:
        return candidates
    kept = [candidates[0]]
    for i in tqdm(range(1, len(candidates) - 1), desc='Prune keyframes'):
        anchor, future = kept[-1], candidates[i+1]
        within = not cfg.max_interval or future.frame_idx - anchor.frame_idx <= cfg.max_interval
        if not within or not matcher.redundant(anchor, future, intrinsics, cfg):
            kept.append(candidates[i])
        while len(matcher.cache) > 3:
            matcher.cache.popitem(last=False)
    return kept + [candidates[-1]]


def _store(frame, tracked, unused, scale, cfg, proposals):
    # Keep incoming IDs even for terminated tracks. Extra detections are loop-only.
    extra = unused[separated(unused, tracked, cfg.nms_radius)]
    if len(extra):
        extra = extra[greedy_nms(extra, -torch.arange(len(extra)), cfg.nms_radius)]
    frame.keypoints_2d = torch.cat([tracked, extra]) * scale
    proposals.tracked_counts.append(len(tracked))


def _extend_history(history, old, new_count, valid):
    for k, (points, cost) in enumerate(history):
        history[k] = (F.pad(points[old], (0, 0, 0, new_count), value=-1)[valid],
                      F.pad(cost[old], (0, new_count))[valid])


@torch.inference_mode()
def track_keyframes(candidates, intrinsics, cfg, config):
    matcher = FlowMatcher(cfg, config, cfg.flexglue_layers)
    frames = prune_candidates(candidates, matcher, intrinsics, cfg)
    matcher.cache.clear()
    temporal, proposals = {}, FlowProposals()
    rng = np.random.RandomState(cfg.seed)
    generator = None
    shape = None
    active, variance = torch.empty(0, 2), torch.empty(0)
    age = torch.empty(0, dtype=torch.int32)
    history = []
    reach = max(cfg.hops)
    long_hops = sorted(set(cfg.hops) - {1})
    scale = torch.ones(2)
    for j in tqdm(range(1, len(frames)), desc='Track keyframes'):
        a, b = frames[j-1:j+1]
        raw = matcher.field(a, b, protect=True)
        direct = raw.for_tracking()
        if generator is None:
            generator = torch.Generator(device=direct.confidence.device)
            shape = direct.confidence.shape
        if shape != direct.confidence.shape:
            raise ValueError('Multiflow requires a consistent refinement grid across frames')
        scale = torch.tensor(a.image_size[::-1]) / torch.tensor(shape[::-1])
        target, confidence, _ = direct.nearest(active)
        old = continuing_tracks(active, age, target, confidence, history, shape, cfg, rng)
        new, unused = new_seeds(a.keypoints_2d / scale, active[old], direct.confidence, cfg, generator, j-1)
        saved = torch.cat([active, new])
        _store(a, saved, unused, scale, cfg, proposals)
        if cfg.extend_matches:
            proposals.predictions[j-1, j] = raw.sample(a.keypoints_2d[:len(saved)], a.image_size, b.image_size)

        source = torch.cat([old, torch.arange(len(active), len(saved))])
        xy, score, step = direct.nearest(saved[source])
        prior = F.pad(variance[old], (0, len(new)))
        total = prior + step
        valid = (score > cfg.min_confidence) & (total >= 0) & (total <= cfg.max_sigma**2)
        source, xy, score, variance = (value[valid] for value in (source, xy, score, total))
        if len(source):
            temporal[j-1, j] = Matches(torch.stack([source, torch.arange(len(source))], 1), score)
        age = F.pad(age[old] + 1, (0, len(new)))[valid]
        _extend_history(history, old, len(new), valid)
        history.append(((saved[source] - .5).int(), prior[valid]))

        # A long hop can update the location, never the ID or sequential uncertainty.
        best, refined = variance * cfg.sequential_variance_scale, xy.clone()
        for hop in long_hops:
            if hop > len(history):
                break
            i = j - hop
            anchor = frames[i]
            flow = matcher.field(anchor, b)
            if flow is None:
                continue
            if cfg.extend_matches:
                points = anchor.keypoints_2d[:proposals.tracked_counts[i]]
                proposals.predictions[i, j] = flow.sample(points, anchor.image_size, b.image_size)
            positions, accumulated = history[-hop]
            rows = torch.where((positions >= 0).all(1))[0]
            target, confidence, uncertainty = flow.nearest(positions[rows] + .5)
            cost = accumulated[rows] + uncertainty
            inside = ((target >= 0) & (target < target.new_tensor(shape[::-1]))).all(-1)
            improve = inside & (confidence >= cfg.min_confidence) & (cost < best[rows])
            best[rows[improve]] = cost[improve]
            refined[rows[improve]] = target[improve]
        agree = (refined - xy).norm(dim=1) < (3 * best.sqrt() + 1) * scale[0]
        xy[agree] = refined[agree]
        active = xy
        scale = torch.tensor(b.image_size[::-1]) / torch.tensor(shape[::-1])
        if j >= reach:
            history.pop(0)
            matcher.cache.pop(frames[j-reach].frame_idx, None)
    last = frames[-1]
    _store(last, active, last.keypoints_2d / scale, scale, cfg, proposals)
    return frames, temporal, proposals
