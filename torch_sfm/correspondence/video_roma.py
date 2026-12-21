"""RoMa v2 point propagation and mutual sparse loop matches."""
import torch
import torch.nn.functional as F

from .base import Matches
from .dense import MATCH_SIZE, DenseRoMaConfig


class RoMaVideoMatcher:
    def __init__(self, cfg: DenseRoMaConfig):
        from romav2 import RoMaV2

        if not 0 <= cfg.min_overlap <= 1 or not cfg.max_distance_px > 0:
            raise ValueError('Invalid RoMa overlap or cycle threshold')
        self.config = cfg
        self.model = RoMaV2(RoMaV2.Cfg(setting=cfg.setting))
        self.model.bidirectional = True

    def prepare(self, image):
        # Store only the resolution needed by the matcher, on the host.
        size = self.model.H_hr or self.model.H_lr
        image = F.interpolate(image[None], (size, size), mode='bicubic', align_corners=False, antialias=True)
        return image[0].clamp(0, 1).mul(255).round().byte().cpu()

    @torch.inference_mode()
    def descriptor(self, frame):
        rgb = frame.image[None].cuda().float() / 255.
        size = self.model.H_lr
        low = F.interpolate(rgb, (size, size), mode='bicubic', align_corners=False, antialias=True)
        return self.model.f(low)[-1][0].float().mean((0, 1)).cpu()

    @torch.inference_mode()
    def track(self, frame0, frame1):
        if not len(frame0.keypoints_2d):
            return torch.empty(0, 2), torch.empty(0)
        pred = self.model.match(frame0.image[None].cuda(), frame1.image[None].cuda())
        xy = frame0.keypoints_2d.cuda()
        query = 2 * xy / xy.new_tensor(frame0.image_size[::-1]) - 1

        def sample(field, coords):
            grid = coords[None, None]
            return F.grid_sample(pred[field].movedim(-1, 1).float(), grid, align_corners=False)[0, :, 0].T

        target = sample('warp_AB', query)
        back = sample('warp_BA', target)
        score = (sample('overlap_AB', query) * sample('overlap_BA', target)).sqrt()[:, 0]
        error = (back - query).norm(dim=-1) * (MATCH_SIZE / 2)
        valid = (target.abs() < 1).all(-1) & (error < self.config.max_distance_px)
        pixels = (target + 1) * .5 * xy.new_tensor(frame1.image_size[::-1])
        return pixels.cpu(), score.masked_fill(~valid, 0).cpu()

    def match(self, frame0, frame1):
        from scipy.spatial import cKDTree

        predicted, score = self.track(frame0, frame1)
        source = torch.where((score >= self.config.min_overlap) & (score > 0))[0]
        if not len(source) or not len(frame1.keypoints_2d):
            return Matches(torch.empty(0, 2, dtype=torch.long), torch.empty(0))
        scale = MATCH_SIZE / predicted.new_tensor(frame1.image_size[::-1])
        queries = predicted[source] * scale
        targets = frame1.keypoints_2d * scale
        distance, nearest = cKDTree(targets).query(queries)
        _, back = cKDTree(queries).query(targets)
        keep = (distance < self.config.max_distance_px) & (back[nearest] == torch.arange(len(source)).numpy())
        rows = source[keep]
        return Matches(torch.stack((rows, torch.from_numpy(nearest[keep])), 1), score[rows])
