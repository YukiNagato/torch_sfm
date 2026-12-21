"""Sparse multi-hop video tracking and nonlocal pair retrieval."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .base import Matches


@dataclass
class TrackingConfig:
    detect_keypoints: int = 2000
    keyframe_batch_size: int = 8
    lookahead: bool = True
    extend_matches: bool = True  # reuse scheduled flow fields for additional sparse matches
    max_sigma: float = 8.
    density_thin_k: float = .05
    density_thin_std: float = .013
    sampling_density_std: float = .1
    tvg_min_inliers: int = 50
    tvg_max_epipolar_error: float = 4.
    tvg_min_iterations: int = 50
    tvg_max_iterations: int = 50000
    seed: int | None = None  # optional reproducible track thinning
    sequential_variance_scale: float = 4.
    flexglue_layers: int = 6
    max_keypoints: int = 1500
    detection_resize: int = 1200
    hops: tuple[int, ...] = (8, 6, 4, 2, 1)
    min_confidence: float = 0.05
    nms_radius: float = 3.0
    motion_threshold: float = 0.11  # normalized camera coordinates
    keyframe_threshold: float = 0.4  # fraction moving or lost
    max_interval: int = 0  # 0 disables the cap, 1 keeps every frame
    loop_neighbors: int = 10
    loop_radius: int = 2
    loop_min_similarity: float = .1
    loop_max_shared: int = 200
    loop_max_error: float = 4.

    def __post_init__(self):
        if 1 not in self.hops or min(self.hops) < 1 or len(set(self.hops)) != len(self.hops):
            raise ValueError('Tracking hops must be distinct positive integers including 1')
        if not 0 < self.min_confidence <= 1 or not 0 <= self.keyframe_threshold <= 1:
            raise ValueError('Invalid tracking confidence or keyframe threshold')
        if not 1 <= self.flexglue_layers <= 9 or self.motion_threshold <= 0 or self.nms_radius < 0:
            raise ValueError('Invalid tracking layers, motion threshold or NMS radius')
        if min(self.detect_keypoints, self.keyframe_batch_size) < 1:
            raise ValueError("Detector and keyframe batch sizes must be positive")
        if self.max_keypoints < 1 or self.detection_resize < 32:
            raise ValueError('Invalid keypoint budget or detector resolution')
        if not (self.density_thin_k >= 0 and min(self.density_thin_std, self.sampling_density_std) > 0):
            raise ValueError('Invalid density parameters')
        if self.tvg_min_inliers < 8 or not self.tvg_max_epipolar_error > 0:
            raise ValueError('Invalid temporal RANSAC parameters')
        if not 0 < self.tvg_min_iterations <= self.tvg_max_iterations:
            raise ValueError('Invalid temporal RANSAC budget')
        if not (0 < self.max_sigma and 0 < self.sequential_variance_scale):
            raise ValueError('Flow uncertainty limits must be positive')
        if not -1 <= self.loop_min_similarity <= 1 or self.loop_max_shared < 0 or self.loop_max_error <= 0:
            raise ValueError('Invalid loop retrieval or assignment threshold')
        if min(self.max_interval, self.loop_neighbors, self.loop_radius) < 0:
            raise ValueError('Interval and loop retrieval settings must be nonnegative')


def motion_score(source, target, visible, k0, k1, threshold):
    """Fraction of queries lost or moving beyond the normalized threshold."""
    if not len(source):
        return 1.
    displacement = (source - k0[2:]) / k0[:2] - (target - k1[2:]) / k1[:2]
    stable = visible & (displacement.norm(dim=-1) <= threshold)
    return 1 - int(stable.sum()) / len(source)


def loop_pairs(descriptors, cfg):
    """Retrieve outside the tracking window, suppressing nearby duplicate candidates."""
    if not cfg.loop_neighbors or len(descriptors) <= max(cfg.hops) + 1:
        return []
    features = F.normalize(torch.stack(descriptors).float())
    pairs = set()
    for i, query in enumerate(features):
        scores = features @ query
        window = max(cfg.hops)
        scores[max(0, i - window):i + window + 1] = -torch.inf
        for _ in range(cfg.loop_neighbors):
            j = int(scores.argmax())
            if not scores[j].isfinite():
                break
            pairs.add((min(i, j), max(i, j)))
            scores[max(0, j - cfg.loop_radius):j + cfg.loop_radius + 1] = -torch.inf
    return sorted(pairs)


class VideoTracker:
    """Keep only selected frames and the last candidate before a motion threshold crossing."""

    def __init__(self, predict, cfg, intrinsics):
        self.predict, self.cfg, self.intrinsics = predict, cfg, intrinsics
        self.frames, self.ids = [], []
        self.temporal = {}
        self.next_id = 0

    def _predict(self, source, target, mask):
        xy, confidence = self.predict(source, target)
        h, w = target.image_size
        valid = (confidence >= self.cfg.min_confidence) & (xy >= 0).all(-1)
        valid &= (xy[:, 0] < w) & (xy[:, 1] < h)
        if mask is not None:
            x, y = xy[valid].long().T
            valid[torch.where(valid)[0]] = mask[y, x]
        return xy, confidence, valid

    def _append(self, frame, mask, previous=None):
        from scipy.spatial import cKDTree

        j = len(self.frames)
        propagated = []
        for hop in self.cfg.hops:
            if hop > j:
                continue
            xy, score, keep = previous if hop == 1 else self._predict(self.frames[j-hop], frame, mask)
            propagated.append((self.ids[j-hop][keep], xy[keep], score[keep]))
        fresh = frame.keypoints_2d
        if mask is not None:
            x, y = fresh.long().T
            fresh = fresh[mask[y, x]]
        ids = torch.empty(0, dtype=torch.long)
        xy, scores = fresh[:0], torch.empty(0)
        if propagated:
            # A track can arrive from several anchors. Keep its best cycle-checked prediction.
            ids, xy, scores = map(torch.cat, zip(*propagated))
            order = scores.argsort(descending=True, stable=True)
            first = np.unique(ids[order].numpy(), return_index=True)[1]
            best = order[np.sort(first)[:self.cfg.max_keypoints]]
            ids, xy, scores = ids[best], xy[best], scores[best]
            if len(xy) and len(fresh):
                distances, _ = cKDTree(xy.numpy()).query(fresh.numpy())
                fresh = fresh[distances > self.cfg.nms_radius]
        fresh = fresh[:self.cfg.max_keypoints - len(ids)]
        frame.keypoints_2d = torch.cat((xy, fresh))
        # Multi-view correspondences are identities, not another nearest-neighbour search.
        for hop in self.cfg.hops:
            if hop > j:
                continue
            _, a, b = np.intersect1d(self.ids[j-hop].numpy(), ids.numpy(), assume_unique=True,
                                     return_indices=True)
            if len(a):
                self.temporal[j-hop, j] = Matches(torch.from_numpy(np.stack((a, b), 1)), scores[b])
        self.ids.append(torch.cat((ids, torch.arange(self.next_id, self.next_id + len(fresh)))))
        self.next_id += len(fresh)
        self.frames.append(frame)

    def _candidate(self, frame, mask):
        anchor = self.frames[-1]
        prediction = self._predict(anchor, frame, mask)
        score = motion_score(anchor.keypoints_2d, prediction[0], prediction[2],
                             self.intrinsics[anchor.frame_idx], self.intrinsics[frame.frame_idx],
                             self.cfg.motion_threshold)
        return prediction, score > self.cfg.keyframe_threshold

    def select(self, stream):
        candidate = None
        for frame, mask in stream:
            if not self.frames:
                self._append(frame, mask)
                continue
            prediction, drift = self._candidate(frame, mask)
            if drift and candidate is not None:
                self._append(*candidate)
                candidate = None
                prediction, drift = self._candidate(frame, mask)
            gap = frame.frame_idx - self.frames[-1].frame_idx
            if drift or (self.cfg.max_interval and gap >= self.cfg.max_interval):
                self._append(frame, mask, prediction)
                candidate = None
            else:
                candidate = frame, mask, prediction
        if candidate is not None:
            self._append(*candidate)
        return self.frames
