"""RoMa v2 and FlexGlue measurements on a common, pixel-centered source grid."""
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from typing import Literal

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

MATCH_SIZE = 512


@dataclass
class DenseRoMaConfig:
    setting: Literal['turbo', 'fast', 'base', 'precise'] = 'fast'
    min_overlap: float = .75  # per-point overlap confidence
    max_distance_px: float = 3.  # cycle error in the 512×512 measurement frame


@dataclass
class DenseFlexGlueConfig:
    feature_resize: int = 640  # square descriptor input
    min_covisibility: float = .9
    filter_threshold: float = .75
    early_stop_decay: float | None = None
    max_distance_px: float = 3.  # cycle error in the 512×512 measurement frame
    backend: Literal['float', 'fp8'] = 'float'
    quantized_weights: str | None = None  # defaults to the FP8 release checkpoint

    def stride(self, grid):
        if self.feature_resize <= 0 or self.feature_resize % 32 or self.feature_resize % grid:
            raise ValueError(f'feature_resize must be positive and divisible by 32 and grid size {grid}')
        return self.feature_resize // grid


def rgb_tensor(path):
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert('RGB'))).permute(2, 0, 1).cuda()


def roma_predictions(images, sizes, pairs, grid, config=None):
    from romav2 import RoMaV2

    cfg = DenseRoMaConfig() if config is None else config
    if not 0 <= cfg.min_overlap <= 1 or not isfinite(cfg.max_distance_px) or cfg.max_distance_px <= 0:
        raise ValueError('RoMa min_overlap must be in [0, 1] and max_distance_px must be positive and finite')
    model = RoMaV2(RoMaV2.Cfg(setting=cfg.setting))
    model.bidirectional = True
    coord = (torch.arange(grid, device='cuda') + .5) * (2 / grid) - 1
    y, x = torch.meshgrid(coord, coord, indexing='ij')
    query = torch.stack((x, y), -1)[None]

    @lru_cache(maxsize=8)
    def image(index):
        return rgb_tensor(images[index].image_path)[None]

    def sample(field, xy):
        return F.grid_sample(field.movedim(-1, 1).float(), xy, align_corners=False).movedim(1, -1)

    for i, j in pairs:
        prediction = model.match(image(i), image(j))
        warps = {d: sample(prediction[f'warp_{d}'], query) for d in ('AB', 'BA')}
        for s, t, d, reverse in ((i, j, 'AB', 'BA'), (j, i, 'BA', 'AB')):
            xy = warps[d]
            score = sample(prediction[f'overlap_{d}'], query)[..., 0]
            error = (sample(warps[reverse], xy) - query).norm(dim=-1) * (MATCH_SIZE / 2)
            valid = (score >= cfg.min_overlap) & (error < cfg.max_distance_px) & (xy.abs() < 1).all(-1)
            yield s, t, (xy + 1) * (MATCH_SIZE / 2), valid, score


def flexglue_predictions(images, sizes, pairs, grid, config=None):
    from flexglue import DINOv3Descriptor, FlexGlue

    cfg = DenseFlexGlueConfig() if config is None else config
    if cfg.backend not in ('float', 'fp8'):
        raise ValueError('Dense FlexGlue backend must be float or fp8')
    if cfg.quantized_weights is not None and (cfg.backend != 'fp8' or not cfg.quantized_weights):
        raise ValueError('quantized_weights requires backend=fp8 and a nonempty checkpoint path')
    stride = cfg.stride(grid)
    if not (0 <= cfg.min_covisibility <= 1 and 0 <= cfg.filter_threshold <= 1 and cfg.max_distance_px >= 0):
        raise ValueError('Invalid FlexGlue covisibility, confidence or cycle threshold')
    descriptor = DINOv3Descriptor(resize=(cfg.feature_resize,) * 2, describe=False).eval().cuda()
    features = []
    for image in images:
        rgb = rgb_tensor(image.image_path)[None].float() / 255
        features.append(descriptor({'image': rgb})['features'][0].cpu())
    del descriptor
    if cfg.backend == 'fp8':
        from .flexglue import load_fp8_matcher
        from flexglue_quantize import attention as fp8_attention
        # Older matcher releases support up to a 64x64 descriptor grid.
        max_tokens = getattr(fp8_attention, 'CUTE_MAX_KEY_TOKENS', 4096)
        height, width = features[0].shape[-2:]
        attention = 'cute' if height * width <= max_tokens else 'sdpa'
        model = load_fp8_matcher(cfg.quantized_weights, 'cuda', attention_backend=attention)
    else:
        model = FlexGlue(describe=False, refine=False).eval().cuda()
    sizes = sizes.float().cuda()
    for start in range(0, len(pairs), 2):
        i, j = zip(*pairs[start:start + 2])
        data = [dict(features=torch.stack([features[k] for k in ids]).cuda(), image_size=sizes[list(ids)])
                for ids in (i, j)]
        prediction = model.match_dense(*data, coarse_stride=stride, min_covisibility=cfg.min_covisibility,
                                       early_stop_decay=cfg.early_stop_decay, filter_threshold=cfg.filter_threshold,
                                       max_distance_px=cfg.max_distance_px * cfg.feature_resize / MATCH_SIZE)
        for d, (src, dst) in enumerate(((i, j), (j, i))):
            for row, (s, t) in enumerate(zip(src, dst)):
                xy = prediction[f'dense_p2d{d}_i{1-d}'][row] * (MATCH_SIZE / sizes[t])
                yield s, t, xy, prediction[f'dense_valid{d}'][row], prediction[f'dense_confidence{d}'][row]


def allowed_pixels(mask, xy, size):
    if mask is None:
        return np.ones(len(xy), dtype=bool)
    px = np.floor(xy * (size / MATCH_SIZE)).astype(np.int64)
    valid = ((px >= 0) & (px < size)).all(1)
    indices = px[valid]
    valid[valid] = mask[indices[:, 1], indices[:, 0]]
    return valid


def raco_keypoint_trees(images, sizes):
    from raco import RaCo
    from scipy.spatial import cKDTree

    detector = RaCo(max_num_keypoints=4096).eval().cuda()
    trees = []
    for image, size in zip(images, sizes, strict=True):
        rgb = rgb_tensor(image.image_path).float() / 255
        points = detector.extract(rgb, resize=1024)['keypoints'][0].cpu().numpy()
        inside = np.isfinite(points).all(1) & ((points >= 0) & (points < size)).all(1)
        trees.append(cKDTree(points[inside] * (MATCH_SIZE / size)))
    return trees


@torch.inference_mode()
def dense_matches(images, sizes, edges, grid, matcher, *, flexglue=None, romav2=None, use_raco_mask=True):
    if not edges:
        raise ValueError('Initial cameras and depths give no overlapping image pairs')
    sizes_np = sizes.numpy()
    trees = raco_keypoint_trees(images, sizes_np) if use_raco_mask else None
    coord = (np.arange(grid) + .5) * MATCH_SIZE / grid
    grid_xy = np.stack(np.meshgrid(coord, coord), -1).reshape(-1, 2)
    masks, source_allowed = [], []
    for i, (image, size) in enumerate(zip(images, sizes_np, strict=True)):
        mask = None
        if image.mask_path:
            with Image.open(image.mask_path) as raster:
                if raster.size != tuple(size):
                    raise ValueError(f'Mask {image.mask_path} must match the image dimensions')
                if raster.mode not in ('1', 'L', 'I', 'F') and not raster.mode.startswith('I;16'):
                    raster = raster.convert('L')
                mask = np.array(raster) != 0
        masks.append(mask)
        allowed = allowed_pixels(mask, grid_xy, size)
        if trees is not None:
            allowed &= trees[i].query(grid_xy)[0] <= 16
        source_allowed.append(torch.from_numpy(allowed))
    requested = set(edges)
    pairs = sorted({tuple(sorted(e)) for e in requested})
    predictions = (roma_predictions(images, sizes, pairs, grid, romav2) if matcher == 'romav2'
                   else flexglue_predictions(images, sizes, pairs, grid, flexglue))
    rows = dict(anchor=[], target=[], pixels=[], confidence=[])
    for s, t, xy, valid, score in predictions:
        if (s, t) not in requested:
            continue
        idx = (valid.flatten().cpu() & source_allowed[s]).nonzero().flatten()
        pixels = xy.reshape(-1, 2).cpu()[idx]
        keep = allowed_pixels(masks[t], pixels.numpy(), sizes_np[t])
        if trees is not None:
            keep &= trees[t].query(pixels.numpy())[0] <= 16
        keep = torch.from_numpy(keep)
        idx = idx[keep]
        rows['anchor'].append(s * grid**2 + idx)
        rows['target'].append(torch.full_like(idx, t))
        rows['pixels'].append(pixels[keep])
        rows['confidence'].append(score.flatten().cpu()[idx])
    return {key: torch.cat(parts) for key, parts in rows.items()}
