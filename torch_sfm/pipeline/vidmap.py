"""Offline video SfM with sparse temporal tracking and depth-aided global mapping."""
from dataclasses import dataclass, field, replace
from functools import partial
from math import isfinite
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from tqdm import tqdm

from torch_sfm.core import Frame
from torch_sfm.correspondence.dense import DenseRoMaConfig, rgb_tensor
from torch_sfm.correspondence.flexglue import FlexGlueConfig, create_flexglue
from torch_sfm.correspondence.multiflow import track_keyframes
from torch_sfm.correspondence.video import TrackingConfig, VideoTracker, loop_pairs
from torch_sfm.correspondence.video_keyframes import read_mask, video_candidates
from torch_sfm.correspondence.video_loops import (
    match_loops,
    merge_matches,
    transitive_matches,
    verified_loop_masks,
    verify_tracks,
)
from torch_sfm.correspondence.video_roma import RoMaVideoMatcher
from torch_sfm.geometry import (
    RotationConfig,
    TwoViewConfig,
    camera_matrix,
    rotation_averaging,
    verify_two_view_batch,
)
from torch_sfm.geometry.two_view_poses import complete_fundamental_poses
from torch_sfm.geometry.video import VideoBAConfig, optimize_video
from torch_sfm.geometry.video_ba import AnnealedBAConfig
from torch_sfm.io.manifest import DatasetManifest
from torch_sfm.io.torch_model import export_colmap, link_images, write_ply
from torch_sfm.prior.video_depth import VideoDepth


@dataclass
class VidMapConfig:
    tracker: Literal['multiflow', 'romav2', 'flexglue'] = 'multiflow'
    loop_matcher: Literal['romav2', 'flexglue'] | None = None  # defaults to the tracking matcher
    depth_model: Literal['da3', 'moge'] = 'da3'
    verify_multiflow: bool = True
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    romav2: DenseRoMaConfig = field(default_factory=DenseRoMaConfig)
    flexglue: FlexGlueConfig = field(default_factory=lambda: FlexGlueConfig(
        min_covisibility=.8, early_stop_decay=.2))
    two_view: TwoViewConfig = field(default_factory=TwoViewConfig)
    rotation: RotationConfig = field(default_factory=RotationConfig)
    ba: VideoBAConfig = field(default_factory=lambda: VideoBAConfig(
        annealing=AnnealedBAConfig(enabled=True, max_iterations=200)))
    depth_scale: float = 1.  # only applied to supplied camera-Z maps
    max_relative_depth_range: float | None = .2
    moge_checkpoint: str = 'Ruicheng/moge-3-vitl'
    save_reconstruction: bool = True
    export_colmap: bool = True

    def __post_init__(self):
        if self.tracker not in ('multiflow', 'romav2', 'flexglue') or self.loop_matcher not in (None, 'romav2', 'flexglue'):
            raise ValueError('Unknown VidMap tracker or loop matcher')
        if self.depth_model not in ('da3', 'moge'):
            raise ValueError('Unknown video depth model')
        if self.tracker == 'multiflow' and self.flexglue.backend != 'float':
            raise ValueError('Multiflow requires the float FlexGlue model')
        if self.tracker != 'romav2' and self.tracking.flexglue_layers > self.flexglue.n_layers:
            raise ValueError('Tracking layers exceed the FlexGlue model depth')
        if self.two_view.calibration != 'calibrated':
            raise ValueError('VidMap verifies pairs with calibrated intrinsics')
        for value in (self.depth_scale, self.max_relative_depth_range):
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError('Depth scale and boundary threshold must be positive and finite')


class VidMapPipeline:
    def __init__(self, cfg: VidMapConfig, workspace: Path, *, manifest: Path | None = None):
        self.cfg = cfg
        self.workspace = Path(workspace).expanduser().resolve()
        path = Path(manifest).expanduser() if manifest is not None else Path('dataset.json')
        self.dataset = DatasetManifest.read(self.workspace / path)
        if len(self.dataset.images) < 2:
            raise ValueError('Video mapping requires at least two ordered frames')
        self.reconstruction_path = self.workspace / 'reconstruction.pt'
        self.colmap_dir = self.workspace

    def get_intrinsics(self):
        calibration = None
        params = {}
        for key, camera in self.dataset.cameras.items():
            params[key] = camera.params
            if camera.params is None:
                paths = [im.image_path for im in self.dataset.images if im.cam_idx == key]
                if not paths:
                    continue
                if calibration is None:
                    from torch_sfm.calibration.anycalib import AnyCalibCalibration
                    calibration = AnyCalibCalibration()
                subset = np.linspace(0, len(paths) - 1, min(len(paths), 10), dtype=int)
                params[key] = calibration.estimate([paths[i] for i in subset]).params.tolist()
        return torch.tensor([params[im.cam_idx] for im in self.dataset.images], dtype=torch.float64)

    def _stream(self, extractor, roma):
        detector = None
        tracking = self.cfg.tracking
        if extractor is None:
            from raco import RaCo
            detector = RaCo(max_num_keypoints=tracking.max_keypoints).eval().cuda()
        for i, item in enumerate(tqdm(self.dataset.images, desc='Track video')):
            camera = self.dataset.cameras[item.cam_idx]
            frame = Frame(frame_idx=i, frame_path=item.image_path, cam_idx=item.cam_idx,
                          mask_path=item.mask_path, depth_path=item.depth_path,
                          image_size=(camera.height, camera.width))
            image = rgb_tensor(item.image_path).float() / 255.
            if tuple(image.shape[-2:]) != frame.image_size:
                raise ValueError(f'Image size does not match camera for {item.image_path}')
            if extractor is not None:
                frame.image = image
                extractor.extract(frame)
            else:
                detections = detector.extract(image, resize=tracking.detection_resize)
                frame.keypoints_2d = detections['keypoints'][0].cpu()
            frame.image = roma.prepare(image) if roma else None
            yield frame, read_mask(frame)

    @torch.no_grad()
    def get_tracks(self, intrinsics):
        cfg = self.cfg
        if cfg.tracker == 'multiflow':
            candidates = video_candidates(self.dataset, intrinsics, cfg.tracking, cfg.flexglue)
            frames, tracks, proposals = track_keyframes(candidates, intrinsics, cfg.tracking, cfg.flexglue)
            temporal = transitive_matches(frames, tracks, 1)
            loops = match_loops(frames, temporal, cfg, proposals)
            if cfg.verify_multiflow:
                temporal, loops = verify_tracks(frames, temporal, loops, intrinsics, cfg.two_view)
            return frames, temporal, loops

        loop = cfg.loop_matcher or cfg.tracker
        methods = {cfg.tracker}
        if cfg.tracking.loop_neighbors:
            methods.add(loop)
        matchers = {}
        extractor = None
        if 'romav2' in methods:
            matchers['romav2'] = RoMaVideoMatcher(cfg.romav2)
        if 'flexglue' in methods:
            options = replace(cfg.flexglue, max_keypoints=cfg.tracking.max_keypoints,
                              detection_resize=cfg.tracking.detection_resize)
            extractor, matchers['flexglue'] = create_flexglue(options)
        predict = matchers[cfg.tracker].track
        if cfg.tracker == 'flexglue':
            predict = partial(predict, n_layers=cfg.tracking.flexglue_layers)
        tracker = VideoTracker(predict, cfg.tracking, intrinsics)
        frames = tracker.select(self._stream(extractor, matchers.get('romav2')))
        if extractor:
            extractor.release()
        loops = {}
        if cfg.tracking.loop_neighbors and len(frames) > max(cfg.tracking.hops) + 1:
            if extractor:
                descriptors = [f.dense_features.float().mean((-2, -1)) for f in frames]
            else:
                descriptors = [matchers['romav2'].descriptor(f) for f in frames]
            for i, j in tqdm(loop_pairs(descriptors, cfg.tracking), desc='Match loops'):
                loops[i, j] = matchers[loop].match(frames[i], frames[j])
        for frame in frames:
            frame.image = frame.dense_features = None
        return frames, tracker.temporal, loops

    def get_rotations(self, frames, matches, intrinsics):
        cfg = self.cfg.two_view
        matrices = camera_matrix(intrinsics)
        pairs = [p for p, m in matches.items() if len(m.indices) >= cfg.min_num_inliers]
        pairs.sort(key=lambda p: len(matches[p].indices))
        geometries = {}
        xy = [f.keypoints_2d.to(intrinsics.device) for f in frames]
        for start in tqdm(range(0, len(pairs), cfg.pair_batch_size), desc='Verify batches'):
            chunk = pairs[start:start + cfg.pair_batch_size]
            a, b = map(list, zip(*chunk))
            batch = verify_two_view_batch([xy[i] for i in a], [xy[j] for j in b],
                [matches[p] for p in chunk], matrices[a], matrices[b], cfg,
                [(frames[i].image_size, frames[j].image_size) for i, j in chunk])
            geometries.update(zip(chunk, batch))
        complete_fundamental_poses(geometries, frames, intrinsics, cfg)
        return rotation_averaging(len(frames), geometries, self.cfg.rotation)

    def get_depths(self, frames, intrinsics):
        depth = VideoDepth(self.cfg.moge_checkpoint, self.cfg.depth_scale,
                           self.cfg.max_relative_depth_range, self.cfg.depth_model)
        return [depth.sample(f, k) for f, k in zip(tqdm(frames, desc='Depth priors'), intrinsics)]

    def run(self):
        cfg = self.cfg
        intrinsics = self.get_intrinsics()
        frames, temporal, loops = self.get_tracks(intrinsics)
        indices = torch.tensor([f.frame_idx for f in frames])
        intrinsics = intrinsics[indices]
        calibrated = intrinsics.cuda()
        rotations = self.get_rotations(frames, merge_matches(temporal, loops), calibrated)
        masks = verified_loop_masks(rotations.edges, loops)
        depths = self.get_depths(frames, intrinsics)
        model, scales = optimize_video(frames, rotations, temporal, calibrated, depths, cfg.ba, loop_masks=masks)
        result = {key: value.cpu() for key, value in vars(model).items() if isinstance(value, torch.Tensor)}
        c2w = torch.eye(4, dtype=intrinsics.dtype).repeat(len(frames), 1, 1)
        c2w[:, :3, :3] = result['rotations'].mT
        c2w[:, :3, 3] = result['centers']
        result.update(keyframe_indices=indices, depth_scales=scales.cpu(), camera_to_world=c2w,
                      image_paths=[str(f.frame_path) for f in frames], cam_idx=[f.cam_idx for f in frames],
                      keypoints_2d=[f.keypoints_2d for f in frames],
                      temporal_pairs=sorted(p for p in rotations.edges if p not in masks or not masks[p].all()),
                      loop_pairs=sorted(masks))
        if self.cfg.save_reconstruction:
            self.reconstruction_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(result, self.reconstruction_path)
        if self.cfg.export_colmap:
            root = link_images(result['image_paths'], self.colmap_dir)
            recon = export_colmap(frames, model, self.colmap_dir / 'sparse' / '0', root, write_text=False)
            write_ply(self.colmap_dir / 'points3D.ply', recon.xyz, recon.rgb)
        self.result = result
        return result


def main(workspace: Path, config: VidMapConfig, manifest: Path | None = None):
    """Reconstruct keyframes from an ordered PINHOLE dataset.json on CUDA."""
    result = VidMapPipeline(config, workspace, manifest=manifest).run()
    print(f"Registered {int(result['registered'].sum())}/{len(result['registered'])} keyframes, "
          f"{len(result['points3d'])} points")


if __name__ == '__main__':
    import tyro
    tyro.cli(main)
