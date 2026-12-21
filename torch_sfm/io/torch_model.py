"""Convert Torch pipeline results to the existing COLMAP model I/O types."""

from functools import cached_property
from pathlib import Path
import math
import os
import struct

import numpy as np

import torch
from PIL import Image as PILImage

from .model import Camera, CameraModel, Image, Point3D, Reconstruction
from ..core.storage import camera_group_indices
from ..geometry.averaging import so3_log
from ..geometry.two_view import camera_matrix


def relative_image_name(image_path: Path, image_root: Path | None = None):
    """Use identical portable image names in the database and sparse model."""
    image_path = Path(image_path)
    if image_root is not None:
        try:
            return image_path.resolve().relative_to(Path(image_root).resolve()).as_posix()
        except ValueError:
            pass
    return image_path.name


def colmap_camera_ids(frames, shared):
    groups = camera_group_indices(frames)
    if groups is not None:
        representatives, indices = groups
        return [representatives[index] + 1 for index in indices]
    return [1] * len(frames) if shared else list(range(1, len(frames) + 1))


# COLMAP stores a 51-byte header followed by (image_id, point2D_idx) uint32 pairs.
_POINT_HEADER = np.dtype([
    ('id', '<u8'), ('xyz', '<f8', 3), ('rgb', 'u1', 3), ('error', '<f8'), ('length', '<u8'),
])


class _ArrayReconstruction(Reconstruction):
    @classmethod
    def from_arrays(cls, cameras, images, xyz, rgb, errors, track_offsets, tracks):
        model = cls(cameras, images)
        # Discard the dataclass's empty dict so the cached property can build it on demand.
        del model.points3D
        model.xyz, model.rgb, model.errors = xyz, rgb, errors
        model.track_offsets, model.tracks = track_offsets, tracks
        return model

    @cached_property
    def points3D(self):
        # Preserve the mutable record API for callers that explicitly request it.
        return {i + 1: Point3D(i + 1, self.xyz[i], self.rgb[i], self.errors[i],
                               self.tracks[self.track_offsets[i]:self.track_offsets[i + 1]])
                for i in range(len(self.xyz))}

    def _binary_file(self, name):
        if name != 'points3D' or 'points3D' in self.__dict__:
            return super()._binary_file(name)
        n = len(self.xyz)
        if self.tracks.size and (self.tracks.min() < 0 or self.tracks.max() > np.iinfo(np.uint32).max):
            raise ValueError('Track entries must be uint32-compatible integers')
        header_size = _POINT_HEADER.itemsize
        data = bytearray(8 + n * header_size + len(self.tracks) * 8)
        struct.pack_into('<Q', data, 0, n)
        # Prefix sums give each variable-length track a disjoint byte range.
        # Chunk the scatter indices to bound temporary memory on large models.
        for first in range(0, n, 32768):
            end = min(first + 32768, n)
            offsets = self.track_offsets[first:end + 1]
            headers = np.empty(end - first, dtype=_POINT_HEADER)
            headers['id'] = np.arange(first + 1, end + 1)
            headers['xyz'], headers['rgb'] = self.xyz[first:end], self.rgb[first:end]
            headers['error'], headers['length'] = self.errors[first:end], np.diff(offsets)
            tracks = self.tracks[offsets[0]:offsets[-1]].astype('<u4')
            start = 8 + first * header_size + offsets[0] * 8
            chunk = np.frombuffer(data, np.uint8, headers.nbytes + tracks.nbytes, start)
            starts = np.arange(end - first) * header_size + (offsets[:-1] - offsets[0]) * 8
            header_bytes = starts[:, None] + np.arange(header_size)
            chunk[header_bytes] = headers.view(np.uint8).reshape(-1, header_size)
            track_mask = np.ones(len(chunk), dtype=bool)
            track_mask[header_bytes] = False
            chunk[track_mask] = tracks.view(np.uint8).ravel()
        return bytes(data)


@torch.no_grad()
def export_colmap(frames, result, path: Path, image_root: Path | None = None, *, write_text=True):
    rotations = result.rotations.detach().cpu().double()
    centers = result.centers.detach().cpu().double()
    points = result.points3d.detach().cpu().double()
    observations = result.observations.detach().cpu()
    registered = result.registered.detach().cpu()
    matrices = camera_matrix(result.intrinsics.detach().cpu().double())
    shared = matrices.ndim == 2
    camera_ids = colmap_camera_ids(frames, shared)
    cameras, images = {}, {}
    rgb_sum = torch.zeros((len(points), 3))
    counts = torch.bincount(observations[:, 0], minlength=len(points))
    error_sum = torch.zeros(len(points), dtype=torch.float64)
    if len(observations):
        error_sum.index_add_(0, observations[:, 0], result.reprojection_errors.detach().cpu().double())
    # Quaternion convention is Hamilton wxyz, world-to-camera.
    vectors = so3_log(rotations[registered])
    lengths = vectors.norm(dim=-1, keepdim=True)
    quaternions = torch.cat((torch.cos(lengths / 2),
                             .5 * torch.sinc(lengths / (2 * math.pi)) * vectors), -1)
    # DMap emits observations in image order. Other callers can interleave views.
    by_view = observations
    view = observations[:, 1]
    if (view[1:] < view[:-1]).any():
        by_view = observations[view.argsort(stable=True)]
    view_offsets = torch.searchsorted(by_view[:, 1].contiguous(), torch.arange(len(frames) + 1)).tolist()
    names = set()
    for local_index, frame_index in enumerate(torch.where(registered)[0].tolist()):
        frame = frames[frame_index]
        if frame.image is not None:
            image = frame.image.detach()
            height, width = image.shape[-2:]
        else:
            with PILImage.open(frame.frame_path) as source:
                source = source.convert('RGB')
                width, height = source.size
                image = torch.frombuffer(bytearray(source.tobytes()), dtype=torch.uint8)
                image = image.reshape(height, width, 3).permute(2, 0, 1)
        matrix = matrices if shared else matrices[frame_index]
        camera_id = camera_ids[frame_index]
        params = torch.stack((matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]))
        if camera_id in cameras:
            camera = cameras[camera_id]
            if (camera.width, camera.height) != (width, height):
                raise ValueError('Images sharing intrinsics must have the same resolution')
            if not (camera.params == params.numpy()).all():
                raise ValueError('Images sharing a camera must have the same intrinsic parameters')
        else:
            cameras[camera_id] = Camera(camera_id, CameraModel.PINHOLE, width, height, params.numpy())
        frame_path = Path(frame.frame_path) if frame.frame_path is not None else Path(f'{frame_index}.png')
        name = relative_image_name(frame_path, image_root)
        if name in names:
            raise ValueError(f'Duplicate exported image name: {name}')
        names.add(name)
        xy = frame.keypoints_2d.detach().cpu().double()
        point_ids = torch.full((len(xy),), -1, dtype=torch.long)
        observed = by_view[view_offsets[frame_index]:view_offsets[frame_index + 1]]
        point_ids[observed[:, 2]] = observed[:, 0] + 1
        if len(observed):
            coords = xy[observed[:, 2]].to(image.device).floor().long()
            x, y = coords[:, 0].clamp(0, width - 1), coords[:, 1].clamp(0, height - 1)
            colors = image[:, y, x].T.float()
            if image.is_floating_point():
                colors = colors.clamp(0, 1) * 255
            rgb_sum.index_add_(0, observed[:, 0], colors.cpu())
        translation = -rotations[frame_index] @ centers[frame_index]
        images[frame_index + 1] = Image(frame_index + 1, camera_id, name,
            quaternions[local_index].numpy(), translation.numpy(), xy.numpy(), point_ids.numpy())
    colors = (rgb_sum / counts[:, None].clamp_min(1)).round().clamp(0, 255).to(torch.uint8)
    ordered = observations[observations[:, 0].argsort(stable=True)]
    tracks = ordered[:, 1:].contiguous()
    tracks[:, 0] += 1
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    recon = _ArrayReconstruction.from_arrays(
        cameras, images, points.numpy(), colors.numpy(), (error_sum / counts.clamp_min(1)).numpy(),
        offsets.numpy(), tracks.numpy(),
    )
    recon.to_binary(path)
    if write_text:
        recon.to_txt(path)
    return recon


def write_ply(path, points, rgb=None):
    dtype = np.dtype([('xyz', '<f4', 3), ('rgb', 'u1', 3)])
    if rgb is None:
        vertices = np.fromiter(((p.xyz, p.rgb) for p in points), dtype=dtype)
    else:
        vertices = np.empty(len(points), dtype=dtype)
        vertices['xyz'], vertices['rgb'] = points, rgb
    header = (f'ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n'
              'property float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    with path.open('wb') as file:
        file.write(header.encode('ascii'))
        vertices.tofile(file)


def link_images(paths, output):
    """Use a common image root, retaining subdirectories and refusing name collisions."""
    paths = [Path(p).resolve(strict=True) for p in paths]
    image_root = (output / 'images').resolve()
    if not all(path.is_relative_to(image_root) for path in paths):
        image_root = Path(os.path.commonpath([p.parent for p in paths]))
    for path in paths:
        link = output / 'images' / path.relative_to(image_root)
        link.parent.mkdir(exist_ok=True, parents=True)
        if link.exists() or link.is_symlink():
            if link.resolve() != path:
                raise FileExistsError(f'Exported image name is already in use: {link}')
        else:
            link.symlink_to(os.path.relpath(path, link.parent))
    return image_root
