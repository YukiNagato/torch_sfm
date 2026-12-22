"""LoopMap camera-to-world poses, Z-depth and intrinsics for DMap."""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


@torch.inference_mode()
def predict(images, sizes, grid, checkpoint=None, *, max_steps=None, adaptive_stopping=False):
    try:
        from loopmap import LoopMapper
        from loopmap.inference import inference_size_hw
    except ModuleNotFoundError as exc:
        if exc.name != 'loopmap':
            raise
        raise ImportError("Install the LoopMap prior with pip install -e '.[loopmap]'") from exc

    h, w = inference_size_hw(int(sizes[0, 1]), int(sizes[0, 0]))
    # Keep the raw image orientation used by the manifest, masks and matches.
    rgb = torch.empty((len(images), 3, h, w), dtype=torch.float32)
    for i, image in enumerate(images):
        with Image.open(image.image_path) as frame:
            resized = frame.convert('RGB').resize((w, h), Image.Resampling.BICUBIC)
            rgb[i] = torch.from_numpy(np.array(resized)).permute(2, 0, 1)
    mapper = LoopMapper.from_pretrained(checkpoint or 'facebook/loopmap', device='cuda', accelerate='low_vram')
    if max_steps is None and not adaptive_stopping:
        max_steps = 1
    # LoopMap uses None for its built-in stopping rule and False for fixed passes.
    pred = mapper.loop(rgb.div_(255), max_steps=max_steps,
                       adaptive_stopping=None if adaptive_stopping else False).primary
    poses = pred.camera_to_world.cpu().double()
    depth = F.interpolate(pred.depth[:, None].double(), (grid, grid),
                          mode='bilinear', align_corners=False)[:, 0].cpu()
    k = pred.intrinsics.cpu().double()
    # LoopMap's first pixel center is (0, 0), DMap's is (0.5, 0.5).
    intrinsics = torch.stack((k[:, 0, 0], k[:, 1, 1], k[:, 0, 2] + .5, k[:, 1, 2] + .5), 1)
    intrinsics *= (sizes / sizes.new_tensor([w, h])).repeat(1, 2)
    if not (poses.isfinite().all() and intrinsics.isfinite().all() and (intrinsics[:, :2] > 0).all()):
        raise ValueError('LoopMap returned invalid cameras')
    return poses, depth, intrinsics
