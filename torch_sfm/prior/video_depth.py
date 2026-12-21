"""Sample camera-Z priors only at tracked locations."""
import math

import torch
import torch.nn.functional as F

from torch_sfm.io.depth import load_depth, smooth_depth


def sample_depth(depth, xy, image_size, max_relative_range):
    """Exclude holes and depth boundaries before interpolating at pixel centers."""
    depth = depth.float()
    valid = smooth_depth(depth[None], max_relative_range)[0]
    values = torch.stack((depth.masked_fill(~valid, 0), valid.float()))
    grid = 2 * xy.to(depth) / depth.new_tensor(image_size[::-1]) - 1
    z, support = F.grid_sample(values[None], grid[None, None], align_corners=False,
                               padding_mode='border')[0, :, 0]
    return (z / support.clamp_min(1e-8)).masked_fill(support < .5, torch.nan).cpu()


class VideoDepth:
    def __init__(self, checkpoint, depth_scale, max_relative_range, backend="moge"):
        self.backend = backend
        self.checkpoint = checkpoint
        self.depth_scale = depth_scale
        self.max_relative_range = max_relative_range
        self.model = None

    @torch.inference_mode()
    def sample(self, frame, intrinsics):
        if frame.depth_path is not None:
            depth = load_depth(frame.depth_path, self.depth_scale)
        elif self.backend == "da3":
            if self.model is None:
                self.model = load_da3()
            depth = da3_depth(self.model, frame.frame_path)
            return sample_da3(depth, frame.keypoints_2d, frame.image_size)
        else:
            from torch_sfm.correspondence.dense import rgb_tensor

            if self.model is None:
                from moge.model.v3 import MoGeModel
                self.model = MoGeModel.from_pretrained(self.checkpoint).eval().cuda()
            image = rgb_tensor(frame.frame_path).float() / 255.
            h, w = frame.image_size
            fx, fy = intrinsics[:2].tolist()
            # MoGe assumes square pixels. Sample the resulting map in normalized coordinates.
            image = F.interpolate(image[None], (h, round(w * fy / fx)), mode='bilinear',
                                  align_corners=False, antialias=True)[0]
            fov = math.degrees(2 * math.atan(w / (2 * fx)))
            depth = self.model.infer(image, fov_x=fov, force_projection=False, use_fp16=True)['depth']
        return sample_depth(depth, frame.keypoints_2d, frame.image_size, self.max_relative_range)


def load_da3():
    """Load just the nested DA3 network, without the model package's export tools."""
    from depth_anything_3.cfg import create_object, load_config
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_model

    path = hf_hub_download('depth-anything/DA3NESTED-GIANT-LARGE-1.1', 'model.safetensors',
                           revision='b2359bdf726fb44ef62acca04d629dcf158053e7')
    wrapper = torch.nn.Module()
    wrapper.model = create_object(load_config('depth_anything_3.configs.da3nested-giant-large'))
    load_model(wrapper, path, strict=True)
    wrapper.model.da3.head.compute_rays = False
    return wrapper.model.eval().cuda()


def sample_da3(depth, xy, image_size):
    """DA3 scales zero-based keypoint centers and samples validity separately."""
    wh = depth.new_tensor(depth.shape[::-1])
    pixel = (xy.to(depth) - .5) * (wh / depth.new_tensor(image_size[::-1]))
    grid = (pixel / (wh - 1).clamp_min(1) * 2 - 1)[None, None]
    valid = depth.isfinite() & (depth > 0)
    z = F.grid_sample(depth[None, None], grid, align_corners=True)[0, 0, 0]
    keep = F.grid_sample(valid.float()[None, None], grid, mode='nearest', align_corners=True)[0, 0, 0]
    return z.masked_fill((keep == 0) | ~z.isfinite() | (z <= 0), torch.nan).cpu()


def da3_image(path, resolution):
    import cv2
    from torchvision.transforms.functional import normalize

    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f'Cannot read image {path}')
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    scale = resolution / max(image.shape[:2])
    size = tuple(max(1, round(d * scale)) for d in image.shape[1::-1])
    aligned = tuple(max(1, (d + 7) // 14) * 14 for d in size)
    for w, h in (size, aligned):
        height, width = image.shape[:2]
        if (w, h) != (width, height):
            mode = cv2.INTER_CUBIC if w > width or h > height else cv2.INTER_AREA
            image = cv2.resize(image, (w, h), interpolation=mode)
    image = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.)
    return normalize(image, [.485, .456, .406], [.229, .224, .225])


def da3_depth(model, path, resolution=504):
    image = da3_image(path, resolution)[None].cuda()
    # The nested model fits one metric scale per forward call. Keep frames independent.
    with torch.autocast('cuda', dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
        return model(image[:, None], ref_view_strategy='middle')['depth'][0, 0].float()
