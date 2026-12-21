"""Select video keyframes by integrating adjacent FlexGlue predictions."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from torch_sfm.core import Frame

from .video import motion_score


def video_image(frame, *, long_side=None, square=None, upscale=True):
    """Resize float RGB before normalization. Selection and flow use different filters."""
    import cv2

    rgb = cv2.imread(str(frame.frame_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if rgb is None or rgb.shape[:2] != frame.image_size:
        raise ValueError(f'Cannot read image at the declared dimensions: {frame.frame_path}')
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32)
    if long_side:
        scale = long_side / max(frame.image_size)
        if scale < 1 or (upscale and scale > 1):
            size = tuple(max(1, round(d * scale)) for d in frame.image_size[::-1])
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA)
    image = torch.from_numpy(rgb).permute(2, 0, 1)[None]
    if square and image.shape[-2:] != (square, square):
        image = F.interpolate(image, (square, square), mode='bicubic', align_corners=False)
    return image.div_(255.)


def read_mask(frame):
    if frame.mask_path is None:
        return None
    with Image.open(frame.mask_path) as source:
        if source.size[::-1] != frame.image_size:
            raise ValueError(f'Mask must match image dimensions for {frame.mask_path}')
        return torch.from_numpy(np.array(source.convert('L')) != 0)


def in_bounds(xy, size, mask=None):
    h, w = size
    valid = (xy >= 0).all(-1) & (xy[:, 0] < w) & (xy[:, 1] < h)
    if mask is not None:
        x, y = xy[valid].long().T
        valid[torch.where(valid)[0]] = mask[y, x]
    return valid


def select_candidates(count, detect, flows, intrinsics, cfg):
    """Integrate motion, retaining only two flows to re-seed after a crossing."""
    frames = [detect(0)]
    origin = xy = frames[0].keypoints_2d
    reference = 0
    visible = torch.ones(len(xy), dtype=torch.bool)
    previous = None
    for i, flow in enumerate(flows, start=1):
        xy, valid = flow(xy)
        visible &= valid
        score = motion_score(origin, xy, visible, intrinsics[reference], intrinsics[i],
                             cfg.motion_threshold)
        last = frames[-1].frame_idx
        if cfg.max_interval and i - last >= cfg.max_interval:
            selected = i
        elif score > cfg.keyframe_threshold:
            # Stay one source frame before the crossing when there was a stable pair.
            selected = i - 2 if i - 2 >= reference else i - 1
            if selected <= last:
                selected = last + 1
        else:
            previous = flow
            continue
        frames.append(detect(selected))
        xy = frames[-1].keypoints_2d
        visible = torch.ones(len(xy), dtype=torch.bool)
        if selected == i - 2:
            xy, valid = previous(xy)
            visible &= valid
        if selected < i:
            xy, valid = flow(xy)
            visible &= valid
        origin, reference, previous = xy, i, flow
    if frames[-1].frame_idx != count - 1:
        frames.append(detect(count - 1))
    return frames


def point_flow(model, layer, features, source_size, target_size, mask):
    def predict(xy):
        if not len(xy):
            return xy, torch.empty(0, dtype=torch.bool)
        query = xy.cuda()
        normalized = query / query.new_tensor(source_size[::-1]) * 2 - 1
        target, confidence = model.run_head(layer, normalized[None], *features)
        xy = ((target[0] + 1) * .5 * query.new_tensor(target_size[::-1])).cpu()
        # A low score alone does not count as motion during keyframing.
        return xy, in_bounds(xy, target_size, mask) & confidence[0].cpu().isfinite()
    return predict


@torch.inference_mode()
def video_candidates(dataset, intrinsics, tracking, config):
    from flexglue import FlexGlue
    from lightglue import ALIKED

    kwargs = {} if config.weights is None else {'weights': config.weights}
    model = FlexGlue(n_layers=tracking.flexglue_layers, refine=False, **kwargs).eval().cuda()
    detector = ALIKED(model_name='aliked-n16', max_num_keypoints=tracking.detect_keypoints,
                      detection_threshold=.2, nms_radius=5).eval().cuda()
    frames = []
    for i, item in enumerate(dataset.images):
        camera = dataset.cameras[item.cam_idx]
        frames.append(Frame(frame_idx=i, frame_path=item.image_path, cam_idx=item.cam_idx,
                            mask_path=item.mask_path, depth_path=item.depth_path,
                            image_size=(camera.height, camera.width)))

    def detect(index):
        frame = frames[index]
        rgb = video_image(frame, long_side=tracking.detection_resize, upscale=False).cuda()
        _, heatmap = detector.extract_dense_map(rgb)
        points = detector.dkd(heatmap, sub_pixel=False)[0][0].cpu()
        wh = torch.tensor(rgb.shape[-2:][::-1])
        xy = ((points + 1) * .5 * (wh - 1) + .5) * (torch.tensor(frame.image_size[::-1]) / wh)
        frame.keypoints_2d = xy[in_bounds(xy, frame.image_size, read_mask(frame))]
        return frame

    def flows():
        shape = (config.feature_resize,) * 2
        options = model.resolve_conf({'n_layers': tracking.flexglue_layers,
                                      'early_stop_decay': None, 'min_covisibility': 0.})

        def encode(batch):
            images = torch.cat([video_image(f, square=config.feature_resize) for f in batch]).cuda()
            return model.descriptor({'image': images}, resize=shape)['features']

        last = encode(frames[:1])
        step = tracking.keyframe_batch_size
        for start in tqdm(range(1, len(frames), step), desc='Select keyframes'):
            batch = frames[start:start + step]
            following = encode(batch)
            source = torch.cat([last, following[:-1]])
            context = model.decode_pair({'features': source}, {'features': following}, options)
            last = following[-1:]
            for offset, frame in enumerate(batch):
                features = tuple(x[offset:offset+1] for x in context.direction(0))
                source_size = frames[frame.frame_idx - 1].image_size
                yield point_flow(model, context.layer, features, source_size, frame.image_size, read_mask(frame))

    return select_candidates(len(frames), detect, flows(), intrinsics, tracking)
