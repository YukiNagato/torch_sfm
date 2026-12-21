"""Transitive correspondences and non-local loop closure for ordered frames."""
import numpy as np
import torch
from tqdm import tqdm

from .base import Matches
from .dense import rgb_tensor
from .multiflow import FlowMatcher
from .video_keyframes import video_image


def transitive_matches(frames, temporal, minimum):
    """Follow consecutive one-to-one feature IDs until too few tracks remain."""
    result = {}
    for i in range(len(frames) - 1):
        ids = torch.arange(len(frames[i].keypoints_2d))
        source = ids
        confidence = torch.ones(len(ids))
        for j in range(i+1, len(frames)):
            direct = temporal.get((j-1, j))
            if direct is None:
                break
            rows = ids.new_full((len(frames[j-1].keypoints_2d),), -1)
            rows[direct.indices[:, 0]] = torch.arange(len(direct.indices))
            index = rows[ids]
            valid = index >= 0
            source, index = source[valid], index[valid]
            if len(index) < minimum:
                break
            ids = direct.indices[index, 1]
            confidence = torch.minimum(confidence[valid], direct.scores[index])
            result[i, j] = Matches(torch.stack([source, ids], 1), confidence)
    return result


@torch.inference_mode()
def megaloc_descriptors(frames):
    from torchvision.transforms.functional import normalize

    model = torch.hub.load('gmberton/MegaLoc:5fe0dd697c4a70ba3e23607f6716ab3c606b16db',
                           'get_trained_model', trust_repo=True).eval().cuda()
    features = []
    for frame in tqdm(frames, desc='Retrieve loops'):
        image = video_image(frame, long_side=1024).cuda()
        features.append(model(normalize(image, [.485, .456, .406], [.229, .224, .225]))[0].cpu())
    # Match the FP16 descriptor cache, then accumulate similarities in FP32.
    return torch.stack(features).half()


def retrieval_pairs(features, temporal, cfg):
    """Filter tracked pairs before top-k, then apply NMS over both ordered endpoints."""
    n = len(features)
    descriptors = features.float()
    similarity = descriptors @ descriptors.T
    similarity.fill_diagonal_(-torch.inf)
    excluded_hops = cfg.hops if cfg.extend_matches else (1,)
    for hop in excluded_hops:
        if hop < n:
            similarity.diagonal(hop).fill_(-torch.inf)
            similarity.diagonal(-hop).fill_(-torch.inf)
    for (i, j), match in temporal.items():
        if len(match.indices) > cfg.loop_max_shared:
            similarity[i, j] = similarity[j, i] = -torch.inf
    ids = similarity.argsort(descending=True, stable=True)[:, :cfg.loop_neighbors]
    scores = similarity.gather(1, ids)
    candidates = set()
    for i, col in torch.nonzero(scores >= cfg.loop_min_similarity).tolist():
        j = int(ids[i, col])
        candidates.add((min(i, j), max(i, j)))
    pairs, blocked = [], set()
    offsets = range(-cfg.loop_radius, cfg.loop_radius+1)
    for i, j in sorted(candidates, key=lambda p: (-float(similarity[p]), p)):
        if (i, j) not in blocked:
            pairs.append((i, j))
            blocked.update((i+a, j+b) for a in offsets for b in offsets)
    return sorted(pairs)


def assign_loop(target, prediction, threshold, max_distance):
    from scipy.spatial import cKDTree

    xy, confidence = prediction[:2]
    rows = torch.where((confidence > threshold) & xy.isfinite().all(-1))[0]
    distance, nearest = cKDTree(target.numpy()).query(xy[rows].numpy(), distance_upper_bound=max_distance)
    keep = np.isfinite(distance)
    rows, nearest = rows[keep], nearest[keep]
    order = np.lexsort((rows.numpy(), -confidence[rows].numpy(), nearest))
    chosen = order[np.unique(nearest[order], return_index=True)[1]]
    chosen = chosen[rows[chosen].numpy().argsort()]
    indices = torch.stack([rows[chosen], torch.from_numpy(nearest[chosen])], 1)
    return Matches(indices, confidence[indices[:, 0]])


def unoccupied(match, existing):
    """Never reassign a source or target already in a sequential track."""
    if existing is None:
        return match
    keep = ~torch.isin(match.indices[:, 0], existing.indices[:, 0])
    keep &= ~torch.isin(match.indices[:, 1], existing.indices[:, 1])
    return Matches(match.indices[keep], match.scores[keep])


def _tracked_assignment(target, prediction, cfg, existing):
    match = assign_loop(target, prediction, cfg.min_confidence, cfg.loop_max_error)
    keep = match.scores.half() > cfg.min_confidence
    return unoccupied(Matches(match.indices[keep], match.scores[keep]), existing)


def _retrieved_assignment(target, prediction, counts, cfg, existing):
    # Preserve the assignment on tracked IDs before introducing loop-only features.
    n, m = counts
    tracked = _tracked_assignment(target[:m], tuple(v[:n] for v in prediction), cfg, existing)
    full = assign_loop(target, prediction, cfg.min_confidence, cfg.loop_max_error)
    keep = (full.indices[:, 0] >= n) | (full.indices[:, 1] >= m)
    extra = unoccupied(Matches(full.indices[keep], full.scores[keep]), existing)
    extra = unoccupied(extra, tracked)
    return Matches(torch.cat([tracked.indices, extra.indices]), torch.cat([tracked.scores, extra.scores]))


@torch.inference_mode()
def match_loops(frames, temporal, cfg, proposals):
    tracking = cfg.tracking
    loops = {}
    counts = proposals.tracked_counts
    for pair, prediction in proposals.predictions.items():
        target = frames[pair[1]].keypoints_2d[:counts[pair[1]]]
        match = _tracked_assignment(target, prediction, tracking, temporal.get(pair))
        if len(match.indices):
            loops[pair] = match
    if not tracking.loop_neighbors or len(frames) < 3:
        return loops
    pairs = retrieval_pairs(megaloc_descriptors(frames), temporal, tracking)
    if not pairs:
        return loops
    if cfg.loop_matcher == 'romav2':
        from .video_roma import RoMaVideoMatcher
        roma = RoMaVideoMatcher(cfg.romav2)
        for frame in frames:
            frame.image = roma.prepare(rgb_tensor(frame.frame_path).float() / 255.)
    else:
        matcher = FlowMatcher(tracking, cfg.flexglue, cfg.flexglue.n_layers)
    for i, j in tqdm(pairs, desc='Match loops'):
        a, b = frames[i], frames[j]
        if cfg.loop_matcher == 'romav2':
            match = unoccupied(roma.match(a, b), temporal.get((i, j)))
        else:
            prediction = matcher.predict(a, b, a.keypoints_2d)
            while len(matcher.cache) > min(8, cfg.flexglue.gpu_cache_images):
                matcher.cache.popitem(last=False)
            if prediction is None:
                continue
            match = _retrieved_assignment(b.keypoints_2d, prediction, (counts[i], counts[j]),
                                          tracking, temporal.get((i, j)))
        if len(match.indices):
            loops[i, j] = match
    for frame in frames:
        frame.image = None
    return loops


def merge_matches(temporal, loops):
    matches = temporal | loops
    for pair in temporal.keys() & loops.keys():
        a, b = temporal[pair], loops[pair]
        matches[pair] = Matches(torch.cat([a.indices, b.indices]), torch.cat([a.scores, b.scores]))
    return matches


def verified_loop_masks(edges, loops):
    """Track loop provenance through inlier selection and reordering."""
    masks = {}
    for pair in edges.keys() & loops.keys():
        indices = edges[pair].matches.indices
        source = loops[pair].indices[:, 0].to(indices.device)
        mask = torch.isin(indices[:, 0], source)
        if mask.any():
            masks[pair] = mask
    return masks


def verify_tracks(frames, temporal, loops, intrinsics, cfg):
    """Filter the merged observations before the mapper estimates relative poses."""
    from concurrent.futures import ThreadPoolExecutor

    import pycolmap

    cameras = [
        pycolmap.Camera(model='PINHOLE', width=f.image_size[1], height=f.image_size[0],
                        params=intrinsics[f.frame_idx].tolist(), has_prior_focal_length=True)
        for f in frames
    ]
    xy = [f.keypoints_2d.double().numpy() for f in frames]
    options = pycolmap.TwoViewGeometryOptions({
        'max_H_inlier_ratio': cfg.max_H_inlier_ratio, 'min_num_inliers': cfg.min_num_inliers,
        'ransac': {'max_num_trials': 20000, 'min_inlier_ratio': .25, 'max_error': cfg.max_error},
    })
    merged = merge_matches(temporal, loops)
    pairs = sorted(p for p, m in merged.items() if len(m.indices) >= cfg.min_num_inliers)

    def verify(pair):
        i, j = pair
        rows = merged[pair].indices.numpy().astype(np.uint32)
        geometry = pycolmap.estimate_two_view_geometry(cameras[i], xy[i], cameras[j], xy[j], rows, options)
        return torch.from_numpy(geometry.inlier_matches.astype(np.int64))

    tracked, extra = {}, {}
    with ThreadPoolExecutor(max_workers=min(16, torch.get_num_threads())) as pool:
        results = pool.map(verify, pairs)
        for pair, ids in zip(pairs, tqdm(results, total=len(pairs), desc='Verify video tracks')):
            if len(ids) < cfg.min_num_inliers:
                continue
            # The two assignments have disjoint endpoints by construction.
            n = len(temporal[pair].indices) if pair in temporal else 0
            is_track = torch.isin(ids[:, 0], merged[pair].indices[:n, 0])
            for output, rows in ((tracked, ids[is_track]), (extra, ids[~is_track])):
                if len(rows):
                    output[pair] = Matches(rows, torch.ones(len(rows)))
    return tracked, extra
