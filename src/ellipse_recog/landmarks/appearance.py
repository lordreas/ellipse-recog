"""Learned appearance models, loaded lazily and cached per process (``vision`` extra).

Weights go to ``WORK_ROOT/models`` (TORCH_HOME, HF_HOME), not the home folder.

- CLIP: ``open_clip`` (default ViT-B-16, LAION-2B weights);
- DINOv2: ``transformers`` ``facebook/dinov2-small`` dense patch tokens;
- SAM: ``transformers`` ``SamModel`` with box prompts;
- SuperPoint: the LightGlue package's extractor.
"""
from __future__ import annotations

import functools
import os

import numpy as np

from ..boreas.paths import work_root

os.environ.setdefault('TORCH_HOME', str(work_root() / 'models' / 'torch'))
os.environ.setdefault('HF_HOME', str(work_root() / 'models' / 'hf'))

CLIP_WEIGHTS = {'ViT-B-16': 'laion2b_s34b_b88k', 'ViT-L-14': 'laion2b_s32b_b82k'}


def torch_device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@functools.lru_cache(maxsize=None)
def clip_model(name: str = 'ViT-B-16'):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=CLIP_WEIGHTS[name])
    model = model.eval().to(torch_device()).half()
    tok = open_clip.get_tokenizer(name)
    return model, preprocess, tok


def clip_images(images: list[np.ndarray], name: str = 'ViT-B-16') -> np.ndarray:
    """CLIP image embeddings (N, D), L2-normalised, for RGB uint8 crops of any size."""
    import torch
    from PIL import Image
    if not images:
        return np.zeros((0, 512), np.float32)
    model, preprocess, _ = clip_model(name)
    out = []
    with torch.no_grad():
        for s in range(0, len(images), 256):
            batch = torch.stack([preprocess(Image.fromarray(im)) for im in images[s:s + 256]])
            f = model.encode_image(batch.to(torch_device()).half()).float()
            out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def clip_crops(image: np.ndarray, kp: np.ndarray, size: int, name: str = 'ViT-B-16') -> np.ndarray:
    h, w = image.shape[:2]
    half = size // 2
    crops = []
    for u, v in np.round(kp).astype(int):
        x0, y0 = np.clip(u - half, 0, w - size), np.clip(v - half, 0, h - size)
        crops.append(np.ascontiguousarray(image[y0:y0 + size, x0:x0 + size]))
    return clip_images(crops, name)


@functools.lru_cache(maxsize=None)
def dino_model(name: str = 'facebook/dinov2-small'):
    from transformers import AutoModel
    return AutoModel.from_pretrained(name).eval().to(torch_device()).half()


def dino_dense(image: np.ndarray, width: int = 896, name: str = 'facebook/dinov2-small'):
    """Dense DINOv2 patch features (gh, gw, D) as a torch tensor and the pixel scale."""
    import torch
    import torch.nn.functional as F
    h, w = image.shape[:2]
    s = width / w
    gw, gh = width // 14, int(round(h * s / 14))
    x = torch.from_numpy(image).to(torch_device()).permute(2, 0, 1)[None].float() / 255
    x = F.interpolate(x, size=(gh * 14, gw * 14), mode='bilinear', align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device)[:, None, None]
    x = ((x - mean) / std).half()
    with torch.no_grad():
        out = dino_model(name)(pixel_values=x).last_hidden_state[0, 1:]
    return out.reshape(gh, gw, -1).float(), (gw * 14 / w, gh * 14 / h)


def dino_at(image: np.ndarray, kp: np.ndarray, name: str = 'facebook/dinov2-small') -> np.ndarray:
    import torch
    import torch.nn.functional as F
    feat, (sx, sy) = dino_dense(image, name=name)
    gh, gw, _ = feat.shape
    u = (kp[:, 0] * sx / 14 - 0.5) / (gw - 1) * 2 - 1
    v = (kp[:, 1] * sy / 14 - 0.5) / (gh - 1) * 2 - 1
    grid = torch.tensor(np.c_[u, v], dtype=torch.float32, device=feat.device)[None, None]
    out = F.grid_sample(feat.permute(2, 0, 1)[None], grid, align_corners=True)[0, :, 0].T
    return out.cpu().numpy()


@functools.lru_cache(maxsize=None)
def sam_model(name: str = 'facebook/sam-vit-base'):
    from transformers import SamModel, SamProcessor
    return SamModel.from_pretrained(name).eval().to(torch_device()), SamProcessor.from_pretrained(name)


def sam_box_masks(image: np.ndarray, boxes: np.ndarray, name: str = 'facebook/sam-vit-base') -> np.ndarray:
    """One mask (H, W) bool per box (x0, y0, x1, y1), single-mask output."""
    import torch
    model, proc = sam_model(name)
    if not len(boxes):
        return np.zeros((0,) + image.shape[:2], bool)
    inputs = proc(image, input_boxes=[boxes.tolist()], return_tensors='pt').to(torch_device())
    with torch.no_grad():
        emb = model.get_image_embeddings(inputs['pixel_values'])
        masks = []
        for s in range(0, len(boxes), 64):
            out = model(image_embeddings=emb, input_boxes=inputs['input_boxes'][:, s:s + 64], multimask_output=False)
            m = proc.image_processor.post_process_masks(out.pred_masks.cpu(), inputs['original_sizes'].cpu(),
                                                        inputs['reshaped_input_sizes'].cpu())[0]
            masks.append(m[:, 0].numpy())
    return np.concatenate(masks).astype(bool)


def object_clip(frame, members: list[np.ndarray], clip_name='ViT-B-16', sam_name='facebook/sam-vit-base',
                min_points=5, agree=0.5, margin=0.15) -> np.ndarray:
    """CLIP embedding per object of its SAM-masked image crop; NaN rows where the object is not seen."""
    T, K = frame.T_cam_lidar, frame.K
    h, w = frame.image.shape[:2]
    boxes, uvs, idx = [], [], []
    for i, pts in enumerate(members):
        pc = pts @ T[:3, :3].T + T[:3, 3]
        pc = pc[pc[:, 2] > 1.0]
        if len(pc) < min_points:
            continue
        uv = (pc @ K.T)[:, :2] / (pc @ K.T)[:, 2:]
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)]
        if len(uv) < min_points:
            continue
        lo, hi = uv.min(0), uv.max(0)
        pad = margin * (hi - lo) + 4
        boxes.append([*np.maximum(lo - pad, 0), *np.minimum(hi + pad, [w - 1, h - 1])])
        uvs.append(uv)
        idx.append(i)
    dim = 768 if 'L-14' in clip_name else 512
    out = np.full((len(members), dim), np.nan, np.float32)
    if not idx:
        return out
    boxes = np.asarray(boxes)
    masks = sam_box_masks(frame.image, boxes, sam_name)
    crops, keep = [], []
    for k, (i, uv, m, b) in enumerate(zip(idx, uvs, masks, boxes.astype(int))):
        inside = m[np.clip(uv[:, 1].astype(int), 0, h - 1), np.clip(uv[:, 0].astype(int), 0, w - 1)].mean()
        if inside < agree:
            continue
        crop = frame.image[b[1]:b[3] + 1, b[0]:b[2] + 1].copy()
        cm = m[b[1]:b[3] + 1, b[0]:b[2] + 1]
        crop[~cm] = 127
        if min(crop.shape[:2]) < 8:
            continue
        crops.append(crop)
        keep.append(i)
    if crops:
        out[keep] = clip_images(crops, clip_name)
    return out


@functools.lru_cache(maxsize=None)
def superpoint_model(max_kp: int = 2048):
    from lightglue import SuperPoint
    return SuperPoint(max_num_keypoints=max_kp).eval().to(torch_device())


@functools.lru_cache(maxsize=None)
def lightglue_model():
    from lightglue import LightGlue
    return LightGlue(features='superpoint').eval().to(torch_device())


def superpoint_features(image: np.ndarray, max_kp: int = 2048, scale: float = 0.5):
    """Keypoints (full-resolution pixels), scores and descriptors (N, 256)."""
    import cv2
    import torch
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else image
    x = torch.from_numpy(small).to(torch_device()).permute(2, 0, 1).float() / 255
    with torch.no_grad():
        f = superpoint_model(max_kp).extract(x)
    kp = f['keypoints'][0].cpu().numpy() / scale
    return kp, f['keypoint_scores'][0].cpu().numpy(), f['descriptors'][0].cpu().numpy()
