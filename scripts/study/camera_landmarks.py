"""Camera landmark study, step C1: model outputs and landmark candidates from one image, cached.

Usage (project environment; ``env -u PYTHONPATH uv run python scripts/study/camera_landmarks.py CMD``):

    frames                 frame table: validation queries of A, B, B2, C, D + map frames within 100 m
    lidar                  LiDAR points in the camera view, per-image monocular depth scale
    sem                    Mask2Former (Swin-L, Mapillary Vistas panoptic): segments + per-pixel class
    sam                    Segment Anything (ViT-B) automatic masks (image + 3 crops, own implementation)
    sp                     SuperPoint keypoints (2048 at half resolution, as image_corners.py)
    dino                   DINOv2-small dense features (for the step C2 preview)
    build TYPE [TYPE ...]  landmarks of a type for every frame -> camlm/lmf/<TYPE>/ and camlm/lm/<TYPE>.npz
    collect TYPE           only collect the per-frame files into camlm/lm/<TYPE>.npz

Landmark types (``build``): ``sam`` (every SAM mask), ``sem`` (Mask2Former segments: object instances,
region classes split into connected components), ``corners`` (SuperPoint keypoints, class and
smallest SAM segment attached), ``ground`` (lane-marking ends and compact ground marks in a top-down
view), ``vlines`` (vertical image edges, not in the brief: the facade candidate), ``monoobj`` (the
present ``mono_objects`` and the LiDAR objects of the camera view as reference). All sub-commands
skip frames already cached; ``--part i --parts n`` shards the frames over workers.
Each landmark carries positions from three depth sources:
``lidar`` (LiDAR points projected into the image), ``mono`` (cached monocular depth times the
per-image median LiDAR / model ratio) and ``monoraw`` (model scale), each with six position
estimators (``ESTIMATORS``: median 3D point, foot, mask centre at the median depth, middle of the
LiDAR objects' height window, ground depth at the mask's lowest pixels, and that raised to the
height window); the measurement (``redetect.py``) selects subsets by class, size and score.

Models and licences: Mask2Former weights: model card licence "other" (upstream code MIT), trained on
Mapillary Vistas v1.2 (CC BY-NC-SA 4.0, research use); SAM ViT-B Apache 2.0; SuperPoint (LightGlue
package): weights under the Magic Leap non-commercial licence; DINOv2 Apache 2.0.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camlm  # noqa: E402
from camlm import ROOT, WORK_HW, cache, save_npz  # noqa: E402

M2F = 'facebook/mask2former-swin-large-mapillary-vistas-panoptic'
M2F_WIDTH = 1632                       # inference width (full image 2448); height 1360
ESTIMATORS = ('median', 'foot', 'center', 'mid', 'gfoot', 'gmid')
SOURCES = ('lidar', 'mono', 'monoraw')

# Mapillary Vistas v1.2 class groups
MOVABLE = {0, 1, 19, 20, 21, 22, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64}
SKY = {27}
THIN = {44, 45, 47}                                  # street light, pole, utility pole
SIGN = {46, 48, 49, 50}                              # sign frame, traffic light, sign back / front
STATIC_OBJ = {32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 51}   # banner ... trash can
GROUND_MARK = {23, 24, 36, 41}                       # lane marking crosswalk / general, catch basin, manhole
ROAD = {7, 8, 10, 13, 14, 23, 24, 36, 41, 43}        # drivable surface incl. markings
STRUCT = {2, 3, 4, 5, 6, 16, 17, 18}                 # curb, fence, guard rail, barrier, wall, bridge, building, tunnel
VEG = {30, 29}
GROUND_CLS = ROAD | {2, 9, 11, 15, 28, 29}               # surfaces a foot can stand on


def todo(stage: str, df):
    return [r for _, r in df.iterrows() if not cache(stage, r['uid']).exists()]


def shard(rows, a):
    return rows[a.part::a.parts]


# ---- lidar ----------------------------------------------------------------------------------
def stage_lidar(a):
    df = camlm.frames()
    L = camlm.Loader()
    rows = shard(todo('lidar', df), a)
    t0 = time.time()
    for k, row in enumerate(rows):
        rec = L.record(row, with_image=False)
        f = rec.frame
        T = f.T_cam_lidar
        pc = f.points.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
        ok = pc[:, 2] > 1.0
        uvw = pc[ok] @ f.K.T
        uv = uvw[:, :2] / uvw[:, 2:]
        H, W = camlm.FULL_HW
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        uv, z, xyz = uv[inside], pc[ok][inside, 2], f.points[ok][inside]
        d, _ = camlm.load_depth(row['uid'])
        h, w = d.shape
        zm = d[np.minimum((uv[:, 1] * h / H).astype(int), h - 1), np.minimum((uv[:, 0] * w / W).astype(int), w - 1)]
        good = np.isfinite(zm) & (zm > 1.0) & (z < 60)
        scale = float(np.median(z[good] / zm[good])) if good.sum() >= 100 else np.nan
        save_npz(cache('lidar', row['uid']), uv=uv.astype(np.float32), z=z.astype(np.float32),
                 xyz=xyz.astype(np.float32), ring=f.ring[ok][inside], scale=np.float64(scale),
                 n_scan=np.int64(len(f.points)))
        if k % 50 == 0:
            print(f'lidar {k}/{len(rows)} {time.time() - t0:.0f} s', flush=True)


# ---- Mask2Former ----------------------------------------------------------------------------
def stage_sem(a):
    import torch
    import torch.nn.functional as F
    from ellipse_recog.landmarks import appearance  # noqa: F401  (sets HF_HOME under WORK_ROOT)
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    df = camlm.frames()
    rows = shard(todo('sem', df), a)
    proc = AutoImageProcessor.from_pretrained(M2F)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(M2F).eval().cuda().half()
    L = camlm.Loader()
    mean = torch.tensor(proc.image_mean, device='cuda')[:, None, None]
    std = torch.tensor(proc.image_std, device='cuda')[:, None, None]
    Hin = int(round(M2F_WIDTH * camlm.FULL_HW[0] / camlm.FULL_HW[1] / 32)) * 32
    t0 = time.time()
    for k, row in enumerate(rows):
        img = L.image(row)
        x = torch.from_numpy(img).cuda().permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, size=(Hin, M2F_WIDTH), mode='bilinear', antialias=True, align_corners=False)
        x = ((x - mean) / std).half()
        with torch.no_grad():
            out = model(pixel_values=x)
        out.class_queries_logits = out.class_queries_logits.float()
        out.masks_queries_logits = out.masks_queries_logits.float()
        with torch.no_grad():
            sem = proc.post_process_semantic_segmentation(out, target_sizes=[WORK_HW])[0]
            pan = proc.post_process_panoptic_segmentation(out, threshold=0.5, mask_threshold=0.5,
                                                          overlap_mask_area_threshold=0.8, label_ids_to_fuse=set(),
                                                          target_sizes=[WORK_HW])[0]
        seg = pan['segmentation'].cpu().numpy().astype(np.int16)
        info = pan['segments_info']
        ids = np.array([s['id'] for s in info], np.int16)
        lab = np.array([s['label_id'] for s in info], np.int16)
        score = np.array([s['score'] for s in info], np.float32)
        save_npz(cache('sem', row['uid']), sem=sem.cpu().numpy().astype(np.uint8), seg=seg, seg_id=ids,
                 seg_label=lab, seg_score=score)
        if k % 50 == 0:
            print(f'sem {k}/{len(rows)} {time.time() - t0:.0f} s, GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB',
                  flush=True)


# ---- SAM automatic masks --------------------------------------------------------------------
SAM_CROPS = ((0, 500, 1000, 1700), (724, 500, 1724, 1700), (1448, 500, 2448, 1700))   # full-res x0, y0, x1, y1


def _sam_view(model, proc, image, box, grid, batch, iou_min, stab_min, min_area_lr, nms_iou):
    """Masks of one view (the image or a crop): low-resolution logits filtered as SAM's generator does,
    box NMS, survivors upsampled into the work-resolution frame. Returns masks (M, 840, 1008) bool on
    the GPU, predicted IoU, stability, work-resolution boxes."""
    import torch
    import torch.nn.functional as F
    import torchvision
    x0, y0, x1, y1 = box
    sub = image[y0:y1, x0:x1]
    H, W = sub.shape[:2]
    s = 1024 / max(H, W)
    lh, lw = int(round(H * s)) // 4, int(round(W * s)) // 4
    with torch.no_grad():
        emb = model.get_image_embeddings(proc(sub, return_tensors='pt')['pixel_values'].cuda())
    g = (np.arange(grid) + 0.5) / grid
    pts = torch.tensor(np.stack(np.meshgrid(g * W, g * H), -1).reshape(-1, 2) * s, dtype=torch.float32, device='cuda')
    ar_h, ar_w = torch.arange(lh, device='cuda'), torch.arange(lw, device='cuda')
    full = (x0, y0, x1, y1) == (0, 0, image.shape[1], image.shape[0])
    # a mask that touches an inner crop edge is cut by the crop (SAM's generator drops those too)
    inner = [x0 > 0, y0 > 0, x1 < image.shape[1], y1 < image.shape[0]]
    L, I, S, B = [], [], [], []
    for b in range(0, len(pts), batch):
        p = pts[b:b + batch]
        with torch.no_grad():
            out = model(image_embeddings=emb, input_points=p[None, :, None, :],
                        input_labels=torch.ones(1, len(p), 1, dtype=torch.long, device='cuda'), multimask_output=True)
        lg = out.pred_masks[0].flatten(0, 1)[:, :lh, :lw]
        iou = out.iou_scores[0].flatten()
        pos = lg > 0
        area = pos.flatten(1).sum(1)
        stab = (lg > 1).flatten(1).sum(1) / (lg > -1).flatten(1).sum(1).clamp(min=1)
        ok = (iou > iou_min) & (stab > stab_min) & (area >= min_area_lr)
        if not ok.any():
            continue
        lg, pos = lg[ok], pos[ok]
        ys, xs = pos.any(2), pos.any(1)
        bx = torch.stack([torch.where(xs, ar_w, lw).min(1).values, torch.where(ys, ar_h, lh).min(1).values,
                          torch.where(xs, ar_w, -1).max(1).values, torch.where(ys, ar_h, -1).max(1).values], 1)
        if not full:
            cut = torch.zeros(len(bx), dtype=torch.bool, device='cuda')
            for k, (flag, col, lim) in enumerate(zip(inner, (0, 1, 2, 3), (0, 0, lw - 1, lh - 1))):
                if flag:
                    cut |= (bx[:, col] <= 0) if k < 2 else (bx[:, col] >= lim)
            if cut.all():
                continue
            lg, bx, iou, stab = lg[~cut], bx[~cut], iou[ok][~cut], stab[ok][~cut]
        else:
            iou, stab = iou[ok], stab[ok]
        L.append(lg.half())
        I.append(iou)
        S.append(stab)
        B.append(bx.float())
    if not L:
        return None
    lg, iou, stab, bx = torch.cat(L), torch.cat(I), torch.cat(S), torch.cat(B)
    keep = torchvision.ops.nms(bx, iou.float(), nms_iou)
    sx, sy = WORK_HW[1] / image.shape[1], WORK_HW[0] / image.shape[0]
    wx0, wy0 = int(round(x0 * sx)), int(round(y0 * sy))
    wx1, wy1 = int(round(x1 * sx)), int(round(y1 * sy))
    masks = torch.zeros((len(keep),) + WORK_HW, dtype=torch.bool, device='cuda')
    for c in range(0, len(keep), 64):
        k = keep[c:c + 64]
        up = F.interpolate(lg[k][:, None].float(), size=(wy1 - wy0, wx1 - wx0), mode='bilinear', align_corners=False)
        masks[c:c + len(k), wy0:wy1, wx0:wx1] = up[:, 0] > 0
    return masks, iou[keep].float(), stab[keep].float()


def sam_amg(image, grid=48, crop_grid=32, batch=128, iou_min=0.86, stab_min=0.92, nms_iou=0.7, min_area_lr=2,
            crops=SAM_CROPS):
    """Automatic masks of SAM ViT-B (own implementation of SamAutomaticMaskGenerator): the whole image
    with a grid x grid point grid plus three overlapping crops of the band between horizon and hood
    (about 2.2 times the resolution) with crop_grid x crop_grid points; three masks per point, predicted
    IoU and stability filters, box NMS per view and across views. No hole filling.
    Returns masks (M, 840, 1008) bool, predicted IoU, stability."""
    import torch
    import torchvision
    from ellipse_recog.landmarks.appearance import sam_model
    model, proc = sam_model()
    views = [((0, 0, image.shape[1], image.shape[0]), grid)] + [(c, crop_grid) for c in crops]
    M, I, S = [], [], []
    for box, g in views:
        r = _sam_view(model, proc, image, box, g, batch, iou_min, stab_min, min_area_lr, nms_iou)
        if r is not None:
            M.append(r[0]); I.append(r[1]); S.append(r[2])
    if not M:
        return np.zeros((0,) + WORK_HW, bool), np.zeros(0, np.float32), np.zeros(0, np.float32)
    m, iou, stab = torch.cat(M), torch.cat(I), torch.cat(S)
    good = m.flatten(1).any(1)
    m, iou, stab = m[good], iou[good], stab[good]
    hw = torch.arange(WORK_HW[0], device='cuda'), torch.arange(WORK_HW[1], device='cuda')
    ys, xs = m.any(2), m.any(1)
    bx = torch.stack([torch.where(xs, hw[1], 10 ** 5).min(1).values, torch.where(ys, hw[0], 10 ** 5).min(1).values,
                      torch.where(xs, hw[1], -1).max(1).values, torch.where(ys, hw[0], -1).max(1).values], 1).float()
    keep = torchvision.ops.nms(bx, iou, nms_iou)
    return m[keep].cpu().numpy(), iou[keep].cpu().numpy(), stab[keep].cpu().numpy()


def stage_sam(a):
    import torch
    df = camlm.frames()
    rows = shard(todo('sam', df), a)[::-1 if a.reverse else 1]
    L = camlm.Loader()
    t0 = time.time()
    for k, row in enumerate(rows):
        if cache('sam', row['uid']).exists():              # another worker did it
            continue
        img = L.image(row)
        m, iou, stab = sam_amg(img, grid=a.grid, batch=a.batch)
        boxes, bits, offs = camlm.pack_masks(m)
        save_npz(cache('sam', row['uid']), boxes=boxes, bits=bits, offs=offs, iou=iou, stab=stab,
                 area=m.reshape(len(m), -1).sum(1).astype(np.int32))
        if k % 25 == 0:
            print(f'sam {k}/{len(rows)} {time.time() - t0:.0f} s, {len(m)} masks, '
                  f'GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)


# ---- SuperPoint, DINOv2 ---------------------------------------------------------------------
def stage_sp(a):
    from ellipse_recog.landmarks.appearance import superpoint_features
    df = camlm.frames()
    rows = shard(todo('sp', df), a)
    L = camlm.Loader()
    t0 = time.time()
    for k, row in enumerate(rows):
        kp, score, _ = superpoint_features(L.image(row), 2048, 0.5)
        save_npz(cache('sp', row['uid']), kp=kp.astype(np.float32), score=score.astype(np.float32))
        if k % 100 == 0:
            print(f'sp {k}/{len(rows)} {time.time() - t0:.0f} s', flush=True)


def stage_dino(a):
    from ellipse_recog.landmarks.appearance import dino_dense
    df = camlm.frames()
    rows = shard(todo('dino', df), a)
    L = camlm.Loader()
    t0 = time.time()
    for k, row in enumerate(rows):
        f, (sx, sy) = dino_dense(L.image(row))
        save_npz(cache('dino', row['uid']), feat=f.cpu().numpy().astype(np.float16), sx=sx, sy=sy)
        if k % 100 == 0:
            print(f'dino {k}/{len(rows)} {time.time() - t0:.0f} s', flush=True)


# ---- landmark building ----------------------------------------------------------------------
class Ctx:
    """Everything one frame's landmark builders need: depth map, LiDAR points in the view, classes."""

    def __init__(self, row, L: camlm.Loader):
        self.row, self.uid = row, row['uid']
        K, self.T = L.calib(row)
        self.K, self.Kd = K, camlm.work_K(K)
        d, sky = camlm.load_depth(self.uid)
        self.depth = d
        self.dvalid = np.isfinite(d) & (d > 1.0) & ~sky
        z = np.load(cache('lidar', self.uid))
        self.scale = float(z['scale'])
        self.l_uv, self.l_z = z['uv'], z['z'].astype(np.float64)
        self.l_q = camlm.lidar_to_q(z['xyz'].astype(np.float64), self.T)
        H, W = camlm.FULL_HW
        self.l_u = np.minimum((self.l_uv[:, 0] * WORK_HW[1] / W).astype(int), WORK_HW[1] - 1)
        self.l_v = np.minimum((self.l_uv[:, 1] * WORK_HW[0] / H).astype(int), WORK_HW[0] - 1)
        z = np.load(cache('sem', self.uid))
        self.sem, self.seg, self.seg_id, self.seg_label, self.seg_score = (z['sem'], z['seg'], z['seg_id'],
                                                                           z['seg_label'], z['seg_score'])
        self.ground = np.isin(self.sem, list(GROUND_CLS))
        self.l_uw = self.l_uv[:, 0].astype(np.float64) * WORK_HW[1] / W        # work-resolution pixel (float)
        self.l_vw = self.l_uv[:, 1].astype(np.float64) * WORK_HW[0] / H
        self.l_ground = self.ground[self.l_v, self.l_u]

    def foot_depth(self, uf, vf, src):
        """Depth of the ground at work pixel (uf, vf) from the ground pixels around it: for a ground
        plane 1/z is linear in the pixel coordinates; fitted with one outlier rejection pass."""
        H, W = WORK_HW
        r0, r1, c0, c1 = max(int(vf) - 8, 0), min(int(vf) + 13, H), max(int(uf) - 40, 0), min(int(uf) + 41, W)
        if src == 'lidar':
            m = (self.l_v >= r0) & (self.l_v < r1) & (self.l_u >= c0) & (self.l_u < c1) & self.l_ground
            u, v, z = self.l_uw[m], self.l_vw[m], self.l_z[m]
            need = 3
        else:
            gv, gu = np.nonzero(self.ground[r0:r1, c0:c1] & self.dvalid[r0:r1, c0:c1])
            gv, gu = gv + r0, gu + c0
            u, v, z = gu + 0.5, gv + 0.5, self.depth[gv, gu].astype(np.float64)
            need = 20
        if len(z) < need:
            return np.nan
        A = np.c_[u - uf, v - vf, np.ones(len(z))] if len(z) >= 2 * need and np.ptp(u) > 5 else np.c_[v - vf, np.ones(len(z))]
        y = 1.0 / z
        ok = np.ones(len(z), bool)
        for _ in range(2):
            sol, *_ = np.linalg.lstsq(A[ok], y[ok], rcond=None)
            r = np.abs(A @ sol - y)
            ok = r <= max(3 * np.median(r[ok]), 1e-4)
            if ok.sum() < need:
                return np.nan
        return 1.0 / sol[-1] if sol[-1] > 1e-3 else np.nan

    def mono_q(self, v, u, scale=1.0):
        """q coordinates (camera-centred, LiDAR axes) and camera depth of work pixels with valid depth."""
        ok = self.dvalid[v, u]
        v, u = v[ok], u[ok]
        zc = self.depth[v, u].astype(np.float64) * scale
        return camlm.cam_to_q(camlm.rays(self.Kd, u, v) * zc[:, None], self.T), zc

    def lidar_in(self, v, u):
        """Indices of the LiDAR points whose work pixel lies in the pixel set."""
        if not len(v):
            return np.zeros(0, int)
        x0, x1, y0, y1 = u.min(), u.max() + 1, v.min(), v.max() + 1
        sel = np.flatnonzero((self.l_u >= x0) & (self.l_u < x1) & (self.l_v >= y0) & (self.l_v < y1))
        if not len(sel):
            return sel
        m = np.zeros((y1 - y0, x1 - x0), bool)
        m[v - y0, u - x0] = True
        return sel[m[self.l_v[sel] - y0, self.l_u[sel] - x0]]

    def to_lidar(self, q, scale=1.0):
        return camlm.q_to_lidar(q, self.T, scale)


def estimate(Q, zc, uc, vc, Kd, T, min_n):
    """Positions (4 estimators x 3, q coordinates) and median camera depth of a mask's 3D points.

    The nearest surface is kept (depth <= 1.3 x the 25th percentile): background seen through or
    beside a thin object and LiDAR points the camera does not see (parallax) are dropped.
    median = component-wise median; foot = median x, y and the 5th percentile height;
    center = mask pixel centroid at the median depth; mid = median x, y and the middle of the
    height window that the LiDAR objects use (0.3 to 6 m above the foot)."""
    out = np.full((len(ESTIMATORS), 3), np.nan)          # gfoot, gmid are filled by mask_rows
    if len(Q) < min_n:
        return out, np.nan, 0
    keep = zc <= 1.3 * np.quantile(zc, 0.25)
    Q, zc = Q[keep], zc[keep]
    if len(Q) < min_n:
        return out, np.nan, 0
    med = np.median(Q, 0)
    zlo, zhi = np.percentile(Q[:, 2], [5, 95])
    zm = float(np.median(zc))
    out[0] = med
    out[1] = [med[0], med[1], zlo]
    out[2] = camlm.cam_to_q(camlm.rays(Kd, np.array([uc]), np.array([vc])) * zm, T)[0]
    out[3] = [med[0], med[1], 0.5 * (zlo + 0.3 + min(zhi, zlo + 6.0))]
    return out, zm, len(Q)


def mask_rows(ctx: Ctx, masks, extra: dict) -> dict:
    """One landmark per pixel set (v, u): positions from the three depth sources, class, extents."""
    n = len(masks)
    pos = np.full((n, len(SOURCES), len(ESTIMATORS), 3), np.nan, np.float32)
    zmed = np.full((n, len(SOURCES)), np.nan, np.float32)
    npts = np.zeros((n, len(SOURCES)), np.int32)
    uv = np.zeros((n, 2), np.float32)
    ext = np.zeros((n, 2), np.float32)
    cls = np.zeros(n, np.int16)
    cfrac = np.zeros(n, np.float32)
    area = np.zeros(n, np.int32)
    border = np.zeros(n, bool)
    foot_uv = np.full((n, 2), np.nan, np.float32)
    H, W = WORK_HW
    gi, mi = ESTIMATORS.index('gfoot'), ESTIMATORS.index('gmid')
    for i, (v, u) in enumerate(masks):
        area[i] = len(v)
        uc, vc = u.mean(), v.mean()
        uv[i] = [(uc + 0.5) * camlm.FULL_HW[1] / W, (vc + 0.5) * camlm.FULL_HW[0] / H]
        ext[i] = [np.percentile(u, 95) - np.percentile(u, 5) + 1, np.percentile(v, 95) - np.percentile(v, 5) + 1]
        border[i] = u.min() <= 1 or u.max() >= W - 2 or v.min() <= 1
        c = np.bincount(ctx.sem[v, u], minlength=66)
        cls[i] = int(c.argmax())
        cfrac[i] = c.max() / len(v)
        li = ctx.lidar_in(v, u)
        e, zm, k = estimate(ctx.l_q[li], ctx.l_z[li], uc, vc, ctx.Kd, ctx.T, 3)
        pos[i, 0], zmed[i, 0], npts[i, 0] = ctx.to_lidar(e), zm, k
        Q, zc = ctx.mono_q(v, u)
        if np.isfinite(ctx.scale):
            e, zm, k = estimate(Q * ctx.scale, zc * ctx.scale, uc, vc, ctx.Kd, ctx.T, 5)
            pos[i, 1], zmed[i, 1], npts[i, 1] = ctx.to_lidar(e), zm, k
        e, zm, k = estimate(Q, zc, uc, vc, ctx.Kd, ctx.T, 5)
        pos[i, 2], zmed[i, 2], npts[i, 2] = ctx.to_lidar(e), zm, k
        # gfoot: the mask's lowest pixels at the depth of the ground around them, if the mask stands on
        # the ground (ground classes right below it); gmid: gfoot raised to the middle of the LiDAR
        # objects' height window (0.3 to 6 m), with the mask's metric height at the foot depth
        vb = int(v.max())
        uf = float(np.median(u[v >= vb - 1]))
        below = ctx.sem[vb + 1:vb + 4, max(int(uf) - 2, 0):int(uf) + 3]
        if vb >= H - 3 or not below.size or np.isin(below, list(GROUND_CLS)).mean() < 0.5:
            continue
        foot_uv[i] = [(uf + 0.5) * camlm.FULL_HW[1] / W, (vb + 1.0) * camlm.FULL_HW[0] / H]
        ray = camlm.cam_to_q(camlm.rays(ctx.Kd, np.array([uf]), np.array([vb + 0.5])), ctx.T)[0]
        for si, src in enumerate(SOURCES):
            zf = ctx.foot_depth(uf, vb + 0.5, 'lidar' if si == 0 else 'mono')
            if not np.isfinite(zf) or (si == 1 and not np.isfinite(ctx.scale)):
                continue
            zf *= ctx.scale if si == 1 else 1.0
            qf = ray * zf
            hm = ext[i, 1] * zf / ctx.Kd[1, 1]
            pos[i, si, gi] = ctx.to_lidar(qf)
            pos[i, si, mi] = ctx.to_lidar(qf + [0, 0, 0.5 * (0.3 + min(hm, 6.0))])
    return dict(pos=pos, zmed=zmed, npts=npts, uv=uv, ext_px=ext, cls=cls, cls_frac=cfrac, area=area,
                border=border, foot_uv=foot_uv, **extra)


def point_rows(ctx: Ctx, kp_full, extra: dict, lidar_xyz=None) -> dict:
    """One landmark per image point: LiDAR depth as image_corners.lift, monocular depth = median of the
    nearest surface in a 5 x 5 work-pixel window. All estimators are the same point."""
    n = len(kp_full)
    H, W = WORK_HW
    u = np.clip((kp_full[:, 0] * W / camlm.FULL_HW[1]).astype(int), 0, W - 1)
    v = np.clip((kp_full[:, 1] * H / camlm.FULL_HW[0]).astype(int), 0, H - 1)
    pos = np.full((n, len(SOURCES), len(ESTIMATORS), 3), np.nan, np.float32)
    zmed = np.full((n, len(SOURCES)), np.nan, np.float32)
    if lidar_xyz is None:
        from ellipse_recog.landmarks.image_corners import lift
        from types import SimpleNamespace
        fr = SimpleNamespace(K=ctx.K, T_cam_lidar=ctx.T)
        lidar_xyz = lift(fr, kp_full.astype(np.float64), 6.0, 0.08, proj=(ctx.l_uv.astype(np.float64), ctx.l_z))
    ok = np.isfinite(lidar_xyz).all(1)
    q = camlm.lidar_to_q(lidar_xyz, ctx.T)
    pos[:, 0] = ctx.to_lidar(q)[:, None, :]
    zmed[ok, 0] = (q[ok] @ ctx.T[:3, :3].T)[:, 2]
    zw = np.full(n, np.nan)
    for i in range(n):
        y0, x0 = max(v[i] - 2, 0), max(u[i] - 2, 0)
        w = ctx.depth[y0:v[i] + 3, x0:u[i] + 3][ctx.dvalid[y0:v[i] + 3, x0:u[i] + 3]]
        if len(w):
            zw[i] = np.median(w[w <= 1.08 * w.min()])
    good = np.isfinite(zw)
    ray = np.c_[(kp_full[:, 0] - ctx.K[0, 2]) / ctx.K[0, 0], (kp_full[:, 1] - ctx.K[1, 2]) / ctx.K[1, 1], np.ones(n)]
    qr = camlm.cam_to_q(ray * zw[:, None], ctx.T)
    if np.isfinite(ctx.scale):
        pos[good, 1] = ctx.to_lidar(qr[good] * ctx.scale)[:, None, :]
        zmed[good, 1] = zw[good] * ctx.scale
    pos[good, 2] = ctx.to_lidar(qr[good])[:, None, :]
    zmed[good, 2] = zw[good]
    return dict(pos=pos, zmed=zmed, npts=np.c_[ok, good, good].astype(np.int32), uv=kp_full.astype(np.float32),
                ext_px=np.zeros((n, 2), np.float32), cls=ctx.sem[v, u].astype(np.int16), cls_frac=np.ones(n, np.float32),
                area=np.zeros(n, np.int32), border=np.zeros(n, bool), **extra)


def sam_masks(uid):
    z = dict(np.load(cache('sam', uid)))
    return [camlm.unpack_mask(z['boxes'], z['bits'], z['offs'], i) for i in range(len(z['iou']))], z


def build_sam(ctx: Ctx):
    masks, z = sam_masks(ctx.uid)
    return mask_rows(ctx, masks, dict(score=z['iou'], stab=z['stab'], mask_id=np.arange(len(masks), dtype=np.int32)))


THINGS = THIN | SIGN | STATIC_OBJ | MOVABLE | {23}


def sem_masks(uid):
    """Mask2Former segments as landmark masks: instances of object classes as they are; segments of
    region classes (building, vegetation, fence, ...) split into connected components of at least 30
    pixels. Sky and ego vehicle are skipped."""
    import cv2
    z = np.load(cache('sem', uid))
    seg = z['seg']
    masks, score, comp = [], [], []
    for sid, lab, sc in zip(z['seg_id'], z['seg_label'], z['seg_score']):
        if lab in SKY or lab == 64:
            continue
        m = seg == sid
        if lab in THINGS:
            v, u = np.nonzero(m)
            if len(v) >= 10:
                masks.append((v, u)); score.append(sc); comp.append(0)
            continue
        n, cc = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            v, u = np.nonzero(cc == k)
            if len(v) >= 30:
                masks.append((v, u)); score.append(sc); comp.append(1)
    return masks, np.asarray(score, np.float32), np.asarray(comp, np.float32)


def build_sem(ctx: Ctx):
    masks, score, comp = sem_masks(ctx.uid)
    return mask_rows(ctx, masks, dict(score=score, stab=comp, mask_id=np.arange(len(masks), dtype=np.int32)))


def build_corners(ctx: Ctx):
    z = np.load(cache('sp', ctx.uid))
    kp, score = z['kp'].astype(np.float64), z['score']
    masks, zs = sam_masks(ctx.uid)
    # area of the smallest SAM mask that contains the keypoint (0 = none)
    small = np.zeros(WORK_HW, np.int32)
    for i in np.argsort(-zs['area']):
        v, u = masks[i]
        small[v, u] = zs['area'][i]
    H, W = WORK_HW
    u = np.clip((kp[:, 0] * W / camlm.FULL_HW[1]).astype(int), 0, W - 1)
    v = np.clip((kp[:, 1] * H / camlm.FULL_HW[0]).astype(int), 0, H - 1)
    return point_rows(ctx, kp, dict(score=score.astype(np.float32), stab=small[v, u].astype(np.float32),
                                    mask_id=np.full(len(kp), -1, np.int32)))


def ground_plane(Q, zc, rng, max_d=35.0, thr=0.15, iters=200):
    """z = a x + b y + c through road points (q coordinates) between 3 and max_d metres, RANSAC."""
    r = np.hypot(Q[:, 0], Q[:, 1])
    Q = Q[(r > 3) & (r < max_d)]
    if len(Q) < 50:
        return None
    if len(Q) > 5000:
        Q = Q[rng.choice(len(Q), 5000, replace=False)]
    A = np.c_[Q[:, :2], np.ones(len(Q))]
    best, best_n = None, 0
    for _ in range(iters):
        s = rng.choice(len(Q), 3, replace=False)
        try:
            p = np.linalg.solve(A[s], Q[s, 2])
        except np.linalg.LinAlgError:
            continue
        n = int((np.abs(A @ p - Q[:, 2]) < thr).sum())
        if n > best_n:
            best, best_n = p, n
    if best is None:
        return None
    inl = np.abs(A @ best - Q[:, 2]) < thr
    return np.linalg.lstsq(A[inl], Q[inl, 2], rcond=None)[0]


def ray_plane(rq, plane):
    """Intersections (q coordinates) of q-frame rays with z = a x + b y + c; NaN if behind or too far."""
    a, b, c = plane
    den = rq[:, 2] - a * rq[:, 0] - b * rq[:, 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = c / den
    t[(t <= 0) | ~np.isfinite(t)] = np.nan
    return rq * t[:, None]


def build_ground(ctx: Ctx):
    """Ground marks: connected components of the lane-marking classes in the image; each component is
    put on a ground plane fitted to the road (per depth source) and gives its two ends along its major
    axis in the top-down view (if it is longer than 0.8 m and 2.5 times longer than wide) or its
    centre (compact marks: arrows, symbols, short pieces); manholes and catch basins give their centre.
    An end is dropped if it lies within 3 pixels of the image border, the ego vehicle or a movable
    object (cut, not a real end) or beyond 30 m."""
    import cv2
    rng = np.random.default_rng(0)
    H, W = WORK_HW
    road = np.isin(ctx.sem, list(ROAD))
    rv, ru = np.nonzero(road)
    planes = [None, None, None]
    li = ctx.lidar_in(rv, ru)
    planes[0] = ground_plane(ctx.l_q[li], ctx.l_z[li], rng)
    sub = rng.choice(len(rv), min(len(rv), 20000), replace=False) if len(rv) else np.zeros(0, int)
    Q, zc = ctx.mono_q(rv[sub], ru[sub])
    planes[2] = ground_plane(Q, zc, rng, thr=0.2)
    if planes[2] is not None and np.isfinite(ctx.scale):
        a, b, c = planes[2]
        planes[1] = np.array([a, b, c * ctx.scale])
    barrier = np.isin(ctx.sem, list(MOVABLE)) | (ctx.sem == 64)
    barrier[:3], barrier[-3:], barrier[:, :3], barrier[:, -3:] = True, True, True, True
    barrier = cv2.dilate(barrier.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    comps = []
    mark = np.isin(ctx.sem, [23, 24]).astype(np.uint8)
    n, cc = cv2.connectedComponents(mark, connectivity=8)
    for k in range(1, n):
        v, u = np.nonzero(cc == k)
        if len(v) >= 15:
            comps.append((v, u, 0))
    for sid, lab in zip(ctx.seg_id, ctx.seg_label):
        if lab in (36, 41):
            v, u = np.nonzero(ctx.seg == sid)
            if len(v) >= 10:
                comps.append((v, u, 1))
    rows = dict(pos=[], zmed=[], uv=[], kindc=[], comp=[], cls=[], area=[], length=[])
    fwd = ctx.T[:3, :3].T @ np.array([0, 0, 1.0])
    for ci, (v, u, kind) in enumerate(comps):
        rq = camlm.cam_to_q(camlm.rays(ctx.Kd, u, v), ctx.T)
        # per source: ground points of the component, then ends / centre
        slots = np.full((3, len(SOURCES), 3), np.nan)          # near end, far end, centre
        zs = np.full((3, len(SOURCES)), np.nan)
        pix = np.full((3, 2), np.nan)
        length = np.nan
        for si, pl in enumerate(planes):
            if pl is None:
                continue
            P = ray_plane(rq, pl)
            ok = np.isfinite(P).all(1)
            if ok.sum() < 5:
                continue
            Pk, vk, uk = P[ok], v[ok], u[ok]
            c = Pk[:, :2].mean(0)
            ev, vec = np.linalg.eigh(np.cov((Pk[:, :2] - c).T) + 1e-9 * np.eye(2))
            ax = vec[:, 1] if vec[:, 1] @ c >= 0 else -vec[:, 1]      # pointing away from the camera: end 0 = near end
            t = (Pk[:, :2] - c) @ ax
            wdt = np.ptp((Pk[:, :2] - c) @ vec[:, 0])
            L = np.ptp(t)
            if si == 0 or not np.isfinite(length):
                length = L
            rng_c = float(np.linalg.norm(Pk.mean(0)[:2]))
            dep = lambda p: float(p @ fwd)                    # camera depth of a q point
            if kind == 0 and L > 0.8 and L > 2.5 * max(wdt, 0.1):
                for e_i, sel in enumerate((t <= t.min() + 0.15, t >= t.max() - 0.15)):
                    p = np.median(Pk[sel], 0)
                    pv, pu = int(np.median(vk[sel])), int(np.median(uk[sel]))
                    if barrier[vk[sel], uk[sel]].any() or np.hypot(*p[:2]) > 30:
                        continue
                    slots[e_i, si] = p
                    zs[e_i, si] = dep(p)
                    pix[e_i] = [pu, pv]
            elif L <= 3.0 and rng_c <= 35:
                if barrier[vk, uk].any() and kind == 0:
                    continue
                p = Pk.mean(0)
                slots[2, si] = p
                zs[2, si] = dep(p)
                pix[2] = [uk.mean(), vk.mean()]
        for e_i in range(3):
            if not np.isfinite(slots[e_i]).any():
                continue
            pos = np.full((len(SOURCES), len(ESTIMATORS), 3), np.nan)
            for si in range(3):
                if np.isfinite(slots[e_i, si]).all():
                    pos[si] = ctx.to_lidar(slots[e_i, si][None])[0]          # q coordinates of every source are metric already
            rows['pos'].append(pos)
            rows['zmed'].append(zs[e_i])
            pu, pv = pix[e_i]
            rows['uv'].append([(pu + 0.5) * camlm.FULL_HW[1] / W, (pv + 0.5) * camlm.FULL_HW[0] / H])
            rows['kindc'].append(e_i if kind == 0 else 3)
            rows['comp'].append(ci)
            rows['cls'].append(int(np.bincount(ctx.sem[v, u]).argmax()))
            rows['area'].append(len(v))
            rows['length'].append(length)
    n = len(rows['pos'])
    if not n:
        return dict(pos=np.zeros((0, len(SOURCES), len(ESTIMATORS), 3), np.float32))
    out = dict(pos=np.asarray(rows['pos'], np.float32), zmed=np.asarray(rows['zmed'], np.float32),
               uv=np.asarray(rows['uv'], np.float32), cls=np.asarray(rows['cls'], np.int16),
               area=np.asarray(rows['area'], np.int32), score=np.asarray(rows['length'], np.float32),
               stab=np.asarray(rows['kindc'], np.float32), mask_id=np.asarray(rows['comp'], np.int32),
               npts=np.isfinite(np.asarray(rows['pos'])[:, :, 0, 0]).astype(np.int32),
               ext_px=np.zeros((n, 2), np.float32), cls_frac=np.ones(n, np.float32), border=np.zeros(n, bool))
    out['plane_ok'] = np.array([[p is not None for p in planes]] * n)
    return out


def build_monoobj(ctx: Ctx, L: camlm.Loader):
    """Reference: the present mono_objects (monocular depth: LiDAR-median scale and model scale) and
    LiDAR objects (ours' extractor settings) from the LiDAR points in the camera view. The three are
    separate detections: each row has a position for one source only."""
    from dataclasses import replace as dc_replace
    from ellipse_recog.landmarks.mono_objects import MonoObjects
    from ellipse_recog.landmarks.objects import Objects
    rec = L.record(ctx.row)
    f = rec.frame
    rows = []
    T = f.T_cam_lidar
    pc = f.points.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
    uvw = pc @ f.K.T
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = uvw[:, :2] / uvw[:, 2:]
    inv = (pc[:, 2] > 1.0) & (uv[:, 0] >= 0) & (uv[:, 0] < camlm.FULL_HW[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < camlm.FULL_HW[0])
    ff = dc_replace(f, points=f.points[inv], intensity=f.intensity[inv], ring=f.ring[inv])
    lid = Objects(max_footprint=4.0, min_extent_z=0.25, min_points=6, max_range=100.0).extract(ff)
    rows.append((0, lid.xyz.astype(np.float64), lid.size, lid.features.get('geom')))
    ms = MonoObjects(scale='lidar').extract(f)
    rows.append((1, ms.xyz.astype(np.float64), ms.size, ms.features.get('geom')))
    mr = MonoObjects(scale='model').extract(f)
    rows.append((2, camlm.q_to_lidar(mr.xyz.astype(np.float64), T), mr.size, mr.features.get('geom')))
    pos, zmed, uvs, src, size, geom = [], [], [], [], [], []
    for si, xyz, sz, g in rows:
        for k in range(len(xyz)):
            p = np.full((len(SOURCES), len(ESTIMATORS), 3), np.nan)
            p[si] = xyz[k]
            pos.append(p)
            pcam = T[:3, :3] @ xyz[k] + T[:3, 3]
            z = np.full(len(SOURCES), np.nan)
            z[si] = pcam[2]
            zmed.append(z)
            uvs.append((f.K @ pcam)[:2] / pcam[2] if pcam[2] > 0.5 else [np.nan, np.nan])
            src.append(si)
            size.append(sz[k])
            geom.append(g[k] if g is not None else np.full(7, np.nan))
    n = len(pos)
    if not n:
        return dict(pos=np.zeros((0, len(SOURCES), len(ESTIMATORS), 3), np.float32))
    return dict(pos=np.asarray(pos, np.float32), zmed=np.asarray(zmed, np.float32), uv=np.asarray(uvs, np.float32),
                cls=np.zeros(n, np.int16), cls_frac=np.ones(n, np.float32), area=np.zeros(n, np.int32),
                score=np.asarray(size, np.float32), stab=np.asarray(src, np.float32), mask_id=np.full(n, -1, np.int32),
                npts=(np.asarray(src)[:, None] == np.arange(3)).astype(np.int32), ext_px=np.zeros((n, 2), np.float32),
                border=np.zeros(n, bool), geom=np.asarray(geom, np.float32))


CAM_HEIGHT = 1.89            # camera above the road (median over frames of LiDAR road points, q frame); a calibration constant


def vertical_segments(image, K, T_cam_lidar, max_angle_deg=3.0, min_len=24.0):
    """Line segments (LSD at half resolution) that point at the vertical vanishing point (the LiDAR
    z axis seen by the camera), fragments of the same edge merged. Returns (M, 4) full-res x1, y1, x2, y2
    with y1 < y2 (top first)."""
    import cv2
    g = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    det = cv2.createLineSegmentDetector().detect(g)[0]
    if det is None:
        return np.zeros((0, 4))
    seg = det.reshape(-1, 4).astype(np.float64) * 2.0
    vp = K @ (T_cam_lidar[:3, :3] @ np.array([0, 0, 1.0]))          # vertical vanishing point (homogeneous)
    p1, p2 = seg[:, :2], seg[:, 2:]
    d = p2 - p1
    L = np.linalg.norm(d, axis=1)
    mid = 0.5 * (p1 + p2)
    to_vp = vp[:2][None] - mid * vp[2]
    cosang = np.abs((d * to_vp).sum(1)) / np.maximum(L * np.linalg.norm(to_vp, axis=1), 1e-9)
    keep = (cosang > np.cos(np.radians(max_angle_deg))) & (L >= min_len)
    seg = seg[keep]
    top = seg[:, 1] <= seg[:, 3]
    seg = np.where(top[:, None], seg, seg[:, [2, 3, 0, 1]])
    if not len(seg):
        return seg
    # merge fragments: same line through the vanishing point (u at the image centre row within 3 px)
    vref = K[1, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (vref - seg[:, 1]) / (seg[:, 3] - seg[:, 1])
    uref = seg[:, 0] + t * (seg[:, 2] - seg[:, 0])
    order = np.argsort(-(seg[:, 3] - seg[:, 1]))
    out = []
    used = np.zeros(len(seg), bool)
    for i in order:
        if used[i]:
            continue
        grp = np.flatnonzero(~used & (np.abs(uref - uref[i]) < 3))
        y0, y1 = seg[i, 1], seg[i, 3]
        members = [i]
        for j in grp[np.argsort(seg[grp, 1])]:
            if j == i:
                continue
            if seg[j, 1] <= y1 + 30 and seg[j, 3] >= y0 - 30:          # overlapping or a gap below 30 px
                members.append(j)
                y0, y1 = min(y0, seg[j, 1]), max(y1, seg[j, 3])
        used[members] = True
        a = seg[members]
        top_i, bot_i = a[:, 1].argmin(), a[:, 3].argmax()
        out.append([a[top_i, 0], a[top_i, 1], a[bot_i, 2], a[bot_i, 3]])
    return np.asarray(out)


def build_vlines(ctx: Ctx, L: camlm.Loader):
    """Vertical edges (facade edges, poles, posts, trunks): a 3D vertical line per segment. Depth on the
    nearer of the two sides of the edge (the edge belongs to the foreground surface). Estimators:
    median = median 3D point; foot = median x, y at the height of the bottom end; center = segment
    midpoint at the median depth; mid = median x, y at the middle of the LiDAR objects' height window
    above the road (camera height is a constant); gfoot = median x, y on the road (the line as a 2D
    landmark); gmid = not used."""
    img = L.image(ctx.row)
    segs = vertical_segments(img, ctx.K, ctx.T)
    n = len(segs)
    H, W = WORK_HW
    sx, sy = W / camlm.FULL_HW[1], H / camlm.FULL_HW[0]
    pos = np.full((n, len(SOURCES), len(ESTIMATORS), 3), np.nan, np.float32)
    zmed = np.full((n, len(SOURCES)), np.nan, np.float32)
    npts = np.zeros((n, len(SOURCES)), np.int32)
    cls = np.zeros(n, np.int16)
    for i, (x1, y1, x2, y2) in enumerate(segs):
        Ls = np.hypot(x2 - x1, y2 - y1)
        k = max(int(Ls / 4), 2)
        t = np.linspace(0, 1, k)
        px, py = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
        nx, ny = (y2 - y1) / Ls, -(x2 - x1) / Ls                    # unit normal
        um, vm = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        ray_m = camlm.cam_to_q(np.array([[(um - ctx.K[0, 2]) / ctx.K[0, 0], (vm - ctx.K[1, 2]) / ctx.K[1, 1], 1.0]]), ctx.T)[0]
        sides = []
        for sgn in (-1, 1):
            u = np.clip(((px + sgn * 6 * nx) * sx).astype(int), 0, W - 1)
            v = np.clip(((py + sgn * 6 * ny) * sy).astype(int), 0, H - 1)
            ok = ctx.dvalid[v, u]
            sides.append((u[ok], v[ok], ctx.depth[v[ok], u[ok]]))
        good = [s_ for s_ in sides if len(s_[2]) >= 3]
        mono = None
        if good:
            mono = min(good, key=lambda s_: np.median(s_[2]))
            cls[i] = int(np.bincount(ctx.sem[mono[1], mono[0]]).argmax())
        # LiDAR points within 6 px of the line, between its ends
        rel = np.c_[ctx.l_uv[:, 0] - x1, ctx.l_uv[:, 1] - y1]
        along = (rel[:, 0] * (x2 - x1) + rel[:, 1] * (y2 - y1)) / Ls
        perp = rel[:, 0] * nx + rel[:, 1] * ny
        li = np.flatnonzero((np.abs(perp) < 6) & (along >= 0) & (along <= Ls))
        cands = []
        if len(li) >= 3:
            Q, zc = ctx.l_q[li], ctx.l_z[li]
            keep = zc <= 1.15 * np.quantile(zc, 0.1)
            cands.append((0, Q[keep], zc[keep], 1.0))
        if mono is not None:
            u, v, z = mono
            Qr = camlm.cam_to_q(camlm.rays(ctx.Kd, u, v) * z[:, None].astype(np.float64), ctx.T)
            zr = z.astype(np.float64)
            keep = zr <= 1.15 * np.quantile(zr, 0.1)
            if np.isfinite(ctx.scale):
                cands.append((1, Qr[keep] * ctx.scale, zr[keep] * ctx.scale, ctx.scale))
            cands.append((2, Qr[keep], zr[keep], 1.0))
        for si, Q, zc, _ in cands:
            if len(Q) < 3:
                continue
            med = np.median(Q, 0)
            zm = float(np.median(zc))
            # bottom end: the segment's lower end on the vertical line at the median xy
            bot = camlm.cam_to_q(np.array([[(x2 - ctx.K[0, 2]) / ctx.K[0, 0], (y2 - ctx.K[1, 2]) / ctx.K[1, 1], 1.0]]), ctx.T)[0]
            zb = bot[2] * np.hypot(*med[:2]) / max(np.hypot(*bot[:2]), 1e-6)
            e = np.full((len(ESTIMATORS), 3), np.nan)
            e[0] = med
            e[1] = [med[0], med[1], zb]
            e[2] = ray_m * (zm / max((ctx.T[:3, :3] @ ray_m)[2], 1e-6))
            e[3] = [med[0], med[1], -CAM_HEIGHT + 0.5 * (0.3 + 6.0)]
            e[4] = [med[0], med[1], -CAM_HEIGHT]
            pos[i, si] = ctx.to_lidar(e)
            zmed[i, si] = zm
            npts[i, si] = len(Q)
    uv = np.c_[0.5 * (segs[:, 0] + segs[:, 2]), 0.5 * (segs[:, 1] + segs[:, 3])] if n else np.zeros((0, 2))
    ext = np.c_[np.abs(segs[:, 2] - segs[:, 0]) * sx + 1, (segs[:, 3] - segs[:, 1]) * sy] if n else np.zeros((0, 2))
    foot = segs[:, 2:4] if n else np.zeros((0, 2))
    return dict(pos=pos, zmed=zmed, npts=npts, uv=uv.astype(np.float32), ext_px=ext.astype(np.float32), cls=cls,
                cls_frac=np.ones(n, np.float32), area=np.zeros(n, np.int32), border=np.zeros(n, bool),
                score=(ext[:, 1] if n else np.zeros(0)).astype(np.float32), stab=np.zeros(n, np.float32),
                mask_id=np.arange(n, dtype=np.int32), foot_uv=foot.astype(np.float32))


BUILDERS = {'sam': build_sam, 'sem': build_sem, 'corners': build_corners, 'ground': build_ground,
            'monoobj': build_monoobj, 'vlines': build_vlines}
NEEDS = {'sam': ('sam',), 'sem': (), 'corners': ('sp', 'sam'), 'ground': (), 'monoobj': (), 'vlines': ()}


def build_frame(t, row, L):
    ctx = Ctx(row, L)
    fn = BUILDERS[t]
    return fn(ctx, L) if t in ('monoobj', 'vlines') else fn(ctx)


def build(t, a):
    """Landmarks of type t for every frame, cached per frame under camlm/lmf/<t>/ and collected into
    camlm/lm/<t>.npz (rows of all frames with a frame index)."""
    df = camlm.frames()
    L = camlm.Loader()
    rows = [r for _, r in df.iterrows()]
    if a.limit:
        rows = rows[::max(1, len(rows) // a.limit)]
    t0 = time.time()
    for k, row in enumerate(shard(rows, a)):
        p = cache(f'lmf/{t}', row['uid'])
        if p.exists() or any(not cache(s, row['uid']).exists() for s in NEEDS[t]):
            continue
        save_npz(p, **build_frame(t, row, L))
        if k % 50 == 0:
            print(f'{t} {k}/{len(rows) // a.parts} {time.time() - t0:.0f} s', flush=True)
    if a.parts == 1:
        collect(t)


def collect(t):
    df = camlm.frames()
    parts, missing = [], 0
    for i, uid in enumerate(df['uid']):
        p = cache(f'lmf/{t}', uid)
        if not p.exists():
            missing += 1
            continue
        z = dict(np.load(p))
        n = len(z['pos'])
        if not n:
            continue
        z['frame'] = np.full(n, i, np.int32)
        parts.append(z)
    keys = set.intersection(*(set(z) for z in parts))
    out = {k: np.concatenate([z[k] for z in parts]) for k in keys}
    save_npz(ROOT / 'lm' / f'{t}.npz', **out)
    print(f'{t}: {len(out["frame"])} landmarks from {len(parts)} frames; {missing} frames missing')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd')
    ap.add_argument('types', nargs='*')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--grid', type=int, default=48)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--reverse', action='store_true')
    ap.add_argument('--batch', type=int, default=128)
    a = ap.parse_args(argv)
    if a.cmd == 'frames':
        df = camlm.frames()
        print(df.groupby(['role', 'set', 'condition']).size())
    elif a.cmd == 'build':
        for t in a.types:
            build(t, a)
    elif a.cmd == 'collect':
        for t in a.types:
            collect(t)
    else:
        globals()[f'stage_{a.cmd}'](a)


if __name__ == '__main__':
    main()
