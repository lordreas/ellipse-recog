"""``bevplace``: BEVPlace++ (Luo et al., IEEE T-RO 2025), learned LiDAR global localization, as a baseline.

Upstream: github.com/zjuluolun/BEVPlace2 at 2d0636d (MIT licence), plain clone in ``external/bevplace2``.
The network (``REIN.py``: rotation-equivariant ResNet34 stages + NetVLAD) is imported from the clone and
loaded with the released weights ``runs/Aug08_10-17-29/model_best.pth.tar`` (trained by the authors on
KITTI 00, HDL-64). Nothing is retrained.

Pipeline as in the paper and the upstream evaluation (``kitti_dataset.evaluateResults``):

- BEV image of one scan: crop |x|, |y|, |z| < 40 m, 0.4 m voxel filter (open3d ``voxel_down_sample``
  semantics, re-implemented in NumPy), count of filtered points per 0.4 m cell, pixel = min(30 * count,
  255), 201 x 201 pixels. This is the formula of the released KITTI BEV images the weights were trained
  and evaluated on (pixel-identical on KITTI 08 frames; ``scripts/boreas/bevplace_check.py``). The
  generator script in the repository (x10, normalised by the image maximum) does not reproduce them.
- Network input: pixel / 256, three equal channels. Outputs: an 8192-D global descriptor and 128-D local
  features at every pixel.
- Retrieval: nearest map keyframes by L2 distance of the global descriptors (exhaustive, as faiss
  ``IndexFlatL2`` upstream; the descriptors are unit vectors, so the order is that of the dot product).
- Pose: FAST keypoints (OpenCV defaults) on both BEV images, local feature of each keypoint, the nearest
  map keypoint for every query keypoint (no ratio test), 2-point RANSAC for a 2D rigid transform
  (1000 samples, inlier distance 0.5 m), SVD refit on the inliers. ``T_map_lidar = T_map_kf @ T_kf_q``
  with the planar transform; height, roll and pitch come from the keyframe (paper, Sec. IV-D).
- Score: inlier count of the best RANSAC hypothesis. The upstream code evaluates the first candidate only
  (``top_k = 1``); with ``top_k > 1`` the candidate with the most inliers is returned.

Deviations from the upstream code, each a parameter:

- ``pixel_centre``: keypoint pixels are converted to metres at the cell centre. The upstream evaluation
  uses the cell corner, which biases each frame's coordinates by (0.2, 0.2) m and the relative pose by
  up to 0.57 m when the two scans face opposite directions.
- The RANSAC hypotheses are evaluated in one batch on the GPU (same sampling, minimal set, threshold and
  refit as ``RANSAC.rigidRansac``; the random numbers differ and are seeded per query).

Adaptations forced by the sensor: none. The crop, grid and pixel formula are the upstream KITTI values; the
Alpha Prime scan is used in its own frame (right-handed, z up, as the HDL-64E frame).
"""
from __future__ import annotations

import functools
import importlib.util
import time
import types
from pathlib import Path
from typing import Iterable

import numpy as np

from ..api import Estimate, Frame, MapFrame, PlaceRecognizer, register
from ..boreas.paths import REPO

UPSTREAM = REPO / 'external' / 'bevplace2'
WEIGHTS = 'runs/Aug08_10-17-29/model_best.pth.tar'


# ---------------------------------------------------------------------------------------- BEV image
def voxel_down(p: np.ndarray, voxel: float) -> np.ndarray:
    """open3d ``PointCloud.voxel_down_sample``: grid anchored at min(p) - voxel/2, centroid per voxel."""
    p = np.asarray(p, dtype=np.float64)
    idx = np.floor((p - (p.min(0) - voxel * 0.5)) / voxel).astype(np.int64)
    key = (idx[:, 0] << 42) | (idx[:, 1] << 21) | idx[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return np.stack([np.bincount(inv, weights=p[:, i], minlength=len(cnt)) for i in range(3)], 1) / cnt[:, None]


def bev_counts(points: np.ndarray, crop: float = 40.0, res: float = 0.4) -> np.ndarray:
    """Filtered points per BEV cell (``datasets/gen_bev_images.py``): row = m - floor(x/res), col = m - floor(y/res)."""
    p = np.asarray(points, dtype=np.float32)
    p = p[(np.abs(p[:, 0]) < crop) & (np.abs(p[:, 1]) < crop) & (np.abs(p[:, 2]) < crop)]
    m = int(np.floor(crop / res))
    n = 2 * m + 1
    if len(p) == 0:
        return np.zeros((n, n), np.int64)
    d = voxel_down(p, res)
    row = m - np.floor(d[:, 0] / res).astype(np.int64)
    col = m - np.floor(d[:, 1] / res).astype(np.int64)
    ok = (row < n) & (col < n)
    return np.bincount(row[ok] * n + col[ok], minlength=n * n).reshape(n, n)


def bev_image(points: np.ndarray, crop: float = 40.0, res: float = 0.4, scale: float = 30.0) -> np.ndarray:
    return np.minimum(bev_counts(points, crop, res) * scale, 255).astype(np.uint8)


def fast_keypoints(img: np.ndarray, threshold: int = 10) -> np.ndarray:
    """FAST corners (OpenCV defaults as upstream); (K, 2) int64 (row, col)."""
    import cv2
    kps = cv2.FastFeatureDetector_create(threshold).detect(img, None)
    if not kps:
        return np.zeros((0, 2), np.int64)
    return np.array([(int(k.pt[1]), int(k.pt[0])) for k in kps], np.int64)


# ---------------------------------------------------------------------------------------- network
@functools.lru_cache(maxsize=None)
def load_network(weights: str = WEIGHTS):
    """``REIN`` from the upstream clone with the released weights (no ImageNet download: the weights replace them)."""
    import torch
    import torchvision
    spec = importlib.util.spec_from_file_location('bevplace2_rein', UPSTREAM / 'REIN.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.models = types.SimpleNamespace(resnet34=lambda pretrained=False: torchvision.models.resnet34(weights=None))
    net = mod.REIN()
    ck = torch.load(UPSTREAM / weights, map_location='cpu', weights_only=False)
    net.load_state_dict(ck['state_dict'])
    return net.cuda().eval()


def describe(imgs: list[np.ndarray], weights: str = WEIGHTS):
    """Global descriptors (B, 8192) and local feature maps (B, 128, H, W) on the GPU, as upstream ``infer``."""
    import torch
    x = torch.from_numpy(np.stack(imgs).astype(np.float32) / 256).cuda()[:, None].repeat(1, 3, 1, 1)
    with torch.no_grad():
        _, local, glob = load_network(weights)(x)
    return glob, local


# ---------------------------------------------------------------------------------------- pose
def kabsch2d(src, dst):
    """Batched ``RANSAC.svdICP``: proper rotation and translation with dst ~ R src + t; src, dst (B, n, 2)."""
    import torch
    s = src - src.mean(1, keepdim=True)
    d = dst - dst.mean(1, keepdim=True)
    th = torch.atan2((s[..., 0] * d[..., 1] - s[..., 1] * d[..., 0]).sum(1), (s * d).sum((1, 2)))
    c, sn = torch.cos(th), torch.sin(th)
    R = torch.stack([torch.stack([c, -sn], -1), torch.stack([sn, c], -1)], -2)
    t = dst.mean(1) - (R @ src.mean(1)[..., None])[..., 0]
    return R, t


def rigid_ransac(p1, p2, iters: int = 1000, thr: float = 0.5, gen=None):
    """``RANSAC.rigidRansac`` with all hypotheses in one batch: 2-point samples, inliers within ``thr``,
    the first hypothesis with the most inliers, SVD refit on its inliers. Returns (R, t, inlier count)."""
    import torch
    n = p1.shape[0]
    idx = torch.randint(n, (iters, 2), generator=gen, device=p1.device)
    R, t = kabsch2d(p1[idx], p2[idx])
    err = torch.linalg.norm(p1[None] @ R.transpose(1, 2) + t[:, None] - p2[None], dim=-1)
    inl = err < thr
    cnt = inl.sum(1)
    best = int(torch.argmax(cnt))          # first maximum, as the strict '>' upstream
    mask = inl[best]
    R, t = kabsch2d(p1[mask][None], p2[mask][None])
    return R[0], t[0], int(cnt[best])


def metric_xy(kp: np.ndarray, crop: float, res: float, pixel_centre: bool) -> np.ndarray:
    """Pixel (row, col) -> (x, y) in metres in the scan frame."""
    m = int(np.floor(crop / res))
    off = 0.5 if pixel_centre else 0.0
    return np.stack([(m + off - kp[:, 0]) * res, (m + off - kp[:, 1]) * res], 1).astype(np.float32)


@functools.lru_cache(maxsize=None)
def _load_map(workdir: str):
    """One GPU copy of a map per process, shared by the variants that differ only in back-end parameters."""
    import torch
    z = np.load(Path(workdir) / 'bevplace.npz')
    desc = torch.from_numpy(z['desc']).cuda()         # fp16 on the GPU; 256 bytes per keypoint
    return z['poses'], z['off'], torch.from_numpy(z['G']).cuda(), z['kp'].astype(np.int64), desc


@functools.lru_cache(maxsize=None)
def _metric_xy(workdir: str, crop: float, res: float, pixel_centre: bool):
    import torch
    return torch.from_numpy(metric_xy(_load_map(workdir)[3], crop, res, pixel_centre)).cuda()


@register('bevplace')
class BEVPlace(PlaceRecognizer):
    def __init__(self, top_k: int = 1, min_inliers: int = 0, crop: float = 40.0, res: float = 0.4, scale: float = 30.0,
                 fast_threshold: int = 10, ransac_iters: int = 1000, ransac_thr: float = 0.5, pixel_centre: bool = True,
                 weights: str = WEIGHTS, log_top: int = 50, seed: int = 0):
        super().__init__(top_k=top_k, min_inliers=min_inliers, crop=crop, res=res, scale=scale,
                         fast_threshold=fast_threshold, ransac_iters=ransac_iters, ransac_thr=ransac_thr,
                         pixel_centre=pixel_centre, weights=weights, log_top=log_top, seed=seed)

    def map_key(self) -> dict:
        p = self.params
        return {k: p[k] for k in ('crop', 'res', 'scale', 'fast_threshold', 'weights')}

    def needs_images_for_map(self) -> bool:
        return False

    def _front(self, frame: Frame):
        P = self.params
        img = bev_image(frame.points, P['crop'], P['res'], P['scale'])
        kp = fast_keypoints(img, P['fast_threshold'])
        return img, kp

    def build_map(self, frames: Iterable[MapFrame], workdir: Path, batch: int = 4) -> None:
        import torch
        P = self.params
        G, kps, descs, offs, poses, imgs, uids = [], [], [], [0], [], [], []
        pending = []

        def flush():
            g, local = describe([im for im, _ in pending], P['weights'])
            for i, (_, kp) in enumerate(pending):
                k = torch.from_numpy(kp).cuda()
                d = local[i][:, k[:, 0], k[:, 1]].T
                G.append(g[i].float().cpu().numpy())
                descs.append(d.half().cpu().numpy())
                kps.append(kp.astype(np.int16))
                offs.append(offs[-1] + len(kp))
            pending.clear()

        for mf in frames:
            img, kp = self._front(mf.frame)
            pending.append((img, kp))
            imgs.append(img)
            poses.append(mf.T_map_lidar)
            uids.append(mf.frame.uid)
            if len(pending) == batch:
                flush()
        if pending:
            flush()
        np.savez(workdir / 'bevplace.npz', G=np.stack(G).astype(np.float32), kp=np.concatenate(kps),
                 desc=np.concatenate(descs), off=np.asarray(offs), poses=np.stack(poses), bev=np.stack(imgs),
                 uid=np.asarray(uids))

    def load_map(self, workdir: Path) -> None:
        self.poses, self.off, self.G, self.kp, self.desc = _load_map(str(workdir))
        self.xy = _metric_xy(str(workdir), self.params['crop'], self.params['res'], self.params['pixel_centre'])
        load_network(self.params['weights'])

    def _metric(self, kp: np.ndarray) -> np.ndarray:
        P = self.params
        return metric_xy(kp, P['crop'], P['res'], P['pixel_centre'])

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        import torch
        P = self.params
        t0 = time.perf_counter()
        img, kp = self._front(frame)
        t_bev = time.perf_counter()
        g, local = describe([img], P['weights'])
        k = torch.from_numpy(kp).cuda()
        dq = local[0][:, k[:, 0], k[:, 1]].T.contiguous()
        xq = torch.from_numpy(self._metric(kp)).cuda()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        sims = self.G @ g[0]
        order = torch.argsort(sims, descending=True)[:max(P['log_top'], P['top_k'])].cpu().numpy()
        t2 = time.perf_counter()
        gen = torch.Generator(device='cuda').manual_seed(P['seed'])
        best, inliers = (0, None, -1), []
        for c in order[:P['top_k']]:
            if budget_s is not None and time.perf_counter() - t1 > budget_s:
                break
            a, b = self.off[c], self.off[c + 1]
            if len(kp) < 2 or b - a < 1:
                inliers.append(0)
                continue
            nn = torch.argmax(dq @ self.desc[a:b].float().T, dim=1)
            R, t, n = rigid_ransac(xq, self.xy[a:b][nn], P['ransac_iters'], P['ransac_thr'], gen)
            inliers.append(n)
            if n > best[0] and n >= 2:          # fewer than two inliers fix no transform
                best = (n, (R.cpu().numpy().astype(np.float64), t.cpu().numpy().astype(np.float64)), int(c))
        t3 = time.perf_counter()
        timing = {'frontend_s': t1 - t0, 'bev_s': t_bev - t0, 'network_s': t1 - t_bev, 'retrieve_s': t2 - t1,
                  'verify_s': t3 - t2, 'frontend_wall_s': t1 - t0}
        n, Rt, c = best
        text = (f'top {list(map(int, order[:P["log_top"]]))} sims {np.round(sims[order[:10]].cpu().numpy(), 4).tolist()} '
                f'inliers {inliers} best {c} n {n} kp {len(kp)}')
        if Rt is None or n < P['min_inliers']:
            return Estimate(None, -np.inf, timing, {'text': text})
        T_kq = np.eye(4)
        T_kq[:2, :2], T_kq[:2, 3] = Rt
        return Estimate(self.poses[c] @ T_kq, float(n), timing, {'text': text})

    def close(self) -> None:
        for a in ('G', 'desc', 'xy'):
            if hasattr(self, a):
                delattr(self, a)
        _metric_xy.cache_clear()
        _load_map.cache_clear()
