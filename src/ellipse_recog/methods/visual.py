"""``visual``: image retrieval, local feature matching and PnP (plan section 8.4).

Map: one image per map keyframe (2 m), a global descriptor per image, and
SuperPoint keypoints lifted to 3D with that frame's own LiDAR depth (only
lifted keypoints are kept). Query: global descriptor, top-k map images by
cosine similarity, LightGlue matching, PnP with RANSAC on the 2D-3D matches,
camera pose converted to ``T_map_lidar`` with the calibration. Score = PnP
inlier count. Candidates are processed in retrieval order until the budget
runs out.

Global descriptor (``global_model``): ``megaloc`` (torch.hub gmberton/MegaLoc, a trained
DINOv2-based place-recognition model; the hub load runs code fetched from GitHub, permitted by the
user on 2026-11-11; descriptors are compared as they come, by cosine similarity) or ``dinov2_gem``
(untrained fallback: GeM-pooled DINOv2-base patch tokens, centred and PCA-whitened to 256
dimensions with statistics of the map images only).
"""
from __future__ import annotations

import functools
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from ..api import Estimate, Frame, MapFrame, PlaceRecognizer, register
from ..landmarks import appearance as A
from ..landmarks.image_corners import lift


@functools.lru_cache(maxsize=None)
def megaloc():
    import torch
    return torch.hub.load('gmberton/MegaLoc', 'get_trained_model', trust_repo=True).eval().to(A.torch_device())


def global_descriptor(image: np.ndarray, model: str) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    if model == 'megaloc':
        h, w = image.shape[:2]
        s = 322 / min(h, w)
        H, W = int(round(h * s / 14)) * 14, int(round(w * s / 14)) * 14
        x = torch.from_numpy(image).to(A.torch_device()).permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device)[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device)[:, None, None]
        with torch.no_grad():
            d = megaloc()((x - mean) / std)
        return F.normalize(d.float(), dim=-1)[0].cpu().numpy()
    if model == 'dinov2_gem':
        feat, _ = A.dino_dense(image, width=644, name='facebook/dinov2-base')
        g = feat.clamp(min=1e-6).pow(3).mean((0, 1)).pow(1 / 3)
        return F.normalize(g, dim=-1).cpu().numpy()
    raise ValueError(model)


@register('visual')
class Visual(PlaceRecognizer):
    def __init__(self, global_model: str = 'dinov2_gem', top_k: int = 5, max_kp: int = 2048, scale: float = 0.5,
                 reproj_px: float = 8.0, min_inliers: int = 12):
        super().__init__(global_model=global_model, top_k=top_k, max_kp=max_kp, scale=scale, reproj_px=reproj_px,
                         min_inliers=min_inliers)

    def map_key(self) -> dict:
        p = self.params
        return {k: p[k] for k in ('global_model', 'max_kp', 'scale')}

    def build_map(self, frames: Iterable[MapFrame], workdir: Path) -> None:
        P = self.params
        G, kps, descs, xyzs, offs, poses = [], [], [], [], [0], []
        for mf in frames:
            f = mf.frame
            G.append(global_descriptor(f.image, P['global_model']))
            kp, _, d = A.superpoint_features(f.image, P['max_kp'], P['scale'])
            x = lift(f, kp)
            ok = np.isfinite(x).all(1)
            T = mf.T_map_lidar
            kps.append((kp[ok] * P['scale']).astype(np.float32))       # in the matching image's pixels
            descs.append(d[ok].astype(np.float16))
            xyzs.append((x[ok] @ T[:3, :3].T + T[:3, 3]).astype(np.float32))
            offs.append(offs[-1] + int(ok.sum()))
            poses.append(T)
        h, w = f.image.shape[:2]
        np.savez(workdir / 'visual.npz', G=np.stack(G).astype(np.float32), kp=np.concatenate(kps),
                 desc=np.concatenate(descs), xyz=np.concatenate(xyzs), off=np.asarray(offs), poses=np.stack(poses),
                 size=np.array([w * P['scale'], h * P['scale']], np.float32))

    def load_map(self, workdir: Path) -> None:
        z = np.load(workdir / 'visual.npz')
        G, self.kp, self.desc, self.xyz, self.off = z['G'], z['kp'], z['desc'], z['xyz'], z['off']
        self.size = z['size']
        if self.params['global_model'] != 'dinov2_gem':      # trained descriptors are used as they come
            self.mu, self.W = np.zeros(G.shape[1], G.dtype), None
            self.G = self._white(G)
            return
        # whitening from map images only (fallback descriptor)
        self.mu = G.mean(0)
        U, S, Vt = np.linalg.svd(G - self.mu, full_matrices=False)
        k = min(256, len(S))
        self.W = Vt[:k].T / np.maximum(S[:k] / np.sqrt(len(G)), 1e-6)
        self.G = self._white(G)

    def _white(self, g):
        w = np.atleast_2d(g) - self.mu
        if self.W is not None:
            w = w @ self.W
        return w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)

    def localize(self, frame: Frame, budget_s: float | None = None) -> Estimate:
        import cv2
        import torch
        from lightglue.utils import rbd
        P = self.params
        t0 = time.perf_counter()
        g = global_descriptor(frame.image, P['global_model'])
        kp, _, d = A.superpoint_features(frame.image, P['max_kp'], P['scale'])
        t1 = time.perf_counter()
        sims = self.G @ self._white(g)[0]
        cand = np.argsort(-sims)[:P['top_k']]
        dev = A.torch_device()
        size = torch.tensor(self.size, device=dev)[None]
        f0 = {'keypoints': torch.from_numpy((kp * P['scale']).astype(np.float32)).to(dev)[None],
              'descriptors': torch.from_numpy(d.astype(np.float32)).to(dev)[None], 'image_size': size}
        t2 = time.perf_counter()
        best = (0, None, -1, None)
        matcher = A.lightglue_model()
        for c in cand:
            if budget_s is not None and time.perf_counter() - t1 > budget_s:
                break
            a, b = self.off[c], self.off[c + 1]
            if b - a < 6:
                continue
            f1 = {'keypoints': torch.from_numpy(self.kp[a:b]).to(dev)[None],
                  'descriptors': torch.from_numpy(self.desc[a:b].astype(np.float32)).to(dev)[None], 'image_size': size}
            with torch.no_grad():
                m = rbd(matcher({'image0': f0, 'image1': f1}))['matches'].cpu().numpy()
            if len(m) < 6:
                continue
            uv = kp[m[:, 0]].astype(np.float64)
            X = self.xyz[a:b][m[:, 1]].astype(np.float64)
            centre = X.mean(0)
            ok, rvec, tvec, inl = cv2.solvePnPRansac(X - centre, uv, frame.K, None, iterationsCount=1000,
                                                     reprojectionError=P['reproj_px'], confidence=0.999,
                                                     flags=cv2.SOLVEPNP_SQPNP)
            n = 0 if (not ok or inl is None) else len(inl)
            if n > best[0]:
                R, _ = cv2.Rodrigues(rvec)
                T_cam_map = np.eye(4)
                T_cam_map[:3, :3], T_cam_map[:3, 3] = R, tvec.ravel() - R @ centre
                best = (n, T_cam_map, int(c), inl.ravel())
        t3 = time.perf_counter()
        timing = {'frontend_s': t1 - t0, 'retrieve_s': t2 - t1, 'verify_s': t3 - t2}
        n, T_cam_map, c, _ = best
        text = f'top {list(map(int, cand))} sims {np.round(sims[cand], 3).tolist()} best {c} inliers {n}'
        if T_cam_map is None or n < P['min_inliers']:
            return Estimate(None, -np.inf, timing, {'text': text})
        T = np.linalg.inv(T_cam_map) @ frame.T_cam_lidar
        return Estimate(T, float(n), timing, {'text': text})
