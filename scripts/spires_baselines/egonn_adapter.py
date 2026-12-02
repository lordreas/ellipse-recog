"""EgoNN (Komorowski et al., RA-L 2022) for run.py: official code (jac99/Egonn 84d5cc2, MIT) and the released weights
``weights/model_egonn_20210916_1104.pth`` (trained on MulRan Sejong and Apollo-SouthBay), as in ``eval/evaluate.py``:

- pre-processing of the MulRan loader: zero points removed, points at or below z = -0.9 m (sensor frame, the MulRan
  ground level) removed; polar quantisation 1 deg / 0.3 m / 0.2 m (``models/egonn.txt``);
- global descriptor (256-D): nearest view by L2 distance (``np.argsort(embed_dist)``);
- 128 key points with the lowest uncertainty and their 128-D descriptors; 6-DoF pose against the first view by the
  RANSAC of the upstream evaluation (Open3D feature matching, mutual filter, 0.5 m, 3 points, 10,000 iterations);
  score = number of RANSAC inliers. No ICP (the upstream ICP refines only the ground truth of its evaluation).

Runs in the separate environment ``env/me`` (MinkowskiEngine 0.5.4, processor build; see env_me.sh).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import common as C

UPSTREAM = C.BASE / 'third_party' / 'Egonn'
WEIGHTS = UPSTREAM / 'weights' / 'model_egonn_20210916_1104.pth'
# round 2: EGONN_WEIGHTS = fine-tuned weights (row name egonn_ft), EGONN_DEVICE = cuda (graphics-processor build)
GROUND_Z = float(__import__('os').environ.get('EGONN_GROUND', -0.9))   # MulRan loader; KITTI loader -1.5 (option)
N_K = 128                             # evaluate.py --n_k default


def ransac(feat1, feat2, kp1, kp2, dist_th=0.5, max_it=10000):
    """``eval/evaluate.py get_ransac_result`` (same Open3D call and values), seeded per query."""
    import open3d as o3d
    o3d.utility.random.seed(0)

    def feat(f):
        x = o3d.pipelines.registration.Feature()
        x.resize(f.shape[1], f.shape[0])
        x.data = np.asarray(f, np.float64).T
        return x

    def pcd(p):
        x = o3d.geometry.PointCloud()
        x.points = o3d.utility.Vector3dVector(np.asarray(p, np.float64))
        return x
    reg = o3d.pipelines.registration
    return reg.registration_ransac_based_on_feature_matching(
        pcd(kp1), pcd(kp2), feat(feat1), feat(feat2), mutual_filter=True, max_correspondence_distance=dist_th,
        estimation_method=reg.TransformationEstimationPointToPoint(False), ransac_n=3,
        checkers=[reg.CorrespondenceCheckerBasedOnEdgeLength(0.8), reg.CorrespondenceCheckerBasedOnDistance(dist_th)],
        criteria=reg.RANSACConvergenceCriteria(max_it, 0.999))


class EgoNN:
    name = 'egonn'

    def __init__(self, n_cand: int, name: str = 'egonn'):
        import os
        self.name = name
        sys.path.insert(0, str(UPSTREAM))
        import torch
        self.device = os.environ.get('EGONN_DEVICE', 'cpu')
        weights = os.environ.get('EGONN_WEIGHTS', str(WEIGHTS))
        torch.set_num_threads(int(__import__('os').environ.get('EGONN_THREADS', '8')))
        from misc.utils import ModelParams
        from models.model_factory import model_factory
        self.params = ModelParams(str(UPSTREAM / 'models' / 'egonn.txt'))
        self.model = model_factory(self.params)
        self.model.load_state_dict(torch.load(weights, map_location='cpu'))
        self.model.to(self.device).eval()
        self.n_cand = n_cand

    def _embed(self, p: np.ndarray):
        import torch
        import MinkowskiEngine as ME
        p = np.asarray(p, np.float32)
        p = p[~np.all(np.isclose(p, 0), axis=1)]
        p = p[p[:, 2] > GROUND_Z]
        coords, _ = self.params.quantizer(torch.tensor(p, dtype=torch.float))
        with torch.no_grad():
            bc = ME.utils.batched_coordinates([coords])
            y = self.model({'coords': bc.to(self.device),
                            'features': torch.ones((bc.shape[0], 1), dtype=torch.float32, device=self.device)})
            g = y['global'].cpu().numpy()[0]
            sig = y['sigma'][0].squeeze(1)
            _, idx = torch.topk(sig, dim=0, k=min(len(sig), N_K), largest=False)
            if self.device != 'cpu':
                torch.cuda.synchronize()
            return g, y['keypoints'][0][idx].cpu().numpy(), y['descriptors'][0][idx].cpu().numpy()

    def build(self, views, workdir: Path):
        G, K, D, off = [], [], [], [0]
        for v in views:
            g, k, d = self._embed(v)
            G.append(g)
            K.append(k)
            D.append(d)
            off.append(off[-1] + len(k))
        np.savez(workdir / 'egonn.npz', G=np.stack(G).astype(np.float32), kp=np.concatenate(K).astype(np.float32),
                 desc=np.concatenate(D).astype(np.float32), off=np.asarray(off))

    def load(self, workdir: Path, poses):
        z = np.load(workdir / 'egonn.npz')
        self.G, self.kp, self.desc, self.off = z['G'], z['kp'], z['desc'], z['off']
        self.poses = poses

    def query(self, p):
        import torch
        t0 = time.perf_counter()
        g, k, d = self._embed(p)
        t1 = time.perf_counter()
        dist = np.linalg.norm(self.G - g, axis=1)
        order = np.argsort(dist)[:self.n_cand]
        t2 = time.perf_counter()
        c = int(order[0])
        a, b = self.off[c], self.off[c + 1]
        r = ransac(d, self.desc[a:b], k, self.kp[a:b])
        n = len(r.correspondence_set)
        t3 = time.perf_counter()
        T = self.poses[c] @ np.asarray(r.transformation) if n >= 3 else None
        return dict(cand=[int(x) for x in order], cand_score=[float(-x) for x in dist[order]], T=T,
                    score=float(n) if T is not None else None, t_desc=t1 - t0, t_retr=t2 - t1, t_pose=t3 - t2)
