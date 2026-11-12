"""Item V5: feature-only baseline on the same query windows (image at the window end).

Map of sequence a: one cam0 image per keyframe of the final graph; a global descriptor per image
(``dinov2_gem`` of ``methods/visual.py``: GeM-pooled DINOv2-base tokens, whitened with map images only); SuperPoint
keypoints, each lifted to 3D with the map landmark (final OKVIS landmark of a, >= 3 observations) whose
projection into that keyframe lies within ``lift_px`` pixels. Query: the cam0 image at the window end of
sequence b; top-k map keyframes by cosine similarity; LightGlue; PnP with RANSAC on the 2D-3D matches (camera
intrinsics and distortion of the dataset); answer = the keyframe with most inliers. Score = inliers.

The same (query, map) pairs as ``run_engine.py``; output in the raw format, so ``decide.py`` picks the line on the
tune part. Weights: DINOv2 (Apache-2.0, Hugging Face), SuperPoint (Magic Leap, non-commercial licence) and
LightGlue (Apache-2.0) through the ``lightglue`` package.

Usage: env -u PYTHONPATH uv run python scripts/vio/visual_baseline.py --source okvis --variant visual
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import euroc as E  # noqa: E402
from sets import Seq, query_ends, room_link  # noqa: E402
from ellipse_recog.landmarks import appearance as A  # noqa: E402
from ellipse_recog.methods.visual import global_descriptor  # noqa: E402


def read_rgb(path: str) -> np.ndarray:
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return np.repeat(g[:, :, None], 3, axis=2)


class VisualMap:
    def __init__(self, s: Seq, model: str, max_kp: int, lift_px: float, map_min_obs: int = 3, max_sd: float = 0.3):
        ex = s.ex
        cam = E.camera(s.seq, 0)
        keep = (s.n_tot >= map_min_obs) & (s.sd <= max_sd)
        X = ex['lm_x'][keep]
        self.G, self.kp, self.desc, self.xyz, self.off, self.t = [], [], [], [], [0], []
        from scipy.spatial import cKDTree
        for k in np.argsort(ex['state_t']):
            t = int(ex['state_t'][k])
            img = read_rgb(E.image_path(s.seq, t, 0))
            self.G.append(global_descriptor(img, model))
            kp, _, d = A.superpoint_features(img, max_kp, 1.0)
            uv = E.project(cam, ex['state_T'][k], X)
            vis = np.isfinite(uv).all(1)
            ok = np.zeros(len(kp), bool)
            xyz = np.zeros((len(kp), 3))
            if vis.sum() and len(kp):
                dist, j = cKDTree(uv[vis]).query(kp, distance_upper_bound=lift_px)
                ok = np.isfinite(dist)
                xyz[ok] = X[vis][j[ok]]
            self.kp.append(kp[ok].astype(np.float32))
            self.desc.append(d[ok].astype(np.float32))
            self.xyz.append(xyz[ok])
            self.off.append(self.off[-1] + int(ok.sum()))
            self.t.append(t)
        self.G = np.stack(self.G).astype(np.float32)
        self.kp, self.desc, self.xyz = np.concatenate(self.kp), np.concatenate(self.desc), np.concatenate(self.xyz)
        self.size = np.array(cam['size'], np.float32)
        self.mu = self.G.mean(0)
        if model == 'dinov2_gem':
            U, S_, Vt = np.linalg.svd(self.G - self.mu, full_matrices=False)
            k = min(256, len(S_))
            self.W = Vt[:k].T / np.maximum(S_[:k] / np.sqrt(len(self.G)), 1e-6)
        else:
            self.mu, self.W = np.zeros_like(self.mu), None
        self.Gw = self.white(self.G)

    def white(self, g):
        w = np.atleast_2d(g) - self.mu
        if self.W is not None:
            w = w @ self.W
        return w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)


def localize(vm: VisualMap, img: np.ndarray, cam: dict, model: str, max_kp: int, top_k: int, reproj_px: float):
    import torch
    from lightglue.utils import rbd
    g = global_descriptor(img, model)
    kp, _, d = A.superpoint_features(img, max_kp, 1.0)
    sims = vm.Gw @ vm.white(g)[0]
    cand = np.argsort(-sims)[:top_k]
    dev = A.torch_device()
    size = torch.tensor(vm.size, device=dev)[None]
    f0 = {'keypoints': torch.from_numpy(kp.astype(np.float32)).to(dev)[None],
          'descriptors': torch.from_numpy(d.astype(np.float32)).to(dev)[None], 'image_size': size}
    best = (0, None, -1, 0)
    matcher = A.lightglue_model()
    for c in cand:
        a, b = vm.off[c], vm.off[c + 1]
        if b - a < 6:
            continue
        f1 = {'keypoints': torch.from_numpy(vm.kp[a:b]).to(dev)[None],
              'descriptors': torch.from_numpy(vm.desc[a:b]).to(dev)[None], 'image_size': size}
        with torch.no_grad():
            m = rbd(matcher({'image0': f0, 'image1': f1}))['matches'].cpu().numpy()
        if len(m) < 6:
            continue
        uv = kp[m[:, 0]].astype(np.float64)
        X = vm.xyz[a:b][m[:, 1]].astype(np.float64)
        centre = X.mean(0)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X - centre, uv, cam['K'], cam['dist'], iterationsCount=1000,
                                                 reprojectionError=reproj_px, confidence=0.999,
                                                 flags=cv2.SOLVEPNP_SQPNP)
        n = 0 if (not ok or inl is None) else len(inl)
        if n > best[0]:
            R, _ = cv2.Rodrigues(rvec)
            T_cam_map = np.eye(4)
            T_cam_map[:3, :3], T_cam_map[:3, 3] = R, tvec.ravel() - R @ centre
            best = (n, T_cam_map, int(c), len(m))
    return best, cand, sims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='visual')
    ap.add_argument('--source', default='okvis')
    ap.add_argument('--model', default='dinov2_gem')
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--max-kp', type=int, default=1024)
    ap.add_argument('--lift-px', type=float, default=2.5)
    ap.add_argument('--reproj-px', type=float, default=4.0)
    ap.add_argument('--T', type=float, default=3.0)
    ap.add_argument('--stride', type=float, default=3.0)
    ap.add_argument('--seqs', nargs='*')
    ap.add_argument('--max-queries', type=int, default=0)
    args = ap.parse_args()
    import torch
    torch.cuda.set_per_process_memory_fraction(min(1.0, 2.0 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)))
    from diag import available
    seqs = args.seqs or available(args.source)
    S = {s: Seq(s, args.source) for s in seqs}
    maps = {}
    for a in seqs:
        t0 = time.perf_counter()
        maps[a] = VisualMap(S[a], args.model, args.max_kp, args.lift_px)
        print(f'map {a}: {len(maps[a].t)} keyframes, {len(maps[a].kp)} lifted keypoints, '
              f'{time.perf_counter() - t0:.1f} s', flush=True)
    rows = []
    for b in seqs:
        cam = E.camera(b, 0)
        T_CS = E.inv(cam['T_SC'])
        ends = query_ends(S[b], dict(T=args.T, stride=args.stride, version='final'))
        if args.max_queries and len(ends) > args.max_queries:
            ends = ends[np.linspace(0, len(ends) - 1, args.max_queries).astype(int)]
        part = 'tune' if E.room(b) == 'V1' else 'report'
        for t_end in ends:
            img = read_rgb(E.image_path(b, int(t_end), 0))
            for a in seqs:
                if a == b:
                    continue
                link = room_link(S[a], S[b])
                true_T = None if link is None else S[a].T_WG @ link @ S[b].true_pose(int(t_end)) @ S[b].fit['T_off']
                t0 = time.perf_counter()
                (n_inl, T_cam_map, c, n_match), cand, sims = localize(maps[a], img, cam, args.model, args.max_kp,
                                                                       args.top_k, args.reproj_px)
                ms = (time.perf_counter() - t0) * 1e3
                r = dict(query=f'{b}@{int(t_end)}', map=a, qseq=b, t_end=int(t_end), part=part,
                         in_map=true_T is not None, n=n_match, count=n_inl, has_pose=T_cam_map is not None,
                         time_ms=ms, te=np.nan, re=np.nan, est_s=1.0, s_true=1.0, score=n_inl)
                if T_cam_map is not None:
                    r['est_body'] = json.dumps(np.round((E.inv(T_cam_map) @ T_CS)[:3], 6).tolist())
                if T_cam_map is not None and true_T is not None:
                    T_map_S = E.inv(T_cam_map) @ T_CS
                    r['te'] = float(np.linalg.norm(T_map_S[:3, 3] - true_T[:3, 3]))
                    r['re'] = E.rot_angle_deg(true_T[:3, :3].T @ T_map_S[:3, :3])
                rows.append(r)
        print(b, 'done', len(rows), flush=True)
    df = pd.DataFrame(rows)
    df['T'], df['min_obs'], df['version'], df['source'] = args.T, 0, 'image', args.source
    out = E.WORK / 'raw' / f'{args.variant}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    out.with_suffix('.json').write_text(json.dumps(vars(args), indent=1))
    print('wrote', out)


if __name__ == '__main__':
    main()
