"""Few-frame depth for camera landmarks (fallback "submap" variant of the camera-only study, step C1).

Question: does depth from the query image and two to four earlier frames of the same drive (0.1 to
0.5 s earlier) place camera landmarks closer to their LiDAR position than monocular depth does?
Diagnosis on the validation split with ground truth; the landmarks, frame table and re-detection
measurement are those of ``camera_landmarks.py`` and ``redetect.py`` (imported, not changed).

Depth variants of the query image (all camera-only unless marked):

- ``monoraw``: cached Depth Anything 3 metric depth (reference, model scale);
- ``tri2`` / ``tri3`` / ``tri4``: SuperPoint + LightGlue matches between the query and 1 / 2 / 3
  earlier frames, relative pose per pair from the essential matrix (MAGSAC) refined on the Sampson
  error, pair scales chained through common points, depth per query keypoint fused over the pairs
  (inverse variance); sparse (only matched keypoints);
- ``tri4f``: monocular depth times the local ratio triangulated / monocular (fused, dense);
- ``da3mv``: Depth Anything 3 any-view (DA3-LARGE-1.1) on the query and three earlier frames, no pose
  input; ``da3mv_est``: the same model conditioned on the poses estimated for ``tri4``;
- oracle (ground truth inside, comparison only): ``orc4`` triangulation with the true relative
  poses (same matches), ``da3mv_gt`` DA3 conditioned on the true poses.

Scale of a camera-only variant: the median ratio of the monocular metric depth to the variant's
depth at the triangulated keypoints (``mono``), or the known camera height over a road plane fitted
to the variant's road points (``height``). ``lidar`` (diagnosis): median LiDAR / variant depth.

Earlier frames are chosen by time (0.1, 0.3, 0.5 s before the query image; the 2020 sequences run at
20 Hz, the 2021 sequences at 10 Hz), not by distance; the travelled distance is reported from the
pose files as a diagnosis.

Usage (project environment, ``env -u PYTHONPATH uv run python scripts/study/fewframe_depth.py CMD``):

    frames      earlier frames per query, offsets and travelled distance  -> camlm_mv/prev_frames.csv
    match       SuperPoint + LightGlue query vs earlier frames             -> camlm_mv/match/
    tri         relative poses, triangulation, scales                       -> camlm_mv/tri/
    poses       pose quality and corners with a depth per set / condition   -> results/poses_coverage.csv
    da3mv       DA3 any-view depth (runs the worker in data/work/envs/da3)  -> camlm_mv/da3mv*/
    landmarks   landmark positions with every depth variant                 -> camlm_mv/lmf/
    error       position error against the LiDAR position (main table)      -> results/error_*.csv
    redetect    share found again against M1 / M2 (redetect.py measure)     -> results/redetect*.csv
    summary     per-session table and criterion, empty images counted       -> results/redetect_summary.csv
    objects     mono_objects clustering on the DA3 any-view depth           -> results/objects.csv
    timing      run time per query and stage (repeatable on an idle machine) -> results/timing*.csv
    figures     depth error overlays, monocular vs few-frame               -> camlm_mv/figures/

All steps skip cached frames; ``--part i --parts n`` shards the frames. Sets A, B, C, D come first,
B2 (dirty lens) last.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DTS = (0.1, 0.3, 0.5)                        # seconds before the query image
SIG_PX = 1.0                                 # assumed keypoint noise (full-resolution pixels)
SAMPSON_PX = 1.5                             # inlier threshold of the relative pose (full-resolution pixels)
REPROJ_PX = 3.0                              # triangulation: reprojection error limit in the earlier image
MIN_FLOW_PX = 2.0                            # median de-rotated flow below this: too little translation
DIR_AGREE_DEG = 6.0                          # pose check: directions to the earlier camera centres agree
SET_ORDER = ('A', 'B', 'C', 'D', 'B2')
DA3_MODEL = 'depth-anything/DA3-LARGE-1.1'
DA3_RES = 1008                               # long side; 1008 x 840 = the work resolution of the study
DA3_ENV = REPO / 'data/work/envs/da3/bin/python'


# ================================================================================================
# DA3 worker: runs in the da3 environment (numpy < 2), imports nothing from the project
# ================================================================================================
def da3_worker(a):
    """Lines of the list file: ``uid mode path_query path_prev ...``; poses (for modes est, gt) in
    ``<list>.poses.npz`` as ``<uid>_<mode>`` (N, 4, 4) world-to-camera, query first, and ``K`` (3, 3).
    Writes OUT/<mode>/<uid[:2]>/<uid>.npz with the query view's depth, confidence, the predicted
    extrinsics and the forward time."""
    import torch
    os.environ.setdefault('HF_HOME', str(REPO / 'data/work/models/hf'))
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(a.model).to('cuda').eval()
    head, fwd = model.model.head, model.model.head.forward
    head.forward = lambda *x, **k: fwd(*x, **{**k, 'chunk_size': 1})      # one view at a time: below 8 GB
    forward, fw = model.forward, []

    def timed(*x, **k):                                                    # network time without image loading
        torch.cuda.synchronize()
        ts = time.perf_counter()
        r = forward(*x, **k)
        torch.cuda.synchronize()
        fw.append(time.perf_counter() - ts)
        return r
    model.forward = timed

    def align(extrinsics, intrinsics, prediction, align_to_input_ext_scale=True, ransac_view_thresh=10):
        """Depth in the units of the input poses: ratio of the camera-centre distances to the first view
        (input / predicted). Replaces the package's Umeyama alignment, which fails for two views and for
        cameras on a straight line."""
        if extrinsics is None:
            return prediction

        def centres(E):
            E = np.asarray(E, np.float64)
            C = -np.einsum('nji,nj->ni', E[:, :3, :3], E[:, :3, 3])
            return np.linalg.norm(C[1:] - C[:1], axis=1)
        s = float(np.median(centres(extrinsics.numpy()) / np.maximum(centres(prediction.extrinsics), 1e-9)))
        prediction.depth = prediction.depth * s
        prediction.align_scale = s
        return prediction
    model._align_to_input_extrinsics_intrinsics = align
    items = [ln.split() for ln in Path(a.list).read_text().splitlines() if ln.strip()]
    poses = np.load(a.list + '.poses.npz') if Path(a.list + '.poses.npz').exists() else None
    out = Path(a.out)
    t0 = time.time()
    for n, (uid, mode, *paths) in enumerate(items):
        target = out / mode / uid[:2] / f'{uid}.npz'
        if target.exists():
            continue
        kw = {}
        if mode != 'none':
            ext = poses[f'{uid}_{mode}']
            kw = dict(extrinsics=ext.astype(np.float32), intrinsics=np.repeat(poses['K'][None], len(paths), 0).astype(np.float32))
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.no_grad():
            pred = model.inference(paths, process_res=a.res, process_res_method='upper_bound_resize',
                                   ref_view_strategy='first', **kw)
        torch.cuda.synchronize()
        tf = time.perf_counter() - ts
        if pred.extrinsics is None:                                         # monocular model: no pose output
            pred.extrinsics = np.zeros((len(paths), 3, 4))
        res = dict(depth=np.asarray(pred.depth[0], np.float32).astype(np.float16),
                   conf=np.asarray(pred.conf[0] if getattr(pred, 'conf', None) is not None else pred.depth[0] * 0, np.float32).astype(np.float16),
                   extrinsics=np.asarray(pred.extrinsics, np.float64), time_s=np.float64(tf), forward_s=np.float64(fw[-1]),
                   gpu_gb=np.float64(torch.cuda.max_memory_allocated() / 1e9))
        if getattr(pred, 'intrinsics', None) is not None:
            res['intrinsics'] = np.asarray(pred.intrinsics, np.float64)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f'{target.stem}.{os.getpid()}.tmp.npz')
        np.savez_compressed(tmp, **res)
        tmp.replace(target)
        if n % 25 == 0:
            print(f'da3 {mode} {n}/{len(items)} {time.time() - t0:.0f} s, forward {tf * 1e3:.0f} ms, '
                  f'GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)
    print('done', flush=True)


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == '_da3worker':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('list')
    ap.add_argument('out')
    ap.add_argument('--model', default=DA3_MODEL)
    ap.add_argument('--res', type=int, default=DA3_RES)
    da3_worker(ap.parse_args())
    sys.exit(0)

# ================================================================================================
# project environment from here on
# ================================================================================================
import pandas as pd  # noqa: E402

sys.path.insert(0, str(HERE))
import camlm  # noqa: E402
import camera_landmarks as cl  # noqa: E402
from camlm import WORK_HW, FULL_HW, save_npz  # noqa: E402

MV = camlm.bp.work_root() / 'camlm_mv'
OUT = MV / 'results'
FIG = MV / 'figures'


def mv_cache(stage: str, uid: str) -> Path:
    return MV / stage / uid[:2] / f'{uid}.npz'


def query_frames(df: pd.DataFrame) -> list[int]:
    """Row indices of the validation queries, sets A, B, C, D first and B2 last."""
    q = df[df['role'] == 'query']
    return [int(k) for s in SET_ORDER for k in q.index[q['set'] == s]]


def shard(rows, a):
    return rows[a.part::a.parts]


# ---- step 1: earlier frames -----------------------------------------------------------------------
def prev_frames() -> pd.DataFrame:
    return pd.read_csv(MV / 'prev_frames.csv')


def stage_frames(a):
    df = camlm.frames()
    L = camlm.Loader()
    rows = []
    for k in query_frames(df):
        row = df.loc[k]
        seq = L.seq(row['sequence'])
        cs, T = seq.camera.stamps, seq.camera.T
        j = int(np.searchsorted(cs, int(row['camera_stamp'])))
        assert cs[j] == int(row['camera_stamp'])
        rec = dict(frame=k, uid=row['uid'], set=row['set'], sequence=row['sequence'], condition=row['condition'],
                   camera_stamp=int(cs[j]), rate_hz=1e6 / np.median(np.diff(cs[max(j - 20, 0):j + 1])),
                   speed=float(seq.camera.speed[j]))
        for dt in DTS:
            if j == 0 or cs[0] > cs[j] - 0.5 * dt * 1e6:          # query at the start of the sequence: no earlier frame
                rec.update({f'stamp_{dt}': -1, f'off_{dt}': 0, f'dt_{dt}': np.nan, f'dist_{dt}': np.nan,
                            f'axis_angle_{dt}': np.nan, f'rot_deg_{dt}': np.nan, f'exists_{dt}': False})
                continue
            jp = int(np.argmin(np.abs(cs[:j] - (cs[j] - dt * 1e6))))
            M = np.linalg.inv(T[jp]) @ T[j]                # query camera -> earlier camera
            fwd = -M[:3, :3].T @ M[:3, 3]                  # earlier camera centre in the query camera frame
            ang = np.degrees(np.arccos(np.clip(-fwd[2] / max(np.linalg.norm(fwd), 1e-9), -1, 1)))
            rec.update({f'stamp_{dt}': int(cs[jp]), f'off_{dt}': jp - j, f'dt_{dt}': (cs[j] - cs[jp]) * 1e-6,
                        f'dist_{dt}': float(np.linalg.norm(T[j, :3, 3] - T[jp, :3, 3])),
                        f'axis_angle_{dt}': float(ang),
                        f'rot_deg_{dt}': float(np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1)))),
                        f'exists_{dt}': seq.image_path(int(cs[jp])).exists()})
        rows.append(rec)
    p = pd.DataFrame(rows)
    MV.mkdir(parents=True, exist_ok=True)
    p.to_csv(MV / 'prev_frames.csv', index=False)
    summ = []
    for (s, seqn), g in p.groupby(['set', 'sequence'], sort=False):
        for dt in DTS:
            d = g[f'dist_{dt}']
            summ.append(dict(set=s, sequence=seqn, dt_s=dt, rate_hz=round(g['rate_hz'].median()), queries=len(g),
                             offset_frames=int(g[f'off_{dt}'].median()), dist_med=d.median(), dist_p10=d.quantile(0.1),
                             dist_p90=d.quantile(0.9), dist_min=d.min(), share_below_0p3m=(d < 0.3).mean(),
                             travel_vs_axis_deg_med=g[f'axis_angle_{dt}'].median(),
                             rotation_deg_med=g[f'rot_deg_{dt}'].median(), images_exist=g[f'exists_{dt}'].mean()))
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.DataFrame(summ)
    s.to_csv(OUT / 'offsets.csv', index=False, float_format='%.3f')
    print(s.to_string())


# ---- step 2: matches ------------------------------------------------------------------------------
def sp(image):
    from ellipse_recog.landmarks.appearance import superpoint_features
    return superpoint_features(image, 2048, 0.5)


def lg_match(f0, f1):
    """LightGlue matches between two SuperPoint feature sets (keypoints in full-resolution pixels,
    matched at half resolution as the features were extracted). Returns (M, 2) indices and scores."""
    import torch
    from lightglue.utils import rbd
    from ellipse_recog.landmarks import appearance as A
    dev = A.torch_device()
    size = torch.tensor([FULL_HW[1] * 0.5, FULL_HW[0] * 0.5], device=dev)[None]
    feats = [{'keypoints': torch.from_numpy((kp * 0.5).astype(np.float32)).to(dev)[None],
              'descriptors': torch.from_numpy(d.astype(np.float32)).to(dev)[None], 'image_size': size} for kp, d in (f0, f1)]
    with torch.no_grad():
        out = rbd(A.lightglue_model()({'image0': feats[0], 'image1': feats[1]}))
    return out['matches'].cpu().numpy(), out['scores'].cpu().numpy()


def stage_match(a):
    df = camlm.frames()
    P = prev_frames()
    L = camlm.Loader()
    todo = [r for _, r in P.iterrows() if not mv_cache('match', r['uid']).exists()]
    t0 = time.time()
    for n, r in enumerate(shard(todo, a)):
        row = df.loc[r['frame']]
        seq = L.seq(r['sequence'])
        kq, sq, dq = sp(L.image(row))
        cached = np.load(camlm.cache('sp', r['uid']))['kp']
        same = len(cached) == len(kq) and np.abs(cached - kq).max() < 0.05
        out = dict(kp=kq.astype(np.float32), score=sq.astype(np.float32), same_as_cache=np.bool_(same))
        for i, dt in enumerate(DTS):
            if int(r[f'stamp_{dt}']) < 0:                       # no earlier frame (start of the sequence)
                m, s, kp = np.zeros((0, 2), int), np.zeros(0), np.zeros((0, 2))
            else:
                kp, _, d = sp(seq.load_image(int(r[f'stamp_{dt}'])))
                m, s = lg_match((kq, dq), (kp, d))
            out[f'idx{i}'] = m[:, 0].astype(np.int32)
            out[f'kpp{i}'] = kp[m[:, 1]].astype(np.float32)
            out[f'msc{i}'] = s.astype(np.float32)
        save_npz(mv_cache('match', r['uid']), **out)
        if n % 25 == 0:
            print(f'match {n}/{len(todo) // a.parts} {time.time() - t0:.0f} s, kp {len(kq)}, same as cache {same}, '
                  f'matches {[len(out[f"idx{i}"]) for i in range(len(DTS))]}', flush=True)


# ---- step 3: relative pose and triangulation --------------------------------------------------------
def hom(p):
    return np.c_[p, np.ones(len(p))]


def skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def sampson(F, x1, x2):
    """Signed Sampson distance (pixels) of correspondences x1 -> x2 (homogeneous pixels), x2^T F x1 = 0."""
    Fx1, Ftx2 = x1 @ F.T, x2 @ F
    num = (x2 * Fx1).sum(1)
    return num / np.sqrt(Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2 + 1e-18)


def refine_pose(R, t, pq, pp, K, iters=2):
    """Relative pose (X_p = R X_q + t, |t| = 1) refined on the Sampson error of the inliers (robust
    least squares, 5 parameters), inliers re-selected after each pass."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    Ki = np.linalg.inv(K)
    xq, xp = hom(pq), hom(pp)

    def pose(x, R0, t0, u1, u2):
        Rr = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
        tt = t0 + x[3] * u1 + x[4] * u2
        return Rr, tt / np.linalg.norm(tt)

    def F_of(R_, t_):
        return Ki.T @ skew(t_) @ R_ @ Ki

    inl = np.abs(sampson(F_of(R, t), xq, xp)) < SAMPSON_PX
    for _ in range(iters):
        if inl.sum() < 8:
            break
        u1 = np.cross(t, [0, 1.0, 0]) if abs(t[1]) < 0.9 else np.cross(t, [1.0, 0, 0])
        u1 /= np.linalg.norm(u1)
        u2 = np.cross(t, u1)
        R0, t0, a_, b_ = R, t, xq[inl], xp[inl]
        sol = least_squares(lambda x: sampson(F_of(*pose(x, R0, t0, u1, u2)), a_, b_), np.zeros(5), loss='huber',
                            f_scale=0.5 * SAMPSON_PX, method='trf')
        R, t = pose(sol.x, R0, t0, u1, u2)
        inl = np.abs(sampson(F_of(R, t), xq, xp)) < SAMPSON_PX
    return R, t, inl


def essential_pose(pq, pp, K):
    """Relative pose from the essential matrix (MAGSAC), cheirality, refinement. None if it fails."""
    import cv2
    if len(pq) < 15:
        return None
    E, mask = cv2.findEssentialMat(pq, pp, K, method=cv2.USAC_MAGSAC, prob=0.99999, threshold=SAMPSON_PX,
                                   maxIters=10000)
    if E is None or E.shape[0] < 3:
        return None
    _, R, t, mask = cv2.recoverPose(E[:3], pq, pp, K, mask=mask.copy())
    R, t, inl = refine_pose(R, t.ravel(), pq, pp, K)
    return R, t, inl


def two_view(xq, xp, R, t):
    """Midpoint triangulation of normalised rays (z = 1) with X_p = R X_q + t. Returns the depth along
    the query ray (camera z), the depth in the earlier camera and the parallax angle (rad)."""
    a = xq @ R.T
    aa, bb, ab = (a * a).sum(1), (xp * xp).sum(1), (a * xp).sum(1)
    at, bt = a @ t, xp @ t
    den = np.maximum(aa * bb - ab * ab, 1e-15)
    d = (ab * bt - at * bb) / den
    e = (aa * bt - ab * at) / den
    X = d[:, None] * a + t                                     # point in the earlier camera
    cosang = ((d[:, None] * a) * X).sum(1) / np.maximum(np.linalg.norm(d[:, None] * a, axis=1) * np.linalg.norm(X, axis=1), 1e-15)
    return d, e, np.arccos(np.clip(cosang, -1, 1)), X


def pair_depths(kq, kpp, idx, R, t, K, inl):
    """Depth per query keypoint from one pair (NaN where not matched or rejected) and relative sigma."""
    n = len(kq)
    Ki = np.linalg.inv(K)
    xq = hom(kq[idx]) @ Ki.T
    xp = hom(kpp) @ Ki.T
    d, e, ang, X = two_view(xq, xp, R, t)
    uv = X @ K.T
    with np.errstate(divide='ignore', invalid='ignore'):
        err = np.linalg.norm(uv[:, :2] / uv[:, 2:] - kpp, axis=1)
    ok = inl & (d > 0) & (e > 0) & (err < REPROJ_PX) & (ang > 1e-4)
    D, S = np.full(n, np.nan), np.full(n, np.nan)
    D[idx[ok]] = d[ok]
    S[idx[ok]] = SIG_PX / K[0, 0] / np.sin(ang[ok])
    return D, S


def fuse(D, S):
    """Inverse-variance mean over pairs of depths on a common scale; a pair more than 3 sigma (and 2%)
    away from the mean is dropped once. D, S: (P, n) depth and relative sigma; returns depth, sigma."""
    with np.errstate(invalid='ignore', divide='ignore'):
        sig = D * S
        w = np.where(np.isfinite(D), 1.0 / sig ** 2, 0.0)
        m = (np.nan_to_num(D) * w).sum(0) / w.sum(0)
        bad = np.abs(D - m) > np.maximum(3 * sig, 0.02 * m)
        w = np.where(bad, 0.0, w)
        m = (np.nan_to_num(D) * w).sum(0) / w.sum(0)
        s = 1.0 / np.sqrt(w.sum(0)) / m
    ok = w.sum(0) > 0
    return np.where(ok, m, np.nan), np.where(ok, s, np.nan)


def mono_at_kp(depth, dvalid, kp_full):
    """Monocular depth at keypoints as point_rows does it: median of the nearest surface in 5 x 5 work pixels."""
    H, W = WORK_HW
    u = np.clip((kp_full[:, 0] * W / FULL_HW[1]).astype(int), 0, W - 1)
    v = np.clip((kp_full[:, 1] * H / FULL_HW[0]).astype(int), 0, H - 1)
    out = np.full(len(kp_full), np.nan)
    for i in range(len(kp_full)):
        y0, x0 = max(v[i] - 2, 0), max(u[i] - 2, 0)
        w = depth[y0:v[i] + 3, x0:u[i] + 3][dvalid[y0:v[i] + 3, x0:u[i] + 3]]
        if len(w):
            out[i] = np.median(w[w <= 1.08 * w.min()])
    return out


def height_scale(kq, d, sig, sem, K, T_cam_lidar, s0, rng):
    """Camera-only scale from the known camera height: road keypoints (Mask2Former road classes) with
    depth d (any scale; s0 brings it near metric), plane fit in the camera-centred frame with z up,
    scale = CAM_HEIGHT / distance of the camera to the plane. NaN if too few road points."""
    H, W = WORK_HW
    u = np.clip((kq[:, 0] * W / FULL_HW[1]).astype(int), 0, W - 1)
    v = np.clip((kq[:, 1] * H / FULL_HW[0]).astype(int), 0, H - 1)
    road = np.isin(sem[v, u], list(cl.ROAD)) & np.isfinite(d) & (sig < 0.05)
    if road.sum() < 30 or not np.isfinite(s0):
        return np.nan, int(road.sum())
    ray = hom(kq[road]) @ np.linalg.inv(K).T
    Q = camlm.cam_to_q(ray * (d[road] * s0)[:, None], T_cam_lidar)
    pl = cl.ground_plane(Q, None, rng, max_d=30.0, thr=0.1)
    if pl is None:
        return np.nan, int(road.sum())
    a_, b_, c_ = pl
    h = abs(c_) / np.sqrt(1 + a_ * a_ + b_ * b_)
    return s0 * cl.CAM_HEIGHT / h, int(road.sum())


TRI_SETS = {'tri2': (0, 1, 2), 'tri3': (1, 2), 'tri4': (0, 1, 2)}       # tri2: the longest kept pair only


def stage_tri(a):
    """Per query: estimated and true relative pose per pair, depth per keypoint for every sparse
    variant (own scale), and the scale factors (mono, height, lidar)."""
    df = camlm.frames()
    P = prev_frames()
    L = camlm.Loader()
    lmc = np.load(camlm.ROOT / 'lm' / 'corners.npz')
    c_frame, c_zl = lmc['frame'], lmc['zmed'][:, 0]
    todo = [r for _, r in P.iterrows() if not mv_cache('tri', r['uid']).exists()]
    t0 = time.time()
    for n, r in enumerate(shard(todo, a)):
        rng = np.random.default_rng(0)
        row = df.loc[r['frame']]
        seq = L.seq(r['sequence'])
        K, Tcl = seq.K, seq.T_cam_lidar
        z = np.load(mv_cache('match', r['uid']))
        kq = z['kp'].astype(np.float64)
        n_kp = len(kq)
        cs, Tc = seq.camera.stamps, seq.camera.T
        jq = int(np.searchsorted(cs, int(r['camera_stamp'])))
        out = dict(kp=kq.astype(np.float32))
        D_est, S_est, D_gt, S_gt = [], [], [], []
        for i, dt in enumerate(DTS):
            idx, kpp = z[f'idx{i}'].astype(int), z[f'kpp{i}'].astype(np.float64)
            jp = int(np.searchsorted(cs, int(r[f'stamp_{dt}'])))
            M = np.linalg.inv(Tc[jp]) @ Tc[jq]
            Rg, tg = M[:3, :3], M[:3, 3]
            # oracle: true pose, inliers by the Sampson distance under the true geometry
            Fg = np.linalg.inv(K).T @ skew(tg) @ Rg @ np.linalg.inv(K)
            inl_g = np.abs(sampson(Fg, hom(kq[idx]), hom(kpp))) < 2 * SAMPSON_PX
            Dg, Sg = pair_depths(kq, kpp, idx, Rg, tg, K, inl_g)
            D_gt.append(Dg); S_gt.append(Sg)
            # camera-only: essential matrix
            res = essential_pose(kq[idx], kpp, K)
            valid = res is not None
            if valid:
                R, t, inl = res
                xr = hom(kq[idx]) @ (K @ R @ np.linalg.inv(K)).T          # query points moved by the rotation only
                flow = np.linalg.norm(xr[:, :2] / xr[:, 2:] - kpp, axis=1)
                valid = inl.sum() >= 15 and np.median(flow[inl]) >= MIN_FLOW_PX
                out[f'flow{i}'] = np.float64(np.median(flow[inl])) if inl.any() else np.float64(np.nan)
            if valid:
                De, Se = pair_depths(kq, kpp, idx, R, t, K, inl)
                rot_err = np.degrees(np.arccos(np.clip((np.trace(R.T @ Rg) - 1) / 2, -1, 1)))
                dir_err = np.degrees(np.arccos(np.clip(t @ tg / max(np.linalg.norm(tg), 1e-9), -1, 1)))
                out.update({f'R{i}': R, f't{i}': t, f'inl{i}': np.int64(inl.sum()), f'rot_err{i}': np.float64(rot_err),
                            f'dir_err{i}': np.float64(dir_err)})
            else:
                De, Se = np.full(n_kp, np.nan), np.full(n_kp, np.nan)
            out[f'valid{i}'] = np.bool_(valid)
            out.update({f'Rg{i}': Rg, f'tg{i}': tg, f'matches{i}': np.int64(len(idx))})
            D_est.append(De); S_est.append(Se)
        # a pair is kept only if the direction to its camera centre agrees with that of another valid
        # pair (the vehicle drives a smooth path; a single pose cannot be checked)
        D_est, S_est = np.array(D_est), np.array(S_est)
        cdir = {i: -out[f'R{i}'].T @ out[f't{i}'] for i in range(len(DTS)) if out[f'valid{i}']}
        keep = [i for i in cdir if any(np.degrees(np.arccos(np.clip(cdir[i] @ cdir[j], -1, 1))) < DIR_AGREE_DEG
                                       for j in cdir if j != i)]
        for i in range(len(DTS)):
            out[f'kept{i}'] = np.bool_(i in keep)
        # chain the pair scales to the kept pair with the longest baseline
        lam = np.full(len(DTS), np.nan)
        ref = max(keep, default=None)
        if ref is not None:
            lam[ref] = 1.0
            for i in keep:
                if i == ref:
                    continue
                c = np.isfinite(D_est[i]) & np.isfinite(D_est[ref]) & (S_est[i] < 0.05) & (S_est[ref] < 0.05)
                if c.sum() >= 15:
                    lr = np.log(D_est[ref][c] / D_est[i][c])
                    if np.median(np.abs(lr - np.median(lr))) < 0.1:      # the two reconstructions agree in shape
                        lam[i] = np.exp(np.median(lr))
        out['lam'] = lam
        D_c = D_est * lam[:, None]
        # monocular depth at the keypoints, LiDAR depth of the keypoints (cached corner landmarks, same keypoints)
        dm, sky = camlm.load_depth(r['uid'])
        dvalid = np.isfinite(dm) & (dm > 1.0) & ~sky
        zmono = mono_at_kp(dm, dvalid, kq)
        zl = c_zl[c_frame == r['frame']].astype(np.float64)
        out['zmono'] = zmono.astype(np.float32)
        out['zlidar'] = (zl if len(zl) == n_kp else np.full(n_kp, np.nan)).astype(np.float32)
        sem = np.load(camlm.cache('sem', r['uid']))['sem']
        variants = {}
        for name, p in TRI_SETS.items():                     # pairs of the set that survived the checks
            use = [i for i in p if np.isfinite(lam[i])]
            if name == 'tri2':
                use = use[-1:]
            out[f'pairs_{name}'] = np.int64(len(use))
            variants[name] = fuse(D_c[use], S_est[use]) if use else (np.full(n_kp, np.nan), np.full(n_kp, np.nan))
        variants['orc4'] = fuse(np.array(D_gt), np.array(S_gt))
        variants['orc2'] = fuse(np.array(D_gt)[[2]], np.array(S_gt)[[2]])
        for name, (d, s) in variants.items():
            good = np.isfinite(d) & (s < 0.05)
            m = good & np.isfinite(zmono)
            s_mono = float(np.median(zmono[m] / d[m])) if m.sum() >= 10 else np.nan
            m = good & np.isfinite(out['zlidar'])
            s_lidar = float(np.median(out['zlidar'][m] / d[m])) if m.sum() >= 10 else np.nan
            s_h, n_road = height_scale(kq, d, s, sem, K, Tcl, s_mono if np.isfinite(s_mono) else np.nan, rng)
            out.update({f'd_{name}': d.astype(np.float32), f's_{name}': s.astype(np.float32),
                        f'scale_mono_{name}': np.float64(s_mono), f'scale_height_{name}': np.float64(s_h),
                        f'scale_lidar_{name}': np.float64(s_lidar), f'n_road_{name}': np.int64(n_road)})
        save_npz(mv_cache('tri', r['uid']), **out)
        if n % 25 == 0:
            msg = ' '.join(f'{k}:{int(np.isfinite(out[f"d_{k}"]).sum())}' for k in variants)
            print(f'tri {n}/{len(todo) // a.parts} {time.time() - t0:.0f} s  {msg}  lam {np.round(lam, 3)}', flush=True)


# ---- step 4: DA3 any-view ---------------------------------------------------------------------------
DA3_MODES = ('none', 'est', 'gt')


def stage_da3mv(a):
    """Writes the list of (query, earlier frames) and the pose inputs, then runs the worker in the da3
    environment. Modes: ``none`` (images only), ``est`` (poses of tri4, kept pairs only, unit scale),
    ``gt`` (true poses; oracle)."""
    df = camlm.frames()
    P = prev_frames()
    L = camlm.Loader()
    modes = a.modes or list(DA3_MODES)
    lines, poses = [], {}
    for _, r in P.iterrows():
        seq = L.seq(r['sequence'])
        if any(int(r[f'stamp_{dt}']) < 0 for dt in DTS):
            continue
        paths = [str(seq.image_path(int(r['camera_stamp'])))] + [str(seq.image_path(int(r[f'stamp_{dt}']))) for dt in DTS]
        poses['K'] = seq.K
        z = np.load(mv_cache('tri', r['uid'])) if set(modes) - {'none'} else None
        for mode in modes:
            if (MV / 'da3mv' / mode / r['uid'][:2] / f'{r["uid"]}.npz').exists():
                continue
            if mode == 'none':
                lines.append(f'{r["uid"]} none ' + ' '.join(paths))
                continue
            ext, use = [np.eye(4)], [paths[0]]
            for i in range(len(DTS)):
                if mode == 'gt':
                    R, t = z[f'Rg{i}'], z[f'tg{i}']
                elif np.isfinite(z['lam'][i]):
                    R, t = z[f'R{i}'], z[f't{i}'] * z['lam'][i]
                else:
                    continue
                E = np.eye(4)
                E[:3, :3], E[:3, 3] = R, t
                ext.append(E)
                use.append(paths[1 + i])
            if len(use) < 2:
                continue
            poses[f'{r["uid"]}_{mode}'] = np.asarray(ext)
            lines.append(f'{r["uid"]} {mode} ' + ' '.join(use))
    order = {u: k for k, u in enumerate(P['uid'])}
    lines = shard(sorted(lines, key=lambda s: (DA3_MODES.index(s.split()[1]), order[s.split()[0]])), a)
    if a.limit:
        lines = lines[:a.limit]
    lst = MV / 'da3mv' / f'list_{a.part}.txt'
    lst.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text('\n'.join(lines) + '\n')
    np.savez(str(lst) + '.poses.npz', **poses)
    print(f'{len(lines)} DA3 runs', flush=True)
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    subprocess.run([str(DA3_ENV), '-I', str(Path(__file__).resolve()), '_da3worker', str(lst), str(MV / 'da3mv')],
                   check=True, env=env)


def stage_landmarks(a):
    """Positions of every corner, Mask2Former segment and SAM mask of a query image with every depth
    variant, in the camera-centred frame (LiDAR axes) at the variant's base scale (camera-only: the
    monocular median scale; oracle: metric), plus per frame the factors to the other scales
    (``SCALES``). Rows are in the order of the cached landmark files (checked through the LiDAR
    position, which is recomputed)."""
    df = camlm.frames()
    P = prev_frames()
    L = camlm.Loader()
    def complete(uid):
        p = mv_cache('lmf', uid)
        if not p.exists():
            return False
        base = np.load(p)['base']
        return all(np.isfinite(base[VARS.index(v)]) or da3_depth(uid, DENSE[v]) is None for v in DENSE)

    todo = [r for _, r in P.iterrows() if not complete(r['uid'])]
    t0 = time.time()
    for n, r in enumerate(shard(todo, a)):
        p = mv_cache('lmf', r['uid'])
        prev = dict(np.load(p)) if p.exists() else None
        save_npz(p, **frame_landmarks(df.loc[r['frame']], L, prev))
        if n % 20 == 0:
            print(f'landmarks {n}/{len(todo) // a.parts} {time.time() - t0:.0f} s', flush=True)


VARS = ('da3mv', 'da3mv_est', 'da3mv_gt', 'tri2', 'tri3', 'tri4', 'tri4f', 'orc4', 'orc4f')
DENSE = {'da3mv': 'none', 'da3mv_est': 'est', 'da3mv_gt': 'gt'}
ORACLE = ('da3mv_gt', 'orc4', 'orc4f')
SPARSE_OF = {'tri4f': 'tri4', 'orc4f': 'orc4'}
SCALES = ('base', 'height', 'lidar')        # base = monocular median (camera-only) or metric (oracle)
TYPES = ('corners', 'sem', 'sam')
GATE = 0.05                                  # triangulated points used inside masks and for the fused ratio
FUSE_RADIUS = 25                             # work pixels: neighbours of a corner for the fused ratio


def dense_factors(ctx, D, rng):
    """Height and LiDAR scale factors of a dense depth map (already at its base scale)."""
    road = np.isin(ctx.sem, list(cl.ROAD)) & np.isfinite(D) & (D > 1)
    v, u = np.nonzero(road)
    f_h = np.nan
    if len(v) >= 200:
        s = rng.choice(len(v), min(len(v), 20000), replace=False)
        Q = camlm.cam_to_q(camlm.rays(ctx.Kd, u[s], v[s]) * D[v[s], u[s]][:, None], ctx.T)
        pl = cl.ground_plane(Q, None, rng, max_d=30.0, thr=0.1)
        if pl is not None:
            f_h = cl.CAM_HEIGHT * np.sqrt(1 + pl[0] ** 2 + pl[1] ** 2) / abs(pl[2])
    zd = D[ctx.l_v, ctx.l_u]
    ok = np.isfinite(zd) & (zd > 1) & (ctx.l_z < 60)
    f_l = float(np.median(ctx.l_z[ok] / zd[ok])) if ok.sum() >= 100 else np.nan
    return f_h, f_l


def mask_pixels(t, uid):
    if t == 'sem':
        return cl.sem_masks(uid)[0]
    return cl.sam_masks(uid)[0]


def frame_landmarks(row, L, prev: dict | None = None) -> dict:
    """All variants of one frame; with ``prev`` (an earlier result) only the dense variants missing
    there are computed (the DA3 runs finish at different times)."""
    uid = row['uid']
    rng = np.random.default_rng(0)
    ctx = cl.Ctx(row, L)
    _, sky = camlm.load_depth(uid)
    cached = {t: dict(np.load(camlm.cache(f'lmf/{t}', uid))) for t in TYPES}
    nrow = {t: len(cached[t]['pos']) for t in TYPES}
    out = {f'q_{t}': np.full((nrow[t], len(VARS), 3), np.nan, np.float32) for t in TYPES}
    out.update({f'sig_{t}': np.full((nrow[t], len(VARS)), np.nan, np.float32) for t in TYPES})
    out.update({f'ntri_{t}': np.zeros((nrow[t], len(VARS)), np.int16) for t in TYPES})
    fac = np.full((len(VARS), len(SCALES)), np.nan)
    fac[:, 0] = 1.0
    base = np.full(len(VARS), np.nan)
    q_mono = {t: camlm.lidar_to_q(cached[t]['pos'][:, 2, 0].astype(np.float64), ctx.T) for t in TYPES}
    if prev is not None:
        out, fac, base = prev, prev['fac'].copy(), prev['base'].copy()
    # ---- dense variants: the study's own builders with the depth map replaced
    for vi, v in enumerate(VARS):
        if v not in DENSE or np.isfinite(base[vi]):
            continue
        got = da3_depth(uid, DENSE[v])
        if got is None:
            continue
        D = got[0].astype(np.float64)
        dm = camlm.load_depth(uid)[0]
        ok = np.isfinite(D) & (D > 0) & np.isfinite(dm) & (dm > 1) & ~sky
        s = 1.0 if v in ORACLE else float(np.median(dm[ok] / D[ok]))
        base[vi] = s
        D = (D * s).astype(np.float32)
        ctx.depth, ctx.dvalid, ctx.scale = D, np.isfinite(D) & (D > 1.0) & ~sky, 1.0
        fac[vi, 1:] = dense_factors(ctx, D, rng)
        for t, fn in (('sem', cl.build_sem), ('sam', cl.build_sam), ('corners', cl.build_corners)):
            res = fn(ctx)
            ref = cached[t]['pos'][:, 0, 0]
            same = np.allclose(res['pos'][:, 0, 0], ref, equal_nan=True, atol=1e-4)
            out[f'lidar_same_{t}'] = np.bool_(same and out.get(f'lidar_same_{t}', True))
            out[f'q_{t}'][:, vi] = camlm.lidar_to_q(res['pos'][:, 2, 0].astype(np.float64), ctx.T)
    if prev is not None:
        out['fac'], out['base'] = fac, base
        return out
    # ---- sparse variants: triangulated keypoints
    z = np.load(mv_cache('tri', uid))
    kp = z['kp'].astype(np.float64)
    H, W = WORK_HW
    ku = np.clip((kp[:, 0] * W / FULL_HW[1]).astype(int), 0, W - 1)
    kv = np.clip((kp[:, 1] * H / FULL_HW[0]).astype(int), 0, H - 1)
    kpix = kv * W + ku
    ray = hom(kp) @ np.linalg.inv(ctx.K).T
    zmono = z['zmono'].astype(np.float64)
    masks = {t: mask_pixels(t, uid) for t in ('sem', 'sam')}
    members = {t: [np.flatnonzero(np.isin(kpix, mv * W + mu)) for mv, mu in masks[t]] for t in masks}
    for vi, v in enumerate(VARS):
        if v in DENSE:
            continue
        sv = SPARSE_OF.get(v, v)
        d, sg = z[f'd_{sv}'].astype(np.float64), z[f's_{sv}'].astype(np.float64)
        s = 1.0 if v in ORACLE else float(z[f'scale_mono_{sv}'])
        if not np.isfinite(s):
            continue
        base[vi] = s
        fac[vi, 1] = z[f'scale_height_{sv}'] / z[f'scale_mono_{sv}'] if v not in ORACLE else np.nan
        fac[vi, 2] = z[f'scale_lidar_{sv}'] / s
        dq = d * s
        Qk = camlm.cam_to_q(ray * dq[:, None], ctx.T)
        good = np.isfinite(dq) & (sg < GATE)
        fused = v in SPARSE_OF
        ratio = dq / zmono
        if not fused:                                        # corners: the keypoint's own depth (every sigma; gated later)
            out['q_corners'][:, vi] = Qk
            out['sig_corners'][:, vi] = sg
            out['ntri_corners'][:, vi] = np.isfinite(dq)
        else:
            qc = q_mono['corners'].copy()
            nt = np.zeros(len(kp), np.int16)
            src = np.flatnonzero(good & np.isfinite(ratio))
            qc[src] = Qk[src]
            nt[src] = 1
            if len(src):
                from scipy.spatial import cKDTree
                tree = cKDTree(np.c_[ku[src], kv[src]])
                rest = np.flatnonzero(~(good & np.isfinite(ratio)) & np.isfinite(zmono))
                for i, nb in zip(rest, tree.query_ball_point(np.c_[ku[rest], kv[rest]], FUSE_RADIUS)):
                    nb = src[nb]
                    nb = nb[np.abs(zmono[nb] / zmono[i] - 1) < 0.1]           # same surface by the monocular depth
                    if len(nb):
                        qc[i] = q_mono['corners'][i] * np.median(ratio[nb])
                        nt[i] = -len(nb)
            out['q_corners'][:, vi] = qc
            out['ntri_corners'][:, vi] = nt
        for t in ('sem', 'sam'):
            for mi, (mv, mu) in enumerate(masks[t]):
                inside = members[t][mi][good[members[t][mi]]]
                if fused:
                    rr = ratio[inside]
                    rr = rr[np.isfinite(rr)]
                    if len(rr) >= 2:
                        out[f'q_{t}'][mi, vi] = q_mono[t][mi] * np.median(rr)
                        out[f'ntri_{t}'][mi, vi] = len(rr)
                    else:
                        out[f'q_{t}'][mi, vi] = q_mono[t][mi]
                    continue
                if len(inside) < 3:
                    continue
                e, _, k = cl.estimate(Qk[inside], dq[inside], mu.mean(), mv.mean(), ctx.Kd, ctx.T, 3)
                out[f'q_{t}'][mi, vi] = e[0]
                out[f'sig_{t}'][mi, vi] = np.median(sg[inside])
                out[f'ntri_{t}'][mi, vi] = k
    out['fac'], out['base'] = fac, base
    return out


def da3_depth(uid: str, mode: str):
    """Query-view depth of a DA3 any-view run at the work resolution, confidence, and the run's data."""
    p = MV / 'da3mv' / mode / uid[:2] / f'{uid}.npz'
    if not p.exists():
        return None
    z = np.load(p)
    d = z['depth'].astype(np.float32)
    assert d.shape == WORK_HW, d.shape
    return d, z['conf'].astype(np.float32), z


# ---- step 5: position error against the LiDAR position ---------------------------------------------
SEL = ('sem_obj', 'corners_struct', 'corners_static', 'sam_static')
RANGE_BINS = [0, 10, 20, 40, 60]
ANGLE_BINS = [0, 5, 10, 20, 40, 180]


def source_names():
    """Depth sources of the tables: the two monocular references, then variant@scale (sparse corners
    additionally with the stricter gate ':g02')."""
    out = ['monoraw', 'mono']
    for v in VARS:
        for sc in SCALES:
            if v in ORACLE and sc == 'height':
                continue
            out.append(f'{v}@{"gt" if (v in ORACLE and sc == "base") else ("mono" if sc == "base" else sc)}')
            if v in ('tri2', 'tri3', 'tri4', 'orc4'):
                out.append(out[-1] + ':g02')
    return out


def parse_source(name):
    v, rest = name.split('@')
    sc, _, gate = rest.partition(':')
    return v, {'gt': 'base', 'mono': 'base'}.get(sc, sc), (0.02 if gate == 'g02' else GATE)


_ROWS = {}


def load_rows(t: str) -> dict:
    """Landmark rows of type t of every query frame with few-frame data: cached fields (study files),
    positions of every variant at base scale, the per-frame scale factors, angle to the travel direction."""
    if t in _ROWS:
        return _ROWS[t]
    df = camlm.frames()
    P = prev_frames()
    L = camlm.Loader()
    parts = []
    for _, r in P.iterrows():
        p = mv_cache('lmf', r['uid'])
        if not p.exists():
            continue
        c = dict(np.load(camlm.cache(f'lmf/{t}', r['uid'])))
        m = np.load(p)
        n = len(c['pos'])
        if not n:
            continue
        T = L.seq(r['sequence']).T_cam_lidar
        z = np.load(mv_cache('tri', r['uid']))
        tg = z['tg2']
        if int(r['stamp_0.5']) >= 0 and np.linalg.norm(tg) > 0.05:
            cdir = -z['Rg2'].T @ tg
            trav = camlm.cam_to_q(-cdir[None] / np.linalg.norm(cdir), T)[0]
        else:
            trav = np.full(3, np.nan)
        ql = camlm.lidar_to_q(c['pos'][:, 0, 0].astype(np.float64), T)
        with np.errstate(invalid='ignore'):
            ang = np.degrees(np.arccos(np.clip(ql @ trav / np.linalg.norm(ql, axis=1), -1, 1)))
        parts.append(dict(frame=np.full(n, r['frame']), cls=c['cls'], area=c['area'], border=c['border'], stab=c['stab'],
                          pos=c['pos'][:, :, 0].astype(np.float64), zmed=c['zmed'], q=m[f'q_{t}'].astype(np.float64),
                          sig=m[f'sig_{t}'], ntri=m[f'ntri_{t}'], fac=np.repeat(m['fac'][None], n, 0), ql=ql, angle=ang,
                          offs=np.repeat(camlm.lidar_to_q(np.zeros((1, 3)), T), n, 0)))
    out = {k: np.concatenate([p_[k] for p_ in parts]) for k in parts[0]}
    out['set'] = df['set'].values[out['frame']]
    _ROWS[t] = out
    return out


def source_q(R: dict, name: str) -> np.ndarray:
    """q positions (camera-centred, LiDAR axes, metres) of every row for one source; NaN where none."""
    if name in ('monoraw', 'mono'):
        return R['pos'][:, 2 if name == 'monoraw' else 1] + R['offs']
    v, sc, gate = parse_source(name)
    vi, si = VARS.index(v), SCALES.index(sc)
    f = R['fac'][:, vi, si]
    if sc == 'height':                                     # camera height not measurable: monocular median scale
        f = np.where(np.isfinite(f), f, 1.0)
    q = R['q'][:, vi] * f[:, None]
    if v in ('tri2', 'tri3', 'tri4', 'orc4'):
        q[~(R['sig'][:, vi] < gate)] = np.nan
    return q


def selection(t_sel: str, R: dict) -> np.ndarray:
    import redetect as rd
    return rd.VARIANTS[t_sel][1](R)


def stage_error(a):
    """Main table: 3D distance between each landmark's position with a depth source and its LiDAR-depth
    position (same landmark, same estimator 'median'), LiDAR range < 60 m. Per source: coverage (share of
    the landmarks with a LiDAR position that get a position), median error, share within 0.5 / 0.8 / 1.5
    m, and the monocular errors on the same landmarks (paired). By direction, class, range, angle."""
    import redetect as rd
    lab = rd.labels()
    rows = []
    for ts in SEL:
        t = rd.VARIANTS[ts][0]
        R = load_rows(t)
        sel = selection(ts, R)
        rng_ = np.linalg.norm(R['pos'][:, 0, :2], axis=1)
        ok_l = sel & np.isfinite(R['pos'][:, 0]).all(1) & (rng_ < rd.MAX_RANGE)
        dirn = np.where(np.isin(R['set'], ['B', 'B2', 'D']), 'opposite', 'same')
        keys = {'all': np.full(len(sel), 'all'), 'direction': dirn, 'set': R['set'],
                'class': np.array([lab.get(int(c), str(c)) for c in R['cls']]),
                'range': np.asarray(pd.cut(rng_, RANGE_BINS, labels=['<10', '10-20', '20-40', '40-60']), dtype=object).astype(str),
                'angle': np.asarray(pd.cut(R['angle'], ANGLE_BINS, labels=['<5', '5-10', '10-20', '20-40', '>40']), dtype=object).astype(str)}
        errs, exy = {}, {}
        for s in source_names():
            q = source_q(R, s)
            errs[s] = np.linalg.norm(q - R['ql'], axis=1)
            exy[s] = np.linalg.norm(q[:, :2] - R['ql'][:, :2], axis=1)          # ground plane (z up in q)
        for s in source_names():
            e = errs[s]
            has = ok_l & np.isfinite(e)
            for by, kv in keys.items():
                for b in np.unique(kv[ok_l]):
                    ref = ok_l & (kv == b)
                    m = has & (kv == b)
                    if ref.sum() < 20:
                        continue
                    em, er = errs['monoraw'][m], errs['mono'][m]
                    rows.append(dict(type=ts, source=s, by=by, bin=b, landmarks=int(ref.sum()), with_pos=int(m.sum()),
                                     coverage=m.sum() / ref.sum(), images=len(np.unique(R['frame'][m])),
                                     err_med=np.median(e[m]) if m.any() else np.nan,
                                     err_p75=np.percentile(e[m], 75) if m.any() else np.nan,
                                     within_0p5=np.mean(e[m] <= 0.5) if m.any() else np.nan,
                                     within_0p8=np.mean(e[m] <= 0.8) if m.any() else np.nan,
                                     within_1p5=np.mean(e[m] <= 1.5) if m.any() else np.nan,
                                     errxy_med=np.median(exy[s][m]) if m.any() else np.nan,
                                     xy_within_0p8=np.mean(exy[s][m] <= 0.8) if m.any() else np.nan,
                                     monoraw_errxy_med_same=np.nanmedian(exy['monoraw'][m]) if m.any() else np.nan,
                                     monoraw_err_med_same=np.nanmedian(em) if m.any() else np.nan,
                                     monoraw_within_0p8_same=np.nanmean(em <= 0.8) if m.any() else np.nan,
                                     mono_err_med_same=np.nanmedian(er) if m.any() else np.nan,
                                     mono_within_0p8_same=np.nanmean(er <= 0.8) if m.any() else np.nan))
        print(f'error {ts}: {ok_l.sum()} landmarks with a LiDAR position', flush=True)
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / 'error_all.csv', index=False, float_format='%.4f')
    for by in ('all', 'direction', 'class', 'range', 'angle', 'set'):
        res[res['by'] == by].to_csv(OUT / f'error_{by}.csv', index=False, float_format='%.3f')
    return res


# ---- step 6: re-detection (redetect.py measurement with extra depth sources) -------------------------
REDETECT_SOURCES = ['da3mv@mono', 'da3mv@lidar', 'da3mv_est@mono', 'da3mv_est@lidar', 'da3mv_gt@gt',
                    'tri2@mono:g02', 'tri3@mono:g02', 'tri4@mono:g02', 'tri4@lidar:g02', 'tri4@mono', 'tri4@lidar',
                    'tri4f@mono', 'tri4f@lidar', 'orc4@gt:g02', 'orc4@gt', 'orc4f@gt']


def mv_data(sources):
    """redetect.Data whose landmark files carry extra depth sources (estimator axis: 'median' only).
    redetect's module-level SOURCES is replaced so that its own positions() finds them."""
    import redetect as rd
    src = ('lidar', 'mono', 'monoraw') + tuple(sources)
    rd.SOURCES = src

    class MVData(rd.Data):
        def lm(self, t):
            if t in self.cache:
                return self.cache[t]
            z = dict(np.load(camlm.ROOT / 'lm' / f'{t}.npz'))
            n = len(z['frame'])
            pos = np.full((n, len(src), 1, 3), np.nan, np.float32)
            zmed = np.full((n, len(src)), np.nan, np.float32)
            pos[:, :3, 0], zmed[:, :3] = z['pos'][:, :, 0], z['zmed']
            R = load_rows(t)
            zf = z['frame']
            assert np.all(np.diff(zf) >= 0)
            idx = np.empty(len(R['frame']), int)
            for k in np.unique(R['frame']):
                rr = np.flatnonzero(R['frame'] == k)
                a_, b_ = np.searchsorted(zf, k, 'left'), np.searchsorted(zf, k, 'right')
                assert b_ - a_ == len(rr), (t, k)
                idx[rr] = np.arange(a_, b_)
            assert np.allclose(z['pos'][idx, 0, 0], R['pos'][:, 0], equal_nan=True)
            Tcl = {s_: camlm.Loader().seq(s_).T_cam_lidar for s_ in np.unique(self.df['sequence'])}
            zax = np.stack([Tcl[s_][2, :3] for s_ in self.df['sequence'].values[R['frame']]])      # camera z axis in q
            for j, s in enumerate(sources, 3):
                q = source_q(R, s)
                pos[idx, j, 0] = q - R['offs']
                zmed[idx, j] = (q * zax).sum(1)
            z['pos'], z['zmed'] = pos, zmed
            self.cache[t] = z
            return z
    return MVData()


def redetect_rows(D, ts, sources, maps=(('M1', 'lidar'), ('M2', None))):
    import redetect as rd
    t, fsel = rd.VARIANTS[ts]
    sel = fsel(D.lm(t))
    rows, imgs = [], []
    for side, msrc in maps:
        tree, nmap, nobs = rd.map_tree(D, t, sel, side, msrc, 'median')
        for qsrc in sources:
            lmk = rd.measure(D, t, sel, qsrc, 'median', tree)
            img = rd.per_image(D, lmk)
            key = dict(variant=ts, est='median', map=side, map_src=msrc or 'lidar_obj', query_src=qsrc)
            imgs.append(img.assign(**key))
            for r in rd.summarise(img):
                rows.append(dict(**key, map_landmarks=nmap, **r))
            print(f'{ts:15s} {side} {qsrc:15s} map {nmap}', flush=True)
    return rows, imgs


def pass_rows(res: pd.DataFrame) -> pd.DataFrame:
    """The agreed criterion (redetect.pass_table) in both opposite-direction groups."""
    key = ['variant', 'est', 'map', 'map_src', 'query_src']
    o = res[res['group'].isin(['opposite (B, B2, D)', 'opposite w/o B2'])].copy()
    o['pass'] = (o['n_med'] >= 40) & (o['share_med_0.8'] >= 0.40) & (o['chance_0.8'] <= 0.5 * o['share_0.8'])
    s = res[res['group'] == 'same (A, C)'][key + ['n_med', 'share_0.8', 'share_med_0.8', 'chance_0.8', 'refound_med']]
    s = s.rename(columns={c: f'same_{c}' for c in ['n_med', 'share_0.8', 'share_med_0.8', 'chance_0.8', 'refound_med']})
    o = o.merge(s, on=key, how='left')
    cols = key + ['group', 'images', 'map_landmarks', 'n_med', 'n_p10', 'share_0.5', 'share_0.8', 'share_1.5', 'share_med_0.8',
                  'chance_0.8', 'refound_med', 'pass', 'same_n_med', 'same_share_0.8', 'same_share_med_0.8',
                  'same_chance_0.8', 'same_refound_med']
    return o[cols]


def stage_redetect(a):
    """Share found again against M1 (same type from the map images, LiDAR depth) and M2 (LiDAR object
    map), with redetect.py's definitions; the LiDAR / monocular rows are recomputed and compared with
    camlm/results/main_all.csv as a check of the extension."""
    sources = a.sources or REDETECT_SOURCES
    D = mv_data(sources)
    rows, imgs = [], []
    for ts in SEL:
        r_, i_ = redetect_rows(D, ts, ['lidar', 'mono', 'monoraw'] + list(sources))
        rows += r_
        imgs += i_
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / 'redetect_all.csv', index=False, float_format='%.4f')
    pd.concat(imgs).to_csv(OUT / 'redetect_per_image.csv.gz', index=False, float_format='%.3f')
    p = pass_rows(res)
    p.to_csv(OUT / 'redetect_pass.csv', index=False, float_format='%.3f')
    # check: reference rows equal to the other agent's table
    ref = pd.read_csv(camlm.ROOT / 'results' / 'main_all.csv')
    key = ['variant', 'est', 'map', 'map_src', 'query_src', 'group']
    m = res[res['query_src'].isin(['lidar', 'mono', 'monoraw'])].merge(ref, on=key, suffixes=('', '_ref'))
    dev = {c: float(np.nanmax(np.abs(m[c] - m[f'{c}_ref']))) for c in ('n_med', 'share_0.8', 'chance_0.8', 'share_med_0.8')}
    print(f'check against main_all.csv: {len(m)} rows, largest differences {dev}')
    (OUT / 'redetect_check.txt').write_text(f'rows compared {len(m)}; largest absolute differences {dev}\n')
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 500):
        print(p[p['group'] == 'opposite w/o B2'][['variant', 'map', 'query_src', 'n_med', 'share_0.8', 'share_med_0.8',
                                                    'chance_0.8', 'pass', 'same_share_0.8']].to_string())


# ---- step 8: run time ---------------------------------------------------------------------------------
def machine_load() -> str:
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as e:                                # noqa: BLE001  (diagnosis text only)
            return f'n/a ({e})'
    return (f'uptime: {run(["uptime"])}; nvidia-smi: '
            f'{run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader"])}')


def stage_timing(a):
    """Run time per query of each few-frame variant, on --limit queries of A, B, C, D (default 40).
    Project side (this process, GPU for SuperPoint / LightGlue): loading the three earlier images,
    SuperPoint on them, three LightGlue matches, three relative poses, triangulation and fusion.
    DA3 side (worker in the da3 environment): DA3-LARGE-1.1 on 4 views and the monocular reference
    DA3METRIC-LARGE on the query alone, each with and without image loading. Repeat on an idle machine
    with the same command; the machine load at start and end is written next to the numbers."""
    import shutil
    import torch
    P = prev_frames()
    P = P[(P['set'] != 'B2') & (P[[f'stamp_{dt}' for dt in DTS]] >= 0).all(1)]
    n = a.limit or 40
    P = P.iloc[np.linspace(0, len(P) - 1, n).astype(int)]
    L = camlm.Loader()
    load0 = machine_load()
    sync = torch.cuda.synchronize
    rows = []
    for k, (_, r) in enumerate(P.iterrows()):
        seq = L.seq(r['sequence'])
        K = seq.K
        tq = {}
        t = time.perf_counter()
        img_q = seq.load_image(int(r['camera_stamp']))
        tq['load_query'] = time.perf_counter() - t
        sync(); t = time.perf_counter()
        kq, _, dq = sp(img_q)
        sync(); tq['superpoint_query'] = time.perf_counter() - t
        t = time.perf_counter()
        imgs = [seq.load_image(int(r[f'stamp_{dt}'])) for dt in DTS]
        tq['load_prev3'] = time.perf_counter() - t
        sync(); t = time.perf_counter()
        feats = [sp(im) for im in imgs]
        sync(); tq['superpoint_prev3'] = time.perf_counter() - t
        sync(); t = time.perf_counter()
        ms = [lg_match((kq, dq), (f[0], f[2])) for f in feats]
        sync(); tq['lightglue_3'] = time.perf_counter() - t
        t = time.perf_counter()
        poses = [essential_pose(kq[m[:, 0]], f[0][m[:, 1]], K) for (m, _), f in zip(ms, feats)]
        tq['pose_3'] = time.perf_counter() - t
        t = time.perf_counter()
        D, S = [], []
        for (m, _), f, ps in zip(ms, feats, poses):
            if ps is None:
                continue
            d_, s_ = pair_depths(kq, f[0][m[:, 1]], m[:, 0], ps[0], ps[1], K, ps[2])
            D.append(d_); S.append(s_)
        if len(D) > 1:                                        # chain to the last pair, fuse
            ref = len(D) - 1
            for i in range(ref):
                c = np.isfinite(D[i]) & np.isfinite(D[ref]) & (S[i] < 0.05) & (S[ref] < 0.05)
                D[i] = D[i] * (np.median(D[ref][c] / D[i][c]) if c.sum() >= 15 else np.nan)
            fuse(np.array(D), np.array(S))
        tq['triangulate_fuse'] = time.perf_counter() - t
        rows.append(dict(uid=r['uid'], set=r['set'], **tq))
        if k == 0:                                            # the first query includes model loading: run it again
            rows.pop()
    load1 = machine_load()
    T = pd.DataFrame(rows)
    # DA3 worker: any-view on 4 views, and the monocular model on the query alone
    tdir = MV / 'timing'
    shutil.rmtree(tdir, ignore_errors=True)
    tdir.mkdir(parents=True)
    env = {k_: v for k_, v in os.environ.items() if k_ != 'PYTHONPATH'}
    da3 = {}
    for tag, model, views in (('anyview4', DA3_MODEL, 4), ('mono1', 'depth-anything/DA3METRIC-LARGE', 1)):
        lst = tdir / f'{tag}.txt'
        lines = []
        for _, r in P.iterrows():
            seq = L.seq(r['sequence'])
            paths = [str(seq.image_path(int(r['camera_stamp'])))] + [str(seq.image_path(int(r[f'stamp_{dt}']))) for dt in DTS]
            lines.append(f'{r["uid"]} none ' + ' '.join(paths[:views]))
        lst.write_text('\n'.join(lines) + '\n')
        subprocess.run([str(DA3_ENV), '-I', str(Path(__file__).resolve()), '_da3worker', str(lst), str(tdir / tag),
                        '--model', model], check=True, env=env, capture_output=True)
        res = []
        for _, r in P.iterrows():
            z = np.load(tdir / tag / 'none' / r['uid'][:2] / f'{r["uid"]}.npz')
            res.append((float(z['time_s']), float(z['forward_s']), float(z['gpu_gb'])))
        res = np.array(res)[1:]                               # first run includes warm-up
        da3[tag] = res
    load2 = machine_load()
    summ = []
    for c in T.columns[2:]:
        summ.append(dict(stage=c, side='project env', median_ms=1e3 * T[c].median(), p90_ms=1e3 * T[c].quantile(0.9)))
    for tag, res in da3.items():
        summ.append(dict(stage=f'da3_{tag}_with_image_loading', side='da3 env', median_ms=1e3 * np.median(res[:, 0]),
                         p90_ms=1e3 * np.percentile(res[:, 0], 90)))
        summ.append(dict(stage=f'da3_{tag}_network_only', side='da3 env', median_ms=1e3 * np.median(res[:, 1]),
                         p90_ms=1e3 * np.percentile(res[:, 1], 90), gpu_peak_gb=res[:, 2].max()))
    S_ = pd.DataFrame(summ)
    S_['queries'] = len(T)
    S_['note'] = 'measured under load'
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / 'timing_per_query.csv', index=False, float_format='%.4f')
    S_.to_csv(OUT / 'timing.csv', index=False, float_format='%.1f')
    (OUT / 'timing_load.txt').write_text(f'start: {load0}\nafter project stages: {load1}\nend: {load2}\n'
                                        f'command: env -u PYTHONPATH uv run python scripts/study/fewframe_depth.py timing --limit {n}\n')
    print(S_.to_string())
    print(load0, load1, load2, sep='\n')


# ---- step 9: figures ----------------------------------------------------------------------------------
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']      # categorical slots 1-5, fixed order
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
ERR_COL = {'<= 0.8 m': (0, 160, 0), '0.8-1.5 m': (0, 190, 240), '> 1.5 m': (40, 40, 220)}       # BGR for OpenCV


def pole_rich_frames(n=2):
    """Query frames of A, B, C, D with the most poles (Mask2Former pole / utility pole / street light)
    that have a LiDAR position; one same-direction and one opposite-direction frame."""
    R = load_rows('sem')
    ok = np.isin(R['cls'], list(cl.THIN)) & np.isfinite(R['pos'][:, 0]).all(1) & (R['set'] != 'B2')
    cnt = pd.Series(R['frame'][ok]).value_counts()
    df = camlm.frames()
    out = []
    for group in (('A', 'C'), ('B', 'D')):
        c = cnt[np.isin(df['set'].values[cnt.index], group)]
        out.append(int(c.index[0]))
    return out[:n]


def _err_class(e):
    return np.where(e <= 0.8, 0, np.where(e <= 1.5, 1, 2))


def fig_overlays(k, L):
    """One query image, two rows of panels: relative depth error at the LiDAR points (monocular,
    DA3 any-view, triangulated keypoints), and landmark position error (poles/signs/objects as rings,
    corners as dots) with monocular, few-frame camera-only and few-frame with the LiDAR scale."""
    import cv2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df = camlm.frames()
    row = df.loc[k]
    uid = row['uid']
    img = L.image(row)
    s = 0.4
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lz = np.load(camlm.cache('lidar', uid))
    H, W = FULL_HW
    h, w = WORK_HW
    uu = np.minimum((lz['uv'][:, 0] * w / W).astype(int), w - 1)
    vv = np.minimum((lz['uv'][:, 1] * h / H).astype(int), h - 1)
    zl = lz['z'].astype(np.float64)
    dm, sky = camlm.load_depth(uid)
    ok = (zl < 60) & ~sky[vv, uu]
    m = np.load(mv_cache('lmf', uid))
    D = da3_depth(uid, 'none')[0].astype(np.float64)
    valid = np.isfinite(dm) & (dm > 1) & ~sky & np.isfinite(D) & (D > 0)
    D *= np.median(dm[valid] / D[valid])
    z = np.load(mv_cache('tri', uid))
    vi = VARS.index('tri4')
    dtri = z['d_tri4'] * m['base'][vi]
    gt = (z['s_tri4'] < GATE) & np.isfinite(dtri) & np.isfinite(z['zlidar'])
    panels = [('monocular (DA3 metric)', lz['uv'][ok], np.abs(dm[vv, uu][ok] / zl[ok] - 1)),
              ('DA3 any-view, 4 frames, monocular scale', lz['uv'][ok], np.abs(D[vv, uu][ok] / zl[ok] - 1)),
              ('triangulated keypoints, 4 frames, monocular scale', z['kp'][gt], np.abs(dtri[gt] / z['zlidar'][gt] - 1))]
    fig = plt.figure(figsize=(18.6, 10.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.04])
    ax = np.array([[fig.add_subplot(gs[i, j]) for j in range(3)] for i in range(2)])
    for a_, (title, uv, e) in zip(ax[0], panels):
        a_.imshow(small)
        sc = a_.scatter(uv[:, 0] * s, uv[:, 1] * s, c=np.clip(e, 0, 0.3), cmap='Blues', vmin=0, vmax=0.3,
                        s=2 if len(e) > 3000 else 10, linewidths=0)
        a_.set_title(f'{title}\nrelative depth error vs LiDAR: median {np.median(e) * 100:.1f}% (n = {len(e)})',
                     fontsize=10, color=INK)
        a_.axis('off')
    cb = fig.colorbar(sc, cax=fig.add_subplot(gs[0, 3]))
    cb.set_label('|depth / LiDAR depth - 1| (clipped at 30%)', color=INK2)
    # landmark position errors
    srcs = [('monoraw', 'monocular, model scale'), ('tri4@mono', 'triangulated, 4 frames, camera-only scale'),
            ('tri4@lidar', 'triangulated, 4 frames, LiDAR scale (diagnosis)')]
    for a_, (src, title) in zip(ax[1], srcs):
        canvas = (small[:, :, ::-1]).copy()
        counts = np.zeros(3, int)
        for t, sel_name, rad in (('corners', 'corners_struct', 3), ('sem', 'sem_obj', 9)):
            R = load_rows(t)
            rows = np.flatnonzero((R['frame'] == k) & selection(sel_name, R) & np.isfinite(R['pos'][:, 0]).all(1))
            q = source_q(R, src if src == 'monoraw' else src + (':g02' if t == 'corners' else ''))[rows]
            e = np.linalg.norm(q - R['ql'][rows], axis=1)
            uv = np.load(camlm.cache(f'lmf/{t}', uid))['uv'][rows - np.flatnonzero(R['frame'] == k)[0]]
            for (u, v_), ee in zip(uv * s, e):
                if not np.isfinite(ee):
                    continue
                c = list(ERR_COL.values())[_err_class(ee)]
                counts[_err_class(ee)] += 1
                if t == 'corners':
                    cv2.circle(canvas, (int(u), int(v_)), rad, c, -1)
                else:
                    cv2.circle(canvas, (int(u), int(v_)), rad, c, 3)
        a_.imshow(canvas[:, :, ::-1])
        a_.set_title(f'{title}\nlandmarks: {counts[0]} within 0.8 m, {counts[1]} 0.8-1.5 m, {counts[2]} beyond 1.5 m',
                     fontsize=10, color=INK)
        a_.axis('off')
    handles = [plt.Line2D([], [], marker='o', ls='', color=np.array(c[::-1]) / 255, label=lab) for lab, c in ERR_COL.items()]
    handles += [plt.Line2D([], [], marker='o', ls='', mfc='none', mec=INK2, label='ring: pole, sign, static object'),
                plt.Line2D([], [], marker='o', ls='', color=INK2, ms=4, label='dot: corner (sigma < 2%)')]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=10)
    fig.suptitle(f'Query {row["set"]} {row["condition"]} {row["sequence"][7:]} ({uid}): depth and landmark position '
                 'error against the LiDAR', color=INK)
    fig.subplots_adjust(left=0.01, right=0.96, top=0.91, bottom=0.06, wspace=0.05, hspace=0.18)
    p = FIG / f'overlay_{row["set"]}_{uid}.png'
    fig.savefig(p, dpi=80)
    plt.close(fig)
    return p


def fig_lines(by, fname, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r = pd.read_csv(OUT / f'error_{by}.csv')
    order = {'angle': ['<5', '5-10', '10-20', '20-40', '>40'], 'range': ['<10', '10-20', '20-40', '40-60']}[by]
    srcs = [('monoraw', 'monocular'), ('da3mv@mono', 'DA3 any-view, no pose input'), ('tri4@mono:g02', 'triangulated, camera-only scale'),
            ('tri4@lidar:g02', 'triangulated, LiDAR scale'), ('orc4@gt:g02', 'triangulated, true poses (oracle)')]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for a_, ts in zip(ax, ('corners_struct', 'sem_obj')):
        for c, (src, lab) in zip(SERIES, srcs):
            g = r[(r['type'] == ts) & (r['source'] == src)].set_index('bin').reindex(order)
            a_.plot(range(len(order)), g['err_med'], color=c, lw=2, marker='o', ms=6, label=lab)
        a_.axhline(0.8, color=INK2, lw=1, ls='--')
        a_.text(0, 0.8, 'match radius 0.8 m', color=INK2, fontsize=8, ha='left', va='top')
        a_.set_xticks(range(len(order)), order)
        a_.set_xlabel({'angle': 'angle between landmark ray and direction of travel (deg)', 'range': 'LiDAR range (m)'}[by],
                      color=INK2)
        a_.set_title(ts, color=INK)
        a_.set_yscale('log')
        a_.grid(True, color=GRID, lw=0.8)
        for sp_ in a_.spines.values():
            sp_.set_color(GRID)
        a_.tick_params(colors=INK2)
    ax[0].set_ylabel('median 3D position error vs LiDAR (m)', color=INK2)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc='lower center', ncol=len(lab))
    fig.suptitle(title, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / fname, dpi=110)
    plt.close(fig)


def fig_scale():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P = prev_frames()
    P = P[P['set'] != 'B2']
    E = {k: [] for k in ('mono', 'tri4', 'da3mv', 'da3mv_h', 'orc4')}
    for _, r in P.iterrows():
        m = np.load(mv_cache('lmf', r['uid']))
        fac = m['fac']
        E['mono'].append(abs(1 / float(np.load(camlm.cache('lidar', r['uid']))['scale']) - 1))
        E['tri4'].append(abs(1 / fac[VARS.index('tri4'), 2] - 1))
        E['da3mv'].append(abs(1 / fac[VARS.index('da3mv'), 2] - 1))
        E['da3mv_h'].append(abs(fac[VARS.index('da3mv'), 1] / fac[VARS.index('da3mv'), 2] - 1))
        E['orc4'].append(abs(1 / fac[VARS.index('orc4'), 2] - 1))
    labels = {'mono': 'monocular, per-image scale', 'tri4': 'triangulated, scale from monocular median',
              'da3mv': 'DA3 any-view, scale from monocular median', 'da3mv_h': 'DA3 any-view, scale from camera height',
              'orc4': 'triangulated, true poses (oracle)'}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for c, (k, v) in zip(SERIES, E.items()):
        x = np.sort(np.asarray(v, float))
        x = x[np.isfinite(x)]
        miss = 1 - len(x) / len(P)
        ax.plot(x * 100, np.arange(1, len(x) + 1) / len(P), color=c, lw=2,
                label=f'{labels[k]} (median {np.median(x) * 100:.1f}%' + (f', no value {miss * 100:.0f}%)' if miss > 0.005 else ')'))
    ax.axvline(3, color=INK2, lw=1, ls='--')
    ax.text(3.2, 0.03, '3%', color=INK2, fontsize=8)
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 1)
    ax.set_xlabel('|scale error| of the image (%), against the LiDAR', color=INK2)
    ax.set_ylabel('share of query images (A, B, C, D)', color=INK2)
    ax.grid(True, color=GRID, lw=0.8)
    for sp_ in ax.spines.values():
        sp_.set_color(GRID)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    ax.set_title('Camera-only metric scale per image', color=INK)
    fig.tight_layout()
    fig.savefig(FIG / 'scale_error_cdf.png', dpi=110)
    plt.close(fig)


def stage_figures(a):
    FIG.mkdir(parents=True, exist_ok=True)
    L = camlm.Loader()
    for k in pole_rich_frames():
        print(fig_overlays(k, L))
    fig_lines('angle', 'error_vs_angle.png', 'Position error by angle to the direction of travel (validation, A-D, B2 included)')
    fig_lines('range', 'error_vs_range.png', 'Position error by range (validation, A-D, B2 included)')
    fig_scale()
    (FIG / 'README.txt').write_text(
        'overlay_<set>_<uid>.png: top row = relative depth error at the LiDAR points (darker = larger, clipped at 30%)\n'
        'for the monocular depth, DA3 any-view on 4 frames and the triangulated keypoints (both at the camera-only\n'
        'monocular median scale); bottom row = 3D position error of the landmarks (rings: sem_obj; dots: corners_struct\n'
        'with predicted relative depth sigma < 2% for the triangulated rows) against the LiDAR-depth position.\n'
        'error_vs_angle.png, error_vs_range.png: median position error (log scale) by bin, all query sets.\n'
        'scale_error_cdf.png: per-image error of the camera-only metric scale.\n')
    print(f'figures in {FIG}')


def stage_poses(a):
    """Camera-only relative poses and keypoint depth coverage per set / condition: pairs with a pose,
    pairs kept by the direction check, errors against the true relative pose (rotation, direction of
    translation), query images without any few-frame depth, and corners per image with a depth."""
    P = prev_frames()
    rows = []
    for _, r in P.iterrows():
        z = np.load(mv_cache('tri', r['uid']))
        rec = dict(set=r['set'], condition=r['condition'], kp=len(z['kp']))
        for i, dt in enumerate(DTS):
            rec[f'pose_{dt}'] = bool(z[f'valid{i}'])
            rec[f'kept_{dt}'] = bool(z[f'kept{i}']) if f'kept{i}' in z else False
            rec[f'rot_err_deg_{dt}'] = float(z[f'rot_err{i}']) if f'rot_err{i}' in z else np.nan
            rec[f'dir_err_deg_{dt}'] = float(z[f'dir_err{i}']) if f'dir_err{i}' in z else np.nan
            rec[f'inliers_{dt}'] = int(z[f'inl{i}']) if f'inl{i}' in z else 0
        for v in ('tri2', 'tri3', 'tri4', 'orc4'):
            d, s = z[f'd_{v}'], z[f's_{v}']
            for g in (0.05, 0.02):
                rec[f'{v}_depth_sig{int(g * 100):02d}'] = int((np.isfinite(d) & (s < g)).sum())
        rec['no_depth'] = not np.isfinite(z['d_tri4']).any()
        rows.append(rec)
    d = pd.DataFrame(rows)
    out = []
    for (s_, c), g in list(d.groupby(['set', 'condition'])) + [(('all', 'A-D'), d[d['set'] != 'B2'])]:
        rec = dict(set=s_, condition=c, images=len(g), keypoints_med=g['kp'].median(), no_fewframe_depth=g['no_depth'].mean())
        for dt in DTS:
            rec.update({f'pose_{dt}': g[f'pose_{dt}'].mean(), f'kept_{dt}': g[f'kept_{dt}'].mean(),
                        f'rot_err_deg_med_{dt}': g.loc[g[f'kept_{dt}'], f'rot_err_deg_{dt}'].median(),
                        f'dir_err_deg_med_{dt}': g.loc[g[f'kept_{dt}'], f'dir_err_deg_{dt}'].median(),
                        f'dir_err_deg_p90_{dt}': g.loc[g[f'kept_{dt}'], f'dir_err_deg_{dt}'].quantile(0.9)})
        for v in ('tri2', 'tri3', 'tri4', 'orc4'):
            for gg in ('05', '02'):
                rec[f'{v}_corners_with_depth_sig{gg}_med'] = g[f'{v}_depth_sig{gg}'].median()
                rec[f'{v}_share_of_corners_sig{gg}'] = (g[f'{v}_depth_sig{gg}'] / g['kp']).median()
        out.append(rec)
    o = pd.DataFrame(out)
    o.to_csv(OUT / 'poses_coverage.csv', index=False, float_format='%.3f')
    with pd.option_context('display.width', 250, 'display.max_columns', 80):
        print(o.T.to_string())


def stage_summary(a):
    """Compact re-detection table from the per-image rows: per group (A, C per session, B, D per session,
    B2, the two opposite groups) landmarks per image, share found within 0.8 m, chance, the share of
    images without a landmark, and the median share over all images with an empty image counted as 0
    (the criterion's median skips empty images, which favours variants that give up on hard images)."""
    img = pd.read_csv(OUT / 'redetect_per_image.csv.gz')
    key = ['variant', 'map', 'query_src']
    groups = {'A': ['A'], 'B': ['B'], 'B2': ['B2'], 'opposite w/o B2': ['B', 'D'], 'opposite (B, B2, D)': ['B', 'B2', 'D'],
              'same (A, C)': ['A', 'C']}
    rows = []
    for k, g in img.groupby(key):
        sets = {**{n_: g['set'].isin(s_) for n_, s_ in groups.items()},
                **{c: g['group'] == c for c in sorted(g['group'].unique()) if ':' in c}}
        for name, m in sets.items():
            x = g[m]
            n = x['n'].values
            f, c = x['f_0.8'].values, x['c_0.8'].values
            share = np.where(n > 0, f / np.maximum(n, 1), 0.0)
            rows.append(dict(zip(key, k), group=name, images=len(x), n_med=np.median(n), img_zero=np.mean(n == 0),
                             share_0p8=f.sum() / max(n.sum(), 1), chance_0p8=c.sum() / max(n.sum(), 1),
                             share_med_0p8=np.median(share[n > 0]) if (n > 0).any() else np.nan,
                             share_med_0p8_all_images=np.median(share), refound_med=np.median(f - c)))
    s = pd.DataFrame(rows)
    s['pass'] = (s['n_med'] >= 40) & (s['share_med_0p8'] >= 0.4) & (s['chance_0p8'] <= 0.5 * s['share_0p8'])
    s['pass_all_images'] = s['pass'] & (s['share_med_0p8_all_images'] >= 0.4)
    s.to_csv(OUT / 'redetect_summary.csv', index=False, float_format='%.3f')
    with pd.option_context('display.width', 250, 'display.max_rows', 300):
        print(s[s['group'] == 'opposite w/o B2'].round(3).to_string())


# ---- step 7: objects from the few-frame dense depth ---------------------------------------------------
OBJ_SOURCES = (('da3mv', 'mono'), ('da3mv', 'lidar'), ('da3mv_gt', 'base'), ('monoraw', 'base'))


def stage_objects(a):
    """mono_objects (ground removal, clustering, filter of the LiDAR objects) on the DA3 any-view depth,
    range limit 60 m, query side in the camera-centred frame; measured against M2 (and M1 of the LiDAR
    objects of the camera view) with redetect.measure. ``monoraw`` = the same extractor on the cached
    monocular depth with the 60 m limit (the reference row of the other agent used 40 m)."""
    import types
    import redetect as rd
    from ellipse_recog.landmarks import mono_objects as mo
    df = camlm.frames()
    P = prev_frames()
    L = camlm.Loader()
    names = [f'{v}@{s}' for v, s in OBJ_SOURCES]
    src = ('lidar', 'mono', 'monoraw') + tuple(names)
    cache_p = MV / 'objects.npz'
    if not cache_p.exists():
        pos, zmed, frame, si_ = [], [], [], []
        rng = np.random.default_rng(0)
        t0 = time.time()
        for n, (_, r) in enumerate(P.iterrows()):
            row = df.loc[r['frame']]
            seq = L.seq(r['sequence'])
            dm, sky = camlm.load_depth(r['uid'])
            fr = types.SimpleNamespace(uid=r['uid'], image=np.broadcast_to(np.uint8(0), FULL_HW + (3,)), K=seq.K,
                                       T_cam_lidar=seq.T_cam_lidar)
            ctx = None
            for j, (v, sc) in enumerate(OBJ_SOURCES):
                if v == 'monoraw':
                    D = dm
                else:
                    got = da3_depth(r['uid'], DENSE[v])
                    if got is None:
                        continue
                    D = got[0].astype(np.float64)
                    ok = np.isfinite(D) & (D > 0) & np.isfinite(dm) & (dm > 1) & ~sky
                    D = D * (1.0 if v in ORACLE else float(np.median(dm[ok] / D[ok])))
                    if sc == 'lidar':
                        ctx = ctx or cl.Ctx(row, L)
                        D = D * dense_factors(ctx, D.astype(np.float32), rng)[1]
                mo.load_depth = lambda uid, tag, D=D: (D.astype(np.float32), sky)
                lm = mo.MonoObjects(scale='model', max_range=60.0).extract(fr)
                q = lm.xyz.astype(np.float64)
                pos.append(camlm.q_to_lidar(q, seq.T_cam_lidar))
                zmed.append((q * seq.T_cam_lidar[2, :3]).sum(1))
                frame += [r['frame']] * len(q)
                si_ += [3 + j] * len(q)
            if n % 50 == 0:
                print(f'objects {n}/{len(P)} {time.time() - t0:.0f} s', flush=True)
        np.savez(cache_p, pos=np.concatenate(pos), zmed=np.concatenate(zmed), frame=np.asarray(frame), src=np.asarray(si_))
    c = np.load(cache_p)
    n = len(c['frame'])
    rd.SOURCES = src
    P_ = np.full((n, len(src), 1, 3), np.nan, np.float32)
    Z = np.full((n, len(src)), np.nan, np.float32)
    P_[np.arange(n), c['src'], 0] = c['pos']
    Z[np.arange(n), c['src']] = c['zmed']
    D = rd.Data()
    D.cache['mvobj'] = dict(pos=P_, zmed=Z, frame=c['frame'].astype(np.int32), cls=np.zeros(n, np.int16))
    rd.VARIANTS['mvobj'] = ('mvobj', rd._all)
    rows = []
    for side, msrc in (('M2', None),):
        tree, nmap, _ = rd.map_tree(D, 'mvobj', np.ones(n, bool), side, msrc, 'median')
        for s in names:
            img = rd.per_image(D, rd.measure(D, 'mvobj', np.ones(n, bool), s, 'median', tree))
            for r_ in rd.summarise(img):
                rows.append(dict(variant='mono_objects', map=side, query_src=s, map_landmarks=nmap, **r_))
    res = pd.DataFrame(rows)
    ref = pd.read_csv(camlm.ROOT / 'results' / 'main_all.csv')
    ref = ref[(ref['variant'] == 'monoobj') & (ref['map'] == 'M2')].assign(variant='monoobj (other agent, 40 m)')
    res = pd.concat([res, ref[[c for c in res.columns if c in ref.columns]]], ignore_index=True)
    res.to_csv(OUT / 'objects.csv', index=False, float_format='%.4f')
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(res[res['group'].isin(['same (A, C)', 'opposite (B, B2, D)', 'opposite w/o B2'])][
            ['variant', 'map', 'query_src', 'group', 'images', 'n_med', 'n_p90', 'share_0.8', 'share_med_0.8', 'chance_0.8',
             'refound_med']].to_string())


# ================================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--modes', nargs='*')
    ap.add_argument('--sources', nargs='*')
    a = ap.parse_args(argv)
    globals()[f'stage_{a.cmd}'](a)


if __name__ == '__main__':
    main()
