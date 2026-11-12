"""Camera landmark study, step C4: a landmark submap from the 6 s of camera frames before the query.

This is a MULTI-FRAME query, not a single view: 13 images at 0.5 s spacing ending with the query image.
Relative poses inside the window are the ORACLE poses of the pose files (ground truth): an upper bound for
any odometry; diagnosis on the validation split only. Landmarks are expressed in the query's LiDAR frame.

- objects (``obj``): every ``sem_obj`` detection (Mask2Former panoptic segments of poles, utility poles,
  street lights, sign frames, traffic lights and signs, and the static street objects of ``redetect``) of
  every window frame gives a horizontal ray through its mask centre, limited to 0.6-1.4 times the range from
  its monocular depth (Depth Anything 3 metric, own cache, per-image scale of the model). Rays vote in a 2D
  grid of 0.25 m cells (a ray marks its cells and their 8 neighbours); a cell reached by rays of >= 3 frames
  whose bearings span >= 5 deg is a candidate. Candidates are taken greedily by vote count: rays within
  0.5 m (one per frame, not used by an earlier landmark) are intersected by least squares, rays further
  than 0.3 m from the intersection or outside their range gate are dropped, and >= 3 frames with a bearing
  span >= 5 deg remain -> a landmark; its rays are then used up. Height = median height of the contributing
  mask centres at the landmark's horizontal distance.
- corners: SuperPoint (2048 at half resolution) + LightGlue between consecutive window frames, tracks of
  >= 3 frames, triangulated (least squares on the rays) with the window poses; kept if every reprojection
  error <= 6 px (with the oracle poses the median track has 5.5 px) and the expected position error for
  1 px noise < 0.3 m. ``cor``: ``corners_struct`` classes; ``cors``: ``corners_static`` classes (not
  movable, sky, vegetation).

Usage (``env -u PYTHONPATH uv run python scripts/study/submap.py CMD``): ``frames``, ``depth`` (runs the
Depth Anything 3 environment), ``models``, ``build``, ``measure``, ``search``, ``table``.
Cache and results under ``WORK_ROOT/camlm_sub``.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camlm  # noqa: E402
from camera_landmarks import M2F, MOVABLE, SIGN, SKY, STATIC_OBJ, STRUCT, THIN, VEG  # noqa: E402

ROOT = camlm.bp.work_root() / 'camlm_sub'
WINDOW_S, STEP_S = 6.0, 0.5
OBJ_CLS = THIN | SIGN | STATIC_OBJ
COR_CLS = THIN | SIGN | STATIC_OBJ | STRUCT
NOT_STATIC = MOVABLE | SKY | VEG | {64}
REPROJ_PX = 6.0                      # observed with the oracle poses: median 5.5 px over all tracks
CELL = 0.25
MAX_R = 60.0
LM, SFX = 'lm', ''                   # 'lm_vo', '_vo' with --vo (camera-only odometry)


def key(seq, stamp):
    return hashlib.sha1(f'{seq}/cam/{int(stamp)}'.encode()).hexdigest()[:16]


def save(path, **a):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **a)
    tmp.replace(path)


# ---- frames -----------------------------------------------------------------------------------------
def frames():
    p = ROOT / 'windows.csv'
    if p.exists():
        return pd.read_csv(p)
    df = camlm.frames()
    q = df[(df['role'] == 'query') & df['set'].isin(['A', 'B', 'C', 'D'])].copy()
    parts = [q[q['set'].isin(['A', 'B', 'D'])]]
    for _, g in q[q['set'] == 'C'].groupby('condition'):                 # C thinned: 10 per session
        parts.append(g.iloc[np.unique(np.linspace(0, len(g) - 1, 10).round().astype(int))])
    q = pd.concat(parts)
    L = camlm.Loader()
    rows = []
    for qi, r in q.iterrows():
        seq = L.seq(r['sequence'])
        cs = seq.camera.stamps
        jq = int(np.searchsorted(cs, int(r['camera_stamp'])))
        used = set()
        for k in range(int(WINDOW_S / STEP_S) + 1):
            t = int(r['camera_stamp']) - int(k * STEP_S * 1e6)
            j = int(np.clip(np.searchsorted(cs, t), 1, len(cs) - 1))
            j = j - 1 if abs(cs[j - 1] - t) <= abs(cs[j] - t) else j
            if j in used or abs(cs[j] - t) > 60000:
                continue
            used.add(j)
            T = seq.camera.T[j]
            rows.append(dict(q=qi, quid=r['uid'], set=r['set'], condition=r['condition'], sequence=r['sequence'], k=k,
                             camera_stamp=int(cs[j]), key=key(r['sequence'], cs[j]),
                             **{f'T{i}': v for i, v in enumerate(T.ravel())}))
    w = pd.DataFrame(rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    w.to_csv(p, index=False)
    return w


def Tcam(w):
    return w[[f'T{i}' for i in range(16)]].values.reshape(-1, 4, 4)


# ---- per-frame models -------------------------------------------------------------------------------
def stage_depth(a):
    w = frames().drop_duplicates('key')
    lst = ROOT / 'depth_list.txt'
    L = camlm.Loader()
    lst.write_text('\n'.join(f"{r['key']} {L.seq(r['sequence']).image_path(int(r['camera_stamp']))}" for _, r in w.iterrows()))
    py = camlm.bp.work_root() / 'envs' / 'da3' / 'bin' / 'python'
    subprocess.run([str(py), str(camlm.bp.REPO / 'scripts/boreas/mono_depth_da3.py'), str(lst), str(ROOT / 'mono_depth')],
                   check=True)


def stage_models(a):
    """Mask2Former panoptic segments and SuperPoint keypoints per window frame; LightGlue matches per pair."""
    import torch
    import torch.nn.functional as F
    from ellipse_recog.landmarks import appearance as A
    from lightglue.utils import rbd
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    w = frames()
    uniq = w.drop_duplicates('key')
    L = camlm.Loader()
    proc = AutoImageProcessor.from_pretrained(M2F)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(M2F).eval().cuda().half()
    mean = torch.tensor(proc.image_mean, device='cuda')[:, None, None]
    std = torch.tensor(proc.image_std, device='cuda')[:, None, None]
    t0 = time.time()
    todo = [r for _, r in uniq.iterrows() if not (ROOT / 'frame' / f"{r['key']}.npz").exists()]
    for i, r in enumerate(todo):
        img = L.seq(r['sequence']).load_image(int(r['camera_stamp']))
        x = torch.from_numpy(img).cuda().permute(2, 0, 1)[None].float() / 255
        x = F.interpolate(x, size=(1360, 1632), mode='bilinear', antialias=True, align_corners=False)
        with torch.no_grad():
            out = model(pixel_values=((x - mean) / std).half())
            out.class_queries_logits = out.class_queries_logits.float()
            out.masks_queries_logits = out.masks_queries_logits.float()
            sem = proc.post_process_semantic_segmentation(out, target_sizes=[camlm.WORK_HW])[0].cpu().numpy().astype(np.uint8)
            pan = proc.post_process_panoptic_segmentation(out, threshold=0.5, mask_threshold=0.5, overlap_mask_area_threshold=0.8,
                                                          label_ids_to_fuse=set(), target_sizes=[camlm.WORK_HW])[0]
        seg = pan['segmentation'].cpu().numpy().astype(np.int16)
        info = pan['segments_info']
        kp, sc, desc = A.superpoint_features(img, 2048, 0.5)
        save(ROOT / 'frame' / f"{r['key']}.npz", sem=sem, seg=seg, seg_id=np.array([s['id'] for s in info], np.int16),
             seg_label=np.array([s['label_id'] for s in info], np.int16), kp=kp.astype(np.float32),
             desc=desc.astype(np.float16), score=sc.astype(np.float32))
        if i % 100 == 0:
            print(f'models {i}/{len(todo)} {time.time() - t0:.0f} s', flush=True)
    matcher = A.lightglue_model()
    dev = A.torch_device()
    size = torch.tensor([camlm.FULL_HW[1] * 0.5, camlm.FULL_HW[0] * 0.5], device=dev)[None]
    for qi, g in w.groupby('q'):
        p = ROOT / 'match' / f'{qi}.npz'
        if p.exists():
            continue
        g = g.sort_values('k')
        feats = [np.load(ROOT / 'frame' / f'{k_}.npz') for k_ in g['key']]
        out = {}
        for a_ in range(len(feats) - 1):
            f0, f1 = feats[a_], feats[a_ + 1]
            d0 = {'keypoints': torch.from_numpy(f0['kp'] * 0.5).to(dev)[None], 'image_size': size,
                  'descriptors': torch.from_numpy(f0['desc'].astype(np.float32)).to(dev)[None]}
            d1 = {'keypoints': torch.from_numpy(f1['kp'] * 0.5).to(dev)[None], 'image_size': size,
                  'descriptors': torch.from_numpy(f1['desc'].astype(np.float32)).to(dev)[None]}
            with torch.no_grad():
                m = rbd(matcher({'image0': d0, 'image1': d1}))['matches'].cpu().numpy()
            out[f'm{a_}'] = m.astype(np.int32)
        save(p, **out)
    print(f'models done {time.time() - t0:.0f} s', flush=True)


# ---- submap landmarks -----------------------------------------------------------------------------------
def load_depth(k):
    z = np.load(ROOT / 'mono_depth' / k[:2] / f'{k}.npz')
    return z['depth'].astype(np.float32)


def detections(fr, depth, K):
    """sem_obj detections of one frame: centre pixel (full res), monocular camera depth, class."""
    out = []
    H, W = camlm.WORK_HW
    sx, sy = camlm.FULL_HW[1] / W, camlm.FULL_HW[0] / H
    dh, dw = depth.shape
    for sid, lab in zip(fr['seg_id'], fr['seg_label']):
        if lab not in OBJ_CLS:
            continue
        v, u = np.nonzero(fr['seg'] == sid)
        if len(v) < 10:
            continue
        uc, vc = float(np.median(u)), float(np.median(v))
        d = depth[np.minimum((v * dh / H).astype(int), dh - 1), np.minimum((u * dw / W).astype(int), dw - 1)]
        d = d[np.isfinite(d) & (d > 1)]
        if len(d) < 5:
            continue
        zc = float(np.median(d[d <= 1.3 * np.quantile(d, 0.25)]))
        out.append(((uc + 0.5) * sx, (vc + 0.5) * sy, zc, int(lab)))
    return out


def build_objects(g, Ts, K):
    """Ray voting in the ground plane (ENU). Returns landmark xyz (ENU), number of frames, bearing span."""
    Kinv = np.linalg.inv(K)
    rays = []
    for fi, (kk, T) in enumerate(zip(g['key'], Ts)):
        fr = np.load(ROOT / 'frame' / f'{kk}.npz')
        for u, v, zc, lab in detections(fr, load_depth(kk), K):
            dc = Kinv @ np.array([u, v, 1.0])
            P = T[:3, :3] @ (dc * zc) + T[:3, 3]                # point at the monocular depth
            C = T[:3, 3]
            dirh = P[:2] - C[:2]
            r = float(np.linalg.norm(dirh))
            if r < 2 or r > MAX_R * 1.2:
                continue
            dirh /= r
            elev = (P[2] - C[2]) / r                            # tan of the elevation of the mask centre
            rays.append((fi, C, dirh, r, elev, lab))
    if not rays:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0, int)
    allpts = np.concatenate([r[1][None, :2] + np.outer([0.6 * r[3], 1.4 * r[3]], r[2]) for r in rays])
    lo = allpts.min(0) - 2
    shape = np.ceil((allpts.max(0) + 2 - lo) / CELL).astype(int) + 1
    marks = []
    for ri, (fi, C, dh_, r, elev, lab) in enumerate(rays):
        s = np.arange(0.6 * r, 1.4 * r, CELL * 0.5)
        xy = C[:2] + s[:, None] * dh_
        cells = np.unique(np.floor((xy - lo) / CELL).astype(int), axis=0)
        nb = (cells[:, None, :] + np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)])[None]).reshape(-1, 2)
        nb = np.unique(nb, axis=0)
        marks.append(np.c_[nb, np.full(len(nb), fi), np.full(len(nb), ri)])
    M = np.concatenate(marks)
    lin = M[:, 0] * shape[1] + M[:, 1]
    fr_pairs = np.unique(np.c_[lin, M[:, 2]], axis=0)
    cnt = np.bincount(fr_pairs[:, 0], minlength=shape[0] * shape[1]).reshape(shape)
    az = np.array([math.atan2(r[2][1], r[2][0]) for r in rays])
    ray_az = az[M[:, 3]]
    amin = np.full(shape[0] * shape[1], np.inf)
    amax = np.full(shape[0] * shape[1], -np.inf)
    # bearing span per cell, measured relative to the cell's first ray (no wrap problem for spans < 180 deg)
    ref = np.full(shape[0] * shape[1], np.nan)
    order = np.argsort(lin, kind='stable')
    first = np.r_[True, lin[order][1:] != lin[order][:-1]]
    ref[lin[order][first]] = ray_az[order][first]
    rel = (ray_az - ref[lin] + np.pi) % (2 * np.pi) - np.pi
    np.minimum.at(amin, lin, rel)
    np.maximum.at(amax, lin, rel)
    span = np.degrees(amax - amin).reshape(shape)
    from scipy.ndimage import maximum_filter
    peak = (cnt >= 3) & (span >= 5) & (cnt == maximum_filter(cnt, size=5))
    pi_, pj_ = np.nonzero(peak)
    if not len(pi_):
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0, int)
    order = np.argsort(-cnt[pi_, pj_], kind='stable')
    cand = (np.c_[pi_, pj_][order] + 0.5) * CELL + lo
    # greedy: each ray supports at most one landmark, one ray per frame; least-squares intersection of
    # the chosen rays, residual <= 0.3 m, inside every ray's range gate, bearing span >= 5 deg
    Cs = np.array([r[1][:2] for r in rays])
    Ds = np.array([r[2] for r in rays])
    Rs = np.array([r[3] for r in rays])
    Fs = np.array([r[0] for r in rays])
    used = np.zeros(len(rays), bool)
    out, nfr, spans, labs = [], [], [], []
    for x in cand:
        if any(np.linalg.norm(x - o[:2]) < 1.0 for o in out):
            continue
        rel = x - Cs
        along = (rel * Ds).sum(1)
        perp = np.abs(rel[:, 0] * Ds[:, 1] - rel[:, 1] * Ds[:, 0])
        ok = ~used & (perp <= 0.5) & (along >= 0.6 * Rs) & (along <= 1.4 * Rs)
        idx = np.flatnonzero(ok)
        if len(np.unique(Fs[idx])) < 3:
            continue
        best = {}
        for i in idx[np.argsort(perp[idx])]:                  # nearest ray per frame
            best.setdefault(Fs[i], i)
        sel = np.array(list(best.values()))
        for _ in range(2):                                    # intersection, then drop rays far from it
            A = np.zeros((2, 2))
            b = np.zeros(2)
            for i in sel:
                n_ = np.array([-Ds[i, 1], Ds[i, 0]])
                A += np.outer(n_, n_)
                b += np.outer(n_, n_) @ Cs[i]
            if abs(np.linalg.det(A)) < 1e-6:
                break
            X = np.linalg.solve(A, b)
            rel = X - Cs[sel]
            res = np.abs(rel[:, 0] * Ds[sel, 1] - rel[:, 1] * Ds[sel, 0])
            along = (rel * Ds[sel]).sum(1)
            keep = (res <= 0.3) & (along >= 0.6 * Rs[sel]) & (along <= 1.4 * Rs[sel])
            sel = sel[keep]
            if len(sel) < 3:
                break
        if len(sel) < 3 or abs(np.linalg.det(A)) < 1e-6:
            continue
        a_ = np.arctan2(Ds[sel, 1], Ds[sel, 0])
        a_ = (a_ - a_[0] + np.pi) % (2 * np.pi) - np.pi
        sp = float(np.degrees(a_.max() - a_.min()))
        if sp < 5:
            continue
        used[sel] = True
        zs = [rays[i][1][2] + rays[i][4] * np.linalg.norm(X - Cs[i]) for i in sel]
        out.append([X[0], X[1], float(np.median(zs))])
        nfr.append(len(sel))
        spans.append(sp)
        labs.append(int(np.bincount([rays[i][5] for i in sel]).argmax()))
    return np.asarray(out).reshape(-1, 3), np.asarray(nfr), np.asarray(spans), np.asarray(labs, int)


def build_corners(g, Ts, K, qi):
    """Tracks over consecutive frames, triangulated with the window poses (ENU)."""
    o = np.argsort(g['k'].values, kind='stable')              # the matches were computed query first (k = 0, 1, ...)
    g, Ts = g.iloc[o], Ts[o]
    feats = [np.load(ROOT / 'frame' / f'{k_}.npz') for k_ in g['key']]
    mz = np.load(ROOT / 'match' / f'{qi}.npz')
    off = np.cumsum([0] + [len(f['kp']) for f in feats])
    parent = np.arange(off[-1])

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a_ in range(len(feats) - 1):
        for i, j in mz[f'm{a_}']:
            ra, rb = find(off[a_] + i), find(off[a_ + 1] + j)
            if ra != rb:
                parent[rb] = ra
    roots = np.array([find(x) for x in range(off[-1])])
    fidx = np.searchsorted(off, np.arange(off[-1]), side='right') - 1
    Kinv = np.linalg.inv(K)
    out, err, labs = [], [], []
    order = np.argsort(roots, kind='stable')
    rs = roots[order]
    starts = np.flatnonzero(np.r_[True, rs[1:] != rs[:-1]])
    ends = np.r_[starts[1:], len(rs)]
    H, W = camlm.WORK_HW
    for s_, e_ in zip(starts, ends):
        members = order[s_:e_]
        fr_ = fidx[members]
        if len(np.unique(fr_)) < 3 or len(fr_) != len(np.unique(fr_)):
            continue
        kpi = members - off[fr_]
        uv = np.array([feats[f]['kp'][k] for f, k in zip(fr_, kpi)], np.float64)
        cls = [int(feats[f]['sem'][min(int(p[1] * H / camlm.FULL_HW[0]), H - 1), min(int(p[0] * W / camlm.FULL_HW[1]), W - 1)])
               for f, p in zip(fr_, uv)]
        lab = int(np.bincount(cls).argmax())
        if lab in NOT_STATIC:                                  # corners_static; corners_struct = COR_CLS subset
            continue
        A = np.zeros((3, 3))
        b = np.zeros(3)
        Cs, ds = [], []
        for f, p in zip(fr_, uv):
            d = Ts[f][:3, :3] @ (Kinv @ np.array([p[0], p[1], 1.0]))
            d /= np.linalg.norm(d)
            P_ = np.eye(3) - np.outer(d, d)
            A += P_
            b += P_ @ Ts[f][:3, 3]
            Cs.append(Ts[f][:3, 3])
            ds.append(d)
        try:
            X = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            continue
        ok = True
        info = np.zeros((3, 3))
        for f, p, C, d in zip(fr_, uv, Cs, ds):
            pc = Ts[f][:3, :3].T @ (X - C)
            if pc[2] < 1.0:
                ok = False
                break
            proj = (K @ pc)[:2] / pc[2]
            if np.linalg.norm(proj - p) > REPROJ_PX:
                ok = False
                break
            rr = np.linalg.norm(X - C)
            info += (np.eye(3) - np.outer(d, d)) / (rr / K[0, 0]) ** 2          # 1 px angular noise
        if not ok:
            continue
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            continue
        e = float(np.sqrt(np.trace(cov)))
        if e < 0.3:
            out.append(X)
            err.append(e)
            labs.append(lab)
    return np.asarray(out).reshape(-1, 3), np.asarray(err), np.asarray(labs, int)


def stage_build(a):
    w = frames()
    L = camlm.Loader()
    df = camlm.frames()
    T_all = camlm.poses(df)
    rows = []
    t0 = time.time()
    for n_, (qi, g) in enumerate(w.groupby('q')):
        p = ROOT / LM / f'{qi}.npz'
        if p.exists() or n_ % a.parts != a.part:
            continue
        g = g.sort_values('k', ascending=False)                # oldest first, query last
        Ts = Tcam(g)
        K, T_cl = L.calib(df.loc[qi])
        if a.vo:                                              # camera-only relative poses, anchored at the query image
            z = np.load(ROOT / 'vo' / f'{qi}.npz')
            kq = list(g['k'].values)
            T_q = Ts[kq.index(0)]
            Ts = np.stack([T_q @ z['T_q_cam'][k_] for k_ in kq])
        T_ml = T_all[qi]                                      # query LiDAR pose (ground truth)
        inv = np.linalg.inv(T_ml)
        obj, nfr, span, olab = build_objects(g, Ts, K)
        cors, cerr, clab = build_corners(g, Ts, K, qi)
        st = np.isin(clab, list(COR_CLS))
        cor = cors[st]
        to_l = lambda X: X @ inv[:3, :3].T + inv[:3, 3] if len(X) else np.zeros((0, 3))
        dist = float(np.linalg.norm(Ts[0][:3, 3] - Ts[-1][:3, 3]))
        save(p, obj=to_l(obj), obj_frames=nfr, obj_span=span, obj_cls=olab, cor=to_l(cor), cors=to_l(cors), cor_err=cerr,
             cor_cls=clab,
             window_m=np.float64(dist), frames=np.int64(len(g)))
        if n_ % 20 == 0:
            print(f'build {n_} {len(obj)} objects, {len(cor)} / {len(cors)} corners, window {dist:.0f} m, {time.time() - t0:.0f} s',
                  flush=True)


def stage_vo(a):
    """Camera-only window poses: essential matrix per consecutive pair (LightGlue matches, RANSAC), scale of
    each step from the monocular depth of the nearer frame at the triangulated inliers, chained from the query
    image backwards. Saves T_q_cam[k] (frame k's camera in the query camera frame) and its error against the
    oracle (diagnosis)."""
    import cv2
    w = frames()
    L = camlm.Loader()
    df = camlm.frames()
    rows = []
    for n_, (qi, g) in enumerate(w.groupby('q')):
        g = g.sort_values('k')
        K, _ = L.calib(df.loc[qi])
        feats = [np.load(ROOT / 'frame' / f'{k_}.npz') for k_ in g['key']]
        mz = np.load(ROOT / 'match' / f'{qi}.npz')
        Tq = [np.eye(4)]
        steps = []
        for a_ in range(len(feats) - 1):
            m = mz[f'm{a_}']
            p0 = feats[a_]['kp'][m[:, 0]].astype(np.float64)
            p1 = feats[a_ + 1]['kp'][m[:, 1]].astype(np.float64)
            Tstep = np.eye(4)
            if len(m) >= 20:
                E, inl = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
                if E is not None and E.shape == (3, 3):
                    _, R, t, inl2 = cv2.recoverPose(E, p0, p1, K, mask=inl)
                    ok = inl2.ravel() > 0
                    if ok.sum() < 10:
                        steps.append(Tstep)
                        Tq.append(Tq[-1] @ np.linalg.inv(Tstep))
                        continue
                    P0 = K @ np.c_[np.eye(3), np.zeros(3)]
                    P1 = K @ np.c_[R, t]
                    X = cv2.triangulatePoints(P0, P1, np.ascontiguousarray(p0[ok].T), np.ascontiguousarray(p1[ok].T))
                    X = (X[:3] / X[3]).T
                    zt = X[:, 2]
                    d = load_depth(g['key'].values[a_])
                    dh, dw = d.shape
                    uu = np.minimum((p0[ok][:, 0] * dw / camlm.FULL_HW[1]).astype(int), dw - 1)
                    vv = np.minimum((p0[ok][:, 1] * dh / camlm.FULL_HW[0]).astype(int), dh - 1)
                    zm = d[vv, uu]
                    good = (zt > 0.05) & np.isfinite(zm) & (zm > 1) & (zm < 40)
                    if good.sum() >= 10:
                        sc = float(np.median(zm[good] / zt[good]))
                        Tstep[:3, :3], Tstep[:3, 3] = R, t.ravel() * sc       # x_{a+1} = R x_a + s t
            steps.append(Tstep)
            Tq.append(Tq[-1] @ np.linalg.inv(Tstep))               # cam_{a+1} -> query camera
        Tq = np.stack(Tq)
        To = Tcam(g)
        Tq_or = np.stack([np.linalg.inv(To[0]) @ T for T in To])
        perr = np.linalg.norm(Tq[:, :3, 3] - Tq_or[:, :3, 3], axis=1)
        dist = np.linalg.norm(Tq_or[:, :3, 3], axis=1)
        save(ROOT / 'vo' / f'{qi}.npz', T_q_cam=Tq, pos_err=perr, dist=dist)
        rows.append(dict(q=qi, set=df['set'].values[qi], window_m=float(dist[-1]), end_err_m=float(perr[-1]),
                         end_err_rel=float(perr[-1] / max(dist[-1], 1e-3)), max_err_m=float(perr.max())))
    r = pd.DataFrame(rows)
    (ROOT / 'results').mkdir(parents=True, exist_ok=True)
    r.to_csv(ROOT / 'results' / 'vo_error.csv', index=False)
    print(r.groupby('set')[['window_m', 'end_err_m', 'end_err_rel', 'max_err_m']].median())


# ---- measurement ---------------------------------------------------------------------------------------
def submap_landmarks(qi, kind):
    z = np.load(ROOT / LM / f'{qi}.npz')
    X = z[kind]
    return X, z


def stage_measure(a):
    import redetect as R
    df = camlm.frames()
    T_all = camlm.poses(df)
    w = frames()
    D = R.Data()
    m2 = R.m2_map()
    t, fsel = R.VARIANTS['corners_struct']
    m1_xyz, _ = R.merged_map(D, t, fsel(D.lm(t)), 'lidar', 'median')
    t2, fsel2 = R.VARIANTS['corners_static']
    m1s_xyz, _ = R.merged_map(D, t2, fsel2(D.lm(t2)), 'lidar', 'median')
    trees = {'M2': m2['tree'], 'M1': cKDTree(m1_xyz), 'M1s': cKDTree(m1s_xyz)}
    # LiDAR positions of the query frame's own sem_obj detections (for the object position error)
    zs = D.lm('sem')
    so = R.VARIANTS['sem_obj'][1](zs)
    rows = []
    rng = np.random.default_rng(0)
    for qi in sorted(w['q'].unique()):
        z = np.load(ROOT / LM / f'{qi}.npz')
        T = T_all[qi]
        for kind, mname in (('obj', 'M2'), ('obj', 'M1'), ('cor', 'M1'), ('cor', 'M2'), ('cors', 'M1s')):
            X = z[kind]
            if len(X):
                X = X[np.linalg.norm(X[:, :2], axis=1) < MAX_R]
            Xm = X @ T[:3, :3].T + T[:3, 3] if len(X) else np.zeros((0, 3))
            row = dict(q=qi, set=df['set'].values[qi], group=D.group[qi], kind=kind, map=mname, n=len(X),
                       window_m=float(z['window_m']))
            if len(X):
                d, _ = trees[mname].query(Xm)
                row['f_0.5'], row['f_0.8'] = int((d <= 0.5).sum()), int((d <= 0.8).sum())
                ch5, ch8 = 0.0, 0.0
                for _ in range(10):
                    ang, r_ = rng.uniform(0, 2 * np.pi), rng.uniform(3, 8)
                    dc, _ = trees[mname].query(Xm + [r_ * math.cos(ang), r_ * math.sin(ang), 0])
                    ch5 += (dc <= 0.5).sum() / 10
                    ch8 += (dc <= 0.8).sum() / 10
                row['c_0.5'], row['c_0.8'] = ch5, ch8
            if kind == 'obj' and mname == 'M2' and len(X):
                sel = so & (zs['frame'] == qi)
                P = zs['pos'][sel, 0, 0].astype(np.float64)              # LiDAR source, median estimator
                P = P[np.isfinite(P).all(1)]
                if len(P):
                    dd, _ = cKDTree(P[:, :2]).query(X[:, :2])
                    row['lidar_matched'] = int((dd < 2.0).sum())
                    row['lidar_err_med'] = float(np.median(dd[dd < 2.0])) if (dd < 2.0).any() else np.nan
            rows.append(row)
    r = pd.DataFrame(rows)
    (ROOT / 'results').mkdir(parents=True, exist_ok=True)
    r.to_csv(ROOT / 'results' / f'found_per_query{SFX}.csv', index=False)
    out = []
    for (kind, mname), g in r.groupby(['kind', 'map']):
        for gname, sets in (('same (A, C)', ['A', 'C']), ('opposite (B, D)', ['B', 'D']), ('A', ['A']), ('C', ['C']),
                            ('B', ['B']), ('D', ['D'])):
            h = g[g['set'].isin(sets)]
            n = h['n'].sum()
            out.append(dict(kind=kind, map=mname, group=gname, queries=len(h), n_med=float(h['n'].median()),
                            n_p10=float(h['n'].quantile(0.1)), n_p90=float(h['n'].quantile(0.9)),
                            window_m_med=float(h['window_m'].median()),
                            share_0_5=float(h['f_0.5'].sum() / max(n, 1)), chance_0_5=float(h['c_0.5'].sum() / max(n, 1)),
                            share_0_8=float(h['f_0.8'].sum() / max(n, 1)), chance_0_8=float(h['c_0.8'].sum() / max(n, 1)),
                            refound_med=float((h['f_0.8'] - h['c_0.8']).median()),
                            lidar_err_med=float(h['lidar_err_med'].median()) if 'lidar_err_med' in h else np.nan,
                            lidar_matched_share=float(h['lidar_matched'].sum() / max(n, 1)) if 'lidar_matched' in h else np.nan))
    res = pd.DataFrame(out)
    res.to_csv(ROOT / 'results' / f'found{SFX}.csv', index=False, float_format='%.3f')
    print(res.to_string())


def stage_search(a):
    """Exhaustive pose search with the S5 rule of posesearch.py (3D distance, coarse to fine) on submap landmarks."""
    import torch
    import posesearch as PS
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    df = camlm.frames()
    T_all = camlm.poses(df)
    w = frames()
    _, T_cl = camlm.Loader().calib(df.iloc[0])
    c_cam = -T_cl[:3, :3].T @ T_cl[:3, 3]
    mapframes = df[df['role'] == 'map'][['x', 'y', 'z']].values
    qs = sorted(w['q'].unique())
    for name in a.configs:
        kind, mname, rad = name.split('_')                    # e.g. obj_M2_0.8
        rad = float(rad)
        mp = PS.map_objects({'M2': 'M2', 'M1': 'M1_struct', 'M1s': 'M1_static'}[mname])
        step = 2.0 if mname == 'M2' else 1.0
        gpos, grot, _, nalong, length = PS.grid(step, None if mname == 'M2' else mapframes)
        nbr = PS.neighbours(gpos + np.einsum('pij,j->pi', grot, c_cam), mp['xyz'])
        cfg = ((), mname, 'dist', None, rad, None, 'lidar', step)
        path = ROOT / 'results' / f'search_{name}{SFX}.csv'
        done = set(pd.read_csv(path)['q']) if path.exists() else set()
        rows = []
        t0 = time.time()
        print(f'{name}: {len(gpos)} grid poses, {length / 1000:.2f} km of trajectory', flush=True)
        for n_, qi in enumerate(qs):
            if qi in done or not (ROOT / LM / f'{qi}.npz').exists():
                continue
            X = np.load(ROOT / LM / f'{qi}.npz')[kind]
            K, Tq = camlm.Loader().calib(df.loc[qi])
            q = X + Tq[:3, :3].T @ Tq[:3, 3] if len(X) else np.zeros((0, 3))
            r = np.hypot(q[:, 0], q[:, 1])
            q = q[(r > 2) & (r < MAX_R)]
            r = np.hypot(q[:, 0], q[:, 1])
            Lq = np.c_[np.arctan2(q[:, 1], q[:, 0]), r, np.arctan2(q[:, 2], r), q[:, 2]]
            T = T_all[qi]
            true_xy, true_head = T[:2, 3], PS.heading(T[:3, :3])
            gi = int(np.argmin(np.linalg.norm(gpos[:, :2] - true_xy[None], axis=1)))
            if len(Lq):
                truth, vals, gmax = PS.fine_query(Lq, cfg, gpos, grot, nbr, mp, c_cam, true_xy, true_head, gi)
            else:
                truth, vals, gmax = 0, np.zeros(0), 0.0
            rows.append(dict(q=qi, set=df['set'].values[qi], group=w[w['q'] == qi]['condition'].iloc[0], n=len(Lq),
                             truth=truth, wrong_max=float(vals.max()) if len(vals) else 0.0, rank=1 + int((vals > truth).sum()),
                             ties=int((vals == truth).sum()), peaks=len(vals), grid_km=length / 1000))
            if len(rows) % 20 == 0:
                print(f'  {name} {n_ + 1}/{len(qs)} {time.time() - t0:.0f} s', flush=True)
                old = [pd.read_csv(path)] if path.exists() else []
                pd.concat(old + [pd.DataFrame(rows)]).to_csv(path, index=False)
                done |= {r_['q'] for r_ in rows}
                rows = []
        old = [pd.read_csv(path)] if path.exists() else []
        if rows:
            pd.concat(old + [pd.DataFrame(rows)]).to_csv(path, index=False)
        print(f'{name}: done in {time.time() - t0:.0f} s', flush=True)


def stage_table(a):
    import posesearch as PS
    rows = []
    for p in sorted((ROOT / 'results').glob('search_*.csv')):
        d = pd.read_csv(p)
        for gname, sets in (('same (A, C)', ['A', 'C']), ('opposite (B, D)', ['B', 'D']), ('A', ['A']), ('C', ['C']),
                            ('B', ['B']), ('D', ['D'])):
            g = d[d['set'].isin(sets)]
            if len(g):
                rows.append(dict(score=p.stem[7:], group=gname, grid_km=float(d['grid_km'].iloc[0]), **PS.summarise(g)))
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / 'results' / 'search.csv', index=False, float_format='%.3f')
    print(r.to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd')
    ap.add_argument('--configs', nargs='*', default=['obj_M2_0.8', 'obj_M2_0.5', 'cor_M1_0.8', 'cor_M1_0.5'])
    ap.add_argument('--gpu-gb', type=float, default=5.0)
    ap.add_argument('--vo', action='store_true', help='use the camera-only window poses (stage vo)')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    a = ap.parse_args(argv)
    global LM, SFX
    if a.vo:
        LM, SFX = 'lm_vo', '_vo'
    if a.cmd == 'frames':
        w = frames()
        print(w.groupby('set')['q'].nunique(), len(w), w['key'].nunique())
    else:
        globals()[f'stage_{a.cmd}'](a)


if __name__ == '__main__':
    main()
