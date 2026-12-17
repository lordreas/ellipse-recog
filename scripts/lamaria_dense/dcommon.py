"""Shared code of the dense-facade study on LaMAria (agent lamaria_dense): C1 odometry without truth, images,
motion stereo between frames of one camera.

Frames. W = odometry frame of the C1 OKVIS run (causal trajectory, `lamaria_colcfg/r1/<seq>/C1/raw`); S = C1 IMU
frame; C = pinhole camera (ASL images, already rectified to pinhole by the dataset, 758 x 572 / 757 x 569, f = 241 px).
T_SC per camera: the C1 online estimate (`extrinsics.txt`, t xyz + q xyzw; constant over the run). No truth is read
in this file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'lamaria_aerial'))
sys.path.insert(0, str(HERE.parent / 'lamaria'))
import common as lc  # noqa: E402

MAIN = lc.MAIN
OUT = MAIN / 'data' / 'work' / 'demos' / 'lamaria_dense'
import os  # noqa: E402
DEPTH = OUT / os.environ.get('LAMARIA_DENSE_DEPTH', 'depth')       # depth cache (variant folders for the check)
COLCFG = MAIN / 'data' / 'work' / 'demos' / 'lamaria_colcfg'
REP = 'r1'
CAMS = ('cam0', 'cam1')
DEV = ['sequence_2_11', 'R_11_5cp']
HELD = ['sequence_1_19', 'R_12_10cp']
TEST = ['R_13_15cp', 'sequence_1_20']
ALL = DEV + HELD + TEST


def quat_xyzw_to_R(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Odo:
    """C1 causal odometry of a sequence, cameras and images. No truth."""

    def __init__(self, seq):
        self.seq = seq
        raw = COLCFG / REP / seq / 'C1' / 'raw'
        c = pd.read_csv(raw / 'causal_trajectory.csv')
        sid = c['state_id'].to_numpy()
        drops = np.flatnonzero(np.diff(sid) < 0)
        if len(drops):
            c = c.iloc[drops[-1] + 1:]
        c = c.drop_duplicates('state_id', keep='first').sort_values('t_ns').reset_index(drop=True)
        self.t_w = c['t_ns'].to_numpy(np.int64)
        self.T_WS = lc.T_of(c[['px', 'py', 'pz']].to_numpy(float), c[['qx', 'qy', 'qz', 'qw']].to_numpy(float))
        ex = {}
        for line in open(raw / 'extrinsics.txt'):
            a = line.split()
            if len(a) >= 11 and a[0] == 'FRAME':
                ex[int(a[2])] = (np.array(a[4:7], float), np.array(a[7:11], float))   # last value per camera
        self.T_SC = {}
        for ci, cam in enumerate(CAMS):
            t, q = ex[ci]
            T = np.eye(4)
            T[:3, :3] = quat_xyzw_to_R(q)
            T[:3, 3] = t
            self.T_SC[cam] = T
        cal = lc.calibration(seq)
        self.K = {cm: np.array([[cal[cm]['params'][0], 0, cal[cm]['params'][2]],
                                [0, cal[cm]['params'][1], cal[cm]['params'][3]], [0, 0, 1]]) for cm in CAMS}
        self.size = {cm: (cal[cm]['resolution']['width'], cal[cm]['resolution']['height']) for cm in CAMS}
        root = lc.DATA / seq / 'asl_folder' / seq / 'aria'
        self.img_dir = {cm: root / cm / 'data' for cm in CAMS}
        fr = pd.read_csv(root / 'cam0' / 'data.csv', header=None, comment='#', names=['t', 'f'])
        f = fr['t'].to_numpy(np.int64)
        self.frames = f[(f >= self.t_w[0]) & (f <= self.t_w[-1])]

    def T_WS_at(self, t):
        return lc.interp_poses(self.t_w, self.T_WS, np.atleast_1d(t))[0]

    def T_WC(self, t, cam):
        return self.T_WS_at(np.atleast_1d(t)) @ self.T_SC[cam]

    def image(self, cam, t):
        im = cv2.imread(str(self.img_dir[cam] / f'{t}.png'), cv2.IMREAD_GRAYSCALE)
        return im


# ---------------------------------------------------------------- motion stereo
SGBM = dict(blockSize=5, P1=8 * 25, P2=32 * 25, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
            speckleRange=2, preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
NDISP = 128


def _sgbm(L, R, ndisp=NDISP):
    m = cv2.StereoSGBM_create(minDisparity=0, numDisparities=ndisp, **SGBM)
    d = m.compute(L, R).astype(np.float32) / 16.0
    d[d <= 0.5] = np.nan
    return d


def pair_depth(im_i, im_j, K_i, K_j, T_WC_i, T_WC_j, size, ndisp=NDISP, zmax=40.0):
    """Depth map (h, w) in the original pixel grid of frame i from the pair (i, j) of one camera; nan where none.
    Rectified with the relative pose; disparity by semi-global matching; points re-projected into frame i."""
    w, h = size
    T_ji = np.linalg.inv(T_WC_j) @ T_WC_i                     # X_j = R X_i + t
    R, t = T_ji[:3, :3], T_ji[:3, 3]
    z0 = np.zeros(5)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K_i, z0, K_j, z0, (w, h), R, t, flags=cv2.CALIB_ZERO_DISPARITY,
                                                alpha=-1, newImageSize=(w, h))
    m1 = cv2.initUndistortRectifyMap(K_i, z0, R1, P1, (w, h), cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(K_j, z0, R2, P2, (w, h), cv2.CV_32FC1)
    ri = cv2.remap(im_i, *m1, cv2.INTER_LINEAR)
    rj = cv2.remap(im_j, *m2, cv2.INTER_LINEAR)
    vertical = abs(P2[1, 3]) > abs(P2[0, 3])
    if vertical:
        ri, rj = ri.T.copy(), rj.T.copy()
        bx = P2[1, 3]
    else:
        bx = P2[0, 3]
    # bx = -f * B for the usual left (i) / right (j) order; else i is the right image: flip trick
    if bx < 0:
        d = _sgbm(ri, rj, ndisp)
    else:
        d = _sgbm(rj[:, ::-1].copy(), ri[:, ::-1].copy(), ndisp)[:, ::-1]
    if vertical:
        d = d.T
    f = P1[0, 0]
    B = abs(bx) / f
    Z = f * B / d                                            # depth along the rectified axis of camera i
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = P1[0, 2], P1[1, 2]
    Xr = np.stack([(uu - cx) / f * Z, (vv - cy) / P1[1, 1] * Z, Z], -1)
    ok = np.isfinite(Z) & (Z > 0.5) & (Z < zmax)
    Xi = Xr[ok] @ R1                                         # rectified -> camera i (X_i = R1^T X_r)
    D = np.full((h, w), np.nan, np.float32)
    zi = Xi[:, 2]
    good = zi > 0.3
    Xi, zi = Xi[good], zi[good]
    u = np.round(K_i[0, 0] * Xi[:, 0] / zi + K_i[0, 2]).astype(int)
    v = np.round(K_i[1, 1] * Xi[:, 1] / zi + K_i[1, 2]).astype(int)
    k = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, zi = u[k], v[k], zi[k]
    o = np.argsort(-zi)                                      # nearest written last
    D[v[o], u[o]] = zi[o]
    return D, B


def baseline(T_a, T_b):
    return float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))


def pick_partners(O: Odo, cam, t, bmin=0.4, bmax=1.2, max_dt=2.0e9, max_rot=25.0):
    """Partner frames of the same camera before and after t whose camera centre is bmin-bmax away (nearest to the
    middle of the range), relative rotation <= max_rot deg and baseline not along the optical axis (|cos| < 0.7)."""
    Ti = O.T_WC(t, cam)[0]
    out = []
    fr = O.frames
    k = int(np.searchsorted(fr, t))
    for direc in (-1, 1):
        best, bb = None, 1e9
        j = k + direc
        while 0 <= j < len(fr) and abs(fr[j] - t) <= max_dt:
            Tj = O.T_WC(fr[j], cam)[0]
            b = baseline(Ti, Tj)
            if b > bmax:
                break
            if b >= bmin:
                dv = (Tj[:3, 3] - Ti[:3, 3]) / b
                cz = abs(dv @ Ti[:3, 2])
                Rr = Ti[:3, :3].T @ Tj[:3, :3]
                ang = np.degrees(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
                if cz < 0.7 and ang <= max_rot:
                    sc = abs(b - 0.5 * (bmin + bmax))
                    if sc < bb:
                        best, bb = fr[j], sc
            j += direc
        if best is not None:
            out.append(int(best))
    return out


def frame_depth(O: Odo, cam, t, rel=0.04, absd=0.1, **kw):
    """Fused depth of frame t: depth maps of the pairs with the partner frames; a pixel is kept when the two pair
    depths agree within rel * z + absd (with one partner only: no depth). Returns (D, info)."""
    parts = pick_partners(O, cam, t, **kw)
    if len(parts) < 2:
        return None, dict(n_part=len(parts))
    Ti = O.T_WC(t, cam)[0]
    im_i = O.image(cam, t)
    Ds, Bs = [], []
    for tj in parts:
        D, B = pair_depth(im_i, O.image(cam, tj), O.K[cam], O.K[cam], Ti, O.T_WC(tj, cam)[0], O.size[cam])
        Ds.append(D)
        Bs.append(B)
    a, b = Ds
    agree = np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) <= rel * 0.5 * (a + b) + absd)
    F = np.where(agree, 0.5 * (a + b), np.nan).astype(np.float32)
    info = dict(n_part=2, b0=Bs[0], b1=Bs[1], valid_a=float(np.isfinite(a).mean()), valid_b=float(np.isfinite(b).mean()),
                agree=float(agree.mean()), agree_of_both=float(agree.sum() / max(1, (np.isfinite(a) & np.isfinite(b)).sum())))
    return F, info


def depth_to_points(D, K, T_WC, step=2, zmax=25.0):
    """Points (N, 3) in W and their pixel rows (N,) from a depth map, every step-th pixel."""
    h, w = D.shape
    vv, uu = np.mgrid[0:h:step, 0:w:step]
    Z = D[0:h:step, 0:w:step]
    ok = np.isfinite(Z) & (Z < zmax)
    Z, uu, vv = Z[ok], uu[ok], vv[ok]
    Pc = np.c_[(uu - K[0, 2]) / K[0, 0] * Z, (vv - K[1, 2]) / K[1, 1] * Z, Z]
    return Pc @ T_WC[:3, :3].T + T_WC[:3, 3], vv.astype(np.int16), Z


# ---------------------------------------------------------------- plane sweep (multi-view, any motion direction)
PS = dict(zmin=1.5, zmax=40.0, ndepth=128, win=7, min_zncc=0.5, min_std=4.0, rel=0.04, absd=0.08, min_disp=6.0)


def pick_neighbours(O: Odo, cam, t, targets=(0.5, 1.0), max_dt=3.0e9, max_rot=30.0):
    """Neighbour frames of the same camera on each side of t: for each target baseline (m) the frame whose camera
    centre distance is nearest to it (relative rotation <= max_rot deg). Returns {-1: [t...], +1: [t...]}."""
    fr = O.frames
    k = int(np.searchsorted(fr, t))
    lo, hi = np.searchsorted(fr, t - max_dt), np.searchsorted(fr, t + max_dt)
    cand = fr[lo:hi]
    T = O.T_WC(cand, cam)
    Ti = O.T_WC(t, cam)[0]
    b = np.linalg.norm(T[:, :3, 3] - Ti[:3, 3], axis=1)
    tr = np.einsum('ij,nij->n', Ti[:3, :3], T[:, :3, :3])
    ang = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
    out = {-1: [], 1: []}
    for direc in (-1, 1):
        side = (cand < t) if direc < 0 else (cand > t)
        for tg in targets:
            ok = side & (ang <= max_rot) & (np.abs(b - tg) <= 0.4 * tg)
            if ok.any():
                j = np.flatnonzero(ok)[np.argmin(np.abs(b[ok] - tg))]
                if int(cand[j]) not in out[direc]:
                    out[direc].append(int(cand[j]))
    return out


class Sweeper:
    """Plane sweep of fronto-parallel planes (inverse depth uniform in [1/zmax, 1/zmin]) with ZNCC over a win x win
    window, on the GPU. Two independent estimates per reference frame (neighbours before / after); a pixel is kept
    when both are valid and agree within rel * z + absd."""

    def __init__(self, size, K, p=None, device='cuda'):
        import torch
        self.torch = torch
        self.p = dict(PS, **(p or {}))
        self.dev = device
        w, h = size
        self.w, self.h = w, h
        self.K = torch.tensor(K, dtype=torch.float32, device=device)
        self.Ki = torch.linalg.inv(self.K)
        v, u = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                              torch.arange(w, device=device, dtype=torch.float32), indexing='ij')
        self.rays = (torch.stack([u, v, torch.ones_like(u)], -1).reshape(-1, 3) @ self.Ki.T)   # (HW, 3), z = 1
        self.invd = torch.linspace(1 / self.p['zmin'], 1 / self.p['zmax'], self.p['ndepth'], device=device)

    def _box(self, x):
        F = self.torch.nn.functional
        k = self.p['win']
        return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)

    def cost_volume(self, Ir, Ins, Tns, chunk=16):
        """Ir (h, w) float, Ins list of (h, w), Tns list of 4x4 (X_n = T X_r). Returns cost (D, h, w) = mean over
        neighbours of 1 - ZNCC (2 where the warp leaves the image), and the parallax (D, h, w) in pixels per unit
        relative depth change of the best-baseline neighbour (for the disparity rule)."""
        torch = self.torch
        F = torch.nn.functional
        h, w = self.h, self.w
        mr = self._box(Ir[None, None])
        sr = (self._box(Ir[None, None] ** 2) - mr ** 2).clamp_min(1e-6).sqrt()
        D = len(self.invd)
        cost = torch.zeros((D, h, w), device=self.dev)
        par = torch.zeros((D, h, w), device=self.dev)
        for In, T in zip(Ins, Tns):
            T = torch.tensor(T, dtype=torch.float32, device=self.dev)
            R, t = T[:3, :3], T[:3, 3]
            Rr = self.rays @ R.T                     # (HW, 3)
            KR = Rr @ self.K.T
            Kt = self.K @ t
            In4 = In[None, None]
            for d0 in range(0, D, chunk):
                iv = self.invd[d0:d0 + chunk]        # (c,)
                # x_n ~ K (R ray / invd + t) ~ K R ray + invd K t
                P = KR[None] + iv[:, None, None] * Kt[None, None]          # (c, HW, 3)
                z = P[..., 2].clamp_min(1e-6)
                u = P[..., 0] / z
                v = P[..., 1] / z
                ok = (P[..., 2] > 1e-3) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
                g = torch.stack([u / (w - 1) * 2 - 1, v / (h - 1) * 2 - 1], -1).reshape(-1, h, w, 2)
                Wp = F.grid_sample(In4.expand(len(iv), 1, h, w), g, align_corners=True, mode='bilinear',
                                   padding_mode='zeros')            # (c, 1, h, w)
                mw = self._box(Wp)
                sw = (self._box(Wp ** 2) - mw ** 2).clamp_min(1e-6).sqrt()
                cr = self._box(Wp * Ir[None, None]) - mw * mr
                zn = (cr / (sw * sr))[:, 0]
                c = torch.where(ok.reshape(-1, h, w), 1 - zn, torch.full_like(zn, 2.0))
                cost[d0:d0 + chunk] += c
                # parallax: shift of the projection for a 1% change of inverse depth, in pixels
                P2 = KR[None] + (iv * 1.01)[:, None, None] * Kt[None, None]
                z2 = P2[..., 2].clamp_min(1e-6)
                sh = torch.hypot(P2[..., 0] / z2 - u, P2[..., 1] / z2 - v).reshape(-1, h, w) * 100
                par[d0:d0 + chunk] = torch.maximum(par[d0:d0 + chunk], torch.where(ok.reshape(-1, h, w), sh, 0))
        return cost / len(Ins), par, sr[0, 0]

    def depth(self, cost, par):
        """Winner-take-all with a parabola in inverse depth. Returns z (h, w), zncc (h, w), disparity (h, w) =
        pixels per unit relative depth change at the winner (100 x the shift for 1%)."""
        torch = self.torch
        D = cost.shape[0]
        c0, k = cost.min(0)
        km = (k - 1).clamp(0, D - 1)
        kp = (k + 1).clamp(0, D - 1)
        cm = cost.gather(0, km[None])[0]
        cp = cost.gather(0, kp[None])[0]
        den = cm - 2 * c0 + cp
        off = torch.where((den > 1e-6) & (k > 0) & (k < D - 1), 0.5 * (cm - cp) / den, torch.zeros_like(den))
        step = self.invd[1] - self.invd[0]
        iv = self.invd[k] + off * step
        z = 1 / iv.clamp_min(1e-6)
        edge = (k == 0) | (k == D - 1)
        z = torch.where(edge, torch.full_like(z, float('nan')), z)
        disp = par.gather(0, k[None])[0]
        return z, 1 - c0, disp

    def frame(self, Ir, sets):
        """Ir (h, w) uint8; sets: list of two lists of (image uint8, T_nr). Returns fused depth (numpy, nan where
        rejected) and stats."""
        torch = self.torch
        p = self.p
        f32 = lambda a: torch.tensor(a, dtype=torch.float32, device=self.dev)
        Irt = f32(Ir)
        zs = []
        for S in sets:
            cost, par, sr = self.cost_volume(Irt, [f32(a) for a, _ in S], [T for _, T in S])
            z, zn, disp = self.depth(cost, par)
            ok = (zn >= p['min_zncc']) & (sr >= p['min_std']) & (disp >= p['min_disp']) & torch.isfinite(z)
            zs.append(torch.where(ok, z, torch.full_like(z, float('nan'))))
        a, b = zs
        both = torch.isfinite(a) & torch.isfinite(b)
        agree = both & ((a - b).abs() <= p['rel'] * 0.5 * (a + b) + p['absd'])
        Fz = torch.where(agree, 0.5 * (a + b), torch.full_like(a, float('nan')))
        st = dict(valid_a=float(torch.isfinite(a).float().mean()), valid_b=float(torch.isfinite(b).float().mean()),
                  agree=float(agree.float().mean()), agree_of_both=float(agree.sum() / both.sum().clamp_min(1)))
        return Fz.cpu().numpy(), st, (a.cpu().numpy(), b.cpu().numpy())


def sweep_frame(O: Odo, cam, t, SW: Sweeper, targets=(0.5, 1.0)):
    nb = pick_neighbours(O, cam, t, targets)
    if not nb[-1] or not nb[1]:
        return None, dict(n_before=len(nb[-1]), n_after=len(nb[1])), None
    Ti = O.T_WC(t, cam)[0]
    sets = []
    for direc in (-1, 1):
        S = []
        for tj in nb[direc]:
            Tj = O.T_WC(tj, cam)[0]
            S.append((O.image(cam, tj), np.linalg.inv(Tj) @ Ti))
        sets.append(S)
    Fz, st, ab = SW.frame(O.image(cam, t), sets)
    st.update(n_before=len(nb[-1]), n_after=len(nb[1]))
    return Fz, st, ab


# ---------------------------------------------------------------- smoothed odometry and image-based relative poses
def smooth_poses(t, T, sigma_s=0.25):
    """Gaussian smoothing (sigma in s) of positions and of quaternions (sign-aligned weighted mean) of a trajectory."""
    from scipy.spatial.transform import Rotation as Rot
    ts = (t - t[0]) / 1e9
    q = Rot.from_matrix(T[:, :3, :3]).as_quat()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    p = T[:, :3, 3]
    out = T.copy()
    half = int(np.ceil(3 * sigma_s / max(np.median(np.diff(ts)), 1e-3)))
    n = len(ts)
    P2 = np.zeros_like(p)
    Q2 = np.zeros_like(q)
    for i in range(n):
        a, b = max(0, i - half), min(n, i + half + 1)
        wgt = np.exp(-0.5 * ((ts[a:b] - ts[i]) / sigma_s) ** 2)
        wgt /= wgt.sum()
        P2[i] = wgt @ p[a:b]
        Q2[i] = wgt @ q[a:b]
    Q2 /= np.linalg.norm(Q2, axis=1)[:, None]
    out[:, :3, :3] = Rot.from_quat(Q2).as_matrix()
    out[:, :3, 3] = P2
    return out


class Feats:
    """SIFT key points of grid frames (cached)."""

    def __init__(self, n=1500):
        self.sift = cv2.SIFT_create(nfeatures=n)
        self.cache = {}
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def get(self, key, im):
        if key not in self.cache:
            kp, de = self.sift.detectAndCompute(im, None)
            self.cache[key] = (np.array([k.pt for k in kp], np.float32).reshape(-1, 2), de)
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[key]

    def rel_pose(self, fi, fj, K, T_odo, max_rot=5.0, max_tang=30.0, min_inl=40):
        """Relative pose X_j = R X_i + t from the essential matrix of SIFT matches, translation length from the
        odometry T_odo (4x4, same convention). Returns (T, info) or (None, info) when it disagrees with the
        odometry (rotation > max_rot deg, direction > max_tang deg) or has fewer than min_inl inliers."""
        (pi, di), (pj, dj) = fi, fj
        info = dict(n_inl=0, drot=np.nan, dtang=np.nan)
        if di is None or dj is None or len(pi) < 20 or len(pj) < 20:
            return None, info
        m = self.bf.knnMatch(di, dj, k=2)
        good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.8 * b.distance]
        if len(good) < min_inl:
            return None, info
        A = pi[[g.queryIdx for g in good]]
        B = pj[[g.trainIdx for g in good]]
        E, msk = cv2.findEssentialMat(A, B, K, cv2.RANSAC, 0.999, 0.75)
        if E is None or E.shape != (3, 3):
            return None, info
        n, R, t, msk2 = cv2.recoverPose(E, A, B, K, mask=msk)
        info['n_inl'] = int(n)
        Ro, to = T_odo[:3, :3], T_odo[:3, 3]
        dr = np.degrees(np.arccos(np.clip((np.trace(R.T @ Ro) - 1) / 2, -1, 1)))
        tn = np.linalg.norm(to)
        da = np.degrees(np.arccos(np.clip(float(t.ravel() @ to) / max(tn, 1e-9), -1, 1)))
        info.update(drot=float(dr), dtang=float(da))
        if n < min_inl or dr > max_rot or da > max_tang:
            return None, info
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t.ravel() * tn
        return T, info



def joint_depth(SW: Sweeper, Ir, nbs, best_k=3):
    """One depth estimate from all neighbours (before and after): per depth the mean of the best_k of the
    neighbour costs (occlusion-robust), winner-take-all with a parabola. Ir uint8, nbs list of (image, T_nr).
    Returns z (numpy, nan where rejected), zncc, parallax score."""
    torch = SW.torch
    p = SW.p
    f32 = lambda a: torch.tensor(a, dtype=torch.float32, device=SW.dev)
    Irt = f32(Ir)
    costs, pars = [], []
    for im, T in nbs:
        c, par, sr = SW.cost_volume(Irt, [f32(im)], [T])
        costs.append(c)
        pars.append(par)
    C = torch.stack(costs)                                       # (N, D, h, w)
    k = min(best_k, len(nbs))
    C = torch.topk(C, k, dim=0, largest=False).values.mean(0)
    P = torch.stack(pars).max(0).values
    del costs, pars
    z, zn, disp = SW.depth(C, P)
    ok = (zn >= p['min_zncc']) & (sr >= p['min_std']) & (disp >= p['min_disp']) & torch.isfinite(z) & (z <= p['zmax'])
    z = torch.where(ok, z, torch.full_like(z, float('nan')))
    return z.cpu().numpy(), zn.cpu().numpy(), disp.cpu().numpy()
