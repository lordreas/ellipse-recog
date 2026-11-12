"""Item F2: landmarks from ONE time instant (two fisheye images + IMU gravity), no depth, no odometry.

Per query:
1. Up vector from the IMU (accelerometer averaged over 8 s after turning the samples into the frame of the
   query time with the gyroscope; attitude only, no position).
2. Levelled panorama (equirectangular, 0.15 deg per pixel, elevation +-75 deg) from both lenses.
3. Up refined by the vertical vanishing point: near-vertical line segments (LSD) of the panorama give plane
   normals; up = the direction most orthogonal to them (robust, near the IMU value). Panorama rendered again.
4. ADE20K segmentation (SegFormer-B5) of the panorama: floor, ceiling, wall, column, window, door, ...
5. Floor outline: in every panorama column the upper edge of the floor region (depression angle d) gives the
   range r = h / tan(d) (h = camera height above the floor, unknown: nominal value ``h0``). Columns where the
   rig/helmet mask is above the floor edge are invalid. The ceiling edge (elevation e) gives
   r = (H - h) / tan(e); both together give h / H.
6. Landmarks (2D points in the levelled frame, metres at h = h0); outline columns count only where the class
   just above the floor edge is structural (wall, building, window, door, column):
   - kind 0 'corner': a vertex where the outline turns by more than 30 deg (split-and-merge line fit);
     measured on the tuning run: only 19% within 0.5 m of a plan corner (clutter), not used by the engine;
   - kind 1 'jump edge': the near side of a range jump (side of a column, wall end);
   - kind 2 'vertical edge': a panorama column whose horizontal gradient has one sign along most of the wall
     band (column sides, wall corners, door frames), range from the floor outline next to it;
   - kind 5 'facade edge': a vertical edge with window on one side (window jambs; periodic along the facade);
   - kind 3 'facade column': an azimuth run without window between two runs with window (ADE20K windowpane or
     overexposed), 0.25-1.5 m wide at the outline range; landmark at the mid bearing;
   - kind 4 'column': a run of the ADE20K class column, 0.2-1.2 m wide; landmark at the mid bearing, range
     plus half the width.
   Edges without a range keep only a bearing and are dropped (they cannot enter a tuple).
   Covariance per landmark: along the ray sigma_r = r^2 / h0 * sigma_eps + 0.05, across sigma_t = r * sigma_phi
   + 0.05. One common scale factor (h unknown) is left to the engine (``scale_sigma``).

The static rig and helmet: a mask per lens and run from the temporal spread of the run's own images (pixels
that do not change are the rig); no pose is used. This is the only use of more than one image.

    env -u PYTHONPATH uv run python scripts/floorplan/frontend.py floor_1_2025-05-05_run_1 [more runs]
writes ``data/work/demos/floorplan/queries/<seq>/<k>.npz`` and ``pano/<seq>/<k>.jpg``.
"""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np

from common import (FRAMES, WORK, corrected, imu_up, levelled_frame, load_lenses, pano_grid, pano_maps,
                    render_pano)

RES_DEG, EPS_TOP, EPS_BOT = 0.15, 75.0, -75.0
H0 = 2.0          # nominal camera height above the floor (m); the true one is unknown per query
FLOOR = (3, 6, 11, 13, 28, 52)        # ADE20K: floor, road, sidewalk, earth, rug, path
CEILING = (5,)
SIGMA_EPS = np.radians(0.35)          # elevation error of an outline point (pixel + levelling)
SIGMA_PHI = np.radians(0.4)           # azimuth error of a corner of the outline
SEG_NAME = 'nvidia/segformer-b5-finetuned-ade-640-640'


# ---------------------------------------------------------------- rig mask

def rig_mask(seq: str, cam: str, thr: float = 24.0, every: int = 2) -> np.ndarray:
    """Static image part (rig, helmet) of one lens in one run: temporal spread below ``thr`` (grey levels),
    computed at 1/4 resolution, cleaned and grown by 40 px. Cached."""
    out = WORK / 'rigmask' / f'{seq}_{cam}_t{thr:.0f}.png'
    if out.exists():
        return cv2.imread(str(out), cv2.IMREAD_GRAYSCALE) > 0
    files = sorted((FRAMES / seq).glob(f'*_{cam}.jpg'))[::every]
    ims = np.stack([cv2.resize(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), (368, 360), interpolation=cv2.INTER_AREA)
                    for f in files]).astype(np.float32)
    sd = ims.std(0)
    m = (sd < thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.dilate(m, np.ones((11, 11), np.uint8))
    m = cv2.resize(m, (1472, 1440), interpolation=cv2.INTER_NEAREST)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), m * 255)
    return m > 0


# ---------------------------------------------------------------- vertical vanishing point

def refine_up(gray: np.ndarray, phi: np.ndarray, eps: np.ndarray, res: float, max_dev_deg: float = 4.0):
    """Up direction in the current levelled frame from near-vertical line segments of the panorama.
    Returns (u (3,), number of segments used, rms residual deg); u = e_z if there are too few segments."""
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    seg = lsd.detect(gray)[0]
    ez = np.array([0.0, 0.0, 1.0])
    if seg is None:
        return ez, 0, np.nan
    seg = seg.reshape(-1, 4)
    dx, dy = seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]
    ln = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))
    keep = (ln > 25) & (ang < 12)
    seg, ln = seg[keep], ln[keep]
    if len(seg) < 8:
        return ez, len(seg), np.nan

    def ray(c, r):
        p = np.pi - (c + 0.5) * res
        e = eps[0] + 0.5 * res - (r + 0.5) * res
        return np.stack([np.cos(e) * np.cos(p), np.cos(e) * np.sin(p), np.sin(e)], -1)
    a, b = ray(seg[:, 0], seg[:, 1]), ray(seg[:, 2], seg[:, 3])
    n = np.cross(a, b)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    w = ln.copy()
    u = ez.copy()
    for _ in range(6):
        res_ = n @ u                                   # sin of the angle between the segment plane and u
        s = np.radians(0.5)
        wi = w / (1 + (res_ / s) ** 2)                 # Cauchy weights
        M = (n * wi[:, None]).T @ n
        val, vec = np.linalg.eigh(M)
        u = vec[:, 0] * np.sign(vec[2, 0])
    if np.degrees(np.arccos(np.clip(u[2], -1, 1))) > max_dev_deg:
        return ez, len(seg), np.nan
    r = n @ u
    inl = np.abs(r) < np.radians(1.0)
    return u, int(inl.sum()), float(np.degrees(np.sqrt(np.mean(r[inl] ** 2)))) if inl.any() else np.nan


# ---------------------------------------------------------------- segmentation

class Segmenter:
    def __init__(self, device='cuda'):
        import torch
        from transformers import SegformerForSemanticSegmentation
        torch.cuda.set_per_process_memory_fraction(5.0 / 32.0)
        self.torch = torch
        self.model = SegformerForSemanticSegmentation.from_pretrained(SEG_NAME).to(device).eval().half()
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def __call__(self, bgr: np.ndarray, pad: int = 200, height: int = 768) -> np.ndarray:
        torch = self.torch
        F = torch.nn.functional
        x = torch.from_numpy(bgr[..., ::-1].copy()).to(self.device).permute(2, 0, 1)[None].float() / 255
        x = torch.cat([x[..., -pad:], x, x[..., :pad]], -1)          # wrap around in azimuth
        Wn = int(height * x.shape[-1] / x.shape[-2]) // 32 * 32
        x = F.interpolate(x, size=(height, Wn), mode='bilinear', align_corners=False)
        x = ((x - self.mean) / self.std).half()
        with torch.no_grad():
            lg = self.model(pixel_values=x).logits
        lg = F.interpolate(lg.half(), size=(bgr.shape[0], bgr.shape[1] + 2 * pad), mode='bilinear',
                           align_corners=False)[..., pad:-pad]          # float16: peak GPU memory below 3 GB
        out = lg.argmax(1)[0].to(torch.uint8).cpu().numpy()
        del lg, x
        return out


# ---------------------------------------------------------------- outline

def first_run(F: np.ndarray, k: int) -> np.ndarray:
    """Per column: first row index i with F[i:i+k] all True (rows ordered away from the horizon); -1 if none."""
    n = F.shape[0]
    run = np.zeros(F.shape, np.int32)
    run[-1] = F[-1]
    for i in range(n - 2, -1, -1):
        run[i] = np.where(F[i], run[i + 1] + 1, 0)
    ok = run >= k
    i = ok.argmax(0)
    return np.where(ok.any(0), i, -1)


def outline(lab: np.ndarray, rig: np.ndarray, eps: np.ndarray, res: float, k: int = 6,
            floor_lim_deg: float = 60.0, ceil_lim_deg: float = 70.0):
    """Floor and ceiling edges per panorama column. Returns per column the depression of the floor edge
    (rad, nan = invalid), the elevation of the ceiling edge (rad, nan = invalid), the label just above the
    floor edge and just below the ceiling edge."""
    H, W = lab.shape
    row0 = int(np.searchsorted(-eps, 0.0))                   # first row below the horizon
    rowf = int(np.searchsorted(-eps, np.radians(floor_lim_deg)))
    isf = np.isin(lab, FLOOR)
    Ff = isf[row0:rowf]
    i = first_run(Ff, k)
    dep = np.full(W, np.nan)
    lab_above = np.full(W, 255, np.uint8)
    cols = np.arange(W)
    good = i > 0                                              # i == 0: floor reaches the horizon (open, far)
    rr = row0 + i
    # rig/helmet anywhere between the horizon and the floor edge + k: the floor edge is not seen
    rigc = np.cumsum(rig[row0:rowf], 0)
    hit = rigc[np.clip(i + k, 0, rowf - row0 - 1), cols] > 0
    good &= ~hit
    top_edge_eps = eps[0] + 0.5 * res - rr * res                # elevation of the top edge of row rr
    dep[good] = -top_edge_eps[good]
    lab_above[good] = lab[np.clip(rr - 2, 0, H - 1), cols][good]
    # ceiling: rows from the horizon upward
    rowc = int(np.searchsorted(-eps, -np.radians(ceil_lim_deg)))
    isc = np.isin(lab, CEILING)[rowc:row0][::-1]               # row 0 = just above the horizon
    j = first_run(isc, k)
    rigc2 = np.cumsum(rig[rowc:row0][::-1], 0)
    hit2 = rigc2[np.clip(j + k, 0, row0 - rowc - 1), cols] > 0
    goodc = (j > 0) & ~hit2
    rc = row0 - 1 - j                                          # panorama row of the lowest ceiling pixel
    bot_edge_eps = eps[0] + 0.5 * res - (rc + 1) * res
    ele = np.full(W, np.nan)
    ele[goodc] = bot_edge_eps[goodc]
    lab_below = np.full(W, 255, np.uint8)
    lab_below[goodc] = lab[np.clip(rc + 2, 0, H - 1), cols][goodc]
    return dep, ele, lab_above, lab_below


def split_merge(P: np.ndarray, tol: np.ndarray, lo: int, hi: int, out: list):
    """Recursive split of the polyline P[lo..hi] until every point is within its tolerance of the chord."""
    if hi - lo < 2:
        return
    a, b = P[lo], P[hi]
    d = b - a
    L = np.linalg.norm(d)
    if L < 1e-9:
        return
    nrm = np.array([-d[1], d[0]]) / L
    dist = np.abs((P[lo + 1:hi] - a) @ nrm)
    k = int(np.argmax(dist / tol[lo + 1:hi]))
    if dist[k] > tol[lo + 1 + k]:
        m = lo + 1 + k
        split_merge(P, tol, lo, m, out)
        out.append(m)
        split_merge(P, tol, m, hi, out)


def landmarks_from_outline(phi: np.ndarray, r: np.ndarray, h0: float = H0, turn_deg: float = 30.0,
                           min_seg: float = 0.3, min_pts: int = 4, max_range: float = 25.0):
    """Corners and jump edges of a polar outline. Returns x (N, 2), cov (N, 2, 2), kind (N,), col (N,)."""
    W = len(r)
    valid = np.isfinite(r) & (r < max_range) & (r > 0.5)
    if valid.sum() < 10:
        return np.zeros((0, 2)), np.zeros((0, 2, 2)), np.zeros(0, int), np.zeros(0, int)
    # light median filter over valid neighbours
    rr = r.copy()
    for c in np.where(valid)[0]:
        nb = [(c + o) % W for o in (-1, 0, 1)]
        v = r[nb][valid[nb]]
        rr[c] = np.median(v)
    sig_r = rr ** 2 / h0 * SIGMA_EPS + 0.05
    # runs of consecutive valid columns, split at range jumps (circular)
    jump_thr = lambda a, b: 0.2 + 0.25 * min(a, b)
    start = None
    if valid.all():
        start = 0
    else:
        start = int(np.where(~valid)[0][0]) + 1
    order = [(start + i) % W for i in range(W)]
    runs, cur = [], []
    for c in order:
        if not valid[c]:
            if cur:
                runs.append(cur)
            cur = []
            continue
        if cur and abs(rr[c] - rr[cur[-1]]) > jump_thr(rr[c], rr[cur[-1]]):
            runs.append(cur)
            cur = []
        cur.append(c)
    if cur:
        runs.append(cur)
    xs, kinds, cols = [], [], []
    run_ends = []        # (col, r, neighbour col across the jump or None)
    for run in runs:
        run = np.array(run)
        P = rr[run, None] * np.stack([np.cos(phi[run]), np.sin(phi[run])], -1)
        if len(run) >= 2 * min_pts:
            tol = 2.5 * sig_r[run]
            br = []
            split_merge(P, tol, 0, len(run) - 1, br)
            v = [0] + br + [len(run) - 1]
            for a in range(1, len(v) - 1):
                p0, p1, p2 = P[v[a - 1]], P[v[a]], P[v[a + 1]]
                e1, e2 = p1 - p0, p2 - p1
                if np.linalg.norm(e1) < min_seg or np.linalg.norm(e2) < min_seg or \
                        v[a] - v[a - 1] < min_pts or v[a + 1] - v[a] < min_pts:
                    continue
                t = np.degrees(np.arccos(np.clip(e1 @ e2 / np.linalg.norm(e1) / np.linalg.norm(e2), -1, 1)))
                if t > turn_deg:
                    xs.append(p1); kinds.append(0); cols.append(int(run[v[a]]))
        run_ends.append((int(run[0]), int(run[-1])))
    # jump edges: the near side of a jump between two runs that touch (adjacent columns, both valid)
    for k, (c0, c1) in enumerate(run_ends):
        for c, nb in ((c0, (c0 - 1) % W), (c1, (c1 + 1) % W)):
            if valid[nb] and rr[c] + jump_thr(rr[c], rr[nb]) < rr[nb]:
                xs.append(rr[c] * np.array([np.cos(phi[c]), np.sin(phi[c])])); kinds.append(1); cols.append(c)
    if not xs:
        return np.zeros((0, 2)), np.zeros((0, 2, 2)), np.zeros(0, int), np.zeros(0, int)
    x = np.array(xs)
    cols = np.array(cols)
    rng = np.linalg.norm(x, axis=1)
    sr = rng ** 2 / h0 * SIGMA_EPS + 0.05
    st = rng * SIGMA_PHI + 0.05
    u = x / rng[:, None]
    v = np.stack([-u[:, 1], u[:, 0]], -1)
    cov = sr[:, None, None] ** 2 * u[:, :, None] * u[:, None, :] + st[:, None, None] ** 2 * v[:, :, None] * v[:, None, :]
    return x, cov, np.array(kinds), cols


STRUCT = (0, 1, 8, 14, 42, 58)   # ADE20K: wall, building, windowpane, door, column, screen door


def vertical_edges(gray: np.ndarray, Q: dict, band_deg: float = 30.0, nms: int = 4, thr: float = 10.0,
                   min_cover: float = 0.5):
    """Vertical edges of the levelled panorama between the floor and the ceiling edge (clipped to
    +-band_deg): columns where the horizontal gradient has one sign along most of the band.
    Returns column indices and strengths."""
    res = float(Q['res'])
    eps0 = np.radians(float(Q['eps_top']))
    H, W = gray.shape
    g = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) / 8.0
    g = cv2.blur(g, (3, 1))
    dep = np.where(np.isfinite(Q['dep']), Q['dep'], np.radians(band_deg))
    ele = np.where(np.isfinite(Q['ele']), Q['ele'], np.radians(band_deg))
    lo = np.clip((eps0 - np.minimum(ele, np.radians(band_deg))) / res, 0, H - 1).astype(int) + 3   # top row
    hi = np.clip((eps0 + np.minimum(dep, np.radians(band_deg))) / res, 0, H - 1).astype(int) - 3   # bottom row
    rows = np.arange(H)[:, None]
    inb = (rows >= lo[None, :]) & (rows <= hi[None, :])
    cnt = np.maximum(inb.sum(0), 1)
    mean = (g * inb).sum(0) / cnt
    sgn = np.sign(mean)
    cover = ((g * sgn[None, :] > 0.4 * np.abs(mean)[None, :]) & inb).sum(0) / cnt
    E = np.abs(mean) * (cnt > 20)
    # non-maximum suppression (circular)
    ok = (E > thr) & (cover > min_cover)
    Ep = np.concatenate([E[-nms:], E, E[:nms]])
    win = np.lib.stride_tricks.sliding_window_view(Ep, 2 * nms + 1)
    ok &= E >= win.max(1)
    c = np.where(ok)[0]
    return c, E[c]


def runs_of(b: np.ndarray):
    """Circular runs of True in b: list of (start, length)."""
    W = len(b)
    if b.all():
        return [(0, W)]
    if not b.any():
        return []
    s = int(np.where(~b)[0][0])
    bb = np.roll(b, -s)
    out, i = [], 0
    while i < W:
        if bb[i]:
            j = i
            while j < W and bb[j]:
                j += 1
            out.append(((i + s) % W, j - i))
            i = j
        else:
            i += 1
    return out


def columns(P: np.ndarray, lab: np.ndarray, Q: dict, r: np.ndarray, band_deg: float = 12.0,
            win_thr: float = 0.25, min_w: float = 0.25, max_w: float = 1.5, min_win: float = 0.3):
    """Column landmarks of the panorama. Facade columns: runs of azimuth without window between two runs with
    window (window = ADE20K windowpane or overexposed) in the band +-band_deg around the horizon. Free-standing
    columns: runs of the ADE20K class column. Width in metres from the floor-outline range.
    Returns list of (column index, range to the centre, kind) with kind 3 facade column, 4 column class."""
    res = float(Q['res'])
    eps0 = np.radians(float(Q['eps_top']))
    H, W = lab.shape
    r0 = int((eps0 - np.radians(band_deg)) / res)
    r1 = int((eps0 + np.radians(band_deg)) / res)
    gray = cv2.cvtColor(P, cv2.COLOR_BGR2GRAY)[r0:r1]
    L = lab[r0:r1]
    # rows of the band between the ceiling and the floor edge of each column
    rows = np.arange(r0, r1)[:, None]
    top = np.where(np.isfinite(Q['ele']), (eps0 - Q['ele']) / res, r0)
    bot = np.where(np.isfinite(Q['dep']), (eps0 + Q['dep']) / res, r1)
    inb = (rows >= top[None, :]) & (rows < bot[None, :])
    cnt = np.maximum(inb.sum(0), 1)
    win = (((L == 8) | (gray > 235)) & inb).sum(0) / cnt
    win = np.convolve(np.r_[win[-1:], win, win[:1]], np.ones(3) / 3, 'valid')
    colc = ((L == 42) & inb).sum(0) / cnt
    out = []
    phi_step = res
    def rng(c0, n):
        idx = [(c0 + k) % W for k in range(-2, n + 2)]
        v = r[idx][np.isfinite(r[idx])]
        return np.median(v) if len(v) >= max(2, n // 3) else np.nan
    # facade columns
    isw = win > win_thr
    wr = runs_of(isw)
    if len(wr) >= 2:
        for k in range(len(wr)):
            a0, an = wr[k]
            b0, bn = wr[(k + 1) % len(wr)]
            g0 = (a0 + an) % W
            gn = (b0 - g0) % W
            if gn < 2:
                continue
            rr = rng(g0, gn)
            if not np.isfinite(rr):
                continue
            wm = rr * gn * phi_step
            if min_w <= wm <= max_w and rr * an * phi_step >= min_win and rr * bn * phi_step >= min_win \
                    and cnt[(g0 + gn // 2) % W] > 10:
                out.append(((g0 + gn // 2) % W, rr + 0.15, 3))
    # column class
    for c0, n in runs_of(colc > 0.5):
        rr = rng(c0, n)
        if not np.isfinite(rr) or n < 2:
            continue
        wm = rr * n * phi_step
        if 0.2 <= wm <= 1.2:
            out.append(((c0 + n // 2) % W, rr + wm / 2, 4))
    return out


def make_landmarks(Q: dict, P: np.ndarray | None = None, lab: np.ndarray | None = None, h0: float = H0,
                   use: tuple = ('corner', 'jump', 'vertical', 'column'), struct_only: bool = True):
    """Landmarks of one query from its floor outline (and the panorama for vertical edges). The floor and
    ceiling edges are first corrected for the constant elevation error (``common.TILT_CORR_DEG``)."""
    Q = corrected(Q)
    phi = Q['phi']
    res = float(Q['res'])
    eps0 = np.radians(float(Q['eps_top']))
    dep = Q['dep'].astype(float)
    if struct_only:
        dep = np.where(np.isin(Q['lab_above'], STRUCT), dep, np.nan)
    r = h0 / np.tan(dep)
    x, cov, kind, col = landmarks_from_outline(phi, r, h0)
    keep = np.isin(kind, [k for k, nme in enumerate(('corner', 'jump')) if nme in use])
    x, cov, kind, col = x[keep], cov[keep], kind[keep], col[keep]
    if 'vertical' in use:
        if P is None:
            P = cv2.imread(str(Q['image']))
        gray = cv2.cvtColor(P, cv2.COLOR_BGR2GRAY)
        vc, vE = vertical_edges(gray, Q)
        W = len(phi)
        # window share left and right of every column in the band +-12 deg (ADE20K windowpane or overexposed)
        if lab is None:
            lab = cv2.imread(str(Q['labels']), cv2.IMREAD_GRAYSCALE)
        r0 = int((eps0 - np.radians(12)) / res)
        r1 = int((eps0 + np.radians(12)) / res)
        wshare = ((lab[r0:r1] == 8) | (gray[r0:r1] > 235)).mean(0)
        xs, cs = [], []
        for c in vc:
            if len(col) and np.min(np.abs((col - c + W // 2) % W - W // 2)) <= 4:
                continue                                      # already an outline landmark
            nb = [(c + o) % W for o in range(-3, 4)]
            rv = r[nb][np.isfinite(r[nb])]
            if len(rv) < 3 or rv.min() > 25 or rv.min() < 0.5:
                continue                                      # no range: bearing only, cannot enter a tuple
            rr = rv.min()
            xs.append(rr * np.array([np.cos(phi[c]), np.sin(phi[c])])); cs.append(c)
        win_side = [max(wshare[[(c - o) % W for o in range(2, 8)]].mean(), wshare[[(c + o) % W for o in range(2, 8)]].mean())
                    > 0.3 for c in cs]
        if xs:
            xv = np.array(xs)
            rng = np.linalg.norm(xv, axis=1)
            sr = rng ** 2 / h0 * SIGMA_EPS + 0.05
            st = rng * np.radians(0.2) + 0.03
            u = xv / rng[:, None]
            v = np.stack([-u[:, 1], u[:, 0]], -1)
            cv_ = sr[:, None, None] ** 2 * u[:, :, None] * u[:, None, :] + st[:, None, None] ** 2 * v[:, :, None] * v[:, None, :]
            x = np.concatenate([x, xv]); cov = np.concatenate([cov, cv_])
            kind = np.concatenate([kind, np.where(win_side, 5, 2)]); col = np.concatenate([col, np.array(cs, int)])
    if 'column' in use:
        if P is None:
            P = cv2.imread(str(Q['image']))
        if lab is None:
            lab = cv2.imread(str(Q['labels']), cv2.IMREAD_GRAYSCALE)
        cl = columns(P, lab, Q, h0 / np.tan(Q['dep'].astype(float)))
        W = len(phi)
        xs, cs, ks = [], [], []
        for c, rr, kk in cl:
            if rr > 25 or rr < 0.5:
                continue
            p = rr * np.array([np.cos(phi[c]), np.sin(phi[c])])
            if xs and np.min(np.linalg.norm(np.array(xs) - p, axis=1)) < 0.5:
                continue                                     # same column from both rules
            xs.append(p); cs.append(c); ks.append(kk)
        if xs:
            xv = np.array(xs)
            rng_ = np.linalg.norm(xv, axis=1)
            sr = rng_ ** 2 / h0 * SIGMA_EPS + 0.08
            st = rng_ * np.radians(0.3) + 0.05
            u = xv / rng_[:, None]
            v = np.stack([-u[:, 1], u[:, 0]], -1)
            cv_ = sr[:, None, None] ** 2 * u[:, :, None] * u[:, None, :] + st[:, None, None] ** 2 * v[:, :, None] * v[:, None, :]
            x = np.concatenate([x, xv]); cov = np.concatenate([cov, cv_])
            kind = np.concatenate([kind, np.array(ks)]); col = np.concatenate([col, np.array(cs, int)])
    dep_raw = Q['dep'].astype(float)
    dep_c = np.where(np.isfinite(dep_raw[col]), dep_raw[col], 0.0) if len(col) else np.zeros(0)
    row = (eps0 + dep_c) / res - 0.5 if len(col) else np.zeros(0)
    uv = np.stack([col + 0.5, row], -1) if len(col) else np.zeros((0, 2))
    return dict(x=x, cov=cov, kind=kind, col=col, uv=uv)


def run_tilt(seq: str):
    """Per-run elevation error (deg): median of the image-only fit (height_ratio.tilt_from_ratio) over the
    queries of the run. Uses the images of the run only (floor and ceiling edges), no pose."""
    from height_ratio import tilt_from_ratio
    A = []
    for f in sorted((WORK / 'queries' / seq).glob('[0-9][0-9][0-9][0-9].npz')):
        a, b, n = tilt_from_ratio(dict(np.load(f)))
        if n >= 100 and (a != 0 or b != 0):
            A.append((a, b))
    if len(A) < 10:
        return None
    return tuple(float(v) for v in np.degrees(np.median(np.array(A), 0)))


def relandmark(seq: str, per_run_tilt: bool = True, **kw):
    """Recompute the landmarks of every saved query of a run (no segmentation); with ``per_run_tilt`` the
    per-run elevation correction is computed first and stored in every query."""
    corr = run_tilt(seq) if per_run_tilt else None
    for f in sorted((WORK / 'queries' / seq).glob('[0-9][0-9][0-9][0-9].npz')):
        Q = dict(np.load(f))
        if corr is not None:
            Q['tilt_corr_deg_run'] = np.array(corr)
        elif 'tilt_corr_deg_run' in Q:
            del Q['tilt_corr_deg_run']
        Q.update(make_landmarks(Q, **kw))
        np.savez_compressed(f, **Q)
    return corr


# ---------------------------------------------------------------- per run

def process(seq: str, seg: Segmenter | None = None, limit: int | None = None):
    lenses = load_lenses()
    R_c0_i = lenses['cam0'].T_cam_imu[:3, :3]
    imu = dict(np.load(FRAMES / seq / 'imu.npz'))
    idx = np.load(FRAMES / seq / 'index.npz')
    phi, eps, res = pano_grid(RES_DEG, EPS_TOP, EPS_BOT)
    seg = seg or Segmenter()
    masks = {c: rig_mask(seq, c).astype(np.uint8) for c in ('cam0', 'cam1')}
    qdir = WORK / 'queries' / seq
    pdir = WORK / 'pano' / seq
    qdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    n = len(idx['t']) if limit is None else min(limit, len(idx['t']))
    t_start = time.time()
    for q in range(n):
        t = float(idx['t'][q])
        tq = time.time()
        img0 = cv2.imread(str(FRAMES / seq / f'{q:04d}_cam0.jpg'))
        img1 = cv2.imread(str(FRAMES / seq / f'{q:04d}_cam1.jpg'))
        up_imu = R_c0_i @ imu_up(imu, t, 8.0, 'gyro')
        R0 = levelled_frame(up_imu)
        use1, uv = pano_maps(lenses, R0, phi, eps)
        P = render_pano(img0, img1, use1, uv)
        u, nseg, rms = refine_up(cv2.cvtColor(P, cv2.COLOR_BGR2GRAY), phi, eps, res)
        up_vp = R0 @ u
        R_c0_L = levelled_frame(up_vp)
        use1, uv = pano_maps(lenses, R_c0_L, phi, eps)
        P = render_pano(img0, img1, use1, uv)
        rig = render_pano(masks['cam0'], masks['cam1'], use1, uv) > 0
        rig |= (uv[..., 0] < 0) | (uv[..., 1] < 0) | (uv[..., 0] > 1471) | (uv[..., 1] > 1439)
        lab = seg(P)
        dep, ele, lab_above, lab_below = outline(lab, rig, eps, res)
        dt = time.time() - tq
        cv2.imwrite(str(pdir / f'{q:04d}.jpg'), P, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(pdir / f'{q:04d}_lab.png'), lab)
        Q = dict(t=t, dep=dep.astype(np.float32), ele=ele.astype(np.float32), lab_above=lab_above,
                 lab_below=lab_below, phi=phi, res=res, eps_top=EPS_TOP, h0=H0,
                 up_imu=up_imu, up_vp=up_vp, R_c0_L=R_c0_L, vp_segments=nseg, vp_rms=rms,
                 rig_cols=rig[int(np.searchsorted(-eps, 0.0)):].any(0), time_s=dt,
                 image=str(pdir / f'{q:04d}.jpg'), labels=str(pdir / f'{q:04d}_lab.png'))
        Q.update(make_landmarks(Q, P, lab))
        np.savez_compressed(qdir / f'{q:04d}.npz', **Q)
        if q % 20 == 0:
            print(f'{seq} {q}/{n} landmarks {len(Q["x"])} vp segs {nseg} rms {rms:.2f} deg  {dt:.2f} s', flush=True)
    print(f'{seq}: {n} queries in {time.time() - t_start:.0f} s')


if __name__ == '__main__':
    s = Segmenter()
    for seq in sys.argv[1:]:
        process(seq, s)
