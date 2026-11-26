"""Agent "desc" (2026-11-26): a compact learned descriptor per landmark, sampled at the Harris corners from a dense
feature map, as a test after the geometric lookup. Shared definitions of the ``ds_*`` scripts (docs/sat_desc.md).

- Point sets: Harris corners (0.5 m) with the o4 edge direction (window 4 m), at 5,000 / 12,000 per km2 (the cached
  detectors ``harris05_d5k_ow4``, ``harris05_d12k_ow4``) and at 30,000 / 100,000 per km2 (new, ``ds_points.py``, same
  function ``detectors.corners`` with a smaller NMS radius); SuperPoint key points at matching densities (comparison
  only).
- Query frame: metres at the measured height, x right, y up, origin at the nadir point (as every drone cache).
- Rotation banks: the drone image is resampled north-up for a heading hypothesis theta (map point p = R(theta) q + t)
  on a square canvas centred on the nadir pixel; the dense feature map is computed on that canvas and sampled at the
  points. Bank b of R banks: theta = 2 pi b / R. The map side is described once, north-up.
- Dense descriptors (``Describer``): SuperPoint (dense 256-d map, stride 8), DINOv2 ViT-S/14 and ViT-B/14 (patch
  tokens, last layer), MegaLoc (its DINOv2 ViT-B/14 backbone: patch tokens ``ml``, and the local features of its
  aggregator ``mlf``, 256-d). All L2-normalised after bilinear sampling.

Ground truth is read only by ``truth()`` (ORACLE: evaluation and diagnosis).
"""
from __future__ import annotations

import glob
import json
import math
import os

import cv2
import numpy as np

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
OUT = f'{WORK}/demos/aerial'
DESC = f'{OUT}/desc'
RES = f'{OUT}/results'
FIG = f'{OUT}/fig/desc'
IMG = f'{OUT}/cache/img025'
DET = f'{OUT}/cache/det'
MODELS = f'{WORK}/models'
os.environ.setdefault('TORCH_HOME', f'{MODELS}/torch')
os.environ.setdefault('HF_HOME', f'{MODELS}/hf')
os.environ.setdefault('HF_HUB_OFFLINE', '1')            # weights are cached; no request leaves the machine
G0 = 0.25                                               # m per pixel of the image cache

# point sets: name -> (cache root, detector); 'desc' = the new detections of ds_points.py
POINTS = {
    'h5k': (DET, 'harris05_d5k_ow4'),
    'h12k': (DET, 'harris05_d12k_ow4'),
    'h30k': (f'{DESC}/det', 'harris05_d30k_ow4'),
    'h100k': (f'{DESC}/det', 'harris05_d100k_ow4'),
    'sp5k': (f'{DESC}/det', 'sp025_d5k'),
    'sp12k': (f'{DESC}/det', 'sp025_d12k'),
}
DENSITY = dict(h5k=5000, h12k=12000, h30k=30000, h100k=100000, sp5k=5000, sp12k=12000)


def sat_shift():
    p = f'{OUT}/sat/sat_shift.json'
    return np.asarray(json.load(open(p))['shift_en'], float) if os.path.exists(p) else np.zeros(2)


def tune_frames():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run import part_frames
    from ellipse_recog.aerial import queries as Q
    from ellipse_recog.aerial.data import Frames
    return np.asarray(part_frames(Frames(), 'tune', Q.cached_frames()), int)


def truth(frames):
    """ORACLE: (R (n, 2, 2), t (n, 2), heading (n,)) with map point p = R q + t for q in metres (measured height)."""
    from ellipse_recog.aerial.data import Frames, Mount
    F, M = Frames(), Mount.load()
    Rs, ts, hs = [], [], []
    for i in frames:
        R, t, _ = F.true_similarity(int(i), M, 80.0)          # s = agl / 80 for q at 80 m; q here is in metres
        Rs.append(np.asarray(R, float))
        ts.append(np.asarray(t, float)[:2])
        hs.append(math.atan2(R[1, 0], R[0, 0]))
    return np.array(Rs), np.array(ts), np.array(hs)


def drone_points(pset: str, frame: int):
    """(q (n, 2) metres in the query frame, o4 direction (n,) rad or NaN) of one drone image."""
    root, det = POINTS[pset]
    z = np.load(f'{root}/drone/{det}/{frame:06d}.npz')
    m = np.load(f'{IMG}/drone/{frame:06d}.npz')
    q = z['q'] * float(m['height']) / 80.0
    d = z['o4'] if 'o4' in z.files else z['dir1']
    return q, d


def map_points(pset: str, zoom: int = 19):
    """Map points of the flight area (the image-cache chunks): (x (n, 2) map frame, o4 (n,), chunk id (n,))."""
    root, det = POINTS[pset]
    X, D, C = [], [], []
    for f in sorted(glob.glob(f'{root}/sat_z{zoom}/{det}/*.npz')):
        z = np.load(f)
        X.append(z['x'])
        D.append(z['o4'] if 'o4' in z.files else z['dir1'])
        C.append(np.full(len(z['x']), int(os.path.basename(f)[:6])))
    return np.concatenate(X) - sat_shift(), np.concatenate(D), np.concatenate(C)


def load_drone(frame: int):
    """(RGB uint8 image at 0.25 m, valid mask, nadir pixel (u, v))."""
    img = cv2.imread(f'{IMG}/drone/{frame:06d}.png', cv2.IMREAD_COLOR)[..., ::-1]
    z = np.load(f'{IMG}/drone/{frame:06d}.npz')
    return np.ascontiguousarray(img), z['valid'].astype(bool), np.asarray(z['nadir'], float)


def canvas_size(valid, nad, gsd, mult=56):
    """Side (pixels at ``gsd``) of a square canvas centred on the nadir pixel that holds the image at any heading."""
    ys, xs = np.nonzero(valid)
    r = np.sqrt(((xs - nad[0]) ** 2 + (ys - nad[1]) ** 2).max()) * G0 + 2.0
    return int(math.ceil(2 * r / gsd / mult) * mult)


def rotated_canvas(img, valid, nad, theta: float, gsd: float, S: int):
    """North-up canvas (S x S at ``gsd``) of the drone image for the heading hypothesis theta, centred on the nadir
    pixel; pixels outside the image are black. Canvas pixel (U, V) -> offset d = gsd (U + 0.5 - S/2, -(V + 0.5 - S/2))
    -> q = R^T d -> drone pixel (nad_u + q_x / 0.25, nad_v - q_y / 0.25)."""
    c, s = math.cos(theta), math.sin(theta)
    k = gsd / G0
    A = k * np.array([[c, -s], [s, c]])
    b = np.asarray(nad, float) + A @ np.array([0.5 - S / 2, 0.5 - S / 2])
    M = np.c_[A, b]
    src = cv2.GaussianBlur(img, (0, 0), 0.5 * k) if k > 1 else img          # anti-aliasing before downsampling
    out = cv2.warpAffine(src, M, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ok = cv2.warpAffine(valid.astype(np.uint8) * 255, M, (S, S), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    out[~ok] = 0
    return out, ok


def canvas_pixels(q, theta: float, gsd: float, S: int):
    """Canvas pixel (U, V) of query points q (metres) on the canvas of heading theta."""
    c, s = math.cos(theta), math.sin(theta)
    d = q @ np.array([[c, -s], [s, c]]).T
    return np.c_[d[:, 0] / gsd + S / 2 - 0.5, -d[:, 1] / gsd + S / 2 - 0.5]


def chunk_image(cid: int, gsd: float, zoom: int = 19):
    """Satellite chunk of the image cache at ``gsd`` (RGB), and (we0, wn1) of its window (tile ENU)."""
    img = cv2.imread(f'{IMG}/sat_z{zoom}/{cid:06d}.png', cv2.IMREAD_COLOR)[..., ::-1]
    m = np.load(f'{IMG}/sat_z{zoom}/{cid:06d}.npz')
    f = G0 / gsd
    if abs(f - 1) > 1e-9:
        img = cv2.resize(cv2.GaussianBlur(img, (0, 0), 0.5 / f), None, fx=f, fy=f, interpolation=cv2.INTER_LINEAR)
    we0, wn0, we1, wn1 = m['window']
    return np.ascontiguousarray(img), (float(we0), float(wn1))


def chunk_pixels(x_map, origin, gsd):
    """Pixel (col, row) of map points in a chunk window with origin (we0, wn1) (tile ENU = map + shift)."""
    e = x_map + sat_shift()
    return np.c_[(e[:, 0] - origin[0]) / gsd - 0.5, (origin[1] - e[:, 1]) / gsd - 0.5]


# ------------------------------------------------------------------------------------------------ descriptors
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MODEL_GSD = {'sp25': ('sp', 0.25), 'sp50': ('sp', 0.5), 'dS25': ('dinoS', 0.25), 'dS50': ('dinoS', 0.5),
             'dB25': ('dinoB', 0.25), 'dB50': ('dinoB', 0.5), 'ml25': ('ml', 0.25), 'ml50': ('ml', 0.5),
             'mlf25': ('mlf', 0.25), 'mlf50': ('mlf', 0.5), 'sp75': ('sp', 0.75), 'sp100': ('sp', 1.0)}


class Describer:
    """Dense descriptor maps of RGB uint8 images (batch, GPU, float16 compute) sampled at pixel positions.
    ``kind``: 'sp' (SuperPoint, 256-d, stride 8), 'dinoS' / 'dinoB' (DINOv2 ViT-S/14 384-d, ViT-B/14 768-d, stride
    14), 'ml' (MegaLoc backbone patch tokens, 768-d), 'mlf' (MegaLoc aggregator local features, 256-d)."""

    def __init__(self, kind: str, device=None):
        import torch
        device = device or os.environ.get('DS_DEVICE', 'cuda')
        self.torch, self.kind, self.dev = torch, kind, device
        if kind == 'sp':
            from lightglue import SuperPoint
            self.m = SuperPoint(max_num_keypoints=None, detection_threshold=0.0).eval().to(device)
            self.stride, self.dim = 8, 256
        elif kind in ('dinoS', 'dinoB'):
            from transformers import AutoModel
            self.m = AutoModel.from_pretrained('facebook/dinov2-small' if kind == 'dinoS' else 'facebook/dinov2-base')
            self.m = self.m.eval().to(device)
            self.stride, self.dim = 14, 384 if kind == 'dinoS' else 768
        elif kind in ('ml', 'mlf'):
            hub = f"{os.environ['TORCH_HOME']}/hub/gmberton_MegaLoc_main"
            self.m = torch.hub.load(hub, 'get_trained_model', source='local').eval().to(device)
            self.stride, self.dim = 14, 768 if kind == 'ml' else 256
        else:
            raise ValueError(kind)
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def dense(self, imgs: np.ndarray):
        """(B, C, h, w) float32 feature maps of RGB images (B, H, W, 3); H, W multiples of the stride."""
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(imgs)).to(self.dev).permute(0, 3, 1, 2).float().div_(255)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=self.dev != 'cpu'):
            if self.kind == 'sp':
                m = self.m
                g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]
                h = m.relu(m.conv1a(g)); h = m.relu(m.conv1b(h)); h = m.pool(h)
                h = m.relu(m.conv2a(h)); h = m.relu(m.conv2b(h)); h = m.pool(h)
                h = m.relu(m.conv3a(h)); h = m.relu(m.conv3b(h)); h = m.pool(h)
                h = m.relu(m.conv4a(h)); h = m.relu(m.conv4b(h))
                f = m.convDb(m.relu(m.convDa(h)))
            elif self.kind.startswith('dino'):
                x = (x - self.mean) / self.std
                B, _, H, W = x.shape
                t = self.m(pixel_values=x).last_hidden_state[:, 1:]
                f = t.reshape(B, H // 14, W // 14, -1).permute(0, 3, 1, 2)
            else:
                x = (x - self.mean) / self.std
                pf, _ = self.m.backbone(x)
                f = pf if self.kind == 'ml' else self.m.aggregator.agg.cluster_features(pf)
        return f.float()

    def sample(self, f, uv_list, size):
        """L2-normalised descriptors (n_i, C) at pixel positions uv_list[i] (n_i, 2) of image i (input size
        ``size`` = (H, W)); bilinear on the feature grid (pixel centres, align_corners False)."""
        torch = self.torch
        F = torch.nn.functional
        H, W = size
        out = []
        for i, uv in enumerate(uv_list):
            if not len(uv):
                out.append(torch.zeros((0, f.shape[1]), device=self.dev))
                continue
            g = torch.as_tensor(np.c_[(uv[:, 0] + 0.5) / W * 2 - 1, (uv[:, 1] + 0.5) / H * 2 - 1],
                                dtype=torch.float32, device=self.dev).view(1, 1, -1, 2)
            d = F.grid_sample(f[i:i + 1], g, mode='bilinear', align_corners=False)[0, :, 0].T
            out.append(F.normalize(d, dim=1))
        return out


def angdiff(a, b, period):
    d = np.mod(a - b, period)
    return np.minimum(d, period - d)


# ------------------------------------------------------------------------------------------------ satellite raster
class Rasterizer:
    """North-up raster of a map-frame box at ``gsd`` from the zoom-19 tiles (bilinear; the tile mosaic is blurred
    first when shrinking, as ``satellite.raster``). The ENU -> tile pixel map is exact on a 17 x 17 grid and a cubic
    polynomial in between (``lr_common.Rasterizer`` with the resolution as a parameter). Tiles are read at map +
    the calibration shift of the evaluation (as every satellite reader of the demo)."""

    def __init__(self, gsd: float, source='google_sat', area=None):
        """``area``: the map definition (``aerial/mapdef.py``; default AMtown): tiles, zoom, local frame, shift."""
        import pathlib
        from ellipse_recog.aerial import mapdef as MD
        from ellipse_recog.aerial import satellite as S
        md = MD.get(area)
        if md.is_amtown:
            self.cache = S.TileCache(source, 19, root=pathlib.Path('/home/leonard/git/ellipse-recog/data/datasets/'
                                                                     'mars_lvig/AMtown01/maps'), size=4096)
            self.shift = sat_shift()
        else:
            self.cache = md.cache(size=4096)
            self.shift = md.shift()
        self.origin, self.zoom = md.origin, md.zoom
        self.gsd = gsd

    @staticmethod
    def _terms(x, y):
        return [np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3]

    def mapping(self, e0, n1, w, h):
        from ellipse_recog.aerial import geo
        uu = np.linspace(-0.5, w - 0.5, 17)
        vv = np.linspace(-0.5, h - 0.5, 17)
        U, V = np.meshgrid(uu, vv)
        E = e0 + (U.ravel() + 0.5) * self.gsd + self.shift[0]
        N = n1 - (V.ravel() + 0.5) * self.gsd + self.shift[1]
        lat, lon, _ = geo.enu_to_geodetic(E, N, np.zeros(E.size), self.origin)
        px, py = geo.latlon_to_pixel(lat, lon, self.zoom)
        xs, ys = U.ravel() / max(w, 1), V.ravel() / max(h, 1)
        A = np.stack(self._terms(xs, ys), -1)
        cx, *_ = np.linalg.lstsq(A, px - px.mean(), rcond=None)
        cy, *_ = np.linalg.lstsq(A, py - py.mean(), rcond=None)
        res = max(np.abs(A @ cx - (px - px.mean())).max(), np.abs(A @ cy - (py - py.mean())).max())
        assert res < 0.02, f'raster mapping residual {res:.4f} px'
        return cx, cy, px.mean(), py.mean()

    def raster(self, e0, n1, w, h):
        """RGB image (h, w, 3) whose pixel (col, row) is at map (e0 + (col + 0.5) gsd, n1 - (row + 0.5) gsd), and the
        valid mask."""
        from ellipse_recog.aerial import geo
        cx, cy, mx, my = self.mapping(e0, n1, w, h)
        xs = np.arange(w, dtype=np.float64) / w
        ys = np.arange(h, dtype=np.float64) / h

        def poly(c, m):
            a = [c[0] + c[2] * ys + c[5] * ys ** 2 + c[9] * ys ** 3, c[1] + c[4] * ys + c[8] * ys ** 2,
                 c[3] + c[7] * ys, np.full_like(ys, c[6])]
            out = np.full((h, w), m)
            for i in range(4):
                out += np.outer(a[i], xs ** i)
            return out
        px, py = poly(cx, mx), poly(cy, my)
        tx0, ty0 = int(px.min() // 256), int(py.min() // 256)
        tx1, ty1 = int(px.max() // 256), int(py.max() // 256)
        big = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
        have = np.zeros(big.shape[:2], np.uint8)
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                t = self.cache.get(tx, ty)
                if t is None:
                    continue
                if t.shape[:2] != (256, 256):
                    t = cv2.resize(t, (256, 256), interpolation=cv2.INTER_AREA)
                big[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = t
                have[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = 255
        res = geo.ground_resolution(self.origin[0], self.zoom)  # tile resolution at the map's latitude (AM: unchanged)
        if self.gsd > 1.5 * res:                         # shrinking: blur first against aliasing
            sig = 0.5 * self.gsd / res
            k = int(2 * math.ceil(2 * sig) + 1)
            big = cv2.GaussianBlur(big, (k, k), sig)
        mxp = (px - tx0 * 256 - 0.5).astype(np.float32)
        myp = (py - ty0 * 256 - 0.5).astype(np.float32)
        img = cv2.remap(big, mxp, myp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.remap(have, mxp, myp, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        return np.ascontiguousarray(img[..., ::-1]), valid


def map_descriptors(dsc, ras: Rasterizer, x_map: np.ndarray, core_px: int = 1024, margin_px: int = 64,
                    out_dtype=np.float16, transform=None, log=None):
    """Descriptors (n, C) of map points x_map (map frame) from north-up raster windows: the box of the points is cut
    into square cores of ``core_px`` pixels; each core is rastered with ``margin_px`` on every side, the dense map is
    computed on the window and sampled at the points of the core. ``transform``: a function applied to the sampled
    (torch, L2-normalised) descriptors before they are stored (for example the PCA codes)."""
    g = ras.gsd
    lo = x_map.min(0) - 1e-6
    ij = np.floor((x_map - lo) / (core_px * g)).astype(np.int64)
    key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
    order = np.argsort(key, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1, len(order)]
    out = None
    W = core_px + 2 * margin_px
    W = (W + 55) // 56 * 56
    for s0, s1 in zip(starts[:-1], starts[1:]):
        rows = order[s0:s1]
        i, j = ij[rows[0]]
        e0 = lo[0] + i * core_px * g - margin_px * g
        n1 = lo[1] + (j + 1) * core_px * g + margin_px * g
        img, _ = ras.raster(e0, n1, W, W)
        f = dsc.dense(img[None])
        uv = np.c_[(x_map[rows, 0] - e0) / g - 0.5, (n1 - x_map[rows, 1]) / g - 0.5]
        d = dsc.sample(f, [uv], (W, W))[0]
        if transform is not None:
            d = transform(d)
        d = d.cpu().numpy()
        if out is None:
            out = np.zeros((len(x_map), d.shape[1]), out_dtype)
        out[rows] = d.astype(out_dtype)
        if log is not None:
            log(s0, len(x_map))
    return out
