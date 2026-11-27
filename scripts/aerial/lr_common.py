"""Learned-retrieval baseline (agent "lrbase", docs/sat_baseline_lr.md): shared definitions.

Task (the knowledge of our method): one levelled nadir drone image at a known ground scale (0.25 m per pixel from
the measured height), unknown position and heading, the satellite map of 2,460 km2. No position prior, no heading
prior.

- Map frame: the local ENU frame of the demo; the satellite tiles are read at map + ``sat_shift`` (the calibration
  of the evaluation, as every other satellite reader of the demo).
- Map box: centre (285.4, 234.6), half 24,800 m (the box of the piece runs); pieces of 5 km from the lower corner,
  piece p = i * 10 + j (i east, j north); nested maps of 1, 4, 9, 16, 25, 49, 100 pieces around piece 44
  (``sc_global.nested``).
- Reference tiles: north-up squares of ``TILE_M`` = 100 m (the short side of a drone image is 85-141 m, median
  111 m) at ``GSD`` = 100 / 322 m per pixel (322 x 322 pixels, the input size of the models), centres on a grid of
  ``STRIDE_M`` = 50 m (half a tile) inside every piece. A piece of 5 km holds 100 x 100 tiles.
- Query: the drone image rotated about its nadir pixel to north up for a heading hypothesis, resampled to ``GSD``,
  cropped to 322 x 322 pixels centred on the nadir pixel; pixels outside the image are filled (``FILL``).

Ground truth is read only by ``truth()`` (evaluation).
"""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
OUT = f'{WORK}/demos/aerial'
LR = f'{OUT}/baselines/lr'
RES = f'{OUT}/results'
IMG = f'{OUT}/cache/img025/drone'
TILES_ROOT = '/home/leonard/git/ellipse-recog/data/datasets/mars_lvig/AMtown01/maps'
MODELS = f'{WORK}/models'
os.environ.setdefault('TORCH_HOME', f'{MODELS}/torch')
os.environ.setdefault('HF_HOME', f'{MODELS}/hf')
os.environ.setdefault('HF_HUB_OFFLINE', '1')            # weights are cached; no request leaves the machine

CENTRE = np.array([285.4, 234.6])
HALF = 24800.0
LO, HI = CENTRE - HALF, CENTRE + HALF
PIECE_M = 5000.0
NP = 10                                                 # pieces per side
TILE_PX = 322
TILE_M = 100.0
GSD = TILE_M / TILE_PX                                  # 0.3106 m per pixel
STRIDE_M = 50.0
STRIDE_PX = 161                                         # 161 * GSD = 50.0 m
Z = 19
G_DRONE = 0.25
SIZES_P = {1: (4, 4), 4: (4, 5), 9: (3, 5), 16: (3, 6), 25: (2, 6), 49: (1, 7), 100: (0, 9)}   # sc_global.SIZES
KM2 = {1: 25, 4: 100, 9: 225, 16: 400, 25: 625, 49: 1225, 100: 2460}
FOUND_M, FOUND_DEG, WRONG_M = 10.0, 5.0, 50.0
TRUE_TILE_M = TILE_M / 2                               # retrieval: a tile is true if its centre is within 50 m


AREA = None                                             # map definition (aerial/mapdef.py); None = AMtown
NPX = NPY = NP                                          # pieces east, north


def set_area(area='amtown', half=None):
    """Another map area (``aerial/mapdef.py``; AMtown: nothing changes): its box, its 5 km pieces (the grid of
    ``pieces.PieceGrid``, piece p = i * NPY + j), its tiles, frame and calibration shift, the folder of its database
    (``maps/<area>/lr``); the size key of the whole map is its number of pieces."""
    global AREA, CENTRE, HALF, LO, HI, NPX, NPY, LR
    from ellipse_recog.aerial import mapdef as MD
    md = MD.get(area)
    if md.is_amtown:
        return
    e0, n0, e1, n1 = md.box_for(half)
    AREA, LO, HI = md, np.array([e0, n0]), np.array([e1, n1])
    CENTRE, HALF = (LO + HI) / 2, None
    NPX, NPY = (int(math.ceil((HI[k] - LO[k]) / PIECE_M - 1e-9)) for k in (0, 1))
    KM2[NPX * NPY] = int(round(float(np.prod(HI - LO)) / 1e6))
    LR = f'{os.path.dirname(md.pieces)}/lr'


def n_pieces() -> int:
    return NPX * NPY


def nested(P: int):
    if AREA is not None:                               # another map: the whole map only
        return list(range(n_pieces()))
    a, b = SIZES_P[P]
    return [i * 10 + j for i in range(a, b + 1) for j in range(a, b + 1)]


def piece_box(p: int):
    i, j = divmod(int(p), NPY)
    c0 = LO + np.array([i, j]) * PIECE_M
    c1 = np.minimum(c0 + PIECE_M, HI)
    c1 = np.where(np.array([i, j]) == np.array([NPX, NPY]) - 1, HI, c1)
    return c0, c1


def piece_tiles(p: int):
    """Tile centres of piece p (n, 2), east-major: tile k = a * nb + b (a east, b north), and (na, nb)."""
    c0, c1 = piece_box(p)
    na, nb = (int(math.ceil((c1[k] - c0[k]) / STRIDE_M - 1e-9)) for k in (0, 1))
    a, b = np.meshgrid(np.arange(na), np.arange(nb), indexing='ij')
    cen = np.stack([c0[0] + STRIDE_M * (a.ravel() + 0.5), c0[1] + STRIDE_M * (b.ravel() + 0.5)], -1)
    return cen, (na, nb)


def sat_shift():
    p = f'{OUT}/sat/sat_shift.json'
    return np.asarray(json.load(open(p))['shift_en'], float) if os.path.exists(p) else np.zeros(2)


def ang_diff(a, b):
    """Absolute heading difference in degrees (inputs in radians)."""
    return np.abs((np.degrees(np.asarray(a) - np.asarray(b)) + 180.0) % 360.0 - 180.0)


# ------------------------------------------------------------------------------------------------ satellite raster
class Rasterizer:
    """North-up raster of a map-frame box at ``GSD`` from the zoom-19 tiles (bilinear). The ENU -> tile pixel map is
    exact (``geo``) on a coarse grid and a cubic polynomial in between (residual checked < 0.02 px)."""

    def __init__(self, source='google_sat'):
        from ellipse_recog.aerial import satellite as S
        from ellipse_recog.aerial import geo
        if AREA is None:
            self.cache = S.TileCache(source, Z, root=__import__('pathlib').Path(TILES_ROOT), size=4096)
            self.shift, self.origin = sat_shift(), geo.ORIGIN
        else:                                           # another map: its tiles, frame and calibration shift
            self.cache = S.TileCache(AREA.source, AREA.zoom, root=__import__('pathlib').Path(AREA.tile_root),
                                     ext=AREA.ext, size=4096)
            self.shift, self.origin = AREA.shift(), AREA.origin

    @staticmethod
    def _terms(x, y):
        return [np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3]

    def mapping(self, e0, n1, w, h):
        from ellipse_recog.aerial import geo
        uu = np.linspace(-0.5, w - 0.5, 17)
        vv = np.linspace(-0.5, h - 0.5, 17)
        U, V = np.meshgrid(uu, vv)
        E = e0 + (U.ravel() + 0.5) * GSD + self.shift[0]
        N = n1 - (V.ravel() + 0.5) * GSD + self.shift[1]
        lat, lon, _ = geo.enu_to_geodetic(E, N, np.zeros(E.size), self.origin)
        px, py = geo.latlon_to_pixel(lat, lon, Z)
        xs, ys = U.ravel() / max(w, 1), V.ravel() / max(h, 1)
        A = np.stack(self._terms(xs, ys), -1)
        cx, *_ = np.linalg.lstsq(A, px - px.mean(), rcond=None)
        cy, *_ = np.linalg.lstsq(A, py - py.mean(), rcond=None)
        res = max(np.abs(A @ cx - (px - px.mean())).max(), np.abs(A @ cy - (py - py.mean())).max())
        assert res < 0.02, f'raster mapping residual {res:.4f} px'
        return cx, cy, px.mean(), py.mean()

    def raster(self, e0, n1, w, h):
        """Image (h, w, 3) BGR uint8 whose pixel (col, row) is at map ENU (e0 + (col + 0.5) GSD, n1 - (row + 0.5) GSD),
        and the valid mask."""
        cx, cy, mx, my = self.mapping(e0, n1, w, h)
        xs = np.arange(w, dtype=np.float64) / w
        ys = np.arange(h, dtype=np.float64) / h

        def poly(c, m):                                 # sum_i x^i a_i(y), terms of _terms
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
        mxp = (px - tx0 * 256 - 0.5).astype(np.float32)
        myp = (py - ty0 * 256 - 0.5).astype(np.float32)
        img = cv2.remap(big, mxp, myp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.remap(have, mxp, myp, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        return img, valid


def block_tiles(ras: Rasterizer, cen_block: np.ndarray, na: int, nb: int):
    """Tiles of a block of na x nb tile centres (east-major, as ``piece_tiles``): (n, 322, 322, 3) RGB uint8 and the
    valid share of every tile."""
    e_min, n_max = cen_block[:, 0].min(), cen_block[:, 1].max()
    e0 = e_min - TILE_M / 2
    n1 = n_max + TILE_M / 2
    w = (na - 1) * STRIDE_PX + TILE_PX
    h = (nb - 1) * STRIDE_PX + TILE_PX
    img, valid = ras.raster(e0, n1, w, h)
    img = img[..., ::-1]
    out = np.empty((na * nb, TILE_PX, TILE_PX, 3), np.uint8)
    vs = np.empty(na * nb, np.float32)
    for a in range(na):
        for b in range(nb):
            r = (nb - 1 - b) * STRIDE_PX
            c = a * STRIDE_PX
            out[a * nb + b] = img[r:r + TILE_PX, c:c + TILE_PX]
            vs[a * nb + b] = valid[r:r + TILE_PX, c:c + TILE_PX].mean()
    return out, vs


# ------------------------------------------------------------------------------------------------ queries
def part_frames(part: str = 'tune'):
    """Processed frames of a part of the spatial split (``run.part_frames``, as every run of the demo)."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run import part_frames as pf
    from ellipse_recog.aerial import queries as Q
    from ellipse_recog.aerial.data import Frames
    return np.asarray(pf(Frames(), part, Q.cached_frames()), int)


def tune_frames():
    return part_frames('tune')


def truth(frames):
    """EVALUATION ONLY: true nadir point (n, 2) and heading (n,) rad of the query frame (``Frames.true_similarity``;
    scale 1 at the measured height)."""
    from ellipse_recog.aerial.data import Frames, Mount
    F, M = Frames(), Mount.load()
    t, h = [], []
    for i in frames:
        R, tt, _ = F.true_similarity(int(i), M, 80.0)
        t.append(np.asarray(tt, float)[:2])
        h.append(math.atan2(R[1, 0], R[0, 0]))
    return np.array(t), np.array(h)


def load_drone(frame: int):
    """(RGB uint8 image at 0.25 m, valid mask, nadir pixel (u, v))."""
    img = cv2.imread(f'{IMG}/{frame:06d}.png', cv2.IMREAD_COLOR)[..., ::-1]
    z = np.load(f'{IMG}/{frame:06d}.npz')
    assert abs(float(z['gsd']) - G_DRONE) < 1e-9
    return np.ascontiguousarray(img), z['valid'].astype(bool), np.asarray(z['nadir'], float)


def query_crop(img, valid, nad, theta: float, fill: str = 'black'):
    """North-up crop (322 x 322, ``GSD``) of the drone image for the heading hypothesis ``theta`` (rad; map point
    p = R(theta) q + t), centred on the nadir pixel. Crop pixel (U, V) -> map offset d = GSD (U + 0.5 - 161,
    -(V + 0.5 - 161)) from the nadir point -> q = R^T d -> drone pixel (cx + q_x / 0.25, cy - q_y / 0.25)."""
    c, s = math.cos(theta), math.sin(theta)
    k = GSD / G_DRONE
    A = k * np.array([[c, -s], [s, c]])
    b = np.asarray(nad, float) + A @ np.array([0.5 - TILE_PX / 2, 0.5 - TILE_PX / 2])
    M = np.c_[A, b]
    out = cv2.warpAffine(img, M, (TILE_PX, TILE_PX), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ok = cv2.warpAffine(valid.astype(np.uint8) * 255, M, (TILE_PX, TILE_PX),
                        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0) > 0
    if fill == 'mean':
        out[~ok] = img[valid].mean(0).astype(np.uint8)
    else:
        out[~ok] = 0
    return out, ok


# ------------------------------------------------------------------------------------------------ models
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Models:
    """Global descriptors of 322 x 322 RGB uint8 images (batch, GPU, float16 compute):
    - ``megaloc``: MegaLoc (DINOv2 ViT-B/14 + SALAD-type optimal-transport aggregation, trained for place recognition
      on several large VPR datasets; torch.hub gmberton/MegaLoc, cached), 8,448 dimensions;
    - ``dino_*``: DINOv2 ViT-B/14 (facebook/dinov2-base, not trained for place recognition), last-layer tokens:
      ``dino_gem`` GeM (p = 3, values clamped at 1e-6) over the patch tokens, ``dino_mean`` the mean of the patch
      tokens, ``dino_cls`` the class token; 768 dimensions each. All L2-normalised."""

    def __init__(self, which=('megaloc', 'dino'), device='cuda', fp16: bool = True):
        import torch
        self.fp16 = fp16
        self.torch = torch
        self.dev = device
        self.which = which
        self.m = {}
        if 'megaloc' in which:
            hub = f"{os.environ['TORCH_HOME']}/hub/gmberton_MegaLoc_main"
            self.m['megaloc'] = torch.hub.load(hub, 'get_trained_model', source='local').eval().to(device)
        if 'dino' in which:
            from transformers import AutoModel
            self.m['dino'] = AutoModel.from_pretrained('facebook/dinov2-base').eval().to(device)
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def __call__(self, imgs: np.ndarray, cls: bool = False):
        torch = self.torch
        F = torch.nn.functional
        x = torch.from_numpy(np.ascontiguousarray(imgs)).to(self.dev, non_blocking=True)
        x = x.permute(0, 3, 1, 2).float().div_(255)
        x = (x - self.mean) / self.std
        out = {}
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16, enabled=self.fp16):
            if 'megaloc' in self.m:
                out['megaloc'] = F.normalize(self.m['megaloc'](x).float(), dim=-1).half()
            if 'dino' in self.m:
                h = self.m['dino'](pixel_values=x).last_hidden_state.float()
                pt = h[:, 1:]
                out['dino_gem'] = F.normalize(pt.clamp(min=1e-6).pow(3).mean(1).pow(1 / 3), dim=-1).half()
                out['dino_mean'] = F.normalize(pt.mean(1), dim=-1).half()
                if cls:
                    out['dino_cls'] = F.normalize(h[:, 0], dim=-1).half()
        return out
