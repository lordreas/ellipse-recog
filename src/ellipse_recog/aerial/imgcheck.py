"""Image check of pose hypotheses (brief "imgcheck", docs/sat_imgcheck.md): the drone image against the satellite crop
of the same footprint at a hypothesis pose. Only scores given hypotheses; it never searches the map.

Frames. The drone image is the levelled image at 0.25 m per pixel with the measured height above ground
(``scripts/aerial/img_cache.py``); a pixel (u, v) is the query point ``q = gsd (u - cx, -(v - cy))`` (metres, x right,
y up, origin at the nadir pixel). A hypothesis (heading ``h``, position ``t``) maps it to the map point
``p = R(h) q + t`` (scale 1: the height is measured). The map landmarks were moved by the georeference shift of the
evaluation (``demos/aerial/sat/sat_shift.json``: satellite minus truth); the same constant is added here when the
satellite tiles are read, so the crop is the one of the map the engine used. The shift search of the score absorbs
the rest.

Score: masked normalised correlation of two complex gradient fields over small shifts (FFT), at a working
resolution (0.5 m by default):
- ``ngc``  signed gradients ``gx + i gy``: Re(sum conj(T) S) / sqrt(sum |T|^2 sum |S|^2);
- ``goc``  doubled angle ``(gx + i gy)^2 / |g|`` (contrast inversion does not change it);
- ``gou``  doubled angle with a saturated magnitude ``min(|g| / g75, 1)`` (g75: 75th percentile of the image).
Per field: ``peak`` = the largest correlation within ``r_peak`` metres of the hypothesis, ``z`` = (peak - mean) / std of
the correlation at shifts between ``r_ring`` and the margin (a peak against the same crop at other shifts).
"""
from __future__ import annotations

import json
import math
import os

import cv2
import numpy as np

from . import geo
from . import satellite as S

WORK = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
OUT = f'{WORK}/demos/aerial'
IMG = f'{OUT}/cache/img025/drone'
G0 = 0.25                                             # gsd of the drone image cache


def sat_shift():
    p = f'{OUT}/sat/sat_shift.json'
    return np.asarray(json.load(open(p))['shift_en'], float) if os.path.exists(p) else np.zeros(2)


def load_drone(frame: int):
    """(gray float32 image at 0.25 m, valid mask, nadir pixel)."""
    img = cv2.imread(f'{IMG}/{frame:06d}.png', cv2.IMREAD_COLOR)
    z = np.load(f'{IMG}/{frame:06d}.npz')
    assert abs(float(z['gsd']) - G0) < 1e-9
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray, z['valid'].astype(bool), np.asarray(z['nadir'], float)


class SatSampler:
    """Satellite tiles (zoom 19 of the larger map) sampled in the pixel grid of a drone image at a hypothesis pose."""

    def __init__(self, source: str = 'google_sat', z: int = 19, root=S.STUDENT_ROOT, shift=None, cache_tiles: int = 256,
                 area=None):
        self.origin = geo.ORIGIN
        if area is not None and not area.is_amtown:     # another map (aerial/mapdef.py): its tiles, frame and shift
            source, z, root, self.origin = area.source, area.zoom, area.tile_root, area.origin
            shift = area.shift() if shift is None else shift
        self.cache = S.TileCache(source, z, root, size=cache_tiles)
        self.z = z
        self.shift = sat_shift() if shift is None else np.asarray(shift, float)

    def _affine(self, e, n):
        """Affine map ENU -> global tile pixels at zoom z, fitted exactly at three points around (e, n) (the
        Mercator map is affine to millimetres over a few hundred metres)."""
        P = np.array([[e, n], [e + 100.0, n], [e, n + 100.0]])
        lat, lon, _ = geo.enu_to_geodetic(P[:, 0], P[:, 1], np.zeros(3), self.origin)
        x, y = geo.latlon_to_pixel(lat, lon, self.z)
        A = np.c_[P - [e, n], np.ones(3)]
        cx = np.linalg.solve(A, x)
        cy = np.linalg.solve(A, y)
        return np.array([cx, cy])                     # 2 x 3: [x; y] = M @ [de, dn, 1]

    def crop_affine(self, head: float, t, nadir, shape, gsd: float = G0, margin_px: int = 0):
        """Output pixel (U, V) of the crop -> global tile pixel (x, y) = L @ (U, V) + off (pixel centres at +0.5), the
        tile window (tx0, ty0, tx1, ty1) of the crop and its size (H, W)."""
        h, w = shape
        H, W = h + 2 * margin_px, w + 2 * margin_px
        c, s = math.cos(head), math.sin(head)
        # drone pixel (u, v) -> q = gsd (u - cx, -(v - cy)) -> p = R q + t + shift
        # p_e = t_e + gsd (c (u - cx) + s (v - cy)), p_n = t_n + gsd (s (u - cx) - c (v - cy))
        te, tn = float(t[0]) + self.shift[0], float(t[1]) + self.shift[1]
        M = self._affine(te, tn)                       # ENU offset from (te, tn) -> global tile pixel
        cx, cy = float(nadir[0]) + margin_px, float(nadir[1]) + margin_px   # nadir in output pixels
        # output pixel (U, V) -> (de, dn) = gsd [[c, s], [s, -c]] @ (U - cx, V - cy)
        B = gsd * np.array([[c, s], [s, -c]])
        L = M[:, :2] @ B                               # output pixel -> tile pixel (linear part)
        off = M[:, 2] - L @ np.array([cx, cy])
        corners = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], float)
        tp = corners @ L.T + off
        tx0, ty0 = int(tp[:, 0].min() // 256), int(tp[:, 1].min() // 256)
        tx1, ty1 = int(tp[:, 0].max() // 256), int(tp[:, 1].max() // 256)
        return L, off, (tx0, ty0, tx1, ty1), (H, W)

    def sample(self, head: float, t, nadir, shape, gsd: float = G0, margin_px: int = 0, color: bool = False):
        """Satellite gray image (float32; with ``color`` the BGR uint8 image) on the drone pixel grid extended by
        ``margin_px`` on every side, for the hypothesis (heading ``head`` rad, position ``t`` east-north). Returns
        (image, valid). Pixel (i, j) of the output is drone pixel (i - margin_px, j - margin_px)."""
        L, off, (tx0, ty0, tx1, ty1), (H, W) = self.crop_affine(head, t, nadir, shape, gsd, margin_px)
        big = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
        have = np.zeros(big.shape[:2], np.uint8)
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                im = self.cache.get(tx, ty)
                if im is None:
                    continue
                if im.shape[:2] != (256, 256):
                    im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
                big[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = im
                have[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = 255
        Aff = np.c_[L, off - np.array([tx0 * 256 + 0.5, ty0 * 256 + 0.5])].astype(np.float64)
        src = big if color else cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        out = cv2.warpAffine(src, Aff, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.warpAffine(have, Aff, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        return (out if color else out.astype(np.float32)), valid


def downsample(img, valid, f: int):
    """Area resampling by an integer factor; a coarse pixel is valid when all its fine pixels are."""
    if f == 1:
        return img, valid
    h, w = img.shape[0] // f * f, img.shape[1] // f * f
    im = img[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3))
    va = valid[:h, :w].reshape(h // f, f, w // f, f).all((1, 3))
    return im.astype(np.float32), va


def fields(gray, valid, sigma: float, erode: int = 2):
    """Complex gradient fields of one image: dict name -> field (zero outside the eroded valid mask), and the mask."""
    g = gray.copy()
    if (~valid).any():                                 # fill invalid pixels with the mean (no step at the border)
        g[~valid] = float(gray[valid].mean()) if valid.any() else 0.0
    if sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    m = valid
    if erode:
        m = cv2.erode(valid.astype(np.uint8), np.ones((2 * erode + 1, 2 * erode + 1), np.uint8)) > 0
    z = (gx + 1j * gy).astype(np.complex64)
    mag = np.abs(z)
    out = {'ngc': z}
    u = np.where(mag > 1e-6, z / np.maximum(mag, 1e-6), 0)
    out['goc'] = (u * u * mag).astype(np.complex64)
    g75 = float(np.percentile(mag[m], 75)) if m.any() else 1.0
    out['gou'] = (u * u * np.minimum(mag / max(g75, 1e-6), 1.0)).astype(np.complex64)
    for k in out:
        out[k] = np.where(m, out[k], 0).astype(np.complex64)
    return out, m


class Template:
    """FFT of the drone fields, padded to the satellite grid of a given margin (computed once per query).

    ``mask`` may be a count map (a strip: the fields of several images summed in one grid; then ``energy`` gives the
    sum of the squared field magnitudes of the single images, and the correlation is the joint normalised
    correlation of all images with one common shift)."""

    def __init__(self, F: dict, mask, margin: int, energy: dict | None = None):
        self.h, self.w = mask.shape
        self.margin = margin
        self.H, self.W = self.h + 2 * margin, self.w + 2 * margin
        self.mask = mask
        self.FT = {}
        self.energy = {}
        for k, f in F.items():
            p = np.zeros((self.H, self.W), np.complex64)
            p[:self.h, :self.w] = f
            self.FT[k] = np.conj(np.fft.fft2(p))
            self.energy[k] = float((np.abs(f) ** 2).sum()) if energy is None else float(energy[k])
        pm = np.zeros((self.H, self.W), np.float32)
        pm[:self.h, :self.w] = mask
        self.FM = np.conj(np.fft.fft2(pm))
        self.n_valid = int((mask > 0).sum())


def _drone_meta(frame: int):
    z = np.load(f'{IMG}/{frame:06d}.npz')
    return float(z['height']), np.asarray(z['nadir'], float), float(z['gsd'])


def strip_canvas(frames: list[int], ref: int, motion: dict):
    """The images of a strip warped into the pixel grid of its middle image ``ref`` (0.25 m, measured height), with
    the image-to-image motion of the query front-end (``queries.chain_to``; no ground truth). Returns a list of
    (gray, valid) on one canvas, the canvas nadir pixel and the frames used."""
    from . import queries as Q
    d_ref = Q._load(ref)
    T = Q.chain_to(list(frames), ref, motion, float(d_ref['gsd']))

    def to_cache(f):                                   # img025 pixel of f -> cache/drone pixel of f (3x3)
        d = Q._load(f)
        h_i, nad_i, g_i = _drone_meta(f)
        s = (h_i / float(d['height'])) * (float(d['gsd']) / g_i)   # img025 pixels per cache pixel
        nad_c = np.asarray(d['nadir'], float)
        return np.array([[1 / s, 0, nad_c[0] - nad_i[0] / s], [0, 1 / s, nad_c[1] - nad_i[1] / s], [0, 0, 1.0]])

    Minv_ref = np.linalg.inv(to_cache(ref))
    used, mats, imgs = [], [], []
    for f in frames:
        if f not in T:
            continue
        A = np.vstack([T[f], [0, 0, 1.0]])
        M = Minv_ref @ A @ to_cache(f)                 # img025 pixel of f -> img025 pixel of ref
        g, v, _ = load_drone(f)
        used.append(f)
        mats.append(M)
        imgs.append((g, v))
    corners = []
    for M, (g, v) in zip(mats, imgs):
        h, w = g.shape
        c = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float) @ M.T
        corners.append(c[:, :2])
    c = np.concatenate(corners)
    x0, y0 = np.floor(c.min(0))
    x1, y1 = np.ceil(c.max(0))
    O = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    W, H = int(x1 - x0), int(y1 - y0)
    out = []
    for M, (g, v) in zip(mats, imgs):
        A = (O @ M)[:2]
        gw = cv2.warpAffine(g, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        vw = cv2.warpAffine(v.astype(np.uint8), A, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0) > 0
        out.append((gw, vw))
    nad = _drone_meta(ref)[1] + np.array([-x0, -y0])
    return out, nad, used


def strip_template(canvas, factor: int, sigma: float, margin: int):
    """Joint template of the images of a strip canvas: fields of each image in its own valid area, summed."""
    Fsum, cnt, en = None, None, None
    for gw, vw in canvas:
        dg, dv = downsample(gw, vw, factor)
        F, m = fields(dg, dv, sigma)
        if Fsum is None:
            Fsum = {k: f.copy() for k, f in F.items()}
            cnt = m.astype(np.float32)
            en = {k: float((np.abs(f) ** 2).sum()) for k, f in F.items()}
        else:
            for k, f in F.items():
                Fsum[k] += f
                en[k] += float((np.abs(f) ** 2).sum())
            cnt += m
    return Template(Fsum, cnt, margin, en), dg.shape


def correlate(T: Template, F: dict, smask, gsd: float, r_peak: float, r_ring: float):
    """Normalised correlation over all valid shifts (|shift| <= margin). Returns dict name -> (peak, z, shift_e at
    the peak in metres of the drone frame (dx, dy) and the share of the template overlap that is valid)."""
    m = T.margin
    n = 2 * m + 1
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1] * gsd
    rr = np.hypot(xx, yy)
    near = rr <= r_peak + 1e-9
    ring = rr >= r_ring
    res = {}
    for k, f in F.items():
        fs = np.where(smask, f, 0).astype(np.complex64)
        num = np.fft.ifft2(T.FT[k] * np.fft.fft2(fs))[:n, :n].real
        e2 = np.fft.ifft2(T.FM * np.fft.fft2(np.abs(fs) ** 2))[:n, :n].real
        den = np.sqrt(np.maximum(T.energy[k] * np.maximum(e2, 0), 1e-12))
        c = num / den
        cn = np.where(near, c, -np.inf)
        i = int(np.argmax(cn))
        peak = float(cn.flat[i])
        rv = c[ring]
        z = (peak - float(rv.mean())) / max(float(rv.std()), 1e-9)
        iy, ix = divmod(i, n)
        res[k] = (peak, z, float(xx[iy, ix]), float(yy[iy, ix]))
    return res


FIELD_NAMES = ('ngc', 'goc', 'gou')


class GpuScorer:
    """The same score as ``SatSampler.sample`` + ``downsample`` + ``fields`` + ``correlate``, for a batch of hypotheses
    of one query on the GPU (PyTorch). Differences to the CPU path: tiles are decoded on the CPU exactly as there
    (colour JPEG, then grey) and kept in a GPU tile cache; the bilinear warp is computed in float with the
    fractional position rounded to 1/32 pixel and the result rounded to grey levels, as OpenCV does for 8-bit
    images (OpenCV's fixed-point weights are not reproduced bit for bit); Gaussian blur and Sobel use OpenCV's
    kernels and border (reflect 101); FFTs in complex64 as numpy 2 does.

    Usage: ``set_query(gray, valid, nadir)`` once per query, then ``score(heads, ts)`` per batch; returns arrays
    (B, 3) of peak, z, dx, dy for the fields ngc, goc, gou."""

    def __init__(self, factor: int = 2, sigma: float = 1.0, margin_m: float = 16.0, r_peak: float = 3.0,
                 r_ring: float = 6.0, cache_slots: int = 20000, device: str = 'cuda', threads: int = 2):
        import torch
        self.torch = torch
        self.dev = torch.device(device)
        self.f, self.sigma = factor, sigma
        self.g = G0 * factor
        self.marg = int(round(margin_m / self.g))
        self.r_peak, self.r_ring = r_peak, r_ring
        self.sampler = SatSampler(cache_tiles=1)
        self.slots = cache_slots
        self.atlas = torch.zeros((cache_slots, 256, 256), dtype=torch.uint8, device=self.dev)
        self.slot_of: dict = {}                        # (tx, ty) -> slot, in LRU order (missing tile: -1)
        self.free = list(range(cache_slots - 1, -1, -1))
        k = cv2.getGaussianKernel(int(round(sigma * 4 * 2 + 1)) | 1, sigma, cv2.CV_32F).ravel()
        self.gk = torch.tensor(k, device=self.dev)
        n = 2 * self.marg + 1
        yy, xx = np.mgrid[-self.marg:self.marg + 1, -self.marg:self.marg + 1] * self.g
        rr = np.hypot(xx, yy)
        self.near = torch.tensor((rr <= r_peak + 1e-9).ravel(), device=self.dev)
        self.ring = torch.tensor((rr >= r_ring).ravel(), device=self.dev)
        self.xx, self.yy, self.n = xx.ravel(), yy.ravel(), n
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(threads)
        self.root = self.sampler.cache.root
        self.source, self.z = self.sampler.cache.source, self.sampler.cache.z

    # ---- tiles -----------------------------------------------------------------------------------------
    def _decode(self, key):
        p = S.tile_path(self.root, self.source, self.z, key[0], key[1])
        im = cv2.imread(str(p), cv2.IMREAD_COLOR) if p.exists() else None
        if im is None:
            return key, None
        if im.shape[:2] != (256, 256):
            im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
        return key, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    def _ensure(self, keys):
        """Slots of the tiles ``keys`` (decoded and uploaded when missing; -1 for a tile not on disk)."""
        torch = self.torch
        need = [k for k in keys if k not in self.slot_of]
        for k in keys:                                 # refresh the LRU order of the tiles in use
            if k in self.slot_of:
                self.slot_of[k] = self.slot_of.pop(k)
        if need:
            got = list(self.pool.map(self._decode, need))
            imgs, slots = [], []
            for key, im in got:
                if im is None:
                    self.slot_of[key] = -1
                    continue
                if not self.free:                      # evict the least recently used tile not in this batch
                    for old in list(self.slot_of):     # (entries of missing tiles hold no slot: drop them and go on)
                        if old not in keys:
                            s_old = self.slot_of.pop(old)
                            if s_old >= 0:
                                self.free.append(s_old)
                                break
                s = self.free.pop()
                self.slot_of[key] = s
                imgs.append(im)
                slots.append(s)
            if imgs:
                self.atlas[torch.tensor(slots, device=self.dev)] = torch.from_numpy(np.stack(imgs)).to(self.dev)
        return {k: self.slot_of[k] for k in keys}

    # ---- the drone side --------------------------------------------------------------------------------
    def set_query(self, gray, valid, nadir):
        torch = self.torch
        dg, dv = downsample(gray, valid, self.f)
        Fd, md = fields(dg, dv, self.sigma)
        T = Template(Fd, md, self.marg)
        self.shape, self.nadir = gray.shape, np.asarray(nadir, float)
        self.FT = torch.tensor(np.stack([T.FT[k] for k in FIELD_NAMES]), dtype=torch.complex64, device=self.dev)
        self.FM = torch.tensor(T.FM, dtype=torch.complex64, device=self.dev)
        self.energy = torch.tensor([T.energy[k] for k in FIELD_NAMES], dtype=torch.float32, device=self.dev)
        self.HW = (T.H, T.W)

    # ---- the satellite side, batched ------------------------------------------------------------------
    def _crops(self, heads, ts):
        """Grey crops (B, H, W) at 0.25 m (float, rounded to grey levels) and valid masks."""
        torch = self.torch
        mpx = self.marg * self.f
        aff, wins = [], []
        for h, t in zip(heads, ts):
            L, off, win, (H, W) = self.sampler.crop_affine(float(h), t, self.nadir, self.shape, G0, mpx)
            # local pixel coordinates: global - window origin - 0.5 (integer = pixel centre, as cv2 sees the mosaic)
            aff.append(np.r_[L.ravel(), off - np.array([win[0] * 256 + 0.5, win[1] * 256 + 0.5])])
            wins.append(win)
        B = len(heads)
        wx = max(w[2] - w[0] + 1 for w in wins) + 1
        wy = max(w[3] - w[1] + 1 for w in wins) + 1
        keys = sorted({(tx, ty) for w in wins for tx in range(w[0], w[2] + 1) for ty in range(w[1], w[3] + 1)})
        slot = self._ensure(keys)
        tab = np.full((B, wy, wx), -1, np.int64)       # per hypothesis: window tile -> atlas slot
        for b, w in enumerate(wins):
            for tx in range(w[0], w[2] + 1):
                for ty in range(w[1], w[3] + 1):
                    tab[b, ty - w[1], tx - w[0]] = slot[(tx, ty)]
        tab = torch.tensor(tab, device=self.dev)
        A = torch.tensor(np.array(aff), dtype=torch.float64, device=self.dev)       # (B, 6): l00 l01 l10 l11 o0 o1
        V, U = torch.meshgrid(torch.arange(H, device=self.dev, dtype=torch.float64),
                              torch.arange(W, device=self.dev, dtype=torch.float64), indexing='ij')
        x = A[:, 0, None, None] * U + A[:, 1, None, None] * V + A[:, 4, None, None]
        y = A[:, 2, None, None] * U + A[:, 3, None, None] * V + A[:, 5, None, None]
        x0, y0 = torch.floor(x), torch.floor(y)
        fx = torch.round((x - x0) * 32) / 32
        fy = torch.round((y - y0) * 32) / 32
        x0, y0 = x0.long(), y0.long()
        flat = self.atlas.view(-1)
        bidx = torch.arange(B, device=self.dev)[:, None, None]

        def val(xi, yi):
            tx, ty = torch.div(xi, 256, rounding_mode='floor'), torch.div(yi, 256, rounding_mode='floor')
            inside = (tx >= 0) & (ty >= 0) & (tx < wx) & (ty < wy)
            s = tab[bidx, ty.clamp(0, wy - 1), tx.clamp(0, wx - 1)]
            ok = inside & (s >= 0)
            idx = s.clamp(min=0) * 65536 + (yi - ty * 256).clamp(0, 255) * 256 + (xi - tx * 256).clamp(0, 255)
            return torch.where(ok, flat[idx].float(), torch.zeros((), device=self.dev)), ok
        v00, _ = val(x0, y0)
        v10, _ = val(x0 + 1, y0)
        v01, _ = val(x0, y0 + 1)
        v11, _ = val(x0 + 1, y0 + 1)
        fx, fy = fx.float(), fy.float()
        img = (v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy) + v01 * (1 - fx) * fy + v11 * fx * fy)
        img = torch.round(img).clamp(0, 255)
        _, valid = val(torch.round(x).long(), torch.round(y).long())   # nearest pixel's tile on disk
        return img, valid

    def _fields(self, g, m):
        """Batched ``fields`` with erode = 0 (the satellite side): (B, 3, h, w) complex64."""
        torch = self.torch
        F_ = torch.nn.functional
        cnt = m.sum((1, 2)).clamp(min=1)
        mean = (g * m).sum((1, 2)) / cnt
        g = torch.where(m, g, mean[:, None, None])
        k = self.gk
        r = len(k) // 2
        x = g[:, None]
        x = F_.conv2d(F_.pad(x, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1))
        x = F_.conv2d(F_.pad(x, (0, 0, r, r), mode='reflect'), k.view(1, 1, -1, 1))
        xp = F_.pad(x, (1, 1, 1, 1), mode='reflect')
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=self.dev).view(1, 1, 3, 3)
        gx = F_.conv2d(xp, sx)[:, 0] / 8.0
        gy = F_.conv2d(xp, sx.transpose(2, 3))[:, 0] / 8.0
        z = torch.complex(gx, gy)
        mag = z.abs()
        u = torch.where(mag > 1e-6, z / mag.clamp(min=1e-6), torch.zeros((), dtype=z.dtype, device=self.dev))
        goc = u * u * mag
        g75 = torch.stack([torch.quantile(mag[b][m[b]], 0.75) if m[b].any() else torch.tensor(1.0, device=self.dev)
                           for b in range(len(g))]) if not bool(m.all()) else torch.quantile(mag.flatten(1), 0.75, dim=1)
        gou = u * u * torch.minimum(mag / g75.clamp(min=1e-6)[:, None, None], torch.ones((), device=self.dev))
        out = torch.stack([z, goc, gou], 1)
        return torch.where(m[:, None], out, torch.zeros((), dtype=out.dtype, device=self.dev))

    def score(self, heads, ts):
        torch = self.torch
        img, valid = self._crops(heads, ts)
        B = img.shape[0]
        f = self.f
        Hc, Wc = img.shape[1] // f * f, img.shape[2] // f * f
        g = img[:, :Hc, :Wc].reshape(B, Hc // f, f, Wc // f, f).mean((2, 4))
        m = valid[:, :Hc, :Wc].reshape(B, Hc // f, f, Wc // f, f).all(4).all(2)
        assert (g.shape[1], g.shape[2]) == self.HW, (g.shape, self.HW)
        Fs = self._fields(g, m)                                     # (B, 3, H, W)
        n = self.n
        num = torch.fft.ifft2(self.FT[None] * torch.fft.fft2(Fs))[..., :n, :n].real
        e2 = torch.fft.ifft2(self.FM[None, None] * torch.fft.fft2((Fs.abs() ** 2).to(torch.complex64)))[..., :n, :n].real
        den = torch.sqrt(torch.clamp(self.energy[None, :, None, None] * e2.clamp(min=0), min=1e-12))
        c = (num / den).reshape(B, 3, -1)
        cn = torch.where(self.near, c, torch.full((), -float('inf'), device=self.dev))
        peak, i = cn.max(-1)
        rv = c[..., self.ring]
        z = (peak - rv.mean(-1)) / rv.std(-1, correction=0).clamp(min=1e-9)
        i = i.cpu().numpy()
        return (peak.cpu().numpy(), z.cpu().numpy(), self.xx[i], self.yy[i])
