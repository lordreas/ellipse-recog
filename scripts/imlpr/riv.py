"""ImLPR input and network (Jung, Fu, Fallon, Kim, CoRL 2025; github.com/minwoo0611/ImLPR at 97368e0), for the separate
ImLPR environment ``data/work/envs/imlpr`` (scripts/imlpr/setup.sh). Imports numpy, scipy, OpenCV, torch and the
authors' model file only; no repository code (exchange with the repository through files).

RIV image ("range image view", H x W x 3: reflectivity, range, normal ratio, each 0..255): a vectorised port of the
authors' ``preprocess/generate_riv_images.py`` (same arithmetic, same dtypes; ``check`` compares it with the authors'
per-point loops):
- column u = int(azimuth / 2 pi * (W - 1)), azimuth = atan2(y, x) in [0, 2 pi); row v = ring index ('ring' mode) or
  ((fov_up - elevation) / (fov_up + fov_down)) * (H0 - 1) ('angle' mode, elevation clipped to the field of view);
- reflectivity and normal ratio: largest value per pixel, empty pixels 0; range: smallest value per pixel of
  min(r, max range) / max range * 255, then pixels at 255 (empty or beyond the range) set to 0;
- normal ratio: k nearest neighbours of every point (itself excluded); if the farthest is beyond ``max_nb`` metres the
  ratio is 0.7, else the ratio of the largest to the smallest singular value (+ 1e-5) of the centred neighbours;
  value = clip(255 (log(1 + ratio) - 0.7) / 12.3, 0, 255).
Network input (the authors' ``eval/evaluate.py``): 28 columns of the other side added at each side (cylindrical
padding), height resized to 126 rows by linear interpolation when it differs (the evaluation of MulRan,
``RESIZE_TO_HELIPR``), channels first, divided by 255. Output: the SALAD descriptor (8,448 values, unit length).

Sensor settings (docs/baseline_imlpr.md section 2): ``SENSORS``. The authors' values: MulRan 64 rows from the ring
index, range scaled by 120 m, reflectivity min(i, 4096) / 4096 * 255 (``read_bin_file``), normal ratio with 15 m
(``max_neighbor_m``) and k = 25 (paper, appendix A: k = 25 for MulRan, NCLT and HeLiPR-V). KITTI (not in the paper):
64 rows by elevation over the HDL-64E data sheet field (+2 to -24.8 deg), range 120 m (data sheet), reflectance
(0..1) times 255. NCLT: the HDL-32E ring index (laser id ordered by elevation), range 100 m (data sheet).
"""
from __future__ import annotations

import functools
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

MAIN = Path(os.environ.get('MAIN_CHECKOUT', '/home/leonard/git/ellipse-recog'))
ENV = MAIN / 'data' / 'work' / 'envs' / 'imlpr'
SRC = ENV / 'src'                                  # authors' code, commit 97368e0
DINO = ENV / 'dinov2'                              # facebookresearch/dinov2 at 7764ea0 (architecture code only)
WEIGHTS = ENV / 'weights' / 'ImLPR_default.pth'
W_IMG, PAD, H_NET = 1022, 28, 126

SENSORS = {
    'mulran': dict(H0=64, mode='ring', max_range=120.0, k=25, max_nb=15.0),
    'kitti': dict(H0=64, mode='angle', fov_up=2.0, fov_down=24.8, max_range=120.0, k=25, max_nb=15.0),
    'nclt': dict(H0=32, mode='ring', max_range=100.0, k=25, max_nb=15.0),
    # HeLiPR Ouster OS2-128 (held-out test, docs/proof/heldout_protocol.md 6.2): the authors' HeLiPR settings of
    # preprocess/generate_riv_images.py (128 rows from the ring field, range scaled by 200 m, raw reflectivity, 15 m
    # neighbour limit) with k = 8 as fixed by the protocol (the script itself sets k_neighbors = 15: open point,
    # docs/proof/heldout_loader.md)
    'helipr': dict(H0=128, mode='ring', max_range=200.0, k=8, max_nb=15.0),
}
# KITTI rows, the two forms of the development choice (lead, 2026-12-10): '' = linear rows over the data sheet field
# (+2 to -24.8 deg); 'beam' = the nearest beam of the nominal HDL-64E table (32 beams from +2 to -8.33 deg at 1/3 deg,
# 32 beams from -8.83 to -24.33 deg at 1/2 deg; row 0 = highest beam)
KITTI_BEAMS = np.r_[2.0 - np.arange(32) / 3.0, -8.83 - 0.5 * np.arange(32)]
VARIANTS = {'kitti': ('', 'beam'), 'nclt': ('', 'inv'), 'mulran': ('',), 'helipr': ('',)}


def settings(data, variant=''):
    """(image settings, NCLT intensity form) of a data set and a development variant."""
    assert variant in VARIANTS[data], (data, variant)
    s = dict(SENSORS[data])
    if data == 'kitti' and variant == 'beam':
        s.update(mode='beam')
    return s, ('inv' if data == 'nclt' and variant == 'inv' else 'raw')

# ---- raw scans with intensity and ring ----------------------------------------------------------------------------
KITTI_ROOT = Path(os.environ.get('KITTI_ROOT', '/mnt/ugnas/Datasets/kitti_odometry/dataset'))
MULRAN_ROOT = Path(os.environ.get('MULRAN_ROOT', '/mnt/ugnas/Datasets/mulran'))
NCLT_ROOT = Path(os.environ.get('NCLT_ROOT', '/mnt/ugnas/Datasets/nclt'))
NCLT_DT = np.dtype([('x', '<u2'), ('y', '<u2'), ('z', '<u2'), ('i', 'u1'), ('l', 'u1')])
# HDL-32E of NCLT: centre of the beams in the body frame (x forward, y right, z down); measured on the data: with this
# origin the elevation of each laser is constant (std 0.07 deg against 0.96 deg about the body origin)
NCLT_ORIGIN = np.array([0.002, -0.004, -0.957])
# laser id -> image row, rows ordered by elevation (top row = highest beam, the world up direction): the sensor hangs
# upside down, so the even ids give +30.9 to +10.9 deg and the odd ids +9.5 to -10.0 deg (measured, riv.check_nclt)
NCLT_ROW = np.array([k // 2 if k % 2 == 0 else 16 + k // 2 for k in range(32)])
NCLT_FLIP = np.diag([1.0, -1.0, -1.0])             # body (z down) -> x forward, y left, z up
# HeLiPR Ouster records (the authors' read_bin_file(.., 'helipr')): 26 bytes per point
HELIPR_DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('i', '<f4'), ('t', '<u4'), ('refl', '<u2'),
                      ('ring', '<u2'), ('amb', '<u2')])


def load_raw(data, path):
    """The file as stored (host memory): KITTI and MulRan (N, 4) float32, NCLT the 8-byte records."""
    if data == 'nclt':
        return np.fromfile(path, NCLT_DT)
    if data == 'helipr':
        return np.fromfile(path, HELIPR_DT)
    return np.fromfile(path, np.float32).reshape(-1, 4)


def kitti_parse(a):
    """(N, 3) float32 points, reflectance * 255 (float32), no ring (projection by elevation)."""
    return np.ascontiguousarray(a[:, :3]), (a[:, 3].astype(np.float64) * 255.0).astype(np.float32), None


def mulran_parse(a):
    """``read_bin_file(.., 'mulran')``: every point of the file (no-return points included), ring = index % 64,
    reflectivity min(i, 4096) / 4096 * 255."""
    refl = (np.minimum(a[:, 3].astype(np.float64), 4096.0) / 4096.0 * 255.0).astype(np.float32)
    return np.ascontiguousarray(a[:, :3]), refl, (np.arange(len(a)) % 64).astype(np.int32)


def nclt_parse(a, intensity='raw'):
    """``velodyne_sync`` records: points without the invalid raw value (0, 0, 0), moved to the beam centre, axes x
    forward, y left, z up (not levelled); intensity 0..255 as stored ('raw') or 255 - i ('inv'); ring = row of the laser
    id."""
    r = np.stack([a['x'], a['y'], a['z']], 1)
    ok = ~(r == 0).all(1)
    p = (r[ok].astype(np.float64) * 0.005 - 100.0 - NCLT_ORIGIN) @ NCLT_FLIP.T
    i = a['i'][ok].astype(np.float32)
    if intensity == 'inv':
        i = 255.0 - i
    return p.astype(np.float32), i.astype(np.float32), NCLT_ROW[a['l'][ok]].astype(np.int32)


def helipr_parse(a):
    """``read_bin_file(.., 'helipr')``: every point of the file, reflectivity (uint16) as float, ring field."""
    p = np.ascontiguousarray(np.stack([a['x'], a['y'], a['z']], 1), np.float32)
    return p, a['refl'].astype(np.float32), a['ring'].astype(np.int32)


def parse(data, a, nclt_intensity='raw'):
    if data == 'helipr':
        return helipr_parse(a)
    if data == 'kitti':
        return kitti_parse(a)
    if data == 'mulran':
        return mulran_parse(a)
    return nclt_parse(a, nclt_intensity)


def read(data, path, nclt_intensity='raw'):
    return parse(data, load_raw(data, path), nclt_intensity)


# ---- RIV image ------------------------------------------------------------------------------------------------------
def scale_log_to_255(values):
    values = np.asarray(values, dtype=np.float32)
    scaled = 255.0 * (np.log1p(values) - 0.7) / (13.0 - 0.7)
    return np.clip(scaled, 0.0, 255.0).astype(np.float32)


@functools.lru_cache(maxsize=None)
def _pool(n):
    from concurrent.futures import ThreadPoolExecutor
    return ThreadPoolExecutor(n)


def normal_ratio(points, k=25, max_nb=15.0, workers=1, svd=True):
    """``compute_normals`` for all points at once. Points at exactly (0, 0, 0) (no return; many in MulRan) are kept as
    k + 1 copies in the tree, which gives every point the same neighbour coordinates as the full set."""
    from scipy.spatial import cKDTree
    p = np.asarray(points, np.float32)
    zero = (p == 0).all(1)
    out = np.zeros(len(p), np.float32)
    real = np.flatnonzero(~zero)
    nz = int(zero.sum())
    tree_pts = np.concatenate([p[real], np.zeros((min(nz, k + 1), 3), np.float32)]) if nz else p[real]
    if len(tree_pts) < k + 1:
        return scale_log_to_255(np.zeros(len(p)))
    tree = cKDTree(tree_pts.astype(np.float64))
    dist, idx = tree.query(p[real].astype(np.float64), k=k + 1, workers=workers)

    def ratios(sl):
        nb = tree_pts[idx[sl, 1:]]                                   # (n, k, 3) float32
        nb = nb - nb.mean(axis=1, keepdims=True, dtype=np.float32)
        if svd:                                                      # the authors' float32 SVD, batched
            s = np.linalg.svd(nb, compute_uv=False)
        else:
            s = np.sqrt(np.clip(np.linalg.eigvalsh(np.einsum('nki,nkj->nij', nb.astype(np.float64), nb.astype(np.float64))), 0, None))
        return s.max(1).astype(np.float64) / (s.min(1).astype(np.float64) + 1e-5)

    if workers > 1:                       # the same arithmetic per point, in slices on threads (NumPy frees the GIL)
        cuts = np.linspace(0, len(idx), workers + 1).astype(int)
        ratio = np.concatenate(list(_pool(workers).map(ratios, [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:])])))
    else:
        ratio = ratios(slice(None))
    ratio = np.where(dist[:, 1:].max(1) > max_nb, 0.7, ratio)
    out_real = ratio
    # no-return points: all neighbours at the origin -> singular values 0 -> ratio 0
    vals = np.zeros(len(p), np.float64)
    vals[real] = out_real
    out = scale_log_to_255(vals)
    return out


def _uv(points, ring, H0, W, mode, fov_up, fov_down):
    az = np.arctan2(points[:, 1], points[:, 0])
    az = np.where(az < 0, az + 2 * np.pi, az)
    u = (az / (2 * np.pi) * (W - 1)).astype(np.int32)
    if mode == 'ring':
        v = np.clip(ring, 0, H0 - 1).astype(np.int32)
    elif mode == 'beam':                                             # nearest nominal beam (KITTI_BEAMS, descending)
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        el = np.degrees(np.arctan2(z, np.sqrt(x ** 2 + y ** 2))).astype(np.float64)
        asc = KITTI_BEAMS[::-1]
        j = np.clip(np.searchsorted(asc, el), 1, len(asc) - 1)
        j = np.where(np.abs(asc[j - 1] - el) <= np.abs(asc[j] - el), j - 1, j)
        v = np.clip(len(asc) - 1 - j, 0, H0 - 1).astype(np.int32)
    else:
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        el = np.degrees(np.arctan2(z, np.sqrt(x ** 2 + y ** 2)))
        el = np.clip(el, -float(fov_down), float(fov_up))
        tot = float(fov_up) + float(fov_down) + 1e-6
        v = np.clip(((float(fov_up) - el) / tot) * (H0 - 1), 0, H0 - 1).astype(np.int32)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H0)
    return u, v, ok


def riv(points, refl, ring, H0, mode='ring', fov_up=16.0, fov_down=16.0, max_range=120.0, k=25, max_nb=15.0,
        W=W_IMG, workers=1, svd=True):
    """(H0, W, 3) float32 image: reflectivity, range, normal ratio (``process_one_frame`` without the save)."""
    points = np.asarray(points, np.float32)
    u, v, ok = _uv(points, ring, H0, W, mode, fov_up, fov_down)
    lin = v[ok].astype(np.int64) * W + u[ok]
    nrm = normal_ratio(points, k, max_nb, workers, svd)
    img_r = np.zeros(H0 * W, np.float32)
    np.maximum.at(img_r, lin, np.asarray(refl, np.float32)[ok])
    rng = np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2 + points[:, 2] ** 2)
    rs = (np.clip(rng, 0.0, float(max_range)) / float(max_range) * 255.0).astype(np.float32)
    img_d = np.full(H0 * W, 255.0, np.float32)
    np.minimum.at(img_d, lin, rs[ok])
    img_d = np.where(img_d == 255.0, 0.0, img_d).astype(np.float32)
    img_n = np.zeros(H0 * W, np.float32)
    np.maximum.at(img_n, lin, nrm[ok])
    return np.stack([img_r.reshape(H0, W), img_d.reshape(H0, W), img_n.reshape(H0, W)], 2)


def net_input(img):
    """``evaluate._get_latent_vectors``: cylindrical padding of 28 columns, height resized to 126 rows (linear) when it
    differs, channels first, / 255. Returns (3, 126, 1078) float32."""
    import cv2
    img = np.concatenate([img[:, -PAD:], img, img[:, :PAD]], axis=1)
    if img.shape[0] != H_NET:
        img = cv2.resize(img, (img.shape[1], H_NET), interpolation=cv2.INTER_LINEAR)
    return img.transpose(2, 0, 1).astype(np.float32) / 255.0


def image(data, path, variant='', workers=1, svd=True):
    s, inten = settings(data, variant)
    p, refl, ring = read(data, path, inten)
    return net_input(riv(p, refl, ring, workers=workers, svd=svd, **s))


# ---- network --------------------------------------------------------------------------------------------------------
def _authors(name, rel):
    spec = importlib.util.spec_from_file_location(name, SRC / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@functools.lru_cache(maxsize=None)
def load_model(weights: str = str(WEIGHTS), device: str = 'cuda'):
    """The authors' ``ImLPR`` (models/ImLPR.py, config/config_model_imlpr.txt) with the released checkpoint. The
    authors' code builds DINOv2 ViT-S/14 by ``torch.hub.load('facebookresearch/dinov2', ...)``; here the same hub code
    from the local copy, without its pretrained weights (every weight comes from the checkpoint; checked: no missing
    and no unexpected key)."""
    import torch
    hub_load = torch.hub.load

    def local(repo, model, *a, **kw):
        assert repo == 'facebookresearch/dinov2', repo
        return hub_load(str(DINO), model, source='local', pretrained=False)
    utils = _authors('imlpr_utils', 'misc/utils.py')
    model_mod = _authors('imlpr_model', 'models/ImLPR.py')
    params = utils.ModelParams(str(SRC / 'config' / 'config_model_imlpr.txt'))
    torch.hub.load = local
    try:
        net = model_mod.ImLPR(params)
    finally:
        torch.hub.load = hub_load
    if weights:
        state = torch.load(weights, map_location='cpu')
        state = {kk[7:] if kk.startswith('module.') else kk: vv for kk, vv in state.items()}
        res = net.load_state_dict(state, strict=False)
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(f'checkpoint: missing {res.missing_keys[:5]}, unexpected {res.unexpected_keys[:5]}')
    return net.to(device).eval()


def describe(x, net):
    """Descriptor(s) of one image (3, H, W) or a batch (B, 3, H, W) on the GPU (unit length, 8,448 values)."""
    import torch
    t = torch.from_numpy(np.asarray(x, np.float32))
    if t.ndim == 3:
        t = t[None]
    with torch.no_grad():
        _, g = net(t.cuda(non_blocking=True))
    return g


# ---- check of the port against the authors' per-point loops --------------------------------------------------------
def check(data, path, n_points=None, nclt_intensity='raw'):
    """Image of the port against ``generate_riv_images`` (the authors' functions, loaded from the clone) on one scan;
    returns the largest difference per channel and the time of both."""
    import types
    import cv2  # noqa: F401  (the authors' module imports it)
    for name in ('open3d', 'tqdm'):                 # imported by the module, not used by the functions compared
        if name not in sys.modules and importlib.util.find_spec(name) is None:
            sys.modules[name] = types.SimpleNamespace(tqdm=None)
    g = _authors('imlpr_gen', 'preprocess/generate_riv_images.py')
    s = SENSORS[data]
    p, refl, ring = read(data, path, nclt_intensity)
    if n_points:
        p, refl = p[:n_points], refl[:n_points]
        ring = None if ring is None else ring[:n_points]
    t0 = time.perf_counter()
    ours = riv(p, refl, ring, **s)
    t1 = time.perf_counter()
    kw = dict(image_width=W_IMG, image_height_initial=s['H0'], image_height_final=s['H0'], v_mode=s['mode'],
              fov_up_deg=s.get('fov_up', 16.0), fov_down_deg=s.get('fov_down', 16.0))
    rr = np.zeros(len(p), np.int32) if ring is None else ring
    nrm = g.compute_normals(p, k=s['k'], max_neighbor_m=s['max_nb'])
    a = g.pointCloudToImage(p, refl, rr, **kw)
    b = g.pointCloudToRangeImage(p, rr, lidar_type=data, max_range_m=s['max_range'], **kw)
    c = g.pointCloudToImage(p, nrm, rr, **kw)
    t2 = time.perf_counter()
    ref = np.stack([a, b, c], 2)
    d = np.abs(ref - ours)
    return dict(max_diff=[float(d[..., i].max()) for i in range(3)], pixels_diff=[int((d[..., i] > 1e-4).sum()) for i in range(3)],
                port_s=t1 - t0, authors_s=t2 - t1, points=len(p))


if __name__ == '__main__':
    print(check(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None))
