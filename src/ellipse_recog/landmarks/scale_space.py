"""Key points of a 3D Gaussian scale space (TLS bench, docs/spires_tls_bench.md, detector d). Investigation code; no
method uses it.

Input: a levelled cloud (z up), as for the top-view corners. Only the axes of the volume use the vertical; the
response and the types do not depend on it (up to the voxel grid).

1. Occupancy volume at ``voxel`` metres in a box: around the origin (the sensor; ``half_xy``, ``z_range``) or given
   by the caller (a tile of the terrestrial laser scanner cloud). A voxel is occupied if a point falls into it; the
   number of points is not used (the densities of the sensors differ by orders of magnitude).
2. Field: ``field = 'tsdf'``: the distance to the nearest occupied voxel, truncated at ``trunc`` (exact Euclidean
   distance; separable transform over +-trunc); ``field = 'occupancy'``: the occupancy (0 / 1).
3. Gaussian scale space at ``scales`` (sigma, metres; each level smooths the previous one), the Laplacian at every
   level, normalised by sigma^gamma (gamma = 1 for the distance, which has units of length; 2 for the occupancy).
   Response = the normalised Laplacian (distance) or minus it (occupancy): positive at surfaces in both fields.
4. Key points: maxima of the response over 3 x 3 x 3 voxels and the neighbouring levels (the first and the last
   level compare with their one neighbour: a thin pole has its strongest response at the finest level), response
   >= ``min_response``. Only surface points: the maxima of the distance in free space are dropped, because the
   truncation itself makes such maxima (a shell at ``trunc`` around every surface). At each key point the Hessian
   (central differences) and its eigenvalues e1, e2, e3, ordered by magnitude. A plane-like point
   (|e2| < ``edge_ratio`` |e1|) is rejected (it is not fixed along the plane).
5. Type (``kind``): 0 blob (|e3| >= ``edge_ratio`` |e1|, one sign: a small object, the corner of three planes),
   1 line (|e3| < ``edge_ratio`` |e1|: a pole, the edge of two planes; axis = the eigenvector of e3), 2 junction
   (|e3| >= ``edge_ratio`` |e1|, mixed signs).
6. Position: voxel centre and a quadratic fit of the response per axis (at most half a voxel); size = sigma * sqrt(3)
   (characteristic size). Radius suppression ``nms`` (stronger first), at most ``max_points``.

Selective options (round 2 of the bench; off by default): ``response = 'doh'``: the signed cube root of the
normalised determinant of the Hessian in place of the Laplacian (near zero on planes and edges, large where three
curvatures meet); ``min_scale``: no key points from levels finer than this sigma; ``nms_scale``: suppression radius
= nms_scale x sigma of the stronger point; ``max_points = None``: no cap, the threshold sets the number.

GPU (torch) when ``device`` is available; the same code runs on the processor.
"""
from __future__ import annotations

import os

import numpy as np

from ..api import Frame
from .base import Extractor, Landmarks

# Portability option, off by default (docs/jetson_runtime.md): ELLIPSE_EIGH_CPU=1 runs the eigen-decomposition of the
# 3 x 3 Hessians at the key points on the processor. The torch wheel of JetPack 6 (jp6/cu126) needs a cuSOLVER
# function that the cuSOLVER of the Jetson lacks; every other stage stays on the graphics processor.
EIGH_CPU = os.environ.get('ELLIPSE_EIGH_CPU', '0') == '1'

SCALE_DEFAULTS = dict(
    voxel=0.15,                          # metres (0.1-0.2 m asked); the object voxel
    field='tsdf',                        # 'tsdf' (truncated distance) | 'occupancy'
    trunc=1.0,                           # metres; the distance field saturates beyond
    scales=(0.3, 0.42, 0.6, 0.85, 1.2),  # sigma, metres; factor sqrt(2)
    min_response=0.3,                    # response (distance: a plane gives 0.8 at every level, a pole about 1.2)
    edge_ratio=0.25,                     # |e2| / |e1| below: plane-like, rejected; |e3| / |e1| below: line
    nms=0.5,                             # metres
    max_points=600,                      # None: no cap (the threshold alone sets the number)
    response='laplacian',                # 'laplacian' | 'doh' (determinant of the Hessian: rejects edges, plane ridges)
    min_scale=None,                      # sigma (metres): key points of finer levels are dropped; None: all levels
    nms_scale=None,                      # radius suppression of nms_scale x sigma (the stronger point's level); None: nms
    gamma=None,                          # scale normalisation sigma^gamma per derivative; None: 1 (distance), 2 (occupancy)
    half_xy=30.0,                        # box around the sensor (metres)
    z_range=(-6.0, 14.0),                # box around the sensor, levelled frame (metres)
    min_range=1.0,                       # hand-held: operator within arm's length
    max_range=28.0,                      # horizontal range of the kept key points; None: no crop
    device='cuda',
)


def _torch(device: str):
    import torch
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    return torch, torch.device(device)


def _shift_min(torch, f, axis: int, K: int):
    """min over |j| <= K of f[i + j] + j^2 along ``axis`` (squared distances in voxels; out of the box: large)."""
    big = torch.finfo(f.dtype).max / 4
    n = f.shape[axis]
    out = f.clone()
    for j in range(1, K + 1):
        if j >= n:
            break
        a = f.narrow(axis, j, n - j) + j * j           # f[i + j] for i < n - j
        b = f.narrow(axis, 0, n - j) + j * j           # f[i - j] for i >= j
        o1 = out.narrow(axis, 0, n - j)
        o1.copy_(torch.minimum(o1, a))
        o2 = out.narrow(axis, j, n - j)
        o2.copy_(torch.minimum(o2, b))
    return out.clamp_(max=big)


def truncated_distance(torch, occ, K: int):
    """Distance in voxels to the nearest occupied voxel, exact up to K, clipped at K."""
    big = float(K * K + 1)
    f = torch.where(occ, torch.zeros((), device=occ.device), torch.full((), big, device=occ.device))
    for ax in range(3):
        f = _shift_min(torch, f, ax, K)
    return torch.sqrt(f.clamp_(max=float(K * K)))


def gaussian(torch, v, sigma_vox: float):
    """Separable Gaussian, replicate padding. ``v`` is (X, Y, Z)."""
    import torch.nn.functional as F
    r = max(1, int(np.ceil(3 * sigma_vox)))
    x = torch.arange(-r, r + 1, device=v.device, dtype=v.dtype)
    k = torch.exp(-0.5 * (x / sigma_vox) ** 2)
    k = k / k.sum()
    out = v[None, None]
    for ax in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = 2 * r + 1
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - ax)] = pad[2 * (2 - ax) + 1] = r
        out = F.conv3d(F.pad(out, pad, mode='replicate'), k.view(shape))
    return out[0, 0]


def hessian_det(torch, L):
    """Determinant of the Hessian (central differences, voxel units) at every voxel."""
    import torch.nn.functional as F
    p = F.pad(L[None, None], (1, 1, 1, 1, 1, 1), mode='replicate')[0, 0]
    c = p[1:-1, 1:-1, 1:-1]
    xx = p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1] - 2 * c
    yy = p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1] - 2 * c
    zz = p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2] - 2 * c
    xy = (p[2:, 2:, 1:-1] - p[2:, :-2, 1:-1] - p[:-2, 2:, 1:-1] + p[:-2, :-2, 1:-1]) / 4
    xz = (p[2:, 1:-1, 2:] - p[2:, 1:-1, :-2] - p[:-2, 1:-1, 2:] + p[:-2, 1:-1, :-2]) / 4
    yz = (p[1:-1, 2:, 2:] - p[1:-1, 2:, :-2] - p[1:-1, :-2, 2:] + p[1:-1, :-2, :-2]) / 4
    return xx * (yy * zz - yz * yz) - xy * (xy * zz - yz * xz) + xz * (xy * yz - yy * xz)


def radius_nms_var(x: np.ndarray, score: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Greedy suppression, strongest first; each kept point suppresses within its own radius."""
    from scipy.spatial import cKDTree
    order = np.argsort(-score)
    tree = cKDTree(x[order])
    alive = np.ones(len(order), bool)
    for i in range(len(order)):
        if alive[i]:
            alive[tree.query_ball_point(x[order[i]], radius[order[i]])] = False
            alive[i] = True
    return order[alive]


def laplacian(torch, L):
    import torch.nn.functional as F
    p = F.pad(L[None, None], (1, 1, 1, 1, 1, 1), mode='replicate')[0, 0]
    c = p[1:-1, 1:-1, 1:-1]
    return (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1] + p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]
            + p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2] - 6 * c)


def hessian_at(torch, L, ijk):
    """(M, 3, 3) Hessian (voxel units) by central differences at interior voxels ``ijk`` (M, 3) long."""
    i, j, k = ijk[:, 0], ijk[:, 1], ijk[:, 2]

    def g(di, dj, dk):
        return L[i + di, j + dj, k + dk]
    c = g(0, 0, 0)
    xx = g(1, 0, 0) + g(-1, 0, 0) - 2 * c
    yy = g(0, 1, 0) + g(0, -1, 0) - 2 * c
    zz = g(0, 0, 1) + g(0, 0, -1) - 2 * c
    xy = (g(1, 1, 0) - g(1, -1, 0) - g(-1, 1, 0) + g(-1, -1, 0)) / 4
    xz = (g(1, 0, 1) - g(1, 0, -1) - g(-1, 0, 1) + g(-1, 0, -1)) / 4
    yz = (g(0, 1, 1) - g(0, 1, -1) - g(0, -1, 1) + g(0, -1, -1)) / 4
    H = torch.stack([xx, xy, xz, xy, yy, yz, xz, yz, zz], 1).view(-1, 3, 3)
    return H


class ScaleSpace(Extractor):
    kind = 'scale_space'

    def __init__(self, **params):
        unknown = set(params) - set(SCALE_DEFAULTS)
        if unknown:
            raise ValueError(f'unknown parameters {sorted(unknown)}')
        P = {**SCALE_DEFAULTS, **params}
        if P['field'] not in ('tsdf', 'occupancy'):
            raise ValueError("field must be 'tsdf' or 'occupancy'")
        if P['response'] not in ('laplacian', 'doh'):
            raise ValueError("response must be 'laplacian' or 'doh'")
        P['scales'] = tuple(map(float, P['scales']))
        P['z_range'] = tuple(map(float, P['z_range']))
        super().__init__(**P)

    def config(self) -> dict:                       # the device does not change the result
        return {k: v for k, v in super().config().items() if k != 'device'}

    def run(self, points: np.ndarray, bounds: tuple[np.ndarray, np.ndarray] | None = None):
        """Key points of a levelled cloud: positions (M, 3), response (M,), kind (M,), size (M,), axis (M, 3)
        (line axis; NaN for other types). ``bounds`` (lo, hi): the box of the volume (default: around the origin)."""
        P = self.params
        torch, dev = _torch(P['device'])
        v = P['voxel']
        p = np.asarray(points, np.float64)
        r = np.hypot(p[:, 0], p[:, 1])
        p = p[r >= P['min_range']]
        if bounds is None:
            lo = np.array([-P['half_xy'], -P['half_xy'], P['z_range'][0]])
            hi = np.array([P['half_xy'], P['half_xy'], P['z_range'][1]])
        else:
            lo, hi = map(np.asarray, bounds)
        dims = np.ceil((hi - lo) / v).astype(int)
        ijk = np.floor((p - lo) / v).astype(np.int64)
        ijk = ijk[((ijk >= 0) & (ijk < dims)).all(1)]
        empty = (np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64), np.zeros(0), np.zeros((0, 3)))
        if len(ijk) < 10:
            return empty
        with torch.no_grad():
            occ = torch.zeros(tuple(dims), dtype=torch.bool, device=dev)
            t = torch.as_tensor(ijk, device=dev)
            occ[t[:, 0], t[:, 1], t[:, 2]] = True
            if P['field'] == 'tsdf':
                K = int(np.ceil(P['trunc'] / v))
                f = truncated_distance(torch, occ, K) * v
                f = f.clamp_(max=P['trunc'])
                gamma = 1.0
            else:
                f = occ.float()
                gamma = 2.0
            if P['gamma'] is not None:
                gamma = float(P['gamma'])
            del occ
            Ls, Rs = [], []
            prev = 0.0
            L = f
            sgn = 1.0 if P['field'] == 'tsdf' else -1.0       # surfaces: minima of the distance, maxima of occupancy
            for s in P['scales']:
                inc = np.sqrt(s * s - prev * prev) / v
                L = gaussian(torch, L, inc)
                prev = s
                Ls.append(L)
                if P['response'] == 'doh':                     # signed cube root of the normalised determinant
                    d = sgn * hessian_det(torch, L) * (s ** gamma / v ** 2) ** 3
                    Rs.append(torch.sign(d) * d.abs().pow(1.0 / 3.0))
                else:
                    Rs.append(sgn * laplacian(torch, L) / v ** 2 * s ** gamma)
            import torch.nn.functional as F
            pos, kind, resp, size, axis = [], [], [], [], []
            mx = [F.max_pool3d(R[None, None], 3, 1, 1)[0, 0] for R in Rs]
            for si in range(len(Rs)):
                if P['min_scale'] and P['scales'][si] < P['min_scale'] - 1e-9:
                    continue                                   # finer levels still take part in the comparison
                R = Rs[si]
                hi_ = mx[si]
                for sj in (si - 1, si + 1):
                    if 0 <= sj < len(Rs):
                        hi_ = torch.maximum(hi_, mx[sj])
                cand = (R >= hi_) & (R >= P['min_response'])
                cand[:2], cand[-2:], cand[:, :2], cand[:, -2:], cand[:, :, :2], cand[:, :, -2:] = (False,) * 6
                idx = torch.nonzero(cand)
                if not len(idx):
                    continue
                H = hessian_at(torch, Ls[si], idx)
                if EIGH_CPU:                           # portability option (Jetson): 3 x 3 eigh on the processor
                    ev, evec = (t.to(dev) for t in torch.linalg.eigh(H.double().cpu()))
                else:
                    ev, evec = torch.linalg.eigh(H.double())
                order = torch.argsort(ev.abs(), dim=1, descending=True)
                ev = torch.gather(ev, 1, order)
                evec = torch.gather(evec, 2, order[:, None, :].expand(-1, 3, -1))
                a1 = ev[:, 0].abs().clamp_min(1e-12)
                r2, r3 = ev[:, 1].abs() / a1, ev[:, 2].abs() / a1
                ok = r2 >= P['edge_ratio']
                full = r3 >= P['edge_ratio']
                mixed = (ev.sign() != ev[:, :1].sign()).any(1)
                typ = torch.where(full, torch.where(mixed, 2, 0), 1)
                # quadratic refinement of the response per axis
                c = R[idx[:, 0], idx[:, 1], idx[:, 2]]
                off = []
                for ax in range(3):
                    e = torch.zeros(3, dtype=torch.long, device=dev)
                    e[ax] = 1
                    a = R[tuple((idx + e).T)]
                    b = R[tuple((idx - e).T)]
                    den = a - 2 * c + b
                    o = torch.where(den.abs() > 1e-12, -0.5 * (a - b) / den, torch.zeros_like(den))
                    off.append(o.clamp(-0.5, 0.5))
                off = torch.stack(off, 1)
                x = (idx.double() + 0.5 + off.double()) * v
                ok_np = ok.cpu().numpy()
                pos.append(x.cpu().numpy()[ok_np] + lo)
                kind.append(typ.cpu().numpy()[ok_np])
                resp.append(c.double().cpu().numpy()[ok_np])
                size.append(np.full(int(ok_np.sum()), P['scales'][si] * np.sqrt(3)))
                ax3 = evec[:, :, 2].cpu().numpy()[ok_np]
                ax3[typ.cpu().numpy()[ok_np] != 1] = np.nan
                axis.append(ax3)
        if not pos:
            return empty
        x, k, rr, sz, ax = map(np.concatenate, (pos, kind, resp, size, axis))
        if P['max_range'] and bounds is None:
            sel = np.hypot(x[:, 0], x[:, 1]) <= P['max_range']
            x, k, rr, sz, ax = x[sel], k[sel], rr[sel], sz[sel], ax[sel]
        if len(x):
            if P['nms_scale']:
                keep = radius_nms_var(x, np.abs(rr), P['nms_scale'] * sz / np.sqrt(3))
            else:
                from .topview_corners import radius_nms
                keep = radius_nms(x, np.abs(rr), P['nms'])
            if P['max_points']:
                keep = keep[:P['max_points']]
            x, k, rr, sz, ax = x[keep], k[keep], rr[keep], sz[keep], ax[keep]
        return x, rr, k, sz, ax

    def extract(self, frame: Frame) -> Landmarks:
        x, rr, k, sz, _ = self.run(frame.points)
        return Landmarks(x.astype(np.float32), np.abs(rr).astype(np.float32), sz.astype(np.float32), {}, self.kind)

    def landmark_set(self, points: np.ndarray, bounds=None):
        """The key points as the engine's input (``core/types.py``); ``kind`` = type (0 blob, 1 line, 2 junction)."""
        from ..core.types import LandmarkSet
        x, rr, k, sz, ax = self.run(points, bounds)
        return LandmarkSet(x, kind=k, meta=dict(kind=self.kind, response=rr, size=sz, axis=ax))


EXTRACTOR = ScaleSpace
