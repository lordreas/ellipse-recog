"""Options and key layout of the upright-free vote bins (docs/scale_vote3d.md), without torch or CuPy.

Moved unchanged out of ``gpu/vote3d.py`` (2026-11-20) so that the CPU engine (``cpu/engine.py``, docs/scale_cpu3d.md)
reads the same options and builds the same 32 layout numbers without importing the GPU stack; ``gpu/vote3d.py``
imports everything from here.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass, fields

import numpy as np

PL_SCALE = float(1 << 20)                          # fixed point of the lattice weights
NB_TOP = 1024                                      # top bins whose neighbour sums are read ('nbsum'), default


@dataclass(frozen=True)
class V3Options:
    bins: str = 'xyyaw'
    border: str = 'shift2'
    vote_z: float = 0.0
    rot_step_deg: float = 10.0
    rot_gate_deg: float = 0.0
    rot_frame: str = 'map'
    nb_top: int = 0
    margin_m: float = 1000.0
    rotate_seed: int | None = None
    rotate_tilt_deg: float | None = None
    decision6: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def parse_options(d: dict) -> V3Options:
    known = {f.name for f in fields(V3Options)}
    unknown = set(d) - known
    if unknown:
        raise ValueError(f'unknown vote3d parameters {sorted(unknown)}')
    o = V3Options(**d)
    if o.bins not in ('xyyaw', 'quat', 'perm'):
        raise ValueError("vote3d.bins must be 'xyyaw', 'quat' or 'perm'")
    if o.border not in ('shift2', 'nbsum'):
        raise ValueError("vote3d.border must be 'shift2' or 'nbsum'")
    if o.border == 'nbsum' and o.bins != 'quat':
        raise ValueError("vote3d.border = 'nbsum' is for bins = 'quat'")
    if o.rot_frame not in ('map', 'query'):
        raise ValueError("vote3d.rot_frame must be 'map' or 'query'")
    if o.vote_z and o.bins == 'xyyaw':
        raise ValueError('vote3d.vote_z needs bins quat or perm')
    if not 0 < o.rot_step_deg <= 90:
        raise ValueError('vote3d.rot_step_deg must lie in (0, 90]')
    return o


# ---- layout of the bin keys ----------------------------------------------------------------------------------------
def rot_cells(rot_step_deg: float) -> int:
    """Cells per face axis of the quaternion cube: the centre cell of a face is rot_step_deg wide."""
    return max(1, int(round(180.0 / float(rot_step_deg))))


def lattice_dim(opt: V3Options) -> int:
    return 2 + (1 if opt.vote_z > 0 else 0) + 4


def lattice_alpha(d: int) -> float:
    """Scale of the elevation (orthonormal basis of the hyperplane times alpha) so that the lattice has one vertex per
    unit volume of the input space (bin units): the scaled A*_d lattice ((d+1) A*_d, determinant (d+1)^(d - 1/2))."""
    return float((d + 1) ** ((d - 0.5) / d))


def layout_array(xm: np.ndarray, vote: dict, opt: V3Options) -> tuple[np.ndarray, dict, np.ndarray, bool]:
    """Fields of the bin keys for a map: translation fields over the map box plus ``margin_m`` in x, y and 200 m in z
    (a candidate's t lies within the query range, 100 m, of a map object), rotation fields of the cube. 62 bits (bit 62
    is the grid, bit 63 the sign). Beyond 62 bits the x and y fields are cut and wrap (places one period apart share
    bins; see the doc). Returns (the 32 layout numbers (float64), bits, origin, wraps); see vote3d.cu for the slots."""
    xm = np.asarray(xm, np.float64)
    margin = np.array([opt.margin_m, opt.margin_m, min(opt.margin_m, 200.0)])
    lo, hi = xm.min(0) - margin, xm.max(0) + margin
    cell = float(vote['cell'])
    bx = int(math.ceil((hi[0] - lo[0]) / cell) + 2).bit_length()
    by = int(math.ceil((hi[1] - lo[1]) / cell) + 2).bit_length()
    bz = int(math.ceil((hi[2] - lo[2]) / opt.vote_z) + 2).bit_length() if opt.vote_z > 0 else 0
    n = rot_cells(opt.rot_step_deg)
    rb = int(n).bit_length()                                   # n + 1 values (the shifted grid)
    wraps = False
    while bx + by + bz + 2 + 3 * rb > 62:
        wraps = True
        if bx >= by:
            bx -= 1
        else:
            by -= 1
    if wraps and opt.bins == 'quat':
        warnings.warn(f'vote3d: the bin key fields wrap (x {bx} bits, y {by} bits at {cell} m)')
    ny = int(round(2 * math.pi / math.radians(vote['yaw_step_deg'])))
    lay = np.zeros(32, np.float64)
    lay[0:3] = lo
    lay[3], lay[4] = cell, opt.vote_z
    lay[5:9] = bx, by, bz, rb
    lay[9] = n
    lay[10] = math.radians(opt.rot_step_deg)
    lay[11] = {'xyyaw': 0, 'quat': 1, 'perm': 2}[opt.bins]
    lay[12], lay[13] = 2 * math.pi / ny, ny
    d = lattice_dim(opt)
    lay[14] = lattice_alpha(d)
    lay[15] = 2.0 * math.sin(math.radians(opt.rot_step_deg) / 4.0)   # chord of the quaternions of rot_step
    lay[16:25] = np.eye(3).ravel()
    lay[25] = d
    bits = dict(bx=bx, by=by, bz=bz, rb=rb, n=n, total=bx + by + bz + 2 + 3 * rb)
    return lay, bits, lo, wraps


# ---- rotation test ---------------------------------------------------------------------------------------------------
def query_rotation(seed: int, uid: str) -> np.ndarray:
    """The rotation of the rotation test for one query: uniform in SO(3), from the seed and the frame id (the same
    rotation for a query in every run, independent of the order of the queries)."""
    import hashlib
    from scipy.spatial.transform import Rotation
    k = int.from_bytes(hashlib.sha1(str(uid).encode()).digest()[:8], 'little')
    return Rotation.random(random_state=np.random.default_rng([int(seed), k])).as_matrix()


def cube_cell_volumes(n: int, warp: bool = True, order: int = 6) -> np.ndarray:
    """Share of SO(3) (Haar measure) in each cell of one face of the quaternion cube with n cells per axis, (n, n, n),
    by Gauss-Legendre quadrature (the four faces are congruent). The density of the gnomonic chart u (the three other
    components divided by the largest) is (1 + |u|^2)^-2; with the tangent warp u = tan(pi s / 4) it is multiplied by
    prod (pi / 4)(1 + u_k^2). Largest / smallest share: 2.11 with the warp at n = 18, 13.2 without."""
    x, w = np.polynomial.legendre.leggauss(order)
    e = np.linspace(-1.0, 1.0, n + 1)
    a, b = e[:-1], e[1:]
    s = (a + b)[:, None] / 2 + (b - a)[:, None] / 2 * x[None, :]          # (n, order) nodes per axis
    wt = (b - a)[:, None] / 2 * w[None, :]
    u, du = (np.tan(np.pi * s / 4), np.pi / 4 * (1 + np.tan(np.pi * s / 4) ** 2)) if warp else (s, np.ones_like(s))
    u2 = u ** 2
    U = u2[:, None, None, :, None, None] + u2[None, :, None, None, :, None] + u2[None, None, :, None, None, :]
    J = du[:, None, None, :, None, None] * du[None, :, None, None, :, None] * du[None, None, :, None, None, :]
    W = wt[:, None, None, :, None, None] * wt[None, :, None, None, :, None] * wt[None, None, :, None, None, :]
    v = (J / (1 + U) ** 2 * W).sum(axis=(3, 4, 5))
    return v / (4 * v.sum())
