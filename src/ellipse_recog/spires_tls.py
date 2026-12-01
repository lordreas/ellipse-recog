"""Terrestrial laser scanner (TLS) clouds of Oxford Spires for the TLS bench (docs/spires_tls_bench.md).

Files (Hugging Face ``ori-drs/oxford_spires_dataset``, licence CC BY-NC-SA 4.0):
``ground_truth_map/<site>/merged-cloud(s)-1cm*.pcd``, binary PCD with float32 x, y, z in the site frame (the frame
of the ground-truth trajectories; z up: the scanner, a Leica RTC360, levels itself). The files hold 64-122 million
points (1 cm spacing). Nothing here reads a trajectory.

- :func:`thin_file`: the file read in chunks through a memory map and thinned to voxel centroids (bounded memory).
- :func:`tiles`: the thinned cloud cut into square tiles (core plus margin) for the detectors. A detector sees one
  tile; the bench keeps the landmarks inside the core, so that every place of the site has one tile.
- :func:`viewpoints` and :func:`virtual_scan`: the TLS cloud cut to what a hand-held scanner would see at a position
  (for detectors that need a viewpoint: a ground below the sensor, a range-dependent link). The registration
  reports hold no station positions, so the positions come from the cloud: a regular grid, every floor of a column
  (a flat surface with free space above it), 1.2 m above it.
- :func:`covered`: TLS points above a position (the indoor label of the evaluation).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .spires import spires_root

SITES = {
    'christ-church': 'merged-cloud-1cm.pcd',
    'keble-college': 'merged-cloud-1cm.pcd',
    'observatory-quarter': 'merged-clouds-1cm-no-colour.pcd',
}
_TYPES = {('F', 4): '<f4', ('F', 8): '<f8', ('U', 1): 'u1', ('U', 2): '<u2', ('U', 4): '<u4', ('I', 4): '<i4'}


def tls_path(site: str) -> Path:
    return spires_root() / 'ground_truth_map' / site / SITES[site]


def pcd_layout(path: Path) -> tuple[np.dtype, int, int]:
    """Record type, number of points and byte offset of the data of a binary PCD file."""
    with open(path, 'rb') as f:
        head = f.read(4096)
    end = head.index(b'DATA ')
    end = head.index(b'\n', end) + 1
    h = {ln.split()[0]: ln.split()[1:] for ln in head[:end].decode().splitlines() if ln and not ln.startswith('#')}
    if h['DATA'] != ['binary']:
        raise ValueError(f'{path}: DATA {h["DATA"]} (only binary is read)')
    fields = []
    for i, (name, size, typ, cnt) in enumerate(zip(h['FIELDS'], h['SIZE'], h['TYPE'], h['COUNT'])):
        size, cnt = int(size), int(cnt)
        if name == '_':
            fields.append((f'_pad{i}', f'V{size * cnt}'))
        else:
            fields.append((name, _TYPES[(typ, size)]) if cnt == 1 else (name, _TYPES[(typ, size)], (cnt,)))
    return np.dtype(fields), int(h['POINTS'][0]), end


def thin_file(path: Path, voxel: float = 0.05, chunk: int = 16_000_000, log=print) -> tuple[np.ndarray, np.ndarray]:
    """Voxel centroids (M, 3) float32 and point counts (M,) of a TLS file, read in chunks of ``chunk`` points."""
    dt, n, off = pcd_layout(path)
    mm = np.memmap(path, dtype=dt, mode='r', offset=off, shape=(n,))
    off_k = 1 << 20                                         # +-52 km at 5 cm: 21 bits per axis
    keys, sums, cnts = [], [], []
    for s in range(0, n, chunk):
        a = mm[s:s + chunk]
        p = np.stack([a['x'], a['y'], a['z']], 1).astype(np.float64)
        p = p[np.isfinite(p).all(1)]
        k = np.floor(p / voxel).astype(np.int64) + off_k
        lin = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
        u, inv = np.unique(lin, return_inverse=True)
        keys.append(u)
        sums.append(np.stack([np.bincount(inv, p[:, i], minlength=len(u)) for i in range(3)], 1))
        cnts.append(np.bincount(inv, minlength=len(u)))
        log(f'  {min(s + chunk, n) / 1e6:.0f} / {n / 1e6:.0f} M points, {sum(map(len, keys)) / 1e6:.1f} M partial voxels')
    u, inv = np.unique(np.concatenate(keys), return_inverse=True)
    s3 = np.concatenate(sums)
    c = np.bincount(inv, np.concatenate(cnts), minlength=len(u))
    xyz = np.stack([np.bincount(inv, s3[:, i], minlength=len(u)) for i in range(3)], 1) / c[:, None]
    return xyz.astype(np.float32), c.astype(np.uint32)


def voxel_thin(p: np.ndarray, voxel: float) -> np.ndarray:
    """Voxel centroids of an (N, 3) array."""
    k = np.floor(p / voxel).astype(np.int64)
    k -= k.min(0)
    d = k.max(0) + 1
    lin = (k[:, 0] * d[1] + k[:, 1]) * d[2] + k[:, 2]
    _, inv, c = np.unique(lin, return_inverse=True, return_counts=True)
    out = np.stack([np.bincount(inv, p[:, i], minlength=len(c)) for i in range(3)], 1)
    return out / c[:, None]


def tiles(p: np.ndarray, core: float = 20.0, margin: float = 6.0):
    """Square tiles of a site cloud: yields (centre (2,), point indices within core + margin, mask of the points
    inside the core). ``margin`` must not exceed ``core``."""
    assert margin <= core
    c = np.floor(p[:, :2] / core).astype(np.int64)
    c -= c.min(0) - 1
    w = int(c[:, 1].max()) + 2
    lin = c[:, 0] * w + c[:, 1]
    order = np.argsort(lin, kind='stable')
    ls = lin[order]
    occupied = np.unique(ls)
    o0 = np.floor(p[:, :2].min(0) / core) * core - core     # origin of cell (0, 0) (shifted by one cell above)
    for cell in occupied:
        i, j = divmod(int(cell), w)
        lo = o0 + np.array([i, j]) * core
        idx = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                nb = (i + di) * w + (j + dj)
                a, b = np.searchsorted(ls, [nb, nb + 1])
                if b > a:
                    idx.append(order[a:b])
        idx = np.concatenate(idx)
        q = p[idx, :2]
        sel = ((q >= lo - margin) & (q < lo + core + margin)).all(1)
        idx = idx[sel]
        inner = ((p[idx, :2] >= lo) & (p[idx, :2] < lo + core)).all(1)
        yield lo + core / 2, idx, inner


def viewpoints(p: np.ndarray, step: float = 6.0, height: float = 1.2, radius: float = 0.5, min_gap: float = 2.2,
               flat: float = 0.05, min_points: int = 20) -> np.ndarray:
    """Positions (K, 3) where a hand-held scanner could be: on an xy grid of ``step``, every floor of the column of
    radius ``radius`` (a point with no point within ``min_gap`` above it, whose neighbours within 0.15 m below it are
    at least ``min_points`` with a height spread below ``flat`` and cover the disc: horizontal spread of at least
    0.4 x ``radius`` on both axes, which rejects most wall tops), ``height`` above the floor."""
    from scipy.spatial import cKDTree
    lo, hi = p[:, :2].min(0), p[:, :2].max(0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], step) + step / 2, np.arange(lo[1], hi[1], step) + step / 2)
    g = np.c_[gx.ravel(), gy.ravel()]
    tree = cKDTree(p[:, :2])
    out = []
    for xy, nb in zip(g, tree.query_ball_point(g, radius)):
        if len(nb) < min_points:
            continue
        nb = np.asarray(nb)
        nb = nb[np.argsort(p[nb, 2])]
        z = p[nb, 2]
        gap = np.r_[np.diff(z), np.inf]
        for k in np.flatnonzero(gap >= min_gap):
            sel = (z <= z[k]) & (z >= z[k] - 0.15)
            if sel.sum() < min_points or z[sel].std() >= flat:
                continue
            if (p[nb[sel], :2].std(0) >= 0.4 * radius).all():
                out.append([xy[0], xy[1], z[k] + height])
    return np.asarray(out, np.float64).reshape(-1, 3)


def virtual_scan(p: np.ndarray, tree, eye: np.ndarray, max_range: float = 60.0, min_range: float = 0.5,
                 rows: int = 64, el_deg: tuple[float, float] = (-52.1, 52.1), az_step_deg: float = 0.3) -> np.ndarray:
    """What a level scanner with the beam pattern of the Hesai QT64 (64 rows over 104 deg, ``az_step_deg``) would see
    at ``eye``: the nearest TLS point of every beam cell. Points (N, 3) relative to ``eye`` (site axes, z up)."""
    idx = tree.query_ball_point(eye, max_range)
    if not len(idx):
        return np.zeros((0, 3))
    d = p[np.asarray(idx)] - eye
    r = np.linalg.norm(d, axis=1)
    ok = r > min_range
    d, r = d[ok], r[ok]
    el = np.degrees(np.arcsin(np.clip(d[:, 2] / r, -1, 1)))
    row = np.floor((el - el_deg[0]) / (el_deg[1] - el_deg[0]) * rows).astype(np.int64)
    ncol = int(round(360 / az_step_deg))
    col = np.minimum(((np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * ncol).astype(np.int64), ncol - 1)
    ok = (row >= 0) & (row < rows)
    d, r, cell = d[ok], r[ok], row[ok] * ncol + col[ok]
    order = np.lexsort((r, cell))
    first = order[np.r_[True, cell[order][1:] != cell[order][:-1]]]
    return d[first]


def virtual_scan_torch(P, eye: np.ndarray, max_range: float = 60.0, min_range: float = 0.5, rows: int = 64,
                       el_deg: tuple[float, float] = (-52.1, 52.1), az_step_deg: float = 0.3, cells: bool = False):
    """:func:`virtual_scan` on the graphics processor: ``P`` is the whole site cloud as an (N, 3) float32 tensor.
    The nearest point of every beam cell wins (range image with the QT64 pattern: one point per beam and azimuth
    step, which is also the density of a QT64 scan). Points (M, 3) relative to ``eye`` (site axes)."""
    import torch
    e = torch.as_tensor(np.asarray(eye, np.float32), device=P.device)
    d = P - e
    r = torch.linalg.vector_norm(d, dim=1)
    idx = torch.nonzero((r > min_range) & (r < max_range)).squeeze(1)
    d, r = d[idx], r[idx]
    el = torch.rad2deg(torch.asin(torch.clamp(d[:, 2] / r, -1, 1)))
    row = torch.floor((el - el_deg[0]) / (el_deg[1] - el_deg[0]) * rows).long()
    ncol = int(round(360 / az_step_deg))
    col = torch.clamp(((torch.atan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * ncol).long(), max=ncol - 1)
    ok = (row >= 0) & (row < rows)
    d, r, cell = d[ok], r[ok], (row * ncol + col)[ok]
    # nearest per cell: the bits of a positive float32 keep its order; the low 32 bits carry the point index
    key = (r.view(torch.int32).long() << 32) | torch.arange(len(r), device=P.device)
    best = torch.full((rows * ncol,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=P.device)
    best.scatter_reduce_(0, cell, key, reduce='amin')
    best = best[best != torch.iinfo(torch.int64).max]
    sel = best & 0xFFFFFFFF
    if cells:                                    # also the beam row and the azimuth column of every point
        return (d[sel].double().cpu().numpy(), row[ok][sel].cpu().numpy(), col[ok][sel].cpu().numpy())
    return d[sel].double().cpu().numpy()


def virtual_submap(P, eye: np.ndarray, n: int = 5, length: float = 1.0, **kw) -> np.ndarray:
    """A virtual 1 s submap: virtual scans at ``n`` positions on a line of ``length`` metres along the site x axis
    that ends at ``eye`` (a walk of about 1 m in 1 s), joined in the frame of ``eye`` (the last position)."""
    out = []
    for t in np.linspace(-length, 0.0, n):
        off = np.array([t, 0.0, 0.0])
        out.append(virtual_scan_torch(P, np.asarray(eye) + off, **kw) + off)
    return np.concatenate(out)


def covered(tree2d, z: np.ndarray, pos: np.ndarray, radius: float = 0.75, above: tuple[float, float] = (1.0, 30.0),
            min_points: int = 20) -> np.ndarray:
    """(K,) bool: at least ``min_points`` TLS points in the vertical cylinder of ``radius`` from ``above[0]`` to
    ``above[1]`` metres over each position (a ceiling, an arch or a tree crown)."""
    out = np.zeros(len(pos), bool)
    for i, nb in enumerate(tree2d.query_ball_point(pos[:, :2], radius)):
        dz = z[nb] - pos[i, 2]
        out[i] = int(((dz >= above[0]) & (dz <= above[1])).sum()) >= min_points
    return out
