"""Synthetic world of the saturation study (docs/synth_saturation.md): landmarks, nested maps, map triples per block,
query sets. No GPU, no data set.

World. A Poisson point process in the plane, ``DENSITY`` landmarks per m2, generated in square tiles of ``TILE`` m: tile
(i, j) covers [i TILE, (i + 1) TILE) x [j TILE, (j + 1) TILE) and draws its points from its own generator (seed words:
world seed, i, j), so a tile is the same in every map and is never drawn from another tile's numbers. Heights (world
``HEIGHTS``, chosen by the environment variable ``SYNTH_WORLD``): 'plane' all z = 0 (SE2, part 1); 'h1' and 'h2' z
from a gamma distribution (shape k, scale theta) cut at ``zmax``: one uniform number u per landmark, drawn from the tile
generator after x and y, z = F^-1(u F(zmax)) (inverse distribution function, no rejection loop), so x and y of every
landmark are those of the plane world. ``z_spread`` > 0 draws z uniform in [-z_spread / 2, z_spread / 2] after x and y
(not run in this study).

Maps. The map of radius R (tiles) holds the tiles -R <= i, j < R, a square of 2 R TILE m centred on the origin: every
smaller map is a subset of every larger one. Landmark ids of a map: blocks of ``BLOCK`` x ``BLOCK`` tiles in row order,
inside a block the tiles in row order, inside a tile the generation order. A block is the unit of the triple build: its
ids are one contiguous range, so the map triples of the blocks, each sorted, joined in block order, are the map triples
of the whole map in the order of the stock enumeration (``core.tuples.map_tuples``: rows sorted by their sorted ids).

Map triples of a block (the rule of the design, one neighbour rule over all landmarks, no views): ``core.tuples._pool``
(each landmark with every 2 of its ``take`` nearest, neighbourhood radius, spans) on the landmarks of the block and a
halo of one tile (50 m: an anchor of an owned triple lies within 25 m of the block, its neighbours within 25 m of the
anchor), the triples whose smallest id lies in the block (owner), then ``core.triples.canonical`` as in ``map_tuples``.

Queries. Centres uniform in the smallest map so that the disc of ``QUERY_RADIUS`` lies inside it, heading uniform, z = 0.
Query landmarks: the world landmarks within the radius (horizontal) of the centre, in a fixed order (tile row, tile
column, place in the tile: the same in every map), moved into the query frame. Noise: sigma times one fixed standard
normal draw per query landmark and axis (the same draws at every level); x and y in the plane world, and in a world with
heights also z, from a third draw made after the two of x and y (so x and y move as in the plane world). Detection
probability and clutter share: arguments, 1 and 0 here.
"""
from __future__ import annotations

import math
import os

import numpy as np

DENSITY = 0.0125            # landmarks per m2 (one per 80 m2; 393 expected within 100 m)
TILE = 50.0                 # m
BLOCK = 32                  # tiles per edge of a build block (1.6 km)
SEED_WORLD = 20261211       # the mapped world
SEED_CONTROL = 20261212     # the independent world of the control queries
SEED_POSE, SEED_POSE_CONTROL = 101, 102
SEED_NOISE, SEED_NOISE_CONTROL = 201, 202
R_LIST = (9, 13, 19, 28, 42, 61, 90, 132, 194, 285, 418, 613, 900)   # map radii in tiles (about 3 per decade)
QUERY_RADIUS = 100.0
N_QUERIES = 500
SHIFT = 1 << 20             # tile index offset: the seed words are non-negative
CELL_BITS, CELL_OFF = 12, 2048
# landmark heights per world: None (all z = 0) or (shape k, scale theta in m, cut zmax in m) of the cut gamma distribution
HEIGHTS = {'plane': None, 'h1': (2.0, 1.0, 10.0), 'h2': (2.0, 2.0, 10.0)}
WORLD = os.environ.get('SYNTH_WORLD', 'plane')
if WORLD not in HEIGHTS:
    raise ValueError(f'SYNTH_WORLD must be one of {sorted(HEIGHTS)}')
HEIGHT = HEIGHTS[WORLD]


def tile_rng(seed: int, i: int, j: int) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(i) + SHIFT, int(j) + SHIFT])


def height_ppf(u: np.ndarray, height) -> np.ndarray:
    """z = F^-1(u F(zmax)) of the gamma distribution (shape k, scale theta) cut at zmax; u uniform in [0, 1)."""
    from scipy.special import gammainc, gammaincinv
    k, theta, zmax = height
    return theta * gammaincinv(k, np.asarray(u, np.float64) * gammainc(k, zmax / theta))


def tile_points(seed: int, i: int, j: int, z_spread: float = 0.0, density: float = DENSITY,
                tile: float = TILE, height=None) -> np.ndarray:
    """Landmarks of tile (i, j), (n, 3) float64. ``height``: (k, theta, zmax) of the cut gamma heights (drawn after x
    and y), or None."""
    rng = tile_rng(seed, i, j)
    n = int(rng.poisson(density * tile * tile))
    xy = rng.uniform(0.0, tile, (n, 2)) + np.array([i * tile, j * tile])
    if height is not None:
        z = height_ppf(rng.random(n), height)
    else:
        z = rng.uniform(-0.5 * z_spread, 0.5 * z_spread, n) if z_spread > 0 else np.zeros(n)
    return np.c_[xy, z]


def tile_count(seed: int, i: int, j: int, density: float = DENSITY, tile: float = TILE) -> int:
    return int(tile_rng(seed, i, j).poisson(density * tile * tile))


def tile_counts(seed: int, R: int, rows=None) -> np.ndarray:
    """Counts of the tiles of the map of radius R, (2R, 2R) indexed [j + R, i + R]; ``rows``: only these j + R."""
    rows = range(2 * R) if rows is None else rows
    out = np.zeros((2 * R, 2 * R), np.int64)
    for jr in rows:
        for ir in range(2 * R):
            out[jr, ir] = tile_count(seed, ir - R, jr - R)
    return out


def area_km2(R: int) -> float:
    return (2 * R * TILE) ** 2 / 1e6


class MapLayout:
    """Ids of the map of radius R: tile and block starts in the order of the module text. ``counts``: (2R, 2R) tile
    counts of this map (or of a larger map, centred; the centre is cut out)."""

    def __init__(self, R: int, counts: np.ndarray, seed: int = SEED_WORLD, block: int = BLOCK, height=None):
        self.R, self.seed, self.B = int(R), int(seed), int(block)
        self.height = None if height is None else tuple(float(v) for v in height)
        n = 2 * self.R
        c0 = (len(counts) - n) // 2
        self.counts = np.ascontiguousarray(counts[c0:c0 + n, c0:c0 + n], np.int64)
        self.nb = -(-n // self.B)
        jr, ir = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
        key = ((jr // self.B) * self.nb + ir // self.B) * (self.B * self.B) + (jr % self.B) * self.B + ir % self.B
        order = np.argsort(key.ravel(), kind='stable')
        cnt = self.counts.ravel()[order]
        start = np.r_[0, np.cumsum(cnt)[:-1]]
        self.tile_off = np.empty(n * n, np.int64)
        self.tile_off[order] = start
        self.tile_off = self.tile_off.reshape(n, n)
        self.N = int(self.counts.sum())
        self.block_n = np.zeros((self.nb, self.nb), np.int64)
        np.add.at(self.block_n, (jr // self.B, ir // self.B), self.counts)
        self.block_off = np.r_[0, np.cumsum(self.block_n.ravel())[:-1]].reshape(self.nb, self.nb)

    def blocks(self):
        """(bj, bi) in id order."""
        return [(bj, bi) for bj in range(self.nb) for bi in range(self.nb)]

    def block_range(self, bj: int, bi: int):
        """Tile index ranges (j0, j1, i0, i1) of a block, map tile indices (-R ... R - 1), end exclusive."""
        n = 2 * self.R
        return (bj * self.B - self.R, min((bj + 1) * self.B, n) - self.R,
                bi * self.B - self.R, min((bi + 1) * self.B, n) - self.R)

    def task(self, bj: int, bi: int, z_spread: float = 0.0) -> dict:
        """Everything a worker needs for one block (small arrays only)."""
        j0, j1, i0, i1 = self.block_range(bj, bi)
        R = self.R
        hj0, hj1, hi0, hi1 = max(j0 - 1, -R), min(j1 + 1, R), max(i0 - 1, -R), min(i1 + 1, R)
        return dict(seed=self.seed, z_spread=float(z_spread), height=self.height,
                    tiles=[(j, i) for j in range(hj0, hj1) for i in range(hi0, hi1)],
                    off=[int(self.tile_off[j + R, i + R]) for j in range(hj0, hj1) for i in range(hi0, hi1)],
                    lo=int(self.block_off[bj, bi]), hi=int(self.block_off[bj, bi] + self.block_n[bj, bi]),
                    own=(j0, j1, i0, i1), block=(bj, bi))


def block_points(task: dict, own_only: bool = False):
    """Landmarks of the block and its halo in id order: (positions (n, 3), ids (n,)); ``own_only``: the block only."""
    xs, ids = [], []
    j0, j1, i0, i1 = task['own']
    for (j, i), off in zip(task['tiles'], task['off']):
        if own_only and not (j0 <= j < j1 and i0 <= i < i1):
            continue
        p = tile_points(task['seed'], i, j, task['z_spread'], height=task.get('height'))
        xs.append(p)
        ids.append(off + np.arange(len(p), dtype=np.int64))
    x = np.concatenate(xs) if xs else np.zeros((0, 3))
    g = np.concatenate(ids) if ids else np.zeros(0, np.int64)
    o = np.argsort(g, kind='stable')
    return x[o], g[o]


def block_triples(task: dict, ecfg):
    """Map triples owned by the block (canonical order, global ids, int64), their descriptors (float64), in the order of
    the stock enumeration; also the block's own landmark count."""
    from ellipse_recog.core.triples import canonical
    from ellipse_recog.core.tuples import _pool, _take, descriptor, spatial_config
    x, g = block_points(task)
    desc, scfg, take = descriptor(ecfg), spatial_config(ecfg), _take(ecfg)
    if len(x) < desc.points:
        return np.zeros((0, 3), np.int64), np.zeros((0, 5))
    local = _pool(x, desc, scfg, take)                   # sorted unique local triples (local order = id order)
    if not len(local):
        return np.zeros((0, 3), np.int64), np.zeros((0, 5))
    gl = g[local]
    own = (gl[:, 0] >= task['lo']) & (gl[:, 0] < task['hi'])
    local, gl = local[own], gl[own]
    h, order, valid = canonical(x[local])
    return np.take_along_axis(gl, order, axis=1)[valid], h[valid]


def cell_keys(h: np.ndarray, cell: float) -> np.ndarray:
    """Packed key of the selection cell of every descriptor (the cells of ``core.tuples.cell_occupancy``: floor(h / cell)
    per dimension in float64)."""
    k = np.floor(np.asarray(h, np.float64) / cell).astype(np.int64) + CELL_OFF
    if len(k) and (k.min() < 0 or k.max() >= 1 << CELL_BITS):
        raise ValueError('selection cell index outside the packed range')
    key = np.zeros(len(k), np.int64)
    for d in range(k.shape[1]):
        key = (key << CELL_BITS) | k[:, d]
    return key


# ---- queries ----------------------------------------------------------------------------------------------------------
def rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def disc_points(seed: int, c: np.ndarray, radius: float = QUERY_RADIUS, z_spread: float = 0.0,
                height=None) -> np.ndarray:
    """World landmarks within ``radius`` (horizontal) of c, in the fixed order (tile row, tile column, place in tile)."""
    j0, j1 = math.floor((c[1] - radius) / TILE), math.floor((c[1] + radius) / TILE)
    i0, i1 = math.floor((c[0] - radius) / TILE), math.floor((c[0] + radius) / TILE)
    out = []
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            p = tile_points(seed, i, j, z_spread, height=height)
            out.append(p[np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) <= radius])
    return np.concatenate(out)


def make_queries(world_seed: int, pose_seed: int, noise_seed: int, n: int = N_QUERIES, R0: int = R_LIST[0],
                 radius: float = QUERY_RADIUS, p_detect: float = 1.0, clutter: float = 0.0,
                 z_spread: float = 0.0, height=None) -> dict:
    """Query set: centres (n, 2), headings (n,), per query the true landmarks in the query frame (noise-free) and one
    standard normal draw per landmark and axis (x, y; with ``height`` also z, a third draw after those of x and y),
    joined with offsets. ``p_detect``: each landmark is seen with this probability (fixed draw); ``clutter``: that share
    of the seen count is added as uniform points in the disc (marked in ``clut``). The map holds the true positions."""
    rng = np.random.default_rng(pose_seed)
    half = R0 * TILE - radius
    cen = rng.uniform(-half, half, (n, 2))
    yaw = rng.uniform(-math.pi, math.pi, n)
    xs, es, cl, off = [], [], [], [0]
    for k in range(n):
        c3 = np.array([cen[k, 0], cen[k, 1], 0.0])
        p = disc_points(world_seed, cen[k], radius, z_spread, height)
        r = np.random.default_rng([int(noise_seed), k])
        if p_detect < 1.0:
            p = p[r.random(len(p)) < p_detect]
        q = (p - c3) @ rotz(yaw[k])                      # R^T (p - c), rows
        clut = np.zeros(len(q), bool)
        m = int(round(clutter * len(q)))
        if m:
            a, rr = r.uniform(0, 2 * math.pi, m), radius * np.sqrt(r.uniform(0, 1, m))
            q = np.r_[q, np.c_[rr * np.cos(a), rr * np.sin(a), np.zeros(m)]]
            clut = np.r_[clut, np.ones(m, bool)]
        e = r.standard_normal((len(q), 2))
        if height is not None:                           # z noise: a third draw after those of x and y
            e = np.c_[e, r.standard_normal(len(q))]
        xs.append(q)
        es.append(e)
        cl.append(clut)
        off.append(off[-1] + len(q))
    return dict(centre=cen, yaw=yaw, x=np.concatenate(xs), e=np.concatenate(es), clut=np.concatenate(cl),
                off=np.array(off, np.int64), world_seed=world_seed, pose_seed=pose_seed, noise_seed=noise_seed,
                radius=radius, p_detect=p_detect, clutter=clutter)


def query_landmarks(Q: dict, k: int, sigma: float) -> np.ndarray:
    """Landmarks of query k at noise sigma: x and y (and z when the set holds a z draw: worlds with heights) moved by
    sigma times the fixed draw; z unchanged in the plane world."""
    a, b = Q['off'][k], Q['off'][k + 1]
    x = np.array(Q['x'][a:b], np.float64)
    e = Q['e'][a:b]
    x[:, :e.shape[1]] += float(sigma) * e
    return x


def truth(Q: dict, k: int) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rotz(float(Q['yaw'][k]))
    T[:2, 3] = Q['centre'][k]
    return T
