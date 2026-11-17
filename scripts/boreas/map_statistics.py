"""Statistics of the frozen triple maps (freeway and Glen Shields) for docs/scale_plan.md (2026-11-17). CPU only.

1. Objects: in how many keyframes a map object was seen, where it is, how many tuples hold a rarely seen object.
2. Descriptors: how concentrated the map triples are in the lookup cells (cell = 2 x hash_radius), as the share
   of the expected candidates (sum over cells of n^2) that the most crowded cells give.
Reads the landmark map and the engine cache of earlier runs.
  env -u PYTHONPATH uv run python scripts/boreas/map_statistics.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from ellipse_recog.boreas.paths import work_root  # noqa: E402
from ellipse_recog.landmarks.map import LandmarkMap  # noqa: E402

W = str(work_root()) + '/'
MAPS = (('freeway', 'freeway-ours-681279b46ff1-97af4139.npz'), ('outbound', 'ours-681279b46ff1-97af4139.npz'))

# ---- 1. objects ----
for split, cache in MAPS:
    lm = LandmarkMap.load(W + f'maps/{split}/ours-681279b46ff1/landmarks.npz')
    n = len(lm)
    K = len(lm.keyframes)
    print(f'== {split}: {n} objects, {K} keyframes, observations {len(lm.obs_kf)}, dropped observations '
          f'{(lm.obs_owner < 0).mean() * 100:.1f}%')
    q = np.quantile(lm.n_obs, [.1, .25, .5, .75, .9, .99])
    print('  keyframes per object, quantiles 10/25/50/75/90/99:', q)
    for k in (2, 3, 5, 10, 20):
        print(f'  objects seen in at most {k} keyframes: {(lm.n_obs <= k).mean() * 100:.1f}%')
    ok = lm.obs_owner >= 0
    per_view = np.bincount(lm.obs_kf[ok], minlength=K)
    print('  merged objects per view, median / p90:', np.median(per_view), np.quantile(per_view, .9))
    # distance of every object to the map drive (keyframe positions), horizontal
    kxy = lm.keyframes[:, :2, 3]
    d, _ = cKDTree(kxy).query(lm.xyz[:, :2])
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 70), (70, 1e9)):
        s = (d >= lo) & (d < hi)
        print(f'  {lo:>3}-{hi:<5.0f} m from the drive: {s.mean() * 100:5.1f}% of objects, median keyframes per object '
              f'{np.median(lm.n_obs[s]) if s.any() else 0:.0f}, seen <= 3: {(lm.n_obs[s] <= 3).mean() * 100 if s.any() else 0:.0f}%')
    # nearest-neighbour spacing of the map objects
    dn, _ = cKDTree(lm.xyz).query(lm.xyz, k=2)
    print('  nearest other object, quantiles 10/50/90 (m):', np.quantile(dn[:, 1], [.1, .5, .9]).round(2))
    # objects along the route: per metre of drive
    seg = np.linalg.norm(np.diff(lm.keyframes[:, :3, 3], axis=0), axis=1).sum()
    print(f'  drive length {seg / 1000:.1f} km, objects per metre {n / seg:.1f}')
    z = np.load(W + 'demos/boreas/engine/' + cache)
    print('  cache arrays:', {k: z[k].shape for k in z.files if z[k].ndim})
    name = [k for k in z.files if 'tuple' in k and z[k].ndim == 2][0]
    t = z[name]
    print(f'  tuples {len(t)}, per object {len(t) / n:.1f}')
    m = lm.n_obs[t].min(1)
    for k in (3, 5, 10, 20):
        print(f'  tuples whose rarest object is seen in fewer than {k} keyframes: {(m < k).mean() * 100:.1f}%')
    near = d[t].min(1)
    print(f'  tuples with an object within 10 m of the drive: {(near < 10).mean() * 100:.1f}%')

# ---- 2. descriptors ----
for split, cache in MAPS:
    h = np.load(W + 'demos/boreas/engine/' + cache)['hashes'].astype(np.float32)
    c = 1.6                                       # lookup cell = 2 x hash_radius
    k = np.floor((h - h.min(0)) / c).astype(np.int64)
    w = k.max(0) + 1
    key = np.zeros(len(k), np.int64)
    for j in range(k.shape[1]):
        key = key * w[j] + k[:, j]
    _, inv, n = np.unique(key, return_inverse=True, return_counts=True)
    T = len(h)
    mass = (n.astype(np.float64) ** 2)
    order = np.argsort(-n)
    cum_t, cum_m = np.cumsum(n[order]) / T, np.cumsum(mass[order]) / mass.sum()
    print(f'== {split}: {T} triples in {len(n)} occupied cells; mean occupancy seen by a tuple {mass.sum() / T:.0f}, '
          f'median cell occupancy seen by a tuple {np.median(n[inv]):.0f}, largest cell {n.max()}')
    for f in (0.01, 0.05, 0.10, 0.20, 0.30, 0.50):
        i = np.searchsorted(cum_t, f)
        print(f'  the {f * 100:.0f}% of tuples in the most crowded cells give {cum_m[i] * 100:.0f}% of the expected candidates')
    L, along, across, zb, zc = h.T
    flat = (np.abs(across) < 1.0)
    level = (np.abs(zb) < 0.5) & (np.abs(zc) < 0.5)
    print(f'  nearly collinear in plan (|across| < 1 m): {flat.mean() * 100:.0f}% of tuples; all three at one height '
          f'(within 0.5 m): {level.mean() * 100:.0f}%; both: {(flat & level).mean() * 100:.0f}%')
    crowded = n[inv] >= np.quantile(n[inv], 0.9)
    print(f'  in the 10% most crowded: collinear {flat[crowded].mean() * 100:.0f}%, one height {level[crowded].mean() * 100:.0f}%, '
          f'median L {np.median(L[crowded]):.1f} m (all: {np.median(L):.1f} m)')
