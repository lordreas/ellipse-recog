"""Shared parts of the calibration measurement (docs/calibration.md): paths, the frozen rule in vector form, intervals.

The frozen map-null rule (docs/map_null.md "Freeze" and section 13) is imported from map_null.py and not changed:
tail above the 90% value, predictive (Lomax) tail, rank form below u, eps = 1e-3 on count and lead, fewer than 20 views
= no answer. This module only adds a vector form of `file_rule` (same result, checked by `check_rule`) that can also
drop the hypotheses inside holes (the reduced map of experiment 2).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
os.environ.setdefault('KITTI_POSES', 'semantic')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in ('scripts/lidar_benchmarks', 'scripts/kitti_baselines', 'scripts/baseline_scale', 'scripts/paper_tables',
          'scripts/farm_check', 'scripts/scale_lookup', 'scripts/spires'):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))

BIG = Path('/media/leonard/T9/ellipse-recog/calibration')       # per-query rows (large)
OUT = ROOT / 'data' / 'work' / 'demos' / 'calibration'           # tables, small files
EPS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)
DROP, TOP, NEAR_OTHER = 30.0, 5, 5.0


def rule_vec(score, t, pos, drop=DROP, top=TOP, holes=None, hole_r=DROP):
    """`map_null.file_rule` for many rows at once. score (N, K) test2 counts of the list (nan = none), t (N, K, 3)
    hypothesis positions, pos (N, 3) the place of the row (view position, or the query's true position). Drops the
    hypotheses within `drop` of pos and, with `holes` (H, 2), those within `hole_r` of any hole; first `top` of the
    rest: best count b, lead l (b minus the best other hypothesis more than 5 m from the pick, 0 if none), index of the
    pick in the list (-1 if none)."""
    score = np.asarray(score, float)
    t = np.asarray(t, float)
    d = np.hypot(t[..., 0] - pos[:, None, 0], t[..., 1] - pos[:, None, 1])
    ok = np.isfinite(score) & (d > drop)
    if holes is not None and len(holes):
        h = np.asarray(holes, float)[:, :2]
        dh = np.min(np.hypot(t[..., 0, None] - h[:, 0], t[..., 1, None] - h[:, 1]), axis=-1)
        ok &= ~(dh <= hole_r)
    sel = ok & (np.cumsum(ok, axis=1) <= top)
    sc = np.where(sel, score, -np.inf)
    i = np.argmax(sc, axis=1)
    has = sel.any(axis=1)
    b = np.where(has, sc[np.arange(len(sc)), i], np.nan)
    tp = t[np.arange(len(t)), i]
    far = np.hypot(t[..., 0] - tp[:, None, 0], t[..., 1] - tp[:, None, 1]) > NEAR_OTHER
    oth = np.where(sel & far, score, -np.inf).max(axis=1)
    lead = np.where(has, b - np.where(np.isfinite(oth), oth, 0.0), np.nan)
    return b, lead, np.where(has, i, -1)


def check_rule(z):
    """rule_vec equals map_null.file_rule on a map-only file (returns the largest difference)."""
    import map_null as M
    r = M.file_rule(z)
    b, l, _ = rule_vec(z['score'], z['t'], z['pos'])
    return float(np.nanmax(np.abs(np.r_[b - r['best'], l - r['lead']]))), int(np.sum(np.isnan(b) != np.isnan(r['best'])))


def tail(smp):
    import map_null as M
    smp = np.asarray(smp, float)
    return M.tail_model(smp[np.isfinite(smp)])


def p_tail(x, t, kind='lomax'):
    import map_null as M
    return M.tail_p(np.asarray(x, float), t, kind)


def p_rank(x, smp):
    """Rank (conformal) p-value: (1 + number of views at or above x) / (V + 1)."""
    smp = np.sort(np.asarray(smp, float)[np.isfinite(smp)])
    x = np.asarray(x, float)
    V = len(smp)
    p = (V - np.searchsorted(smp, x, 'left') + 1) / (V + 1)
    return np.where(np.isfinite(x), p, 1.0)


def cp(k, n, a=0.05):
    """Exact (Clopper-Pearson) two-sided interval of a binomial rate."""
    from scipy.stats import beta
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def block_boot(k_blocks, n_blocks, B=4000, seed=0, a=0.05):
    """Percentile interval of the pooled rate sum(k) / sum(n) with blocks (drives) drawn with replacement."""
    k, n = np.asarray(k_blocks, float), np.asarray(n_blocks, float)
    if not len(k) or n.sum() == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(k), (B, len(k)))
    r = k[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return float(np.quantile(r, a / 2)), float(np.quantile(r, 1 - a / 2))


def places(xy, r=50.0):
    """Number of distinct places among points: single-linkage groups with links shorter than r."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if len(xy) == 0:
        return 0
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pairs = cKDTree(xy).query_pairs(r, output_type='ndarray')
    from scipy.sparse import coo_matrix
    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy), len(xy))) if len(pairs) else \
        coo_matrix((len(xy), len(xy)))
    return int(connected_components(A, directed=False)[0])
