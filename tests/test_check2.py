"""Second geometric check (aerial/check2.py): the unique match equals DirCount, the similarity fit and its scale
limit, the box crop of the corner map, and the refit of a perturbed pose on a generated scene."""
from __future__ import annotations

import math

import numpy as np

from ellipse_recog.aerial import check2 as C2
from ellipse_recog.aerial.tri_gpu import DirCount


def _scene(seed=0, n_map=4000, size=600.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, size, (n_map, 2))
    d = rng.uniform(0, math.pi / 2, n_map)
    d[rng.random(n_map) < 0.05] = np.nan
    s = rng.exponential(1.0, n_map)
    return x, d, s


def test_match_equals_dircount():
    x, d, _ = _scene(1, 3000, 300.0)
    rng = np.random.default_rng(2)
    q = rng.uniform(0, 300, (400, 2))
    qd = rng.uniform(0, math.pi / 2, 400)
    qd[:20] = np.nan
    pr, _ = C2.match(q, qd, x, d, 2.0, math.radians(10.0))
    n, pairs = DirCount(x, d, 2.0, math.pi / 2).count(np.eye(3), np.zeros(3), np.c_[q, np.zeros(len(q))], qd,
                                                       math.radians(10.0))
    assert len(pr) == n
    assert np.array_equal(pr, pairs)


def test_fit_similarity_and_scale_limit():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 30, (50, 2))
    h, t, s = 0.7, np.array([5.0, -3.0]), 0.96
    b = C2.place(a, h, t, s)
    h1, t1, s1 = C2.fit_similarity(a, b)
    assert abs(h1 - h) < 1e-9 and abs(s1 - s) < 1e-9 and np.allclose(t1, t)
    h2, _, s2 = C2.fit_similarity(a, b, 0.98, 1.02)
    assert abs(h2 - h) < 1e-9 and s2 == 0.98


def test_crop_equals_box():
    x, d, s = _scene(4)
    cm = C2.CornerMap(x, d, s, cell=50.0)
    lo, hi = np.array([123.0, 37.5]), np.array([301.0, 222.0])
    idx = cm.crop(lo, hi)
    want = np.flatnonzero((x[:, 0] >= lo[0]) & (x[:, 0] < hi[0]) & (x[:, 1] >= lo[1]) & (x[:, 1] < hi[1]))
    assert len(idx) == len(want)
    assert np.allclose(np.sort(cm.x[idx][:, 0]), np.sort(x[want, 0]))


def test_refit_recovers_pose_and_scale():
    x, d, s = _scene(5)
    cm = C2.CornerMap(x, d, s, cell=50.0)
    rng = np.random.default_rng(6)
    # query: the map corners of a 150 m x 110 m box, half of them found again (noise 0.4 m, 2 deg), plus clutter;
    # the query frame is the map turned by -h and scaled by 1 / s_true (the rangefinder scale is off by 3 %)
    h, t, s_true = 0.4, np.array([300.0, 280.0]), 0.97
    box = (np.abs(x[:, 0] - 300) < 75) & (np.abs(x[:, 1] - 280) < 55)
    keep = np.flatnonzero(box)[rng.random(int(box.sum())) < 0.5]
    pm = x[keep] + rng.normal(0, 0.4, (len(keep), 2))
    q = ((pm - t) @ C2.rot(h)) / s_true
    qd = np.mod(d[keep] - h + np.radians(rng.normal(0, 2, len(keep))), math.pi / 2)
    clutter = rng.uniform([-75, -55], [75, 55], (len(keep), 2)) / s_true
    q = np.r_[q, clutter]
    qd = np.r_[qd, rng.uniform(0, math.pi / 2, len(clutter))]
    qs = np.r_[np.ones(len(keep)), 0.5 * np.ones(len(clutter))]
    r = C2.check2(q, qd, qs, cm, h + math.radians(2.0), t + np.array([1.5, -1.0]), 1.0)
    assert abs(r['head'] - h) < math.radians(0.5)
    assert np.hypot(r['tx'] - t[0], r['ty'] - t[1]) < 0.4
    assert abs(r['scale'] - s_true) < 0.01
    no = C2.check2(q, qd, qs, cm, h + math.radians(2.0), t + np.array([1.5, -1.0]), 1.0, refit=False)
    assert r['c1'] > no['c1']
    wrong = C2.check2(q, qd, qs, cm, h + 1.0, t + np.array([-120.0, 60.0]), 1.0)
    for k in ('c2', 't2', 'llr', 'sh0', 'shz', 'spread', 'coh_pairs'):
        assert r[k] > wrong[k], k


def test_lsd_at_equals_check2_and_ring():
    x, d, s = _scene(7)
    cm = C2.CornerMap(x, d, s, cell=50.0)
    rng = np.random.default_rng(8)
    box = (np.abs(x[:, 0] - 300) < 75) & (np.abs(x[:, 1] - 300) < 55)
    keep = np.flatnonzero(box)[rng.random(int(box.sum())) < 0.5]
    h, t = 0.3, np.array([300.0, 300.0])
    q = ((x[keep] + rng.normal(0, 0.3, (len(keep), 2)) - t) @ C2.rot(h))
    qd, qs = np.mod(d[keep] - h, math.pi / 2), np.ones(len(keep))
    r = C2.check2(q, qd, qs, cm, h, t, 1.0)
    r0 = C2.check2(q, qd, qs, cm, r['head'], (r['tx'], r['ty']), r['scale'], refit=False)
    v0, ring = C2.ring_lsd(q, qd, qs, cm, r['head'], (r['tx'], r['ty']), r['scale'])
    # the same value up to the map corners of the query box that the smaller crop of check2 leaves out
    assert abs(v0 - (r0['llr_dd'] + r0['llr_rev_dd'])) < 0.01 * max(1.0, abs(v0))
    assert len(ring) == 38 and v0 > ring.max()
