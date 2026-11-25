"""Agreement of two LiDAR scans of one drive (limits/scanpair.py): motion, agreement, partner choice, corruption."""
import math

import numpy as np

from ellipse_recog.limits import scanpair as SP


def _move(pose, phi, d):
    x, y, h = pose
    c, s = math.cos(h), math.sin(h)
    return np.array([x + c * d[0] - s * d[1], y + s * d[0] + c * d[1], h + phi])


def test_motion_round_trip_and_agreement():
    a = np.array([1000.0, -250.0, 2.8])
    b = np.array([1180.0, -140.0, -2.9])
    phi, d = SP.motion(a, b)
    bb = _move(a, phi, d)
    assert np.allclose(bb[:2], b[:2]) and abs(SP.wrap(bb[2] - b[2])) < 1e-12
    assert SP.agree(a, b, phi, d, 0.5, 0.0, 1.0)
    # a hypothesis pair 3 m off agrees at 2 m + 2% of 211 m (6.2 m), not at 2 m alone
    b_off = b + np.array([3.0, 0.0, 0.0])
    assert SP.agree(a, b_off, phi, d, 2.0, 0.02, 5.0)
    assert not SP.agree(a, b_off, phi, d, 2.0, 0.0, 5.0)
    # heading off by 6 deg: refused at 5 deg
    b_rot = b + np.array([0.0, 0.0, math.radians(6.0)])
    assert not SP.agree(a, b_rot, phi, d, 2.0, 0.02, 5.0)
    assert not SP.agree(a, np.array([np.nan, 0.0, 0.0]), phi, d, 2.0, 0.02, 5.0)


def test_partners_past_and_both():
    # a straight drive, scans every 10 m, a gap in the scan list between 50 and 400 m
    x = np.r_[np.arange(0, 60, 10.0), np.arange(400, 700, 10.0)]
    pos = np.c_[x, np.zeros_like(x)]
    t = x / 10.0
    p = SP.partners(t, pos, 200.0, 100.0, 'past')
    i600 = int(np.flatnonzero(x == 600)[0])
    assert x[p[i600]] == 400.0                     # the latest earlier scan at >= 200 m
    assert p[int(np.flatnonzero(x == 50)[0])] == -1
    assert p[int(np.flatnonzero(x == 450)[0])] == -1   # the nearest earlier scan at >= 200 m is 400 m away
    pb = SP.partners(t, pos, 200.0, 100.0, 'both')
    i400 = int(np.flatnonzero(x == 400)[0])
    assert x[pb[i400]] == 600.0                    # no earlier partner: the later one
    assert x[pb[i600]] == 400.0                    # earlier and later (none later): the earlier
    # the order of the input does not matter
    perm = np.random.default_rng(1).permutation(len(x))
    pp = SP.partners(t[perm], pos[perm], 200.0, 100.0, 'past')
    assert np.array_equal(np.where(pp >= 0, perm[np.maximum(pp, 0)], -1), np.where(p[perm] >= 0, p[perm], -1))


def test_corrupt_scales_with_the_distance():
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(2000):
        phi, d = SP.corrupt(0.0, np.array([200.0, 0.0]), 0.01, 0.01, rng)
        errs.append((np.hypot(*(d - np.array([200.0, 0.0]))), math.degrees(abs(phi))))
    e = np.array(errs)
    assert 1.8 < np.sqrt(np.mean(e[:, 0] ** 2) / 2) < 2.2                     # 1% of 200 m per axis
    assert 1.8 < np.sqrt(np.mean(e[:, 1] ** 2)) < 2.2                         # 1 deg per 100 m
