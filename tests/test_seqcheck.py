"""Agreement of consecutive queries (aerial/seqcheck.py): motion, agreement and footprint overlap."""
import math

import numpy as np

from ellipse_recog.aerial import seqcheck as SC


def _rot(h):
    return np.array([[math.cos(h), -math.sin(h)], [math.sin(h), math.cos(h)]])


def test_oracle_motion_and_predict_round_trip():
    ha, ta = 0.7, np.array([100.0, -50.0])
    hb, tb = -2.9, np.array([180.0, 10.0])
    phi, d = SC.oracle_motion(_rot(ha), ta, _rot(hb), tb)
    hp, tp = SC.predict(np.array([ha]), ta[None], phi, d)
    assert abs(SC.wrap(hp[0] - hb)) < 1e-12
    assert np.allclose(tp[0], tb)


def test_predict_with_the_scale_of_a_refined_pose():
    # a pose p = s R q + t: the nadir point of b at d (query metres) lies at t + s R d
    ha, ta, s = 0.4, np.array([10.0, 20.0]), 0.97
    d = np.array([140.0, -6.0])
    hp, tp = SC.predict(np.array([ha]), ta[None], 0.1, d, np.array([s]))
    assert np.allclose(tp[0], ta + s * _rot(ha) @ d) and abs(hp[0] - 0.5) < 1e-12
    hb, tb = hp.copy(), tp.copy()
    ia, _ = SC.agreeing(np.array([ha]), ta[None], hb, tb, 0.1, d, 1.0, 1.0)          # without the scale: 4 m off
    assert len(ia) == 0
    ia, _ = SC.agreeing(np.array([ha]), ta[None], hb, tb, 0.1, d, 1.0, 1.0, np.array([s]))
    assert len(ia) == 1


def test_agreeing_finds_the_moved_pose_only():
    rng = np.random.default_rng(0)
    phi, d = 0.3, np.array([140.0, 5.0])
    ha = rng.uniform(-np.pi, np.pi, 50)
    ta = rng.uniform(-20000, 20000, (50, 2))
    hb, tb = SC.predict(ha, ta, phi, d)
    hb, tb = hb.copy(), tb.copy()
    tb[7] += [3.0, 0.0]                                 # within 5 m
    tb[9] += [30.0, 0.0]                                # beyond 5 m
    hb[11] += math.radians(8)                           # beyond 5 deg
    ia, ib = SC.agreeing(ha, ta, hb, tb, phi, d, 5.0, 5.0)
    pairs = set(zip(ia.tolist(), ib.tolist()))
    assert (7, 7) in pairs and (9, 9) not in pairs and (11, 11) not in pairs
    assert all(i == j for i, j in pairs)
    hb[3] = np.nan                                      # an invalid hypothesis never agrees
    ia, ib = SC.agreeing(ha, ta, hb, tb, phi, d, 5.0, 5.0)
    assert 3 not in ib.tolist()


def test_image_motion_recovers_a_known_motion():
    g, fa, fb = 0.25, 1.05, 0.95                         # gsd, height scale of a and b
    nad = {1: np.array([240.0, 210.0]), 2: np.array([250.0, 220.0])}
    scl = {1: fa, 2: fb}
    phi, d = 0.2, np.array([12.0, -3.0])                # b in the metric frame of a
    flip = np.array([1.0, -1.0])

    def b_to_a_px(px_b):                                # pixels of b -> pixels of a
        qb = (px_b - nad[2]) * flip * g * fb
        qa = qb @ _rot(phi).T + d
        return qa / (fa * g) * flip + nad[1]
    src = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])
    dst = b_to_a_px(src)
    M = np.linalg.lstsq(np.c_[src, np.ones(3)], dst, rcond=None)[0].T   # 2 x 3, pixels b -> pixels a
    A_ab = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]                 # pixels a -> pixels b
    out = SC.image_motion([1, 2], 1, 2, {(1, 2): (A_ab, 100)}, nad, scl, g)
    assert out is not None
    assert abs(out[0] - phi) < 1e-9 and np.allclose(out[1], d) and abs(out[2] - 1.0) < 1e-9
    back = SC.image_motion([1, 2], 2, 1, {(1, 2): (A_ab, 100)}, nad, scl, g)   # a in the frame of b
    pb, db = SC.oracle_motion(np.eye(2), np.zeros(2), _rot(phi), d)
    inv_phi, inv_d = SC.oracle_motion(_rot(phi), d, np.eye(2), np.zeros(2))
    assert abs(back[0] - inv_phi) < 1e-9 and np.allclose(back[1], inv_d)
    assert SC.image_motion([1, 2], 1, 2, {(1, 2): (A_ab, 5)}, nad, scl, g) is None   # too few inliers


def test_overlap_of_footprints():
    fp = SC.footprint_local((400, 500), np.array([250.0, 200.0]), 0.25, 1.0)
    assert abs(SC.polygon_area(fp) - 125.0 * 100.0) < 1e-6
    assert abs(SC.overlap_motion(fp, fp, 0.0, np.zeros(2)) - 1.0) < 1e-9
    assert abs(SC.overlap_motion(fp, fp, 0.0, np.array([62.5, 0.0])) - 0.5) < 1e-9
    assert SC.overlap_motion(fp, fp, 0.0, np.array([200.0, 0.0])) == 0.0
    assert 0.0 < SC.overlap_motion(fp, fp, math.pi / 2, np.zeros(2)) < 1.0


def test_window_support_counts_members():
    ha = np.array([0.0, 1.0])
    ta = np.array([[0.0, 0.0], [5000.0, 0.0]])
    others = []
    for d in (np.array([-140.0, 0.0]), np.array([-280.0, 0.0])):
        hw, tw = SC.predict(ha[:1], ta[:1], 0.0, d)     # each member has only hypothesis 0 of q
        others.append((hw, tw, np.array([7.0]), 0.0, d))
    sup, joint, part = SC.window_support(ha, ta, np.array([10.0, 20.0]), others, 5.0, 5.0)
    assert sup.tolist() == [3, 1] and joint.tolist() == [24.0, 20.0] and part[0].tolist() == [0, 0]
