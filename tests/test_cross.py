"""Joint map builder of the cross-dataset work (src/ellipse_recog/cross/joint.py)."""
from __future__ import annotations

import numpy as np
import pytest

from ellipse_recog.cross import data as D
from ellipse_recog.cross import joint as J
from ellipse_recog.landmarks.map import LandmarkMap
from ellipse_recog.methods.ours_engine import boreas_views


def _map(rng, n_obj=60, n_kf=12, span=200.0):
    xyz = np.c_[rng.uniform(0, span, (n_obj, 2)), rng.uniform(0, 5, n_obj)]
    kf = np.tile(np.eye(4), (n_kf, 1, 1))
    kf[:, 0, 3] = np.linspace(0, span, n_kf)
    obs_kf, obs_owner = [], []
    for k in range(n_kf):
        seen = np.flatnonzero(np.abs(xyz[:, 0] - kf[k, 0, 3]) < 40)
        obs_kf += [k] * len(seen)
        obs_owner += list(seen)
    obs_kf += [0, 1]
    obs_owner += [-1, -1]                      # dropped observations stay dropped
    return LandmarkMap(xyz, np.ones(n_obj), np.zeros(n_obj), np.full(n_obj, 2), {}, kf, 'objects',
                       np.asarray(obs_kf, np.int32), np.asarray(obs_owner, np.int32))


@pytest.fixture
def maps(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    src = {}
    for name in ('a', 'b'):
        wd = tmp_path / 'own' / name
        wd.mkdir(parents=True)
        lm = _map(rng)
        lm.save(wd / 'landmarks.npz')
        src[name] = wd
    monkeypatch.setattr(J, 'MAPS', src)
    monkeypatch.setattr(J, 'JOINT_MAPS', tmp_path / 'joint')
    return src


def test_joint_views_are_the_parts_views(maps):
    wd = J.build('ab', [J.Part('a', 'a'), J.Part('b', 'b')], gap=1000.0, log=lambda *_: None)
    jm = LandmarkMap.load(wd / 'landmarks.npz')
    info = J.placement(wd)
    views = boreas_views(jm)
    k = 0
    for p in info['parts']:
        lm = LandmarkMap.load(maps[p['source']] / 'landmarks.npz')
        G = np.asarray(p['G'])
        a, b = p['objects']
        np.testing.assert_allclose(jm.xyz[a:b], lm.xyz @ G[:3, :3].T + G[:3, 3])
        for v in boreas_views(lm):           # same views, object indices shifted by the part's start
            np.testing.assert_array_equal(views[k], v + a)
            k += 1
        # a rigid motion about the vertical: the distances inside a part do not change
        d0 = np.linalg.norm(lm.xyz[1:] - lm.xyz[0], axis=1)
        np.testing.assert_allclose(np.linalg.norm(jm.xyz[a + 1:b] - jm.xyz[a], axis=1), d0, rtol=1e-12)
    assert k == len(views)
    # disjoint places: the boxes of the parts are at least the gap apart
    pa, pb = info['parts']
    xa = jm.xyz[pa['objects'][0]:pa['objects'][1]]
    xb = jm.xyz[pb['objects'][0]:pb['objects'][1]]
    assert xb[:, 0].min() - xa[:, 0].max() >= 999.0
    R = J.Regions(wd)
    assert R.of(xa[0])[0] == 'a' and R.of(xb[-1])[0] == 'b'


def test_fixed_places_and_mirror(maps):
    J.build('ab', [J.Part('a', 'a'), J.Part('b', 'b')], gap=1000.0, log=lambda *_: None)
    fixed = {p['name']: p for p in J.placement(J.JOINT_MAPS / 'ab')['parts']}
    wd = J.build('b_only', [J.Part('b', 'b')], fixed=fixed, log=lambda *_: None)
    assert J.placement(wd)['parts'][0]['G'] == fixed['b']['G']
    wd = J.build('ab_m', [J.Part('a', 'a'), J.Part('a~1', 'a', mirror=True, keep=0.5, jitter=0.0, seed=1)],
                 fixed={'a': fixed['a']}, log=lambda *_: None)
    p = J.placement(wd)['parts'][1]
    G = np.asarray(p['G'])
    assert np.linalg.det(G[:3, :3]) < 0      # mirrored copy
    jm = LandmarkMap.load(wd / 'landmarks.npz')
    assert p['objects'][1] - p['objects'][0] < 60


def test_stretch_keeps_the_seen_objects():
    lm = _map(np.random.default_rng(1))
    s = J._stretch(lm, 3, 7)
    assert len(s.keyframes) == 4 and s.obs_kf.min() == 0 and s.obs_kf.max() == 3
    seen = np.unique(lm.obs_owner[(lm.obs_kf >= 3) & (lm.obs_kf < 7) & (lm.obs_owner >= 0)])
    np.testing.assert_array_equal(s.xyz, lm.xyz[seen])


def test_map_length_skips_gaps():
    kf = np.tile(np.eye(4), (4, 1, 1))
    kf[:, 0, 3] = [0.0, 10.0, 500.0, 510.0]
    assert D.map_length_km(kf) == pytest.approx(0.02)
