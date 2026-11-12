"""The common demo player and the static figures on synthetic demo folders (2D and 3D)."""
from __future__ import annotations

import numpy as np
import pytest

from ellipse_recog.viz import demo_data as D
from ellipse_recog.viz.synthetic import make_demo


@pytest.fixture(scope='module', params=[2, 3])
def demo_dir(request, tmp_path_factory):
    return make_demo(tmp_path_factory.mktemp(f'syn{request.param}d'), dim=request.param, n_debug=8, n_results=20)


def test_load_and_select(demo_dir):
    files, df = D.select_queries(demo_dir, 'ours')
    assert len(files) == 8 and df is not None
    qs = [D.load_query(f) for f in files]
    m = D.load_map(D.find_map(demo_dir, 'ours'))
    assert all(q.dim == m.dim for q in qs)
    found = [q for q, f in zip(qs, files) if D.outcome(df.set_index('query').loc[f.stem].to_dict()) == 'found']
    assert found
    for q in found:          # a found query: its matches land on map landmarks at the estimate
        pe = q.est.apply(q.q_x[q.matches[:, 0]])
        assert np.median(np.linalg.norm(pe - m.x[q.matches[:, 1]], axis=1)) < 1.0
        assert q.answer_group() is not None
    rej = [q for q in qs if not q.accepted]
    assert rej and all(q.answer_group() is None and not q.matched.any() for q in rej)
    fail, _ = D.select_queries(demo_dir, 'ours', only='failures')
    assert {D.load_query(f).accepted for f in fail} <= {True, False} and len(fail) == 2
    some, _ = D.select_queries(demo_dir, 'ours', max_n=4)
    assert len(some) == 4


def test_vote_bins_sum(demo_dir):
    q = D.load_query(sorted((demo_dir / 'debug' / 'ours').glob('*.npz'))[0])
    cen, w, grp = D.vote_bins(q, 3.0)
    assert np.isclose(w.sum(), q.vote_w.sum())
    assert (grp >= 0).any() and len(cen) == len(w)


def test_ellipse_and_pose():
    poly = D.ellipse_polygon([1.0, 2.0], np.diag([4.0, 1.0]), k=2.0, n=8)
    assert np.isclose(np.abs(poly[:, 0] - 1).max(), 4.0) and np.isclose(np.abs(poly[:, 1] - 2).max(), 2.0, atol=0.3)
    hs, quat = D.ellipsoid_axes(np.diag([1.0, 4.0, 9.0]))
    assert np.allclose(sorted(hs), [2, 4, 6]) and np.isclose(np.linalg.norm(quat), 1)
    c, s_ = np.cos(0.3), np.sin(0.3)
    p = D.Pose(np.array([[c, -s_], [s_, c]]), np.array([1.0, 2.0]), 2.0)
    assert np.allclose(p.apply([[1.0, 0.0]]), [[1 + 2 * c, 2 + 2 * s_]])
    assert np.isclose(p.heading, 0.3)


def test_recording_saves_without_display(demo_dir, tmp_path):
    from rerun.chunk import RrdReader
    from ellipse_recog.viz import demo
    out = tmp_path / 'x.rrd'
    demo.main([str(demo_dir), '--variant', 'ours', '--max', '5', '--save', str(out)])
    assert out.exists() and out.stat().st_size > 10_000
    ents = {str(ch.entity_path) for ch in RrdReader(out).stream()}
    for e in ('/map/landmarks', '/map/query_estimate', '/votes/bins', '/zoom/votes', '/sensor/image', '/status'):
        assert e in ents, e


def test_figures(demo_dir):
    from ellipse_recog.viz import figures
    figures.main([str(demo_dir), '--variant', 'ours', '--max', '2'])
    pngs = sorted((demo_dir / 'figures').glob('*.png'))
    assert (demo_dir / 'figures' / 'summary.png') in pngs and len(pngs) == 5     # summary, 2 query, 2 votes
    out = demo_dir / 'figures' / 'overview.png'
    figures.main(['overview', '--demo', f'a={demo_dir}:ours', f'b={demo_dir}:ours:q004', '--out', str(out)])
    assert out.exists() and out.stat().st_size > 50_000


def test_per_query_maps_and_name_matching(tmp_path):
    """Queries against different maps (map in the debug file) and results rows named <query> with a map column."""
    import pandas as pd
    from rerun.chunk import RrdReader
    from ellipse_recog.viz import demo
    rng = np.random.default_rng(0)
    (tmp_path / 'debug' / 'v').mkdir(parents=True)
    (tmp_path / 'results').mkdir()
    rows = []
    for k, mapname in enumerate(['A', 'B']):
        X = rng.uniform(0, 10 * (k + 1), (300, 3))
        q = X[:40] - X[:40].mean(0)
        np.savez(tmp_path / 'debug' / 'v' / f'q{k}__{mapname}.npz', q_x=q, map_x=X, map='map' + mapname, accepted=True,
                 est_R=np.eye(3), est_t=X[:40].mean(0), true_R=np.eye(3), true_t=X[:40].mean(0),
                 matches=np.c_[np.arange(40), np.arange(40)], vote_t=X[:50], vote_yaw=np.zeros(50),
                 vote_w=np.ones(50), vote_group=np.r_[np.zeros(10, int), -np.ones(40, int)])
        rows.append(dict(query=f'q{k}', map=mapname, part='report', in_map=True, answered=True, found=True, wrong=False,
                         te=0.0, re=0.0))
    pd.DataFrame(rows).to_csv(tmp_path / 'results' / 'v.csv', index=False)
    files, df = D.select_queries(tmp_path, 'v')
    assert len(files) == 2 and set(D.rows_of(df)) == {'q0__A', 'q1__B'}
    out = tmp_path / 'x.rrd'
    demo.main([str(tmp_path), '--variant', 'v', '--save', str(out)])
    ents = {str(ch.entity_path) for ch in RrdReader(out).stream()}
    assert '/map/landmarks' in ents and '/votes/map' in ents
