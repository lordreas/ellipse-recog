"""Option ``query_select`` of the triple back-end (docs/selector.md): the rule 'span' gives the present triples and
result; 'rare' and 'model' keep the triples with the highest scores of the whole pool."""
import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('cupy')
if not torch.cuda.is_available():
    pytest.skip('no CUDA device', allow_module_level=True)

from ellipse_recog.core.engine import Engine, config_from_dict  # noqa: E402
from ellipse_recog.core.types import LandmarkSet  # noqa: E402
from ellipse_recog.gpu import select_tri as ST  # noqa: E402
from ellipse_recog.gpu.backend_tri import TripleBackend  # noqa: E402

FROZEN = dict(take=8, vote_dof='gravity', accept_count=24.0, accept_slope=0.13, query_cap=256,
              extra=dict(tuple='triple_gravity', regroup=1.5))


def _cfg(**extra):
    d = dict(FROZEN)
    d['extra'] = {**FROZEN['extra'], **extra}
    return config_from_dict(d)


@pytest.fixture(scope='module')
def scene():
    rng = np.random.default_rng(5)
    n = 2000
    xyz = np.c_[rng.uniform(0, 400, n), rng.uniform(-30, 30, n), rng.uniform(-2, 6, n)]
    views = [np.flatnonzero(np.abs(xyz[:, 0] - c) < 45) for c in range(0, 420, 20)]
    eng = Engine(LandmarkSet(xyz, views=views), _cfg())
    center = np.array([200.0, 0.0, 0.0])
    near = np.flatnonzero(np.linalg.norm(xyz[:, :2] - center[:2], axis=1) < 50)
    a = 0.7
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    t = center + np.array([0.3, -0.2, 1.5])
    q = (xyz[near] - t) @ R + rng.normal(0, 0.05, (len(near), 3))
    tag = (rng.random(len(q)) < 0.4).astype(np.int64)
    return dict(xyz=xyz, eng=eng, q=q, tag=tag)


def _backend(scene, **extra):
    cfg = _cfg(**extra)
    eng = scene['eng']
    be = TripleBackend(scene['xyz'], eng.map_tuples, eng.map_hashes, cfg, lookup=dict(kind='inplace', sub=True))
    be.lm_tag = torch.as_tensor(scene['tag'], device='cuda')
    return be


def test_span_rule_is_the_present_rule(scene):
    a = _backend(scene).run_compact(scene['q'])
    b = _backend(scene, query_select=dict(rule='span')).run_compact(scene['q'])
    assert a['candidates'] == b['candidates'] and a['groups'] == b['groups'] and a['tuples'] == b['tuples']
    for k in ('votes', 'count', 'pairs', 'R', 't'):
        np.testing.assert_array_equal(a[k], b[k])


def test_rare_and_model_keep_the_best_scores(scene, tmp_path):
    from ellipse_recog.gpu import kernels_tri as KT
    be = _backend(scene, query_select=dict(rule='rare'))
    x = be.upload(scene['q'])
    P, T = ST.full_pool(x, be.cfg, 8)
    assert T > be.cap
    h, good = KT.descriptors(x, P, torch.tensor([T], dtype=torch.int32, device='cuda'), float(be.cfg.order_slack))
    reads = ST.reads_of(be.grid, h, good, T)
    pool, k = be.pool(x)
    assert int(k.item()) == be.cap
    key = {tuple(r): i for i, r in enumerate(P.cpu().numpy().tolist())}
    got = reads.cpu().numpy()[[key[tuple(r)] for r in pool.cpu().numpy().tolist()]]
    rr = reads.cpu().numpy()
    want = np.sort(np.where(rr > 0, rr, np.iinfo(np.int64).max))[:be.cap]
    np.testing.assert_array_equal(np.sort(np.where(got > 0, got, np.iinfo(np.int64).max)), want)
    # a linear model on two features: the kept triples are the top scores
    F = ST.features(x, be.lm_tag, P, good, reads)
    assert F.shape == (T, len(ST.ALL)) and torch.isfinite(F).all()
    feats = ['s1', 'lreads_rel']
    path = tmp_path / 'm.npz'
    np.savez(path, kind='linear', feats=json.dumps(feats), mean=np.zeros(2, np.float32), std=np.ones(2, np.float32),
             w=np.array([1.0, -2.0], np.float32), b=np.array(0.5, np.float32))
    be.opt['query_select'] = dict(rule='model', model=str(path))
    pool2, _ = be.pool(x)
    s = (F[:, 0] - 2 * F[:, len(ST.GEOM)]).cpu().numpy()
    got = np.array([s[key[tuple(r)]] for r in pool2.cpu().numpy().tolist()])
    assert np.all(np.diff(got) <= 1e-6)
    assert got.min() >= np.sort(s)[::-1][be.cap - 1] - 1e-6
    res = be.run_compact(scene['q'])
    assert res['tuples'] == be.cap
