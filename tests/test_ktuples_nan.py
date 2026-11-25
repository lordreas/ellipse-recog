"""Corners without a direction in a form with the directions in the lookup key (aerial/ktuples.py, fix of 2026-11-25,
docs/sat_report3.md): the tuples that hold such a corner are left out, every other tuple and its candidates stay."""
import math
import os
import tomllib

import numpy as np
import pytest

from ellipse_recog.aerial import ktuples as KT

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cfg():
    from ellipse_recog.core.engine import config_from_dict
    c = tomllib.load(open(f'{REPO}/configs/aerial/ft/c64_h25_f10n10.toml', 'rb'))
    eng = dict(c['engine'])
    extra = eng.pop('extra', {})
    cfg = config_from_dict(eng)
    cfg.extra.update(extra)
    return cfg


def _scene(seed=11, n=260, side=300.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, side, (n, 2))
    mdir = rng.uniform(0, math.pi / 2, n)
    return x, mdir


def _rows(T):
    return {tuple(t) for t in np.asarray(T).tolist()}


def test_map_and_query_side_leave_out_only_the_nan_tuples():
    cfg = _cfg()
    f = KT.parse_form('k2-rel01-key')
    x, mdir = _scene()
    j = 17
    md = mdir.copy()
    md[j] = np.nan
    a, b = KT.map_side(x, mdir, f, cfg), KT.map_side(x, md, f, cfg)
    assert np.isfinite(b['key']).all()
    assert _rows(b['T']) == {t for t in _rows(a['T']) if j not in t}
    ka = {tuple(t): k for t, k in zip(a['T'].tolist(), a['key'].tolist())}
    assert all(np.array_equal(ka[tuple(t)], k) for t, k in zip(b['T'].tolist(), b['key'].tolist()))
    # the stop list sees the same keys: without the NaN tuples its limit is that of the clean map or close to it
    sel = dict(rule='cap_random', drop=0.2)
    sa, sb = KT.map_side(x, mdir, f, cfg, select=sel), KT.map_side(x, md, f, cfg, select=sel)
    assert np.isfinite(sb['key']).all() and sb['info']['select']['limit'] <= sa['info']['select']['limit'] + 1
    # query side: the tuples with the NaN corner go, the others keep their ordering, numbers and key
    qa, qb = KT.query_side(x[:80], mdir[:80], f, cfg), KT.query_side(x[:80], md[:80], f, cfg)
    keep = ~(qa['idx'] == j).any(1)
    assert np.array_equal(qb['idx'], qa['idx'][keep]) and np.array_equal(qb['ti'], qa['ti'][keep])
    assert np.array_equal(qb['key'][:len(qb['idx'])], qa['key'][:len(qa['idx'])][keep])
    # a form without directions in the key keeps every tuple (a NaN direction passes its test)
    g = KT.parse_form('k2-rel01')
    assert len(KT.map_side(x, md, g, cfg)['T']) == len(KT.map_side(x, mdir, g, cfg)['T'])


def _candidates(x, mdir, f, cfg, qxy, qdir):
    """Set of (query tuple, map tuple) of the lookup and the exact tests (KGrid.candidates)."""
    from ellipse_recog.aerial.pieces import lift
    ms = KT.map_side(x, mdir, f, cfg)
    be = KT.KBackend(x, ms, f, cfg, mdir)
    q = KT.query_side(qxy, qdir, f, cfg)
    be.set_query(q)
    xt = be.upload(lift(qxy))
    be.pool(xt)
    h, good = be.descriptors(xt, None, None)
    cand, _ = be.grid.candidates(h, good)
    cand = cand.cpu().numpy()
    o = (cand >> 32) // 6
    row = be.grid.ig.layout[cand & 0xffffffff]
    return {(tuple(q['idx'][a].tolist()), tuple(ms['T'][r].tolist())) for a, r in zip(o, row)}


def test_one_nan_direction_does_not_change_the_other_candidates():
    torch = pytest.importorskip('torch')
    pytest.importorskip('cupy')
    if not torch.cuda.is_available():
        pytest.skip('no GPU')
    cfg = _cfg()
    f = KT.parse_form('k2-rel01-key')
    x, mdir = _scene()
    rng = np.random.default_rng(12)
    sel = np.arange(60)
    qxy = x[sel] + rng.normal(0, 0.3, (len(sel), 2))           # the query: a part of the map, a little noise
    qdir = np.mod(mdir[sel] + rng.normal(0, math.radians(2), len(sel)), math.pi / 2)
    base = _candidates(x, mdir, f, cfg, qxy, qdir)
    assert len(base) > 100
    j = 23                                                     # a corner of the query area
    md = mdir.copy()
    md[j] = np.nan
    got = _candidates(x, md, f, cfg, qxy, qdir)                # NaN in the map
    assert got == {c for c in base if j not in c[1]}
    qd = qdir.copy()
    qd[5] = np.nan
    got = _candidates(x, mdir, f, cfg, qxy, qd)                # NaN in the query
    assert got == {c for c in base if 5 not in c[0]}
