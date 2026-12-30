"""The decision of the final design inside the engine (2026-12-30): ``map_statistics.MapStatistics`` (answer or
refusal with S, G, O, F, Fc and the score), the union rule, and the methods' use of them (``ours_gpu._decision``,
``localize_union``) without a GPU."""
from types import SimpleNamespace

import numpy as np
import pytest

from ellipse_recog.api import Estimate
from ellipse_recog.core import map_statistics as MS


def _views(n=400, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.normal(5, 2, n)
    return dict(best=np.r_[b, np.nan], lead=np.r_[rng.normal(2, 1.5, n), np.nan],
                obj=np.r_[np.clip(b - rng.normal(2, 1, n), 0, None), np.nan])


def test_decide_equals_decide_f(tmp_path):
    v = _views()
    st = MS.MapStatistics.from_views(v)
    assert st.views == 400
    ok = np.isfinite(v['best'])
    tb, tl = MS.tail_model(v['best'][ok]), MS.tail_model(v['lead'][ok])
    to = MS.object_tail(dict(best=v['best'][ok], obj=v['obj'][ok]))
    rng = np.random.default_rng(1)
    s, g, o = rng.uniform(0, 40, 500), rng.uniform(-5, 30, 500), rng.uniform(0, 30, 500)
    S, G, O, F, Fc, a = MS.decide_f(s, g, o, tb, tl, to)
    d = st.decide_many(s, g, o)
    assert np.array_equal(d['answer'], a) and 0 < a.sum() < len(a)
    for k, x in (('S', S), ('G', G), ('O', O), ('F', F), ('Fc', Fc)):
        np.testing.assert_array_equal(d[k], x)
    np.testing.assert_array_equal(d['score'], MS.row_score(S, G, Fc))
    assert np.array_equal(d['score'] >= 3, a)                  # the score sweep at 3 is the decision
    assert set(d['reason']) == {'answer', 'refused'}
    # stored with the map and read back: the same decisions
    st.save(tmp_path / MS.MapStatistics.FILES['single'])
    st2 = MS.MapStatistics.load(tmp_path / MS.MapStatistics.FILES['single'])
    d2 = st2.decide_many(s, g, o)
    assert all(np.array_equal(d[k], d2[k]) for k in ('answer', 'S', 'G', 'Fc', 'score'))


def test_refusals():
    st = MS.MapStatistics.from_views(_views())
    r = st.decide(-np.inf, -np.inf, np.nan)
    assert not r['answer'] and r['reason'] == 'no hypothesis' and r['score'] == -np.inf
    r = st.decide(1.0, 0.0, 0.0)
    assert not r['answer'] and r['reason'] == 'refused' and r['S'] < 3 and r['score'] == min(r['S'], r['G'], r['Fc'])
    r = st.decide(60.0, 40.0, 40.0)
    assert r['answer'] and r['reason'] == 'answer' and r['score'] >= 3
    few = MS.MapStatistics.from_views(_views(n=50), min_views=MS.MIN_VIEWS_ACC)       # 50 < 100 views: no answer
    r = few.decide(60.0, 40.0, 40.0)
    assert not r['answer'] and r['reason'] == 'few views'
    with pytest.raises(ValueError):                             # passes S and G without an object count
        st.decide(60.0, 40.0, np.nan)


def test_union_rule():
    yes, no = dict(answer=True), dict(answer=False)
    assert MS.union_decision(yes, yes) == ('single', yes)
    assert MS.union_decision(yes, no) == ('single', yes)
    assert MS.union_decision(no, yes) == ('earlier', yes)
    assert MS.union_decision(no, no) == (None, no)
    assert MS.union_decision(no, None) == (None, no)


def test_engine_values():
    assert MS.engine_values([1.0, 7.0, 3.0], 1, 2.5, [0.0, 4.0, 1.0]) == (7.0, 2.5, 4.0)
    s, g, o = MS.engine_values(None, None, None, None)
    assert s == -np.inf and g == -np.inf and np.isnan(o)


def _method(single, earlier):
    from ellipse_recog.methods.ours_gpu import OursGpu
    m = OursGpu.__new__(OursGpu)
    m.lmrule = dict(rule='test2')
    m.query_views = None
    m.set_map_statistics(single, earlier)
    return m


def test_method_decision_and_union(monkeypatch):
    st = MS.MapStatistics.from_views(_views())
    m = _method(st, st)
    hit = dict(lm_score=np.array([2.0, 60.0]), lm_pick=np.array(1), lm_margin=np.array(40.0), lm_obj=np.array([0.0, 40.0]))
    miss = dict(lm_score=np.array([1.0]), lm_pick=np.array(0), lm_margin=np.array(0.0), lm_obj=np.array([0.0]))
    assert m._decision(hit)['answer'] and m._decision(hit)['mode'] == 'single'
    m.query_views = [(0, 5), (5, 9)]
    assert m._decision(miss)['mode'] == 'earlier' and not m._decision(miss)['answer']
    m.query_views = None
    assert _method(None, None)._decision(hit) is None               # no statistics: no decision (as before)
    # union: single scan first, earlier scans only where it refuses
    T1, T2 = np.eye(4), np.eye(4) * 2
    calls = []

    def fake_single(frame):
        calls.append('single')
        d = m._decision(hit if frame == 'a' else miss)
        return Estimate(T1 if d['answer'] else None, 1.0, {}, dict(decision=d))

    def fake_earlier(frame, earlier, lm_query=None):
        calls.append('earlier')
        m._decision_mode = 'earlier'
        d = m._decision(hit if len(earlier) else miss)
        m._decision_mode = None
        return Estimate(T2, 1.0, {}, dict(decision=d))
    monkeypatch.setattr(m, 'localize', fake_single)
    monkeypatch.setattr(m, 'localize_earlier', fake_earlier)
    monkeypatch.setattr(m, '_extract_frame', lambda frame: None)
    e = m.localize_union('a', [('e', np.eye(4))])
    assert e.debug['union'] == 'single' and e.T_map_lidar is T1 and calls == ['single']
    calls.clear()
    e = m.localize_union('b', [('e', np.eye(4))])
    assert e.debug['union'] == 'earlier' and e.T_map_lidar is T2 and calls == ['single', 'earlier']
    assert not e.debug['decision_single']['answer'] and e.debug['decision_earlier']['answer']
    calls.clear()
    e = m.localize_union('b', [])          # no earlier scans: the scan alone with the statistics of earlier scans
    assert e.debug['union'] is None and e.T_map_lidar is None and calls == ['single', 'earlier']
    assert e.debug['decision_earlier']['mode'] == 'earlier'
    with pytest.raises(ValueError):
        _method(st, None).localize_union('a', [])
