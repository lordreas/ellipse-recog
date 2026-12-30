"""Engine decision of 2026-12-30 (docs/boreas_log.md), check on the regression queries (development data: KITTI 13 own map, NCLT 2012-05-26 against 2012-01-15):
the map statistics of the regression tag (stats_<data>_final.npz single views, stats_<data>_final_accr.npz earlier-scan
views, 120 views each) loaded into the engine; every single-scan query, every query with earlier scans and every union
query run through the engine (localize, localize_earlier, localize_union) and compared with the scripts' decision on
the same rows (map_statistics.decide_f with the tails of map_null.file_rule of the same files; MIN_VIEWS single,
MIN_VIEWS_ACC earlier scans; union = single first, earlier scans where it refuses).
  engine_decision_regress.py TAG_OF_STATS OUT_JSON   (TAG: a tag of data/work/cleanup/regress.py)"""
import json, os, sys
from pathlib import Path
W = Path(__file__).resolve().parents[2]
M = Path('/home/leonard/git/ellipse-recog')
CL = M / 'data' / 'work' / 'cleanup'
tag = sys.argv[1]
os.environ['WORK_ROOT'] = str(CL / (tag + '_c4') / 'work')
for p in ('scripts/kitti_baselines', 'scripts/spires_baselines', 'scripts/forest', 'scripts/lidar_benchmarks', 'src'):
    sys.path.insert(0, str(W / p))
sys.path.insert(0, str(CL))
import numpy as np
import regress as RG
import data as Dm
import lc as L
import map_null as MN
from ellipse_recog.core import map_statistics as MS

out = CL / tag
res = {}
for data in ('kitti', 'nclt'):
    D = Dm.dataset(data)
    seq = '13' if data == 'kitti' else '2012-05-26'
    wd = RG.mirror(data, CL / (tag + '_c4'))
    m = L.unified('ours_uf', data)
    m.load(wd)
    f1, f2 = out / f'stats_{data}_final.npz', out / f'stats_{data}_final_accr.npz'
    st1 = MS.MapStatistics.from_view_file(f1, window=False)
    st2 = MS.MapStatistics.from_view_file(f2, window=True)
    # the scripts' tails (map_null.decide_rows path): file_rule, tail_model, object_tail
    def script_tails(f, window, minv):
        b = MN.file_rule(np.load(f), window=window)
        ok = np.isfinite(b['best'])
        b = {k: np.asarray(v)[ok] for k, v in b.items()}
        if len(b['best']) < minv:
            return None
        return MS.tail_model(b['best']), MS.tail_model(b['lead']), MS.object_tail(b)
    T1, T2 = script_tails(f1, False, MS.MIN_VIEWS), script_tails(f2, True, MS.MIN_VIEWS_ACC)

    def script(r, T):
        s, g, o = MS.engine_values(r.get('lm_score'), r.get('lm_pick'), r.get('lm_margin'), r.get('lm_obj'))
        if T is None or not np.isfinite(s):
            return False, -np.inf
        S, G, O, F, Fc, a = MS.decide_f(np.array([s]), np.array([g]), np.array([o if np.isfinite(o) else 0.0]), *T)
        return bool(a[0]), float(MS.row_score(S, G, Fc)[0])

    m.m.set_map_statistics(st1, st2)
    if data == 'kitti':
        import kitti as K
        q = K.query_frames(seq)
        rel = np.load(RG.DEMOS / 'lidar_benchmarks' / 'kitti_lc' / 'kf' / '13' / 'rel.npy')
    else:
        q = D.sampled(seq)
        rel = np.load(RG.DEMOS / 'lidar_benchmarks' / 'nclt_xs' / 'kf' / seq / 'rel.npz')['rel']
    q = q[np.linspace(0, len(q) - 1, RG.N_Q).astype(int)]
    acc = L.Accum(m, D, seq, rel)
    qa = set(q[np.linspace(0, len(q) - 1, RG.N_ACC).astype(int)].tolist())
    cnt = {k: dict(rows=0, script=0, engine=0, differ=0, score_differ=0) for k in ('single', 'earlier', 'union')}
    cnt['union'].update(mode_differ=0, from_earlier=0)
    ref_rows = {(r['kind'], r.get('frame')): r for r in map(json.loads, (out / f'rows_{data}.jsonl').read_text().splitlines())}
    same_as_regression = 0
    for i in q:
        i = int(i)
        p = D.scan(seq, i)
        uid = D.uid(seq, i)
        r1 = m.query(p, uid)
        e1 = m.m.localize(L._frame(uid, p))
        dec1 = e1.debug['decision']
        sa, ss = script(r1, T1)
        c = cnt['single']
        c['rows'] += 1; c['script'] += sa; c['engine'] += dec1['answer']; c['differ'] += sa != dec1['answer']
        c['score_differ'] += not (ss == dec1['score'] or abs(ss - dec1['score']) < 1e-12)
        rr = ref_rows.get(('single', i))
        same_as_regression += rr is not None and rr['lm_score'] == [float(v) for v in r1['lm_score']] \
            and rr['lm_margin'] == r1['lm_margin']
        if i not in qa:
            continue
        r2 = acc.query(i, p, uid)                       # the scripts' path (lc.Accum sets query_views)
        a2, s2 = script(r2, T2)
        earlier = []
        for j in acc.views(i):
            earlier.append((L._frame(D.uid(seq, j), D.scan(seq, int(j))), np.linalg.inv(acc.P[i]) @ acc.P[j]))
        e2 = m.m.localize_earlier(L._frame(uid, p), earlier)
        dec2 = e2.debug['decision']
        c = cnt['earlier']
        c['rows'] += 1; c['script'] += a2; c['engine'] += dec2['answer']; c['differ'] += a2 != dec2['answer']
        if not (s2 == dec2['score'] or abs(s2 - dec2['score']) < 1e-12):
            c['score_differ'] += 1
            print('score differs', data, i, s2, {k: dec2[k] for k in ('S', 'G', 'O', 'F', 'Fc', 'score', 'reason')},
                  MS.engine_values(r2.get('lm_score'), r2.get('lm_pick'), r2.get('lm_margin'), r2.get('lm_obj')),
                  flush=True)
        eu = m.m.localize_union(L._frame(uid, p), earlier)
        su = sa or a2
        c = cnt['union']
        c['rows'] += 1; c['script'] += su; c['engine'] += eu.debug['union'] is not None
        c['differ'] += su != (eu.debug['union'] is not None)
        c['mode_differ'] += (eu.debug['union'] == 'earlier') != ((not sa) and a2)
        c['from_earlier'] += eu.debug['union'] == 'earlier'
        if eu.debug['union'] is not None:              # the answer pose is the pose of the mode that answers
            ref = e1 if eu.debug['union'] == 'single' else e2
            c.setdefault('pose_differ', 0)
            c['pose_differ'] += not np.array_equal(eu.T_map_lidar, ref.T_map_lidar)
    cnt['single']['lm_values_equal_regression_rows'] = int(same_as_regression)
    res[data] = cnt
    print(data, json.dumps(cnt), flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
