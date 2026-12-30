"""Engine decision of 2026-12-30 (docs/boreas_log.md), check: the engine's decision (map_statistics.MapStatistics.decide_many, union_decision) against the
scripts' decision (variant V3 of f_from_map = decide_f with the tails of the map views) on the stored DEVELOPMENT rows
of f_from_map (single scan and earlier scans) and the union of the Road Trip development routes (single and earlier
scans of the same frames, rule of final_calibrated.union / rt_all). Evaluation side; no engine run."""
import sys
from pathlib import Path
import numpy as np
W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W / 'src'))
sys.path.insert(0, str(W / 'scripts' / 'proof'))
import pandas as pd
import f_from_map as FM
from ellipse_recog.core import map_statistics as MS

_ST = {}


def stats(m, acc):
    k = (m.name, acc)
    if k not in _ST:
        _ST[k] = MS.MapStatistics(m.v[:, 0], m.v[:, 1], m.v[:, 2], MS.MIN_VIEWS_ACC if acc else MS.MIN_VIEWS)
    return _ST[k]


def engine(g, acc):
    n = len(g['acc2'])
    ans = np.zeros(n, bool)
    sc = np.full(n, -np.inf)
    for i, m in enumerate(g['maps']):
        if m is None:
            continue
        s, gg, o = g['raw'][i]
        d = stats(m, acc).decide(s, gg, o)
        ans[i], sc[i] = d['answer'], d['score']
    return ans, sc


checks = []
groups = FM.rt_groups(checks) + FM.car_dev_groups(checks)
tot = {}
per = {}
for g in groups:
    FM.evaluate(g)
    v3 = FM.decide(g['acc2'], g['S'], g['G'], g['O'], g['F'], np.where(np.isfinite(g['Fc']), g['Fc'], -np.inf))['V3']
    acc = 'accumulated' in g['name']
    eng, sc = engine(g, acc)
    kind = 'earlier scans' if acc else 'single scan'
    t = tot.setdefault(kind, dict(rows=0, script_answers=0, engine_answers=0, differ=0, score_ge3_differ=0))
    t['rows'] += len(v3)
    t['script_answers'] += int(v3.sum())
    t['engine_answers'] += int(eng.sum())
    t['differ'] += int((v3 != eng).sum())
    t['score_ge3_differ'] += int(((sc >= 3) != eng).sum())     # the score sweep at 3 gives the decision
    per[g['name']] = (v3, eng)
    print(f"{g['name']}: rows {len(v3)}, script {int(v3.sum())}, engine {int(eng.sum())}, differ {int((v3 != eng).sum())}")

# union on the Road Trip development routes: single rows and earlier-scan rows of the same frames, in the order of
# final_calibrated.rt_all (set, seq, frame / i)
x = pd.read_parquet(FM.FF / 'rows' / 'rt_ours_uf3.parquet')
a = pd.read_parquet(FM.FF / 'rows' / 'rt_ours_ufa3.parquet')
u = dict(rows=0, script_answers=0, engine_answers=0, differ=0, mode_differ=0, from_earlier=0)
for st, key in FM.DEV_RT.items():
    h = x[x['set'] == st].reset_index(drop=True)
    k = a[a['set'] == st].reset_index(drop=True)
    m1 = FM.mapstat(key, [FM.OBJ / f'{key}_views.npz'])
    m2 = FM.mapstat(key + '_acc', [FM.FF / 'rt_stats' / f'{key}_f3_accrw.npz'], window=True)
    hs = h.sort_values(['seq', 'frame'], kind='stable').reset_index(drop=True)
    ks = k.sort_values(['seq', 'i'], kind='stable').reset_index(drop=True)
    assert len(hs) == len(ks) and (hs['seq'].to_numpy() == ks['seq'].to_numpy()).all()
    assert np.allclose(hs['d_map'], ks['d_map'])
    # script: V3 per mode from the stored values (as final_calibrated: acc2 & Fc >= 3), union a1 | a2, use2 = ~a1 & a2
    def v3(df, m, acc2col):
        acc2 = df[acc2col].to_numpy(bool)
        F = MS.fisher(df['S'].to_numpy(float), df['O'].to_numpy(float))
        Fc = m.Fc(F)
        return acc2 & (np.where(np.isfinite(Fc), Fc, -np.inf) >= FM.L3 - 1e-12)
    a1, a2 = v3(hs, m1, 'acc'), v3(ks, m2, 'accept2')
    use2 = ~a1 & a2
    st1, st2 = stats(m1, False), stats(m2, True)
    for i in range(len(hs)):
        d1 = st1.decide(*hs.loc[i, ['s', 'g', 'o']].to_numpy(float))
        d2 = st2.decide(*ks.loc[i, ['s', 'g', 'o']].to_numpy(float))
        mode, d = MS.union_decision(d1, d2)
        e = mode is not None
        u['rows'] += 1
        u['script_answers'] += int(a1[i] | a2[i])
        u['engine_answers'] += int(e)
        u['differ'] += int(e != bool(a1[i] | a2[i]))
        u['mode_differ'] += int((mode == 'earlier') != bool(use2[i]))
        u['from_earlier'] += int(mode == 'earlier')
tot['union (Road Trip development routes)'] = u
for k, v in tot.items():
    print(k, v)
