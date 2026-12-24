"""Tables of docs/odo_fix.md: bad windows and accumulated-query counts, stored odometry against variant A.

  report.py windows SET...           bad windows (share), path error per window, per set and direction
  report.py acc ROUTE [TAG...]       found / near / wrong / no answer, stored row against the re-run with A, on the same
                                     queries, per direction
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'scripts' / 'fp_audit'))
import evaluate as E  # noqa: E402
import fp_frames as F  # noqa: E402

LABS = ['found', 'near', 'wrong', 'none']


def windows(sets):
    print('| Set | Direction | windows | bad, stored | bad, A | median path error, stored / A (m) |')
    print('|---|---|---|---|---|---|')
    b, a = (pd.read_pickle(E.EV / f'windows_{v}.pkl') for v in ('base', 'A'))
    m = b.merge(a, on=['set', 'seq', 'stamp'], suffixes=('_b', '_a'))
    for s in sets:
        for d in ('same', 'opposite', 'all'):
            x = m[m['set'] == s]
            if d != 'all':
                x = x[x['direction_b'] == d]
            if not len(x):
                continue
            n = len(x)
            print(f"| {s} | {d} | {n} | {int((x['max_off_b'] > 2).sum())} ({100 * (x['max_off_b'] > 2).mean():.1f} %) | "
                  f"{int((x['max_off_a'] > 2).sum())} ({100 * (x['max_off_a'] > 2).mean():.1f} %) | "
                  f"{x['path_err_b'].median():.2f} / {x['path_err_a'].median():.2f} |")


def acc(route, tags):
    f = F.load()
    st = f[(f['row'] == 'ours_ufa') & (f['set'] == E.SETOF[route])][['seq', 'stamp', 'lab', 'direction']].rename(columns={'direction': 'dir_s'})
    st = st.assign(stamp=st['stamp'].astype('int64'))
    for tag in tags:
        x = pd.read_pickle(E.EV / f'acc_{route}_A{tag}.pkl')
        m = x.merge(st, on=['seq', 'stamp'], how='inner')
        m['lab_s'] = m['lab'].where(m['lab'].isin(LABS[:3]), 'none')
        m['lab_a'] = m['label'].where(m['label'].isin(LABS[:3]), 'none')
        print(f'\n{route} {tag or "(all queries)"}: {len(m)} queries')
        print('| Direction | stored: found / near / wrong / no answer | A: found / near / wrong / no answer |')
        print('|---|---|---|')
        for d in ('same', 'opposite', 'all'):
            y = m if d == 'all' else m[m['dir_s'] == d]
            if not len(y):
                continue
            cs = ' / '.join(str(int((y['lab_s'] == k).sum())) for k in LABS)
            ca = ' / '.join(str(int((y['lab_a'] == k).sum())) for k in LABS)
            print(f'| {d} | {cs} | {ca} |')
        w = m[(m['lab_s'] == 'wrong') | (m['lab_a'] == 'wrong')]
        for _, r in w.iterrows():
            print(f"    wrong in one of the two: {r['seq']} {r['stamp']} stored {r['lab_s']} ({r.get('te', float('nan')):.1f} m now) A {r['lab_a']}")




def estimate(route):
    """Whole-route counts with A: stored counts plus the measured change on the queries with a bad stored window plus
    the change on the fixed-seed sample of the other queries, scaled to their number (per direction)."""
    f = F.load()
    st = f[(f['row'] == 'ours_ufa') & (f['set'] == E.SETOF[route])][['seq', 'stamp', 'lab', 'direction']]
    st = st.assign(stamp=st['stamp'].astype('int64'), lab=st['lab'].where(st['lab'].isin(LABS[:3]), 'none'))
    w = pd.read_pickle(E.EV / 'windows_base.pkl')[['seq', 'stamp', 'max_off']]
    st = st.merge(w, on=['seq', 'stamp'], how='left')
    st['bad'] = st['max_off'] > 2
    print(f'\n{route}: whole route, stored against A (estimate)')
    print('| Direction | queries | stored: found / near / wrong / no answer | A: found / near / wrong / no answer (estimate) |')
    print('|---|---|---|---|')
    parts = {}
    for tag in ('_bad', '_sample'):
        x = pd.read_pickle(E.EV / f'acc_{route}_A{tag}.pkl')[['seq', 'stamp', 'label']]
        parts[tag] = st.merge(x, on=['seq', 'stamp'])
    for d in ('same', 'opposite', 'all'):
        s = st if d == 'all' else st[st['direction'] == d]
        if not len(s):
            continue
        b = parts['_bad'] if d == 'all' else parts['_bad'][parts['_bad']['direction'] == d]
        g = parts['_sample'] if d == 'all' else parts['_sample'][parts['_sample']['direction'] == d]
        g = g[~g['bad']]
        ng = int((~s['bad']).sum())
        out = []
        for k in LABS:
            base = int((s['lab'] == k).sum())
            db = int((b['label'].where(b['label'].isin(LABS[:3]), 'none') == k).sum()) - int((b['lab'] == k).sum())
            dg = ((g['label'].where(g['label'].isin(LABS[:3]), 'none') == k).sum() - (g['lab'] == k).sum()) * ng / max(len(g), 1)
            out.append((base, base + db + dg))
        print(f"| {d} | {len(s)} | {' / '.join(str(a) for a, _ in out)} | {' / '.join(f'{b:.0f}' for _, b in out)} |")


if __name__ == '__main__':
    if sys.argv[1] == 'windows':
        windows(sys.argv[2:])
    elif sys.argv[1] == 'estimate':
        estimate(sys.argv[2])
    else:
        acc(sys.argv[2], sys.argv[3:] or [''])
