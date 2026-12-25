"""Critique check 2 (docs/proof/critique_checks.md): measured false-answer rate against the nominal level, per group
of out-of-map queries, two-test rule at eps 0.1, 0.03, 0.01, 0.003, 0.001; three tests (F >= 3.7) at 1e-3 where
rows with an object count exist. Interval counted by places (single-linkage groups of the true positions, 50 m;
docs/proof/tail_diagnostics_proof.md, code of scripts/proof/tail_proof.py reused).

  crit_rate.py            table (markdown, printed) + docs/proof/figs/critique_rate.png + .json
Stored rows only. Evaluation side (reads the truth positions).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tail_proof as TP  # noqa: E402

ROOT = HERE.parents[1]
FF = ROOT / 'data' / 'work' / 'demos' / 'final_f'
FIG = ROOT / 'docs' / 'proof' / 'figs'
OUT = ROOT / 'data' / 'work' / 'demos' / 'proof' / 'critique'
EPS = (0.1, 0.03, 0.01, 0.003, 0.001)


def lab_frame(d):
    return d.assign(seq=d['seq'].astype(str), frame=d['frame'].astype(int))


def car_F(method):
    """F of the answered car rows (final_f re-run), keyed by (seq, frame, own)."""
    meth = {'ours_uf': 'ours_uf3', 'ours_ufa': 'ours_ufa3'}[method]
    parts = []
    for b in TP.SETS:
        d = pd.read_parquet(FF / 'rows' / f'{b}_{meth}.parquet')
        parts.append(d.assign(set=b)[['set', 'seq', 'frame', 'own', 'acc', 'F']])
    return lab_frame(pd.concat(parts, ignore_index=True))


def line(name, row, d, fm, mn, F3=None, uid=None):
    """d: rows with x, y, grp; fm: rows that can be a false answer; mn: min(S, G); F3: F of the row (NaN where none)."""
    n = len(d)
    rec = dict(group=name, row=row, n=n, scans=int(len(set(uid))) if uid is not None else n)
    for e in EPS:
        acc = fm & (mn >= TP.LEV[e] - 1e-12)
        sz = TP.place_sizes(d, acc)
        de, ci = TP.cluster_ci(sz, n)
        rec[f'{e:g}'] = dict(k=int(acc.sum()), places=len(sz), rate=float(acc.sum() / n), lo=ci[0], hi=ci[1], deff=de)
    if F3 is not None:
        acc = fm & (mn >= 3 - 1e-12)
        if np.isnan(F3[acc]).any():
            raise ValueError(f'{name}: answered row without F')
        acc3 = acc & (np.nan_to_num(F3, nan=-1) >= 3.7 - 1e-12)
        sz = TP.place_sizes(d, acc3)
        de, ci = TP.cluster_ci(sz, n)
        rec['F3'] = dict(k=int(acc3.sum()), places=len(sz), rate=float(acc3.sum() / n), lo=ci[0], hi=ci[1])
    return rec


def single_lines():
    L = TP.lines('ours_uf')
    Fc = car_F('ours_uf')
    out = []
    for nm, keys in (('Car control (six sets)', [k for k in L if k.startswith('control')]),
                     ('Car outside the map (six sets)', [k for k in L if k.startswith('outside')])):
        d = lab_frame(pd.concat([L[k] for k in keys], ignore_index=True))
        d['own'] = d['kind'] != 'control'
        m = d.merge(Fc, on=['set', 'seq', 'frame', 'own'], how='left')
        assert len(m) == len(d)
        out.append(line(nm, 'single', d, TP.false_mask(d), np.minimum(d['S'].to_numpy(float), d['G'].to_numpy(float)),
                        F3=m['F'].to_numpy(float), uid=zip(d['set'], d['seq'], d['frame'])))
    # Road Trip city route beyond 200 m: F from the final_f row
    d = lab_frame(L['rt city'])
    x = lab_frame(pd.read_parquet(FF / 'rows' / 'rt_ours_uf3.parquet'))
    x = x[x['set'] == 'rt_glen'][['seq', 'frame', 'F']]
    m = d.merge(x, on=['seq', 'frame'], how='left')
    assert len(m) == len(d)
    out.append(line('RT city route > 200 m', 'single', d, TP.false_mask(d),
                    np.minimum(d['S'].to_numpy(float), d['G'].to_numpy(float)), F3=m['F'].to_numpy(float),
                    uid=zip(d['seq'], d['frame'])))
    for nm, k in (('RT farm on the freeway map > 200 m', 'rt farm on freeway'), ('Joint maps without the own map, development', 'joint dev'),
                  ('Joint maps without the own map, test', 'joint test')):
        d = L[k]
        uid = zip(d['seq'], d['frame']) if 'joint' not in k else zip(d['qset'], d['seq'], d['frame'])
        out.append(line(nm, 'single', d, TP.false_mask(d), np.minimum(d['S'].to_numpy(float), d['G'].to_numpy(float)), uid=uid))
    out += hard_lines()
    return out


def hard_lines():
    """Hard queries (the own place taken out): S, G written again from the 50 stored hypotheses as in
    tail_proof.cmd_hard; F of final_f/tables/hard.json for the rows that pass S, G at 1e-3."""
    hf = pd.DataFrame(json.loads((FF / 'tables' / 'hard.json').read_text()))
    recs = {'car': [], 'rt': []}
    for f in sorted((TP.BIG / 'hard').glob('scores_*.npz')):
        name = f.stem[len('scores_'):]
        rows = [json.loads(x) for x in (TP.BIG / 'hard' / 'rows' / f'{name}.jsonl').read_text().splitlines()]
        rows = [r for r in rows if r['h'] is not None]
        n = len(rows)
        pos = np.array([np.asarray(r['T']).reshape(4, 4)[:3, 3] for r in rows])
        mkey = np.array([r['mkey'] for r in rows])
        b, l = np.full(n, np.nan), np.full(n, np.nan)
        for i, r in enumerate(rows):
            sc, t = np.asarray(r['h']['score'], float), np.asarray(r['h']['t'], float).reshape(-1, 3)
            ok = np.isfinite(sc) & (np.hypot(t[:, 0] - pos[i, 0], t[:, 1] - pos[i, 1]) > 30.0)
            s, tt = sc[ok][:5], t[ok][:5]
            if len(s):
                j = int(np.argmax(s))
                oth = np.hypot(tt[:, 0] - tt[j, 0], tt[:, 1] - tt[j, 1]) > 5.0
                b[i], l[i] = s[j], s[j] - (s[oth].max() if oth.any() else 0.0)
        S, G = np.zeros(n), np.zeros(n)
        stat, data = rows[0]['stat'], rows[0]['data']
        for mk in np.unique(mkey):
            ii = np.flatnonzero(mkey == mk)
            vb, vl = TP.views(stat, data, mk)
            with np.errstate(all='ignore'):
                S[ii] = -np.log10(TP.tp(np.nan_to_num(b[ii], nan=-np.inf), TP.tail(vb)))
                G[ii] = -np.log10(TP.tp(np.nan_to_num(l[ii], nan=-np.inf), TP.tail(vl)))
        F = np.full(n, np.nan)
        hh = hf[hf['set'] == name]
        for r in hh.itertuples():
            ii = [i for i, x in enumerate(rows) if str(x['seq']) == str(r.seq) and x.get('frame') == r.frame and x['mkey'] == r.mkey]
            F[ii] = r.F
        g = pd.DataFrame(dict(x=pos[:, 0], y=pos[:, 1], grp=name, uid=[str(r.get('uid', (r['seq'], r['frame']))) for r in rows]))
        recs['rt' if name.startswith('rt_') else 'car'].append((g, np.isfinite(b), np.minimum(S, G), F))
    out = []
    for key, nm in (('car', 'Hard queries, six car sets'), ('rt', 'Hard queries, Road Trip (five routes)')):
        g = pd.concat([r[0] for r in recs[key]], ignore_index=True)
        fm = np.concatenate([r[1] for r in recs[key]])
        mn = np.concatenate([r[2] for r in recs[key]])
        F = np.concatenate([r[3] for r in recs[key]])
        out.append(line(nm, 'single', g, fm, mn, F3=F, uid=g['uid']))
    return out


def acc_lines():
    L = TP.lines('ours_ufa')
    Fc = car_F('ours_ufa')
    out = []
    for nm, keys in (('Car control (six sets)', [k for k in L if k.startswith('control')]),
                     ('Car outside the map (six sets)', [k for k in L if k.startswith('outside')])):
        d = lab_frame(pd.concat([L[k] for k in keys], ignore_index=True))
        d['own'] = d['kind'] != 'control'
        m = d.merge(Fc, on=['set', 'seq', 'frame', 'own'], how='left')
        assert len(m) == len(d)
        out.append(line(nm, 'accumulated', d, TP.false_mask(d), np.minimum(d['S'].to_numpy(float), d['G'].to_numpy(float)),
                        F3=m['F'].to_numpy(float), uid=zip(d['set'], d['seq'], d['frame'])))
    # Road Trip city route beyond 200 m, accumulated: stored odometry (audit frames) and A odometry (final_f rows);
    # truth positions from the stored row of the same drive and stamp
    with open(ROOT / 'data' / 'work' / 'demos' / 'fp_audit' / 'frames.pkl', 'rb') as fh:
        f = pickle.load(fh)
    f = f[(f['set'] == 'rt_glen') & (f['row'] == 'ours_ufa')].copy()
    P = np.array([np.asarray(t, float).reshape(4, 4)[:3, 3] for t in f['truth']])
    f['x'], f['y'], f['grp'] = P[:, 0], P[:, 1], 'rt'
    f['stamp'] = f['stamp'].astype(np.int64)
    s = f[f['d_map'] > 200].reset_index(drop=True)
    fm = s['answered'].to_numpy(bool) & (s['te'].to_numpy(float) > 15)   # an answer more than 15 m from the truth
    out.append(line('RT city route > 200 m (stored odometry)', 'accumulated', s, fm,
                    np.minimum(s['S'].to_numpy(float), s['G'].to_numpy(float)), uid=zip(s['seq'], s['stamp'])))
    a = pd.read_parquet(FF / 'rows' / 'rt_ours_ufa3.parquet')
    a = a[(a['set'] == 'rt_glen') & (a['d_map'] > 200)].copy()
    a['stamp'] = a['stamp'].astype(np.int64)
    a = a.merge(f[['seq', 'stamp', 'x', 'y', 'grp']], on=['seq', 'stamp'], how='left').reset_index(drop=True)
    if a['x'].isna().any():
        raise ValueError('A rows without a truth position')
    fm = np.isfinite(a['s'].to_numpy(float)) & (a['te'].to_numpy(float) > 15)
    out.append(line('RT city route > 200 m (A odometry)', 'accumulated', a, fm,
                    np.minimum(a['S'].to_numpy(float), a['G'].to_numpy(float)), F3=a['F'].to_numpy(float),
                    uid=zip(a['seq'], a['stamp'])))
    return out


def fmt(v):
    return f'{v:.2g}' if v else '0'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    res = single_lines() + acc_lines()
    (OUT / 'rate.json').write_text(json.dumps(res, indent=1, default=float))
    print('| Group | query | decisions | distinct scans | ' + ' | '.join(f'eps {e:g}' for e in EPS) + ' | three tests at 1e-3 |')
    print('|---|---|---|---|' + '---|' * len(EPS) + '---|')
    for r in res:
        cells = []
        for e in EPS:
            c = r[f'{e:g}']
            cells.append(f"{c['k']} ({c['places']} pl): {fmt(c['rate'])} [{fmt(c['lo'])}, {fmt(c['hi'])}]")
        c3 = r.get('F3')
        t3 = f"{c3['k']} ({c3['places']} pl): {fmt(c3['rate'])} [{fmt(c3['lo'])}, {fmt(c3['hi'])}]" if c3 else 'no rows'
        print(f"| {r['group']} | {r['row']} | {r['n']} | {r['scans']} | " + ' | '.join(cells) + f' | {t3} |')
    plot(res)


def plot(res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 6))
    cols = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22',
            '#17becf', '#000080', '#a0522d']
    x = np.array(EPS)
    for i, r in enumerate(res):
        col = cols[i % len(cols)]
        acc = r['row'] == 'accumulated'
        k = np.array([r[f'{e:g}']['k'] for e in EPS])
        rate = np.array([r[f'{e:g}']['rate'] for e in EPS])
        hi = np.array([r[f'{e:g}']['hi'] for e in EPS])
        lo = np.array([r[f'{e:g}']['lo'] for e in EPS])
        xx = x * (1.05 ** (i - len(res) / 2))                 # small shift so that the bars do not overlap
        pos = k > 0
        lab = f"{r['group']}, {r['row']}"
        ax.errorbar(xx[pos], rate[pos], yerr=[rate[pos] - np.maximum(lo[pos], 1e-7), hi[pos] - rate[pos]],
                    fmt='s' if acc else 'o', mfc='none' if acc else col, color=col, ms=5, lw=1, capsize=2, label=lab)
        if (~pos).any():
            ax.plot(xx[~pos], hi[~pos], 'v', color=col, mfc='none' if acc else col, ms=5)
    ax.plot([], [], 'v', color='0.3', label='0 false answers: upper end of the interval')
    ax.plot([1e-4, 0.3], [1e-4, 0.3], 'k--', lw=1, label='measured = nominal')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(6e-4, 0.15)
    ax.set_ylim(5e-6, 0.3)
    ax.set_xlabel('nominal level eps (each of the two tests)')
    ax.set_ylabel('false answers per decision')
    ax.set_title('Measured false-answer rate against the nominal level')
    ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / 'critique_rate.png', dpi=150)


if __name__ == '__main__':
    main()
