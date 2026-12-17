"""Vote over time: tables of the document from vt_eval outputs (reads the truth through the step files).

  vt_report.py --steps name [...] --rows tag=label [...] [--conf tag] [--thr-from dev] -> markdown on stdout

Per group (dev / held / test): answered share, median and 90% error over the answered steps, share of the walked time
within 1 / 2 / 5 m (no answer = not within), median heading error. Per scene (dev + held). Confidence: the lowest
threshold on the development steps with < 1% of the accepted time beyond 5 m, applied to every group.
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

import vt_common as V


def st(E):
    e = E.err.to_numpy()
    a = np.isfinite(e)
    n = len(e)
    if not n:
        return {}
    return dict(ans=a.mean(), med=np.median(e[a]) if a.any() else np.nan,
                p90=np.quantile(e[a], 0.9) if a.any() else np.nan, w1=(e[a] <= 1).sum() / n,
                w2=(e[a] <= 2).sum() / n, w5=(e[a] <= 5).sum() / n,
                h=np.nanmedian(E.herr) if np.isfinite(E.herr).any() else np.nan)


def f(x, d=2, pct=False):
    if x is None or not np.isfinite(x):
        return '-'
    return f'{100 * x:.0f}%' if pct else f'{x:.{d}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', nargs='+', required=True)
    ap.add_argument('--rows', nargs='+', required=True)
    ap.add_argument('--conf', nargs='*', default=[])
    ap.add_argument('--scene', nargs='*', default=[])
    a = ap.parse_args()
    D = pd.concat([pd.read_csv(V.OUT / f'steps_{s}.csv.gz') for s in a.steps])
    rows = [r.split('=', 1) for r in a.rows]
    print('| Row | Group | Answered | Median (m) | 90% (m) | Within 1 m | Within 2 m | Within 5 m | Heading median (deg) |')
    print('|---|---|---|---|---|---|---|---|---|')
    for g in ('dev', 'held', 'test'):
        for tag, lab in rows:
            E = D[(D.tag == tag) & (D.group == g)]
            if not len(E):
                continue
            s = st(E)
            print(f"| {lab} | {g} | {f(s['ans'], pct=True)} | {f(s['med'])} | {f(s['p90'])} | {f(s['w1'], pct=True)} | "
                  f"{f(s['w2'], pct=True)} | {f(s['w5'], pct=True)} | {f(s['h'], 1)} |")
    print()
    print('Per run (median m / within 2 m):')
    print()
    seqs = [s for s in V.DEV + V.HELD + V.TEST if s in set(D.seq)]
    print('| Row | ' + ' | '.join(f'{s} ({V.GROUP[s]})' for s in seqs) + ' |')
    print('|---|' + '---|' * len(seqs))
    for tag, lab in rows:
        c = []
        for s in seqs:
            E = D[(D.tag == tag) & (D.seq == s)]
            x = st(E) if len(E) else {}
            c.append(f"{f(x.get('med', np.nan), 1)} / {f(x.get('w2', np.nan), pct=True)}" if x else '-')
        print(f'| {lab} | ' + ' | '.join(c) + ' |')
    if a.scene:
        print()
        sc = ['lane', 'square', 'street', 'park', 'covered']
        print('Per scene (development and held-out runs; median m / within 2 m / minutes):')
        print()
        print('| Row | ' + ' | '.join(sc) + ' |')
        print('|---|' + '---|' * len(sc))
        for tag, lab in rows:
            if tag not in a.scene:
                continue
            c = []
            for x in sc:
                E = D[(D.tag == tag) & (D.scene == x) & D.group.isin(['dev', 'held'])]
                s = st(E) if len(E) else {}
                c.append(f"{f(s.get('med', np.nan), 1)} / {f(s.get('w2', np.nan), pct=True)} / {len(E) / 60:.0f}"
                         if s else '-')
            print(f'| {lab} | ' + ' | '.join(c) + ' |')
    for tag in a.conf:
        print()
        E = D[(D.tag == tag) & np.isfinite(D.err) & np.isfinite(D.conf)]
        dv = E[E.group == 'dev'].sort_values('conf', ascending=False)
        bad = (dv.err > 5).cumsum().to_numpy() / np.arange(1, len(dv) + 1)
        ok = np.flatnonzero(bad < 0.01)
        thr = float(dv.conf.to_numpy()[ok[-1]]) if len(ok) else np.inf
        print(f'Confidence of {tag}: threshold {thr:.3f} (lowest on dev with < 1% of accepted time beyond 5 m)')
        print()
        print('| Group | Accepted share of walked time | Accepted beyond 5 m | Accepted within 2 m | '
              'Not accepted within 2 m | AUC (within 2 m against beyond 5 m) |')
        print('|---|---|---|---|---|---|')
        for g in ('dev', 'held', 'test'):
            A = D[(D.tag == tag) & (D.group == g)]
            if not len(A):
                continue
            Ef = A[np.isfinite(A.err) & np.isfinite(A.conf)]
            acc = Ef.conf >= thr
            pos, neg = Ef.conf[Ef.err <= 2].to_numpy(), Ef.conf[Ef.err > 5].to_numpy()
            auc = np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]) \
                if len(pos) and len(neg) else np.nan
            print(f'| {g} | {f(acc.sum() / len(A), pct=True)} | {f((Ef.err[acc] > 5).mean() if acc.any() else np.nan, pct=True)} | '
                  f'{f((Ef.err[acc] <= 2).mean() if acc.any() else np.nan, pct=True)} | '
                  f'{f((Ef.err[~acc] <= 2).mean() if (~acc).any() else np.nan, pct=True)} | {f(auc)} |')


if __name__ == '__main__':
    main()
