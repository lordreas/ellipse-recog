"""Image check, second stage, step 3: scores of the RoMa matches, separation of the true places from the look-alikes,
threshold on one half of the tune queries counted on the other (brief "imgcheck", docs/sat_imgcheck.md section 7).

    env -u PYTHONPATH uv run python scripts/aerial/ic_roma_eval.py [--out-dir data/work/demos/aerial/imgcheck/roma/out]

Scores of one pair (matches of RoMa between the drone image A and the satellite crop B at the hypothesis pose; the
hypothesis predicts kb = ka + margin): residual r = kb - ka - margin in metres (0.25 m per pixel);
- ``n3``     number of the 5,000 sampled matches with certainty >= 0.5 and |r| <= 3 m;
- ``share3`` n3 divided by the number of matches with certainty >= 0.5;
- ``cert``   mean certainty of all sampled matches (no geometry);
- ``n3med``  like n3 but around the median residual of the confident matches (allows a common shift of the pose).
Per score: the threshold of a half = the largest score of a negative on that half (0 negatives accepted); counted on
the other half: positives kept, negatives accepted. Output: imgcheck/roma/scores.csv and printed tables.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

DIR = '/home/leonard/git/ellipse-recog/data/work/demos/aerial/imgcheck/roma'
G = 0.25
SCORES = ('n3', 'share3', 'cert', 'n3med')


def pair_scores(z, margin_px: float, c0: float = 0.5, r_m: float = 3.0):
    ka, kb, c = z['kpts_a'], z['kpts_b'], z['certainty'].reshape(-1)
    r = (kb - ka - margin_px) * G
    d = np.hypot(r[:, 0], r[:, 1])
    conf = c >= c0
    n3 = int((conf & (d <= r_m)).sum())
    out = dict(n3=n3, share3=n3 / max(int(conf.sum()), 1), cert=float(c.mean()), n_conf=int(conf.sum()))
    if conf.sum() >= 10:
        med = np.median(r[conf], 0)
        dm = np.hypot(*(r - med).T)
        out.update(n3med=int((conf & (dm <= r_m)).sum()), med_e=float(med[0]), med_n=float(med[1]))
    else:
        out.update(n3med=0, med_e=np.nan, med_n=np.nan)
    out.update(ms=float(z['ms']), gpu_peak_mb=float(z['gpu_peak_mb']))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=f'{DIR}/out')
    ap.add_argument('--tag', default='', help='pair list pairs<tag>.csv (ic_roma_prep.py --tag)')
    ap.add_argument('--apply', nargs=2, metavar=('SCORE', 'THR'), default=None,
                    help='a frozen threshold: per set, how many pairs of each label are above it')
    a = ap.parse_args()
    P = pd.read_csv(f'{DIR}/pairs{a.tag}.csv')
    rows = []
    for _, p in P.iterrows():
        f = f'{a.out_dir}/{p["name"]}.npz'
        if not os.path.exists(f):
            continue
        rows.append({**p.to_dict(), **pair_scores(np.load(f), p.margin_px)})
    df = pd.DataFrame(rows)
    df.to_csv(f'{DIR}/scores{a.tag}.csv', index=False)
    print(f'{len(df)} pairs scored of {len(P)}; time per pair median {df.ms.median():.0f} ms, '
          f'GPU peak {df.gpu_peak_mb.max():.0f} MB')
    if a.apply:
        s, thr = a.apply[0], float(a.apply[1])
        df['kept'] = df[s] > thr
        print(f'frozen second stage: {s} > {thr}; label 1 = found, 0 = wrong place, -1 = near')
        print(df.groupby(['set', 'label']).agg(pairs=('kept', 'size'), kept=('kept', 'sum'), min_score=(s, 'min'),
                                                max_score=(s, 'max')).to_string())
        for _, r in df[(df.label == 0) & df.kept].iterrows():
            print('  wrong kept:', r['name'], r[s])
        return
    pos, neg = df[df.label == 1], df[df.label == 0]
    print('\nseparation (all tune pairs): score | positives min / 1st pct / median | negatives median / max | '
          'positives at or below the largest negative')
    for s in SCORES:
        print(f'  {s:7s} | {pos[s].min():.3f} / {pos[s].quantile(0.01):.3f} / {pos[s].median():.3f} | '
              f'{neg[s].median():.3f} / {neg[s].max():.3f} | {int((pos[s] <= neg[s].max()).sum())} of {len(pos)}')
    print('\nthreshold on one half (largest negative), counted on the other: score | thr even / odd | '
          'positives kept (of) | negatives accepted (of)')
    for s in SCORES:
        thr = {h: float(neg[neg.half == h][s].max()) for h in ('even', 'odd')}
        kept = acc = npos = nneg = 0
        for h, o in (('even', 'odd'), ('odd', 'even')):
            kept += int((pos[pos.half == o][s] > thr[h]).sum())
            acc += int((neg[neg.half == o][s] > thr[h]).sum())
            npos += int((pos.half == o).sum())
            nneg += int((neg.half == o).sum())
        print(f'  {s:7s} | {thr["even"]:.3f} / {thr["odd"]:.3f} | {kept} ({npos}) | {acc} ({nneg})')
    print('\nper set (median score of n3, share3):')
    print(df.groupby('set')[['n3', 'share3', 'cert', 'n3med', 'grad_score']].median().round(3).to_string())
    x = df[df.name.str.startswith('n625s3_005866')]
    if len(x):
        print('\nframe 5866 strip look-alike:', x[['name', 'grad_score'] + list(SCORES)].to_string(index=False))


if __name__ == '__main__':
    main()
