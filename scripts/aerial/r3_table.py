"""Counts of the held-out runs (brief "report3", docs/sat_report3.md), all from the per-query files; labels are from
the evaluation only (found = within 10 m and 5 deg of the truth, wrong place = beyond 50 m, near = the rest).

    env -u PYTHONPATH uv run python scripts/aerial/r3_table.py 0     # single images
    env -u PYTHONPATH uv run python scripts/aerial/r3_table.py 3     # strips of 7

Per list (A pairs, B triples, merged): true place among the best 100 / 300 of the tail-ordered list (ORACLE); image
check (frozen gradient rule) found / near / wrong place / control acceptances at N = 100 and 300 (control: the list of
the same run without the flight pieces); the same after the RoMa stage (n3 > 16); the geometry-only rule at 8 bins
(found / near / wrong place / control answers); voting candidates and engine time per query (medians; the merged list:
the per-query sum of its two runs). Then every near answer, wrong place and control acceptance with frame, position
and heading error and image score. Writes data/work/demos/aerial/r3_logs/table_s<strip>.md.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

RES = f'{OUT}/results'
ROMA = f'{OUT}/imgcheck/roma'
R = 'r3-report-B24.8km-P5o200'
THR_N3 = 16
LISTS = {0: [('A pairs (k2-rel01-key)', 'k2-s0', 'r3_h24800_p5o200_k2-s0'),
             ('B triples t12q4k', 't12-s0', 'r3_h24800_p5o200_t12q4k-s0'),
             ('A + B rank merge', 'mrr-s0', None)],
         3: [('A pairs (k2-rel01-key)', 'k2-s7', 'r3_h24800_p5o200_k2-s7'),
             ('B triples t12, cap 8,192', 't12-s7', 'r3_h24800_p5o200_t12q8k-s7'),
             ('A + B rank merge', 'mrr-s7', None)]}


def ang(a, b):
    return np.degrees(np.abs((np.asarray(a) - b + np.pi) % (2 * np.pi) - np.pi))


def main():
    st = int(sys.argv[1])
    lists = LISTS[st]
    qz = np.load(f'{OUT}/pieces_runs/{lists[0][2]}/s{st}/queries.npz')
    fr, tt = qz['frame'], qz['t']
    ht = np.arctan2(qz['R'][:, 1, 0], qz['R'][:, 0, 0])
    out = [f'# Held-out runs, report part, 2,460 km2, {"single images" if st == 0 else "strips of 7"} '
           f'({len(fr)} queries; counts from the per-query files)', '',
           '| List | True in best 100 / 300 (ORACLE) | Image check N = 100: found / near / wrong / control acc. | '
           'N = 300 | With RoMa N = 100 | With RoMa N = 300 | Geometry only (8 bins): found / near / wrong / control '
           'answers | Voting candidates per query (median) | Engine time per query (median) |',
           '|---|---|---|---|---|---|---|---|---|']
    detail = []
    per = {}
    for name, run, tag in lists:
        rid = f'{R}-{run}'
        z = np.load(f'{RES}/pc-hyp1000-{rid}-g512-s{st}-ordnfa.npz')
        assert np.array_equal(z['frame'], fr)
        ok = z['count'] >= 0
        d = np.hypot(*(z['t'][:, :, :2] - tt[:, None, :]).transpose(2, 0, 1))
        istrue = ok & (d <= 10) & (ang(z['head'], ht[:, None]) <= 5)
        first = np.array([np.flatnonzero(r)[0] if r.any() else 10 ** 6 for r in istrue])
        cov = [int((first < n).sum()) for n in (100, 300)]
        ident = f'{rid}-g512-s{st}-ordnfa'
        cid = f'{rid}-g512-s{st}-nim-ordnfa'
        key = ''.join(c for c in ident if c.isalnum())
        rs = pd.read_csv(f'{ROMA}/scores_h1000_{ident}.csv')
        cells, rcells = [], []
        for n in (100, 300):
            df = pd.read_csv(f'{RES}/ic-h1000-{ident}-gpu05-mean_z-thrall100-n{n}.csv')
            cf = pd.read_csv(f'{RES}/ic-h1000-{cid}-gpu05-mean_z-thrall100-n{n}.csv')
            assert np.array_equal(df.frame.values, fr) and np.array_equal(cf.frame.values, fr)
            assert int(df.true_in_N.sum()) == cov[0 if n == 100 else 1], (int(df.true_in_N.sum()), cov)
            cells.append(f'{int(df.found.sum())} / {int(df.near.sum())} / {int(df.wrong_place.sum())} / '
                         f'{int(cf.wrong_place.sum())}')
            a = rs[rs.set == f'{key}a{n}ordnfa']
            c = rs[rs.set == f'{key}c{n}ordnfa']
            assert len(a) == int(df.accepted.sum()) and len(c) == int(cf.accepted.sum())
            kept = a[a.n3 > THR_N3]
            rcells.append(f'{int((kept.label == 1).sum())} / {int((kept.label == -1).sum())} / '
                          f'{int((kept.label == 0).sum())} / {int((c.n3 > THR_N3).sum())}')
            n3 = dict(zip(a.frame, a.n3))
            for _, r in df[df.near | df.wrong_place].iterrows():
                detail.append(f'| {name} | image check N = {n} | {"near" if r.near else "wrong place"} | {r.frame} | '
                              f'{r.te:.2f} | {r.re:.2f} | {r.best_score:.3f} | {n3.get(r.frame, "-")} |')
            n3c = dict(zip(c.frame, c.n3))
            for _, r in cf[cf.wrong_place].iterrows():
                detail.append(f'| {name} | control N = {n} | control acceptance | {r.frame} | {r.te:.2f} | {r.re:.2f} | '
                              f'{r.best_score:.3f} | {n3c.get(r.frame, "-")} |')
        if tag is not None:
            g8 = pd.read_csv(f'{RES}/{rid}-g8-s{st}.csv')
            g8n = pd.read_csv(f'{RES}/{rid}-g8-s{st}-nim.csv')
            g512 = pd.read_csv(f'{RES}/{rid}-g512-s{st}.csv')
            assert np.array_equal(g8.frame.values, fr) and np.array_equal(g512.frame.values, fr)
            geo = (f'{int(g8.found.sum())} / {int(g8.near.sum())} / {int(g8.wrong_place.sum())} / '
                   f'{int(g8n.answered.sum())}')
            for _, r in g8[g8.near | g8.wrong_place].iterrows():
                detail.append(f'| {name} | geometry only (8 bins) | {"near" if r.near else "wrong place"} | {r.frame} | '
                              f'{r.te:.2f} | {r.re:.2f} | - | - |')
            for _, r in g8n[g8n.answered].iterrows():
                detail.append(f'| {name} | geometry only, control | control answer | {r.frame} | {r.te:.2f} | '
                              f'{r.re:.2f} | - | - |')
            per[run] = (g512.candidates_dir.values.astype(float), g512.engine_ms.values / 1e3)
            cand, sec = per[run]
        else:
            geo = '-'
            cand = sum(v[0] for v in per.values())
            sec = sum(v[1] for v in per.values())
        out.append(f'| {name} | {cov[0]} / {cov[1]} | {cells[0]} | {cells[1]} | {rcells[0]} | {rcells[1]} | {geo} | '
                   f'{np.median(cand) / 1e6:.1f} M | {np.median(sec):.1f} s |')
    out += ['', 'Near answers, wrong places and control acceptances (te = position error in m, re = heading error in '
            'deg, score = image score of the chosen hypothesis, n3 = RoMa matches that agree with the pose):', '',
            '| List | Decision | Kind | Frame | te | re | Score | n3 |', '|---|---|---|---|---|---|---|---|'] + \
        (detail or ['| - | - | none | - | - | - | - | - |'])
    text = '\n'.join(out)
    print(text)
    os.makedirs(f'{OUT}/r3_logs', exist_ok=True)
    open(f'{OUT}/r3_logs/table_s{st}.md', 'w').write(text + '\n')


if __name__ == '__main__':
    main()
