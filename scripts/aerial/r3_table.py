"""Counts of the held-out runs and of the NaN-fix comparison on tune (brief "report3", docs/sat_report3.md), all from
the per-query files; labels are from the evaluation only (found = within 10 m and 5 deg of the truth, wrong place =
beyond 50 m, near = the rest).

    env -u PYTHONPATH uv run python scripts/aerial/r3_table.py report 0|3     # held-out runs, single images | strips
    env -u PYTHONPATH uv run python scripts/aerial/r3_table.py fixcmp 0|3     # TUNE: list A and the merged list, old
                                                                               # (NaN defect) against fixed
    env -u PYTHONPATH uv run python scripts/aerial/r3_table.py fix625         # TUNE, 625 km2, single images

Per list: true place among the best 100 / 300 of the tail-ordered list (ORACLE); image check (frozen gradient rule)
found / near / wrong place / control acceptances at N = 100 and 300 (control: the list of the same run without the
flight pieces); the same after the RoMa stage (n3 > 16); the geometry-only rule at 8 bins (found / near / wrong place /
control answers); voting candidates and engine time per query (medians; a merged list: the per-query sum of its two
runs). Then every near answer, wrong place and control acceptance with frame, position and heading error and image
score. Writes data/work/demos/aerial/r3_logs/table_<mode>_s<strip>.md.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from ellipse_recog.aerial.data import OUT

RES = f'{OUT}/results'
ROMA = f'{OUT}/imgcheck/roma'
THR_N3 = 16
R3 = 'r3-report-B24.8km-P5o200'


def ang(a, b):
    return np.degrees(np.abs((np.asarray(a) - b + np.pi) % (2 * np.pi) - np.pi))


def per_frame(csvs, col, scale=1.0):
    """Per-query sum of a column over the runs of a list (one CSV per run), indexed by frame."""
    s = None
    for c in csvs:
        v = pd.read_csv(f'{RES}/{c}').set_index('frame')[col].astype(float) * scale
        s = v if s is None else s.add(v, fill_value=np.nan)
    return s


def list_row(name, lst, ic_id, truth_tag, st, runs, geo=None):
    """One row: lst = the tail-ordered list (results/...npz), ic_id = the image-check id (control: <id without
    -ordnfa>-nim-ordnfa), truth_tag = the piece run whose queries.npz holds the truth, runs = the g512 CSVs of the runs
    of the list (candidates, time), geo = the run id prefix of the geometry-only CSVs (-g8-s<st>[-nim].csv) or None."""
    qz = np.load(f'{OUT}/pieces_runs/{truth_tag}/s{st}/queries.npz')
    fr, tt = qz['frame'], qz['t']
    ht = np.arctan2(qz['R'][:, 1, 0], qz['R'][:, 0, 0])
    z = np.load(f'{RES}/{lst}')
    assert np.array_equal(z['frame'], fr), (lst, truth_tag)
    ok = z['count'] >= 0
    d = np.hypot(*(z['t'][:, :, :2] - tt[:, None, :]).transpose(2, 0, 1))
    istrue = ok & (d <= 10) & (ang(z['head'], ht[:, None]) <= 5)
    first = np.array([np.flatnonzero(r)[0] if r.any() else 10 ** 6 for r in istrue])
    cov = [int((first < n).sum()) for n in (100, 300)]
    cid = ic_id[:-len('-ordnfa')] + '-nim-ordnfa'
    key = ''.join(c for c in ic_id if c.isalnum())
    rp = f'{ROMA}/scores_h1000_{ic_id}.csv'
    rs = pd.read_csv(rp) if os.path.exists(rp) else None
    cells, rcells, detail = [], [], []
    for n in (100, 300):
        df = pd.read_csv(f'{RES}/ic-h1000-{ic_id}-gpu05-mean_z-thrall100-n{n}.csv')
        cf = pd.read_csv(f'{RES}/ic-h1000-{cid}-gpu05-mean_z-thrall100-n{n}.csv')
        assert np.array_equal(df.frame.values, fr) and np.array_equal(cf.frame.values, fr)
        assert int(df.true_in_N.sum()) == cov[0 if n == 100 else 1], (int(df.true_in_N.sum()), cov)
        cells.append(f'{int(df.found.sum())} / {int(df.near.sum())} / {int(df.wrong_place.sum())} / '
                     f'{int(cf.wrong_place.sum())}')
        n3, n3c = {}, {}
        if rs is not None:
            a = rs[rs.set == f'{key}a{n}ordnfa']
            c = rs[rs.set == f'{key}c{n}ordnfa']
            assert len(a) == int(df.accepted.sum()) and len(c) == int(cf.accepted.sum())
            kept = a[a.n3 > THR_N3]
            rcells.append(f'{int((kept.label == 1).sum())} / {int((kept.label == -1).sum())} / '
                          f'{int((kept.label == 0).sum())} / {int((c.n3 > THR_N3).sum())}')
            n3, n3c = dict(zip(a.frame, a.n3)), dict(zip(c.frame, c.n3))
        else:
            rcells.append('-')
        for _, r in df[df.near | df.wrong_place].iterrows():
            detail.append(f'| {name} | image check N = {n} | {"near" if r.near else "wrong place"} | {r.frame} | '
                          f'{r.te:.2f} | {r.re:.2f} | {r.best_score:.3f} | {n3.get(r.frame, "-")} |')
        for _, r in cf[cf.wrong_place].iterrows():
            detail.append(f'| {name} | control N = {n} | control acceptance | {r.frame} | {r.te:.2f} | {r.re:.2f} | '
                          f'{r.best_score:.3f} | {n3c.get(r.frame, "-")} |')
    geo_cell = '-'
    if geo:
        g8 = pd.read_csv(f'{RES}/{geo}-g8-s{st}.csv')
        g8n = pd.read_csv(f'{RES}/{geo}-g8-s{st}-nim.csv')
        assert sorted(g8.frame) == sorted(fr.tolist())
        geo_cell = (f'{int(g8.found.sum())} / {int(g8.near.sum())} / {int(g8.wrong_place.sum())} / '
                    f'{int(g8n.answered.sum())}')
        for _, r in g8[g8.near | g8.wrong_place].iterrows():
            detail.append(f'| {name} | geometry only (8 bins) | {"near" if r.near else "wrong place"} | {r.frame} | '
                          f'{r.te:.2f} | {r.re:.2f} | - | - |')
        for _, r in g8n[g8n.answered].iterrows():
            detail.append(f'| {name} | geometry only, control | control answer | {r.frame} | {r.te:.2f} | '
                          f'{r.re:.2f} | - | - |')
    cand = per_frame(runs, 'candidates_dir').loc[fr]
    sec = per_frame(runs, 'engine_ms', 1e-3).loc[fr]
    assert cand.notna().all()
    row = (f'| {name} | {cov[0]} / {cov[1]} | {cells[0]} | {cells[1]} | {rcells[0]} | {rcells[1]} | {geo_cell} | '
           f'{np.median(cand) / 1e6:.1f} M | {np.median(sec):.1f} s |')
    return row, detail


def rows_report(st):
    s = 's0' if st == 0 else 's7'
    tags = (f'r3_h24800_p5o200_k2-{s}', f'r3_h24800_p5o200_{"t12q4k" if st == 0 else "t12q8k"}-{s}')
    A, B, M = (f'{R3}-{x}-{s}' for x in ('k2', 't12', 'mrr'))
    ga, gb = f'{A}-g512-s{st}.csv', f'{B}-g512-s{st}.csv'
    return [('A pairs (k2-rel01-key)', f'pc-hyp1000-{A}-g512-s{st}-ordnfa.npz', f'{A}-g512-s{st}-ordnfa', tags[0], [ga], A),
            ('B triples, 12 query neighbours', f'pc-hyp1000-{B}-g512-s{st}-ordnfa.npz', f'{B}-g512-s{st}-ordnfa', tags[1],
             [gb], B),
            ('A + B rank merge', f'pc-hyp1000-{M}-g512-s{st}-ordnfa.npz', f'{M}-g512-s{st}-ordnfa', tags[0], [ga, gb], None)]


def rows_fixcmp(st):
    if st == 0:
        ao, af = 'tk-tune-B24.8km-P5o200-k2-rel01-key-all', 'tk-tune-B24.8km-P5o200-k2-rel01-key-all-fix'
        to, tf = 'tk_h24800_p5o200_k2-rel01-key-all', 'tk_h24800_p5o200_k2-rel01-key-all-fix'
        gb = 'ky-tune-B24.8km-P5o200-dircd12k-h25-kbL-t12q4k-g512-s0.csv'
        mo, mf = 'tk-tune-B24.8km-P5o200-mergedrrk2t12', 'tk-tune-B24.8km-P5o200-mergedrrk2t12-fix'
        ia_o, ia_f, im_o, im_f = (f'{ao}-g512-s0-ordnfa', 'tk2460-k2fix-g512-s0-ordnfa', 'tk2460-mrrk2t12-g512-s0-ordnfa',
                                  'tk2460-mrrk2t12fix-g512-s0-ordnfa')
    else:
        ao, af = 'tk-tune-B24.8km-P5o200-k2-rel01-key-s7', 'tk-tune-B24.8km-P5o200-k2-rel01-key-s7-fix'
        to, tf = 'tk_h24800_p5o200_k2-rel01-key-s3', 'tk_h24800_p5o200_k2-rel01-key-s3-fix'
        gb = 'tk-tune-B24.8km-P5o200-dircd12kq8k-t12-kbL-g512-s3.csv'
        mo, mf = 'tk-tune-B24.8km-P5o200-s7-mergedrrk2t12', 'tk-tune-B24.8km-P5o200-s7-mergedrrk2t12-fix'
        ia_o, ia_f, im_o, im_f = ('tk2460s-k2-g512-s3-ordnfa', 'tk2460s-k2fix-g512-s3-ordnfa',
                                  'tk2460s-mrrk2t12-g512-s3-ordnfa', 'tk2460s-mrrk2t12fix-g512-s3-ordnfa')
    return [('A pairs, old (NaN defect)', f'pc-hyp1000-{ao}-g512-s{st}-ordnfa.npz', ia_o, to, [f'{ao}-g512-s{st}.csv'], ao),
            ('A pairs, fixed', f'pc-hyp1000-{af}-g512-s{st}-ordnfa.npz', ia_f, tf, [f'{af}-g512-s{st}.csv'], af),
            ('A + B rank merge, old', f'pc-hyp1000-{mo}-g512-s{st}-ordnfa.npz', im_o, to, [f'{ao}-g512-s{st}.csv', gb], None),
            ('A + B rank merge, fixed', f'pc-hyp1000-{mf}-g512-s{st}-ordnfa.npz', im_f, tf, [f'{af}-g512-s{st}.csv', gb],
             None)]


def rows_fix625():
    ao, af = 'tk-tune-B12.5km-P5-k2-rel01-key', 'tk-tune-B12.5km-P5-k2-rel01-key-fix'
    to, tf = 'tk_h12500_p5_k2-rel01-key', 'tk_h12500_p5_k2-rel01-key-fix'
    gb = 'ky-tune-B12.5km-P5-dircd12k-h25-kbL-t12q4k-g512-s0.csv'
    mf = 'tk-tune-B12.5km-P5-mergedrrk2t12-fix'
    return [('A pairs, old (NaN defect)', f'pc-hyp1000-{ao}-g512-s0-ordnfa.npz', 'tk625-k2-g512-s0-ordnfa', to,
             [f'{ao}-g512-s0.csv'], ao),
            ('A pairs, fixed', f'pc-hyp1000-{af}-g512-s0-ordnfa.npz', 'tk625-k2fix-g512-s0-ordnfa', tf,
             [f'{af}-g512-s0.csv'], af),
            ('A + B rank merge, fixed', f'pc-hyp1000-{mf}-g512-s0-ordnfa.npz', 'tk625-mrrk2t12fix-g512-s0-ordnfa', tf,
             [f'{af}-g512-s0.csv', gb], None)]


def main():
    mode, st = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rows = {'report': lambda: rows_report(st), 'fixcmp': lambda: rows_fixcmp(st), 'fix625': rows_fix625}[mode]()
    part = 'report part' if mode == 'report' else 'TUNE part, NaN fix of the pair key'
    size = '625 km2' if mode == 'fix625' else '2,460 km2'
    out = [f'# {part}, {size}, {"single images" if st == 0 else "strips of 7"} (counts from the per-query files)', '',
           '| List | True in best 100 / 300 (ORACLE) | Image check N = 100: found / near / wrong / control acc. | '
           'N = 300 | With RoMa N = 100 | With RoMa N = 300 | Geometry only (8 bins): found / near / wrong / control '
           'answers | Voting candidates per query (median) | Engine time per query (median) |',
           '|---|---|---|---|---|---|---|---|---|']
    detail = []
    for name, lst, ic_id, tag, runs, geo in rows:
        r, d = list_row(name, lst, ic_id, tag, st, runs, geo)
        out.append(r)
        detail += d
    out += ['', 'Near answers, wrong places and control acceptances (te = position error in m, re = heading error in '
            'deg, score = image score of the chosen hypothesis, n3 = RoMa matches that agree with the pose):', '',
            '| List | Decision | Kind | Frame | te | re | Score | n3 |', '|---|---|---|---|---|---|---|---|'] + \
        (detail or ['| - | - | none | - | - | - | - | - |'])
    text = '\n'.join(out)
    print(text)
    os.makedirs(f'{OUT}/r3_logs', exist_ok=True)
    open(f'{OUT}/r3_logs/table_{mode}_s{st}.md', 'w').write(text + '\n')


if __name__ == '__main__':
    main()
