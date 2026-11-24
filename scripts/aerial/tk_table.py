"""Table of k-tuple runs (brief "tuples"; tune part only), recomputed from the per-query files and the lists.

    env -u PYTHONPATH uv run python scripts/aerial/tk_table.py <tag>:<run id>[:<run id of the tail list>] [...]
        [--md out.md] [--csv out.csv] [--subset-of <tag>]

Per run: numbers of the form, candidates per query (median; enumerated = lookup output, voting = after the test),
fits, engine time per query (median, sum over the pieces, under load), GPU peak; today's rule at 8 bins per piece:
found / near / wrong place, control answers; ORACLE: the true place (10 m, 5 deg) among the first 100 / 300 hypotheses
of the merged list in count order (pc-hyp1000-<run>-g512-s0.npz) and in tail order (...-ordnfa.npz), and the true group
among the verified groups at all (512 bins per piece).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

OUT = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work') + '/demos/aerial'
RES = f'{OUT}/results'


def heading(R):
    return math.atan2(R[1, 0], R[0, 0])


def coverage(path: str, qz, ns=(1, 100, 300, 1000), frames=None) -> dict:
    if not os.path.exists(path):
        return {n: None for n in ns}
    z = np.load(path)
    fr = list(qz['frame'])
    out = {n: 0 for n in ns}
    for k, f in enumerate(z['frame']):
        if frames is not None and int(f) not in frames:
            continue
        j = fr.index(f)
        t, h = z['t'][k, :, :2], z['head'][k]
        ok = np.isfinite(h)
        d = np.hypot(*(t - qz['t'][j]).T)
        a = np.degrees(np.abs((h - heading(qz['R'][j]) + np.pi) % (2 * np.pi) - np.pi))
        tr = ok & (d <= 10.0) & (a <= 5.0)
        pos = np.flatnonzero(tr)
        for n in ns:
            out[n] += int(len(pos) > 0 and pos[0] < n)
    return out


def row(tag: str, rid: str, strip: int = 0, frames=None, tail_rid: str | None = None) -> dict:
    meta = json.load(open(f'{OUT}/pieces_runs/{tag}/meta.json'))
    qz = np.load(f'{OUT}/pieces_runs/{tag}/s{strip}/queries.npz')
    sub = (lambda d: d[d.frame.isin(frames)]) if frames is not None else (lambda d: d)
    km2 = (2 * meta['half'] / 1000) ** 2
    r = dict(run=rid, map_km2=round(km2), form=meta.get('form', 'k3-fit'), numbers=meta.get('form_numbers', 6),
             queries=len(qz['frame']) if frames is None else int(np.isin(qz['frame'], list(frames)).sum()))
    g8 = f'{RES}/{rid}-g8-s{strip}.csv'
    g512 = f'{RES}/{rid}-g512-s{strip}.csv'
    if os.path.exists(g8):
        d = sub(pd.read_csv(g8))
        r.update(found=int(d.found.sum()), near=int(d.near.sum()), wrong=int(d.wrong_place.sum()),
                 enumerated=float(d.candidates.median()), voting=float(d.candidates_dir.median()),
                 fits=float(d.fits.median()), ms=float(d.engine_ms.median()), gpu_mb=float(d.gpu_peak_mb.max()),
                 pieces=int(d.pieces.max()))
    for c in (f'{RES}/{rid}-g8-s{strip}-nim.csv', f'{RES}/{rid}-nimmap-g8-s{strip}.csv'):
        if os.path.exists(c):
            r['control_answers'] = int(sub(pd.read_csv(c)).answered.sum())
    if os.path.exists(g512):
        d = sub(pd.read_csv(g512))
        r['true_verified'] = int((d.true_rank >= 0).sum())
    cnt = coverage(f'{RES}/pc-hyp1000-{rid}-g512-s{strip}.npz', qz, frames=frames)
    tail = coverage(f'{RES}/pc-hyp1000-{tail_rid or rid}-g512-s{strip}-ordnfa.npz', qz, frames=frames)
    for n in (1, 100, 300, 1000):
        r[f'count_{n}'] = cnt[n]
        r[f'tail_{n}'] = tail[n]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='tag:run id')
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--csv', default=None)
    ap.add_argument('--md', default=None)
    ap.add_argument('--subset-of', default=None, help='tag whose queries (frames) restrict every row')
    a = ap.parse_args()
    frames = None
    if a.subset_of:
        q = f'{OUT}/pieces_runs/{a.subset_of}/s{a.strip}/queries.npz'
        if not os.path.exists(q):                      # a run still going: the frames of its first piece file
            import glob
            q = sorted(glob.glob(f'{OUT}/pieces_runs/{a.subset_of}/s{a.strip}/0*.npz'))[0]
        frames = set(int(f) for f in np.load(q)['frame'])
    rows = []
    for s in a.runs:
        tag, rid, *tl = s.split(':')
        try:
            rows.append(row(tag, rid, a.strip, frames, tl[0] if tl else None))
        except FileNotFoundError as e:
            print(f'{s}: {e}')
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    print(df.to_string(index=False))
    if a.csv:
        df.to_csv(a.csv, index=False)
    if a.md:
        cols = ['map_km2', 'form', 'numbers', 'enumerated', 'voting', 'ms', 'gpu_mb', 'found', 'near', 'wrong',
                'control_answers', 'count_100', 'count_300', 'tail_100', 'tail_300', 'true_verified']
        cols = [c for c in cols if c in df.columns]
        lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
        for _, x in df.iterrows():
            def f(v):
                if isinstance(v, float) and v == v:
                    return f'{v / 1e6:.2f} M' if v >= 1e5 else f'{v:.0f}'
                return str(v)
            lines.append('| ' + ' | '.join(f(x[c]) for c in cols) + ' |')
        open(a.md, 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
