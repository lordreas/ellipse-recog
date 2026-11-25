"""Merged hypothesis list of two forms (lead's request of 2026-11-25 01:15; brief "tuples"; tune part only): per query
the hypotheses of list A and list B (both in the binomial-tail order of scripts/aerial/pc_order.py, field ``score``),
ordered by the tail score; a hypothesis within 5 m and 5 deg of a better one is the same place and is dropped. The tail
score is comparable between the forms: the count is the same dense count with the direction test and the chance rate
comes from the same count set. No ground truth is read.

    env -u PYTHONPATH uv run python scripts/aerial/tk_merge_lists.py <list A.npz> <list B.npz> <out.npz> [--n 1000]

Fields of the output as pc_order's lists (count, votes, t, head, piece, score) plus ``src`` (0 = A, 1 = B).
"""
from __future__ import annotations

import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('out')
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--dist', type=float, default=5.0)
    ap.add_argument('--deg', type=float, default=5.0)
    ap.add_argument('--mode', default='score', choices=['score', 'rank'],
                    help="'score': by the tail score (the lead's rule); 'rank': the two lists alternate by rank (A1, B1, "
                         "A2, B2, ...; a check)")
    a = ap.parse_args()
    res = os.environ.get('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work') + '/demos/aerial/results'
    a.a, a.b, a.out = (p if os.path.dirname(p) else f'{res}/{p}' for p in (a.a, a.b, a.out))
    A, B = np.load(a.a), np.load(a.b)
    fa, fb = list(A['frame']), list(B['frame'])
    frames = [f for f in fa if f in set(fb)]
    if len(frames) != len(fa) or len(frames) != len(fb):
        print(f'frames: A {len(fa)}, B {len(fb)}, common {len(frames)}')
    Q, N = len(frames), a.n
    out = dict(count=np.full((Q, N), -1, np.int32), votes=np.zeros((Q, N), np.int32), t=np.full((Q, N, 3), np.nan),
               head=np.full((Q, N), np.nan), piece=np.full((Q, N), -1, np.int32), score=np.full((Q, N), np.nan),
               src=np.full((Q, N), -1, np.int8))
    rad = np.radians(a.deg)
    for q, f in enumerate(frames):
        parts = []
        for s, Z, i in ((0, A, fa.index(f)), (1, B, fb.index(f))):
            ok = np.isfinite(Z['head'][i]) & (Z['count'][i] >= 0)
            parts.append(dict(count=Z['count'][i][ok], votes=Z['votes'][i][ok], t=Z['t'][i][ok], head=Z['head'][i][ok],
                              piece=Z['piece'][i][ok], score=Z['score'][i][ok], src=np.full(ok.sum(), s, np.int8)))
        c = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        if a.mode == 'rank':                           # position in its own list, A before B at equal position
            rk = np.concatenate([2 * np.arange(len(parts[0]['src'])), 2 * np.arange(len(parts[1]['src'])) + 1])
            order = np.argsort(rk, kind='stable')
        else:
            order = np.lexsort((-c['votes'], -c['count'], -c['score']))
        kept = []
        for g in order:
            if kept:
                kk = np.array(kept)
                d = np.hypot(*(c['t'][kk, :2] - c['t'][g, :2]).T)
                dh = np.abs((c['head'][kk] - c['head'][g] + np.pi) % (2 * np.pi) - np.pi)
                if ((d <= a.dist) & (dh <= rad)).any():
                    continue
            kept.append(int(g))
            if len(kept) >= N:
                break
        kept = np.array(kept, int)
        for k in out:
            out[k][q, :len(kept)] = c[k][kept]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out + '.tmp.npz', frame=np.array(frames), **out)
    os.replace(a.out + '.tmp.npz', a.out)
    n_a = int((out['src'][:, :300] == 0).sum())
    print(f'wrote {a.out}: {Q} queries; first 300: {n_a} from A, {int((out["src"][:, :300] == 1).sum())} from B')


if __name__ == '__main__':
    main()
