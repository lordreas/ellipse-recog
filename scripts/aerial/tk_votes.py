"""ORACLE vote record per query (brief "tuples", lead's request of 2026-11-24 23:35; tune part, diagnosis only): the
votes of the true bin and of the 512th chosen bin of the piece that holds the truth, for the comparison with the model
of the agent "dims".

    env -u PYTHONPATH uv run python scripts/aerial/tk_votes.py <tag>[:<name>] [...] [--B 512]

Per query: the piece whose core holds the true position (single map: the one piece), ``votes_true`` (the best bin within
one cell and one heading step of the truth, both grids, of that piece), ``votes_last`` (votes of the B-th chosen bin of
that piece; the last chosen one if fewer), ``rank_chosen`` (position of the first chosen bin near the truth, -1 if
none), ``verified`` (= rank_chosen >= 0). Writes results/tk-votes-<name>.csv and prints medians and quartiles.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tags', nargs='+')
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--posthoc', action='store_true',
                    help='the true bin from the chosen bins only (runs without the oracle part): votes_true = votes of '
                         'the first chosen bin within one cell and one heading step of the truth (0 if none chosen)')
    a = ap.parse_args()
    for item in a.tags:
        tag, _, name = item.partition(':')
        name = name or tag
        rdir = f'{OUT}/pieces_runs/{tag}'
        meta = json.load(open(f'{rdir}/meta.json'))
        qz = np.load(f'{rdir}/s{a.strip}/queries.npz')
        if meta.get('single'):
            pid = np.zeros(len(qz['frame']), int)
        else:
            g = PC.PieceGrid(meta['lo'], meta['hi'], meta['size'])
            pid = g.index(qz['t'])
        rows = []
        cache = {}
        for k, f in enumerate(qz['frame']):
            p = int(pid[k])
            if p not in cache:
                path = f'{rdir}/s{a.strip}/{p:04d}.npz'
                cache[p] = np.load(path) if os.path.exists(path) else None
            z = cache[p]
            if z is None:
                continue
            j = int(np.flatnonzero(z['frame'] == f)[0])
            bv = z['g_bvotes'][j]
            ok = z['g_count'][j] >= 0
            nb = int(ok.sum())
            vt, rc = int(z['votes_true'][j]), int(z['rank_chosen'][j])
            if a.posthoc:
                import math
                import torch
                cell = 5.0
                ang = 2 * math.pi / 36
                keys = torch.as_tensor(z['g_key'][j][:nb])
                c = PC.bin_centres(keys, cell, ang)
                Rt = qz['R'][k]
                nr = PC.near_truth(c, qz['t'][k], float(math.atan2(Rt[1, 0], Rt[0, 0])), cell, ang).numpy()
                rc = int(np.flatnonzero(nr)[0]) if nr.any() else -1
                vt = int(bv[rc]) if rc >= 0 else 0
            rows.append(dict(frame=int(f), piece=p, votes_true=vt,
                             votes_last=int(bv[min(a.B, nb) - 1]) if nb else 0, chosen=nb,
                             rank_chosen=rc, bins_more=int(z['n_more'][j]), verified=bool(rc >= 0)))
        df = pd.DataFrame(rows)
        df.to_csv(f'{OUT}/results/tk-votes-{name}{"-posthoc" if a.posthoc else ""}.csv', index=False)
        q = df[['votes_true', 'votes_last']].quantile([0.25, 0.5, 0.75])
        print(f'{name}: queries {len(df)}, verified {int(df.verified.sum())}; votes of the true bin '
              f'{q.votes_true.tolist()}, of the {a.B}th chosen bin {q.votes_last.tolist()} (quartiles); '
              f'verified with true votes <= the {a.B}th bin: {int((df.verified & (df.votes_true <= df.votes_last)).sum())}',
              flush=True)


if __name__ == '__main__':
    main()
