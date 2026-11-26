"""Global step of the piece method on nested maps, and list variants (agent "scaling", docs/sat_scaling.md; TUNE PART
ONLY; CPU, offline from the verified groups of ``sc_groups.py``).

Nested maps: squares of 1, 4, 9, 16, 25, 49 and 100 pieces of the 2,460 km2 map around piece 44 (all tune queries
lie in piece 44). Per map and query:
- the merged list in tail order (``pc_order.merged_rank``: groups of all pieces sorted by the tail score, a group within
  5 m and 10 deg of a better one dropped, 1,000 kept); its time per query (sort and merge; the per-group score is a
  per-piece cost, ``sc_groups.py``);
- ORACLE (evaluation only): the rank of the first true hypothesis (10 m, 5 deg) in that list;
- variants of the list (S4): ``global`` = only the K groups with the most bin votes over all pieces are verified
  (one global list of bins instead of 512 per piece; each piece's verified groups are a prefix of its 512, the
  choose order); ``pieces`` = only the m pieces with the most votes in their best bin are verified (512 bins each).
At 100 pieces the reference list must equal the stored list ``pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa`` (checked).

    scripts/tools/mem_run.sh 6 env -u PYTHONPATH uv run python scripts/aerial/sc_global.py [--write-lists]
Output: results/sc-s3-lists.csv (per map size, variant and query), and with --write-lists the lists of the variants
(results/sc-hyp1000-<variant>.npz, the format of pc_order --write) for the second check.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_eval import ang_diff, heading  # noqa: E402
from pc_order import merged_rank  # noqa: E402
from sc_run import REF  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402

SIZES = {1: (4, 4), 4: (4, 5), 9: (3, 5), 16: (3, 6), 25: (2, 6), 49: (1, 7), 100: (0, 9)}   # P: index range i, j


def nested(P: int):
    a, b = SIZES[P]
    return [i * 10 + j for i in range(a, b + 1) for j in range(a, b + 1)]


def load_groups():
    G = {}
    for p in range(100):
        z = np.load(f'{OUT}/scaling/sc-groups/{p:04d}.npz')
        G[p] = {k: z[k] for k in ('count', 'votes', 'bvotes', 't', 'head', 'tail', 'p')}
        G[p]['times'] = z['times']
    return G


def query_groups(G, pieces, q, B=512):
    """All verified groups (first B per piece) of query q on the given pieces: arrays and the piece / position."""
    out = {k: [] for k in ('count', 'votes', 'bvotes', 't', 'head', 'tail', 'piece', 'pos')}
    for p in pieces:
        g = G[p]
        c = g['count'][q, :B]
        ok = np.flatnonzero(c >= 0)
        for k in ('count', 'votes', 'bvotes', 'head', 'tail'):
            out[k].append(g[k][q, ok])
        out['t'].append(g['t'][q, ok])
        out['piece'].append(np.full(len(ok), p))
        out['pos'].append(ok)
    return {k: np.concatenate(v) for k, v in out.items()}


def first_true(kept, t, h, tq, hq):
    if not len(kept):
        return -1
    ist = (np.hypot(*(t[kept] - tq).T) <= 10.0) & (ang_diff(h[kept], hq) <= 5.0)
    pos = np.flatnonzero(ist)
    return int(pos[0]) if len(pos) else -1


FLIGHT = {44, 45, 54, 55}                             # pieces that touch the flight area (+-150 m)
PER_PIECE = []                                        # --per-piece: B < 512 bins per piece (prefixes)


def variants(g, ist, pieces, Ks, ms):
    """S4 list variants of one query: name -> (ORACLE rank of the first true hypothesis, kept group indices).
    ``global<K>``: one global list of the K bins with the most votes (stable: piece order, then choose order);
    ``pieces<m>``: the m pieces whose best bin has the most votes, all 512 bins of each."""
    out = {}
    for B in PER_PIECE:                                 # the first B bins of every piece (a prefix of the 512)
        sel = np.flatnonzero(g['pos'] < B)
        rk, kk = merged_rank(g['tail'][sel], g['count'][sel], g['votes'][sel], g['t'][sel], g['head'][sel], ist[sel])
        out[f'perpiece{B}'] = (rk, sel[kk])
    order = np.lexsort((g['pos'], g['piece'], -g['bvotes']))
    for K in Ks:
        sel = np.sort(order[:K])
        rk, kk = merged_rank(g['tail'][sel], g['count'][sel], g['votes'][sel], g['t'][sel], g['head'][sel], ist[sel])
        out[f'global{K}'] = (rk, sel[kk])
    top = {}
    for p in pieces:
        m_ = g['bvotes'][g['piece'] == p]
        top[p] = int(m_.max()) if len(m_) else -1
    prank = sorted(pieces, key=lambda p: (-top[p], p))
    for m in ms:
        if m >= len(pieces):
            continue
        sel = np.flatnonzero(np.isin(g['piece'], prank[:m]))
        rk, kk = merged_rank(g['tail'][sel], g['count'][sel], g['votes'][sel], g['t'][sel], g['head'][sel], ist[sel])
        out[f'pieces{m}'] = (rk, sel[kk])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', type=int, nargs='+', default=[1, 4, 9, 16, 25, 49, 100])
    ap.add_argument('--K', type=int, nargs='+', default=[512, 2048, 4096, 8192, 16384])
    ap.add_argument('--m', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    ap.add_argument('--write-lists', action='store_true')
    ap.add_argument('--per-piece', type=int, nargs='*', default=[], help='also B bins per piece (prefixes of 512)')
    ap.add_argument('--out', default='sc-s3-lists', help='results/<out>.csv')
    a = ap.parse_args()
    PER_PIECE.extend(a.per_piece)
    G = load_groups()
    qz = np.load(f'{OUT}/pieces_runs/{REF}/s0/queries.npz')       # truth: evaluation only
    nq = len(qz['frame'])
    ref = np.load(f'{OUT}/results/pc-hyp1000-pc-tk2460-t12-g512-s0-ordnfa.npz')
    rows = []
    lists = {}
    same_ref = 0
    for P in a.sizes:
        pieces = nested(P)
        for q in range(nq):
            g = query_groups(G, pieces, q)
            tq, hq = qz['t'][q], heading(qz['R'][q])
            ist = (np.hypot(*(g['t'] - tq).T) <= 10.0) & (ang_diff(g['head'], hq) <= 5.0)
            row = dict(P=P, q=q, frame=int(qz['frame'][q]), groups=len(g['count']), true_verified=int(ist.any()))
            t0 = time.perf_counter()
            rk, kept = merged_rank(g['tail'], g['count'], g['votes'], g['t'], g['head'], ist)
            row['merge_ms'] = (time.perf_counter() - t0) * 1e3
            row['rank_ref'] = rk
            if P == 100:                                # identity with the stored list (tail order, 1,000)
                n = min(len(kept), 1000)
                same_ref += int(np.allclose(g['t'][kept[:n]], ref['t'][q, :n, :2], atol=1e-6) and
                                np.array_equal(g['piece'][kept[:n]], ref['piece'][q, :n]))
            if a.write_lists:
                lists.setdefault(('ref', P), {})[q] = (kept, g)
            for name, (rk_, kk_) in variants(g, ist, pieces, a.K, a.m).items():
                row[f'rank_{name}'] = rk_
                if a.write_lists:
                    lists.setdefault((name, P), {})[q] = (kk_, g)
            for m in a.m:                               # m >= pieces of the map: the reference list
                row.setdefault(f'rank_pieces{m}', rk)
            if a.write_lists and P == 100:              # the not-in-map control: the flight pieces left out
                idx = np.flatnonzero(~np.isin(g['piece'], list(FLIGHT)))
                gn = {k: v[idx] for k, v in g.items()}
                none = np.zeros(len(idx), bool)
                _, kk0 = merged_rank(gn['tail'], gn['count'], gn['votes'], gn['t'], gn['head'], none)
                lists.setdefault(('ref-nim', P), {})[q] = (kk0, gn)
                for name, (_, kk_) in variants(gn, none, [p for p in pieces if p not in FLIGHT], a.K, a.m).items():
                    lists.setdefault((name + '-nim', P), {})[q] = (kk_, gn)
            top = {}
            for p in pieces:
                m_ = g['bvotes'][g['piece'] == p]
                top[p] = int(m_.max()) if len(m_) else -1
            prank = sorted(pieces, key=lambda p: (-top[p], p))
            row['true_piece_rank'] = prank.index(44) if 44 in prank else -1
            rows.append(row)
        r = [x for x in rows if x['P'] == P]
        rk = np.array([x['rank_ref'] for x in r])
        print(f'P={P}: true in 1/5/20/100/300/1000: ' + '/'.join(str(int(((rk >= 0) & (rk < k)).sum()))
                                                               for k in (1, 5, 20, 100, 300, 1000)) +
              f'; merge ms median {np.median([x["merge_ms"] for x in r]):.1f}' +
              ''.join(f'; global{K} in 300: {int(sum(0 <= x[f"rank_global{K}"] < 300 for x in r))}' for K in a.K) +
              ''.join(f'; pieces{m} in 300: {int(sum(0 <= x[f"rank_pieces{m}"] < 300 for x in r))}' for m in a.m),
              flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(f'{OUT}/results/{a.out}.csv', index=False)
    print(f'identity at 100 pieces with the stored list: {same_ref} of {nq} queries', flush=True)
    if a.write_lists:                                  # lists of 1,000 (format of pc_order --write) for check2
        for (name, P), per in lists.items():
            out = dict(count=np.full((nq, 1000), -1, np.int32), votes=np.zeros((nq, 1000), np.int32),
                       t=np.full((nq, 1000, 3), np.nan), head=np.full((nq, 1000), np.nan),
                       piece=np.full((nq, 1000), -1, np.int32), score=np.full((nq, 1000), np.nan))
            for q, (kept, g) in per.items():
                kept = kept[:1000]
                out['count'][q, :len(kept)] = g['count'][kept]
                out['votes'][q, :len(kept)] = g['votes'][kept]
                out['t'][q, :len(kept), :2] = g['t'][kept]
                out['t'][q, :len(kept), 2] = 0.0
                out['head'][q, :len(kept)] = g['head'][kept]
                out['piece'][q, :len(kept)] = g['piece'][kept]
                out['score'][q, :len(kept)] = g['tail'][kept]
            path = f'{OUT}/results/sc-hyp1000-{name}-P{P}.npz'
            np.savez(path, frame=qz['frame'], **out)
        print(f'wrote {len(lists)} lists', flush=True)
    json.dump(dict(sizes=a.sizes, K=a.K, m=a.m, nested={P: nested(P) for P in a.sizes}),
              open(f'{OUT}/results/{a.out}.json', 'w'))


if __name__ == '__main__':
    main()
