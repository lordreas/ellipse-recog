"""D4 evaluation (agent "desc"): the merged lists of a ``ds_run.py`` run on nested maps, against the reference run.

Per piece of the run the tail score of every verified group (as ``sc_groups.py``: the chance rate p at the group's
place from the density of the piece's dense count points within 40 m, tail = -log10 P(Binomial(n, p) >= count)); per
query and nested map (P pieces of ``sc_global.nested``: 4 = 100 km2, 25 = 625 km2, 100 = 2,460 km2) the merged list
in tail order (``pc_order.merged_rank``, 1,000 kept). ORACLE: rank of the first true hypothesis (10 m, 5 deg); true
bin verified (``rank_chosen`` of the flight piece). Per query also the voting candidates (sum over the pieces) and the
time of the method (sum of ``ms`` over the pieces). The reference: the stored groups of ``sc_groups.py`` (run
``ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512``) on the same pieces.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_eval.py --tag ds-... --P 4 \
        [--write]
Output: results/ds-d4-<tag>-P<P>.csv (per query) and a summary line; with --write the lists of 1,000
(results/ds-hyp1000-<tag>-P<P>[-nim].npz, format of ``pc_order --write``; the control = the same run without the 4
flight pieces at P = 100; at P < 100 the P pieces nearest the flight area outside it, ``sc_r1_check.control_pieces``,
when the run holds them).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import bdtrc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_lib as D  # noqa: E402
from pc_eval import ang_diff, heading  # noqa: E402
from pc_order import merged_rank  # noqa: E402
from sc_global import FLIGHT, nested  # noqa: E402

from ellipse_recog.aerial import pieces as PC  # noqa: E402

REF = 'ky_h24800_p5o200_dircd12k_h25_kbL_t12q4k_b512'
REACH, R_COUNT, F_DIR = 40.0, 2.0, 2 * 10.0 / 90.0


def groups(tag, p, ncnt, cache):
    """Groups of piece p of run ``tag`` with their tail scores (cached per run in desc/groups/<tag>/)."""
    path = f'{D.DESC}/groups/{tag}/{p:04d}.npz'
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    rdir = f'{D.OUT}/pieces_runs/{tag}'
    meta = json.load(open(f'{rdir}/meta.json'))
    z = np.load(f'{rdir}/s0/{p:04d}.npz')
    if 'tree' not in cache or cache.get('p') != p:
        z0 = np.load(f'{meta["map_dir_pieces"]}/{p:04d}.npz')
        cx, _ = PC.piece_count_set(z0['c0'], z0['c1'], meta['margin'], meta['half'], meta['count_variant'])
        cache['tree'], cache['p'] = cKDTree(cx[:, :2]), p
    c = z['g_count'].astype(np.int64)
    ok = c >= 0
    pos = z['g_t'][:, :, :2][ok]
    dens = cache['tree'].query_ball_point(pos, REACH, return_length=True) / (math.pi * REACH ** 2)
    pp = np.clip((1 - np.exp(-dens * math.pi * R_COUNT ** 2)) * F_DIR, 1e-4, 1 - 1e-9)
    n = np.broadcast_to(ncnt[:, None], c.shape)
    tail = np.zeros(c.shape)
    tail[ok] = -np.log10(np.maximum(bdtrc(np.maximum(c[ok] - 1, 0), n[ok], pp), 1e-300))
    tail[ok & (c <= 0)] = 0.0
    out = dict(count=z['g_count'], votes=z['g_votes'], bvotes=z['g_bvotes'], t=z['g_t'][:, :, :2], head=z['g_head'],
               tail=tail, frame=z['frame'])
    for k in ('candidates', 'candidates_dir', 'cand_dironly', 'cand_desc', 'ms', 'ms_desc', 'votes_true',
              'rank_chosen', 'chosen'):
        if k in z.files:
            out[k] = z[k]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **out)
    return out


def merged(G, pieces, q, B=512, drop=()):
    keys = ('count', 'votes', 't', 'head', 'tail')
    out = {k: [] for k in keys + ('piece',)}
    for p in pieces:
        if p in drop:
            continue
        g = G[p]
        ok = np.flatnonzero(g['count'][q, :B] >= 0)
        for k in keys:
            out[k].append(g[k][q, ok])
        out['piece'].append(np.full(len(ok), p))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--P', type=int, nargs='+', default=[4])
    ap.add_argument('--B', type=int, default=512)
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    qz = np.load(f'{D.OUT}/pieces_runs/{REF}/s0/queries.npz')           # truth: evaluation only
    ncnt = qz['n_count']
    files = sorted(glob.glob(f'{D.OUT}/pieces_runs/{a.tag}/s0/[0-9]*.npz'))
    have = {int(os.path.basename(f)[:4]) for f in files if '.tmp' not in f}
    cache = {}
    for P in a.P:
        pieces = nested(P)
        miss = [p for p in pieces if p not in have]
        if miss:
            print(f'P={P}: pieces missing in {a.tag}: {miss}')
            continue
        G = {p: groups(a.tag, p, ncnt, cache) for p in pieces}
        ctrl = None
        if a.write and P < 100:                          # the control of this size: P other pieces (sc_r1_check)
            from sc_r1_check import control_pieces
            ctrl = control_pieces(P)
            if all(p in have for p in ctrl):
                G.update({p: groups(a.tag, p, ncnt, cache) for p in ctrl if p not in G})
            else:
                print(f'P={P}: control pieces missing in {a.tag}; no control list')
                ctrl = None
        Gr = {p: groups(REF, p, ncnt, cache) for p in pieces}
        if not np.array_equal(G[pieces[0]]['frame'], qz['frame']):
            raise RuntimeError('query order differs from the reference')
        rows = []
        lists = {}
        for q in range(len(qz['frame'])):
            tq, hq = qz['t'][q], heading(qz['R'][q])
            row = dict(P=P, q=q, frame=int(qz['frame'][q]))
            for name, GG in (('ref', Gr), ('var', G)):
                g = merged(GG, pieces, q, a.B)
                ist = (np.hypot(*(g['t'] - tq).T) <= 10.0) & (ang_diff(g['head'], hq) <= 5.0)
                rk, kept = merged_rank(g['tail'], g['count'], g['votes'], g['t'], g['head'], ist)
                row[f'rank_{name}'] = rk
                row[f'true_verified_{name}'] = int(ist.any())
                fp = GG[44]
                row[f'votes_true_{name}'] = int(fp['votes_true'][q]) if 'votes_true' in fp else -1
                row[f'rank_chosen_{name}'] = int(fp['rank_chosen'][q]) if 'rank_chosen' in fp else -1
                if 'cand_desc' in GG[pieces[0]] and name == 'var':
                    row['cand_dironly'] = int(sum(GG[p]['cand_dironly'][q] for p in pieces))
                    row['cand_voting'] = int(sum(GG[p]['cand_desc'][q] for p in pieces))
                    row['ms_desc'] = float(sum(GG[p]['ms_desc'][q] for p in pieces))
                elif 'candidates_dir' in GG[pieces[0]]:
                    row[f'cand_voting_{name}'] = int(sum(GG[p]['candidates_dir'][q] for p in pieces))
                if 'ms' in GG[pieces[0]]:
                    row[f'ms_{name}'] = float(sum(GG[p]['ms'][q] for p in pieces))
                if a.write and name == 'var':
                    lists.setdefault(P, {})[q] = (kept, g)
                    if P == 100 or ctrl is not None:
                        gn = merged(GG, pieces if P == 100 else ctrl, q, a.B, drop=FLIGHT)
                        _, k0 = merged_rank(gn['tail'], gn['count'], gn['votes'], gn['t'], gn['head'],
                                            np.zeros(len(gn['count']), bool))
                        lists.setdefault(f'{P}-nim', {})[q] = (k0, gn)
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(f'{D.RES}/ds-d4-{a.tag}-P{P}.csv', index=False)
        for name in ('ref', 'var'):
            rk = df[f'rank_{name}']
            print(f'{a.tag} P={P} {name}: true first {int((rk == 0).sum())}, in 20 {int(((rk >= 0) & (rk < 20)).sum())}, '
                  f'in 300 {int(((rk >= 0) & (rk < 300)).sum())}, in 1,000 {int((rk >= 0).sum())}; true bin verified '
                  f'(flight piece) {int((df[f"rank_chosen_{name}"] >= 0).sum())}; votes of the true bin median '
                  f'{df[f"votes_true_{name}"].median():.0f}' +
                  (f'; voting candidates median {df["cand_voting" if name == "var" and "cand_voting" in df else f"cand_voting_{name}"].median() / 1e6:.2f} M'
                   if ("cand_voting" in df or f"cand_voting_{name}" in df) else '') +
                  (f'; ms median {df[f"ms_{name}"].median():.0f}' if f'ms_{name}' in df else ''), flush=True)
        if a.write:
            for key, per in lists.items():
                nq = len(qz['frame'])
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
                suffix = f'P{key}' if isinstance(key, int) else f'P{key.replace("-nim", "")}-nim'
                np.savez(f'{D.RES}/ds-hyp1000-{a.tag}-{suffix}.npz', frame=qz['frame'], **out)


if __name__ == '__main__':
    main()
