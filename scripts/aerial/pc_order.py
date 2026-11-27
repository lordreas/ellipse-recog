"""Order of the hypothesis lists by a chance-normalised score (lead's last check of 2026-11-24; tune part only, offline
from the stored groups; ORACLE coverage for the evaluation).

    env -u PYTHONPATH uv run python scripts/aerial/pc_order.py --tags h12500_p5_dircd12k_h25_b2048 --B 512 2048
        [--write h24800_p5o200_dircd12k_h25_b512:ordnfa]

Per group (first B per piece): the chance rate p at its place = (1 - exp(-rho pi r^2)) * f, rho = the density of the
piece's count points within 40 m of the group position, r = the count radius, f = 2 tol / period of the direction test
of the count (1 without it); n = the query's count landmarks, k = the group's count. Scores:
  tail  = -log10 P(Binomial(n, p) >= k)      (the first term of the bound per group, without H and the local term)
  z     = (k - n p) / sqrt(n p)
  votes = the group's votes;  count = the count, ties by votes (today's order).
The groups of all pieces are sorted by the score, a group within 5 m and 10 deg of a better one is merged, and the
ORACLE rank of the first true group (10 m, 5 deg) gives the coverage of the first 1 / 5 / 20 / 100 / 300 / 1,000.
``--write tag:name``: lists of 1,000 in the order of the tail score for that run and its control (flight pieces left
out): results/pc-hyp1000-<run id>-<name>.npz with the run id of pc_eval.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import bdtrc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_eval import ang_diff, flight_pieces, heading  # noqa: E402
from run import load_config  # noqa: E402

from ellipse_recog.aerial import mapdef as MD  # noqa: E402
from ellipse_recog.aerial import pieces as PC  # noqa: E402
from ellipse_recog.aerial.data import OUT  # noqa: E402

KS = (1, 5, 20, 100, 300, 1000)


def merged_rank(score, cnt, vts, t, hd, istrue, nkeep=1000):
    order = np.lexsort((-vts, -cnt, -score))
    kept = []
    for g in order:
        if kept:
            kk = np.array(kept)
            if ((np.hypot(*(t[kk, :2] - t[g, :2]).T) <= 5.0) & (ang_diff(hd[kk], hd[g]) <= 10.0)).any():
                continue
        kept.append(int(g))
        if len(kept) >= nkeep:
            break
    kept = np.array(kept)
    pos = np.flatnonzero(istrue[kept])
    return (int(pos[0]) if len(pos) else -1), kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', required=True, help='runs of the same piece map')
    ap.add_argument('--B', type=int, nargs='+', default=[512])
    ap.add_argument('--strip', type=int, default=0)
    ap.add_argument('--reach', type=float, default=40.0)
    ap.add_argument('--no-eval', action='store_true', help='report part: write the lists only (no truth, no coverage)')
    ap.add_argument('--write', default=None, help='tag:name[:run id][,...] to write lists of 1,000 in the tail order')
    a = ap.parse_args()
    runs = {}
    for tag in a.tags:
        rdir = f'{OUT}/pieces_runs/{tag}'
        meta = json.load(open(f'{rdir}/meta.json'))
        cfg, run = load_config(meta['config'])
        files = sorted(f for f in glob.glob(f'{rdir}/s{a.strip}/[0-9]*.npz') if '.tmp' not in f)
        runs[tag] = dict(meta=meta, cfg=cfg, qz=np.load(f'{rdir}/s{a.strip}/queries.npz'),
                         pids=[int(os.path.basename(f)[:4]) for f in files], files=files)
    m0 = runs[a.tags[0]]['meta']
    pids = runs[a.tags[0]]['pids']
    cfg0 = runs[a.tags[0]]['cfg']
    r = float(cfg0.count_radius)
    ex = cfg0.extra
    f = min(1.0, 2 * float(ex.get('dir_count_deg', 0) or 0) / float(ex.get('dir_period_deg', 180.0))) \
        if float(ex.get('dir_count_deg', 0) or 0) > 0 else 1.0
    # per tag and B: lists of (count, votes, t, head, piece, p) per query, gathered piece by piece
    G = {(tag, B): [dict(c=[], v=[], t=[], h=[], p=[], j=[]) for _ in range(len(runs[tag]['qz']['frame']))]
         for tag in a.tags for B in a.B}
    area = None if m0.get('area', 'amtown') == 'amtown' else MD.get(m0['area'])   # map of the run (AMtown: old folders)
    for jj, p in enumerate(pids):
        if m0.get('single'):                           # one piece = the whole map box (and the control map)
            lo, hi = PC.box_of(m0['map'], m0['half'])
            if m0.get('count_variant'):
                cx, _ = PC.piece_count_set(lo, hi, 0.0, m0['half'], m0['count_variant'])
            else:
                cx = PC.box_landmarks(m0['map'], m0['half'])
            if m0.get('exclude_flight'):               # the control map: no points within 150 m of the flight box
                from ellipse_recog.aerial import queries as Q
                from ellipse_recog.aerial.data import Frames
                fl = Frames().enu[Q.cached_frames(), :2]
                flo, fhi = fl.min(0) - 150, fl.max(0) + 150
                cx = cx[~((cx[:, 0] > flo[0]) & (cx[:, 0] < fhi[0]) & (cx[:, 1] > flo[1]) & (cx[:, 1] < fhi[1]))]
        else:
            z0 = np.load(f'{m0["map_dir_pieces"]}/{p:04d}.npz')
            if m0.get('count_variant'):
                cx, _ = PC.piece_count_set(z0['c0'], z0['c1'], m0['margin'], m0['half'], m0['count_variant'], area)
            else:
                cx = z0['x']
        tree = cKDTree(cx[:, :2])
        for tag in a.tags:
            z = np.load(runs[tag]['files'][jj])
            assert int(os.path.basename(runs[tag]['files'][jj])[:4]) == p
            for B in a.B:
                c = z['g_count'][:, :B].astype(np.int64)
                ok = c >= 0
                pos = z['g_t'][:, :B, :2][ok]
                dens = tree.query_ball_point(pos, a.reach, return_length=True) / (math.pi * a.reach ** 2) \
                    if len(pos) else np.zeros(0)
                pp = np.clip((1 - np.exp(-dens * math.pi * r * r)) * f, 1e-4, 1 - 1e-9)
                qi, gi = np.nonzero(ok)
                vv, tt, hh = z['g_votes'][:, :B][ok], z['g_t'][:, :B][ok], z['g_head'][:, :B][ok]
                for q in np.unique(qi):
                    sel = qi == q
                    d = G[(tag, B)][q]
                    d['c'].append(c[ok][sel])
                    d['v'].append(vv[sel])
                    d['t'].append(tt[sel])
                    d['h'].append(hh[sel])
                    d['p'].append(pp[sel])
                    d['j'].append(np.full(sel.sum(), p))
        if jj % 10 == 0:
            print(f'piece {jj + 1}/{len(pids)}', flush=True)
    for (tag, B), per in G.items():
        qz = runs[tag]['qz']
        ncnt = qz['n_count'] if 'n_count' in qz.files else qz['n']
        ranks = {k: [] for k in ('count', 'votes', 'tail', 'z')}
        lists = []
        for q, d in enumerate(per):
            if not d['c']:
                for k in ranks:
                    ranks[k].append(-1)
                lists.append(None)
                continue
            c, v, t, h, pr = (np.concatenate(d[k]) for k in ('c', 'v', 't', 'h', 'p'))
            jp = np.concatenate(d['j'])
            n = int(ncnt[q])
            if a.no_eval:
                istrue = np.zeros(len(c), bool)
            else:
                dt = np.hypot(*(t[:, :2] - qz['t'][q]).T)
                istrue = (dt <= 10) & (ang_diff(h, heading(qz['R'][q])) <= 5)
            tail = -np.log10(np.maximum(bdtrc(np.maximum(c - 1, 0), n, pr), 1e-300))
            tail[c <= 0] = 0.0
            zs = (c - n * pr) / np.sqrt(n * pr)
            for name, sc in ((('tail', tail),) if a.no_eval else
                             (('count', c.astype(float)), ('votes', v.astype(float)), ('tail', tail), ('z', zs))):
                rk, kept = merged_rank(sc, c, v, t, h, istrue)
                ranks[name].append(rk)
                if name == 'tail':
                    lists.append((kept, c, v, t, h, jp, sc))
        line = f'{tag} B={B}:'
        for name, rk in ([] if a.no_eval else ranks.items()):
            rk = np.array(rk)
            line += f' {name} ' + '/'.join(str(int(((rk >= 0) & (rk < k)).sum())) for k in KS) + ' |'
        print(line, flush=True)
        G[(tag, B)] = lists
    for item in (a.write.split(',') if a.write else []):
        parts = item.split(':')                        # tag:name or tag:name:run id of pc_eval
        tag, name = parts[0], parts[1]
        meta = runs[tag]['meta']
        drop = flight_pieces(meta)
        rid = parts[2] if len(parts) > 2 else {'h24800_p5o200_dircd12k_h25_b512': 'pc-tune-B24.8km-P5o200-dircd12k-h25',
                                                 'h24800_p5o200_dircd12k_b512': 'pc-tune-B24.8km-P5o200-dircd12k'}.get(tag, tag)
        for B in a.B:
            for nim in ((False,) if meta.get('single') else (False, True)):   # one piece: no control by omission
                out = dict(count=np.full((len(G[(tag, B)]), 1000), -1, np.int32),
                           votes=np.zeros((len(G[(tag, B)]), 1000), np.int32),
                           t=np.full((len(G[(tag, B)]), 1000, 3), np.nan), head=np.full((len(G[(tag, B)]), 1000), np.nan),
                           piece=np.full((len(G[(tag, B)]), 1000), -1, np.int32), score=np.full((len(G[(tag, B)]), 1000), np.nan))
                for q, L in enumerate(G[(tag, B)]):
                    if L is None:
                        continue
                    kept, c, v, t, h, jp, sc = L
                    if nim:                             # the control: groups of the flight pieces left out
                        dq = drop[q] if isinstance(drop, dict) else drop   # dict: a drop set per query
                        keep = ~np.isin(jp, list(dq))
                        if not keep.any():
                            continue
                        idx = np.flatnonzero(keep)
                        _, kk = merged_rank(sc[idx], c[idx], v[idx], t[idx], h[idx], np.zeros(len(idx), bool))
                        kept = idx[kk]
                    kept = kept[:1000]
                    out['count'][q, :len(kept)] = c[kept]
                    out['votes'][q, :len(kept)] = v[kept]
                    out['t'][q, :len(kept)] = t[kept]
                    out['head'][q, :len(kept)] = h[kept]
                    out['piece'][q, :len(kept)] = jp[kept]
                    out['score'][q, :len(kept)] = sc[kept]
                path = f'{OUT}/results/pc-hyp1000-{rid}-g{B}-s{a.strip}{"-nim" if nim else ""}-{name}.npz'
                np.savez(path + '.tmp.npz', frame=runs[tag]['qz']['frame'], **out)
                os.replace(path + '.tmp.npz', path)
                print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
