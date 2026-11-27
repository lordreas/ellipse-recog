"""Code-size ablation, evaluation (agent "desc", docs/sat_desc.md section 9; AMtown01 tune part).

For the dense vote with the code ``--code`` (run ``pieces_runs/ds-size-<code>``, the 30 pieces of the 625 km2 map and
its control): ``lists`` (groups with the tail score, merged over the 25 pieces of ``sc_global.nested(25)``, and the
control over the 25 pieces of ``sc_r1_check.control_pieces(25)``), ``rescore`` (the code count of every hypothesis at
1/64 of the chance pairs of that code), ``decide`` (the list re-ordered by the code count; ``ni_decide`` with the
threshold of the tail rule 1e-3 from this code's own control and in-map false hypotheses, in-sample), ``table``
(per-query table results/ds-size-<code>-queries.csv and a row of results/ds-size-summary.csv).

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_size_eval.py lists --code pq8
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_dev as DS  # noqa: E402
import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
import ds_size as SZ  # noqa: E402


def run_name(code):
    return f'size-{code}'


def cmd_lists(a):
    from ds_eval import merged
    from pc_order import merged_rank
    from sc_global import nested
    from sc_r1_check import control_pieces
    seq = DV.make_seq('AMtown01-tune')
    rdir = f'{D.OUT}/pieces_runs/{a.tag or "ds-size-" + a.code}'
    inmap, ctrl = nested(25), control_pieces(25)
    ncnt = DS.ncount(seq)
    cache, G = {}, {}
    for p in sorted(set(inmap) | set(ctrl)):
        G[p] = DS.piece_groups(rdir, p, ncnt, cache)
    nq = len(seq.frames)
    per = {'': [], '-nim': []}
    rows = []
    for q, fr in enumerate(seq.frames):
        R, tt, _ = seq.truth(int(fr))
        hq = DV.heading(R)
        for suf, ps in (('', inmap), ('-nim', ctrl)):
            g = merged(G, ps, q, 512)
            ist = np.zeros(len(g['count']), bool) if suf else \
                (np.hypot(*(g['t'] - tt).T) <= 10.0) & (np.degrees(np.abs((g['head'] - hq + np.pi) % (2 * np.pi) - np.pi)) <= 5.0)
            rk, kept = merged_rank(g['tail'], g['count'], g['votes'], g['t'], g['head'], ist)
            per[suf].append((kept[:1000], g))
            if not suf:
                rows.append(dict(frame=int(fr), rank_tail=rk,
                                 rank_chosen=int(G[44]['rank_chosen'][q]) if 'rank_chosen' in G[44] else -1,
                                 cand_voting=float(sum(G[p]['cand_desc'][q] for p in inmap)) if 'cand_desc' in G[44]
                                 else float(sum(G[p]['candidates_dir'][q] for p in inmap))))
    for suf, lst in per.items():
        out = dict(count=np.full((nq, 1000), -1, np.int32), votes=np.zeros((nq, 1000), np.int32),
                   t=np.full((nq, 1000, 3), np.nan), head=np.full((nq, 1000), np.nan),
                   piece=np.full((nq, 1000), -1, np.int32), score=np.full((nq, 1000), np.nan))
        for q, (kept, g) in enumerate(lst):
            out['count'][q, :len(kept)] = g['count'][kept]
            out['votes'][q, :len(kept)] = g['votes'][kept]
            out['t'][q, :len(kept), :2] = g['t'][kept]
            out['t'][q, :len(kept), 2] = 0.0
            out['head'][q, :len(kept)] = g['head'][kept]
            out['piece'][q, :len(kept)] = g['piece'][kept]
            out['score'][q, :len(kept)] = g['tail'][kept]
        np.savez(f'{D.RES}/ds-dev-hyp1000-{run_name(a.code)}{suf}.npz', frame=seq.frames, **out)
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-dev-{run_name(a.code)}-vote.csv', index=False)
    print(f'{a.code}: true in the list {int((df.rank_tail >= 0).sum())}, first {int((df.rank_tail == 0).sum())}', flush=True)


def cmd_rescore(a):
    from ds_mapdesc import SETS
    from ds_rescore import tail
    seq = DV.make_seq('AMtown01-tune')
    thr = json.load(open(f'{SZ.SIZE}/thr.json'))[a.code]
    tau, s_c = thr['thr64'], thr['chance_kept64']
    z = np.load(SETS['h12k'])
    mx, md = z['x'], z['d'].astype(np.float64)
    tree = cKDTree(mx)
    raw = np.load(f'{SZ.SIZE}/raw_h12k.npy', mmap_mode='r')
    rawrows = np.load(f'{SZ.SIZE}/raw_h12k_rows.npy')
    rq = np.load(f'{SZ.SIZE}/raw_query_R12_h12k.npz')
    for suf in ('', '-nim'):
        L = np.load(f'{D.RES}/ds-dev-hyp1000-{run_name(a.code)}{suf}.npz')
        nh = L['t'].shape[1]
        out = {k: np.full((len(L['frame']), nh), np.nan) for k in ('c_geo', 'c_desc', 'p', 'tail_desc')}
        nq = np.zeros(len(L['frame']), int)
        t0 = time.time()
        for k, fr in enumerate(L['frame']):
            q80, qd = seq.points(int(fr), 'harris05_d12k_ow4')
            q = q80 * seq.agl(int(fr)) / 80.0
            qcode = np.stack([SZ.unit(SZ.transform(b, a.code)) for b in rq[f'f{int(fr)}']])
            nq[k] = len(q)
            t, hd = L['t'][k, :, :2], L['head'][k]
            hyp = []
            for h in np.flatnonzero(np.isfinite(hd) & (L['count'][k] >= 0)):
                c, s = math.cos(hd[h]), math.sin(hd[h])
                P = q @ np.array([[c, -s], [s, c]]).T + t[h]
                dd, jj = tree.query(P, distance_upper_bound=DS.R_COUNT)
                hit = np.isfinite(dd)
                qi, mj, dj = np.flatnonzero(hit), jj[hit], dd[hit]
                if len(qi):
                    o = np.lexsort((dj, mj))
                    first = np.r_[True, mj[o][1:] != mj[o][:-1]]
                    qi, mj = qi[o][first], mj[o][first]
                dok = D.angdiff(qd[qi] + hd[h], md[mj], np.pi / 2) <= DS.TOL
                dok |= ~np.isfinite(qd[qi]) | ~np.isfinite(md[mj])
                hyp.append((h, qi[dok], mj[dok], int(np.floor(hd[h] / (2 * np.pi / 12) + 0.5)) % 12))
            allm = np.unique(np.concatenate([x[2] for x in hyp])) if hyp else np.zeros(0, int)
            pos = np.clip(np.searchsorted(rawrows, allm), 0, len(rawrows) - 1)
            have = rawrows[pos] == allm
            mcode = np.full((len(allm), qcode.shape[-1]), np.nan, np.float32)
            if have.any():
                mcode[have] = SZ.unit(SZ.transform(np.asarray(raw[pos[have]]), a.code))
            for h, qi, mj, b in hyp:
                ix = np.searchsorted(allm, mj)
                mc = mcode[ix]
                sim = (qcode[b, qi] * mc).sum(1)
                pas = (sim >= tau) | np.isnan(mc[:, 0])
                rho = tree.query_ball_point(t[h], DS.REACH, return_length=True) / (math.pi * DS.REACH ** 2)
                p = float(np.clip((1 - math.exp(-rho * math.pi * DS.R_COUNT ** 2)) * DS.F_DIR, 1e-4, 1 - 1e-9))
                out['c_geo'][k, h], out['c_desc'][k, h], out['p'][k, h] = len(qi), int(pas.sum()), p
            m = np.isfinite(out['p'][k])
            out['tail_desc'][k, m] = tail(out['c_desc'][k, m], nq[k], out['p'][k, m] * s_c)
        np.savez_compressed(f'{D.RES}/ds-dev-rs-{run_name(a.code)}{suf}.npz', frame=L['frame'], n=nq, thr=tau, s_c=s_c,
                            **out)
        print(f'{a.code}{suf}: code count {time.time() - t0:.0f} s', flush=True)


def cmd_decide(a):
    from ds_decide import tail_thr
    seq = DV.make_seq('AMtown01-tune')
    rn = run_name(a.code)
    S = {suf: np.load(f'{D.RES}/ds-dev-rs-{rn}{suf}.npz') for suf in ('', '-nim')}
    L = {suf: np.load(f'{D.RES}/ds-dev-hyp1000-{rn}{suf}.npz') for suf in ('', '-nim')}
    tt = np.array([seq.truth(int(f))[1] for f in L['']['frame']])
    sc = {k: np.where(np.isfinite(v['tail_desc']), v['tail_desc'], -np.inf) for k, v in S.items()}
    o = {k: np.argsort(-v, axis=1, kind='stable')[:, :300] for k, v in sc.items()}
    s_in = np.take_along_axis(sc[''], o[''], 1)
    t_in = np.take_along_axis(L['']['t'][..., :2], o[''][..., None], 1)
    rdist = np.hypot(*(t_in - tt[:, None]).transpose(2, 0, 1))
    rows = np.arange(len(tt))
    thr = max(tail_thr(s_in, rdist > 50.0, rows, 300), tail_thr(np.take_along_axis(sc['-nim'], o['-nim'], 1),
                                                               np.ones_like(s_in, bool), rows, 300))
    json.dump(dict(code=a.code, thr=thr), open(f'{D.RES}/ds-size-thr-{a.code}.json', 'w'))
    print(f'{a.code}: threshold {thr:.2f}', flush=True)
    a.seq, a.run, a.thr = 'AMtown01-tune', rn, thr
    DS.cmd_decide(a)


def cmd_table(a):
    rn = run_name(a.code)
    a.seq, a.run = 'AMtown01-tune', rn
    DS.cmd_table(a)
    v = pd.read_csv(f'{D.RES}/ds-dev-{rn}-queries.csv')
    v.to_csv(f'{D.RES}/ds-size-{a.code}-queries.csv', index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['lists', 'rescore', 'decide', 'table'])
    ap.add_argument('--code', required=True)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    globals()[f'cmd_{a.cmd}'](a)


if __name__ == '__main__':
    main()
