"""Decision study of the piece method (brief "pieces", step 6; TUNE part only).

    env -u PYTHONPATH uv run python scripts/aerial/pc_decide.py --tag h12500_p5_dir_b512 --strips 0 3 \
        [--B 8 32 128 512] [--global-choose]

Per query the groups of all pieces (first B per piece, or with ``--global-choose`` the B bins with the most votes
over all pieces) are pooled; the top group (count, ties: votes) is the answer if the rule accepts it. Rules:
(a) present: ratio count / best count more than 5 m away >= 1.5 and the bound (tests = fits of all pieces, chance of
    the top group's piece, local term) < eps 0.01 (the rule of the engine);
(b) bound only: log10 NFA < threshold (also without the local term: ``bound_nolocal``);
(c) piece maxima: the best count of every OTHER piece (groups within ``excl`` m of the top group left out) is a sample
    of the chance maximum of a piece for this query. ``gumbel``: a Gumbel law fitted to the sample (moments) gives the
    chance that the largest of P chance pieces reaches the top count, p = 1 - exp(-P exp(-(k - mu) / beta)); score
    -log10 p. ``margin``: top count minus the largest other-piece maximum.
(b) and (c) are calibrated on the not-in-map control (the same queries without the pieces that touch the flight area;
every answer there is false): the thresholds that give 0 and at most 2 answers among the control queries; then found
and wrong place on the normal run. Ground truth: evaluation only (found = top within 10 m and 5 deg; wrong = beyond
50 m). Output: a table, and results/pc-decide-<tag>.csv (per query and B: the scores of both runs).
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc_eval import ang_diff, flight_pieces, heading  # noqa: E402
from run import load_config  # noqa: E402

from ellipse_recog.aerial.data import OUT  # noqa: E402
from ellipse_recog.core.decision import decide_nfa, log10_local, log10_nfa  # noqa: E402


def load(tag: str, st: int):
    rdir = f'{OUT}/pieces_runs/{tag}'
    meta = json.load(open(f'{rdir}/meta.json'))
    files = sorted(f for f in glob.glob(f'{rdir}/s{st}/[0-9]*.npz') if '.tmp' not in f)
    return meta, np.load(f'{rdir}/s{st}/queries.npz'), [np.load(f) for f in files], \
        [int(os.path.basename(f)[:4]) for f in files]


def gumbel(top: int, others, P: int) -> float:
    o = np.asarray(others, np.float64)
    if len(o) < 3:
        return np.nan
    beta = max(o.std(ddof=1) * math.sqrt(6) / math.pi, 0.5)        # counts are integers: at least half a count
    mu = o.mean() - 0.5772156649 * beta
    lam = P * math.exp(-(top - mu) / beta)
    p = -math.expm1(-lam) if lam < 50 else 1.0
    return -math.log10(max(p, 1e-300))


def per_query(meta, qz, P, pids, B: int, cfg, drop=(), excl: float = 50.0, gc: bool = False):
    keep = [j for j, p in enumerate(pids) if p not in set(drop)]
    out = []
    for k in range(len(qz['frame'])):
        C, V, T, H, J, IX, BV, BK = [], [], [], [], [], [], [], []
        fits = 0
        for j in keep:
            z = P[j]
            c = z['g_count'][k, :B].astype(np.int64)
            m = c >= 0
            C.append(c[m])
            V.append(z['g_votes'][k, :B][m].astype(np.int64))
            T.append(z['g_t'][k, :B][m])
            H.append(z['g_head'][k, :B][m].astype(np.float64))
            J.append(np.full(m.sum(), j))
            IX.append(np.flatnonzero(m))
            BV.append(z['g_bvotes'][k, :B][m].astype(np.int64))
            BK.append(z['g_key'][k, :B][m].astype(np.int64))
            fits += int(z['fits'][k])
        c, v = np.concatenate(C), np.concatenate(V)
        t, h, jj, ix = np.concatenate(T).reshape(-1, 3), np.concatenate(H), np.concatenate(J), np.concatenate(IX)
        if gc and len(c):
            bv, bk = np.concatenate(BV), np.concatenate(BK)
            o = np.lexsort((np.arange(len(bk)), -bv, bk))  # a bin of two overlapping pieces: the copy with more votes
            u = o[np.r_[True, bk[o][1:] != bk[o][:-1]]]
            sel = np.sort(u[np.lexsort((bk[u] & ~(1 << 62), (bk[u] >> 62) & 1, -bv[u]))][:B])
            c, v, t, h, jj, ix = c[sel], v[sel], t[sel], h[sel], jj[sel], ix[sel]
        n = int(qz['n_count'][k]) if 'n_count' in qz.files else int(qz['n'][k])   # landmarks that count
        r = dict(frame=int(qz['frame'][k]), n=n, top=-1, true=False, wrong=False)
        if not len(c):
            out.append(r)
            continue
        top = int(np.lexsort((-v, -c))[0])
        z = P[jj[top]]
        rr = np.flatnonzero(z['rt_idx'][k] == int(ix[top]))
        if not len(rr):                                    # a duplicate bin left out of this piece (overlap)
            rr = np.flatnonzero((z['rt_idx'][k] >= 0) & (z['rt_idx'][k] <= int(ix[top])))[-1:]
        p, shc = float(z['rt_p'][k, rr[0]]), z['rt_shc'][k, rr[0]]
        use_local = bool(cfg.extra.get('nfa_local', False)) and c[top] > 0
        best, score, det = decide_nfa(c, v, t, n, fits, p, cfg.extra, 0, shc if use_local else None)
        d_top = np.hypot(*(t[:, :2] - t[top, :2]).T)
        others = []
        for j in keep:
            if j == jj[top]:
                continue
            m = (jj == j) & (d_top > excl)
            others.append(int(c[m].max()) if m.any() else 0)
        k2 = int(c[d_top > 5.0].max()) if (d_top > 5.0).any() else 0
        oth = np.sort(c[d_top > excl])[::-1]              # null sample: the other verified groups of this query
        g1 = int(c[top]) - (int(oth[0]) if len(oth) else 0)
        g10 = int(c[top]) - (int(oth[9]) if len(oth) > 9 else 0)
        if len(oth) >= 20:                                 # exponential tail over the 20th best (mean excess)
            u = float(oth[19])
            beta = max(float(np.mean(oth[:20] - u)), 0.5)
            tail = (c[top] - u) / beta
        else:
            tail = np.nan
        dt = float(np.hypot(*(t[top, :2] - qz['t'][k])))
        da = float(ang_diff(h[top], heading(qz['R'][k])))
        r.update(top=int(c[top]), votes=int(v[top]), ratio=c[top] / max(k2, 1), present=best is not None,
                 log10_nfa=det['log10_nfa'], log10_nfa_nolocal=log10_nfa(int(c[top]), n, p, fits),
                 gumbel=gumbel(int(c[top]), others, len(keep)),
                 margin=int(c[top]) - (max(others) if others else 0), gap1=g1, gap10=g10, tailz=tail,
                 true=bool(dt <= 10 and da <= 5),
                 wrong=bool(dt > 50), P=len(keep), fits=fits)
        out.append(r)
    return pd.DataFrame(out)


SCORES = dict(bound=lambda d: -d.log10_nfa, bound_nolocal=lambda d: -d.log10_nfa_nolocal,
              gap1=lambda d: d.gap1.astype(float), gap10=lambda d: d.gap10.astype(float), tail=lambda d: d.tailz,
              gumbel=lambda d: d.gumbel, margin=lambda d: d.margin.astype(float))


def calibrated(d: pd.DataFrame, nim: pd.DataFrame, name: str):
    s = SCORES[name](d).fillna(-np.inf).to_numpy()
    sn = np.sort(SCORES[name](nim).fillna(-np.inf).to_numpy())[::-1]
    res = []
    for allowed in (0, 2):
        thr = sn[allowed] if len(sn) > allowed else -np.inf          # accept s > thr: at most `allowed` control answers
        acc = s > thr
        res.append((int((acc & d.true.to_numpy()).sum()), int((acc & d.wrong.to_numpy()).sum()), float(thr)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--strips', type=int, nargs='+', default=None, help='default: the strip modes of the run')
    ap.add_argument('--B', type=int, nargs='+', default=[8, 32, 128, 512])
    ap.add_argument('--excl', type=float, default=50.0)
    ap.add_argument('--global-choose', action='store_true')
    ap.add_argument('--control-tag', default=None, help='the not-in-map control from another run (single map without '
                                                        'the flight area); default: the flight pieces left out')
    a = ap.parse_args()
    rows = []
    strips = a.strips if a.strips is not None else json.load(open(f'{OUT}/pieces_runs/{a.tag}/meta.json'))['strips']
    for st in strips:
        meta, qz, P, pids = load(a.tag, st)
        cfg, _ = load_config(meta['config'])
        drop = flight_pieces(meta) if not a.control_tag else set()
        if a.control_tag:
            cmeta, cqz, cP, cpids = load(a.control_tag, st)
        print(f'{a.tag} strip {st}: {len(P)} pieces, {len(qz["frame"])} queries; control without pieces {sorted(drop)}'
              f'{" (global choose)" if a.global_choose else ""}')
        for B in a.B:
            if B > meta['B']:
                continue
            d = per_query(meta, qz, P, pids, B, cfg, excl=a.excl, gc=a.global_choose)
            if a.control_tag:
                nim = per_query(cmeta, cqz, cP, cpids, B, cfg, excl=a.excl, gc=a.global_choose)
                nim['true'] = False
                nim['wrong'] = nim.top >= 0
            else:
                nim = per_query(meta, qz, P, pids, B, cfg, drop=drop, excl=a.excl, gc=a.global_choose)
            pres = (int((d.present & d.true).sum()), int((d.present & d.wrong).sum()), int(nim.present.sum()))
            line = (f'  B={B:4d} true top {int(d.true.sum()):3d} | (a) ratio+bound: found {pres[0]} wrong {pres[1]} '
                    f'control answers {pres[2]}')
            for name in SCORES:
                (f0, w0, _), (f2, w2, _) = calibrated(d, nim, name)
                line += f' | {name}: {f0} (w {w0}) / {f2} (w {w2})'
            print(line, flush=True)
            for df, kind in ((d, 'map'), (nim, 'control')):
                df = df.assign(strip=st, B=B, run=kind, gc=a.global_choose)
                rows.append(df)
    out = pd.concat(rows)
    out.to_csv(f'{OUT}/results/pc-decide-{a.tag}{"-gc" if a.global_choose else ""}.csv', index=False)
    print('columns: rule: found at <= 0 control answers (wrong place on the map run) / found at <= 2 control answers')


if __name__ == '__main__':
    main()
