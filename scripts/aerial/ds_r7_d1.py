"""Round 7, D1 (agent "desc", docs/sat_desc.md section 15): a chance level from outside the list for the first
hypothesis of the round-6 single-corner lists (``r6s-<seq>``, every 5th query, with control). No truth, no control
flight in the rules; the truth only in the labels (``ni`` tables of round 6).

Per query and list (in-map, control), the first hypothesis of the code-count order: its code count c (dense corners,
2 m, one-to-one, direction 10 deg, 8-byte code at 1/64), the query's corners n, the local probability p of a count
pair (map corner density within 40 m, as the rescore); the same count at 2,000 random poses (random position in the
5 km piece of the first hypothesis, random heading), which also gives the code's chance share s on that piece.
- (a) tail of the random-pose scores (binomial tail of c with the AMtown01 share): exponential above their 0.9
  quantile, threshold for a box of B pose bins (occupied area / 25 m2 x 36) at level 1e-3: u + beta ln(0.1 B / 1e-3).
- (b) binomial model of the first hypothesis with the piece's share s: accept if B x P(X >= c | n, p s) < alpha.
- (c) the two-view agreement alone (no score threshold): the ``two_views`` column of the round-6 decision tables.

    scripts/tools/mem_run.sh 8 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r7_d1.py --seq AMvalley01
Output: results/ds-r7-d1-<seq>.csv (per query and list).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_r3_reg  # noqa: E402

ds_r3_reg.register()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.stats import binom  # noqa: E402

import ds_dev as DS  # noqa: E402
import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
import ds_r3 as R3  # noqa: E402
import ds_size as SZ  # noqa: E402

NPOSE, BINS = 2000, 630e6 / 25.0 * 36


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    a = ap.parse_args()
    from ellipse_recog.aerial import pieces as PC
    from ellipse_recog.aerial.pieces import PieceGrid
    det, mp, half = 'harris05_d30k_ow4', 'big_d_harris05_d30k_ow4_z19', 12500.0
    seq = DV.make_seq(a.seq)
    mx = np.asarray(PC.box_landmarks(mp, half))[:, :2]
    md = np.asarray(PC.box_dirs(mp, half, det), np.float64)
    mc = np.load(R3.code_path(mp, half))
    tree = cKDTree(mx)
    thr = json.load(open(f'{SZ.SIZE}/thr.json'))['bin64']
    ham_max = int(round((1 - thr['thr64']) * 32))          # cosine 1 - 2 h / 64 >= thr64
    s_glob = thr['chance_kept64']
    meta = json.load(open(f'{D.OUT}/pieces_runs/ds-r3-{a.seq}-30k-h12500/meta.json'))
    g = PieceGrid(meta['lo'], meta['hi'], meta['size'])
    qcf = np.load(R3.qcode_path(a.seq, det))
    rng = np.random.default_rng(7)

    def count(q, qd, qc, t, h):
        c_, s_ = math.cos(h), math.sin(h)
        dd, jj = tree.query(q @ np.array([[c_, -s_], [s_, c_]]).T + t, distance_upper_bound=DS.R_COUNT)
        hit = np.isfinite(dd)
        qi, mj, dj = np.flatnonzero(hit), jj[hit], dd[hit]
        if len(qi):
            o = np.lexsort((dj, mj))
            first = np.r_[True, mj[o][1:] != mj[o][:-1]]
            qi, mj = qi[o][first], mj[o][first]
        ok = D.angdiff(qd[qi] + h, md[mj], np.pi / 2) <= DS.TOL
        qi, mj = qi[ok], mj[ok]
        b = int(np.floor(h / (2 * np.pi / 12) + 0.5)) % 12
        hm = R3.POP[qc[b, qi] ^ mc[mj]].sum(-1)
        rho = tree.query_ball_point(t, DS.REACH, return_length=True) / (math.pi * DS.REACH ** 2)
        p = float(np.clip((1 - math.exp(-rho * math.pi * DS.R_COUNT ** 2)) * DS.F_DIR, 1e-4, 1 - 1e-9))
        return int((hm <= ham_max).sum()), len(hm), p

    rows = []
    for suf in ('', '-nim'):
        z = np.load(f'{D.RES}/ds-dev-ord-r6s-{a.seq}{suf}-rts.npz')
        for k, f in enumerate(z['frame']):
            q80, qd = seq.points(int(f), det)
            q = q80 * seq.agl(int(f)) / 80.0
            qc = qcf[f'f{int(f)}']
            t1, h1 = z['t'][k, 0, :2], float(z['head'][k, 0])
            if not np.isfinite(h1):
                rows.append(dict(frame=int(f), list=suf or 'in-map'))
                continue
            c1, pairs1, p1 = count(q, qd, qc, t1, h1)
            box = next(g.box(pc) for pc in range(len(g)) if np.all((t1 >= g.box(pc)[0]) & (t1 < g.box(pc)[1])))
            cs, npair, ps = [], [], []
            for _ in range(NPOSE):
                t = np.array([rng.uniform(box[0][0], box[1][0]), rng.uniform(box[0][1], box[1][1])])
                c, n_, p = count(q, qd, qc, t, rng.uniform(0, 2 * np.pi))
                cs.append(c), npair.append(n_), ps.append(p)
            cs, npair, ps = np.asarray(cs), np.asarray(npair), np.asarray(ps)
            s_piece = max(float(cs.sum()) / max(float(npair.sum()), 1.0), 1e-4)
            n = len(q)
            sc = -binom.logsf(cs - 1, n, ps * s_glob) / math.log(10)
            sc1 = -binom.logsf(c1 - 1, n, p1 * s_glob) / math.log(10)
            u = float(np.quantile(sc, 0.9))
            beta = max(float((sc[sc > u] - u).mean()) if (sc > u).any() else 0.0, 1e-3)
            thr_a = u + beta * math.log(0.1 * BINS / 1e-3) / math.log(10) * math.log(10)
            log_pb = binom.logsf(c1 - 1, n, p1 * s_piece) / math.log(10) + math.log10(BINS)
            rows.append(dict(frame=int(f), list=suf or 'in-map', c1=c1, n=n, p1=p1, s_piece=s_piece, score1=sc1,
                             thr_a=thr_a, log10_b=log_pb, rand_max=float(sc.max())))
        print(f'{a.seq}{suf}: {len(z["frame"])} queries', flush=True)
    pd.DataFrame(rows).to_csv(f'{D.RES}/ds-r7-d1-{a.seq}.csv', index=False)


if __name__ == '__main__':
    main()
