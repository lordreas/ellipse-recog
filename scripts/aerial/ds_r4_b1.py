"""Round 4, B1 (agent "desc", docs/sat_desc.md section 12): ORACLE count of true triples and true pairs against
chance candidates, at 12,000 and 30,000 Harris corners per km2.

True (all queries): query tuples by the engine's rule (``core.levels.anchor_triples`` / ``anchor_pairs``: each anchor
with its ``take`` nearest within 80 m, span 10-150 m; query take 12, triples capped at the 4,096 of largest span) whose
corners all repeat (nearest map corner within 2 m at the true pose, direction within 10 deg) and whose map
counterpart is a map tuple by the same rule (map take 8, and 16 as the looser rule); with the 8-byte code at 1/8 and
1/64 of the AMtown01 chance pairs on every corner.
Chance (every 10th query): candidates of the query tuples against the map tuples of a 1 km2 window 1.5 km from the
true place (no true place inside): triples with the sorted sides within 2.5 m (L-infinity, the hash radius), the
heading from the side between the corners opposite the shortest and the middle side; pairs with the distance within
2.5 m, both orders; then the direction test (every corner within 10 deg, period 90 deg) and the code test. Per km2;
times 625 for the 625 km2 map.

    scripts/tools/mem_run.sh 10 env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r4_b1.py --seq AMvalley01 --k 30
Output: results/ds-r4-b1-<seq>-<k>k.csv (per query) and a summary row in results/ds-r4-b1-summary.csv.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_r3_reg  # noqa: E402

ds_r3_reg.register()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
import ds_r3 as R3  # noqa: E402
import ds_size as SZ  # noqa: E402
from ellipse_recog.core.levels import anchor_pairs, anchor_triples  # noqa: E402

RAD, SMIN, SMAX, QTAKE, CAP, HR = 80.0, 10.0, 150.0, 12, 4096, 2.5
TOL = math.radians(10.0)
POP = R3.POP


def cos64(a, b):
    return 1.0 - 2.0 * POP[a ^ b].sum(-1) / 64.0


def capped(q, T):
    if len(T) <= CAP:
        return T
    P = q[T]
    sp = np.max(np.linalg.norm(P[:, :, None] - P[:, None], axis=-1), axis=(1, 2))
    return T[np.argsort(-sp, kind='stable')[:CAP]]


def keyset(T):
    T = np.sort(T, 1)
    return set(map(tuple, T.tolist()))


def sides(x, T):
    """Sorted sides, and the corners ordered (opposite the shortest, the middle, the longest side)."""
    P = x[T]
    s = np.stack([np.linalg.norm(P[:, 1] - P[:, 2], axis=1), np.linalg.norm(P[:, 0] - P[:, 2], axis=1),
                  np.linalg.norm(P[:, 0] - P[:, 1], axis=1)], 1)
    o = np.argsort(s, 1, kind='stable')
    return np.take_along_axis(s, o, 1), np.take_along_axis(T, o, 1)


def dir_ok(qd, md, psi):
    ok = D.angdiff(qd + psi, md, np.pi / 2) <= TOL
    return ok | ~np.isfinite(qd) | ~np.isfinite(md)


def chance_triples(q, qd, qcb, QT, mx, md, mc, MT, t8, t64):
    """Candidates (dir, code 1/8, code 1/64) of the query triples against the map triples (all banks by heading)."""
    sq, oq = sides(q, QT)
    sm, om = sides(mx, MT)
    tree = cKDTree(sm)
    out = np.zeros(3)
    for i in range(len(sq)):                           # one query triple at a time (bounded memory)
        js = np.asarray(tree.query_ball_point(sq[i], HR, p=np.inf, return_sorted=False), np.int64)
        if not len(js):
            continue
        a, b = oq[i][0], oq[i][1]
        vq = q[b] - q[a]
        A, B = om[js, 0], om[js, 1]
        vm = mx[B] - mx[A]
        psi = np.arctan2(vm[:, 1], vm[:, 0]) - math.atan2(vq[1], vq[0])
        ok = np.ones(len(js), bool)
        for c in range(3):
            ok &= dir_ok(qd[oq[i][c]], md[om[js, c]], psi)
        if not ok.any():
            continue
        out[0] += ok.sum()
        js, psi = js[ok], psi[ok]
        bank = (np.floor(np.mod(psi, 2 * np.pi) / (2 * np.pi / 12) + 0.5).astype(int)) % 12
        cs = np.stack([cos64(qcb[bank, oq[i][c]], mc[om[js, c]]) for c in range(3)], 1).min(1)
        out[1] += (cs >= t8).sum()
        out[2] += (cs >= t64).sum()
    return out


def chance_pairs(q, qd, qcb, QP, mx, md, mc, MP, t8, t64):
    dq = np.linalg.norm(q[QP[:, 1]] - q[QP[:, 0]], axis=1)
    dm = np.linalg.norm(mx[MP[:, 1]] - mx[MP[:, 0]], axis=1)
    o = np.argsort(dm)
    dm, MP = dm[o], MP[o]
    am = np.arctan2(*(mx[MP[:, 1]] - mx[MP[:, 0]]).T[::-1])
    lo, hi = np.searchsorted(dm, dq - HR), np.searchsorted(dm, dq + HR)
    out = np.zeros(3)
    for i in range(len(QP)):
        if hi[i] <= lo[i]:
            continue
        js = np.arange(lo[i], hi[i])
        a, b = QP[i]
        aq = math.atan2(q[b, 1] - q[a, 1], q[b, 0] - q[a, 0])
        for (u, v, extra) in ((MP[js, 0], MP[js, 1], 0.0), (MP[js, 1], MP[js, 0], np.pi)):   # both orders
            psi = am[js] + extra - aq
            ok = dir_ok(qd[a], md[u], psi) & dir_ok(qd[b], md[v], psi)
            if not ok.any():
                continue
            out[0] += ok.sum()
            bank = (np.floor(np.mod(psi[ok], 2 * np.pi) / (2 * np.pi / 12) + 0.5).astype(int)) % 12
            cs = np.minimum(cos64(qcb[bank, a], mc[u[ok]]), cos64(qcb[bank, b], mc[v[ok]]))
            out[1] += (cs >= t8).sum()
            out[2] += (cs >= t64).sum()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--k', type=int, default=30)
    ap.add_argument('--every', type=int, default=10, help='chance on every n-th query')
    a = ap.parse_args()
    from ellipse_recog.aerial import pieces as PC
    det = f'harris05_d{a.k}k_ow4'
    mp = f'big_d_{det}_z19'
    seq = DV.make_seq(a.seq)
    mx = np.asarray(PC.box_landmarks(mp, 12500.0))[:, :2]
    md = np.asarray(PC.box_dirs(mp, 12500.0, det), np.float64)
    mc = np.load(R3.code_path(mp, 12500.0))
    tree = cKDTree(mx)
    qcodes = np.load(R3.qcode_path(a.seq, det))
    thr = json.load(open(f'{SZ.SIZE}/thr.json'))['bin64']
    t8, t64 = thr['thr8'], thr['thr64']
    rows, t0 = [], time.time()
    for k, f in enumerate(seq.frames):
        R, t, _ = seq.truth(int(f))
        R, t = np.asarray(R)[:2, :2], np.asarray(t)[:2]
        h = DV.heading(R)
        q80, qd = seq.points(int(f), det)
        q = q80 * seq.agl(int(f)) / 80.0
        qcb = qcodes[f'f{int(f)}']
        b = int(np.floor(h / (2 * np.pi / 12) + 0.5)) % 12
        P = q @ R.T + t
        dd, jj = tree.query(P, distance_upper_bound=2.0)
        rep = np.isfinite(dd)
        rep[rep] = dir_ok(qd[rep], md[jj[rep]], h)
        m_of = np.where(rep, jj, -1)
        c_q = np.full(len(q), -9.0)
        c_q[rep] = cos64(qcb[b, rep.nonzero()[0]], mc[jj[rep]])
        QT = anchor_triples(q, QTAKE, RAD, SMIN, SMAX)
        QTc = capped(q, QT)
        QP = anchor_pairs(q, QTAKE, RAD, SMIN, SMAX)
        loc = np.flatnonzero(np.all(np.abs(mx - P.mean(0)) <= np.abs(P - P.mean(0)).max(0) + 120.0, 1))
        row = dict(frame=int(f), agl=seq.agl(int(f)), n=len(q), repeated=int(rep.sum()), q_triples=len(QT),
                   q_triples_capped=len(QTc), q_pairs=len(QP))
        for take in (8, 16):
            MT = keyset(loc[anchor_triples(mx[loc], take, RAD, SMIN, SMAX)])
            MP = keyset(loc[anchor_pairs(mx[loc], take, RAD, SMIN, SMAX)])
            for name, T, S in (('t3', QT, MT), ('t3cap', QTc, MT), ('t2', QP, MP)):
                ok = np.all(rep[T], 1)
                cand = T[ok]
                tr = [tuple(sorted(m_of[r].tolist())) in S and len(set(m_of[r].tolist())) == len(r) for r in cand]
                tr = np.asarray(tr, bool)
                cmin = c_q[cand].min(1) if len(cand) else np.zeros(0)
                row[f'{name}_m{take}'] = int(tr.sum())
                row[f'{name}_m{take}_c8'] = int((tr & (cmin >= t8)).sum())
                row[f'{name}_m{take}_c64'] = int((tr & (cmin >= t64)).sum())
        if k % a.every == 0:                           # chance: a 1 km2 window 1.5 km from the true place
            rng = np.random.default_rng(int(f))
            ang = rng.uniform(0, 2 * np.pi)
            cw = t + 1500.0 * np.array([math.cos(ang), math.sin(ang)])
            win = np.flatnonzero(np.all(np.abs(mx - cw) <= 500.0, 1))
            for take in (8, 16):
                MT = win[anchor_triples(mx[win], take, RAD, SMIN, SMAX)]
                MP = win[anchor_pairs(mx[win], take, RAD, SMIN, SMAX)]
                c3 = chance_triples(q, qd, qcb, QTc, mx, md, mc, MT, t8, t64)
                c2 = chance_pairs(q, qd, qcb, QP, mx, md, mc, MP, t8, t64)
                for nm, c in (('c3', c3), ('c2', c2)):
                    row.update({f'{nm}_m{take}_dir': c[0], f'{nm}_m{take}_c8': c[1], f'{nm}_m{take}_c64': c[2]})
        rows.append(row)
        if k % 50 == 0:
            print(f'  {a.seq} {a.k}k {k}/{len(seq.frames)} {time.time() - t0:.0f} s', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f'{D.RES}/ds-r4-b1-{a.seq}-{a.k}k.csv', index=False)
    print(f'{a.seq} {a.k}k: {len(df)} queries, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
