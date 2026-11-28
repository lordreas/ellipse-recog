"""Round 5 (agent "desc", docs/sat_desc.md section 13): would a vote from SINGLE corners work? ORACLE count.

Each query corner is matched to every map corner of the box whose 8-byte code (64 sign bits) is within a Hamming
threshold; the o4 edge direction gives 4 headings per pair (period 90 deg), each heading picks its rotation bank; a
match votes for one pose bin (5 m, 10 deg).
- Thresholds: the Hamming distances of random pairs (query code of a random bank against random map codes of the
  box) of the AMtown01 tune part at 1/64, 1/256, 1/1024; each flight's realised share s from its own random pairs.
- True votes: query corners with the nearest map corner within 2 m at the true pose (direction within 10 deg) whose
  code (bank of the true heading) passes the threshold.
- Chance: Nq x Nm x 4 x s votes per query over the pose bins of the occupied map area (100 m cells holding a map
  corner) x 36 headings; lambda per bin; best chance bin = the smallest k with bins x P(Poisson >= k) < 0.5.

    env -u PYTHONPATH .venv/bin/python scripts/aerial/ds_r5_single.py --seq AMvalley01 --k 30 --half 12500
Output: one row per (flight, density, map, level) appended to results/ds-r5-single.csv.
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
from scipy.stats import poisson  # noqa: E402

import ds_devio as DV  # noqa: E402
import ds_lib as D  # noqa: E402
import ds_r3 as R3  # noqa: E402

LEVELS = (64, 256, 1024)
POP = R3.POP


def hamming_hist(seq, det, mc, rng, n_map=256):
    qc = np.load(R3.qcode_path(seq.name, det))
    h = np.zeros(65)
    for f in seq.frames:
        c = qc[f'f{int(f)}'][rng.integers(12)]
        m = mc[rng.integers(len(mc), size=n_map)]
        d = POP[c[:, None, :] ^ m[None, :, :]].sum(-1).ravel()
        h += np.bincount(d, minlength=65)
    return h / h.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--k', type=int, default=30)
    ap.add_argument('--half', type=float, default=None)
    ap.add_argument('--area', default='amtown')
    ap.add_argument('--qdet', default=None)
    a = ap.parse_args()
    from ellipse_recog.aerial import pieces as PC
    det = f'harris05_d{a.k}k_ow4'
    mp = f'big_d_{det}_z19'
    qdet = a.qdet or det
    seq = DV.make_seq(a.seq)
    seq.name = a.seq
    mx = np.asarray(PC.box_landmarks(mp, a.half, a.area))[:, :2]
    md = np.asarray(PC.box_dirs(mp, a.half, det, a.area), np.float64)
    mc = np.load(R3.code_path(mp, a.half, a.area))
    occ = len(np.unique(np.floor(mx / 100.0).astype(np.int64) @ np.array([1, 1 << 24]))) * 0.01   # km2
    bins = occ * 1e6 / 25.0 * 36
    rng = np.random.default_rng(5)
    ref = DV.make_seq('AMtown01-tune')
    ref.name = 'AMtown01-tune'
    cdf_ref = np.cumsum(hamming_hist(ref, det, mc, rng) if a.area == 'amtown' else
                        json.load(open(f'{D.RES}/ds-r5-ref-{a.k}k.json'))['pdf'])
    if a.area == 'amtown':
        json.dump(dict(pdf=np.diff(np.r_[0, cdf_ref]).tolist()), open(f'{D.RES}/ds-r5-ref-{a.k}k.json', 'w'))
    thr = {L: int(np.flatnonzero(cdf_ref <= 1.0 / L)[-1]) for L in LEVELS}   # Hamming <= thr
    cdf = np.cumsum(hamming_hist(seq, qdet, mc, rng))
    tree = cKDTree(mx)
    qc = np.load(R3.qcode_path(a.seq, qdet))
    rows = []
    for f in seq.frames:
        R, t, _ = seq.truth(int(f))
        R, t = np.asarray(R)[:2, :2], np.asarray(t)[:2]
        hd = DV.heading(R)
        q80, qd = seq.points(int(f), qdet)
        q = q80 * seq.agl(int(f)) / 80.0
        dd, jj = tree.query(q @ R.T + t, distance_upper_bound=2.0)
        rep = np.isfinite(dd)
        rep[rep] = D.angdiff(qd[rep] + hd, md[jj[rep]], np.pi / 2) <= math.radians(10.0)
        b = int(np.floor(hd / (2 * np.pi / 12) + 0.5)) % 12
        ham = POP[qc[f'f{int(f)}'][b][rep] ^ mc[jj[rep]]].sum(-1)
        rows.append([len(q), int(rep.sum())] + [int((ham <= thr[L]).sum()) for L in LEVELS])
    v = np.asarray(rows)
    out = []
    for i, L in enumerate(LEVELS):
        s = float(cdf[thr[L]])
        cand = v[:, 0] * len(mx) * 4 * s
        lam = cand / bins
        kstar = np.array([next(k for k in range(1, 400) if bins * poisson.sf(k - 1, x) < 0.5) for x in lam])
        out.append(dict(flight=a.seq, corners_per_km2=a.k * 1000, map=f'{a.area} {occ:.0f} km2 occupied',
                        level=f'1/{L}', hamming_max=thr[L], share_here=s, query_corners=float(np.median(v[:, 0])),
                        map_corners=len(mx), repeated=float(np.median(v[:, 1])), true_votes=float(np.median(v[:, 2 + i])),
                        candidates=float(np.median(cand)), lambda_bin=float(np.median(lam)),
                        best_chance_bin=float(np.median(kstar)), share_true_above=float(np.mean(v[:, 2 + i] > kstar))))
    p = f'{D.RES}/ds-r5-single.csv'
    df = pd.DataFrame(out)
    if os.path.exists(p):
        old = pd.read_csv(p)
        df = pd.concat([old, df], ignore_index=True)       # the runner starts from an empty file
    df.to_csv(p, index=False)
    print(pd.DataFrame(out).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
