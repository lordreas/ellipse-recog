"""Vote over time: evaluation against the truth (reads the truth; not a method). Also writes the upper bound.

  vt_eval.py --tags T [...] --seqs S [...] [--upper] [--out name]

Error at each filter step (1 s): horizontal distance of the answer to the truth IMU position in G (no alignment);
heading error = |answer heading correction - yaw of a rigid 2D fit of the odometry to the truth over +-15 s|. Shares are of the
walked time (all steps with truth); a step without answer is not within any bound. Median / 90% over the answered
steps.
--upper: U_truth60 = C1 odometry with a rigid 2D fit to the truth positions (1 s) of the last 60 s (causal window).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import common as lc
import vt_base as B
import vt_common as V

_T = {}


def truth(seq):
    if seq not in _T:
        tg, Tg, _ = lc.truth_imu(seq, lc.okvis_trajectory(seq, 'log'))
        _T[seq] = (tg.astype(np.int64), Tg)
    return _T[seq]


def truth_at(seq, o, ts):
    tg, Tg = truth(seq)
    Tt, ok = lc.interp_poses(tg, Tg, ts)
    j = np.searchsorted(tg, ts).clip(1, len(tg) - 1)
    ok &= (tg[j] - tg[j - 1]) * 1e-9 <= 1.1
    # heading of the frame correction: yaw of a rigid 2D fit of the odometry positions to the truth positions over
    # +-15 s (the instantaneous correction T_GS T_WS^-1 swings by about 15 deg with the head motion: time offset)
    pw = o.p_at(ts)
    pg = Tt[:, :2, 3]
    yaw = np.full(len(ts), np.nan)
    for k in range(len(ts)):
        m = ok & (np.abs(ts - ts[k]) <= 15e9)
        if m.sum() >= 5 and np.ptp(pw[m], axis=0).max() > 3:
            yaw[k] = B.rigid(pw[m], pg[m], np.ones(m.sum()))[0]
    return pg, yaw, ok


def upper(seq):
    o = V.Odo(seq)
    S = V.steps(o)
    ts, pW = S['ts'], S['pW']
    pg, _, ok = truth_at(seq, o, ts)
    rows = []
    for k, t in enumerate(ts):
        m = ok & (ts <= t) & (ts > t - 60e9)
        r = B.fit(pW[m], pg[m], k=1e9, it=1) if m.sum() >= 10 else None
        if r is None:
            rows.append((t, np.nan, np.nan, np.nan, np.nan))
        else:
            q = V.R2(r[0]) @ pW[k] + r[1]
            rows.append((t, q[0], q[1], r[0], np.nan))
    od = V.OUT / 'runs' / 'U_truth60'
    od.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=['t_ns', 'x', 'y', 'th', 'conf']).to_csv(od / f'{seq}.csv', index=False,
                                                                        float_format='%.4f')


def errors(tag, seq, o=None):
    """Per-step frame: t_ns, err (m, nan if no answer), herr (deg), conf, scene."""
    f = V.OUT / 'runs' / tag / f'{seq}.csv'
    if not f.exists():
        return None
    d = pd.read_csv(f)
    o = o or V.Odo(seq)
    ts = d.t_ns.to_numpy(np.int64)
    pg, yg, ok = truth_at(seq, o, ts)
    e = np.hypot(d.x - pg[:, 0], d.y - pg[:, 1]).to_numpy()
    h = np.abs(np.degrees(V.wrap(d.th.to_numpy() - yg)))
    sc = np.array([''] * len(ts), dtype=object)
    for t0, t1, lab in V.scene_of(seq):
        sc[(ts >= t0) & (ts < t1)] = lab
    out = pd.DataFrame(dict(t_ns=ts, err=e, herr=h, conf=d.conf.to_numpy(), scene=sc))
    return out[ok].reset_index(drop=True)


def stats(E):
    e = E.err.to_numpy()
    a = np.isfinite(e)
    n = len(e)
    return dict(n=n, answered=a.mean() if n else np.nan,
                med=np.median(e[a]) if a.any() else np.nan, p90=np.quantile(e[a], 0.9) if a.any() else np.nan,
                w1=(e[a] <= 1).sum() / n if n else np.nan, w2=(e[a] <= 2).sum() / n if n else np.nan,
                w5=(e[a] <= 5).sum() / n if n else np.nan,
                hmed=np.nanmedian(E.herr) if np.isfinite(E.herr).any() else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', default=[])
    ap.add_argument('--seqs', nargs='+', required=True)
    ap.add_argument('--upper', action='store_true')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.upper:
        for s in a.seqs:
            upper(s)
        if 'U_truth60' not in a.tags:
            a.tags.append('U_truth60')
    rows = []
    allE = []
    for s in a.seqs:
        o = V.Odo(s)
        for tg in a.tags:
            E = errors(tg, s, o)
            if E is None:
                continue
            E['tag'], E['seq'], E['group'] = tg, s, V.GROUP[s]
            allE.append(E)
            rows.append(dict(tag=tg, seq=s, group=V.GROUP[s], **stats(E)))
    for g in ('dev', 'held', 'test'):
        for tg in a.tags:
            Es = [E for E in allE if E.tag.iloc[0] == tg and E.group.iloc[0] == g]
            if Es:
                rows.append(dict(tag=tg, seq='ALL', group=g, **stats(pd.concat(Es))))
    R = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(R.round(3).to_string(index=False))
    if a.out:
        R.to_csv(V.OUT / f'eval_{a.out}.csv', index=False)
        pd.concat(allE).to_csv(V.OUT / f'steps_{a.out}.csv.gz', index=False, float_format='%.3f')


if __name__ == '__main__':
    main()
