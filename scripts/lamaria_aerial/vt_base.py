"""Vote over time: GNSS baselines without the truth, same output format as vt_run.py (OUT/runs/<tag>/<seq>.csv).

  vt_base.py --seq S [...]
  B_fixes  : the last kept GNSS fix not older than 2 s (no heading);
  B_fitall : C1 odometry with one rigid 2D fit (yaw, shift) to all kept fixes up to the time (causal; Huber IRLS,
             k = 5 m; needs >= 10 fixes spanning >= 10 m);
  B_fit60  : the same fit over the fixes of the last 60 s;
  B_G1c / B_G2c : OKVIS2-X with GNSS in the back-end (lamaria_gnssokvis r1, rows G1 / G2), causal pose p_G = T_GW p_W
             (frames after the GPS initialisation; heading = yaw of the causal T_GW correction);
  B_G1f / B_G2f : the same runs, final global trajectory after the final BA (not causal; no heading).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import vt_common as V


def rigid(X, Y, w):
    ca, cb = (w[:, None] * X).sum(0) / w.sum(), (w[:, None] * Y).sum(0) / w.sum()
    H = ((X - ca) * w[:, None]).T @ (Y - cb)
    a = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    return a, cb - V.R2(a) @ ca


def fit(X, Y, k=5.0, it=6):
    if len(X) < 10 or np.ptp(X, axis=0).max() < 10:
        return None
    w = np.ones(len(X))
    for _ in range(it):
        a, t = rigid(X, Y, w)
        r = np.hypot(*(X @ V.R2(a).T + t - Y).T)
        w = np.where(r <= k, 1.0, k / np.maximum(r, 1e-9))
    return a, t


def fit_rows(ts, pW, tf, Pf, Xf, win):
    rows = []
    for k, t in enumerate(ts):
        m = tf <= t
        if win is not None:
            m &= tf > t - int(win * 1e9)
        r = fit(Xf[m], Pf[m])
        if r is None:
            rows.append((t, np.nan, np.nan, np.nan, np.nan))
        else:
            a, tt = r
            q = V.R2(a) @ pW[k] + tt
            rows.append((t, q[0], q[1], a, np.nan))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', nargs='+', required=True)
    a = ap.parse_args()
    for s in a.seq:
        o = V.Odo(s)
        S = V.steps(o)
        ts, pW = S['ts'], S['pW']
        tf, Pf, af = V.fixes(s)
        Xf = o.p_at(tf)
        out = {}
        j = np.searchsorted(tf, ts, side='right') - 1
        ok = (j >= 0) & ((ts - tf[j.clip(0)]) <= 2e9)
        out['B_fixes'] = pd.DataFrame(dict(t_ns=ts, x=np.where(ok, Pf[j.clip(0), 0], np.nan),
                                           y=np.where(ok, Pf[j.clip(0), 1], np.nan), th=np.nan, conf=np.nan))
        cols = ['t_ns', 'x', 'y', 'th', 'conf']
        out['B_fitall'] = pd.DataFrame(fit_rows(ts, pW, tf, Pf, Xf, None), columns=cols)
        out['B_fit60'] = pd.DataFrame(fit_rows(ts, pW, tf, Pf, Xf, 60.0), columns=cols)
        for g in ('G1', 'G2'):
            d = V.GNS / 'r1' / s / g / 'raw'
            if not (d / 'done').exists():
                continue
            c = pd.read_csv(d / 'causal_trajectory.csv').drop_duplicates('state_id', keep='first')
            w = pd.read_csv(d / 'causal_T_GW.csv').drop_duplicates('state_id', keep='first')
            m = c.merge(w, on='state_id', suffixes=('', '_g')).sort_values('t_ns')
            qg = m[['qx_g', 'qy_g', 'qz_g', 'qw_g']].to_numpy(float)
            rg = m[['px_g', 'py_g', 'pz_g']].to_numpy(float)
            init = (np.abs(rg).sum(1) > 0) | (np.abs(qg[:, 3]) < 1.0 - 1e-12)
            R = Rotation.from_quat(qg).as_matrix()
            P = np.einsum('nij,nj->ni', R, m[['px', 'py', 'pz']].to_numpy(float)) + rg
            yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
            t = m['t_ns'].to_numpy(np.int64)
            jj = np.searchsorted(t, ts).clip(0, len(t) - 1)
            ok = init[jj] & (np.abs(t[jj] - ts) < 0.2e9)
            out[f'B_{g}c'] = pd.DataFrame(dict(t_ns=ts, x=np.where(ok, P[jj, 0], np.nan),
                                               y=np.where(ok, P[jj, 1], np.nan), th=np.where(ok, yaw[jj], np.nan),
                                               conf=np.nan))
            f = d / 'final_global_trajectory.csv'
            if f.exists() and f.stat().st_size > 100:
                b = pd.read_csv(f, skipinitialspace=True)
                tb = b['timestamp'].to_numpy(np.int64)
                ok = (ts >= tb[0]) & (ts <= tb[-1])
                out[f'B_{g}f'] = pd.DataFrame(dict(t_ns=ts, x=np.where(ok, np.interp(ts, tb, b['p_GA_G_x']), np.nan),
                                                   y=np.where(ok, np.interp(ts, tb, b['p_GA_G_y']), np.nan),
                                                   th=np.nan, conf=np.nan))
        for tag, df in out.items():
            od = V.OUT / 'runs' / tag
            od.mkdir(parents=True, exist_ok=True)
            df.to_csv(od / f'{s}.csv', index=False, float_format='%.4f')
        print(s, list(out), flush=True)


if __name__ == '__main__':
    main()
