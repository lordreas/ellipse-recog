"""False-answer audit, section 10 (docs/fp_audit.md): the stored GICP odometry of the accumulated window against the
ground truth (evaluator side only), on the Road Trip routes.

  odo_check.py case DRIVE STAMP...   per-view numbers of the windows of these accumulated queries
  odo_check.py all                   every accumulated Road Trip query: window path by odometry against the truth,
                                     largest view offset, label; writes fp_audit/odo_windows.pkl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fp_frames as F  # noqa: E402

NIGHT = next(p for p in (HERE.parents[1] / 'scripts' / 'boreas', Path('/home/leonard/git/ellipse-recog/.claude/worktrees/boreas-night/scripts/boreas'))
             if (p / 'rt_night.py').exists())   # rt_night.py on devel, else the old boreas-night worktree
sys.path.insert(0, str(NIGHT))
import rt_night as N  # noqa: E402

STEP, LMAX = 10.0, 60.0          # Accum (scripts/lidar_benchmarks/lc.py), frozen


class Drive:
    """Odometry chain and truth poses of one drive (index = position among the scans of FullDrive)."""

    def __init__(self, q):
        self.D = N.FullDrive(q)
        rel = np.load(N.odo_file(q))
        P = np.tile(np.eye(4), (len(rel), 1, 1))
        for j in range(1, len(rel)):
            P[j] = P[j - 1] @ np.linalg.inv(rel[j])
        self.P, self.rel = P, rel
        self.path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]
        self.G = None

    def truth(self):
        if self.G is None:
            self.G = self.D.poses()
            self.gpath = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.G[:, :3, 3], axis=0), axis=1))]
        return self.G

    def views(self, i):
        out, mark = [], STEP
        for j in range(i - 1, -1, -1):
            d = self.path[i] - self.path[j]
            if d > LMAX + 1e-9:
                break
            if d >= mark:
                out.append(j)
                mark += STEP
        return out

    def window(self, i):
        G = self.truth()
        v = self.views(i)
        if not v:
            return dict(n_views=0, odo_path=0.0, true_path=0.0, ratio=np.nan, max_off=0.0, acc_max=0.0, speed_jump=1.0, gap=False, persist=False)
        j = v[-1]
        off = []
        for k in v:
            To = np.linalg.inv(self.P[i]) @ self.P[k]
            Tg = np.linalg.inv(G[i]) @ G[k]
            off.append(np.linalg.norm(To[:3, 3] - Tg[:3, 3]))
        tp = self.gpath[i] - self.gpath[j]
        t = self.D.stamps[j:i + 1] * 1e-6                     # check without ground truth: speed of each odometry
        dt = np.diff(t)                                        # step from the scan times; largest change of speed
        v_ = np.linalg.norm(self.rel[j + 1:i + 1, :3, 3], axis=1) / np.maximum(dt, 1e-3)
        acc = np.abs(np.diff(v_)) / np.maximum(dt[1:], 1e-3) if len(v_) > 1 else np.zeros(1)
        fast = (v_[1:] > 2.0) & (v_[:-1] > 2.0) if len(v_) > 1 else np.zeros(1, bool)
        jump = np.maximum(v_[1:], v_[:-1]) / np.maximum(np.minimum(v_[1:], v_[:-1]), 1e-3) if len(v_) > 1 else np.ones(1)
        return dict(n_views=len(v), odo_path=self.path[i] - self.path[j], true_path=tp, acc_max=float(acc.max()),
                    speed_jump=float(jump[fast].max()) if fast.any() else 1.0,
                    gap=bool((dt > 1.5 * np.median(dt)).any()),
                    persist=bool(any(v_[k - 1] > 2.0 and min(v_[k], v_[k + 1]) > 1.5 * v_[k - 1]
                                     for k in range(1, len(v_) - 1))),
                    ratio=(self.path[i] - self.path[j]) / tp if tp > 1e-6 else np.nan, max_off=float(max(off)),
                    last_step=float(np.linalg.norm(self.rel[i][:3, 3])))


def cmd_case(a):
    d = Drive(a.drive)
    G = d.truth()
    for s in a.stamps:
        i = d.D.pos[int(float(s))]
        w = d.window(i)
        print(f'query scan {i}: views {d.views(i)}', {k: round(v, 2) for k, v in w.items()})
        for k in d.views(i):
            To = np.linalg.inv(d.P[i]) @ d.P[k]
            Tg = np.linalg.inv(G[i]) @ G[k]
            print(f'   view {k}: odometry {np.linalg.norm(To[:3, 3]):6.2f} m, truth {np.linalg.norm(Tg[:3, 3]):6.2f} m, '
                  f'offset {np.linalg.norm(To[:3, 3] - Tg[:3, 3]):6.2f} m')
    lo, hi = d.D.pos[int(float(a.stamps[0]))] - 80, d.D.pos[int(float(a.stamps[-1]))] + 5
    st = np.linalg.norm(d.rel[lo:hi, :3, 3], axis=1)
    gt = np.linalg.norm(np.diff(G[lo - 1:hi, :3, 3], axis=0), axis=1)
    print('per-scan step, odometry / truth (m), scans', lo, '..', hi - 1)
    print(' '.join(f'{x:.2f}/{y:.2f}' for x, y in zip(st, gt)))
    print('truth position of the query:', G[d.D.pos[int(float(a.stamps[-1]))], :3, 3].round(1))


def cmd_all(a):
    f = F.load()
    f = f[f['set'].str.startswith('rt_') & (f['row'] == 'ours_ufa')]
    out = []
    for q, g in f.groupby('seq'):
        if not N.odo_file(q).exists():
            continue
        d = Drive(q)
        for _, r in g.iterrows():
            i = d.D.pos.get(int(r['stamp']))
            if i is None or i >= len(d.P):
                continue
            out.append(dict(set=r['set'], seq=q, frame=int(r['frame']), stamp=int(r['stamp']), lab=r['lab'],
                            te=r['te'], d_map=r['d_map'], direction=r['direction'], **d.window(i)))
        print(q, len(out), flush=True)
    x = pd.DataFrame(out)
    x.to_pickle(F.OUT / 'odo_windows.pkl')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['case', 'all'])
    ap.add_argument('drive', nargs='?')
    ap.add_argument('stamps', nargs='*')
    a = ap.parse_args()
    {'case': cmd_case, 'all': cmd_all}[a.cmd](a)


if __name__ == '__main__':
    main()
