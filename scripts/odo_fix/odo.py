"""Scan-to-scan GICP odometry of the accumulated query (docs/odo_fix.md), variants of the initial guess and of the
step choice. No ground truth: the only inputs are the scans and their reference times (the time stamp of the paired
camera image, to which the loader moves every scan; sensor data, not truth).

Variants (any combination of letters):
  base  the stored odometry (rt_night.cmd_odo): guess = previous step, one GICP run
  A     guess = previous step scaled by the ratio of the reference-time steps (now / before)
  B     when the GICP step differs from the guess by more than B_DIFF, run GICP again from zero motion and from the
        last step that agreed with its guess (scaled by time), keep the result with the most inliers
  G     GICP on the points more than Z_CUT above... below the sensor removed: only points higher than Z_CUT (scan
        frame) are registered; the ground, whose scan rings move with the vehicle, is left out
  C     along the weakest translation direction of the GICP information matrix, if it is weak (smallest / largest
        eigenvalue of the translation block below C_RATIO), take the motion of the guess

All variants of one drive run in one pass over the scans (each scan read and preprocessed once).

  odo.py run DRIVE [--variants base,A,B,C,ABC] [--n N]   writes OUT/<variant>/rel_<drive>.npy and step logs
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NIGHT = next(p for p in (ROOT / 'scripts' / 'boreas', Path('/home/leonard/git/ellipse-recog/.claude/worktrees/boreas-night/scripts/boreas'))
             if (p / 'rt_night.py').exists())   # rt_night.py on devel, else the old boreas-night worktree
sys.path.insert(0, str(NIGHT))
import rt_night as N  # noqa: E402

STORED = getattr(N, 'odo_file_stored', N.odo_file)    # odometry of the first chains (guess = previous step)

OUT = Path(os.environ.get('ODO_FIX_OUT', '/media/leonard/T9/ellipse-recog/odo_fix'))
THREADS = int(os.environ.get('ODO_THREADS', '3'))
DS, MAXC, ITERS = 0.25, 1.0, 30          # values of the stored odometry
B_DIFF = float(os.environ.get('ODO_B_DIFF', '0.5'))      # m
C_RATIO = float(os.environ.get('ODO_C_RATIO', '0.01'))
Z_CUT = float(os.environ.get('ODO_Z_CUT', '-1.0'))     # m in the scan frame: G keeps the points above (no ground)


def ref_times(D):
    """Reference time of every scan of the drive (s): the paired camera stamp (Sequence.deskewed_scan)."""
    S = D.S
    idx = np.searchsorted(S.lidar.stamps, D.stamps)
    return S.camera.stamps[S.pairing[idx]] * 1e-6


def scale(T, k):
    """Motion T scaled by k (rotation vector and translation times k)."""
    from scipy.spatial.transform import Rotation
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(Rotation.from_matrix(T[:3, :3]).as_rotvec() * k).as_matrix()
    out[:3, 3] = T[:3, 3] * k
    return out


def gicp(tgt, src, tree, init):
    import small_gicp
    r = small_gicp.align(tgt, src, tree, init, registration_type='GICP', max_correspondence_distance=MAXC,
                         num_threads=THREADS, max_iterations=ITERS)
    return np.asarray(r.T_target_source), r


def weak(r):
    """Smallest / largest eigenvalue of the translation block of the information matrix and the weak direction."""
    H = np.asarray(r.H)[3:, 3:]
    if not np.isfinite(H).all():
        return 0.0, np.zeros(3)
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    return float(w[0] / max(w[-1], 1e-12)), V[:, 0]


class Chain:
    def __init__(self, name, n):
        self.name = name
        self.A, self.B, self.C, self.G = 'A' in name, 'B' in name, 'C' in name, 'G' in name
        m = re.search(r'C([0-9.]+)', name)          # e.g. AC0.03: variant C with the ratio limit 0.03
        self.c_ratio = float(m.group(1)) if m else C_RATIO
        self.rel = np.tile(np.eye(4), (n, 1, 1))
        self.log = np.zeros((n, 5))           # ratio, inliers, error, B used, C used
        self.trust = None                     # last step that agreed with its guess, and its time step
        self.last = None                      # last step with a time step above zero, and its time step
        self.good = None                      # C: last step whose weakest direction was held (ratio above the limit)

    def step(self, j, tgt, src, tree, dt, dt_prev):
        if self.A:                            # last step with a time step above zero, scaled to this time step
            guess = scale(self.last[0], dt / self.last[1]) if self.last is not None else np.eye(4)
        else:
            guess = self.rel[j - 1] if j > 1 else np.eye(4)
        T, r = gicp(tgt, src, tree, guess)
        used_b = used_c = 0
        if self.B and j > 1 and np.linalg.norm(T[:3, 3] - guess[:3, 3]) > B_DIFF:
            starts = [np.eye(4)]
            if self.trust is not None:
                starts.append(scale(self.trust[0], dt / self.trust[1]) if self.A else self.trust[0])
            best = (r.num_inliers, T, r)
            for s0 in starts:
                T2, r2 = gicp(tgt, src, tree, s0)
                if r2.num_inliers > best[0]:
                    best = (r2.num_inliers, T2, r2)
            used_b = 1 if best[1] is not T else 0
            _, T, r = best
        ratio, v = weak(r)
        if self.C and j > 1 and ratio < self.c_ratio:
            pred = scale(self.good[0], dt / self.good[1]) if self.good is not None else guess
            T = T.copy()                      # along the weak direction: the motion of the last well-held step
            T[:3, 3] = T[:3, 3] + v * float(v @ (pred[:3, 3] - T[:3, 3]))
            used_c = 1
        elif self.C and dt > 1e-3:
            self.good = (T.copy(), dt)
        if np.linalg.norm(T[:3, 3] - guess[:3, 3]) <= B_DIFF:
            self.trust = (T.copy(), dt)
        self.rel[j] = T
        if dt > 1e-3:
            self.last = (T.copy(), dt)
        self.log[j] = (ratio, r.num_inliers, r.error, used_b, used_c)


def run(q, variants, n=None, start=0):
    import small_gicp
    D = N.FullDrive(q)
    n = min(D.n(), n) if n else D.n()
    t = ref_times(D)
    chains = [Chain(v, n) for v in variants if v != 'base']
    if start:                                   # probe of a stretch: the chain starts from the stored step
        seed = np.load(STORED(q))[start]
        for c in chains:
            c.rel[start] = seed
            c.last = (seed, t[start] - t[start - 1])
    t0 = time.perf_counter()
    prev = None
    for j in range(start, n):
        p = D.scan(None, j).astype(np.float64)
        cloud, tree = small_gicp.preprocess_points(p, DS, num_neighbors=20, num_threads=THREADS)
        if any(c.G for c in chains):
            cg, tg = small_gicp.preprocess_points(p[p[:, 2] > Z_CUT], DS, num_neighbors=20, num_threads=THREADS)
        else:
            cg = tg = None
        if prev is not None:
            dt, dtp = t[j] - t[j - 1], (t[j - 1] - t[j - 2]) if j > 1 else 0.0
            if j == start + 1 and start:
                dtp = t[start] - t[start - 1]
            for c in chains:
                if c.G:
                    c.step(j, cg, prevg, tg, dt, dtp)
                else:
                    c.step(j, cloud, prev, tree, dt, dtp)
        prev, prevg = cloud, cg
        if j % 1000 == 0:
            print(q, j, f'{time.perf_counter() - t0:.0f} s', flush=True)
    for c in chains:
        d = OUT / c.name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f'rel_{q}.npy', c.rel)
        np.save(d / f'log_{q}.npy', c.log)
    (OUT / 'runs.jsonl').open('a').write(json.dumps(dict(drive=q, scans=n, variants=[c.name for c in chains],
                                                         s=time.perf_counter() - t0, threads=THREADS,
                                                         B_DIFF=B_DIFF, C_RATIO=C_RATIO)) + '\n')
    print(q, 'done', n, f'{time.perf_counter() - t0:.0f} s', flush=True)


def rel_of(variant, q):
    if variant == 'base':
        return np.load(STORED(q))
    return np.load(OUT / variant / f'rel_{q}.npy')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('drives', nargs='+')
    ap.add_argument('--variants', default='rerun,A,B,C,ABC')
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--start', type=int, default=0)
    a = ap.parse_args()
    for q in a.drives:
        run(q, a.variants.split(','), a.n or None, a.start)


if __name__ == '__main__':
    main()
