"""Cheaper scan-to-scan GICP odometry for the accumulated query (docs/runtime_engine.md section 5).

Every variant uses the time-scaled first guess of repair A (docs/odo_fix.md section 4; reference code
scripts/odo_fix/odo.py). A variant name is a list of fields joined by '_':
  ds<v>    voxel size of the downsampling (m; reference 0.25)
  it<n>    largest number of GICP iterations (reference 30)
  nn<n>    neighbours for the covariances (reference 20)
  r<v>     only points within this range (m; 0 = all, reference)
  sk<k>    register only every k-th scan against the k-th scan before it (guess: the last k-step motion scaled by
           the ratio of the time steps); the poses of the scans in between by constant velocity (time fraction)
Example: ds0.25_it30_nn20_r0_sk1 = repair A.

All variants of one drive run in one pass (each scan read once); each variant has its own preprocessing (no time
shared). Times per scan: read (and de-skew), preprocess (downsampling, k-d tree, covariances), registration.

Evaluation (truth on the evaluator side only): windows of the accumulated query at every 10th scan (earlier scans
every 10 m of odometry path back to 60 m); bad window: an earlier scan more than 2 m off its true place relative to the
query scan; path error: |odometry path - true path| from the query scan to the oldest window scan.

  odo_var.py run DATA SEQ [--variants V1,V2] [--n N]     DATA = rt (Road Trip drive), kitti, nclt
  odo_var.py report [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MAIN = Path('/home/leonard/git/ellipse-recog')
OUT = Path(os.environ.get('RTE_OUT', '/media/leonard/T9/ellipse-recog/runtime_engine/odo'))
THREADS = int(os.environ.get('ODO_THREADS', '3'))
STEP, LMAX = 10.0, 60.0


def parse(name):
    v = dict(ds=0.25, it=30, nn=20, r=0.0, sk=1)
    for f in name.split('_'):
        for k in ('ds', 'it', 'nn', 'sk', 'r'):
            if f.startswith(k) and f[len(k):].replace('.', '').isdigit():
                v[k] = float(f[len(k):]) if k in ('ds', 'r') else int(float(f[len(k):]))
                break
        else:
            raise ValueError(f'unknown field {f!r} in {name!r}')
    return v


def scale(T, k):
    from scipy.spatial.transform import Rotation
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(Rotation.from_matrix(T[:3, :3]).as_rotvec() * k).as_matrix()
    out[:3, 3] = T[:3, 3] * k
    return out


class Drive:
    """Scans, reference times and (evaluator only) truth poses of one development drive."""

    def __init__(self, data, seq):
        self.data, self.seq = data, seq
        if data == 'rt':
            sys.path.insert(0, str(MAIN / '.claude' / 'worktrees' / 'boreas-night' / 'scripts' / 'boreas'))
            import rt_night as N
            sys.path.insert(0, str(MAIN / 'scripts' / 'odo_fix'))
            import odo as O
            self.D = N.FullDrive(seq)
            self.t = O.ref_times(self.D)
            self.n = self.D.n()
            self._scan = lambda j: self.D.scan(None, j)
            self._poses = lambda: self.D.poses()
        else:
            sys.path.insert(0, str(MAIN / 'scripts' / 'lidar_benchmarks'))
            import data as Dm
            D = Dm.dataset(data)
            self.n = D.n(seq)
            self.t = D.times(seq)
            self._scan = lambda j: D.scan(seq, j)
            self._poses = lambda: D.poses(seq)

    def scan(self, j):
        return self._scan(j)

    def poses(self):
        return self._poses()


class Chain:
    def __init__(self, name, n):
        self.name, self.v = name, parse(name)
        self.rel = np.tile(np.eye(4), (n, 1, 1))
        self.prev = None            # (index, cloud) of the last registered scan
        self.last = None            # (motion over the last registered step, its time step)
        self.t_pre = self.t_reg = 0.0
        self.n_reg = self.n_pre = 0
        self.iters = []

    def wants(self, j):
        return j % self.v['sk'] == 0

    def feed(self, j, p, t):
        import small_gicp
        v = self.v
        t0 = time.perf_counter()
        if v['r'] > 0:
            p = p[np.einsum('ij,ij->i', p, p) < v['r'] ** 2]
        cloud, tree = small_gicp.preprocess_points(p, v['ds'], num_neighbors=v['nn'], num_threads=THREADS)
        t1 = time.perf_counter()
        self.t_pre += t1 - t0
        self.n_pre += 1
        if self.prev is not None:
            i0, c0 = self.prev
            dt = t[j] - t[i0]
            guess = scale(self.last[0], dt / self.last[1]) if self.last is not None else np.eye(4)
            r = small_gicp.align(cloud, c0, tree, guess, registration_type='GICP', max_correspondence_distance=1.0,
                                 num_threads=THREADS, max_iterations=v['it'])
            T = np.asarray(r.T_target_source)             # T_{j <- i0}
            self.t_reg += time.perf_counter() - t1
            self.n_reg += 1
            self.iters.append(int(r.iterations))
            if dt > 1e-3:
                self.last = (T.copy(), dt)
            if j - i0 == 1:
                self.rel[j] = T
            else:                                          # constant velocity over the steps in between
                ts = t[i0:j + 1] - t[i0]
                tot = max(ts[-1], 1e-9)
                for k in range(i0 + 1, j + 1):
                    a, b = ts[k - 1 - i0] / tot, ts[k - i0] / tot
                    Ta, Tb = scale(T, a), scale(T, b)
                    self.rel[k] = Tb @ np.linalg.inv(Ta)      # T_{k <- k-1}
        self.prev = (j, cloud)


def run(data, seq, variants, n=None):
    Dr = Drive(data, seq)
    n = min(Dr.n, n) if n else Dr.n
    t = np.asarray(Dr.t, float)
    stored = [v for v in variants if v == 'Astored']
    chains = [Chain(v, n) for v in variants if v != 'Astored']
    t_read = 0.0
    T0 = time.perf_counter()
    for j in range(n if chains else 0):
        need = [c for c in chains if c.wants(j) or j == n - 1]
        if not need and chains:
            continue
        t0 = time.perf_counter()
        p = Dr.scan(j).astype(np.float64)
        t_read += time.perf_counter() - t0
        for c in need:
            c.feed(j, p, t)
        if j % 500 == 0:
            print(seq, j, n, f'{time.perf_counter() - T0:.0f} s', flush=True)
    G = Dr.poses()[:n]
    d = OUT / data / seq
    d.mkdir(parents=True, exist_ok=True)
    res = []
    for c in chains:
        np.save(d / f'rel_{c.name}.npy', c.rel)
        w = evaluate(c.rel, G)
        row = dict(data=data, seq=seq, variant=c.name, scans=n, threads=THREADS, read_ms=1e3 * t_read / n,
                   pre_ms=1e3 * c.t_pre / n, reg_ms=1e3 * c.t_reg / n,
                   odo_ms=1e3 * (c.t_pre + c.t_reg) / n, iters_mean=float(np.mean(c.iters)) if c.iters else 0.0,
                   iters_max=int(np.max(c.iters)) if c.iters else 0, **w)
        res.append(row)
        print(json.dumps(row), flush=True)
    for v in stored:                    # repair A as stored by scripts/odo_fix (same procedure), first n scans
        rel = np.load(Path('/media/leonard/T9/ellipse-recog/odo_fix/A') / f'rel_{seq}.npy')[:n]
        row = dict(data=data, seq=seq, variant='ds0.25_it30', scans=n, threads=0, read_ms=np.nan, pre_ms=np.nan,
                   reg_ms=np.nan, odo_ms=np.nan, iters_mean=np.nan, iters_max=0, source='odo_fix A', **evaluate(rel, G))
        res.append(row)
        print(json.dumps(row), flush=True)
    with (OUT / 'runs.jsonl').open('a') as f:
        for r in res:
            f.write(json.dumps(r) + '\n')


def causal_rel(rel, t, k):
    """Causal form of a variant that registers every k-th scan: a scan between two registered scans gets the
    constant-velocity step of the last registered motion (extrapolation from the past; the stored rel interpolates
    with the next registered scan, which is in the future), and the next registered scan closes the gap with its
    registered motion. Every pose then uses only earlier scans. Same registrations, same time."""
    n = len(rel)
    reg = [j for j in range(n) if j % k == 0 or j == n - 1]
    out = np.tile(np.eye(4), (n, 1, 1))
    M, dM = None, None                       # last registered motion T_{i0 <- prev} and its time step
    for a, b in zip(reg[:-1], reg[1:]):
        T = np.eye(4)
        for j in range(a + 1, b + 1):
            T = rel[j] @ T                   # T_{b <- a} (product of the stored steps = the registered motion)
        E = np.eye(4)                        # extrapolated T_{j-1 <- a}
        for j in range(a + 1, b):
            En = scale(M, (t[j] - t[a]) / dM) if M is not None else np.eye(4)
            out[j] = En @ np.linalg.inv(E)
            E = En
        out[b] = T @ np.linalg.inv(E)
        if t[b] - t[a] > 1e-3:
            M, dM = T, t[b] - t[a]
    return out


def cmd_causal(data, seq, variants):
    Dr = Drive(data, seq)
    d = OUT / data / seq
    res = []
    for v in variants:
        k = parse(v)['sk']
        rel = np.load(d / f'rel_{v}.npy')
        n = len(rel)
        t = np.asarray(Dr.t, float)[:n]
        c = causal_rel(rel, t, k)
        np.save(d / f'rel_{v}c.npy', c)
        old = [json.loads(x) for x in (OUT / 'runs.jsonl').read_text().splitlines()
               if x.strip() and json.loads(x)['seq'] == seq and json.loads(x)['variant'] == v and json.loads(x)['data'] == data][-1]
        row = dict(old, variant=v + 'c', **evaluate(c, Dr.poses()[:n]))
        res.append(row)
        print(json.dumps(row), flush=True)
    with (OUT / 'runs.jsonl').open('a') as f:
        for r in res:
            f.write(json.dumps(r) + '\n')


def evaluate(rel, G, every=10):
    P = np.tile(np.eye(4), (len(rel), 1, 1))
    for j in range(1, len(rel)):
        P[j] = P[j - 1] @ np.linalg.inv(rel[j])
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]
    gpath = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(G[:, :3, 3], axis=0), axis=1))]
    off, perr = [], []
    for i in range(every, len(rel), every):
        v, mark = [], STEP
        for j in range(i - 1, -1, -1):
            dd = path[i] - path[j]
            if dd > LMAX + 1e-9:
                break
            if dd >= mark:
                v.append(j)
                mark += STEP
        if not v:
            continue
        Pi, Gi = np.linalg.inv(P[i]), np.linalg.inv(G[i])
        off.append(max(np.linalg.norm((Pi @ P[k])[:3, 3] - (Gi @ G[k])[:3, 3]) for k in v))
        perr.append(abs((path[i] - path[v[-1]]) - (gpath[i] - gpath[v[-1]])))
    off, perr = np.asarray(off), np.asarray(perr)
    return dict(windows=int(len(off)), bad=int((off > 2).sum()),
                bad_share=float((off > 2).mean()) if len(off) else 0.0,
                median_off=float(np.median(off)) if len(off) else 0.0,
                median_path_err=float(np.median(perr)) if len(perr) else 0.0)


def set_of(data, seq):
    if data != 'rt':
        return f'{data} {seq}'
    return 'short road (9 drives)' if seq.startswith('2024-12-04-1') else 'Glen Shields dev (4 drives, 2500 scans each)'


def report(out):
    """Per set and variant: bad windows / windows, median path error (median of the drives' medians), odometry time
    per scan (one thread, three such chains at once; relative values only)."""
    import pandas as pd
    rows = [json.loads(x) for x in (OUT / 'runs.jsonl').read_text().splitlines() if x.strip()]
    x = pd.DataFrame(rows).drop_duplicates(['data', 'seq', 'variant'], keep='last')
    x['set'] = [set_of(d, q) for d, q in zip(x['data'], x['seq'])]
    full = x.groupby('set')['seq'].nunique()
    lines = []
    for st, d in x.groupby('set'):
        n = d.groupby('variant')['seq'].nunique()
        lines.append(f'## {st}')
        lines.append('| variant | drives | bad / windows | bad share | median path error (m) | odometry ms per scan |')
        lines.append('|---|---:|---:|---:|---:|---:|')
        for v, e in d.groupby('variant'):
            ms = np.average(e['odo_ms'], weights=e['scans']) if e['odo_ms'].notna().all() else float('nan')
            lines.append(f"| {v} | {len(e)}{'' if n[v] == full[st] else ' (incomplete)'} | {int(e['bad'].sum())} / "
                         f"{int(e['windows'].sum())} | {100 * e['bad'].sum() / max(e['windows'].sum(), 1):.1f} % | "
                         f"{np.median(e['median_path_err']):.3f} | {ms:.1f} |")
        lines.append('')
    txt = '\n'.join(lines) + '\n'
    print(txt)
    if out:
        Path(out).write_text(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'report', 'causal'])
    ap.add_argument('data', nargs='?')
    ap.add_argument('seq', nargs='?')
    ap.add_argument('--variants', default='ds0.25_it30_nn20_r0_sk1')
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    if a.cmd == 'run':
        run(a.data, a.seq, a.variants.split(','), a.n or None)
    elif a.cmd == 'causal':
        cmd_causal(a.data, a.seq, a.variants.split(','))
    else:
        report(a.out)


if __name__ == '__main__':
    main()
