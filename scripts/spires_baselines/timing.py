"""Round 2, item 5: idle timings (docs/spires_baselines.md section 2.5). One process, the same 120 tuning queries (the
first 40 of each site), three runs; the summary keeps the run with the median total.

  timing.py submap                         submap build: the GICP chain of the 10 scans of 1 s (scans preloaded) and
                                           the join; plus the 0.05 m voxel grid that the baselines get
  timing.py base --method M [--acc V] --cloud C     a baseline (stages as in run.py; accumulation separately)
  timing.py ours --cloud C [--grow]        ours: landmark detection (selective scale space, graphics processor) and
                                           engine (vote, groups, decision); --grow: the growing horizon (60 m, 10 m)
  timing.py summary                        table of the stored runs (RUNS/timing/summary.md)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import common as C
from common import B

OUT = C.RUNS / os.environ.get('TIMING_DIR', 'timing')
DET = 'objects'                 # lead decision of 2026-12-02 evening: objects front-end only
REPS = 3


def sample():
    return C.queries('tune').groupby('site').head(int(os.environ.get('TIMING_N', 40))).reset_index(drop=True)


def _save(label: str, reps: list[list[dict]], meta: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{label}.json').write_text(json.dumps(dict(meta, label=label, load=os.getloadavg(), reps=reps)))
    tot = [np.median([r['total_s'] for r in rep]) for rep in reps]
    print(f'{label}: median total per run {[round(1e3 * x, 2) for x in tot]} ms; load {os.getloadavg()}', flush=True)


class _Pre:
    """A sequence whose scans are already in memory (the I/O of the zip file is not timed)."""
    def __init__(self, s, pts):
        self._s, self._pts = s, pts

    def points(self, j, deskew=True):
        return self._pts[j]

    def __getattr__(self, k):
        return getattr(self._s, k)


def cmd_submap(a):
    from ellipse_recog.spires_submap import chain
    from ellipse_recog.spires_tls import voxel_thin
    Q = sample()
    reps = []
    for rep in range(REPS):
        rows = []
        for r in Q.itertuples():
            s = B.seq(r.sequence)
            k = int(r.scan)
            st = s.times
            idx = [j for j in range(k, -1, -1) if st[k] - st[j] <= B.SUB_SPAN_S + 1e-6]
            pre = _Pre(s, {j: s.points(j) for j in idx})
            t0 = time.perf_counter()
            ids, T, pts = chain(pre, k, B.SUB_SPAN_S, threads=2)
            p = np.concatenate([pts[j] @ T[j][:3, :3].T + T[j][:3, 3] for j in ids])
            t1 = time.perf_counter()
            voxel_thin(p, C.SUB_VOXEL)
            t2 = time.perf_counter()
            rows.append(dict(uid=r.uid, chain_s=t1 - t0, voxel_s=t2 - t1, total_s=t1 - t0, n=len(p)))
        reps.append(rows)
    _save('submap', reps, dict(what='submap'))


def cmd_base(a):
    import run as Rn
    import accum
    Q = sample()
    m = Rn.make(a.method)
    H = accum.horizons('tune', a.acc) if a.acc else None
    reps = [[] for _ in range(REPS)]
    for site, g in Q.groupby('site'):
        wd = Rn.ensure_map(m, site, a.cloud)
        m.load(wd, C.view_poses(site))
        for i, r in enumerate(g.itertuples()):
            if H is not None:
                p, R, n_parts, _ = accum.accumulate(r.uid, r.sequence, H[r.uid], a.cloud)
            else:
                p, R = C.query_cloud(r.uid, a.cloud)
            if i == 0:                                                   # warm-up, not counted
                m.query(C.level(p if H is not None else C.min_range(p), R))
            for rep in range(REPS):
                t0 = time.perf_counter()
                if H is not None:
                    _, _, _, t_acc = accum.accumulate(r.uid, r.sequence, H[r.uid], a.cloud)
                    pl = C.level(p, R)
                else:
                    t_acc = 0.0
                    pl = C.level(C.min_range(p), R)
                t1 = time.perf_counter()
                res = m.query(pl)
                t2 = time.perf_counter()
                row = dict(uid=r.uid, acc_s=t_acc, prep_s=t1 - t0 - t_acc, method_s=t2 - t1, total_s=t2 - t0,
                           n_points=len(pl))
                for k in ('t_desc', 't_retr', 't_pose', 't_native', 't_km_extract', 't_km_match', 't_km_reject',
                          't_km_solve'):
                    if res.get(k) is not None:
                        row[k] = float(res[k])
                reps[rep].append(row)
        if hasattr(m, 'close'):
            m.close()
    _save(f'{a.method}_{a.cloud}{"_" + a.acc if a.acc else ""}', reps, dict(what='base', method=a.method,
                                                                         cloud=a.cloud, acc=a.acc))


def cmd_ours(a):
    import tomllib
    import torch
    import tls_e2e as E
    from ellipse_recog.api import make_method
    from ellipse_recog.landmarks.base import Landmarks
    from spires_e2e import _frame
    Q = sample()
    cfg = tomllib.loads(E.CONFIG.read_text())['methods'][E.TRI]
    V = B.views_items('tune')
    hz = E._horizon_grow(Q, V, 60.0, 10.0) if a.grow else None
    odo = {s: B.odometry(s) for s in Q['sequence'].unique()}
    reps = [[] for _ in range(REPS)]
    for site, g in Q.groupby('site'):
        p_ = dict(cfg)
        m = make_method(p_.pop('method'), p_)
        m.load_map(E.MAPS / E.map_name(DET, 'B', site, a.cloud))
        for i, r in enumerate(g.itertuples()):
            row = dict(uid=r.uid, sequence=r.sequence, scan=int(r.scan))
            pts, R = B.load_cloud(row, a.cloud)                          # raw cloud, as the bench detected on
            views = []
            if a.grow:
                Tq = odo[r.sequence]['T'][int(r.scan)]
                for vu, vs in hz[r.uid][1]:                              # detected earlier, as the walk goes
                    Tqv = np.linalg.inv(Tq) @ odo[r.sequence]['T'][vs]
                    x = B.load_lm(DET, a.cloud, vu)['xyz'].astype(np.float64)
                    views.append((x @ Tqv[:3, :3].T + Tqv[:3, 3]) @ R.T)
            for rep in range(-1 if i == 0 else 0, REPS):                 # rep -1: warm-up
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                lm = B.run_detector(DET, pts, R)
                t1 = time.perf_counter()
                xq = np.asarray(lm['xyz'], np.float64) @ R.T
                if a.grow:
                    parts = [xq] + views
                    ends = np.cumsum([len(x) for x in parts])
                    m.query_views = [(int(e - len(x)), int(e)) for x, e in zip(parts, ends) if len(x)]
                    rec = E._record(m, np.concatenate(parts), r.uid)
                    m.query_views = None
                    t2 = time.perf_counter()
                    eng = rec['t_s']
                else:
                    L = Landmarks(xq.astype(np.float32), np.abs(lm['score']).astype(np.float32),
                                  np.asarray(lm['size'], np.float32), {}, DET, 0.0, None)
                    m.extract = lambda frame, L=L: L
                    m.localize(_frame(r.uid), None)
                    t2 = time.perf_counter()
                    eng = t2 - t1
                if rep >= 0:
                    reps[rep].append(dict(uid=r.uid, detect_s=t1 - t0, engine_s=eng, total_s=t2 - t0,
                                          n_landmarks=int(len(xq)), views=len(views) + 1))
        del m
        torch.cuda.empty_cache()
    _save(f'ours_{a.cloud}{"_grow" if a.grow else ""}', reps, dict(what='ours', cloud=a.cloud, grow=a.grow))


def cmd_summary(a):
    out = ['| row | stage medians (ms) | total (ms), run with the median total | load average (1, 5, 15 min) |',
           '|---|---|---|---|']
    for f in sorted(OUT.glob('*.json')):
        z = json.loads(f.read_text())
        tot = [np.median([r['total_s'] for r in rep]) for rep in z['reps']]
        k = int(np.argsort(tot)[len(tot) // 2])
        rep = z['reps'][k]
        keys = [x for x in rep[0] if x.endswith('_s') and x != 'total_s'] + \
            [x for x in rep[0] if x.startswith('t_') and x != 't_total_call']
        st = ', '.join(f'{x} {1e3 * np.median([r[x] for r in rep if x in r]):.2f}' for x in keys)
        out.append(f"| {z['label']} | {st} | {1e3 * tot[k]:.2f} | {', '.join(f'{v:.1f}' for v in z['load'])} |")
    txt = '\n'.join(out) + '\n'
    (OUT / 'summary.md').write_text(txt)
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['submap', 'base', 'ours', 'summary'])
    ap.add_argument('--method', default='')
    ap.add_argument('--acc', default='')
    ap.add_argument('--cloud', default='sub')
    ap.add_argument('--grow', action='store_true')
    a = ap.parse_args()
    {'submap': cmd_submap, 'base': cmd_base, 'ours': cmd_ours, 'summary': cmd_summary}[a.cmd](a)


if __name__ == '__main__':
    main()
