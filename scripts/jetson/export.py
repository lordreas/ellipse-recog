"""Workstation side of the Jetson run time bench (docs/jetson_runtime.md): export of the query landmarks.

    WORK_ROOT=<main checkout>/data/work env -u PYTHONPATH uv run python scripts/jetson/export.py queries

Writes WORK_ROOT/demos/jetson/<q>.npz per query file: uid, group (set / site), x (levelled landmarks of all queries,
concatenated), n (landmarks per query), map (map folder relative to WORK_ROOT; '' = the method's Boreas map folder),
views (view ends per query, concatenated; nv = views per query; single view: one view). No ground truth.

- q_gs: the 523 Glen Shields validation queries of the kernel bench (kernel_bench.py, bench_outbound_*_1000.npz):
  the validation region is the tuning set of the Boreas reports (boreas_plan.md section 9).
- q_fw: the 1,000 freeway bench queries (200 per set FA, FB, FC, FE, FN, evenly spaced; kernel_bench.py), the
  timing set of docs/scale_kernels.md; group = direction (fw-direction-perscan.csv: same, opposite, other drives).
- q_sp_<det>_single / _grow: the 1,294 Spires tuning queries, 1 s submaps, TLS virtual-scan map (form B) of the
  query's site; single view (tls_e2e.query_input) and the frozen growing horizon of section 16 (L_max 60 m,
  d 10 m; the views moved by the walk odometry, as tls_e2e.cmd_seqwin builds them).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from common import BENCH, REPO, WORK

sys.path.insert(0, str(REPO / 'scripts' / 'spires'))
SP_DETS = {'ss': 'ss_tsdf@D030', 'obj': 'objects'}


def save(name, uid, group, xs, maps, views):
    BENCH.mkdir(parents=True, exist_ok=True)
    np.savez(BENCH / f'{name}.npz', uid=np.asarray(uid, str), group=np.asarray(group, str),
             x=np.concatenate(xs).astype(np.float64), n=np.array([len(x) for x in xs]),
             map=np.asarray(maps, str), views=np.concatenate([np.asarray(v, np.int64) for v in views]),
             nv=np.array([len(v) for v in views]))
    print(f'{name}: {len(uid)} queries, {sum(len(x) for x in xs)} landmarks', flush=True)


def boreas():
    K = WORK / 'demos' / 'scale' / 'kernels'
    d = pd.read_csv(WORK / 'demos' / 'limits' / 'tables' / 'fw-direction-perscan.csv').set_index('uid')
    for name, f in (('q_gs', 'bench_outbound_A-B-B2-C-D-E_1000.npz'), ('q_fw', 'bench_freeway_FA-FB-FC-FE-FN_200.npz')):
        z = np.load(K / f)
        xs = np.split(z['x'], np.cumsum(z['n'])[:-1])
        grp = z['set'] if name == 'q_gs' else d.loc[z['uid'], 'direction'].to_numpy()
        save(name, z['uid'], grp, xs, [''] * len(xs), [[len(x)] for x in xs])


def spires():
    import tls_e2e as E
    B = E.B
    Q = E.queries('tune')
    V = B.views_items('tune')
    hz = E._horizon_grow(Q, V, 60.0, 10.0)
    odo = {s: B.odometry(s) for s in Q['sequence'].unique()}
    for key, det in SP_DETS.items():
        rows = {'single': ([], [], [], [], []), 'grow': ([], [], [], [], [])}
        for r in Q.itertuples():
            mp = f'maps/spires_tls/{E.map_name(det, "B", r.site, "sub")}'
            lm, Rq = E.query_input(det, 'sub', r.uid)
            x0 = lm.xyz.astype(np.float64)
            for form, parts in (('single', [x0]), ('grow', None)):
                if form == 'grow':                       # as cmd_seqwin (growing horizon)
                    Tq = odo[r.sequence]['T'][int(r.scan)]
                    parts = [B.load_lm(det, 'sub', r.uid)['xyz'].astype(np.float64) @ Rq.T]
                    for vu, vs in hz[r.uid][1]:
                        Tqv = np.linalg.inv(Tq) @ odo[r.sequence]['T'][vs]
                        xv = B.load_lm(det, 'sub', vu)['xyz'].astype(np.float64)
                        parts.append((xv @ Tqv[:3, :3].T + Tqv[:3, 3]) @ Rq.T)
                ends = np.cumsum([len(p) for p in parts])
                views = [int(e) for p, e in zip(parts, ends) if len(p)]   # view ends (starts = previous end)
                u, g, xs, ms, vs_ = rows[form]
                u.append(r.uid)
                g.append(r.site)
                xs.append(np.concatenate(parts))
                ms.append(mp)
                vs_.append(views)
        for form, (u, g, xs, ms, vs_) in rows.items():
            save(f'q_sp_{key}_{form}', u, g, xs, ms, vs_)


# ---- front-end samples (50 consecutive scans per data set) -------------------------------------------------------
N_FE = 50


def fe_boreas():
    """Boreas: 50 consecutive scans of the map drive from its first map keyframe (Glen Shields: the validation region;
    freeway: the map drive, no query set), de-skewed here (the de-skew reads the pose table: not timed), with rings."""
    from ellipse_recog.boreas.sequence import Sequence
    from common import make
    for key, split, row in (('gs', 'outbound', 'gs_tri'), ('fw', 'freeway', 'fw_tri')):
        if (BENCH / 'fe' / f'{key}.npz').exists():
            continue
        mp = pd.read_csv(REPO / 'configs' / 'splits' / split / 'map.csv')
        name, s0 = mp['sequence'][0], int(mp['lidar_stamp'][0])
        seq = Sequence(name, require_complete=False)     # the freeway drive has no .complete marker; scans on disk
        st = seq.lidar.stamps
        i0 = int(np.searchsorted(st, s0))
        pts, ring, n, stamps = [], [], [], []
        i = i0
        while len(n) < N_FE:
            s = int(st[i])
            i += 1
            if not seq.has_frame(s, image=False):
                continue
            f = seq.record(s, with_image=False).frame
            pts.append(f.points)
            ring.append(f.ring)
            n.append(len(f.points))
            stamps.append(s)
        ex = make(row).extract.extractor
        out = BENCH / 'fe' / f'{key}.npz'
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, pts=np.concatenate(pts), ring=np.concatenate(ring), n=np.array(n), stamp=np.array(stamps),
                 sequence=name, params=json.dumps(ex.params), kind=ex.kind)
        print(f'{key}: {name} scans {stamps[0]}..{stamps[-1]}, {sum(n)} points', flush=True)


def fe_spires():
    """Spires: 50 consecutive scans of a tuning sequence, from a tuning query on, plus the scans of the 1 s before the
    first one; de-skewed here with the IMU rotation (``SpiresSequence.points``: not timed); per scan pair the IMU
    rotation that is the initial guess of the GICP, per scan the IMU 'up' of the levelling. No ground truth."""
    import tls_bench as B
    from ellipse_recog.spires_submap import imu_rotation
    name = '2024-03-18-christ-church-03'
    d = B.items()
    q = d[(d['sequence'] == name) & (d['role'] == 'query')].sort_values('scan')
    k0 = int(q['scan'].iloc[len(q) // 2])
    s = B.seq(name)
    t = s.times
    first = k0
    while first > 0 and t[k0] - t[first - 1] <= B.SUB_SPAN_S + 1e-6:
        first -= 1
    ks = list(range(first, k0 + N_FE))
    pts = [s.points(k) for k in ks]
    init = np.stack([imu_rotation(s, t[k], t[k + 1]) for k in ks[:-1]])     # R_{k+1 <- k}
    up = np.stack([s.up_lidar(t[k]) for k in ks])
    dets = {}
    for det in ('objects', 'ss_tsdf@D030'):
        base = det.split('@')[0]
        dets[det] = {**B.DETECTORS[base][2], **B.VARIANTS.get(det, {})}
    out = BENCH / 'fe' / 'sp.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, pts=np.concatenate(pts), n=np.array([len(p) for p in pts]), scan=np.array(ks), time=t[ks],
             init=init, up=up, first_end=k0 - first, span=B.SUB_SPAN_S, sequence=name, dets=json.dumps(dets))
    print(f'sp: {name} scans {ks[0]}..{ks[-1]} (ends from {k0}), {sum(len(p) for p in pts)} points', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['queries', 'frontend'])
    a = ap.parse_args()
    if a.what == 'queries':
        boreas()
        spires()
    else:
        fe_boreas()
        fe_spires()


if __name__ == '__main__':
    main()
