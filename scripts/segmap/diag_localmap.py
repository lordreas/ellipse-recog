"""Development diagnosis (not a row): SegMap with the authors' local map instead of 10 joined scans, KITTI stage-1 form
of a development sequence (docs/baseline_segmap.md section 4.1).

Authors' local map (LocalMap of cnn_kitti_loop_closure.yaml): every earlier scan of the drive, thinned as the
authors' input filter (every 9th point, z >= -1.0 m, 50 m), voxel grid 0.1 m, the points within 50 m (x, y) of the
current pose; a segmentation at every scan. Map side: map frames [0, split) placed with the map poses; target as the
row (duplicate rule). Query side: scans j in [split, i] (no scan of the map pass) placed with the stored odometry.
Writes data/work/demos/segmap/diag_localmap/<seq>.json.

  run_segmap venv: python scripts/segmap/diag_localmap.py --seq 07 [--qstep 1] [--step 9]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_segmap as R  # noqa: E402
import segmap_core as S  # noqa: E402


def world_scans(D, seq, frames, poses, sen):
    for j in frames:
        p = S.prep_scan(D.scan(seq, int(j)), sen).astype(np.float64)
        yield int(j), p @ poses[j][:3, :3].T + poses[j][:3, 3]


def local(buf, pos, Pi):
    """Points of the buffered scans within 50 m (x, y) of pos, in the frame of Pi, voxel grid 0.1 m."""
    pts = [w for (q, w) in buf if np.linalg.norm(q[:2] - pos[:2]) < 2 * S.RADIUS]
    P = np.concatenate(pts)
    P = P[np.einsum('ij,ij->i', P[:, :2] - pos[:2], P[:, :2] - pos[:2]) <= S.RADIUS ** 2]
    return S.local_map([((P - Pi[:3, 3]) @ Pi[:3, :3], None)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='07')
    ap.add_argument('--qstep', type=int, default=1)
    ap.add_argument('--step', type=int, default=9)
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    D = R.Dm.dataset('kitti')
    K = R.K
    P = D.poses(a.seq)
    split = int(K.split(a.seq))
    sen = S.sensor('kitti', a.step)
    net = S.Network(threads=a.threads)
    tg = S.Target()
    buf = []
    nseg = []
    for k, (j, w) in enumerate(world_scans(D, a.seq, range(split), P, sen)):
        buf.append((P[j][:3, 3], w))
        r = S.describe_window(local(buf, P[j][:3, 3], P[j]), net)
        nseg.append(len(r['desc']))
        tg.add(k, r['centroid'].astype(np.float64) @ P[j][:3, :3].T + P[j][:3, 3], r['desc'], r['npts'])
    T = tg.freeze()
    M = S.Matcher(T)
    # query side: odometry chain from frame split (its pose taken as the identity: only relative poses are used)
    rel, done = R.odometry(str(R.L.out_root('kitti') / 'kf' / a.seq / 'rel.npy'))
    n = D.n(a.seq)
    O = np.tile(np.eye(4), (n, 1, 1))
    for j in range(split + 1, n):
        O[j] = O[j - 1] @ np.linalg.inv(rel[j])            # rel[j] = T_{j <- j-1}
    q = set(K.query_frames(a.seq)[::a.qstep].tolist())
    buf, rows, qseg = [], [], []
    for j, w in world_scans(D, a.seq, range(split, n), O, sen):
        buf.append((O[j][:3, 3], w))
        if j not in q:
            continue
        r = S.describe_window(local(buf, O[j][:3, 3], O[j]), net)
        qseg.append(len(r['desc']))
        o = M(r, split)
        if o['T'] is None:
            rows.append(dict(frame=j, score=None))
            continue
        Tg = P[j]
        te = float(np.linalg.norm(o['T'][:3, 3] - Tg[:3, 3]))
        dR = o['T'][:3, :3].T @ Tg[:3, :3]
        re = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        rows.append(dict(frame=j, score=o['score'], te=te, re=re))
    ans = [r for r in rows if r['score'] is not None]
    res = dict(seq=a.seq, step=a.step, map_frames=split, target_segments=int(len(T['centroid'])),
               segments_per_map_window=float(np.median(nseg)), segments_per_query=float(np.median(qseg)),
               queries=len(rows), answers=len(ans), found=sum(r['te'] <= 2 and r['re'] <= 5 for r in ans),
               within5=sum(r['te'] <= 5 for r in ans), wrong=sum(r['te'] > 15 for r in ans), rows=rows)
    out = R.OWN / 'diag_localmap' / f'{a.seq}_s{a.step}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != 'rows'}, flush=True)


if __name__ == '__main__':
    main()
