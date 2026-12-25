"""Sparse local mirror of the scans that regress.py and branch_eq.py read (the NAS gives one scan in 1-4 s today):
copies (on the T9) of the query scans, of the window scans of the accumulated queries and of the map keyframes of
the raw accumulated map views (all candidates of every window, a superset); symbolic links to the NAS for every
other file. Run with KITTI_ROOT / NCLT_ROOT / MULRAN_ROOT set to OUT/<data>. Code of the main checkout (frame
selection only; no method output is used). After scripts/runtime_engine/scan_mirror.py of exp/runtime-engine.

  scan_mirror.py OUT COPY
"""
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

M = Path('/home/leonard/git/ellipse-recog')
sys.path[:0] = [str(M / 'scripts' / 'lidar_benchmarks'), str(M / 'scripts' / 'kitti_baselines'), str(M / 'src')]
OUT, COPY = Path(sys.argv[1]), Path(sys.argv[2])
DEMOS = M / 'data' / 'work' / 'demos'
LB = DEMOS / 'lidar_benchmarks'
SL, MS = DEMOS / 'scale_lookup' / 'parts', DEMOS / 'mapsize' / 'parts'
# (data, query seq, map seq, query frames rule, n single, n acc, odometry, map folder, n views)
JOBS = [
    ('kitti', '13', '13', 'kq', 300, 120, LB / 'kitti_lc/kf/13/rel.npy', SL / 'ours_u_kitti/ours_u_kitti_own_k13/map', 120),
    ('nclt', '2012-05-26', '2012-01-15', 's', 300, 120, LB / 'nclt_xs/kf/2012-05-26/rel.npz',
     MS / 'ours_u_nclt/ours_u_nclt_own_nclt0204/map', 120),
    ('kitti', '00', '00', 'k3200', 300, 100, LB / 'kitti_lc/kf/00/rel.npy', MS / 'ours_u_kitti/ours_u_kitti_own_kitti00/map', 60),
    ('nclt', '2012-02-04', '2012-01-15', 's', 300, 100, LB / 'nclt_xs/kf/2012-02-04/rel.npz',
     MS / 'ours_u_nclt/ours_u_nclt_own_nclt0204/map', 60),
    ('mulran', 'DCC02', 'DCC01', 's', 300, 100, LB / 'mulran_xs/kf/DCC02/rel.npz', MS / 'ours_u_mulran/ours_u_mulran_own_dcc02/map', 60),
]


def link_tree(src, dst, keep):
    if dst.is_symlink():                      # linked by an earlier call: walk into a real folder instead
        dst.unlink()
    dst.mkdir(parents=True, exist_ok=True)
    for e in os.listdir(src):
        if e in keep:
            link_tree(src / e, dst / e, keep[e])
        elif not os.path.lexists(dst / e):
            (dst / e).symlink_to(src / e)


def fname(D, data, seq, i):
    if data == 'kitti':
        return f'{int(i):06d}.bin'
    if data == 'nclt':
        return f'{int(D.frames(seq)["utime"][i])}.bin'
    return f'{int(D.frames(seq)["stamp"][i])}.bin'


def where(D, data, seq):
    sub = {'kitti': ('sequences', seq, 'velodyne'), 'nclt': (seq, 'velodyne_sync'), 'mulran': (seq, 'Ouster')}[data]
    keep = {}
    k = keep
    for s in sub:
        k[s] = {}
        k = k[s]
    root = D.K.ROOT if data == 'kitti' else D.ROOT
    return root, keep, Path(*sub)


def main():
    import data as Dm
    import kitti as K
    import lc as L
    import map_null as MN
    from scipy.spatial import cKDTree
    need = {}
    for data, seq, mseq, rule, nq, nacc, relf, mapd, nv in JOBS:
        D = Dm.dataset(data)
        q = K.query_frames(seq) if rule == 'kq' else (np.arange(3200, D.n(seq)) if rule == 'k3200' else D.sampled(seq))
        q = q[np.linspace(0, len(q) - 1, nq).astype(int)]
        s = need.setdefault((data, seq), set())
        s.update(int(i) for i in q)
        rel = np.load(relf)
        rel = rel['rel'] if isinstance(rel, np.lib.npyio.NpzFile) else rel
        a = L.Accum.__new__(L.Accum)
        P = np.tile(np.eye(4), (len(rel), 1, 1))
        for j in range(1, len(rel)):
            P[j] = P[j - 1] @ np.linalg.inv(rel[j])
        a.P, a.path = P, np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))]
        for i in q[np.linspace(0, len(q) - 1, nacc).astype(int)]:
            s.update(int(j) for j in a.views(int(i)))
        z = np.load(mapd / 'landmarks.npz')
        kf = z['keyframes']
        kf_idx = cKDTree(D.poses(mseq)[:, :3, 3]).query(kf[:, :3, 3])[1]
        kfp = kf[:, :3, 3]
        sm = need.setdefault((data, mseq), set())
        for j in np.linspace(0, len(kf) - 1, nv).astype(int):
            for k in [int(j)] + [int(x) for x in MN.acc_views(kfp, int(j))]:
                sm.add(int(kf_idx[k]))
    jobs = []
    for (data, seq), fr in need.items():
        D = Dm.dataset(data)
        root, keep, sub = where(D, data, seq)
        dst = OUT / data
        link_tree(root, dst, keep)
        cd = COPY / data / seq
        cd.mkdir(parents=True, exist_ok=True)
        for i in sorted(fr):
            f = fname(D, data, seq, i)
            ln = dst / sub / f
            if ln.is_symlink():
                ln.unlink()
            ln.symlink_to(cd / f)
            jobs.append((root / sub / f, cd / f))
        print(data, seq, len(fr), 'scans', flush=True)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda sd: shutil.copyfile(*sd) if not sd[1].exists() else None, jobs))
    print('MIRROR DONE', len(jobs), flush=True)


if __name__ == '__main__':
    main()
