"""Sparse local mirror of the scans that data/work/cleanup/regress.py reads (the NAS reads one scan in about 4 s
tonight): copies of the query scans and of the window scans of the accumulated queries, symbolic links to the NAS for
every other file. Run regress.py with KITTI_ROOT / NCLT_ROOT set to the mirror.

  scan_mirror.py OUT DATA      OUT: tree of symbolic links (a file system with links; small), DATA: the copies (T9)
"""
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(W / 'scripts' / 'lidar_benchmarks'), str(W / 'scripts' / 'kitti_baselines'), str(W / 'src')]
OUT = Path(sys.argv[1])
COPY = Path(sys.argv[2])
DEMOS = Path('/home/leonard/git/ellipse-recog/data/work/demos')


def link_tree(src, dst, keep):
    """dst mirrors src: symbolic links for every entry, except the paths in keep (relative), which are walked into."""
    dst.mkdir(parents=True, exist_ok=True)
    for e in os.listdir(src):
        rel = e
        if rel in keep:
            link_tree(src / e, dst / e, keep[rel])
        elif not (dst / e).is_symlink():
            (dst / e).symlink_to(src / e)


def main():
    import data as Dm
    import kitti as K
    import lc as L
    jobs = []
    for data, seq in (('kitti', '13'), ('nclt', '2012-05-26')):
        D = Dm.dataset(data)
        q = K.query_frames(seq) if data == 'kitti' else D.sampled(seq)
        q = q[np.linspace(0, len(q) - 1, 300).astype(int)]
        need = set(int(i) for i in q)
        if data == 'kitti':
            rel = np.load(DEMOS / 'lidar_benchmarks' / 'kitti_lc' / 'kf' / '13' / 'rel.npy')
        else:
            rel = np.load(DEMOS / 'lidar_benchmarks' / 'nclt_xs' / 'kf' / seq / 'rel.npz')['rel']
        m = L.unified('ours_uf', data)
        a = L.Accum(m, D, seq, rel)
        for i in q[np.linspace(0, len(q) - 1, 120).astype(int)]:
            need.update(int(j) for j in a.views(int(i)))
        if data == 'kitti':
            src = K.ROOT
            dst = OUT / 'kitti'
            link_tree(src, dst, {'sequences': {seq: {'velodyne': {}}}})
            files = [f'{i:06d}.bin' for i in sorted(need)]
            vs, vd = src / 'sequences' / seq / 'velodyne', dst / 'sequences' / seq / 'velodyne'
        else:
            src = D.ROOT
            dst = OUT / 'nclt'
            link_tree(src, dst, {seq: {'velodyne_sync': {}}})
            ut = D.frames(seq)['utime']
            files = [f'{int(ut[i])}.bin' for i in sorted(need)]
            vs, vd = src / seq / 'velodyne_sync', dst / seq / 'velodyne_sync'
        cd = COPY / data
        cd.mkdir(parents=True, exist_ok=True)
        for f in files:
            if (vd / f).is_symlink():
                (vd / f).unlink()
            (vd / f).symlink_to(cd / f)
            jobs.append((vs / f, cd / f))
        print(data, len(files), 'scans to copy', flush=True)
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda sd: shutil.copyfile(*sd) if not sd[1].exists() else None, jobs))
    print('MIRROR DONE', len(jobs), flush=True)


if __name__ == '__main__':
    main()
