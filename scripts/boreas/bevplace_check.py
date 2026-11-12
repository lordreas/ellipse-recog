"""Checks of the BEVPlace++ port (``src/ellipse_recog/methods/bevplace.py``) before any Boreas number is trusted.

Modes:

  fetch-kitti  Two KITTI odometry scans of sequence 08 (``--frames``) by HTTP range requests from the public
               ``data_odometry_velodyne.zip`` (80 GB; only the two members are read).
  kitti-bev    BEV images from KITTI odometry scans against the released BEV images of the same frames
               (pixel-identical expected). Needs ``--scans DIR`` with ``<frame>.bin`` files of sequence 08.
  kitti-eval   Upstream protocol (``kitti_dataset.evaluateResults``) on the released KITTI BEV images:
               database = first frames up to the split point, queries 200 frames later, top-1 recall within
               5 m; for sequence 08 (every 5th frame, as upstream) also the success rate within (2 m, 5 deg)
               of the pose stage. ``--rotate`` rotates every image by a random angle (paper Table III).
  boreas-ref   NumPy BEV against the upstream generator (open3d) on Boreas map scans; needs a Python with
               open3d (``--ref-python``; ``data/work/envs/bevplace_ref``).
  boreas-self  Map keyframes as queries against the map: own keyframe first, pose error.
  timing       Time per query by stage (BEV image, network, retrieval, matching + RANSAC) on validation queries.
  thresholds   Acceptance thresholds on the inlier count chosen on a validation run, applied to test runs
               (cells: place / (0.25 m, 2 deg) before ICP, %, of all queries of the set).

Usage (repeat with one command each):
  env -u PYTHONPATH uv run python scripts/boreas/bevplace_check.py fetch-kitti
  env -u PYTHONPATH uv run python scripts/boreas/bevplace_check.py kitti-bev --scans data/work/bevplace/kitti_odo08
  env -u PYTHONPATH uv run python scripts/boreas/bevplace_check.py kitti-eval [--rotate] [--corner]
  env -u PYTHONPATH uv run python scripts/boreas/bevplace_check.py boreas-ref --ref-python data/work/envs/bevplace_ref/bin/python
  env -u PYTHONPATH uv run python scripts/boreas/bevplace_check.py boreas-self --n 100
  env -u PYTHONPATH uv run python scripts/boreas/bevplace_check.py thresholds --val data/work/runs/bevplace-val \
      --runs data/work/runs/bevplace-test-* [--split test|all] [--methods bevplace]
  env -u PYTHONPATH uv run python scripts/boreas/bevplace_check.py timing --n 100 --top-k 50

KITTI data: ``bevplace++_dataset.zip`` from the upstream README (Google Drive), unpacked to
``data/work/bevplace/kitti/datasets``; odometry scans fetched by HTTP range requests from the public
``data_odometry_velodyne.zip``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from ellipse_recog.boreas.paths import work_root
from ellipse_recog.methods import bevplace as B

KITTI = work_root() / 'bevplace' / 'kitti' / 'datasets' / 'KITTI'
SPLIT = {'00': 3000, '02': 3400, '05': 1000, '06': 600, '08': 1000}   # upstream kitti_seq_split_points


class _RangeFile:
    """Seekable read-only view of a remote file through HTTP range requests (for one member of a large zip)."""

    def __init__(self, url):
        import urllib.request
        self.url, self.pos, self.req = url, 0, urllib.request
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method='HEAD')).headers['Content-Length'])

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b''
        r = self.req.Request(self.url, headers={'Range': f'bytes={self.pos}-{self.pos + n - 1}'})
        data = self.req.urlopen(r).read()
        self.pos += len(data)
        return data


def fetch_kitti(a):
    """KITTI odometry scans of sequence 08 from the public 80 GB zip, without downloading it whole."""
    import zipfile
    url = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_velodyne.zip'
    z = zipfile.ZipFile(_RangeFile(url))
    a.scans.mkdir(parents=True, exist_ok=True)
    for f in a.frames:
        (a.scans / f'{f}.bin').write_bytes(z.read(f'dataset/sequences/08/velodyne/{f}.bin'))
        print('fetched', f)


def kitti_bev(a):
    for f in sorted(a.scans.glob('*.bin')):
        pts = np.fromfile(f, np.float32).reshape(-1, 4)[:, :3]
        mine = B.bev_image(pts)
        rel = cv2.imread(str(KITTI / '08' / 'bev_imgs' / f'{f.stem}.png'), cv2.IMREAD_GRAYSCALE)
        print(f'08/{f.stem}: {int((mine != rel).sum())} of {rel.size} pixels differ, occupied {int((rel > 0).sum())}')


def rot_mats(n, rng):
    ang = rng.uniform(0, 360, n)
    return [cv2.getRotationMatrix2D((100, 100), float(x), 1.0) for x in ang]


def kitti_eval(a):
    import torch
    rng = np.random.default_rng(a.seed)
    seqs = a.seqs or ['00', '02', '05', '06', '08']
    gen = torch.Generator(device='cuda').manual_seed(a.seed)
    res = {}
    for seq in seqs:
        step = 5 if seq == '08' and a.pose else 1
        files = sorted((KITTI / seq / 'bev_imgs').glob('*.png'))[::step]
        poses = np.loadtxt(KITTI / 'poses' / f'{seq}.txt')[::step]
        imgs = [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]
        M = rot_mats(len(imgs), rng) if a.rotate else None
        if M is not None:
            imgs = [cv2.warpAffine(im, m, im.shape[:2]) for im, m in zip(imgs, M)]
        G = torch.cat([B.describe(imgs[i:i + 16])[0].cpu() for i in range(0, len(imgs), 16)]).numpy()
        db = SPLIT[seq] // step
        q0 = db + 200 // step
        pred = np.array([((G[:db] - g) ** 2).sum(1).argmin() for g in G[q0:]])   # exact L2 (faiss IndexFlatL2)
        tp = npos = succ = 0
        errs = []
        for qi, p in enumerate(pred):
            q = q0 + qi
            pos = np.where(((poses[q] - poses[:db]) ** 2)[:, [3, 7, 11]].sum(1) < 25)[0]
            if not len(pos):
                continue
            npos += 1
            tp += int(p in pos)
            if not (seq == '08' and a.pose):
                continue
            _, local = B.describe([imgs[q], imgs[p]])     # local features of the pair only (memory)
            kq, kd = B.fast_keypoints(imgs[q]), B.fast_keypoints(imgs[p])
            fq = local[0][:, kq[:, 0], kq[:, 1]].T
            fd = local[1][:, kd[:, 0], kd[:, 1]].T
            nn = torch.argmax(fq @ fd.T, 1).cpu().numpy()
            pq, pd = kq.astype(np.float64), kd[nn].astype(np.float64)
            if M is not None:      # rotated image pixels back to the original image before metric conversion
                def back(k, m):
                    Mi = cv2.invertAffineTransform(m)
                    xy = k[:, ::-1] @ Mi[:, :2].T + Mi[:, 2]
                    return xy[:, ::-1]
                pq, pd = back(pq, M[q]), back(pd, M[p])
            off = 0.0 if a.corner else 0.5
            xq = np.stack([(100 + off - pq[:, 0]) * 0.4, (100 + off - pq[:, 1]) * 0.4], 1)
            xd = np.stack([(100 + off - pd[:, 0]) * 0.4, (100 + off - pd[:, 1]) * 0.4], 1)
            R, t, n = B.rigid_ransac(torch.from_numpy(xq).float().cuda(), torch.from_numpy(xd).float().cuda(), gen=gen)
            H = np.eye(3)
            H[:2, :2], H[:2, 2] = R.cpu().numpy(), t.cpu().numpy()

            def p2(v):
                T = np.eye(3)
                T[:2, :2], T[:2, 2] = v.reshape(3, 4)[:2, :2], v.reshape(3, 4)[:2, 3]
                return T
            E = np.linalg.inv(H) @ np.linalg.inv(p2(poses[p])) @ p2(poses[q])
            et, er = float(np.hypot(E[0, 2], E[1, 2])), float(abs(np.degrees(np.arctan2(E[1, 0], E[0, 0]))))
            errs.append((et, er))
            succ += int(et < 2 and er < 5)
        r = {'recall@1': 100 * tp / npos, 'queries': npos}
        if errs:
            e = np.array(errs)
            ok = (e[:, 0] < 2) & (e[:, 1] < 5)
            r.update(success=100 * succ / npos, mean_t=float(e[ok, 0].mean()), mean_r=float(e[ok, 1].mean()),
                     median_t=float(np.median(e[ok, 0])), median_r=float(np.median(e[ok, 1])))
        res[seq] = r
        print(seq, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}), flush=True)


REF = r'''
import sys, numpy as np, open3d as o3d
out = {}
for f in sys.argv[2:]:
    pcs = np.load(f)
    pcs = pcs[np.where(np.abs(pcs[:,0])<40)[0],:]; pcs = pcs[np.where(np.abs(pcs[:,1])<40)[0],:]
    pcs = pcs[np.where((np.abs(pcs[:,2])<40))[0],:]; pcs = pcs.astype(np.float32)
    pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(pcs)
    pts = np.asarray(pc.voxel_down_sample(voxel_size=0.4).points)
    img = np.zeros((201, 201), np.int64)
    for i in range(pts.shape[0]):
        x_ind = 100 - np.floor(pts[i,1]/0.4).astype(int); y_ind = 100 - np.floor(pts[i,0]/0.4).astype(int)
        if x_ind >= 201 or y_ind >= 201: continue
        img[y_ind, x_ind] += 1
    out[f] = img
np.savez(sys.argv[1], **{str(i): out[f] for i, f in enumerate(sys.argv[2:])})
'''


def boreas_ref(a):
    from ellipse_recog.boreas import splits
    from ellipse_recog.boreas.sequence import Sequence
    m = splits.load_map('outbound')
    seq = Sequence(m.sequence.iloc[0])
    rows = np.linspace(0, len(m) - 1, a.n).round().astype(int)
    with tempfile.TemporaryDirectory() as td:
        files, mine = [], []
        for i in rows:
            p = seq.record(int(m.lidar_stamp.iloc[i]), with_image=False).frame.points
            f = f'{td}/{i}.npy'
            np.save(f, p)
            files.append(f)
            mine.append(B.bev_counts(p))
        script = Path(td) / 'ref.py'
        script.write_text(REF)
        subprocess.run([str(a.ref_python), '-I', str(script), f'{td}/ref.npz', *files], check=True)
        z = np.load(f'{td}/ref.npz')
        for k, i in enumerate(rows):
            r = z[str(k)]
            img_m, img_r = np.minimum(mine[k] * 30, 255), np.minimum(r * 30, 255)
            print(f'map keyframe {i}: counts differ in {int((mine[k] != r).sum())} cells, image in '
                  f'{int((img_m != img_r).sum())} of {r.size} pixels; occupied {int((r > 0).sum())}, '
                  f'count >= 9 in {int((r >= 9).sum())}')


def boreas_self(a):
    """Map keyframes as queries (the map itself contains them): first candidate and pose error."""
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas import splits
    from ellipse_recog.boreas.sequence import Sequence
    from ellipse_recog.eval.runner import map_workdir
    from ellipse_recog.geometry import pose_errors
    meth = make_method('bevplace', {'top_k': 1})
    wd = map_workdir(meth, 'outbound', work_root())
    if not (wd / '.built').exists():
        sys.exit(f'map not built: {wd} (run the runner once first)')
    meth.load_map(wd)
    m = splits.load_map('outbound')
    seq = Sequence(m.sequence.iloc[0])
    rows = np.linspace(0, len(m) - 1, a.n).round().astype(int)
    own = []
    for i in rows:
        rec = seq.record(int(m.lidar_stamp.iloc[i]), with_image=False)
        est = meth.localize(rec.frame)
        best = int(str(est.debug['text']).split(' best ')[1].split()[0])
        te, re = pose_errors(est.T_map_lidar, rec.T_map_lidar)
        own.append((best == i, te, re, est.score))
    o = np.array(own, float)
    print(f'{len(rows)} map keyframes as queries: own keyframe first for {int(o[:, 0].sum())}; '
          f'pose error median {np.median(o[:, 1]):.4f} m / {np.median(o[:, 2]):.4f} deg, max {o[:, 1].max():.4f} m / '
          f'{o[:, 2].max():.4f} deg; inliers median {np.median(o[:, 3]):.0f}')


def thresholds(a):
    """Acceptance thresholds on the inlier count, chosen on the validation run, applied to the other runs.

    zero-wrong: lowest threshold without a wrong answer on the validation queries of all six sets.
    p99: lowest threshold with place-level precision >= 99% on the validation queries of C, D and E
    (the rule of the not-in-map table in docs/boreas_results.md).
    """
    import pandas as pd
    from ellipse_recog.eval import metrics as M
    from ellipse_recog.eval.runner import load_results
    val = load_results(a.val)
    val = val[val['split'] == 'validation']
    test = pd.concat([load_results(r) for r in a.runs], ignore_index=True).drop_duplicates(['method', 'uid'], keep='last')
    if a.split != 'all':
        test = test[test['split'] == a.split]
    sets = a.sets
    for m in a.methods or list(dict.fromkeys(val['method'])):
        v, t = val[val['method'] == m], test[test['method'] == m]
        sv = pd.to_numeric(v['score'], errors='coerce')
        wrong_v = (v['status'] == 'ok') & ~M.correct(v, 'place')
        t_zero = float(sv[wrong_v].max() + 1) if wrong_v.any() else 0.0
        vcde = v[v['set'].isin(['C', 'D', 'E'])]
        t99 = M.operating_point(vcde, vcde, 'place', min_precision=0.99)['threshold']
        print(f'\n{m}: thresholds zero-wrong {t_zero:g}, p99 {t99:g} (validation)')
        print('| threshold | ' + ' | '.join(sets) + ' | wrong answers | not-in-map answered |')
        print('|---|' + '---:|' * (len(sets) + 2))
        for name, tau in (('none', -np.inf), (f'zero-wrong ({t_zero:g})', t_zero), (f'p99 ({t99:g})', t99)):
            st = pd.to_numeric(t['score'], errors='coerce').fillna(-np.inf)
            acc = (t['status'] == 'ok') & (st >= tau)
            ok = M.correct(t, 'place') & acc
            ok_fine = M.correct(t, '0.25m2d') & acc
            cells = []
            for s_ in sets:
                g = t['set'] == s_
                if s_ == 'E':
                    cells.append(f'{int((acc & g).sum())} of {int(g.sum())} answered')
                else:
                    cells.append(f'{100 * ok[g].mean():.0f} / {100 * ok_fine[g].mean():.0f}')
            wrong = int((acc & ~M.correct(t, 'place')).sum())
            e = t['set'] == 'E'
            print(f'| {name} | ' + ' | '.join(cells) + f' | {wrong} of {int(acc.sum())} | {int((acc & e).sum())} of {int(e.sum())} |')


def timing(a):
    """Time per query by stage on validation queries (no ICP), with the machine load at that moment."""
    import pandas as pd
    from ellipse_recog.api import make_method
    from ellipse_recog.boreas import splits
    from ellipse_recog.boreas.sequence import Sequence
    from ellipse_recog.eval.runner import map_workdir
    meth = make_method('bevplace', {'top_k': a.top_k})
    meth.load_map(map_workdir(meth, 'outbound', work_root()))
    q = splits.load_queries('outbound')
    q = q[(q['split'] == 'validation') & q['set'].isin(['A', 'B', 'B2', 'C', 'D', 'E'])]
    q = q.iloc[np.linspace(0, len(q) - 1, a.n).round().astype(int)]
    frames = [Sequence(r.sequence).record(int(r.lidar_stamp), with_image=False).frame for r in q.itertuples()]
    meth.localize(frames[0])                         # warm-up (CUDA kernels)
    rows = []
    for f in frames:
        t0 = time.perf_counter()
        est = meth.localize(f)
        rows.append({**est.timing, 'total_s': time.perf_counter() - t0})
    df = pd.DataFrame(rows)
    load = subprocess.run(['uptime'], capture_output=True, text=True).stdout.strip()
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout.strip()
    print(f'top_k {a.top_k}, {len(df)} validation queries; uptime: {load}; GPU utilisation, memory: {gpu}')
    for c in ('bev_s', 'network_s', 'frontend_s', 'retrieve_s', 'verify_s', 'total_s'):
        print(f'{c:12s} median {1e3 * df[c].median():7.1f} ms   95th percentile {1e3 * df[c].quantile(.95):7.1f} ms')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['fetch-kitti', 'kitti-bev', 'kitti-eval', 'boreas-ref', 'boreas-self', 'thresholds',
                                       'timing'])
    ap.add_argument('--frames', nargs='*', default=['000000', '002000'])
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--val', type=Path)
    ap.add_argument('--runs', type=Path, nargs='*')
    ap.add_argument('--methods', nargs='*')
    ap.add_argument('--split', default='test')
    ap.add_argument('--sets', nargs='*', default=['A', 'B', 'B2', 'C', 'D', 'E'])
    ap.add_argument('--scans', type=Path, default=work_root() / 'bevplace' / 'kitti_odo08')
    ap.add_argument('--seqs', nargs='*')
    ap.add_argument('--rotate', action='store_true')
    ap.add_argument('--no-pose', dest='pose', action='store_false')
    ap.add_argument('--corner', action='store_true', help='upstream pixel-corner convention instead of the cell centre')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--ref-python', type=Path, default=work_root() / 'envs' / 'bevplace_ref' / 'bin' / 'python')
    a = ap.parse_args()
    t0 = time.time()
    {'fetch-kitti': fetch_kitti, 'kitti-bev': kitti_bev, 'kitti-eval': kitti_eval, 'boreas-ref': boreas_ref, 'boreas-self': boreas_self,
     'thresholds': thresholds, 'timing': timing}[a.mode](a)
    print(f'({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
