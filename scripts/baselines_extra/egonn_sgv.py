"""EgoNN + SpectralGV re-ranking (Vidanapathirana et al., RA-L 2023; released code csiro-robotics/SpectralGV 942dd14,
``evaluation/EgoNN/SGV_EgoNN``) on the six car test sets of docs/lidar_benchmarks.md and docs/baseline_scale.md.

  egonn_sgv.py feats --data mulran --seq DCC02          EgoNN features of the 1 m entries of a sequence (GPU)
  egonn_sgv.py run --family kgl|klc|mlc|xs [--kitti-dir sem|base]

Pipeline per query, as the release (``eval_egonn_sgv.py``): EgoNN global descriptor, the 20 nearest map entries by L2
distance, SpectralGV score of each of the 20 against the query (128 key points with the lowest uncertainty, nearest
neighbour matching of the normalised local descriptors, pairwise-distance compatibility with d_thresh 0.4 m, leading
eigenvector by 5 power iterations, score = v' M v / n), re-ranked by the score; the pose by the RANSAC of the EgoNN
evaluation (Open3D, 0.5 m, 3 points, 10,000 iterations; ``egonn_adapter.ransac``) against the new first candidate.

The EgoNN features are those of the stored EgoNN tables (the same code, weights and ground cut as the EgoNN rows);
the query sets without a stored table (MulRan DCC02, Sejong02, NCLT query sessions) are computed here with the same
adapter and stored under T9 (FEATS). The queries, maps, exclusions and pose files are those of the stored EgoNN runs:
every EgoNN run file is answered again, query for query. Output: three method folders beside ``egonn`` with the same
answers and three scores: ``egonn_sgv`` (score = spectral consistency of the chosen candidate), ``egonn_sgvd`` (score =
minus the descriptor distance of the chosen candidate), ``egonn_sgvi`` (score = RANSAC inliers, the EgoNN score).
Ground truth: map poses only (the pose of a map entry, as the EgoNN runs); no query truth.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCR = HERE.parent
sys.path.insert(0, str(SCR / 'lidar_benchmarks'))
sys.path.insert(0, str(SCR / 'spires_baselines'))
sys.path.insert(0, str(SCR / 'kitti_baselines'))
import data as Dm  # noqa: E402

FEATS = Path(os.environ.get('SGV_FEATS', '/media/leonard/T9/ellipse-recog/baselines_extra/egonn_feats'))
KB = Dm.MAIN / 'data' / 'work' / 'demos' / 'kitti_baselines'
TOPK = 20          # n_topk of the paper's tables
D_THRESH = 0.4     # eval_egonn_sgv.py: sgv_fn(..., d_thresh=0.4)
GROUND = {'kitti': -1.5, 'mulran': -0.9, 'nclt': -0.1}
OUT_M = ('egonn_sgv', 'egonn_sgvd', 'egonn_sgvi')


# ---- feature tables -------------------------------------------------------------------------------------------------
def table_path(data, seq):
    """(npz, frames of its rows) of a stored EgoNN table or of FEATS."""
    D = Dm.dataset(data)
    if data == 'kitti':
        return Dm.OUT / 'kitti_lc' / 'desc' / 'egonn' / seq / 'egonn.npz', np.arange(D.n(seq))
    fr = D.sampled(seq)
    for p in (Dm.OUT / f'{data}_lc' / 'desc' / 'egonn' / seq, Dm.OUT / f'{data}_xs' / 'desc' / 'egonn' / seq,
              FEATS / data / seq):
        if (p / 'egonn.npz').exists():
            return p / 'egonn.npz', fr
    return FEATS / data / seq / 'egonn.npz', fr


class Tab:
    _cache: dict = {}

    @classmethod
    def get(cls, data, seq):
        k = (data, seq)
        if k not in cls._cache:
            if len(cls._cache) > 3:
                cls._cache.pop(next(iter(cls._cache)))
            cls._cache[k] = cls(data, seq)
        return cls._cache[k]

    def __init__(self, data, seq):
        p, fr = table_path(data, seq)
        z = np.load(p)
        self.G, self.kp, self.desc, self.off = z['G'], z['kp'], z['desc'], z['off']
        assert len(self.G) == len(fr), (p, len(self.G), len(fr))
        self.frames = fr
        self.row = {int(f): k for k, f in enumerate(fr)}
        self.src = str(p)

    def local(self, k):
        a, b = self.off[k], self.off[k + 1]
        return self.kp[a:b], self.desc[a:b]


def cmd_feats(a):
    os.environ['EGONN_GROUND'] = str(GROUND[a.data])
    os.environ.setdefault('EGONN_DEVICE', 'cuda')
    import egonn_adapter
    import lc as L
    D = Dm.dataset(a.data)
    p, fr = table_path(a.data, a.seq)
    if p.exists():
        print('exists', p, flush=True)
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    m = egonn_adapter.EgoNN(5)
    t0 = time.perf_counter()

    def scans():                      # 8 reads in flight: the NAS answers one file in about 0.2 s
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:
            for k in range(0, len(fr), 64):
                yield from ex.map(lambda i: D.scan(a.seq, int(i)), fr[k:k + 64])
    m.build(scans(), p.parent)
    (p.parent / 'cost.json').write_text(json.dumps(dict(entries=len(fr), build_s=time.perf_counter() - t0,
                                                        ground=egonn_adapter.GROUND_Z)))
    print(f'feats {a.data} {a.seq}: {len(fr)} in {time.perf_counter() - t0:.0f} s', flush=True)


# ---- SpectralGV (sgv_utils.py of the release, unchanged maths) -------------------------------------------------------
def sgv_scores(kq, dq, cands, dev):
    """Spectral consistency of each candidate (list of (kp, desc)); the release's sgv_parallel, one batch per key
    point count (the release stacks 128 key points per scan; scans with fewer key points form their own batch)."""
    import torch
    F = torch.nn.functional
    out = np.zeros(len(cands))
    src_k = torch.from_numpy(kq).to(dev)[None]
    src_f = F.normalize(torch.from_numpy(dq).to(dev)[None], p=2.0, dim=2)
    groups: dict = {}
    for i, (k, _) in enumerate(cands):
        groups.setdefault(len(k), []).append(i)
    for _, idx in groups.items():
        tk = torch.from_numpy(np.stack([cands[i][0] for i in idx])).to(dev)
        tf = F.normalize(torch.from_numpy(np.stack([cands[i][1] for i in idx])).to(dev), p=2.0, dim=2)
        dist = torch.cdist(src_f.expand(len(idx), -1, -1), tf)
        ids = torch.argmin(dist, dim=2)
        tgt = torch.gather(tk, 1, ids.unsqueeze(-1).expand(-1, -1, 3))
        src = src_k.expand(len(idx), -1, -1)
        sd = torch.norm(src[:, :, None, :] - src[:, None, :, :], dim=-1)
        td = torch.norm(tgt[:, :, None, :] - tgt[:, None, :, :], dim=-1)
        M = torch.clamp(1.0 - (sd - td).abs() ** 2 / D_THRESH ** 2, min=0)
        v = torch.ones_like(M[:, :, 0:1])
        last = v
        for _ in range(5):
            v = torch.bmm(M, v)
            v = v / (torch.norm(v, dim=1, keepdim=True) + 1e-6)
            if torch.allclose(v, last):
                break
            last = v
        v = v.squeeze(-1)
        s = (v[:, None, :] @ M @ v[:, :, None]).squeeze(-1).squeeze(-1) / M.shape[1]
        out[idx] = s.cpu().numpy()
    return out


class Answer:
    def __init__(self, dev):
        self.dev = dev

    def __call__(self, qt: Tab, qframe: int, mt: Tab, n: int, poses):
        """Query frame of table qt against the first n rows of table mt; poses[k] = pose of map row k."""
        from egonn_adapter import ransac
        if n <= 0:
            return None
        k = qt.row[int(qframe)]
        g = qt.G[k]
        kq, dq = qt.local(k)
        t0 = time.perf_counter()
        dist = np.linalg.norm(mt.G[:n] - g, axis=1)
        order = np.argsort(dist)[:TOPK]
        t1 = time.perf_counter()
        sc = sgv_scores(kq, dq, [mt.local(int(c)) for c in order], self.dev)
        rr = order[np.argsort(-sc, kind='stable')]
        best = int(rr[0])
        if self.dev != 'cpu':
            import torch
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        kb, db = mt.local(best)
        r = ransac(dq, db, kq, kb)
        cnt = len(r.correspondence_set)
        t3 = time.perf_counter()
        T = poses[best] @ np.asarray(r.transformation) if cnt >= 3 else None
        return dict(T=T, best=best, init=int(order[0]), rr=[int(x) for x in rr[:5]], s=float(sc.max()),
                    d=float(-dist[best]), i=float(cnt), t_retr=t1 - t0, t_sgv=t2 - t1, t_pose=t3 - t2)


# ---- the reference runs (EgoNN rows) -------------------------------------------------------------------------------
def read(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def write(ref_path, rows_out):
    """rows_out: list of (ref row, result, cand frames). One file per score beside the reference."""
    base = ref_path.parent.parent
    for m, key in zip(OUT_M, ('s', 'd', 'i')):
        o = base / m / ref_path.name
        o.parent.mkdir(parents=True, exist_ok=True)
        with open(o, 'w') as f:
            for ref, r, cand in rows_out:
                x = {k: v for k, v in ref.items() if k not in ('est', 'cand', 'score', 'wall_s', 't_retr', 't_pose',
                                                                  'status', 'native_s')}
                x['method'] = m
                if r is None:
                    x.update(est=None, cand=[], score=None, wall_s=ref.get('t_desc', 0.0) or 0.0)
                else:
                    T = r['T']
                    t_desc = float(ref.get('t_desc') or 0.0)
                    x.update(est=None if T is None else [float(v) for v in np.asarray(T).ravel()], cand=cand,
                             score=(r[key] if T is not None else None), sgv_score=r['s'], desc_dist=-r['d'],
                             inliers=r['i'], init_cand=r['init_frame'], egonn_cand0=(ref.get('cand') or [None])[0],
                             t_desc=t_desc, t_retr=r['t_retr'], t_sgv=r['t_sgv'], t_pose=r['t_pose'],
                             wall_s=t_desc + r['t_retr'] + r['t_sgv'] + r['t_pose'], wall_note='stages: stored t_desc + measured')
                f.write(json.dumps(x) + '\n')


def jobs(family, kdir):
    """(reference file, query data, map data, map seq, entries -> frames, poses of the entries, n per row)."""
    out = []
    if family == 'kgl':
        import kitti as K
        root = KB / ('sem' if kdir == 'sem' else '') / 'runs' / 'egonn'
        for p in sorted(root.glob('*.jsonl')):
            if 'smoke' in p.name:
                continue
            seq, kind = p.stem.split('_', 1)
            mseq = seq if kind == 'own' else (K.NEG_MAP if kind == 'neg' else K.CONTROL[seq])
            fr = K.map_frames(mseq)
            src = 'semantic' if kdir == 'sem' else None
            out.append((p, 'kitti', 'kitti', mseq, fr, K.poses(mseq, src)[fr], None))
    elif family == 'klc':
        D = Dm.dataset('kitti')
        for p in sorted((Dm.OUT / 'kitti_lc' / 'runs' / 'egonn').glob('*_main.jsonl')):
            seq, kind, _ = p.stem.split('_')
            mseq = seq if kind == 'lc' else D.CONTROL[seq]
            fr = np.arange(D.n(mseq))
            out.append((p, 'kitti', 'kitti', mseq, fr, D.poses(mseq), 'n_map'))
    elif family == 'mlc':
        D = Dm.dataset('mulran')
        for p in sorted((Dm.OUT / 'mulran_lc' / 'runs' / 'egonn').glob('*_lc_main.jsonl')):
            seq = p.stem.split('_')[0]
            fr = D.sampled(seq)
            out.append((p, 'mulran', 'mulran', seq, fr, D.poses(seq)[fr], 'n_map'))
    elif family == 'xs':
        for data in ('mulran', 'nclt'):
            for p in sorted((Dm.OUT / f'{data}_xs' / 'runs' / 'egonn').glob('*.jsonl')):
                if p.stem.endswith('_time'):
                    continue
                r0 = json.loads(p.open().readline())
                mdata, mseq = r0['map_data'], r0['map']
                DM = Dm.dataset(mdata)
                fr = np.arange(DM.n(mseq)) if mdata == 'kitti' else DM.sampled(mseq)
                out.append((p, data, mdata, mseq, fr, DM.poses(mseq)[fr], None))
    return out


def cmd_run(a):
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    dev = 'cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
    ans = Answer(dev)
    for p, qdata, mdata, mseq, fr, poses, ncol in jobs(a.family, a.kitti_dir):
        if a.only and a.only not in str(p):
            continue
        o = p.parent.parent / OUT_M[0] / p.name
        if o.exists() and not a.force:
            print('exists', o, flush=True)
            continue
        ref = read(p)
        qseq = ref[0]['seq']
        qt = Tab.get(qdata, qseq)
        mt = Tab.get(mdata, mseq)
        # KITTI global localisation: the map frames [0, split) are the first rows of the full-sequence table
        assert np.array_equal(mt.frames[:len(fr)], fr), (p, len(mt.frames), len(fr))
        rows_out, same = [], 0
        t0 = time.perf_counter()
        for r in ref:
            n = int(r[ncol]) if ncol else len(fr)
            res = ans(qt, r['frame'], mt, n, poses)
            cand = []
            if res is not None:
                cand = [int(fr[c]) for c in res['rr']]
                res['init_frame'] = int(fr[res['init']])
                same += bool(r.get('cand')) and int(r['cand'][0]) == res['init_frame']
            rows_out.append((r, res, cand))
        write(p, rows_out)
        print(f'{p.parent.parent.name}/{p.name}: {len(ref)} queries, initial first candidate equal to the EgoNN run '
              f'in {same}, {time.perf_counter() - t0:.0f} s', flush=True)


def cmd_time(a):
    """Whole call from the scan (EgoNN descriptor + retrieval + SpectralGV + RANSAC) on ``--sample`` evenly spread own
    queries of one stored across-sessions run (``--only``: its file name); scans read before the timed call. Run under
    the exclusive GPU lock. Output: OUT/baselines_extra/sgv_time_<name>.json."""
    os.environ['EGONN_GROUND'] = str(GROUND[a.data])
    os.environ.setdefault('EGONN_DEVICE', 'cuda')
    import torch
    import egonn_adapter
    m = egonn_adapter.EgoNN(5)
    ans = Answer('cuda')
    p = Dm.OUT / f'{a.data}_xs' / 'runs' / 'egonn' / a.only
    ref = read(p)
    ref = [ref[k] for k in np.linspace(0, len(ref) - 1, min(a.sample, len(ref))).astype(int)]
    D = Dm.dataset(a.data)
    mdata, mseq = ref[0]['map_data'], ref[0]['map']
    DM = Dm.dataset(mdata)
    fr = DM.sampled(mseq)
    mt = Tab.get(mdata, mseq)
    poses = DM.poses(mseq)[fr]
    out = []
    for r in ref:
        pts = D.scan(r['seq'], int(r['frame']))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g, k, d = m._embed(pts)
        t1 = time.perf_counter()

        class One:                     # the query as a one-row table
            G, row = g[None], {int(r['frame']): 0}

            @staticmethod
            def local(_):
                return k, d
        res = ans(One, r['frame'], mt, len(fr), poses)
        t2 = time.perf_counter()
        out.append(dict(t_desc=t1 - t0, t_retr=res['t_retr'], t_sgv=res['t_sgv'], t_pose=res['t_pose'], wall=t2 - t0))
    med = {k: 1e3 * float(np.median([x[k] for x in out])) for k in out[0]}
    o = Dm.OUT / 'baselines_extra' / f'sgv_time_{a.data}_{p.stem}.json'
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(dict(file=str(p), queries=len(out), median_ms=med, load=os.getloadavg()), indent=1))
    print(o, med, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['feats', 'run', 'time'])
    ap.add_argument('--sample', type=int, default=400)
    ap.add_argument('--data')
    ap.add_argument('--seq')
    ap.add_argument('--family')
    ap.add_argument('--kitti-dir', default='sem')
    ap.add_argument('--only', default='')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args()
    {'feats': cmd_feats, 'run': cmd_run, 'time': cmd_time}[a.cmd](a)


if __name__ == '__main__':
    main()
