"""Task 3 of docs/tuple_selectivity.md: key points found again against chance (the bench of docs/spires_tls_bench.md
section 2 with a mobile map). Development data only.

  kp_bench.py run --set kitti13|nclt|spires_keble|spires_cc [--n 150]
  kp_bench.py table

Detectors: ``objects`` and ``corners`` (top-view corners) = the two landmark types of U (car values; NCLT: the U NCLT
object values), ``walledges`` = the new 3-D wall edges (landmarks/wall_edges.py). Map: the 2 m keyframes of the map
sequence within 60 m of a query (true positions; map builder), each detector's landmarks moved with the true poses and
merged (landmarks.map.merge, 0.6 m, at least 2 keyframes). Found(r) = share of query landmarks with a map landmark of
the same detector within r (3-D) at the true pose; chance(r) = the same at 20 wrong poses per query (turned about the
vertical uniformly, shifted 3-20 m horizontally); ratio = found / chance; error = median distance of the landmarks
matched within 1 m. Time: wall clock per scan of each detector on the GPU (objects, corners: FrontendCuda, the corner
peaks on the processor as in U; wall edges: PyTorch, all steps on the GPU) and the GPU time by CUDA events.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

KD = C.OUT / 'keypoints'
RADII = (0.3, 0.5, 1.0)
DETS = ('objects', 'corners', 'walledges', 'wallends')
# wall-landmark variants of docs/wall_landmarks.md (option --wv; edges + ends of landmarks/wall_edges.py with these
# values on top of the values of ``wallends``); output folder --out
WBASE = dict(end_tol=1.5, max_turn=25.0, min_length=0.8)
WV = {
    'nrm': {},
    's10': dict(wall_rule='span', min_span=1.0),
    's15': dict(wall_rule='span', min_span=1.5),
    's10L6': dict(wall_rule='span', min_span=1.0, min_length=0.6, min_pixels=3),
    's07L6': dict(wall_rule='span', min_span=0.7, min_length=0.6, min_pixels=3),
    's10p2': dict(wall_rule='span', min_span=1.0, pixel=0.2, min_length=0.6, min_pixels=4),
    's10L6l4': dict(wall_rule='span', min_span=1.0, min_length=0.6, min_pixels=3, max_lin=0.4),
}

KSETS = {
    'kitti13': dict(src='kitti', mseq='13', qseq='13', nclt=False),
    'nclt': dict(src='nclt', mseq='2012-01-15', qseq='2012-05-26', nclt=True),
    'spires_keble': dict(src='spires', mseq='2024-03-12-keble-college-02', qseq='2024-03-12-keble-college-03',
                         nclt=False),
    'spires_cc': dict(src='spires', mseq='2024-03-18-christ-church-02', qseq='2024-03-18-christ-church-03', nclt=False),
}


def source(name):
    sys.path.insert(0, str(C.REPO / 'scripts' / 'mapsize'))
    import parts as Pa
    return Pa.source(name)


class Dets:
    def __init__(self, nclt: bool, wv=()):
        from ellipse_recog.landmarks.base import make_extractor
        from ellipse_recog.landmarks.frontend_cuda import FrontendCuda
        from ellipse_recog.landmarks.wall_edges import WallEdges
        self.u = make_extractor('objects_topview', objects=dict(C.NCLT_OBJECTS), topview={}) if nclt else \
            make_extractor('frontend_cuda', objects=dict(C.CAR_OBJECTS), topview={})
        self.fo = FrontendCuda(objects=dict(C.CAR_OBJECTS), topview=None)
        self.ft = FrontendCuda(objects=None, topview={})
        self.we = WallEdges(end_tol=1.5, max_turn=25.0, min_length=0.8)
        self.wv = {k: WallEdges(**{**WBASE, **WV[k]}) for k in wv}

    def __call__(self, p, timed=False):
        import torch
        L = self.u.extract(C.frame('x', p))
        x = np.asarray(L.xyz, np.float64)
        tag = np.zeros(len(x), np.int8) if L.tag is None else np.asarray(L.tag, np.int8)
        r = self.we.run(p, timed=timed)
        out = dict(objects=x[tag == 0], corners=x[tag == 1], walledges=r['xyz'],
                   wallends=np.concatenate([r['xyz'], r['ends']]), we_arms=r['arms'],
                   we_convex=r['convex'], we_opening=r['opening'])
        for k, w in self.wv.items():
            rk = w.run(p)
            out[k] = np.concatenate([rk['xyz'], rk['ends']])
            out[k + '_nedge'] = len(rk['xyz'])
        if timed:
            tm = {}
            for k, fe in (('objects', self.fo), ('corners', self.ft)):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                o = fe.run(np.asarray(p, np.float32), timed=True)
                tm[k] = time.perf_counter() - t0
                tm[k + '_gpu'] = sum(v for kk, v in o['times'].items() if not kk.startswith('host_'))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r2 = self.we.run(p, timed=True)
            tm['walledges'] = time.perf_counter() - t0
            tm['walledges_gpu'] = r2.get('gpu_s', np.nan)
            tm['wallends'], tm['wallends_gpu'] = tm['walledges'], tm['walledges_gpu']
            out['times'] = tm
        return out


def cmd_run(a):
    from scipy.spatial import cKDTree
    from ellipse_recog.landmarks.map import merge
    global DETS, KD
    ks = KSETS[a.set]
    D = source(ks['src'])
    wv = [k for k in a.wv.split(',') if k]
    DETS = DETS + tuple(wv)
    if a.out:
        KD = Path(a.out)
    KD.mkdir(parents=True, exist_ok=True)
    det = Dets(ks['nclt'], wv)
    Pq, Pm = D.poses(ks['qseq']), D.poses(ks['mseq'])
    # queries: one per 2 m (sampled), with a map keyframe within 5 m; evenly spaced
    if a.set == 'kitti13':
        mk = C.map_frames('kitti13')
        qc = np.arange(1000, D.n('13'))
    else:
        mk = C.Dm.keyframes(Pm, np.arange(D.n(ks['mseq'])), 2.0)
        qc = D.sampled(ks['qseq'], 2.0)
    dq, _ = cKDTree(Pm[mk, :2, 3]).query(Pq[qc, :2, 3])
    qc = qc[dq < 5.0]
    if len(qc) > a.n:
        qc = qc[np.linspace(0, len(qc) - 1, a.n).round().astype(int)]
    # map keyframes within 60 m of a query
    dm, _ = cKDTree(Pq[qc, :2, 3]).query(Pm[mk, :2, 3])
    mk = mk[dm < 60.0]
    t0 = time.perf_counter()
    obs = {d: [] for d in DETS}
    kfi = {d: [] for d in DETS}
    for k, i in enumerate(mk):
        p = D.scan(ks['mseq'], int(i))
        o = det(p)
        T = Pm[i]
        for d in DETS:
            x = o[d]
            obs[d].append(x @ T[:3, :3].T + T[:3, 3])
            kfi[d].append(np.full(len(x), k))
        if k % 100 == 0:
            print(f'map keyframe {k}/{len(mk)} {time.perf_counter() - t0:.0f} s', flush=True)
    maps = {}
    for d in DETS:
        xo = np.concatenate(obs[d]) if obs[d] else np.zeros((0, 3))
        xyz = merge(xo, np.ones(len(xo)), np.ones(len(xo)), {}, np.concatenate(kfi[d]), 0.6, 2)[0]
        maps[d] = xyz
    print({d: len(v) for d, v in maps.items()}, flush=True)
    rng = np.random.default_rng(0)
    res = {d: dict(n=[], found={r: [] for r in RADII}, chance={r: [] for r in RADII}, err=[]) for d in DETS}
    nedge = {k: [] for k in wv}
    times = []
    trees = {d: cKDTree(maps[d]) if len(maps[d]) else None for d in DETS}
    for j, i in enumerate(qc):
        p = D.scan(ks['qseq'], int(i))
        o = det(p, timed=(j % 3 == 0) and not a.no_time)
        if 'times' in o:
            times.append(o['times'])
        for k in wv:
            nedge[k].append(o[k + '_nedge'])
        T = Pq[i]
        wrong = []
        for _ in range(20):
            th = rng.uniform(-np.pi, np.pi)
            rr, ph = rng.uniform(3, 20), rng.uniform(-np.pi, np.pi)
            Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
            Tw = T.copy()
            Tw[:3, :3] = T[:3, :3] @ Rz
            Tw[:2, 3] += rr * np.array([np.cos(ph), np.sin(ph)])
            wrong.append(Tw)
        for d in DETS:
            x = o[d]
            res[d]['n'].append(len(x))
            if not len(x) or trees[d] is None:
                for r in RADII:
                    res[d]['found'][r].append((0, 0))
                    res[d]['chance'][r].append((0, 0))
                continue
            dist, _ = trees[d].query(x @ T[:3, :3].T + T[:3, 3])
            for r in RADII:
                res[d]['found'][r].append((int((dist <= r).sum()), len(x)))
            res[d]['err'].extend(dist[dist <= 1.0].tolist())
            dw = np.concatenate([trees[d].query(x @ Tw[:3, :3].T + Tw[:3, 3])[0] for Tw in wrong])
            for r in RADII:
                res[d]['chance'][r].append((int((dw <= r).sum()), len(dw)))
        if j % 25 == 0:
            print(f'query {j}/{len(qc)} {time.perf_counter() - t0:.0f} s', flush=True)
    summ = dict(set=a.set, queries=len(qc), map_keyframes=len(mk), map_landmarks={d: len(maps[d]) for d in DETS})
    for d in DETS:
        R = res[d]
        s = dict(per_scan_median=float(np.median(R['n'])), per_scan_mean=float(np.mean(R['n'])))
        for r in RADII:
            f = np.array(R['found'][r]).sum(0)
            c = np.array(R['chance'][r]).sum(0)
            fr, cr = f[0] / max(f[1], 1), c[0] / max(c[1], 1)
            s[f'found_{r}'], s[f'chance_{r}'], s[f'ratio_{r}'] = fr, cr, fr / max(cr, 1e-9)
        s['err_median'] = float(np.median(R['err'])) if R['err'] else np.nan
        s['time_ms'] = float(np.median([t[d] for t in times]) * 1e3) if times and d in times[0] else np.nan
        s['gpu_ms'] = float(np.median([t[d + '_gpu'] for t in times]) * 1e3) if times and d in times[0] else np.nan
        if d in nedge:
            s['edges_mean'] = float(np.mean(nedge[d]))
        summ[d] = s
    (KD / f'{a.set}.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def cmd_table(a):
    global KD
    if a.out:
        KD = Path(a.out)
    rows = []
    for name in KSETS:
        f = KD / f'{name}.json'
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        for d in [k for k in s if isinstance(s[k], dict) and 'found_0.3' in s[k]]:
            v = s[d]
            rows.append(f"| {name} | {d} | {v['per_scan_median']:.0f} | " + ' | '.join(
                f"{100 * v[f'found_{r}']:.1f} / {100 * v[f'chance_{r}']:.1f} / {v[f'ratio_{r}']:.1f}" for r in RADII)
                + f" | {v['err_median']:.2f} | {v['time_ms']:.1f} ({v['gpu_ms']:.1f}) |")
    print('| set | detector | per scan | 0.3 m: found % / chance % / ratio | 0.5 m | 1.0 m | error (m) | time ms (GPU ms) |')
    print('|---|---|---|---|---|---|---|---|')
    print('\n'.join(rows))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('run')
    p.add_argument('--set', required=True)
    p.add_argument('--n', type=int, default=150)
    p.add_argument('--wv', default='', help='wall-landmark variants of WV (docs/wall_landmarks.md)')
    p.add_argument('--out', default='', help='output folder (default: the study folder)')
    p.add_argument('--no-time', action='store_true', help='no timed scans')
    t = sp.add_parser('table')
    t.add_argument('--out', default='')
    a = ap.parse_args()
    {'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
