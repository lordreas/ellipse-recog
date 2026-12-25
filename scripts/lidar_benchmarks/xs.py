"""Multi-session localisation (docs/lidar_benchmarks.md parts B and C): queries of one session against the map of
another session of the same place.

  xs.py run --data nclt --method M --qseqs S1,S2 [--map SEQ] [--control]

Map: the map session (``D.MAP`` or ``--map``). Baselines: one entry per 1 m of travel (``D.sampled``); STD / BTC: the
key frame of 10 scans ending at each entry (scan-to-scan GICP odometry, no ground truth; serve mode); ours: the 2 m
keyframes of the map session (one map). Queries: one per 1 m of travel of each query session. ``--control``: every
10th query against the control map of ``D.CONTROL_MAP`` (another place; every answer is a control answer). One
process per (method, map) answers every listed query session (the STD / BTC database is built once). Ground truth:
map builders only. Output: OUT/<data>_xs/runs/<method>/<qseq>_<own|control>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'spires_baselines'))
import data as Dm  # noqa: E402
import lc as L  # noqa: E402

SUB = 10
SCANNER = Dm.REPO / 'configs' / 'lidar_benchmarks' / 'nclt_scanner.toml'


def out_root(data: str) -> Path:
    return Dm.OUT / f'{data}_xs'


def kf_root(data: str) -> Path:
    """Odometry and key frame clouds of NCLT / MulRan (shared by the loop-closure and multi-session runs)."""
    return Dm.OUT / f'{data}_kf'


def odometry_at(D, root, seq, need, threads=4, repair=True):
    """rel[j] = T_{j <- j-1} by scan-to-scan GICP for every j in ``need`` (others identity); cached. Initial guess:
    repair A on the reference times of the scans (lc.StepGuess, file rel_a.npz); ``repair=False``: the previous step
    (the odometry before 2026-12-25, file rel.npz). The guess restarts at identity where ``need`` has a gap."""
    f = root / 'kf' / seq / ('rel_a.npz' if repair else 'rel.npz')
    if f.exists():
        z = np.load(f)
        if np.isin(need, z['done']).all():
            return z['rel']
    import small_gicp
    f.parent.mkdir(parents=True, exist_ok=True)
    n = D.n(seq)
    g = L.StepGuess(L.ref_times(D, seq) if repair else None)
    rel = np.tile(np.eye(4), (n, 1, 1))
    need = np.unique(need[(need >= 1) & (need < n)])
    t0 = time.perf_counter()
    prev_j, prev = -2, None
    for j in need:
        if prev_j != j - 1:
            prev = D.scan(seq, j - 1).astype(np.float64)
            g.reset()
        cur = D.scan(seq, j).astype(np.float64)
        r = small_gicp.align(cur, prev, g.guess(j), registration_type='GICP', downsampling_resolution=0.25,
                             max_correspondence_distance=1.0, num_threads=threads, max_iterations=30)
        rel[j] = np.asarray(r.T_target_source)
        g.update(j, rel[j])
        prev, prev_j = cur, j
    np.savez(f, rel=rel, done=need)
    (f.parent / ('odometry_a.json' if repair else 'odometry.json')).write_text(json.dumps(dict(pairs=int(len(need)), s=time.perf_counter() - t0,
                                                             threads=threads, repair='A' if repair else None)))
    return rel


def kf_clouds_at(D, root, seq, frames, ds=0.25):
    """Key frame of frame i: scans i - 9 .. i joined in the frame of i (odometry), voxel centroids at ds."""
    from run import _voxel4
    d = root / 'kf' / seq
    d.mkdir(parents=True, exist_ok=True)
    paths = [d / f'f_{int(i):06d}.bin' for i in frames]
    todo = [k for k, p in enumerate(paths) if not p.exists()]
    if todo:
        need = np.concatenate([np.arange(max(1, int(frames[k]) - SUB + 2), int(frames[k]) + 1) for k in todo])
        rel = odometry_at(D, root, seq, need)
        jt = {}
        for k in todo:
            t0 = time.perf_counter()
            i = int(frames[k])
            T = np.eye(4)
            parts = [D.scan(seq, i).astype(np.float64)]
            for f in range(i - 1, max(-1, i - SUB), -1):
                T = T @ rel[f + 1]
                parts.append(D.scan(seq, f).astype(np.float64) @ T[:3, :3].T + T[:3, 3])
            _voxel4(np.concatenate(parts), ds).tofile(paths[k])
            jt[i] = time.perf_counter() - t0
        jf = d / 'join_s.json'
        old = json.loads(jf.read_text()) if jf.exists() else {}
        old.update({str(k): v for k, v in jt.items()})
        jf.write_text(json.dumps(old))
    return [str(p) for p in paths]


class Row:
    def __init__(self, a, qseq, mdata, mseq, kind):
        self.base = dict(method=a.method, data=a.data, seq=qseq, map_data=mdata, map=mseq, kind=kind)

    def __call__(self, frame, r, wall, **extra):
        T = r.pop('T', None)
        cand = r.pop('cand', None) or []
        return dict(self.base, frame=int(frame), est=None if T is None else [float(v) for v in np.asarray(T).ravel()],
                    cand=[int(c) for c in cand[:L.N_CAND]], wall_s=wall, **extra, **r)


def control_map(D, qseq):
    """(data set, sequence) of the control map: another place."""
    return D.control_map(qseq) if hasattr(D, 'control_map') else D.CONTROL_MAP


def run(a):
    D = Dm.dataset(a.data)
    root = out_root(a.data)
    if a.control:
        mdata, mseq = control_map(D, a.qseqs.split(',')[0])
    else:
        mdata, mseq = a.data, a.map or D.MAP
    DM = Dm.dataset(mdata)
    mroot = (L.out_root(mdata) if mdata == 'kitti' else out_root(mdata))
    kind = 'control' if a.control else 'own'
    qseqs = [s for s in a.qseqs.split(',') if s]
    ctag = f'_c{a.chunk.replace("/", "of")}' if a.chunk else ''
    outs = {s: root / 'runs' / a.method / f'{s}_{kind}{a.tag}{ctag}.jsonl' for s in qseqs}
    qseqs = [s for s in qseqs if not outs[s].exists()]
    if not qseqs:
        print('all exist', flush=True)
        return
    for o in outs.values():
        o.parent.mkdir(parents=True, exist_ok=True)
    entries = np.arange(DM.n(mseq)) if mdata == 'kitti' else DM.sampled(mseq)
    t0 = time.perf_counter()
    if a.method in ('ours', 'ours_scanner', 'ours_u', 'ours_uo', 'ours_ua', 'ours_uf', 'ours_ufa'):
        # ours_scanner: the scanner values of docs/nclt_diagnosis.md (processor front-end, no live_frontend; its own
        # maps, the control map: the 2 m keyframes of KITTI 00 with the same values)
        sc = a.method == 'ours_scanner'
        m = L.OursLC('cpu', SCANNER, 'ours_nclt_scanner') if sc else L.OursLC('cuda')
        if a.method in ('ours_u', 'ours_uo', 'ours_ua', 'ours_uf', 'ours_ufa'):   # unified method U and final design
            m, sc = L.unified(a.method, a.data), True
        meth = 'ours_u' if a.method in ('ours_ua', 'ours_uf', 'ours_ufa') else a.method   # the single-scan maps of U
        mdir = 'ours_u' if a.method in ('ours_uf', 'ours_ufa') else a.method       # final design: U's map folders
        if mdata == 'kitti' and sc:
            kf = Dm.keyframes(DM.poses(mseq), np.arange(DM.n(mseq)), 2.0)
            wd = out_root(a.data) / 'maps' / mdir / (f'scanner_control_{mdata}{mseq}' if a.method == 'ours_scanner' else f'{meth}_control_{mdata}{mseq}') / 'map'
            nkf = len(kf)
        elif mdata == 'kitti':                                        # control: the last block map of part A
            b = (DM.n(mseq) + L.BLOCK - 1) // L.BLOCK - 1
            wd = mroot / 'maps' / 'ours' / f'{mseq}_b{b:03d}' / 'map'
            nkf = None
        else:
            kf = Dm.keyframes(DM.poses(mseq), np.arange(DM.n(mseq)), 2.0)
            wd = mroot / 'maps' / mdir / ((f'scanner_{mseq}' if a.method == 'ours_scanner' else f'{meth}_{mseq}') if sc else mseq) / 'map'
            nkf = len(kf)
        if not (wd / '.built').exists():
            m.build(DM, mseq, kf, wd)
        t_load = m.load(wd)

        acc = {}
        if a.method in ('ours_ua', 'ours_ufa'):                     # odometry of the query drives (no ground truth)
            for s in qseqs:
                q = D.sampled(s)
                q = q[::SUB] if a.control else q
                acc[s] = L.Accum(m, D, s, odometry_at(D, root, s, L.Accum.need(D, s, q, D.n(s))))

        def ask(qseq, i, p):
            if qseq in acc:
                return acc[qseq].query(int(i), p, D.uid(qseq, i))
            return m.query(p, D.uid(qseq, i))
    elif a.method == 'kiss_cpp':          # the map entries joined with the map-builder poses, thinned to 0.1 m
        import kiss_cpp_adapter
        from ellipse_recog.spires_tls import voxel_thin
        m = kiss_cpp_adapter.KISSCpp()
        wd = mroot / 'maps' / 'kiss_cpp' / mseq
        if not (wd / '.built').exists():
            wd.mkdir(parents=True, exist_ok=True)
            PM = DM.poses(mseq)
            parts, acc = [], []
            for k, i in enumerate(entries):
                acc.append(DM.scan(mseq, int(i)).astype(np.float64) @ PM[i][:3, :3].T + PM[i][:3, 3])
                if len(acc) == 50 or k == len(entries) - 1:
                    parts.append(voxel_thin(np.concatenate(acc), 0.1))
                    acc = []
            np.save(wd / 'map.npy', voxel_thin(np.concatenate(parts), 0.1).astype(np.float32))
            (wd / '.built').write_text('ok')
        t1 = time.perf_counter()
        m.load(wd, None)
        t_load = time.perf_counter() - t1
        nkf = len(entries)

        def ask(qseq, i, p):
            return m.query(np.asarray(p, np.float64))
    elif a.method in ('std', 'btc'):
        if mdata == 'nclt':      # 10 GB rule: 6,749 key frames at 1 m need more (KITTI 00: 0.75 GB for 454); 2 m
            entries = DM.sampled(mseq, 2.0)
        if mdata == 'mulran' and mseq.startswith('Sejong') and a.method == 'std':   # the same rule on Sejong01
            entries = DM.sampled(mseq, 2.0)     # (17,536 key frames at 1 m: STD killed at 10 GB, 2026-12-09)
        if mdata == 'kitti':
            mpaths = L.keyframe_clouds(DM, mroot, mseq)
        else:
            mpaths = kf_clouds_at(DM, kf_root(mdata), mseq, entries)
        lst = Path(tempfile.mkdtemp(prefix='kf-map-')) / 'map_list.txt'
        lst.write_text('\n'.join(mpaths) + '\n')
        t1 = time.perf_counter()
        R_ = [L.Runner(a.method, 'serve', {}, str(lst)), 0]
        t_load = time.perf_counter() - t1
        nkf = len(mpaths)
        PM = DM.poses(mseq)
        kf_frame = (np.arange(len(mpaths)) * L.SUB + L.SUB - 1) if mdata == 'kitti' else entries
        qpaths = {}

        def ask(qseq, i, p):
            # the serve mode keeps about 0.6 MB per query (STD on NCLT: 4.1 GB at READY, 7.3 GB after 5,500 queries):
            # the runner is restarted (same map, 33 s) when it holds more than 7 GB, so a job stays below 10 GB
            R_[1] += 1
            if R_[1] % 250 == 0:
                for ln in Path(f'/proc/{R_[0].proc.pid}/status').read_text().splitlines():
                    if ln.startswith('VmRSS:') and int(ln.split()[1]) > 7_000_000:
                        R_[0].close()
                        R_[0] = L.Runner(a.method, 'serve', {}, str(lst))
            c, score, T, native_s, ndesc = R_[0].ask(qpaths[qseq][i])
            est = None if T is None else PM[kf_frame[c]] @ T
            return dict(T=est, score=score, cand=[] if c < 0 else [int(kf_frame[c])], t_native=native_s,
                        descriptors=ndesc)
    else:
        m = L.Table(a.method)
        wd = mroot / 'desc' / a.method / mseq
        m.ensure_entries(DM, wd, mseq, entries)
        t_load = 0.0
        nkf = len(entries)

        def ask(qseq, i, p):
            res = m.query(p, len(entries))
            res['cand'] = [int(entries[c]) for c in (res.get('cand') or [])]     # entry index -> map frame
            return res
    print(f'map {a.method} {mdata} {mseq}: {nkf} entries, ready after {time.perf_counter() - t0:.0f} s', flush=True)
    for qseq in qseqs:
        q = D.sampled(qseq)
        if a.control or a.method == 'kiss_cpp':          # KISS-Matcher: every 10th query (protocol)
            q = q[::10]
        elif a.qstride > 1:                               # control queries of another place against --map
            q = q[::a.qstride]
        if a.chunk:                                       # part i of n of the queries (short GPU-lock holds)
            ci, cn = (int(v) for v in a.chunk.split('/'))
            q = np.array_split(q, cn)[ci]
        if a.sample:                                       # timing runs: evenly spread queries (off by default)
            q = q[np.linspace(0, len(q) - 1, min(a.sample, len(q))).astype(int)]
        if a.method in ('std', 'btc'):
            qpaths[qseq] = dict(zip(q.tolist(), kf_clouds_at(D, kf_root(a.data), qseq, q)))
        load0 = os.getloadavg()
        row = Row(a, qseq, mdata, mseq, kind)
        rows = []
        for i in q:
            p = None if a.method in ('std', 'btc') else D.scan(qseq, int(i))
            t1 = time.perf_counter()
            res = ask(qseq, int(i), p)
            rows.append(row(i, res, time.perf_counter() - t1, map_load_s=t_load, map_entries=nkf))
        with open(outs[qseq], 'w') as f:
            for x in rows:
                f.write(json.dumps(x, default=L._js) + '\n')
        peak = None
        if a.method == 'kiss_cpp' and m.proc.poll() is None:        # peak resident memory of the server (VmHWM)
            for ln in Path(f'/proc/{m.proc.pid}/status').read_text().splitlines():
                if ln.startswith('VmHWM:'):
                    peak = int(ln.split()[1]) / 1024
        outs[qseq].with_suffix('.meta.json').write_text(json.dumps(dict(load_start=load0, load_end=os.getloadavg(),
                                                                        queries=len(rows), server_peak_mb=peak)))
        print(f'{a.method} {qseq} {kind}: {len(rows)} queries, {sum(x["est"] is not None for x in rows)} answers, '
              f'median {1e3 * np.median([x["wall_s"] for x in rows]):.1f} ms', flush=True)
    if a.method in ('std', 'btc'):
        R_[0].close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--data', default='nclt')
    ap.add_argument('--method', required=True)
    ap.add_argument('--qseqs', required=True)
    ap.add_argument('--map', default='')
    ap.add_argument('--control', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--chunk', default='', help='i/n: part i of n of the queries (output tag _c<i>of<n>)')
    ap.add_argument('--qstride', type=int, default=1, help='every n-th query (control queries of another place '
                    'against --map; use with --tag)')
    ap.add_argument('--sample', type=int, default=0, help='timing runs: this many evenly spread queries per sequence')
    run(ap.parse_args())


if __name__ == '__main__':
    main()
