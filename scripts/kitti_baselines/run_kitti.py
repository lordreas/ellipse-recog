"""Stage-1 KITTI runs (docs/kitti_baselines.md): one method, one query sequence, one map.

  run_kitti.py --method M --seq S [--kind own|control|neg] [--step K]

own: the queries of S against the map of S; control: against the map of kitti.CONTROL[S]; neg: the negative
queries of S (03, 04, 10) against the map of kitti.NEG_MAP. Methods: the adapters of scripts/spires_baselines/run.py
(sc, std, btc, bevplace, egonn, kiss_cpp) and ours (ours_gpu_tri_comb of configs/boreas/kernels_gs.toml, objects
front-end, map keyframes every 2 m). Map: the map frames of the split with their ground-truth poses (map builder);
the query is the scan as recorded (LiDAR frame). No ground truth reaches a query. Output:
OUT/runs/<method>/<seq>_<kind>.jsonl and the map cost in OUT/maps/<method>/<map>/cost.json.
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
sys.path.insert(0, str(HERE.parent / 'spires_baselines'))
sys.path.insert(0, str(HERE))
import kitti as K  # noqa: E402

CONFIG = HERE.parents[1] / 'configs' / 'boreas' / 'kernels_gs.toml'
N_CAND = 25


class Lazy:
    """Map scans read on demand (the adapters iterate once)."""
    def __init__(self, seq, frames):
        self.seq, self.frames = seq, frames

    def __len__(self):
        return len(self.frames)

    def __iter__(self):
        for i in self.frames:
            yield K.scan(self.seq, int(i))

    def __getitem__(self, k):
        return K.scan(self.seq, int(self.frames[k]))


def _frame(uid, p):
    from ellipse_recog.api import Frame
    n = len(p)
    return Frame(uid, np.asarray(p, np.float32), np.zeros(n, np.float32), np.zeros(n, np.uint8),
                 np.zeros((1, 1, 3), np.uint8), np.eye(3), np.eye(4))


class Ours:
    """ours_gpu_tri_comb (Boreas reference), objects front-end, unchanged decision."""
    name = 'ours'

    def __init__(self):
        import tomllib
        from ellipse_recog.api import make_method
        p = dict(tomllib.loads(CONFIG.read_text())['methods']['ours_gpu_tri_comb'])
        self.m = make_method(p.pop('method'), p)

    def build(self, seq, workdir):
        from ellipse_recog.api import MapFrame
        kf = K.map_frames(seq)[K.keyframes_2m(seq)]
        P = K.poses(seq)
        self.m.build_map((MapFrame(_frame(f'kitti{seq}_{i}', K.scan(seq, int(i))), P[i]) for i in kf), workdir)
        return dict(keyframes=len(kf))

    def load(self, workdir, poses=None):
        self.m.load_map(workdir)

    def query(self, p, uid):
        est = self.m.localize(_frame(uid, p), None)
        d = est.debug
        self._last = d
        gt = d.get('group_t')
        return dict(T=est.T_map_lidar, score=float(est.score) if np.isfinite(est.score) else None, cand=[],
                    count=_num(d.get('count')) if 'count' in d else _text(d.get('text', ''), 'count'),
                    count_far=_num(d.get('count_far')),
                    log10_nfa=_num(d.get('log10_nfa')),
                    top_t=None if gt is None or not len(gt) else [float(v) for v in np.asarray(gt)[0]],
                    t_desc=est.timing.get('frontend_s'), t_retr=None, t_pose=est.timing.get('backend_s'))

    def close(self):
        pass


def _text(text, key):
    for tok in str(text).split():
        if tok.startswith(key + '='):
            try:
                return float(tok.split('=', 1)[1])
            except ValueError:
                return None
    return None


def _num(v):
    try:
        return None if v is None else float(np.asarray(v).ravel()[0])
    except (TypeError, IndexError, ValueError):
        return None


class Base:
    """An adapter of scripts/spires_baselines/run.py; the map views are the map scans with their poses."""
    def __init__(self, name):
        import run
        self.a = run.make(name)
        self.name = name

    def build(self, seq, workdir):
        frames = K.map_frames(seq)
        if self.name == 'kiss_cpp':                       # the joined map scans (ground-truth poses), 0.1 m
            from ellipse_recog.spires_tls import voxel_thin
            P = K.poses(seq)
            parts, acc = [], []
            for k, i in enumerate(frames):
                acc.append(K.scan(seq, int(i)).astype(np.float64) @ P[i][:3, :3].T + P[i][:3, 3])
                if len(acc) == 50 or k == len(frames) - 1:
                    parts.append(voxel_thin(np.concatenate(acc), 0.1))
                    acc = []
            np.save(workdir / 'map.npy', voxel_thin(np.concatenate(parts), 0.1).astype(np.float32))
        else:
            self.a.build(Lazy(seq, frames), workdir)
        return dict(views=len(frames))

    def load(self, workdir, poses):
        self.a.load(workdir, poses)

    def query(self, p, uid):
        r = self.a.query(np.asarray(p, np.float64))
        return r

    def peak_mb(self):
        """KISS-Matcher: peak resident memory of the server process (VmHWM), MB."""
        proc = getattr(self.a, 'proc', None)
        if proc is None or proc.poll() is not None:
            return None
        for ln in Path(f'/proc/{proc.pid}/status').read_text().splitlines():
            if ln.startswith('VmHWM:'):
                return int(ln.split()[1]) / 1024
        return None

    def close(self):
        if hasattr(self.a, 'close'):
            self.a.close()


class OursU(Ours):
    """Unified method U (docs/unified_method.md): ours_u_car of configs/lidar_benchmarks/unified.toml; the test2
    score and lead of every query are stored (the frozen pair is applied after the run). ours_ua: with accumulation
    (lc.Accum: earlier scans of the drive moved by the scan-to-scan odometry, no ground truth)."""

    def __init__(self, name):
        import tomllib
        sys.path.insert(0, str(HERE.parents[1] / 'src'))       # the package of this branch (option lmrule)
        from ellipse_recog.api import make_method
        self.name = name
        cfg = HERE.parents[1] / 'configs' / 'lidar_benchmarks' / 'unified.toml'
        p = dict(tomllib.loads(cfg.read_text())['methods']['ours_uf_car' if name in ('ours_uf', 'ours_ufa') else 'ours_u_car'])
        self.m = make_method(p.pop('method'), p)
        self.acc = None

    def query(self, p, uid):
        r = Ours.query(self, p, uid)
        return r

    def query_frame(self, seq, i, p, uid):
        if self.name in ('ours_ua', 'ours_ufa'):
            if self.acc is None or self.acc.seq != seq:
                sys.path.insert(0, str(HERE.parent / 'lidar_benchmarks'))
                import data as Dm
                import lc as L
                D = Dm.dataset('kitti')
                self.acc = L.Accum(_Wrap(self), D, seq, L.odometry(D, L.out_root('kitti'), seq))
            return self.acc.query(int(i), p, uid)
        return self._query_u(p, uid)

    def _query_u(self, p, uid):
        r = Ours.query(self, p, uid)
        d = self._last
        r.update(top_yaw=float(d['group_yaw'][0]) if 'group_yaw' in d and len(d['group_yaw']) else None,
                 n_lm=int(d['n']) if 'n' in d else None,
                 lm_score=np.asarray(d['lm_score']).tolist() if 'lm_score' in d else None,
                 lm_pick=int(d['lm_pick']) if 'lm_pick' in d else None,
                 lm_margin=float(d['lm_margin']) if 'lm_margin' in d else None)
        return r


class _Wrap:
    """The interface of lc.OursLC for lc.Accum (.m and .query)."""

    def __init__(self, o):
        self.o, self.m = o, o.m

    def query(self, p, uid):
        return self.o._query_u(p, uid)


def make(name):
    if name in ('ours_u', 'ours_ua', 'ours_uf', 'ours_ufa'):
        return OursU(name)
    return Ours() if name == 'ours' else Base(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--kind', default='own', choices=['own', 'control', 'neg'])
    ap.add_argument('--step', type=int, default=1, help='every k-th query (KISS-Matcher: 5)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    mseq = a.seq if a.kind == 'own' else K.CONTROL[a.seq] if a.kind == 'control' else K.NEG_MAP
    q = K.query_frames(a.seq)[::a.step]
    if a.limit:
        q = q[:a.limit]
    out = K.OUT / 'runs' / a.method / f'{a.seq}_{a.kind}{a.tag}.jsonl'
    if out.exists() and not a.limit:
        print(f'{out} exists', flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    m = make(a.method)
    wd = K.OUT / 'maps' / a.method / mseq
    if a.method in ('ours_u', 'ours_ua', 'ours_uf', 'ours_ufa'):   # the single-scan maps of U (one folder per map)
        wd = K.OUT / 'maps' / 'ours_u' / f'u_{mseq}' / 'map'
    elif a.method == 'ours':      # one folder per map: the landmark-map and engine caches are keyed by the parent folder
        wd = wd / 'map'
    if not (wd / '.built').exists():
        wd.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        info = m.build(mseq, wd)
        t = time.perf_counter() - t0
        size = sum(f.stat().st_size for f in wd.rglob('*') if f.is_file())
        (wd / 'cost.json').write_text(json.dumps(dict(info, build_s=t, bytes=size, load=os.getloadavg())))
        (wd / '.built').write_text('ok')
        print(f'map {a.method} {mseq}: {t:.1f} s, {size / 1e6:.1f} MB', flush=True)
    t0 = time.perf_counter()
    m.load(wd, K.poses(mseq)[K.map_frames(mseq)])
    t_load = time.perf_counter() - t0
    load0 = os.getloadavg()
    rows = []
    for i in q:
        p = K.scan(a.seq, int(i))
        t1 = time.perf_counter()
        try:
            if a.method in ('ours_u', 'ours_ua', 'ours_uf', 'ours_ufa'):
                r, status = m.query_frame(a.seq, int(i), p, f'kitti{a.seq}_{int(i)}'), 'ok'
            else:
                r, status = m.query(p, f'kitti{a.seq}_{int(i)}') if a.method == 'ours' else m.query(p, None), 'ok'
        except Exception as e:                                          # recorded per query
            r, status = dict(T=None, score=None, cand=[], error=f'{type(e).__name__}: {e}'[-300:]), 'error'
        wall = time.perf_counter() - t1
        T = r.pop('T', None)
        cand = r.pop('cand', None) or []
        fr = K.map_frames(mseq)
        rows.append(dict(method=a.method, seq=a.seq, kind=a.kind, map=mseq, frame=int(i), status=status,
                         est=None if T is None else [float(v) for v in np.asarray(T).ravel()],
                         cand=[int(fr[c]) for c in cand[:N_CAND]], wall_s=wall, map_load_s=t_load,
                         **{k: v for k, v in r.items() if k != 'cand_score'}))
    peak = m.peak_mb() if hasattr(m, 'peak_mb') else None
    m.close()
    meta = dict(load_start=load0, load_end=os.getloadavg(), queries=len(rows), server_peak_mb=peak)
    with open(out, 'w') as f:
        for row in rows:
            f.write(json.dumps(row, default=_js) + '\n')
    out.with_suffix('.meta.json').write_text(json.dumps(meta))
    print(f'{a.method} {a.seq} {a.kind} (map {mseq}): {len(rows)} queries, median {1e3 * np.median([x["wall_s"] for x in rows]):.1f} ms, '
          f'load {load0[0]:.1f} -> {meta["load_end"][0]:.1f}', flush=True)


def _js(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(type(v))


if __name__ == '__main__':
    main()
