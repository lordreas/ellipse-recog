"""Baselines with the same scans as our accumulated query (docs/baselines_same_and_mapthreshold.md, experiment 1).

Every query and every map entry is one joined cloud: the newest scan plus one earlier scan per 10 m of path back to
60 m (at most seven scans), all points, in the frame of the newest scan (``same_data_cloud.SameData``, the rule of
``lc.Accum``). Query side: the stored scan-to-scan GICP odometry (no ground truth). Map side: the 2 m keyframes of the
map drive (our map entries) with the same window on the map poses. The baselines run unchanged on the joined cloud
with their released weights (Scan Context, BEVPlace++, EgoNN; the query code of ``lc.Table``). Rows in the stored
layout with the method names ``sc_same``, ``bevplace_same``, ``egonn_same``; each row also holds ``sim``, the global
similarity of the first candidate (experiment 2).

  same.py table --data D --seq S --methods bevplace,sc [--piece i/n]   map table of the joined keyframe clouds
  same.py tmerge --data D --seq S --methods ...                        pieces into one table
  same.py run --task kgl|klc|mlc|xs --seq S [--kind K] [--data D] [--map M] [--tag X] [--qstride k] [--chunk i/n]
              --methods ...                                            query rows (one process: every listed method)
  same.py merge --task ... --chunks n --methods ...
  same.py plan --phase dev|test --env main|egonn                       jobs, one per line

Environments: Scan Context and BEVPlace++ in the repository environment, EgoNN in env/me_gpu (EGONN_DEVICE=cuda);
the EgoNN ground cut of each data set as the stored runs (KITTI -1.5 m, MulRan -0.9 m, NCLT -0.1 m). Tables under
/media/leonard/T9/ellipse-recog/baselines_same/desc/<method>/<data>_<seq>/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('KITTI_POSES', 'semantic')        # stage 1: SemanticKITTI poses (as the UniLGL / SegMap rows)
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('lidar_benchmarks', 'kitti_baselines', 'spires_baselines'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))
import data as Dm  # noqa: E402
import kitti as K  # noqa: E402
import lc as L  # noqa: E402
import xs as X  # noqa: E402
import same_data_cloud as SD  # noqa: E402

T9 = Path(os.environ.get('SAME_ROOT', '/media/leonard/T9/ellipse-recog/baselines_same'))
NAME = {'bevplace': 'bevplace_same', 'egonn': 'egonn_same', 'sc': 'sc_same'}
GROUND = {'kitti': -1.5, 'mulran': -0.9, 'nclt': -0.1, 'helipr': -0.9}   # helipr: the MulRan value (protocol 6.2)  # EgoNN ground cut per data set (a_runs.sh, b_runs.sh, c_runs.sh)
PIECE = 1500                                             # clouds per job (short holds of the shared GPU lock)
N_CAND_KGL = 25


# ---- joined clouds ---------------------------------------------------------------------------------------------------
class Clouds:
    """Joined clouds of one drive side, scans read ahead by a thread pool (the NAS is latency bound: one reader gives
    4 MB/s, 16 give 66 MB/s). ``it(frames)`` yields (frame, cloud, info) in order; the math is SameData._cloud's."""

    def __init__(self, data, seq, side, workers=16, ahead=48):
        self.sd = SD.SameData(data, seq, side)
        self.D, self.seq = self.sd.D, seq
        self.D.n(seq)                                    # frame tables built once, before the threads
        self.ex = ThreadPoolExecutor(workers)
        self.ahead = ahead

    def it(self, frames):
        frames = [int(i) for i in frames]
        lists = [self.sd.scans(i) for i in frames]
        last = {}
        for k, lst in enumerate(lists):
            for j, _ in lst:
                last[j] = k
        fut = {}

        def want(k):
            for j, _ in lists[k]:
                if j not in fut:
                    fut[j] = self.ex.submit(self.D.scan, self.seq, j)
        for k in range(min(self.ahead, len(lists))):
            want(k)
        for k, (i, lst) in enumerate(zip(frames, lists)):
            if k + self.ahead < len(lists):
                want(k + self.ahead)
            want(k)
            t0 = time.perf_counter()
            parts = []
            for j, T in lst:
                p = fut[j].result()
                if T is None:
                    parts.append(np.asarray(p, np.float32))
                else:
                    q = np.asarray(p, np.float64)
                    parts.append((q @ T[:3, :3].T + T[:3, 3]).astype(np.float32))
            c = np.ascontiguousarray(np.concatenate(parts))
            for j, _ in lst:
                if last[j] == k:
                    fut.pop(j, None)
            yield i, c, dict(views=len(lst) - 1, n_points=int(len(c)), t_join=time.perf_counter() - t0)


# ---- methods ---------------------------------------------------------------------------------------------------------
def set_ground(data):
    import egonn_adapter as EA
    EA.GROUND_Z = GROUND[data]


class Tab(L.Table):
    """lc.Table with the similarity of the first candidate in each answer (sim) and tables from joined clouds."""

    def query(self, p, n):
        if n <= 0:
            return dict(T=None, score=None, cand=[], sim=None)
        return {'sc': self._sc, 'bevplace': self._bev2, 'egonn': self._egonn2}[self.name](p, n)

    def _bev2(self, p, n):          # lc.Table._bev, plus the similarity of the first candidate
        import torch
        from ellipse_recog.methods.bevplace import describe, rigid_ransac
        m = self.a.m
        P = m.params
        t0 = time.perf_counter()
        img, kp = m._front(L._frame('q', p))
        g, local = describe([img], P['weights'])
        k = torch.from_numpy(kp).cuda()
        dq = local[0][:, k[:, 0], k[:, 1]].T.contiguous()
        xq = torch.from_numpy(m._metric(kp)).cuda()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        sims = m.G[:n] @ g[0]
        order = torch.argsort(sims, descending=True)[:max(P['log_top'], P['top_k'])].cpu().numpy()
        sim0 = float(sims[int(order[0])])
        t2 = time.perf_counter()
        gen = torch.Generator(device='cuda').manual_seed(P['seed'])
        best = (0, None, -1)
        for c in order[:P['top_k']]:
            a, b = m.off[c], m.off[c + 1]
            if len(kp) < 2 or b - a < 1:
                continue
            nn = torch.argmax(dq @ m.desc[a:b].float().T, dim=1)
            R, t, cnt = rigid_ransac(xq, m.xy[a:b][nn], P['ransac_iters'], P['ransac_thr'], gen)
            if cnt > best[0] and cnt >= 2:
                best = (cnt, (R.cpu().numpy().astype(np.float64), t.cpu().numpy().astype(np.float64)), int(c))
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        cnt, Rt, c = best
        T = None
        if Rt is not None:
            T_kq = np.eye(4)
            T_kq[:2, :2], T_kq[:2, 3] = Rt
            T = m.poses[c] @ T_kq
        return dict(cand=[int(x) for x in order[:L.N_CAND]], T=T, score=float(cnt) if T is not None else None,
                    sim=sim0, kp=int(len(kp)), t_desc=t1 - t0, t_retr=t2 - t1, t_pose=t3 - t2)

    def _egonn2(self, p, n):        # lc.Table._egonn, plus the similarity (minus the L2 distance) of the first candidate
        from egonn_adapter import ransac
        a = self.a
        t0 = time.perf_counter()
        g, k, d = a._embed(p)
        t1 = time.perf_counter()
        dist = np.linalg.norm(a.G[:n] - g, axis=1)
        order = np.argsort(dist)[:L.N_CAND]
        t2 = time.perf_counter()
        c = int(order[0])
        lo, hi = a.off[c], a.off[c + 1]
        r = ransac(d, a.desc[lo:hi], k, a.kp[lo:hi])
        cnt = len(r.correspondence_set)
        t3 = time.perf_counter()
        T = a.poses[c] @ np.asarray(r.transformation) if cnt >= 3 else None
        return dict(cand=[int(x) for x in order], T=T, score=float(cnt) if T is not None else None,
                    sim=-float(dist[c]), t_desc=t1 - t0, t_retr=t2 - t1, t_pose=t3 - t2)

    def load_table(self, wd, poses):
        self.a.load(wd, poses)
        if self.name == 'sc':
            from ellipse_recog.methods.scan_context import ring_key
            self.rk = np.stack([ring_key(s) for s in self.a.sc])


def table_dir(method, data, seq) -> Path:
    return T9 / 'desc' / method / f'{data}_{seq}'


def entries(data, seq):
    return SD.SameData(data, seq, 'map').entries()


def cmd_table(a):
    """Map table of the joined keyframe clouds, one piece of PIECE entries per call (all listed methods at once)."""
    methods = a.methods.split(',')
    ent = entries(a.data, a.seq)
    pi, pn = (int(v) for v in a.piece.split('/')) if a.piece else (0, 1)
    todo = [m for m in methods if not (table_dir(m, a.data, a.seq) / '.built').exists()
            and not (table_dir(m, a.data, a.seq) / 'parts' / f'{pi:03d}of{pn:03d}' / '.done').exists()]
    if not todo:
        print('exists', flush=True)
        return
    fr = np.array_split(ent, pn)[pi]
    if 'egonn' in todo:
        set_ground(a.data)
    import run
    ads = {m: run.make(m) for m in todo}
    cl = Clouds(a.data, a.seq, 'map')
    sc_rows, info = [], []
    gens = {}
    clouds_seen = []

    # one pass over the clouds: Scan Context descriptors directly, the network methods through their build()
    def stream():
        from ellipse_recog.methods.scan_context import scan_context
        for i, c, inf in cl.it(fr):
            info.append(dict(frame=i, **inf))
            if 'sc' in todo:
                sc_rows.append(scan_context(np.asarray(c, np.float64)).astype(np.float32))
            clouds_seen.append(i)
            yield c
    net = [m for m in todo if m != 'sc']
    t0 = time.perf_counter()
    if not net:
        for _ in stream():
            pass
    elif len(net) == 1:
        wd = table_dir(net[0], a.data, a.seq) / 'parts' / f'{pi:03d}of{pn:03d}'
        wd.mkdir(parents=True, exist_ok=True)
        ads[net[0]].build(stream(), wd)
        gens[net[0]] = wd
    else:
        raise SystemExit('one network method per process (separate environments)')
    for m in todo:
        wd = table_dir(m, a.data, a.seq) / 'parts' / f'{pi:03d}of{pn:03d}'
        wd.mkdir(parents=True, exist_ok=True)
        if m == 'sc':
            np.save(wd / 'sc.npy', np.stack(sc_rows))
        np.save(wd / 'frames.npy', np.asarray(clouds_seen, np.int64))
        (wd / 'info.json').write_text(json.dumps(dict(s=time.perf_counter() - t0, n=len(fr),
                                                      points_median=float(np.median([x['n_points'] for x in info])),
                                                      views_median=float(np.median([x['views'] for x in info])))))
        (wd / '.done').write_text('ok')
    print(f'table {todo} {a.data} {a.seq} piece {pi}/{pn}: {len(fr)} entries, {time.perf_counter() - t0:.0f} s',
          flush=True)


def cmd_tmerge(a):
    ent = entries(a.data, a.seq)
    for m in a.methods.split(','):
        wd = table_dir(m, a.data, a.seq)
        if (wd / '.built').exists():
            continue
        parts = sorted((wd / 'parts').glob('*of*'))
        pn = int(parts[0].name.split('of')[1]) if parts else -1
        if len(parts) != pn or not all((p / '.done').exists() for p in parts):
            raise SystemExit(f'{wd}: {len(parts)} of {pn} pieces')
        fr = np.concatenate([np.load(p / 'frames.npy') for p in parts])
        assert np.array_equal(fr, ent), 'pieces do not cover the entries in order'
        if m == 'sc':
            np.save(wd / 'sc.npy', np.concatenate([np.load(p / 'sc.npy') for p in parts]))
        elif m == 'bevplace':
            zs = [dict(np.load(p / 'bevplace.npz')) for p in parts]
            off = [0]
            for z in zs:
                off += list(off[-1] + np.cumsum(np.diff(z['off'])))
            np.savez(wd / 'bevplace.npz', G=np.concatenate([z['G'] for z in zs]), kp=np.concatenate([z['kp'] for z in zs]),
                     desc=np.concatenate([z['desc'] for z in zs]), off=np.asarray(off),
                     poses=np.concatenate([z['poses'] for z in zs]), bev=np.concatenate([z['bev'] for z in zs]),
                     uid=np.concatenate([z['uid'] for z in zs]))
        elif m == 'egonn':
            zs = [dict(np.load(p / 'egonn.npz')) for p in parts]
            off = [0]
            for z in zs:
                off += list(off[-1] + np.cumsum(np.diff(z['off'])))
            np.savez(wd / 'egonn.npz', G=np.concatenate([z['G'] for z in zs]), kp=np.concatenate([z['kp'] for z in zs]),
                     desc=np.concatenate([z['desc'] for z in zs]), off=np.asarray(off))
        info = [json.loads((p / 'info.json').read_text()) for p in parts]
        np.save(wd / 'frames.npy', fr)
        (wd / 'cost.json').write_text(json.dumps(dict(entries=int(len(fr)), build_s=sum(x['s'] for x in info),
                                                      bytes=sum(f.stat().st_size for f in wd.glob('*.np*')),
                                                      pieces=info)))
        import shutil
        shutil.rmtree(wd / 'parts')
        (wd / '.built').write_text('ok')
        print(f'{wd}: {len(fr)} entries', flush=True)


# ---- query runs (task specification of scripts/segmap/run_segmap.py, form 'same') -----------------------------------
def spec(a):
    """(output file for a method, query data set, query frames, map data, map sequence, frame-limit rule, row kind,
    query side of SameData)."""
    D = Dm.dataset('kitti' if a.task in ('kgl', 'klc') else 'mulran' if a.task == 'mlc' else a.data)
    if a.task == 'kgl':
        mseq = a.seq if a.kind == 'own' else K.CONTROL[a.seq] if a.kind == 'control' else K.NEG_MAP
        lim = int(K.split(mseq))
        return (lambda m: K.OUT / 'runs' / m / f'{a.seq}_{a.kind}{a.tag}.jsonl'), D, K.query_frames(a.seq), 'kitti', \
            mseq, (lambda i: lim), 'kgl', 'klc'
    if a.task == 'klc':
        mseq = a.seq if a.kind == 'lc' else D.CONTROL[a.seq]
        q = np.arange(D.n(a.seq)) if a.kind == 'lc' else np.arange(0, D.n(a.seq), 10)
        nm = D.n(mseq)
        rule = (lambda i: max(0, int(i) - L.EXCL['main'])) if a.kind == 'lc' else (lambda i: nm)
        return (lambda m: L.out_root('kitti') / 'runs' / m / f'{a.seq}_{a.kind}_main.jsonl'), D, q, 'kitti', mseq, \
            rule, 'lc', 'klc'
    if a.task == 'mlc':
        t = D.times(a.seq)
        return (lambda m: L.out_root('mulran') / 'runs' / m / f'{a.seq}_lc_main.jsonl'), D, D.sampled(a.seq), \
            'mulran', a.seq, (lambda i: int(np.searchsorted(t, t[i] - L.EXCL_S, 'left'))), 'lc', 'mlc'
    if a.task == 'xs':
        kind = 'control' if a.kind == 'control' else 'own'
        mdata, mseq = X.control_map(D, a.seq) if kind == 'control' else (a.data, a.map or D.MAP)
        q = D.sampled(a.seq)
        q = q[::10] if kind == 'control' else q[::a.qstride] if a.qstride > 1 else q
        nm = Dm.dataset(mdata).n(mseq)
        return (lambda m: X.out_root(a.data) / 'runs' / m / f'{a.seq}_{kind}{a.tag}.jsonl'), D, q, mdata, mseq, \
            (lambda i: nm), 'xs', 'xs'
    raise ValueError(a.task)


def make_row(kindrow, a, method, D, mdata, mseq, frame, r, wall, n, t_load):
    r['odo'] = L._ODO['name']              # odometry of the row (None: no window, no odometry read)
    r = dict(r)
    if kindrow == 'kgl':
        T = r.pop('T', None)
        cand = r.pop('cand', [])
        return dict(method=method, seq=a.seq, kind=a.kind, map=mseq, frame=int(frame), status=r.pop('status', 'ok'),
                    est=None if T is None else [float(v) for v in np.asarray(T).ravel()], cand=cand[:N_CAND_KGL],
                    wall_s=wall, map_load_s=t_load, n_map=int(n), **r)
    r.pop('status', None)
    if kindrow == 'lc':
        ns = SimpleNamespace(method=method, data=D.name, seq=a.seq, kind=a.kind if a.task == 'klc' else 'lc',
                             rule='main')
        return L._row(ns, mseq, int(frame), r, wall, n_map=int(n))
    ns = SimpleNamespace(method=method, data=a.data)
    kind = 'control' if a.kind == 'control' else 'own'
    return X.Row(ns, a.seq, mdata, mseq, kind)(frame, r, wall, map_load_s=t_load, n_map=int(n))


ROWS_ROOT = os.environ.get('SAME_ROWS_ROOT')            # smoke tests: rows under this folder instead of data/work/demos


def part_path(out: Path, chunk: str) -> Path:
    if ROWS_ROOT:
        out = Path(ROWS_ROOT) / out.relative_to(Dm.OUT.parent)
    if not chunk:
        return out
    ci, cn = (int(v) for v in chunk.split('/'))
    return out.parent / 'parts' / f'{out.stem}.part{ci}of{cn}.jsonl'


def cmd_run(a):
    out_of, D, q, mdata, mseq, nrule, kindrow, side = spec(a)
    methods = [m for m in a.methods.split(',') if not part_path(out_of(NAME[m]), '').exists()
               and not part_path(out_of(NAME[m]), a.chunk).exists()]
    if not methods:
        print('exists', flush=True)
        return
    ci, cn = (int(v) for v in a.chunk.split('/')) if a.chunk else (0, 1)
    q = np.array_split(np.asarray(q), cn)[ci]
    ent = entries(mdata, mseq)
    PM = Dm.dataset(mdata).poses(mseq)[ent]
    tabs = {}
    t0 = time.perf_counter()
    for m in methods:
        wd = table_dir(m, mdata, mseq)
        if not (wd / '.built').exists():
            raise SystemExit(f'no table {wd}')
        if m == 'egonn':
            set_ground(D.name)                          # the query's ground cut (the map table carries its own)
        t = Tab(m)
        t.load_table(wd, PM)
        tabs[m] = t
    t_load = time.perf_counter() - t0
    cl = Clouds(D.name, a.seq, side)
    rows = {m: [] for m in methods}
    load0 = os.getloadavg()
    t_run = time.perf_counter()
    for k, (i, c, inf) in enumerate(cl.it(q)):
        n = int(np.searchsorted(ent, nrule(int(i)), 'left'))
        for m in methods:
            t1 = time.perf_counter()
            try:
                r = tabs[m].query(c, n)
                r['status'] = 'ok'
            except Exception as e:                                          # recorded per query
                r = dict(T=None, cand=[], score=None, sim=None, status='error', error=f'{type(e).__name__}: {e}'[-300:])
            wall = time.perf_counter() - t1
            r['cand'] = [int(ent[j]) for j in (r.get('cand') or [])]        # entry index -> map frame
            r.update(views=inf['views'], n_points=inf['n_points'], t_join=inf['t_join'])
            rows[m].append(make_row(kindrow, a, NAME[m], D, mdata, mseq, i, r, wall + inf['t_join'], n, t_load))
        if (k + 1) % 500 == 0:
            print(f'{k + 1} / {len(q)} queries, {time.perf_counter() - t_run:.0f} s', flush=True)
    for m in methods:
        p = part_path(out_of(NAME[m]), a.chunk)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, 'w') as f:
            for row in rows[m]:
                f.write(json.dumps(row, default=L._js) + '\n')
        p.with_suffix('.meta.json').write_text(json.dumps(dict(
            load_start=load0, load_end=os.getloadavg(), queries=len(rows[m]), run_s=time.perf_counter() - t_run,
            chunk=a.chunk, map=f'{mdata}/{mseq}', entries=int(len(ent)), side=side, form='same',
            ground=GROUND.get(D.name) if m == 'egonn' else None)))
        ans = sum(r['est'] is not None for r in rows[m])
        print(f'{p.name} {m}: {len(rows[m])} queries, {ans} answers', flush=True)


def cmd_merge(a):
    out_of = spec(a)[0]
    for m in a.methods.split(','):
        out = part_path(out_of(NAME[m]), '')
        if out.exists():
            continue
        parts = [part_path(out, f'{i}/{a.chunks}') for i in range(a.chunks)]
        miss = [p.name for p in parts if not p.exists()]
        if miss:
            raise SystemExit(f'missing parts: {miss}')
        metas = [json.loads(p.with_suffix('.meta.json').read_text()) for p in parts]
        with open(out, 'w') as f:
            for p in parts:
                f.write(p.read_text())
        meta = dict(metas[0], load_end=metas[-1]['load_end'], queries=sum(x['queries'] for x in metas),
                    run_s=sum(x['run_s'] for x in metas), chunk=None, chunks=a.chunks)
        out.with_suffix('.meta.json').write_text(json.dumps(meta))
        for p in parts:
            p.unlink()
            p.with_suffix('.meta.json').unlink()
        print(f'{out}: {meta["queries"]} rows', flush=True)


# ---- job plans --------------------------------------------------------------------------------------------------------
def run_list(phase: str) -> list[str]:
    """The run arguments of scripts/segmap/run_segmap.run_list (the task list of every stored baseline row)."""
    kit, mul, ncl = Dm.dataset('kitti'), Dm.dataset('mulran'), Dm.dataset('nclt')
    r = []
    if phase == 'dev':
        for s in K.DEV:
            r += [f'--task kgl --seq {s} --kind own', f'--task kgl --seq {s} --kind control']
        r += [f'--task kgl --seq {s} --kind neg' for s in K.NEG]
        r += [f'--task klc --seq {s} --kind lc' for s in kit.DEV + kit.NEG]
        r += [f'--task klc --seq {s} --kind control' for s in kit.DEV]
        r += [f'--task mlc --seq {s}' for s in mul.LC_DEV]
        r += [f'--task xs --data mulran --map {m} --seq {s}' for m, s in mul.XS_DEV]
        r += [f'--task xs --data mulran --seq {s} --kind control' for s in mul.LC_DEV]
        for s in ncl.DEV:
            r += [f'--task xs --data nclt --seq {s}', f'--task xs --data nclt --seq {s} --kind control']
        return r
    if phase == 'test':
        for s in K.TEST:
            r += [f'--task kgl --seq {s} --kind own', f'--task kgl --seq {s} --kind control']
        for s in kit.TEST:
            r += [f'--task klc --seq {s} --kind lc', f'--task klc --seq {s} --kind control']
        r += [f'--task mlc --seq {s}' for s in mul.LC_TEST]
        r += [f'--task xs --data mulran --map {m} --seq {s}' for m, s in mul.XS_TEST]
        r += [f'--task xs --data mulran --seq {s} --kind control'
              for s in ('KAIST01', 'KAIST02', 'KAIST03', 'DCC02', 'DCC03', 'Riverside02')]
        for s in ncl.TEST:
            r += [f'--task xs --data nclt --seq {s}', f'--task xs --data nclt --seq {s} --kind control']
        r += ['--task xs --data mulran --map Sejong01 --seq Sejong02',
              '--task xs --data mulran --seq Sejong02 --kind control',
              '--task xs --data mulran --map Sejong01 --seq DCC02 --tag _ctlSejong01 --qstride 10']
        return r
    if phase == 'heldout':                     # HeLiPR held-out test (docs/proof/heldout_protocol.md 3, 6.2)
        return ['--task xs --data helipr --map Town01 --seq Town02',
                '--task xs --data helipr --seq Town02 --kind control',
                '--task xs --data helipr --map Town01 --seq DCC02 --tag _ctlTown01 --qstride 10']
    raise ValueError(phase)


def plan_jobs(a) -> list[str]:
    methods = 'bevplace,sc' if a.env == 'main' else 'egonn'
    tj, mj, rj, gj, maps = [], [], [], [], []
    for args in run_list(a.phase):
        b = parser().parse_args(['run'] + args.split())
        if b.task == 'klc' and b.kind == 'own':
            b.kind = 'lc'
        _, D, q, mdata, mseq, _, _, _ = spec(b)
        if (mdata, mseq) not in maps:
            maps.append((mdata, mseq))
        n = max(1, -(-len(q) // PIECE))
        if n == 1:
            rj.append(f'run {args} --methods {methods}')
        else:
            rj += [f'run {args} --methods {methods} --chunk {i}/{n}' for i in range(n)]
            gj.append(f'merge {args} --methods {methods} --chunks {n}')
    for d, s in maps:
        pn = max(1, -(-len(entries(d, s)) // PIECE))
        tj += [f'table --data {d} --seq {s} --methods {methods} --piece {i}/{pn}' for i in range(pn)]
        mj.append(f'tmerge --data {d} --seq {s} --methods {methods}')
    return tj + mj + rj + gj


def cmd_plan(a):
    for j in plan_jobs(a):
        print(j)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['table', 'tmerge', 'run', 'merge', 'plan'])
    ap.add_argument('--task', default='')
    ap.add_argument('--odo', choices=['stored', 'A'], default=None, help='odometry of the window forms (explicit)')
    ap.add_argument('--data', default='kitti')
    ap.add_argument('--seq', default='')
    ap.add_argument('--kind', default='own')
    ap.add_argument('--map', default='')
    ap.add_argument('--tag', default='')
    ap.add_argument('--qstride', type=int, default=1)
    ap.add_argument('--chunk', default='')
    ap.add_argument('--chunks', type=int, default=1)
    ap.add_argument('--piece', default='')
    ap.add_argument('--methods', default='bevplace,sc')
    ap.add_argument('--phase', default='dev')
    ap.add_argument('--env', default='main', choices=('main', 'egonn'))
    return ap


def main():
    a = parser().parse_args()
    if a.odo:
        L.select_odo(a.odo)
    if a.cmd == 'run' and a.task == 'klc' and a.kind == 'own':
        a.kind = 'lc'
    {'table': cmd_table, 'tmerge': cmd_tmerge, 'run': cmd_run, 'merge': cmd_merge, 'plan': cmd_plan}[a.cmd](a)


if __name__ == '__main__':
    main()
