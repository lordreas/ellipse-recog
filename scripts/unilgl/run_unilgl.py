"""UniLGL runs on the LiDAR test sets of the paper, with the protocol of the stored baselines (docs/baseline_unilgl.md).
Runs in the environment data/work/envs/unilgl/venv; writes per-query rows in the layout of the stored runs, method name
``unilgl``, so the readers of the stored baselines read them.

  run_unilgl.py desc --data D --seq S                          descriptor table of a map sequence (resumable pieces)
  run_unilgl.py run  --task T --seq S [--kind K] [--map M] [--tag X] [--qstride k] [--chunk i/n]
  run_unilgl.py merge --task T --seq S [--kind K] [--tag X] --chunks n
  run_unilgl.py plan --phase choice|dev|test                    one job per line (scripts/unilgl/chain.sh runs them)
  run_unilgl.py time --set kitti|nclt|mulran [--n 400] [--reps 3]   full chain per query (exclusive GPU lock)
  run_unilgl.py check                                           readers, LAZ emulation, a few queries (no output)
  run_unilgl.py size [--n 200]                                  stored map bytes per entry and per km (processor)
  run_unilgl.py sanity --seq 07                                 single scan and ORACLE input (10 scans joined with the
                                                                ground truth) on a KITTI development sequence

Tasks and their stored runners (the same queries, map entries, exclusion, control maps and row fields):
  kgl  KITTI global localisation, stage 1 (scripts/kitti_baselines/run_kitti.py; SemanticKITTI poses, KITTI_POSES =
       semantic): queries kitti.query_frames(S), map = the map frames of S (own), of kitti.CONTROL[S] (control) or of
       kitti.NEG_MAP (neg); rows OUT/kitti_baselines/sem/runs/unilgl/<S>_<kind>.jsonl, 25 ranked map frames.
  klc  KITTI loop closure, part A (lc.py run_table): every frame queries the frames j < i - 100 of its own sequence
       (lc) or every 10th frame queries all frames of data.Kitti.CONTROL[S] (control); rows
       OUT/lidar_benchmarks/kitti_lc/runs/unilgl/<S>_<kind>_main.jsonl.
  mlc  MulRan loop closure, part B (lc.py run_table): queries and entries one per 1 m; entries older than 90 s;
       rows mulran_lc/runs/unilgl/<S>_lc_main.jsonl.
  xs   multi-session (xs.py): MulRan (--data mulran --map M; control: every 10th query against D.control_map) and
       NCLT (map 2012-01-15; control: every 10th query against all frames of KITTI 00); MulRan Sejong (map Sejong01;
       control Sejong02 against DCC01; every 10th DCC02 query against Sejong01 with --tag _ctlSejong01 --qstride 10);
       rows <data>_xs/runs/unilgl/<qseq>_<own|control><tag>.jsonl.
Ground truth: map poses only (the pose of an entry); the evaluators read the rest.

Scale of the intensity per sensor and the score: configs/lidar_benchmarks/unilgl_frozen.json (after the development
choice); before it the options --iscale and --score. ``--dry``: random weights, outputs under
data/work/demos/unilgl/dry/ (a test of the pipeline; no result of the method).
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('KITTI_POSES', 'semantic')        # stage 1: SemanticKITTI poses (docs/kitti_baselines.md 2R)
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('lidar_benchmarks', 'kitti_baselines'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))
sys.path.insert(0, str(HERE))
import data as Dm  # noqa: E402
import kitti as K  # noqa: E402
import lc as L  # noqa: E402
import xs as X  # noqa: E402
import readers as RD  # noqa: E402
import unilgl_adapter as UA  # noqa: E402

METHOD = 'unilgl'
METHOD_J10 = 'unilgl_j10'               # second row: 10 joined scans (docs/baseline_unilgl.md section 13)
JOIN_N = 10                              # gen_bev.sh --bach_size=10
WORK = Dm.MAIN / 'data' / 'work' / 'demos'
OWN = WORK / 'unilgl'
FROZEN = REPO / 'configs' / 'lidar_benchmarks' / 'unilgl_frozen.json'
N_CAND_KGL = 25                       # run_kitti.N_CAND
PIECE = 6000                          # descriptor entries per process (one GPU-lock hold of a few minutes)
PIECE_J10 = 2000                      # 10 joined scans per entry: about 0.1-0.2 s each


def frozen() -> dict:
    return json.loads(FROZEN.read_text()) if FROZEN.exists() else {}


def opts_scale(a) -> dict:
    s = dict(frozen().get('intensity', {}))
    for kv in (a.iscale or '').split(','):
        if kv:
            k, v = kv.split('=')
            s[k] = float(v)
    return s


def score_field(a) -> str:
    return a.score or frozen().get('score') or 'inliers'


def weights(a) -> str:
    return 'random' if a.dry else 'release'


def method(a) -> str:
    """Row name: 'unilgl' (single scan) or 'unilgl_j10' (10 joined scans; the ORACLE form j10gt writes elsewhere)."""
    return METHOD if getattr(a, 'form', 'single') == 'single' else METHOD_J10


def redirect(p: Path, a) -> Path:
    """Dry runs and choice runs write under data/work/demos/unilgl/{dry,choice_<tag>}/ in the same layout; the ORACLE
    form j10gt (ground-truth poses on the query side) under data/work/demos/unilgl/j10_oracle/, never in the stored
    layout."""
    root = a.root or ('j10_oracle' if getattr(a, 'form', 'single') == 'j10gt' else '')
    if a.dry or root:
        return OWN / (root or 'dry') / p.relative_to(WORK)
    return p


# ---- 10 joined scans (second row) ------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=128)
def scan_cached(data: str, seq: str, j: int) -> np.ndarray:
    return RD.scan4(Dm.dataset(data), seq, int(j))


def join_scans(data: str, seq: str, i: int, T_i_j) -> np.ndarray:
    """Scans max(0, i-9) .. i of a drive joined in the frame of scan i (the scans that exist near the start of a drive);
    ``T_i_j(j)`` = the 4 x 4 pose of scan j in the frame of scan i. Scan i is kept as read. The authors' generator
    (gen_bev.py, --bach_size=10) joins 10 scans in the same way and then crops and filters the joined cloud with the
    single-scan values (crop 40 m, voxel 0.1 m, voxel 0.4 m, getBEV); no other value is involved."""
    parts = []
    for j in range(max(0, int(i) - JOIN_N + 1), int(i) + 1):
        p = scan_cached(data, seq, j)
        if j == int(i):
            parts.append(p)
            continue
        T = T_i_j(j)
        parts.append(np.column_stack([(p[:, :3].astype(np.float64) @ T[:3, :3].T + T[:3, 3]).astype(np.float32),
                                      p[:, 3]]))
    return np.ascontiguousarray(np.concatenate(parts), np.float32)


def gt_transform(P):
    """Map side (and the ORACLE query side): T_{i <- j} = P[i]^-1 P[j] from the poses P of the protocol."""
    return lambda i: (lambda j: np.linalg.inv(P[i]) @ P[j])


def odometry_file(task: str, data: str, seq: str) -> Path:
    """The scan-to-scan GICP odometry the accumulation rows of ours read for the same run (rel[j] = T_{j <- j-1}):
    KITTI (stage 1 and loop closure): kitti_lc/kf/<seq>/rel.npy (lc.odometry); MulRan loop closure:
    mulran_lc/kf/<seq>/rel.npy (lc.odometry); MulRan across sessions, Sejong, NCLT and every xs.py control run:
    <data>_xs/kf/<seq>/rel.npz (xs.odometry_at; frames in 'done')."""
    if data == 'kitti':                    # the odometry chosen for the run (lc.select_odo; review finding 3)
        return L.odo_path(L.out_root('kitti'), seq, 'npy')
    if task == 'mlc':
        return L.odo_path(L.out_root(data), seq, 'npy')
    return L.odo_path(X.out_root(data), seq, 'npz')


@functools.lru_cache(maxsize=None)
def odometry(task: str, data: str, seq: str):
    f = odometry_file(task, data, seq)
    if f.suffix == '.npy':
        rel = np.load(f)
        return rel, np.ones(len(rel), bool), str(f)
    z = np.load(f)
    done = np.zeros(len(z['rel']), bool)
    done[z['done']] = True
    return z['rel'], done, str(f)


def odo_transform(task: str, data: str, seq: str):
    """Query side: T_{i <- j} = rel[i] rel[i-1] ... rel[j+1] (no ground truth)."""
    rel, done, f = odometry(task, data, seq)

    def at(i):
        def T(j):
            if not done[j + 1:i + 1].all():
                raise KeyError(f'{f}: no odometry for frames {j + 1}-{i}')
            M = np.eye(4)
            for k in range(i, j, -1):
                M = M @ rel[k]
            return M
        return T
    return at


def getter(a, task, data, seq, side):
    """Point cloud of frame i: one scan (single), or 10 joined scans: map side with the protocol's poses, query side
    with the stored odometry (j10) or with the ground-truth poses (j10gt, ORACLE)."""
    form = getattr(a, 'form', 'single')
    D = Dm.dataset(data)
    if form == 'single':
        return lambda i: RD.scan4(D, seq, int(i))
    if side == 'map' or form == 'j10gt':
        tf = gt_transform(D.poses(seq))
    else:
        tf = odo_transform(task, data, seq)
    return lambda i: join_scans(data, seq, int(i), tf(int(i)))


# ---- map entries and descriptor tables ----------------------------------------------------------------------------
def entries(D, seq) -> np.ndarray:
    """Map entries of a sequence: KITTI every frame (the tables of lc.py / run_kitti.py), MulRan and NCLT one per 1 m."""
    return np.arange(D.n(seq)) if D.name == 'kitti' else np.asarray(D.sampled(seq), int)


def table_path(a, data, seq, scale) -> Path:
    j = '' if getattr(a, 'form', 'single') == 'single' else '_j10'      # map side joined with the map poses
    return OWN / 'desc' / weights(a) / f'{data}_{seq}_s{scale:g}{j}.npz'


def cmd_desc(a):
    """Global descriptors of every entry of a map sequence; pieces of PIECE entries per call (exit 3: more to do)."""
    D = Dm.dataset(a.data)
    sc = opts_scale(a)[a.data]
    f = table_path(a, a.data, a.seq, sc)
    if f.exists():
        print(f'{f} exists', flush=True)
        return
    ent = entries(D, a.seq)
    parts = f.parent / f'{f.stem}.parts'
    parts.mkdir(parents=True, exist_ok=True)
    m = UA.UniLGL(sc, weights(a))
    UA.load_network(weights(a))
    piece = PIECE if a.form == 'single' else PIECE_J10
    t_end = time.perf_counter() + (a.budget if a.form == 'single' else min(a.budget, 300.0))
    for k in range(0, len(ent), piece):
        pf = parts / f'{k:07d}.npz'
        if pf.exists():
            continue
        if time.perf_counter() > t_end:
            print(f'{f.name}: piece {k} left for the next call', flush=True)
            sys.exit(3)
        fr = ent[k:k + piece]
        t0 = time.perf_counter()
        get = getter(a, 'map', a.data, a.seq, 'map')
        G = m.embed((get(i) for i in fr))
        np.savez(pf, G=G, frames=fr, s=time.perf_counter() - t0)
        print(f'{f.name}: entries {k}-{k + len(fr) - 1} in {time.perf_counter() - t0:.0f} s', flush=True)
    ps = sorted(parts.glob('*.npz'))
    z = [np.load(p) for p in ps]
    G = np.concatenate([x['G'] for x in z])
    fr = np.concatenate([x['frames'] for x in z])
    assert np.array_equal(fr, ent), 'pieces do not cover the entries'
    np.savez(f, G=G.astype(np.float32), frames=fr, build_s=float(sum(float(x['s']) for x in z)), scale=sc,
             weights=weights(a), entries=len(fr))
    for p in ps:
        p.unlink()
    parts.rmdir()
    print(f'{f}: {len(fr)} entries', flush=True)


def load_table(a, data, seq):
    D = Dm.dataset(data)
    sc = opts_scale(a)[data]
    f = table_path(a, data, seq, sc)
    if not f.exists():
        raise FileNotFoundError(f'{f}: run desc --data {data} --seq {seq} first')
    z = np.load(f)
    return D, z['G'], z['frames'], sc


# ---- query runs ------------------------------------------------------------------------------------------------------
def spec(a):
    """(output file, query data set, query frames, map data set, map sequence, n_map rule, row builder, log_top)."""
    D = Dm.dataset('kitti' if a.task in ('kgl', 'klc') else 'mulran' if a.task == 'mlc' else a.data)
    if a.task == 'kgl':
        mseq = a.seq if a.kind == 'own' else K.CONTROL[a.seq] if a.kind == 'control' else K.NEG_MAP
        out = K.OUT / 'runs' / method(a) / f'{a.seq}_{a.kind}{a.tag}.jsonl'
        q = K.query_frames(a.seq)
        return out, D, q, 'kitti', mseq, (lambda i: int(K.split(mseq))), 'kgl', N_CAND_KGL
    if a.task == 'klc':
        mseq = a.seq if a.kind == 'lc' else D.CONTROL[a.seq]
        out = L.out_root('kitti') / 'runs' / method(a) / f'{a.seq}_{a.kind}_main.jsonl'
        q = np.arange(D.n(a.seq)) if a.kind == 'lc' else np.arange(0, D.n(a.seq), 10)
        nm = D.n(mseq)
        rule = (lambda i: max(0, int(i) - L.EXCL['main'])) if a.kind == 'lc' else (lambda i: nm)
        return out, D, q, 'kitti', mseq, rule, 'lc', L.N_CAND
    if a.task == 'mlc':
        out = L.out_root('mulran') / 'runs' / method(a) / f'{a.seq}_lc_main.jsonl'
        ent = D.sampled(a.seq)
        t = D.times(a.seq)
        te = t[ent]
        return out, D, ent, 'mulran', a.seq, (lambda i: int(np.searchsorted(te, t[i] - L.EXCL_S, 'left'))), 'lc', L.N_CAND
    if a.task == 'xs':
        kind = 'control' if a.kind == 'control' else 'own'
        if kind == 'control':
            mdata, mseq = X.control_map(D, a.seq)
        else:
            mdata, mseq = a.data, a.map or D.MAP
        out = X.out_root(a.data) / 'runs' / method(a) / f'{a.seq}_{kind}{a.tag}.jsonl'
        q = D.sampled(a.seq)
        if kind == 'control':
            q = q[::10]
        elif a.qstride > 1:
            q = q[::a.qstride]
        nm = len(entries(Dm.dataset(mdata), mseq))
        return out, D, q, mdata, mseq, (lambda i: nm), 'xs', L.N_CAND
    raise ValueError(a.task)


def make_row(kindrow, a, D, mdata, mseq, frame, r, wall, n, ent, t_load):
    r['odo'] = L._ODO['name'] if getattr(a, 'form', 'single') != 'single' else None     # odometry of the row
    T = r.pop('T', None)
    cand = [int(ent[c]) for c in (r.pop('cand', None) or [])]
    r['score'] = r.get(score_field(a))
    est = None if T is None else [float(v) for v in np.asarray(T).ravel()]
    if kindrow == 'kgl':
        return dict(method=method(a), seq=a.seq, kind=a.kind, map=mseq, frame=int(frame), status=r.pop('status', 'ok'),
                    est=est, cand=cand[:N_CAND_KGL], wall_s=wall, map_load_s=t_load, **r)
    if kindrow == 'lc':
        ns = SimpleNamespace(method=method(a), data=D.name, seq=a.seq, kind=a.kind if a.task == 'klc' else 'lc', rule='main')
        return L._row(ns, mseq, int(frame), dict(r, T=T, cand=cand), wall, n_map=int(n))
    ns = SimpleNamespace(method=method(a), data=a.data)
    kind = 'control' if a.kind == 'control' else 'own'
    return X.Row(ns, a.seq, mdata, mseq, kind)(frame, dict(r, T=T, cand=cand), wall, map_load_s=t_load,
                                               map_entries=len(ent))


def cmd_run(a):
    out, D, q, mdata, mseq, nrule, kindrow, log_top = spec(a)
    out = redirect(out, a)
    ci, cn = (int(v) for v in a.chunk.split('/')) if a.chunk else (0, 1)
    part = out.parent / 'parts' / f'{out.stem}.part{ci}of{cn}.jsonl' if cn > 1 else out
    if out.exists() or part.exists():
        print(f'{part} exists', flush=True)
        return
    q = np.array_split(np.asarray(q), cn)[ci]
    if a.limit:
        q = q[np.linspace(0, len(q) - 1, min(a.limit, len(q))).astype(int)]
    DM, G, ent, msc = load_table(a, mdata, mseq)
    PM = DM.poses(mseq)[ent]
    qsc = opts_scale(a)[D.name]
    m = UA.UniLGL(qsc, weights(a), log_top=log_top, entry_scale=msc)
    t0 = time.perf_counter()
    getq = getter(a, a.task, D.name, a.seq, 'query')
    if getattr(a, 'form', 'single') == 'single':
        m.load(G, PM, lambda c: RD.scan4(DM, mseq, ent[c]))
    else:                                    # joined map entries: images and cloud kept for repeated candidates
        getm = getter(a, a.task, mdata, mseq, 'map')
        m.load(G, PM, None, functools.lru_cache(maxsize=200)(lambda c: UA.prep(m.scaled(getm(ent[c]), msc))))
    t_load = time.perf_counter() - t0
    load0 = os.getloadavg()
    rows, t_run = [], time.perf_counter()
    import torch
    torch.cuda.reset_peak_memory_stats()
    for k, i in enumerate(q):
        try:
            p = getq(int(i))
        except KeyError as e:                                           # no odometry for the window: recorded
            p = None
            err = str(e)
        n = nrule(int(i))
        t1 = time.perf_counter()
        try:
            if p is None:
                raise KeyError(err)
            r = m.query(p, n)
            r['status'] = 'ok'
        except Exception as e:                                          # recorded per query
            r = dict(T=None, cand=[], sim=None, inliers=None, status='error', error=f'{type(e).__name__}: {e}'[-300:])
        wall = time.perf_counter() - t1
        if kindrow != 'kgl':
            r.pop('status', None)
        rows.append(make_row(kindrow, a, D, mdata, mseq, i, r, wall, n, ent, t_load))
        if (k + 1) % 500 == 0:
            print(f'{k + 1} / {len(q)} queries, {time.perf_counter() - t_run:.0f} s', flush=True)
    meta = dict(load_start=load0, load_end=os.getloadavg(), queries=len(rows), run_s=time.perf_counter() - t_run,
                gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9, chunk=a.chunk, weights=weights(a),
                intensity=dict(query=qsc, map=msc), score=score_field(a), map=f'{mdata}/{mseq}', entries=int(len(ent)),
                form=getattr(a, 'form', 'single'),
                odometry=odometry_file(a.task, D.name, a.seq).as_posix() if getattr(a, 'form', 'single') == 'j10' else None)
    part.parent.mkdir(parents=True, exist_ok=True)
    with open(part, 'w') as f:
        for row in rows:
            f.write(json.dumps(row, default=L._js) + '\n')
    part.with_suffix('.meta.json').write_text(json.dumps(meta))
    ans = sum(r['est'] is not None for r in rows)
    print(f'{part.name}: {len(rows)} queries, {ans} answers, median {1e3 * np.median([r["wall_s"] for r in rows]):.1f} ms, '
          f'GPU peak {meta["gpu_peak_gb"]:.2f} GB', flush=True)


def cmd_merge(a):
    out = redirect(spec(a)[0], a)
    if out.exists():
        print(f'{out} exists', flush=True)
        return
    parts = [out.parent / 'parts' / f'{out.stem}.part{i}of{a.chunks}.jsonl' for i in range(a.chunks)]
    miss = [p.name for p in parts if not p.exists()]
    if miss:
        raise SystemExit(f'missing parts: {miss}')
    metas = [json.loads(p.with_suffix('.meta.json').read_text()) for p in parts]
    with open(out, 'w') as f:
        for p in parts:
            f.write(p.read_text())
    meta = dict(metas[0], load_end=metas[-1]['load_end'], queries=sum(m['queries'] for m in metas),
                run_s=sum(m['run_s'] for m in metas), gpu_peak_gb=max(m['gpu_peak_gb'] for m in metas),
                chunk=None, chunks=a.chunks)
    out.with_suffix('.meta.json').write_text(json.dumps(meta))
    for p in parts:
        p.unlink()
        p.with_suffix('.meta.json').unlink()
    print(f'{out}: {meta["queries"]} rows from {a.chunks} parts', flush=True)


# ---- job plans -------------------------------------------------------------------------------------------------------
CHUNK_Q = 3000                      # queries per GPU-lock hold (about 0.1 s each: 5-6 minutes)
CHUNK_Q_J10 = 1500                  # 10 joined scans: about 0.2-0.3 s per query


def plan_jobs(phase: str, form: str = 'single') -> list[str]:
    """One job per line: 'desc ...' or 'run ...' / 'merge ...' (arguments of this script)."""
    kit, mul, ncl = Dm.dataset('kitti'), Dm.dataset('mulran'), Dm.dataset('nclt')
    jobs, tables = [], []
    chunk = CHUNK_Q if form == 'single' else CHUNK_Q_J10

    def table(data, seq):
        if (data, seq) not in tables:
            tables.append((data, seq))
            jobs.append(f'desc --data {data} --seq {seq}')

    def queries(args):
        a = parser().parse_args(['run'] + args.split())
        return len(spec(a)[2])

    def run(args):
        n = max(1, -(-queries(args) // chunk))
        if n == 1:
            jobs.append(f'run {args}')
        else:
            jobs.extend(f'run {args} --chunk {i}/{n}' for i in range(n))
            jobs.append(f'merge {args} --chunks {n}')
    if phase == 'dry':                         # every task form once on development data (with --dry --limit N)
        for s in ('07', '09', '13'):
            table('kitti', s)
        run('--task kgl --seq 07 --kind own')
        run('--task kgl --seq 07 --kind control')
        run('--task kgl --seq 03 --kind neg')
        run('--task klc --seq 07 --kind lc')
        run('--task klc --seq 07 --kind control')
        for s in ('Riverside03', 'Riverside01', 'DCC01'):
            table('mulran', s)
        run('--task mlc --seq Riverside03')
        run('--task xs --data mulran --map Riverside01 --seq Riverside03')
        run('--task xs --data mulran --seq Riverside03 --kind control')
        table('nclt', ncl.MAP)
        table('kitti', '00')
        run('--task xs --data nclt --seq 2012-05-26')
        run('--task xs --data nclt --seq 2012-05-26 --kind control')
        return jobs
    if phase == 'oracle':                      # ORACLE diagnosis of the joined row (development own queries only)
        for s in K.DEV:
            table('kitti', s)
            run(f'--task kgl --seq {s} --kind own')
        for s in mul.LC_DEV:
            table('mulran', s)
            run(f'--task mlc --seq {s}')
        for mseq, s in mul.XS_DEV:
            table('mulran', mseq)
            run(f'--task xs --data mulran --map {mseq} --seq {s}')
        table('nclt', ncl.MAP)
        run(f'--task xs --data nclt --seq {ncl.DEV[0]}')
        return jobs
    if phase == 'choice':                      # intensity factor per sensor (development data only)
        for s in K.DEV:
            table('kitti', s)
        for s in K.DEV:
            run(f'--task kgl --seq {s} --kind own')
        table('mulran', 'Riverside01')
        run('--task xs --data mulran --map Riverside01 --seq Riverside03')
        return jobs
    if phase == 'dev':
        for s in K.DEV + K.NEG:
            table('kitti', s)
        for s in K.DEV:
            run(f'--task kgl --seq {s} --kind own')
            run(f'--task kgl --seq {s} --kind control')
        for s in K.NEG:
            run(f'--task kgl --seq {s} --kind neg')
        for s in kit.DEV + kit.NEG:
            run(f'--task klc --seq {s} --kind lc')
        for s in kit.DEV:
            run(f'--task klc --seq {s} --kind control')
        for s in mul.LC_DEV:
            table('mulran', s)
            run(f'--task mlc --seq {s}')
        table('mulran', 'DCC01')
        for mseq, s in mul.XS_DEV:
            table('mulran', mseq)
            run(f'--task xs --data mulran --map {mseq} --seq {s}')
        for s in mul.LC_DEV:
            run(f'--task xs --data mulran --seq {s} --kind control')
        table('nclt', ncl.MAP)
        table('kitti', '00')
        for s in ncl.DEV:
            run(f'--task xs --data nclt --seq {s}')
            run(f'--task xs --data nclt --seq {s} --kind control')
        return jobs
    if phase == 'test':
        for s in kit.TEST:
            table('kitti', s)
        for s in K.TEST:
            run(f'--task kgl --seq {s} --kind own')
            run(f'--task kgl --seq {s} --kind control')
        for s in kit.TEST:
            run(f'--task klc --seq {s} --kind lc')
            run(f'--task klc --seq {s} --kind control')
        for s in mul.LC_TEST:
            table('mulran', s)
            run(f'--task mlc --seq {s}')
        for s in ('DCC01', 'Riverside01'):
            table('mulran', s)
        for mseq, s in mul.XS_TEST:
            run(f'--task xs --data mulran --map {mseq} --seq {s}')
        for s in ('KAIST01', 'KAIST02', 'KAIST03', 'DCC02', 'DCC03', 'Riverside02'):
            run(f'--task xs --data mulran --seq {s} --kind control')
        table('nclt', ncl.MAP)
        for s in ncl.TEST:
            run(f'--task xs --data nclt --seq {s}')
            run(f'--task xs --data nclt --seq {s} --kind control')
        table('mulran', 'Sejong01')
        run('--task xs --data mulran --map Sejong01 --seq Sejong02')
        run('--task xs --data mulran --seq Sejong02 --kind control')
        run('--task xs --data mulran --map Sejong01 --seq DCC02 --tag _ctlSejong01 --qstride 10')
        return jobs
    if phase == 'heldout':                     # HeLiPR held-out test (docs/proof/heldout_protocol.md 3, 6.2)
        table('helipr', 'Town01')
        run('--task xs --data helipr --map Town01 --seq Town02')
        run('--task xs --data helipr --seq Town02 --kind control')
        run('--task xs --data helipr --map Town01 --seq DCC02 --tag _ctlTown01 --qstride 10')
        return jobs
    raise ValueError(phase)


def cmd_plan(a):
    for j in plan_jobs(a.phase, a.form):
        print(j)


def cmd_odocheck(a):
    """Every query window of a phase (frames i-9 .. i) against the odometry file of its run: missing steps counted."""
    seen = set()
    for job in plan_jobs(a.phase, 'j10'):
        tok = job.split()
        if tok[0] != 'run':
            continue
        if '--chunk' in tok:
            k = tok.index('--chunk')
            tok = tok[:k] + tok[k + 2:]
        b = parser().parse_args(tok)
        b.form = 'j10'
        if b.task == 'klc' and b.kind == 'own':
            b.kind = 'lc'
        _, D, q, *_ = spec(b)
        key = (b.task, D.name, b.seq, b.kind, b.tag)
        if key in seen:
            continue
        seen.add(key)
        f = odometry_file(b.task, D.name, b.seq)
        if not f.exists():
            print(f'{key}: {f} MISSING', flush=True)
            continue
        rel, done, _ = odometry(b.task, D.name, b.seq)
        bad = [int(i) for i in q if not done[max(1, int(i) - JOIN_N + 2):int(i) + 1].all()]
        print(f'{key}: {len(q)} queries, {len(bad)} windows without odometry {bad[:5]}; {f.parent.parent.parent.name}', flush=True)


# ---- full chain per query (run time) ---------------------------------------------------------------------------------
@functools.lru_cache(maxsize=64)
def _scan_cached(data, seq, j):
    return RD.scan4(Dm.dataset(data), seq, j)


def joined(seq, i, P, n=10, data='kitti'):
    """ORACLE input (the authors' data form, gen_bev.sh --bach_size=10): scans i-9 .. i joined in the frame of scan i
    with the ground-truth poses P (SemanticKITTI; MulRan: global_pose.csv). Never a query of a test set; no choice
    uses it."""
    Ti = np.linalg.inv(P[i])
    parts = []
    for j in range(max(0, i - n + 1), i + 1):
        p = _scan_cached(data, seq, j)
        T = Ti @ P[j]
        parts.append(np.column_stack([(p[:, :3].astype(np.float64) @ T[:3, :3].T + T[:3, 3]).astype(np.float32),
                                      p[:, 3]]))
    return np.ascontiguousarray(np.concatenate(parts))


def cmd_sanity(a):
    """Sanity check on one KITTI development sequence (stage-1 form: map = frames [0, split), queries = the later
    pass): the single scan (the main row) and the authors' input form (10 scans joined with the ground-truth poses,
    'oracle input'). Rows OWN/sanity/<seq>_<form>.jsonl (stage-1 row fields); eval_unilgl.py sanity scores them."""
    import torch
    seq = a.seq or '07'
    if seq in K.TEST or seq in ('KAIST01', 'KAIST02', 'KAIST03', 'DCC02', 'DCC03', 'Riverside02', 'Sejong02'):
        raise SystemExit('development sequences only')
    data = 'mulran' if a.data == 'mulran' else 'kitti'
    D = Dm.dataset(data)
    if data == 'kitti':                         # stage-1 form of the sequence
        mseq = seq
        mf, q = K.map_frames(seq), K.query_frames(seq)
    else:                                       # MulRan across sessions (xs.py): entries and queries one per 1 m
        mseq = a.map or 'Riverside01'
        mf, q = np.asarray(D.sampled(mseq)), np.asarray(D.sampled(seq))
        if a.limit:                             # evenly spread queries (one GPU-lock hold)
            q = q[np.linspace(0, len(q) - 1, min(a.limit, len(q))).astype(int)]
    P, PM = D.poses(seq), D.poses(mseq)
    sc = opts_scale(a)[data]
    out = OWN / 'sanity'
    out.mkdir(parents=True, exist_ok=True)
    tag = seq if data == 'kitti' else f'{mseq}_{seq}'
    for form in ('single', 'oracle') if data == 'kitti' else ('oracle',):    # MulRan single scan: the development run
        f = out / f'{tag}_{form}.jsonl'
        if f.exists():
            print(f'{f} exists', flush=True)
            continue
        if form == 'single':
            getq = lambda i: RD.scan4(D, seq, int(i))                      # noqa: E731
            getm = lambda i: RD.scan4(D, mseq, int(i))                     # noqa: E731
        else:
            getq = lambda i: joined(seq, int(i), P, data=data)             # noqa: E731
            getm = lambda i: joined(mseq, int(i), PM, data=data)           # noqa: E731
        m = UA.UniLGL(sc, weights(a), log_top=N_CAND_KGL)
        t0 = time.perf_counter()
        G = m.embed((getm(i) for i in mf))
        t_map = time.perf_counter() - t0
        m.load(G, PM[mf], lambda c: getm(mf[c]))
        rows = []
        for i in q:
            p = getq(i)
            t1 = time.perf_counter()
            r = m.query(p)
            wall = time.perf_counter() - t1
            T = r.pop('T')
            r.pop('t', None)
            r.pop('score', None)
            rows.append(dict(method=METHOD + ('_oracle_input' if form == 'oracle' else ''), seq=seq, kind='own', map=mseq,
                             frame=int(i), est=None if T is None else [float(v) for v in np.asarray(T).ravel()],
                             cand=[int(mf[c]) for c in r.pop('cand')], wall_s=wall, score=r.get('inliers'), **r))
        f.write_text(''.join(json.dumps(x, default=L._js) + '\n' for x in rows))
        f.with_suffix('.meta.json').write_text(json.dumps(dict(map_entries=len(mf), queries=len(rows), map_s=t_map,
                                                               intensity=sc, gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9)))
        print(f'{f.name}: {len(rows)} queries, map {len(mf)} entries in {t_map:.0f} s', flush=True)


TIME_SETS = {    # the development sets of docs/runtime_cuda.md section 10.5 (scripts/runtime/chain.py)
    'kitti': dict(data='kitti', qseq='13', mseq='13'),
    'nclt': dict(data='nclt', qseq='2012-05-26', mseq='2012-01-15'),
    'mulran': dict(data='mulran', qseq='Riverside03', mseq='Riverside01'),
}


def laz_bytes(cloud: np.ndarray) -> int:
    """Bytes of the authors' stored cloud (laz_utils.save_pcd_laz to a .laz stream)."""
    import io
    import laspy
    h = laspy.LasHeader(point_format=3, version='1.2')
    h.scales = np.array([UA.LAZ_SCALE] * 3)
    h.offsets = np.min(cloud[:, :3], axis=0)
    las = laspy.LasData(h)
    las.x, las.y, las.z = cloud[:, 0], cloud[:, 1], cloud[:, 2]
    las.intensity = cloud[:, 3].astype(np.uint16)
    buf = io.BytesIO()
    las.write(buf, do_compress=True)
    return len(buf.getvalue())


def window(D, seq, i, tf, form):
    """The raw scans of a query with their transforms into the frame of scan i: [(scan, T or None)]."""
    if form == 'single':
        return [(RD.scan4(D, seq, int(i)), None)]
    T = tf(int(i))
    return [(RD.scan4(D, seq, j), None if j == int(i) else T(j)) for j in range(max(0, int(i) - JOIN_N + 1), int(i) + 1)]


def join_window(lst):
    """join_scans on scans already in host memory (the timed joining of the 10-scan row)."""
    if len(lst) == 1:
        return lst[0][0]
    parts = [p if T is None else np.column_stack([(p[:, :3].astype(np.float64) @ T[:3, :3].T + T[:3, 3]).astype(np.float32),
                                                  p[:, 3]]) for p, T in lst]
    return np.ascontiguousarray(np.concatenate(parts), np.float32)


def cmd_time(a):
    """Full chain per query from the raw scan(s) in host memory to the answer: (10 joined scans: the joining of the
    scans with the stored odometry, processor), images (processor), network of the query (GPU), retrieval (GPU), the
    first candidate's stored images and cloud (host memory), network of the candidate, matching (GPU), 3-D matches and
    GNC-TLS (processor). One warm-up and ``reps`` timed runs per query, the median per query. Stored map form of the
    candidates: made before the timed pass (not timed; it is the map). The odometry is an input (not timed). Queries in
    batches of 50 (the raw scans of a batch are read before its timed pass)."""
    import torch
    s = TIME_SETS[a.set]
    D = Dm.dataset(s['data'])
    form = a.form
    if s['data'] == 'kitti':
        q = K.query_frames(s['qseq'])
        nmap = int(K.split(s['mseq']))
    else:
        q = D.sampled(s['qseq'])
        nmap = None
    q = q[np.linspace(0, len(q) - 1, min(a.n, len(q))).astype(int)]
    _, G, ent, msc = load_table(a, s['data'], s['mseq'])
    if nmap is not None:
        G, ent = G[:nmap], ent[:nmap]
    PM = D.poses(s['mseq'])[ent]
    sc = opts_scale(a)[s['data']]
    task = 'kgl' if s['data'] == 'kitti' else 'xs'
    tf = None if form == 'single' else odo_transform(task, s['data'], s['qseq'])
    getm = getter(a, task, s['data'], s['mseq'], 'map')
    store = {}
    m = UA.UniLGL(sc, weights(a))
    m.load(G, PM, None, lambda c: store[c])
    rows = []
    run_s = 0.0
    torch.cuda.reset_peak_memory_stats()
    for b in range(0, len(q), 50):
        batch = {int(i): window(D, s['qseq'], i, tf, form) for i in q[b:b + 50]}       # host memory (not timed)
        for i, lst in batch.items():                     # stored map form of the retrieved entries (pre-pass)
            x = UA.net_input(UA.prep(m.scaled(join_window(lst)))[0][None])
            g, _ = UA.describe(x, weights(a))
            c = int(torch.argmax(m.G @ g[0]))
            if c not in store:
                store[c] = UA.prep(m.scaled(getm(int(ent[c]))))
        torch.cuda.synchronize()
        t_run = time.perf_counter()
        for i, lst in batch.items():
            ts = []
            for rep in range(a.reps + 1):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                p = join_window(lst)
                t1 = time.perf_counter()
                r = m.query(p)
                if rep or not a.reps:
                    t = dict(r['t'])
                    t['join'] = t1 - t0
                    t['total'] = t['total'] + t['join']
                    ts.append(t)
            T = r['T']
            rows.append(dict(frame=int(i), est=None if T is None else [float(v) for v in np.asarray(T).ravel()],
                             sim=r['sim'], inliers=r['inliers'], n_points=int(len(p)),
                             t={k: float(np.median([x[k] for x in ts])) for k in ts[0]}))
        run_s += time.perf_counter() - t_run
        del batch
    sample = sorted(store)[:200]
    size = dict(descriptor=4 * G.shape[1], images=int(store[sample[0]][0].nbytes),
                cloud_laz_mean=float(np.mean([laz_bytes(store[c][1]) for c in sample])),
                cloud_points_mean=float(np.mean([len(store[c][1]) for c in sample])), sample=len(sample))
    tag = a.tag + ('' if form == 'single' else f'_{form}')
    path = (OWN / 'runtime' / f'{a.set}{tag}.jsonl') if not a.dry else (OWN / 'dry' / 'runtime' / f'{a.set}{tag}.jsonl')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    st = {k: (round(1e3 * float(np.median([r['t'][k] for r in rows])), 2),
              round(1e3 * float(np.quantile([r['t'][k] for r in rows], .9)), 2)) for k in rows[0]['t']}
    km = float(np.sum(np.linalg.norm(np.diff(PM[:, :3, 3], axis=0), axis=1))) / 1e3
    meta = dict(set=a.set, form=form, queries=len(rows), reps=a.reps, entries=int(len(ent)), map_km=km,
                gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9, gpu=gpu_state(), load=os.getloadavg(),
                run_s=run_s, ms_median_p90=st, size=size, weights=weights(a), intensity=sc,
                query_points_median=float(np.median([r['n_points'] for r in rows])),
                odometry=None if form == 'single' else odometry_file(task, s['data'], s['qseq']).as_posix())
    path.with_suffix('.meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)


def cmd_size(a):
    """Stored map per entry in the authors' form (processor only, no weights needed): global descriptor (384 float32),
    the two top-view images (uint8) and the 0.1 m cloud as a LAZ stream (laz_utils.save_pcd_laz); n entries evenly
    spread over the map of each timing set; entries per km of map path."""
    out = {}
    for name, s in TIME_SETS.items():
        D = Dm.dataset(s['data'])
        ent = np.arange(int(K.split(s['mseq']))) if s['data'] == 'kitti' else entries(D, s['mseq'])
        P = D.poses(s['mseq'])[ent]
        km = float(np.sum(np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1))) / 1e3
        sc = opts_scale(a)[s['data']]
        pick = ent[np.linspace(0, len(ent) - 1, min(a.n, len(ent))).astype(int)]
        laz, npts = [], []
        getm = getter(a, 'kgl' if s['data'] == 'kitti' else 'xs', s['data'], s['mseq'], 'map')
        for i in pick:
            p = np.array(getm(int(i)), np.float32, copy=True)
            p[:, 3] *= sc
            imgs, cloud = UA.prep(p)
            laz.append(laz_bytes(cloud))
            npts.append(len(cloud))
        per = 1536 + 2 * 201 * 201 + float(np.mean(laz))
        out[name] = dict(map=f"{s['data']}/{s['mseq']}", entries=int(len(ent)), map_km=round(km, 3),
                         entries_per_km=round(len(ent) / km, 1), sample=int(len(pick)), descriptor_bytes=1536,
                         images_bytes=2 * 201 * 201, cloud_laz_bytes_mean=round(float(np.mean(laz))),
                         cloud_points_mean=round(float(np.mean(npts))), bytes_per_entry=round(per),
                         mb_per_km=round(per * len(ent) / km / 1e6, 1),
                         descriptor_only_mb_per_km=round(1536 * len(ent) / km / 1e6, 3))
        print(name, out[name], flush=True)
    f = OWN / ('map_size.json' if a.form == 'single' else f'map_size_{a.form}.json')
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))


def gpu_state():
    import subprocess
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        util = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader'],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:                                                  # noqa: BLE001
        return dict(error=str(e))
    return dict(util=util, others=[x for x in out if not x.startswith(str(os.getpid()) + ',')])


# ---- checks ----------------------------------------------------------------------------------------------------------
def cmd_check(a):
    """Readers against data.py; LAZ emulation against laspy; the top-view images of one scan."""
    import io
    import laspy
    print('readers (x, y, z equal to D.scan):', RD.check(), flush=True)
    D = Dm.dataset('kitti')
    p = RD.scan4(D, '13', 100)
    p[:, 3] *= 255.0
    pts = UA.crop(p)
    from pcd_utils import voxel_filter
    ds = np.ascontiguousarray(voxel_filter(pts, UA.PCD_VOXEL), np.float32)
    h = laspy.LasHeader(point_format=3, version='1.2')
    h.scales = np.array([UA.LAZ_SCALE] * 3)
    h.offsets = np.min(ds[:, :3], axis=0)
    las = laspy.LasData(h)
    las.x, las.y, las.z = ds[:, 0], ds[:, 1], ds[:, 2]
    las.intensity = ds[:, 3].astype(np.uint16)
    buf = io.BytesIO()
    las.write(buf, do_compress=True)
    nbytes = len(buf.getvalue())
    buf.seek(0)
    r = laspy.read(buf)
    ref = np.column_stack((np.vstack((r.x, r.y, r.z)).T.astype(np.float32), r.intensity.astype(np.float32)))
    emu = UA.laz_roundtrip(ds)
    print(f'LAZ emulation: {len(ds)} points, equal to laspy {np.array_equal(ref, emu)}, max diff '
          f'{np.abs(ref - emu).max():.2e}, LAZ bytes {nbytes}', flush=True)
    imgs, cloud = UA.prep(p)
    print(f'images {imgs.shape} {imgs.dtype}: count image pixels > 0 {(imgs[0] > 0).sum()}, intensity image pixels > 0 '
          f'{(imgs[1] > 0).sum()}; cloud {cloud.shape}', flush=True)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['desc', 'run', 'merge', 'plan', 'time', 'check', 'size', 'sanity', 'odocheck'])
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
    ap.add_argument('--limit', type=int, default=0, help='evenly spread queries of the chunk (dry runs)')
    ap.add_argument('--phase', default='dev')
    ap.add_argument('--set', default='kitti')
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--budget', type=float, default=600.0, help='desc: seconds per call before a new piece starts')
    ap.add_argument('--iscale', default='', help='intensity factor per data set, e.g. kitti=255,mulran=1,nclt=1')
    ap.add_argument('--score', default='', help='score field before the freeze: inliers or sim')
    ap.add_argument('--dry', action='store_true', help='random weights, outputs under data/work/demos/unilgl/dry')
    ap.add_argument('--root', default='', help='outputs under data/work/demos/unilgl/<root> (choice runs)')
    ap.add_argument('--form', default='single', choices=('single', 'j10', 'j10gt'),
                    help='input: one scan (row unilgl), 10 joined scans with the stored odometry on the query side (row '
                    'unilgl_j10), or with the ground-truth poses on the query side (ORACLE diagnosis, j10_oracle/)')
    return ap


def main():
    a = parser().parse_args()
    if a.odo:
        L.select_odo(a.odo)
    if a.cmd == 'run' and a.task == 'klc' and a.kind == 'own':
        a.kind = 'lc'
    {'desc': cmd_desc, 'run': cmd_run, 'merge': cmd_merge, 'plan': cmd_plan, 'time': cmd_time, 'check': cmd_check,
     'size': cmd_size, 'sanity': cmd_sanity, 'odocheck': cmd_odocheck}[a.cmd](a)


if __name__ == '__main__':
    main()
