"""ImLPR as a baseline row (docs/baseline_imlpr.md): frame lists for the ImLPR environment and the per-query result files
in the layout of the stored baselines. Main repository environment; the descriptors come as files from describe.py.

  rows.py plan                                   frame lists OUT/plan/<data>_<seq>.npz (frames, raw scan paths)
  rows.py kgl --phase dev|test                   KITTI global localisation (stage 1, scripts/kitti_baselines)
  rows.py klc --phase dev|test                   KITTI loop closure (part A, lc.py layout)
  rows.py mlc --phase dev|test                   MulRan loop closure (part B) and its control runs (xs.py layout)
  rows.py mxs --phase dev|test                   MulRan across sessions (part B)
  rows.py nclt --phase dev|test                  NCLT (part C) and its control runs
  rows.py sejong                                 MulRan Sejong01 -> Sejong02 and its two control sets
  rows.py timeplan                               query and map lists of the timed runs (timing.py)

The input variants (KITTI rows, NCLT intensity) are those chosen on development data: OUT/variants.json (eval.py
kitti_variant, nclt_variant); frozen in configs/lidar_benchmarks/imlpr_frozen.json before the test runs.

The method: one descriptor per scan (describe.py); the answer of a query is the stored pose of the map entry with the
largest descriptor similarity (dot product of unit vectors; the order of the authors' L2 search); score = that
similarity, second = the second largest. No pose step, no registration. Search on the GPU (one matrix product per
query, timed with the wait). Map entries and queries: those of the stored learned baselines in each task (lc.py,
xs.py, run_kitti.py). Ground truth: the poses of the map entries (map builder) and the frame selection (one per 1 m
of travel, as every stored baseline); never the query's pose.

Row fields beside those of the stored layout: entry (map frame of the answer), score2, t_img (RIV image on one
processor thread, from describe.py), t_net (network, batch 1), t_retr (search), wall_s = t_img + t_net + t_retr.
Output: OUT_<task>/runs/imlpr/... as the stored baselines (kitti_baselines[/sem], lidar_benchmarks/<data>_lc|xs).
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
LB = HERE.parent / 'lidar_benchmarks'
sys.path.insert(0, str(LB))
sys.path.insert(0, str(HERE.parent / 'kitti_baselines'))
import data as Dm  # noqa: E402

METHOD = os.environ.get('IMLPR_METHOD', 'imlpr')          # another name only for pipeline tests
OUT = Dm.MAIN / 'data' / 'work' / 'demos' / 'imlpr'
DESC = Path(os.environ.get('IMLPR_DESC', OUT / 'desc'))
N_CAND_LB, N_CAND_K = 5, 25            # candidates stored per row (lc.py / xs.py: 5; run_kitti.py: 25)
KITTI_SEQS = ('00', '02', '05', '06', '08', '07', '09', '13', '15', '16', '18', '03', '04', '10')
MULRAN_SEQS = ('KAIST01', 'KAIST02', 'KAIST03', 'DCC01', 'DCC02', 'DCC03', 'Riverside01', 'Riverside02', 'Riverside03',
               'Sejong01', 'Sejong02')
NCLT_SEQS = ('2012-01-15', '2012-05-26', '2012-08-20', '2012-02-04', '2012-03-17', '2012-06-15', '2012-09-28',
             '2012-11-16', '2013-02-23')


# ---- plan -----------------------------------------------------------------------------------------------------------
def cmd_plan(a):
    (OUT / 'plan').mkdir(parents=True, exist_ok=True)
    K = Dm.dataset('kitti')
    for s in KITTI_SEQS:
        n = K.n(s)
        paths = [str(K.K.ROOT / 'sequences' / s / 'velodyne' / f'{i:06d}.bin') for i in range(n)]
        np.savez(OUT / 'plan' / f'kitti_{s}.npz', frames=np.arange(n), paths=np.asarray(paths))
        print('kitti', s, n, flush=True)
    M = Dm.dataset('mulran')
    for s in MULRAN_SEQS:
        f = M.sampled(s)
        st = M.frames(s)['stamp']
        paths = [str(M.ROOT / s / 'Ouster' / f'{int(st[i])}.bin') for i in f]
        np.savez(OUT / 'plan' / f'mulran_{s}.npz', frames=f, paths=np.asarray(paths), stamps=st[f])
        print('mulran', s, len(f), flush=True)
    N = Dm.dataset('nclt')
    for s in NCLT_SEQS:
        f = N.sampled(s)
        ut = N.frames(s)['utime']
        paths = [str(N.ROOT / s / 'velodyne_sync' / f'{int(ut[i])}.bin') for i in f]
        np.savez(OUT / 'plan' / f'nclt_{s}.npz', frames=f, paths=np.asarray(paths))
        print('nclt', s, len(f), flush=True)


# ---- descriptors ----------------------------------------------------------------------------------------------------
def chosen(data):
    """The input variant of a data set chosen on development data ('' when none was chosen: MulRan)."""
    if data == 'mulran':
        return ''
    if data == 'helipr':                     # held-out test: no development data, the authors' input
        return ''
    f = OUT / 'variants.json'
    if not f.exists():
        raise FileNotFoundError(f'{f}: the development choice of the {data} input is missing')
    return json.loads(f.read_text())[data]


class Store:
    """Descriptors of one sequence (all parts of describe.py), indexed by frame."""

    def __init__(self, data, seq, variant=None):
        variant = chosen(data) if variant is None else variant
        d = DESC / (data + (f'_{variant}' if variant else '')) / seq
        parts = sorted(d.glob('part_*.npz'))
        if not parts:
            raise FileNotFoundError(f'no descriptors in {d}')
        z = [np.load(p) for p in parts]
        self.frames = np.concatenate([x['frames'] for x in z]).astype(int)
        plan = np.load(OUT / 'plan' / f'{data}_{seq}.npz')['frames']
        if len(self.frames) != len(plan) or not (np.sort(self.frames) == np.sort(plan)).all():
            raise RuntimeError(f'{data} {seq}: {len(self.frames)} descriptors for {len(plan)} planned frames')
        self.G = np.concatenate([x['G'] for x in z]).astype(np.float32)
        self.t_img = np.concatenate([x['t_img'] for x in z])
        self.t_net = np.concatenate([x['t_net'] for x in z])
        self.pos = {int(f): k for k, f in enumerate(self.frames)}

    def rows(self, frames):
        return np.asarray([self.pos[int(f)] for f in frames], int)


class Search:
    """Map descriptors on the GPU; query(g, n) searches the first n entries."""

    def __init__(self, G):
        import torch
        self.torch = torch
        self.G = torch.from_numpy(np.ascontiguousarray(G)).cuda()
        torch.cuda.synchronize()

    def query(self, g, n, k):
        torch = self.torch
        t0 = time.perf_counter()
        q = torch.from_numpy(g).cuda()
        sims = self.G[:n] @ q
        v, i = torch.topk(sims, min(k, n))
        v, i = v.cpu().numpy(), i.cpu().numpy()
        return i, v, time.perf_counter() - t0


def answer(store, k_row, search, n, entry_frames, entry_poses, ncand):
    """Row values of one query against the first n map entries."""
    t_img, t_net = float(store.t_img[k_row]), float(store.t_net[k_row])
    if n <= 0:
        return dict(T=None, score=None, score2=None, cand=[], entry=None, t_img=t_img, t_net=t_net, t_retr=0.0,
                    t_desc=t_img + t_net, wall=t_img + t_net)
    i, v, t_retr = search.query(store.G[k_row], n, max(ncand, 2))
    c = int(i[0])
    return dict(T=entry_poses[c], score=float(v[0]), score2=float(v[1]) if len(v) > 1 else None,
                cand=[int(entry_frames[j]) for j in i[:ncand]], entry=int(entry_frames[c]), t_img=t_img, t_net=t_net,
                t_retr=t_retr, t_desc=t_img + t_net, wall=t_img + t_net + t_retr)


def _est(T):
    return None if T is None else [float(x) for x in np.asarray(T).ravel()]


def _write(path, rows, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f'{path} exists: not written', flush=True)
        return
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    path.with_suffix('.meta.json').write_text(json.dumps(meta))
    ans = sum(r['est'] is not None for r in rows)
    print(f'{path}: {len(rows)} queries, {ans} answers, median {1e3 * np.median([r["wall_s"] for r in rows]):.1f} ms',
          flush=True)


def _meta(t0, load0, extra=None):
    return dict(load_start=load0, load_end=os.getloadavg(), run_s=time.perf_counter() - t0, method=METHOD,
                note='wall_s = t_img + t_net (describe.py) + t_retr (GPU search, this run)', **(extra or {}))


# ---- KITTI global localisation (stage 1) ---------------------------------------------------------------------------
def cmd_kgl(a):
    import kitti as K                                  # K.OUT: kitti_baselines (dev) or kitti_baselines/sem (test)
    if a.phase == 'test' and K.POSES != 'semantic':
        raise SystemExit('test runs of stage 1: KITTI_POSES=semantic (the primary pose file, section 2R)')
    if a.phase == 'dev' and K.POSES == 'semantic':
        raise SystemExit('development runs of stage 1: the default pose file, as the stored baselines')
    jobs = ([(s, 'own') for s in K.DEV] + [(s, 'control') for s in K.DEV] + [(s, 'neg') for s in K.NEG]
            if a.phase == 'dev' else [(s, kd) for s in K.TEST for kd in ('own', 'control')])
    for seq, kind in jobs:
        out = K.OUT / 'runs' / METHOD / f'{seq}_{kind}.jsonl'
        if out.exists():
            print(out, 'exists', flush=True)
            continue
        mseq = seq if kind == 'own' else K.CONTROL[seq] if kind == 'control' else K.NEG_MAP
        t0, load0 = time.perf_counter(), os.getloadavg()
        sm, sq = Store('kitti', mseq), Store('kitti', seq)
        mf = K.map_frames(mseq)
        tl = time.perf_counter()
        search = Search(sm.G[sm.rows(mf)])
        t_load = time.perf_counter() - tl
        P = K.poses(mseq)[mf]
        rows = []
        for i in K.query_frames(seq):
            r = answer(sq, sq.pos[int(i)], search, len(mf), mf, P, N_CAND_K)
            rows.append(dict(method=METHOD, seq=seq, kind=kind, map=mseq, frame=int(i), status='ok', est=_est(r['T']),
                             cand=r['cand'], wall_s=r['wall'], map_load_s=t_load, score=r['score'],
                             score2=r['score2'], entry=r['entry'], t_desc=r['t_desc'], t_img=r['t_img'],
                             t_net=r['t_net'], t_retr=r['t_retr'], t_pose=None))
        _write(out, rows, _meta(t0, load0, dict(queries=len(rows), map_entries=len(mf), poses=K.POSES)))


# ---- loop closure (KITTI part A, MulRan part B) -------------------------------------------------------------------
def lc_rows(D, seq, store, entries, excl):
    """Every entry queries the entries before its exclusion (KITTI: j < i - 100; MulRan: older than 90 s)."""
    P = D.poses(seq)[entries]
    search = Search(store.G[store.rows(entries)])
    t = D.times(seq)
    te = t[entries]
    rows = []
    for k, i in enumerate(entries):
        n = max(0, int(i) - excl) if D.name == 'kitti' else int(np.searchsorted(te, t[i] - 90.0, 'left'))
        if D.name == 'kitti':
            n = min(n, len(entries))
        r = answer(store, store.pos[int(i)], search, n, entries, P, N_CAND_LB)
        rows.append(dict(method=METHOD, data=D.name, seq=seq, map=seq, kind='lc', rule='main', frame=int(i),
                         est=_est(r['T']), cand=r['cand'], wall_s=r['wall'], n_map=n, score=r['score'],
                         score2=r['score2'], entry=r['entry'], t_desc=r['t_desc'], t_img=r['t_img'], t_net=r['t_net'],
                         t_retr=r['t_retr'], t_pose=None))
    return rows


def xs_rows(D, qdata, qseq, qframes, qstore, mdata, mseq, mstore, entries, kind):
    DM = Dm.dataset(mdata)
    tl = time.perf_counter()
    search = Search(mstore.G[mstore.rows(entries)])
    t_load = time.perf_counter() - tl
    P = DM.poses(mseq)[entries]
    rows = []
    for i in qframes:
        r = answer(qstore, qstore.pos[int(i)], search, len(entries), entries, P, N_CAND_LB)
        rows.append(dict(method=METHOD, data=qdata, seq=qseq, map_data=mdata, map=mseq, kind=kind, frame=int(i),
                         est=_est(r['T']), cand=r['cand'], wall_s=r['wall'], map_load_s=t_load,
                         map_entries=len(entries), score=r['score'], score2=r['score2'], entry=r['entry'],
                         t_desc=r['t_desc'], t_img=r['t_img'], t_net=r['t_net'], t_retr=r['t_retr'], t_pose=None))
    return rows


def run_lc(data, seqs, variant=None):
    import lc as L
    D = Dm.dataset(data)
    for seq in seqs:
        out = L.out_root(data) / 'runs' / METHOD / f'{seq}_lc_main.jsonl'
        if out.exists():
            print(out, 'exists', flush=True)
            continue
        t0, load0 = time.perf_counter(), os.getloadavg()
        st = Store(data, seq, variant)
        entries = np.arange(D.n(seq)) if data == 'kitti' else D.sampled(seq)
        rows = lc_rows(D, seq, st, entries, L.EXCL['main'])
        _write(out, rows, _meta(t0, load0, dict(queries=len(rows), map_builds=None, frontend=None)))


def run_kitti_control(seqs):
    import lc as L
    D = Dm.dataset('kitti')
    for seq in seqs:
        out = L.out_root('kitti') / 'runs' / METHOD / f'{seq}_control_main.jsonl'
        if out.exists():
            print(out, 'exists', flush=True)
            continue
        t0, load0 = time.perf_counter(), os.getloadavg()
        mseq = D.CONTROL[seq]
        sm, sq = Store('kitti', mseq), Store('kitti', seq)
        entries = np.arange(D.n(mseq))
        rows = xs_rows(D, 'kitti', seq, np.arange(0, D.n(seq), 10), sq, 'kitti', mseq, sm, entries, 'control')
        for r in rows:                                   # the lc.py control layout
            r.update(rule='main', n_map=len(entries))
            for k in ('map_data', 'map_load_s', 'map_entries'):
                r.pop(k)
        _write(out, rows, _meta(t0, load0, dict(queries=len(rows))))


def run_xs(data, mseq, qseqs, kind='own', stride=1, tag='', mdata=None):
    """xs.py: queries of qseqs (one per 1 m; control: every 10th) against the map entries of mseq (one per 1 m; KITTI:
    every frame)."""
    import xs as X
    D = Dm.dataset(data)
    mdata = mdata or data
    DM = Dm.dataset(mdata)
    entries = np.arange(DM.n(mseq)) if mdata == 'kitti' else DM.sampled(mseq)
    mstore = None
    for qseq in qseqs:
        out = X.out_root(data) / 'runs' / METHOD / f'{qseq}_{kind}{tag}.jsonl'
        if out.exists():
            print(out, 'exists', flush=True)
            continue
        t0, load0 = time.perf_counter(), os.getloadavg()
        mstore = mstore or Store(mdata, mseq)
        q = D.sampled(qseq)
        if kind == 'control' or stride > 1:
            q = q[::10]
        rows = xs_rows(D, data, qseq, q, Store(data, qseq), mdata, mseq, mstore, entries,
                       'own' if tag else kind)
        _write(out, rows, _meta(t0, load0, dict(queries=len(rows), server_peak_mb=None)))


def cmd_klc(a):
    D = Dm.dataset('kitti')
    if a.phase == 'dev':
        run_lc('kitti', tuple(D.DEV) + tuple(D.NEG))
        run_kitti_control(D.DEV)
    else:
        run_lc('kitti', D.TEST)
        run_kitti_control(D.TEST)
        export_kitti_desc('00')


def cmd_mlc(a):
    D = Dm.dataset('mulran')
    if a.phase == 'dev':
        run_lc('mulran', D.LC_DEV)
        run_xs('mulran', D.control_map('Riverside03')[1], ['Riverside03'], 'control')
    else:
        run_lc('mulran', D.LC_TEST)
        for qs in (('KAIST01', 'KAIST02', 'KAIST03'), ('DCC02', 'DCC03'), ('Riverside02',)):
            run_xs('mulran', D.control_map(qs[0])[1], list(qs), 'control')


def cmd_mxs(a):
    D = Dm.dataset('mulran')
    for m, q in (D.XS_DEV if a.phase == 'dev' else D.XS_TEST):
        run_xs('mulran', m, [q])


def cmd_nclt(a):
    D = Dm.dataset('nclt')
    qs = list(D.DEV if a.phase == 'dev' else D.TEST)
    run_xs('nclt', D.MAP, qs)
    run_xs('nclt', D.CONTROL_MAP[1], qs, 'control', mdata=D.CONTROL_MAP[0])


def cmd_timeplan(a):
    """The query and map lists of the timed runs (timing.py): the development sets of docs/runtime_cuda.md section
    10.5, 400 evenly spread queries each."""
    import kitti as K
    sets = {'kitti13': ('kitti', '13', K.map_frames('13'), '13', K.query_frames('13'), chosen('kitti')),
            'nclt0526': ('nclt', '2012-01-15', Dm.dataset('nclt').sampled('2012-01-15'), '2012-05-26',
                         Dm.dataset('nclt').sampled('2012-05-26'), chosen('nclt')),
            'mulran_r03': ('mulran', 'Riverside01', Dm.dataset('mulran').sampled('Riverside01'), 'Riverside03',
                           Dm.dataset('mulran').sampled('Riverside03'), '')}
    for name, (data, mseq, mf, qseq, qf, var) in sets.items():
        q = np.asarray(qf)[np.linspace(0, len(qf) - 1, 400).astype(int)]
        plan = np.load(OUT / 'plan' / f'{data}_{qseq}.npz')
        pos = {int(f): k for k, f in enumerate(plan['frames'])}
        np.savez(OUT / 'plan' / f'time_{name}.npz', data=data, variant=var, map_seq=mseq, map_frames=np.asarray(mf),
                 query_seq=qseq, query_frames=q, query_paths=plan['paths'][[pos[int(i)] for i in q]])
        print(name, len(mf), 'map entries', len(q), 'queries', flush=True)


def export_kitti_desc(seq):
    """The descriptor table of a KITTI sequence in the layout of the loop-closure tables of the stored learned
    baselines (kitti_lc/desc/<method>/<seq>/<method>.npz, key G; read by scripts/viz/ablations_matrix.py)."""
    import lc as L
    f = L.out_root('kitti') / 'desc' / METHOD / seq / f'{METHOD}.npz'
    if f.exists():
        return
    st = Store('kitti', seq)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, G=st.G[st.rows(np.arange(Dm.dataset('kitti').n(seq)))])


def cmd_sejong(a):
    run_xs('mulran', 'Sejong01', ['Sejong02'])
    run_xs('mulran', Dm.dataset('mulran').control_map('Sejong02')[1], ['Sejong02'], 'control')
    run_xs('mulran', 'Sejong01', ['DCC02'], 'own', stride=10, tag='_ctlSejong01')


def cmd_helipr_plan(a):
    """Held-out test (docs/proof/heldout_protocol.md): frame lists of HeLiPR (one per 1 m; raw scan paths)."""
    (OUT / 'plan').mkdir(parents=True, exist_ok=True)
    H = Dm.dataset('helipr')
    for s in (a.seqs.split(',') if a.seqs else (H.MAP,) + tuple(H.TEST)):
        f = H.sampled(s)
        paths = [str(H.scan_path(s, i)) for i in f]
        np.savez(OUT / 'plan' / f'helipr_{s}.npz', frames=f, paths=np.asarray(paths), stamps=H.frames(s)['stamp'][f])
        print('helipr', s, len(f), flush=True)


def cmd_helipr(a):
    """Held-out test: Town02 against Town01; control Town02 (every 10th) against MulRan DCC01; every 10th MulRan
    DCC02 query against Town01 (tag _ctlTown01; the descriptors of the stored MulRan DCC02 plan)."""
    import xs as X
    H = Dm.dataset('helipr')
    mseq, qseq = H.MAP, H.TEST[0]
    run_xs('helipr', mseq, [qseq])
    run_xs('helipr', H.control_map(qseq)[1], [qseq], 'control', mdata=H.control_map(qseq)[0])
    out = X.out_root('helipr') / 'runs' / METHOD / f'DCC02_own_ctl{mseq}.jsonl'
    if out.exists():
        print(out, 'exists', flush=True)
        return
    t0, load0 = time.perf_counter(), os.getloadavg()
    entries = H.sampled(mseq)
    q = Dm.dataset('mulran').sampled('DCC02')[::10]
    rows = xs_rows(H, 'helipr', 'DCC02', q, Store('mulran', 'DCC02'), 'helipr', mseq, Store('helipr', mseq), entries,
                   'own')
    _write(out, rows, _meta(t0, load0, dict(queries=len(rows), server_peak_mb=None)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['plan', 'timeplan', 'kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong', 'helipr_plan',
                                    'helipr'])
    ap.add_argument('--seqs', default='', help='helipr_plan: sequences (default Town01, Town02)')
    ap.add_argument('--phase', default='dev', choices=['dev', 'test'])
    a = ap.parse_args()
    {'plan': cmd_plan, 'timeplan': cmd_timeplan, 'kgl': cmd_kgl, 'klc': cmd_klc, 'mlc': cmd_mlc, 'mxs': cmd_mxs, 'nclt': cmd_nclt,
     'sejong': cmd_sejong, 'helipr_plan': cmd_helipr_plan, 'helipr': cmd_helipr}[a.cmd](a)


if __name__ == '__main__':
    main()
