"""Experiment 2 of docs/baselines_same_and_mapthreshold.md: our way of setting the threshold (the map-null rule of
docs/map_null.md sections 5 and 13), applied to each baseline's own score.

Map-only step (no query, no labelled data): every map entry is run as a query against its map with the method's own
search; entries within 30 m of it are dropped; the best score among the rest is recorded (``sim``: the global
similarity of the first remaining candidate; ``inl``: the inlier count of the method's pose step against that
candidate; Scan Context: its score, 1 - distance over its 10 ring-key candidates). Tail of these values above their 90%
value as map_null.tail_model (u, sigma = mean excess, m = exceedances; predictive Lomax tail); an answer is accepted
if its tail probability is at most 1e-3 (map_null.EPS); fewer than 20 map entries in the map: no answer. Second form,
``rank``: accept if the share of map entries whose best wrong score is at least the query's score is at most 1e-3.
Loop closure: the map grows; as our block maps (map_null.md section 5) each entry is run once against the map of the
first block that holds it (``lc.block_limit``); a query with n allowed entries uses the entries whose block map lies
inside its n entries. The 0.25 floor of the tail scale is for counts; similarities have no floor.

  map_threshold.py mapstat --method bevplace|sc|egonn --set native|same    best wrong values of every test map
  map_threshold.py simrerun --method bevplace|egonn [--bench B]           the similarity of the first candidate of
                                                                          the stored native test rows (not stored)
  map_threshold.py eval                                                   tables (evaluation: reads the ground truth)

EgoNN steps run in env/me_gpu (EGONN_DEVICE=cuda), the others in the repository environment.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('KITTI_POSES', 'semantic')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for sub in ('lidar_benchmarks', 'kitti_baselines', 'spires_baselines', 'baseline_scale'):
    sys.path.insert(0, str(REPO / 'scripts' / sub))
sys.path.insert(0, str(HERE))
import data as Dm  # noqa: E402
import kitti as K  # noqa: E402
import lc as L  # noqa: E402
import same as SA  # noqa: E402

OWN = Dm.OUT.parent / 'baselines_same'
DROP = 30.0                 # map_null.DROP
Q_TAIL, EPS, MIN_VIEWS, SIG_MIN = 0.9, 1e-3, 20, 0.25     # map_null.Q_TAIL, EPS, MIN_VIEWS, SIG_MIN (counts only)
SETS = ('kgl', 'klc', 'mlc', 'mxs', 'nclt', 'sejong')
LC_SEQS = {'klc': ('00', '02', '05', '06', '08'), 'mlc': ('KAIST01', 'KAIST02', 'KAIST03', 'DCC03', 'Riverside02')}


# ---- maps ------------------------------------------------------------------------------------------------------------
def table(form, m, kind, seq):
    """(table folder, data set, entry frames) of a map. kind: kgl (stage-1 map frames), klc (KITTI, every frame), mlc
    (MulRan loop closure, one per 1 m), mxs (MulRan map sessions, one per 1 m), nclt (one per 1 m)."""
    data = {'kgl': 'kitti', 'klc': 'kitti', 'mlc': 'mulran', 'mxs': 'mulran', 'nclt': 'nclt'}[kind]
    D = Dm.dataset(data)
    if form == 'same':
        ent = SA.entries(data, seq)
        if kind == 'kgl':                       # stage 1: the keyframes of the map part (a prefix of the table)
            ent = ent[ent < int(K.split(seq))]
        return SA.table_dir(m, data, seq), data, ent
    if kind == 'kgl':
        return K.OUT / 'maps' / m / seq, data, K.map_frames(seq)
    if kind == 'klc':
        return L.out_root('kitti') / 'desc' / m / seq, data, np.arange(D.n(seq))
    if kind == 'mlc':
        return L.out_root('mulran') / 'desc' / m / seq, data, D.sampled(seq)
    return Dm.OUT / f'{data}_xs' / 'desc' / m / seq, data, D.sampled(seq)


def test_maps():
    """[(kind, seq, lc)] of every map the six test sets query; lc = loop closure (growing map)."""
    out = [('kgl', s, False) for s in K.TEST]                                  # own maps; controls are the same five
    out += [('klc', s, True) for s in LC_SEQS['klc']]
    out += [('klc', s, False) for s in ('00', '02', '05', '06', '08')]       # control maps (D.CONTROL), NCLT control 00
    out += [('mlc', s, True) for s in LC_SEQS['mlc']]
    out += [('mxs', s, False) for s in ('DCC01', 'Riverside01', 'Sejong01')]
    out += [('nclt', '2012-01-15', False)]
    return out


def entry_limits(data, seq, frames):
    """Loop closure: for each entry, the number of entries in the map of the first block that holds it."""
    D = Dm.dataset(data)
    nb = (D.n(seq) + L.BLOCK - 1) // L.BLOCK
    F = np.array([L.block_limit(D, seq, b) for b in range(nb)] + [D.n(seq) + 1])
    b = np.searchsorted(F, frames, 'right')              # first block whose frame limit lies above the entry
    return np.searchsorted(frames, F[np.minimum(b, len(F) - 1)], 'left')


# ---- best wrong values -----------------------------------------------------------------------------------------------
def _dev():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def best_wrong_global(G, pos, lim, neg_l2=False, chunk=512):
    """For each entry v: best global similarity (dot product; EgoNN: minus the L2 distance) over the entries u < lim[v]
    farther than DROP, and that u (-1 if none)."""
    import torch
    dev = _dev()
    Gt = torch.from_numpy(np.asarray(G, np.float32)).to(dev)
    Pt = torch.from_numpy(np.asarray(pos, np.float32)).to(dev)
    N = len(G)
    idx = torch.arange(N, device=dev)
    best, arg = np.full(N, -np.inf), np.full(N, -1, np.int64)
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        s = -torch.cdist(Gt[a:b], Gt) if neg_l2 else Gt[a:b] @ Gt.T
        ok = (torch.cdist(Pt[a:b], Pt) > DROP) & (idx[None, :] < torch.from_numpy(lim[a:b]).to(dev)[:, None])
        s = torch.where(ok, s, torch.full_like(s, -torch.inf))
        v, j = s.max(1)
        v, j = v.cpu().numpy(), j.cpu().numpy()
        has = np.isfinite(v)
        best[a:b][has], arg[a:b][has] = v[has], j[has]
    return best, arg


def best_wrong_sc(sc, pos, lim, top_k=10):
    """Scan Context: ring-key top 10 among the allowed entries, best 1 - sc_distance (lc.Table._sc)."""
    from ellipse_recog.methods.scan_context import ring_key, sc_distance
    rk = np.stack([ring_key(s) for s in sc])
    N = len(sc)
    best, arg = np.full(N, -np.inf), np.full(N, -1, np.int64)
    from scipy.spatial import cKDTree
    tree = cKDTree(pos)
    for v in range(N):
        d = np.linalg.norm(rk[:lim[v]] - rk[v], axis=1)
        near = [u for u in tree.query_ball_point(pos[v], DROP) if u < lim[v]]
        d[near] = np.inf
        ok = np.isfinite(d)
        if not ok.any():
            continue
        k = min(top_k, int(ok.sum()))
        cand = np.argpartition(d, k - 1)[:k]
        cand = cand[np.isfinite(d[cand])]
        res = sorted((sc_distance(sc[v], sc[c]) + (int(c),)) for c in cand)
        best[v], arg[v] = 1.0 - res[0][0], res[0][2]
    return best, arg


def inliers_bev(z, arg, params):
    """BEVPlace++ pose step of entry v against entry arg[v] (lc.Table._bev with the stored map features)."""
    import torch
    from ellipse_recog.methods.bevplace import metric_xy, rigid_ransac
    off, kp = z['off'], z['kp'].astype(np.int64)
    desc = torch.from_numpy(z['desc']).cuda()
    xy = torch.from_numpy(metric_xy(kp, params['crop'], params['res'], params['pixel_centre'])).cuda()
    out = np.full(len(arg), np.nan)
    for v, c in enumerate(arg):
        if c < 0:
            continue
        a, b = off[v], off[v + 1]
        ca, cb = off[c], off[c + 1]
        if b - a < 2 or cb - ca < 1:
            out[v] = 0
            continue
        gen = torch.Generator(device='cuda').manual_seed(params['seed'])
        nn = torch.argmax(desc[a:b].float() @ desc[ca:cb].float().T, dim=1)
        _, _, cnt = rigid_ransac(xy[a:b], xy[ca:cb][nn], params['ransac_iters'], params['ransac_thr'], gen)
        out[v] = float(cnt) if cnt >= 2 else 0.0
    return out


def inliers_egonn(z, arg):
    from egonn_adapter import ransac
    off = z['off']
    out = np.full(len(arg), np.nan)
    for v, c in enumerate(arg):
        if c < 0:
            continue
        a, b, ca, cb = off[v], off[v + 1], off[c], off[c + 1]
        r = ransac(z['desc'][a:b], z['desc'][ca:cb], z['kp'][a:b], z['kp'][ca:cb])
        n = len(r.correspondence_set)
        out[v] = float(n) if n >= 3 else 0.0
    return out


def stat_path(form, m, kind, seq):
    return OWN / 'mapstat' / form / m / f'{kind}_{seq}.npz'


def cmd_mapstat(a):
    m = a.method
    for kind, seq, lc in test_maps():
        out = stat_path(a.set, m, kind, seq)
        key = 'lc' if lc else 'full'
        old = dict(np.load(out)) if out.exists() else {}
        if f'{key}_sim' in old:
            continue
        wd, data, fr = table(a.set, m, kind, seq)
        if not wd.exists():
            print('no table', wd, flush=True)
            continue
        D = Dm.dataset(data)
        pos = D.poses(seq)[fr, :3, 3]
        lim = entry_limits(data, seq, fr) if lc else np.full(len(fr), len(fr))
        t0 = time.perf_counter()
        res = dict(frames=fr, pos=pos)
        n = len(fr)                             # the map is the first n entries of the table
        if m == 'sc':
            sc = np.load(wd / 'sc.npy').astype(np.float64)[:n]
            s, arg = best_wrong_sc(sc, pos, lim)
        elif m == 'bevplace':
            z = dict(np.load(wd / 'bevplace.npz'))
            z['G'], z['off'] = z['G'][:n], z['off'][:n + 1]
            s, arg = best_wrong_global(z['G'], pos, lim)
            from ellipse_recog.methods.bevplace import BEVPlace
            res[f'{key}_inl'] = inliers_bev(z, arg, BEVPlace(top_k=1, log_top=25).params)
        else:
            SA.set_ground(data)
            z = dict(np.load(wd / 'egonn.npz'))
            z['G'], z['off'] = z['G'][:n], z['off'][:n + 1]
            s, arg = best_wrong_global(z['G'], pos, lim, neg_l2=True)
            res[f'{key}_inl'] = inliers_egonn(z, arg)
        res.update({f'{key}_sim': s, f'{key}_cand': arg})
        if lc:
            res['lim'] = lim
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **{**old, **res})
        print(f'{m} {a.set} {kind} {seq} {key}: {len(fr)} entries, {np.isfinite(s).sum()} with a value, '
              f'{time.perf_counter() - t0:.0f} s', flush=True)


# ---- similarity of the first candidate of the stored native rows -----------------------------------------------------
def row_files(m, bench):
    """[(file, mkind, map key function)] of the stored native test rows of a bench."""
    KO, KL, ML, MX, NX = K.OUT / 'runs' / m, L.out_root('kitti') / 'runs' / m, L.out_root('mulran') / 'runs' / m, \
        Dm.OUT / 'mulran_xs' / 'runs' / m, Dm.OUT / 'nclt_xs' / 'runs' / m
    if bench == 'kgl':
        return [KO / f'{s}_{k}.jsonl' for s in K.TEST for k in ('own', 'control')]
    if bench == 'klc':
        return [KL / f'{s}_{k}_main.jsonl' for s in LC_SEQS['klc'] for k in ('lc', 'control')]
    if bench == 'mlc':
        return [ML / f'{s}_lc_main.jsonl' for s in LC_SEQS['mlc']] + [MX / f'{s}_control.jsonl' for s in LC_SEQS['mlc']]
    if bench == 'mxs':
        return [MX / f'{s}_{k}.jsonl' for s in ('DCC02', 'Riverside02') for k in ('own', 'control')]
    if bench == 'nclt':
        return [NX / f'{s}_{k}.jsonl' for s in Dm.dataset('nclt').TEST for k in ('own', 'control')]
    return [MX / 'Sejong02_own.jsonl', MX / 'Sejong02_control.jsonl', MX / 'DCC02_own_ctlSejong01.jsonl']


def row_map(bench, r):
    """(kind of map table, map sequence, lc) of a stored row."""
    own = r.get('kind') in ('own', 'lc')
    if bench == 'kgl':
        return 'kgl', r['map'], False
    if bench in ('klc', 'mlc') and r.get('kind') == 'lc':
        return bench, r['seq'], True
    if bench == 'klc':
        return 'klc', r['map'], False
    if r.get('map_data') == 'kitti':
        return 'klc', r['map'], False
    if r.get('map_data') == 'nclt' or bench == 'nclt':
        return 'nclt', r['map'], False
    _ = own
    return 'mxs', r['map'], False


def sim_path(m, f: Path):
    return OWN / 'simrerun' / m / f.relative_to(Dm.OUT.parent).with_suffix('.npz')


def cmd_simrerun(a):
    m = a.method
    if m == 'egonn':
        import egonn_adapter  # noqa: F401
    for bench in (a.bench.split(',') if a.bench else SETS):
        for f in row_files(m, bench):
            out = sim_path(m, f)
            if out.exists() or not f.exists():
                continue
            rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            groups = {}
            for k, r in enumerate(rows):
                groups.setdefault(row_map(bench, r)[:2], []).append(k)
            sim = np.full(len(rows), np.nan)
            cand0 = np.full(len(rows), -1, np.int64)
            score = np.full(len(rows), np.nan)
            t0 = time.perf_counter()
            qdata = rows[0].get('data') or ('kitti' if bench in ('kgl', 'klc') else 'mulran')
            if bench == 'kgl':
                qdata = 'kitti'
            for (kind, mseq), ks in groups.items():
                wd, mdata, fr = table('native', m, kind, mseq)
                tab = SA.Tab(m)
                if m == 'egonn':
                    SA.set_ground(qdata)
                tab.load_table(wd, Dm.dataset(mdata).poses(mseq)[fr])
                D = Dm.dataset(qdata)
                from concurrent.futures import ThreadPoolExecutor
                ex = ThreadPoolExecutor(12)
                seq = rows[ks[0]]['seq']
                futs = {}
                for k in ks[:48]:
                    futs[k] = ex.submit(D.scan, seq, int(rows[k]['frame']))
                for t, k in enumerate(ks):
                    if t + 48 < len(ks):
                        k2 = ks[t + 48]
                        futs[k2] = ex.submit(D.scan, seq, int(rows[k2]['frame']))
                    r = rows[k]
                    n = int(r['n_map']) if r.get('n_map') is not None else len(fr)
                    p = futs.pop(k).result()
                    if n <= 0:
                        continue
                    q = tab.query(np.asarray(p, np.float64) if m == 'sc' else p, n)
                    sim[k] = q['sim'] if q.get('sim') is not None else np.nan
                    cand0[k] = int(fr[q['cand'][0]]) if q.get('cand') else -1
                    score[k] = q['score'] if q.get('score') is not None else np.nan
                tab.close()
            out.parent.mkdir(parents=True, exist_ok=True)
            st = np.array([np.nan if r.get('score') is None else float(r['score']) for r in rows])
            c0 = np.array([(r.get('cand') or [-1])[0] for r in rows])
            same_c = float(np.mean((c0 == cand0)[cand0 >= 0])) if (cand0 >= 0).any() else None
            same_s = float(np.mean(np.isclose(st, score, equal_nan=True)))
            np.savez(out, frame=np.array([int(r['frame']) for r in rows]), sim=sim, cand0=cand0, score=score)
            print(f'{f.name} {m}: {len(rows)} rows, {time.perf_counter() - t0:.0f} s, same first candidate '
                  f'{same_c}, same score {same_s:.4f}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['mapstat', 'simrerun', 'eval'])
    ap.add_argument('--method', default='bevplace')
    ap.add_argument('--set', default='native', choices=('native', 'same'))
    ap.add_argument('--bench', default='')
    a = ap.parse_args()
    if a.cmd == 'eval':
        import map_threshold_eval as E
        return E.main(a)
    {'mapstat': cmd_mapstat, 'simrerun': cmd_simrerun}[a.cmd](a)


if __name__ == '__main__':
    main()
