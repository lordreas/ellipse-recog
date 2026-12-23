"""Check of the ground truth behind the near answers on MulRan across sessions (DCC02, Riverside02) and Sejong02
(docs/mulran_truth_check.md). Evaluation only: no method is run again and no result of a method changes.

For a sample of near answers of ours (single scan, final design) and a control sample of found answers: the query
scan and the map scan nearest to the answered position are registered with GICP (small_gicp, the library and the
last-stage values of the scan-to-scan odometry of xs.odometry_at), started (a) from the relative pose of the two
ground-truth poses and (b) from the relative pose of our answer. Coarse-to-fine schedule, so that a start several
metres off can move: (voxel 1.0 m, correspondences within 5 m), (0.5 m, 2 m), (0.25 m, 1 m; the odometry values).

  truth_check.py run      register the sample (data/work/demos/paper_tables/truth_check/samples.parquet)
  truth_check.py table    tables for the document (truth_check.json, truth_check.md)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
import data as Dm  # noqa: E402

OUT = ROOT / 'data' / 'work' / 'demos' / 'paper_tables'
TC = OUT / 'truth_check'
MAPS = {'DCC02': 'DCC01', 'Riverside02': 'Riverside01', 'Sejong02': 'Sejong01'}
SETOF = {'DCC02': 'mxs', 'Riverside02': 'mxs', 'Sejong02': 'sejong'}
CELL = 200.0
N_NEAR = {'DCC02': 100, 'Riverside02': 100, 'Sejong02': 100}
N_FOUND = {'DCC02': 34, 'Riverside02': 33, 'Sejong02': 33}
STAGES = ((1.0, 5.0, 40), (0.5, 2.0, 30), (0.25, 1.0, 30))
SAME_T, SAME_R = 0.5, 1.0            # both starts converge to the same pose: within 0.5 m and 1 deg
FIT_R = 0.5                          # fitness: share of query points (0.25 m voxels) with a map point within 0.5 m


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def yaw_deg(R):
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def load_rows(method):
    parts = []
    for s in ('mxs', 'sejong'):
        d = pd.read_parquet(OUT / 'rows' / f'{s}_{method}.parquet')
        d = d[d['own'] & d['acc']].copy()
        d['set'] = s
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    te, re = d['te'].to_numpy(float), d['re'].to_numpy(float)
    d['cls'] = np.where((te <= 2) & (re <= 5), 'found', np.where(te > 15, 'wrong', 'near'))
    d['est'] = d['est'].apply(lambda e: np.asarray(json.loads(e)).reshape(4, 4))
    return d


def sample(d, D):
    """Near answers spread over the 200 m cells of the truth (round robin over the cells, random within a cell) and a
    control sample of found answers (same rule). Fixed seed."""
    rng = np.random.default_rng(20261223)
    out = []
    for seq in MAPS:
        P = D.poses(seq)
        for cls, n in (('near', N_NEAR[seq]), ('found', N_FOUND[seq])):
            x = d[(d['seq'] == seq) & (d['cls'] == cls)].copy()
            xy = P[x['frame'].to_numpy(int), :2, 3]
            x['cell'] = [f'{int(np.floor(a / CELL))},{int(np.floor(b / CELL))}' for a, b in xy]
            groups = {c: list(rng.permutation(g.index.to_numpy())) for c, g in x.groupby('cell')}
            pick = []
            while len(pick) < n and any(groups.values()):
                for c in sorted(groups, key=lambda c: -len(groups[c])):
                    if groups[c] and len(pick) < n:
                        pick.append(groups[c].pop())
            out.append(x.loc[pick])
    return pd.concat(out, ignore_index=True)


def fitness(tgt_tree, src, T):
    p = src @ T[:3, :3].T + T[:3, 3]
    dist, _ = tgt_tree.query(p, distance_upper_bound=FIT_R)
    ok = np.isfinite(dist)
    return float(ok.mean()), float(np.sqrt(np.mean(dist[ok] ** 2))) if ok.any() else float('nan')


def register(tgt, src, init, threads=4):
    import small_gicp
    T = init.copy()
    for ds, mc, it in STAGES:
        r = small_gicp.align(tgt, src, T, registration_type='GICP', downsampling_resolution=ds,
                             max_correspondence_distance=mc, num_threads=threads, max_iterations=it)
        T = np.asarray(r.T_target_source)
    return T, bool(r.converged), int(r.num_inliers)


def one(D, trees, seq, frame, cls, cell, Ta, te, re, threads=2):
    import small_gicp
    from scipy.spatial import cKDTree
    mseq = MAPS[seq]
    Tq = D.poses(seq)[int(frame)]
    j = int(trees[mseq].query(Ta[:3, 3])[1])
    Tm = D.poses(mseq)[j]
    Xa = np.linalg.inv(Tm) @ Tq                     # start (a): truth
    Xb = np.linalg.inv(Tm) @ Ta                     # start (b): the answer
    tgt = D.scan(mseq, j).astype(np.float64)
    src = D.scan(seq, int(frame)).astype(np.float64)
    srcd = small_gicp.voxelgrid_sampling(src, 0.25).points()[:, :3]
    tree = cKDTree(small_gicp.voxelgrid_sampling(tgt, 0.25).points()[:, :3])
    rec = dict(seq=seq, frame=int(frame), cls=cls, cell=cell, map=mseq, map_frame=j,
               d_answer_map=float(np.linalg.norm(Ta[:3, 3] - Tm[:3, 3])), te=float(te), re=float(re))
    for tag, X0 in (('a', Xa), ('b', Xb)):
        X, conv, inl = register(tgt, src, X0, threads)
        fit0, _ = fitness(tree, srcd, X0)
        fit, rmse = fitness(tree, srcd, X)
        W = Tm @ X                                  # registered world pose of the query
        rec.update({f'{tag}_conv': conv, f'{tag}_inliers': inl, f'{tag}_fit0': fit0, f'{tag}_fit': fit,
                    f'{tag}_rmse': rmse,
                    f'{tag}_move': float(np.linalg.norm(X[:3, 3] - X0[:3, 3])),
                    f'{tag}_move_deg': rot_deg(X0[:3, :3].T @ X[:3, :3]),
                    f'{tag}_W': W.ravel().tolist()})
    Wa, Wb = np.asarray(rec['a_W']).reshape(4, 4), np.asarray(rec['b_W']).reshape(4, 4)
    rec['ab_dt'] = float(np.linalg.norm(Wa[:3, 3] - Wb[:3, 3]))
    rec['ab_dr'] = rot_deg(Wa[:3, :3].T @ Wb[:3, :3])
    rec['same'] = bool(rec['ab_dt'] <= SAME_T and rec['ab_dr'] <= SAME_R)
    W = Wa if rec['a_fit'] >= rec['b_fit'] else Wb
    rec['W'] = W.ravel().tolist()
    off = W[:3, 3] - Tq[:3, 3]                       # registration minus truth (world)
    rec.update(off_x=float(off[0]), off_y=float(off[1]), off_z=float(off[2]),
               off_yaw=yaw_deg(Tq[:3, :3].T @ W[:3, :3]),
               err_x=float(Ta[0, 3] - Tq[0, 3]), err_y=float(Ta[1, 3] - Tq[1, 3]),
               res_t=float(np.linalg.norm(Ta[:3, 3] - W[:3, 3])), res_r=rot_deg(W[:3, :3].T @ Ta[:3, :3]))
    return rec


def _trees(D):
    from scipy.spatial import cKDTree
    return {m: cKDTree(D.poses(m)[:, :3, 3]) for m in set(MAPS.values())}


def cmd_run(a):
    D = Dm.dataset('mulran')
    TC.mkdir(parents=True, exist_ok=True)
    d = load_rows('ours_uf')
    s = sample(d, D)
    if a.limit:
        s = s.groupby(['seq', 'cls']).head(a.limit)
    trees = _trees(D)
    recs = []
    for k, r in enumerate(s.itertuples()):
        rec = one(D, trees, r.seq, r.frame, r.cls, r.cell, r.est, r.te, r.re, threads=4)
        recs.append(rec)
        if k % 20 == 0:
            print(k, r.seq, r.frame, r.cls, f"te {r.te:.1f} a {rec['a_move']:.2f} b {rec['b_move']:.2f} "
                  f"ab {rec['ab_dt']:.2f} res {rec['res_t']:.2f} fit {rec['a_fit']:.2f}/{rec['b_fit']:.2f}", flush=True)
    pd.DataFrame(recs).to_parquet(TC / ('samples.parquet' if not a.limit else 'samples_test.parquet'))


def _work(args):
    part, rows = args
    D = Dm.dataset('mulran')
    trees = _trees(D)
    out = []
    f = TC / 'all' / f'part{part:02d}.parquet'
    if f.exists():
        return str(f)
    for k, (seq, frame, cls, Ta, te, re, src) in enumerate(rows):
        rec = one(D, trees, seq, frame, cls, '', Ta, te, re, threads=2)
        rec['start_b'] = src
        out.append(rec)
    pd.DataFrame(out).to_parquet(f)
    print('part', part, len(out), flush=True)
    return str(f)


def cmd_all(a):
    """Every query with a near answer of ours (single scan) or of BEVPlace++: start (b) from ours' answer when ours
    answered (any class), else from BEVPlace++'s answer. Parts of 200 queries, a.workers processes x 2 threads."""
    from multiprocessing import Pool
    (TC / 'all').mkdir(parents=True, exist_ok=True)
    o, b = load_rows('ours_uf'), load_rows('bevplace')
    keys = set(map(tuple, o.loc[o['cls'] == 'near', ['seq', 'frame']].to_numpy().tolist()))
    keys |= set(map(tuple, b.loc[b['cls'] == 'near', ['seq', 'frame']].to_numpy().tolist()))
    oi = {(s, f): r for s, f, r in zip(o['seq'], o['frame'], o.to_dict('records'))}
    bi = {(s, f): r for s, f, r in zip(b['seq'], b['frame'], b.to_dict('records'))}
    rows = []
    for k in sorted(keys):
        if k[0] not in MAPS:
            continue
        r, src = (oi[k], 'ours_uf') if k in oi else (bi[k], 'bevplace')
        rows.append((k[0], int(k[1]), r['cls'], r['est'], r['te'], r['re'], src))
    print(len(rows), 'queries', flush=True)
    parts = [(i, rows[i * 200:(i + 1) * 200]) for i in range((len(rows) + 199) // 200)]
    with Pool(a.workers) as p:
        for f in p.imap_unordered(_work, parts):
            pass
    pd.concat([pd.read_parquet(x) for x in sorted((TC / 'all').glob('part*.parquet'))],
              ignore_index=True).to_parquet(TC / 'all.parquet')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('run')
    b.add_argument('--limit', type=int, default=0)
    b = sp.add_parser('all')
    b.add_argument('--workers', type=int, default=3)
    sp.add_parser('table')
    a = ap.parse_args()
    if a.cmd == 'run':
        cmd_run(a)
    elif a.cmd == 'all':
        cmd_all(a)
    else:
        import truth_table
        truth_table.main()


if __name__ == '__main__':
    main()
