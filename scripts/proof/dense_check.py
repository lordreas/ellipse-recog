"""Planned experiment M29 (docs/proof/dense_check.md): dense check of the 20 stored false answers of the two-test
design (docs/fp_audit.md section 2) and of a random sample of found and near answers of the same sets.

Audit after the fact, evaluation side only: the method does no dense registration and stores no point cloud. The
ground truth is read here only for the labels (stored) and for the choice of the sample.

Score (definition of scripts/fp_audit/dcc03_check.py and scripts/paper_tables/truth_check.py): the query scan
(0.25 m voxels) is put at the answered pose; fitness = share of its points with a point of the map scan (0.25 m
voxels) within 0.5 m. Map scan = the map keyframe nearest (horizontal) to the answered position. Also:
  fit_u    the same against the union of the 3 nearest map keyframes,
  fit_reg  after GICP started at the answered pose (3-stage schedule of truth_check.py), with the shift (m, deg).
Accumulated rows (ours_ufa): the query cloud is the current scan only (the answered pose is the pose of that scan).

  dense_check.py run --part car|rt     write <OUT>/<part>.jsonl (resumes; one line per case)
Threshold A: 1 % of the pooled found sample. Threshold B: 1 % of the found answers whose answered position has a
map keyframe within 15 m (a distance known without the truth); answers with no map keyframe within 15 m are not checked.

  dense_check.py table                 tables for the document, OUT/summary.json, docs/figures/proof/dense_check.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('WORK_ROOT', '/home/leonard/git/ellipse-recog/data/work')
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts' / 'fp_audit'))
sys.path.insert(0, str(ROOT / 'scripts' / 'paper_tables'))
sys.path.insert(0, str(ROOT / 'scripts' / 'lidar_benchmarks'))
OUT = Path('/media/leonard/T9/ellipse-recog/dense_check')
FIG = ROOT / 'docs' / 'figures' / 'proof' / 'dense_check.png'
SEED = 20261225
N_FOUND, N_NEAR = 200, 30
K_MAP = 3
VOX = 0.25
THREADS = 2
D_NEAR = 15.0                        # threshold B: answers with a map keyframe within 15 m
SETS = {'car': [('mlc', 'ours_uf'), ('klc', 'ours_ufa')],
        'rt': [('rt_glen', 'ours_uf'), ('rt_glen', 'ours_ufa'), ('rt_short', 'ours_uf'), ('rt_l1204', 'ours_ufa')]}
# F of each stored false answer: docs/proof/critique_checks.md table 1.5 (key: set, row, seq, frame)
F_VAL = {('mlc', 'ours_uf', 'DCC03', 2795): 3.73, ('klc', 'ours_ufa', '08', 913): 3.18,
         ('rt_glen', 'ours_uf', '2024-12-03-13-13', 861): 3.41, ('rt_glen', 'ours_uf', '2024-12-03-13-13', 863): 3.35,
         ('rt_glen', 'ours_uf', '2024-12-10-12-07', 831): 2.54, ('rt_glen', 'ours_uf', '2024-12-10-12-07', 851): 2.43,
         ('rt_glen', 'ours_uf', '2024-12-10-12-07', 1113): 2.40, ('rt_glen', 'ours_uf', '2024-12-10-12-38', 814): 2.58,
         ('rt_glen', 'ours_uf', '2024-12-10-12-56', 1): 2.78, ('rt_glen', 'ours_uf', '2024-12-10-12-56', 704): 2.93,
         ('rt_glen', 'ours_uf', '2024-12-10-12-56', 897): 2.34, ('rt_short', 'ours_uf', '2024-12-04-15-10', 85): 2.62,
         ('rt_glen', 'ours_ufa', '2024-12-03-13-13', 6756): 3.16, ('rt_glen', 'ours_ufa', '2024-12-10-12-07', 6941): 2.14,
         ('rt_glen', 'ours_ufa', '2024-12-10-12-07', 7354): 2.67, ('rt_glen', 'ours_ufa', '2024-12-10-12-38', 3960): 2.69,
         ('rt_glen', 'ours_ufa', '2024-12-10-12-38', 5156): 2.44, ('rt_glen', 'ours_ufa', '2024-12-10-12-38', 5180): 2.46,
         ('rt_l1204', 'ours_ufa', '2024-12-04-11-56', 3752): 19.98,
         ('rt_l1204', 'ours_ufa', '2024-12-04-12-08', 3381): 23.59}


def key(c):
    return f"{c['kind']}|{c['set']}|{c['row']}|{c['seq']}|{c['frame']}"


def cases(part):
    import fp_frames as F
    f = F.load()
    rng = np.random.default_rng(SEED)
    out = []
    for s, row in SETS[part]:
        g = f[(f['set'] == s) & (f['row'] == row)]
        pick = [('wrong', g[g['lab'] == 'wrong'])]
        for lab, n in (('found', N_FOUND), ('near', N_NEAR)):
            x = g[g['lab'] == lab]
            pick.append((lab, x.iloc[np.sort(rng.choice(len(x), min(n, len(x)), replace=False))]))
        for lab, x in pick:
            for _, r in x.iterrows():
                st = r['stamp']
                out.append(dict(kind=lab, set=s, row=row, seq=str(r['seq']), frame=int(r['frame']), mkey=r['mkey'],
                                stamp=None if st is None or (isinstance(st, float) and np.isnan(st)) else int(st),
                                te=float(r['te']), re=float(r['re']), S=float(r['S']), G=float(r['G']),
                                est=np.asarray(r['est'], float).reshape(4, 4)))
    return out


class CarMaps:
    """Loop closure (KITTI, MulRan): map of block b = 2 m keyframes of frames [0, block_limit) (scripts/lidar_benchmarks/lc.py)."""

    def __init__(self):
        import data as Dm
        import lc as L
        self.Dm, self.L, self.D, self.kf = Dm, L, {}, {}

    def ds(self, s):
        name = 'mulran' if s == 'mlc' else 'kitti'
        if name not in self.D:
            self.D[name] = self.Dm.dataset(name)
        return self.D[name]

    def query(self, c):
        D = self.ds(c['set'])
        return D.scan(c['seq'], c['frame'])

    def map_scans(self, c, xy):
        D = self.ds(c['set'])
        b = int(c['mkey'].rsplit('_b', 1)[1])
        k = (c['seq'], b)
        P = D.poses(c['seq'])
        if k not in self.kf:
            lim = self.L.block_limit(D, c['seq'], b)
            self.kf[k] = np.asarray(self.Dm.keyframes(P, np.arange(lim)), int)
        kf = self.kf[k]
        d = np.hypot(*(P[kf, :2, 3] - xy).T)
        o = np.argsort(d)[:K_MAP]
        return [(int(kf[i]), float(d[i]), P[kf[i]], (lambda j=int(kf[i]): D.scan(c['seq'], j))) for i in o]


class RtMaps:
    """Road Trip: map = the 2 m keyframes of the map drive (scripts/boreas/rt_night.py _map_drive)."""

    def __init__(self):
        sys.path.insert(0, str(ROOT / 'scripts' / 'farm_check'))
        sys.path.insert(0, str(ROOT / 'scripts' / 'boreas'))
        import rt_night as N
        self.N, self.maps, self.seq = N, {}, {}
        self.route = {'rt_glen_map': 'glen', 'rt_short_map': 'short', 'rt_l1204_map': 'l1204'}

    def S(self, q):
        from ellipse_recog.boreas.sequence import Sequence
        if q not in self.seq:
            self.seq[q] = Sequence(self.N.RT.seqname(q), root=self.N.LINKS, require_complete=False)
        return self.seq[q]

    def query(self, c):
        p = self.S(c['seq']).deskewed_scan(int(c['stamp']))[:, :3].astype(np.float32)
        return p[np.linalg.norm(p, axis=1) > 1.0]

    def map_scans(self, c, xy):
        if c['mkey'] not in self.maps:
            D, P, _ = self.N._map_drive(self.N.routes()[self.route[c['mkey']]])
            self.maps[c['mkey']] = (D, P)
        D, P = self.maps[c['mkey']]
        d = np.hypot(*(P[:, :2, 3] - xy).T)
        o = np.argsort(d)[:K_MAP]
        return [(int(D.stamps[i]), float(d[i]), P[i], (lambda j=int(i): D.scan(None, j))) for i in o]


def check(M, c):
    import small_gicp
    import truth_check as TC
    from scipy.spatial import cKDTree
    t0 = time.time()
    Ta = c['est']
    try:
        q = M.query(c).astype(np.float64)
        ms = M.map_scans(c, Ta[:2, 3])
        clouds = [(j, d, Pj, f().astype(np.float64)) for j, d, Pj, f in ms]
    except (OSError, FileNotFoundError, ValueError, KeyError, IndexError) as e:
        return dict(status='not checked', error=f'{type(e).__name__}: {e}')
    t_io = time.time() - t0
    t1 = time.time()
    srcd = small_gicp.voxelgrid_sampling(q, VOX).points()[:, :3]
    j0, d0, P0, m0 = clouds[0]
    tree = cKDTree(small_gicp.voxelgrid_sampling(m0, VOX).points()[:, :3])
    X0 = np.linalg.inv(P0) @ Ta
    fit, rmse = TC.fitness(tree, srcd, X0)
    t_score = time.time() - t1
    world = np.concatenate([m @ Pj[:3, :3].T + Pj[:3, 3] for _, _, Pj, m in clouds])
    tu = cKDTree(small_gicp.voxelgrid_sampling(world, VOX).points()[:, :3])
    fit_u, _ = TC.fitness(tu, srcd, Ta)
    t2 = time.time()
    X, conv, _ = TC.register(m0, q, X0, threads=THREADS)
    fit_reg, _ = TC.fitness(tree, srcd, X)
    t_reg = time.time() - t2
    return dict(status='ok', map=[j for j, _, _, _ in clouds], map_d=[d for _, d, _, _ in clouds], n_q=int(len(srcd)),
                fit=fit, rmse=rmse, fit_u=fit_u, fit_reg=fit_reg, converged=conv,
                move=float(np.linalg.norm(X[:3, 3] - X0[:3, 3])), move_deg=TC.rot_deg(X0[:3, :3].T @ X[:3, :3]),
                t_io=t_io, t_score=t_score, t_reg=t_reg)


def cmd_run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    fn = OUT / f'{a.part}.jsonl'
    done = set()
    if fn.exists():
        done = {json.loads(x)['key'] for x in fn.read_text().splitlines() if x.strip()}
    cs = [c for c in cases(a.part) if key(c) not in done]
    if a.limit:
        cs = cs[:a.limit]
    M = CarMaps() if a.part == 'car' else RtMaps()
    print(f'{len(cs)} cases to do, {len(done)} done', flush=True)
    with open(fn, 'a') as fh:
        for i, c in enumerate(cs):
            r = check(M, c)
            rec = {k: v for k, v in c.items() if k != 'est'}
            rec.update(key=key(c), ans_xyz=c['est'][:3, 3].tolist(), **r)
            fh.write(json.dumps(rec, default=float) + '\n')
            fh.flush()
            if i % 20 == 0 or c['kind'] == 'wrong':
                print(i, rec['kind'], rec['set'], rec['row'], rec['seq'], rec['frame'], rec.get('status'),
                      'fit %.3f reg %.3f' % (rec.get('fit', np.nan), rec.get('fit_reg', np.nan)), flush=True)


def load_all():
    rows = []
    for p in ('car', 'rt'):
        fn = OUT / f'{p}.jsonl'
        if fn.exists():
            rows += [json.loads(x) for x in fn.read_text().splitlines() if x.strip()]
    return rows


def cmd_table(a):
    import pandas as pd
    d = pd.DataFrame(load_all())
    ok = d[d['status'] == 'ok']
    fd = ok[ok['kind'] == 'found']
    summ = dict(n=len(d), not_checked=d[d['status'] != 'ok'][['set', 'row', 'seq', 'frame', 'kind']].to_dict('records'))
    thr = {}
    for sc in ('fit', 'fit_u', 'fit_reg'):
        thr[sc] = float(np.quantile(fd[sc], 0.01))
    summ['threshold_pooled_1pct'] = thr
    # threshold B: found answers whose answered position has a map keyframe within D_NEAR (known without the truth)
    fd15 = fd[fd['map_d'].apply(lambda v: v[0]) <= D_NEAR]
    thr15 = {sc: float(np.quantile(fd15[sc], 0.01)) for sc in ('fit', 'fit_u', 'fit_reg')}
    summ['threshold_B_1pct'] = thr15
    summ['found_n_B'] = int(len(fd15))
    summ['found_beyond_B'] = fd[fd['map_d'].apply(lambda v: v[0]) > D_NEAR]\
        .groupby(['set', 'row']).size().items()
    summ['found_beyond_B'] = {f'{k[0]}/{k[1]}': int(v) for k, v in summ['found_beyond_B']}
    lines = ['Thresholds (1 % of the pooled found sample): ' + ', '.join(f'{k} {v:.3f}' for k, v in thr.items())]
    lines.append(f'Threshold B (1 % of found with a map keyframe within 15 m of the answer, n {len(fd15)}): '
                 + ', '.join(f'{k} {v:.3f}' for k, v in thr15.items()))
    # per set
    lines.append('| Set | Row | Kind | n | fit median (1 % / 5 % / min) | fit_u median | fit_reg median | below pooled fit threshold |')
    lines.append('|---|---|---|---|---|---|---|---|')
    per = []
    for (s, row, kind), g in ok.groupby(['set', 'row', 'kind']):
        below = int((g['fit'] < thr['fit']).sum())
        per.append(dict(set=s, row=row, kind=kind, n=len(g), below=below, fit_med=float(g['fit'].median()),
                        fit_p1=float(g['fit'].quantile(0.01)), fit_p5=float(g['fit'].quantile(0.05)),
                        fit_min=float(g['fit'].min()), fitu_med=float(g['fit_u'].median()),
                        fitreg_med=float(g['fit_reg'].median()),
                        thr_set=float(g['fit'].quantile(0.01)) if kind == 'found' else None))
        lines.append(f"| {s} | {row} | {kind} | {len(g)} | {g['fit'].median():.3f} ({g['fit'].quantile(0.01):.3f} / "
                     f"{g['fit'].quantile(0.05):.3f} / {g['fit'].min():.3f}) | {g['fit_u'].median():.3f} | "
                     f"{g['fit_reg'].median():.3f} | {below} |")
    summ['per_set'] = per
    thr_set = {(p['set'], p['row']): p['thr_set'] for p in per if p['kind'] == 'found'}
    lines.append('')
    lines.append('| # | Set | Row | Query | Answer to truth (m) | F | map scan (dist m) | fit | fit_u | fit_reg | shift (m / deg) | '
                 'below threshold A / B / own set |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
    wr = []
    order = list(F_VAL)
    for _, r in d[d['kind'] == 'wrong'].iterrows():
        k = (r['set'], r['row'], r['seq'], int(r['frame']))
        n = order.index(k) + 1 if k in order else 0
        wr.append((n, r))
    for n, r in sorted(wr, key=lambda x: x[0]):
        Fv = F_VAL.get((r['set'], r['row'], r['seq'], int(r['frame'])))
        if r['status'] != 'ok':
            lines.append(f"| {n} | {r['set']} | {r['row']} | {r['seq']} / {r['frame']} | {r['te']:.1f} | {Fv} | not checked | | | | | |")
            continue
        ts = thr_set[(r['set'], r['row'])]
        lines.append(f"| {n} | {r['set']} | {r['row']} | {r['seq']} / {r['frame']} | {r['te']:.1f} | {Fv:.2f} | "
                     f"{r['map'][0]} ({r['map_d'][0]:.1f}) | {r['fit']:.3f} | {r['fit_u']:.3f} | {r['fit_reg']:.3f} | "
                     f"{r['move']:.2f} / {r['move_deg']:.1f} | {'yes' if r['fit'] < thr['fit'] else 'no'} / "
                     f"{'yes' if r['fit'] < thr15['fit'] else 'no'} / {'yes' if r['fit'] < ts else 'no'} |")
    w = ok[ok['kind'] == 'wrong']
    for sc in ('fit', 'fit_u', 'fit_reg'):
        summ[f'wrong_rejected_{sc}'] = int((w[sc] < thr[sc]).sum())
        summ[f'found_cost_{sc}'] = int((fd[sc] < thr[sc]).sum())
        summ[f'B_wrong_rejected_{sc}'] = int((w[sc] < thr15[sc]).sum())
        summ[f'B_found_cost_{sc}'] = int((fd15[sc] < thr15[sc]).sum())
        summ[f'B_near_rejected_{sc}'] = int((ok[ok['kind'] == 'near'][sc] < thr15[sc]).sum())
    summ['near_n'] = int((ok['kind'] == 'near').sum())
    summ['wrong_rejected_own_set_fit'] = int(sum(r['fit'] < thr_set[(r['set'], r['row'])] for _, r in w.iterrows()))
    summ['found_n'] = int(len(fd))
    summ['wrong_checked'] = int(len(w))
    summ['time_s'] = {k: dict(median=float(ok[k].median()), p90=float(ok[k].quantile(0.9)))
                      for k in ('t_io', 't_score', 't_reg')}
    lines.append('')
    lines.append(json.dumps({k: v for k, v in summ.items() if k != 'per_set'}, indent=1, default=float))
    print('\n'.join(lines))
    (OUT / 'summary.json').write_text(json.dumps(summ, indent=1, default=float))
    figure(ok, thr['fit'], thr15['fit'])


def figure(ok, t, t15):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 41)
    for kind, col, lab in (('found', 'tab:blue', 'found answers (sample)'), ('near', 'tab:orange', 'near answers (sample)')):
        x = ok[ok['kind'] == kind]['fit']
        ax.hist(x, bins=bins, color=col, alpha=0.6, density=True, label=f'{lab}, n = {len(x)}')
    w = ok[ok['kind'] == 'wrong']['fit']
    ax.plot(w, np.full(len(w), 0.2), 'v', color='tab:red', ms=7, ls='', label=f'false answers, n = {len(w)}')
    ax.axvline(t, color='k', ls='--', lw=1, label=f'threshold A {t:.2f} (1 % of all found)')
    ax.axvline(t15, color='k', ls=':', lw=1.2, label=f'threshold B {t15:.2f} (1 % of found with a map scan within 15 m)')
    ax.set_xlabel('fitness at the answered pose (share of query points with a map point within 0.5 m)')
    ax.set_ylabel('density')
    ax.set_title('Dense check at the answered pose')
    ax.legend(fontsize=7, loc='upper left')
    fig.savefig(FIG, dpi=90, bbox_inches='tight')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'table'])
    ap.add_argument('--part', choices=['car', 'rt'], default='car')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    {'run': cmd_run, 'table': cmd_table}[a.cmd](a)


if __name__ == '__main__':
    main()
